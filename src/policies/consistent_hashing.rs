//! Consistent hashing routing policy with header-based routing support
//!
//! Supports two routing mechanisms via HTTP headers:
//! - `X-SMG-Target-Worker`: Direct routing by worker index (0-based), returns None if unavailable
//! - `X-SMG-Routing-Key`: Consistent hash routing for session affinity
//!
//! ## Consistent Hashing
//!
//! Uses a pre-computed hash ring from WorkerRegistry where:
//! 1. Each worker is placed at a fixed position based on hash(worker_url)
//! 2. Keys are hashed to the ring, then walk clockwise to find first healthy worker
//! 3. When workers scale up/down, only keys in the affected range redistribute (~1/N keys move)
//!
//! The ring is built once when workers are added/removed, not per-request.
//! This ensures O(log n) lookup performance.
//!
//! Complexity: O(log n) binary search + O(k) walk where k = consecutive unhealthy workers.
//!
//! ## `min_load` assignment mode
//!
//! With `assignment_mode: min_load` the ring only places a routing key's first request, and the
//! policy remembers the worker it chose:
//! 1. A known key goes to its recorded worker for as long as that worker is healthy.
//! 2. A new key takes its ring target, unless that worker is overloaded
//!    (load > avg load of the healthy workers * load_factor); then it takes the least loaded
//!    healthy worker (ties in ring order).
//! 3. A request without a routing key goes to the least loaded healthy worker.
//! 4. A key whose recorded worker is unhealthy is assigned again by rule 2 and stays on the new
//!    worker; the move is logged at warn level.
//!
//! Load is `Worker::load()`: the requests the router has sent to the worker and not finished.
//! A recorded key is dropped only after `max_idle_secs` without a request (0 = never).

use std::{
    collections::HashMap,
    sync::Arc,
    time::{Duration, Instant},
};

use async_trait::async_trait;
use parking_lot::Mutex;
use rand::Rng as _;
use tracing::{info, warn};

use super::{
    get_healthy_worker_indices, manual::min_load_select, utils::PeriodicTask, LoadBalancingPolicy,
    SelectWorkerInfo,
};
use crate::{
    config::ManualAssignmentMode,
    core::Worker,
    observability::metrics::Metrics,
    routers::header_utils::{extract_routing_key, extract_target_worker},
};

/// Execution branch for metrics
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Branch {
    NoHealthyWorkers,
    TargetWorkerHit,
    TargetWorkerMiss,
    RoutingKeyHit,
    RandomFallback,
    AssignedHit,
    NewKeyRing,
    NewKeyMinLoad,
    NoKeyMinLoad,
    Failover,
}

impl Branch {
    #[inline]
    const fn as_str(&self) -> &'static str {
        match self {
            Self::NoHealthyWorkers => "no_healthy_workers",
            Self::TargetWorkerHit => "target_worker_hit",
            Self::TargetWorkerMiss => "target_worker_miss",
            Self::RoutingKeyHit => "routing_key_hit",
            Self::RandomFallback => "random_fallback",
            Self::AssignedHit => "assigned_hit",
            Self::NewKeyRing => "new_key_ring",
            Self::NewKeyMinLoad => "new_key_min_load",
            Self::NoKeyMinLoad => "no_key_min_load",
            Self::Failover => "failover",
        }
    }
}

#[derive(Debug, Clone)]
pub struct ConsistentHashingConfig {
    /// `MinLoad` records each routing key's worker and balances new keys by load;
    /// any other mode is the stateless ring.
    pub assignment_mode: ManualAssignmentMode,
    /// `min_load` only: a new key leaves its ring target when that worker's load exceeds
    /// the average load of the healthy workers times this factor.
    pub load_factor: f64,
    pub eviction_interval_secs: u64,
    /// `min_load` only: a recorded key is dropped after this long without a request (0 = never).
    pub max_idle_secs: u64,
}

impl Default for ConsistentHashingConfig {
    fn default() -> Self {
        Self {
            assignment_mode: ManualAssignmentMode::Random,
            load_factor: 1.25,
            eviction_interval_secs: 60,
            max_idle_secs: 4 * 3600,
        }
    }
}

#[derive(Debug)]
struct Assignment {
    worker_url: String,
    last_access: Instant,
}

/// Routing key -> assigned worker, with the number of keys each worker holds.
#[derive(Debug, Default)]
struct Assignments {
    by_key: HashMap<String, Assignment>,
    keys_per_worker: HashMap<String, usize>,
}

impl Assignments {
    fn record(&mut self, key: &str, worker_url: &str) {
        let assignment = Assignment {
            worker_url: worker_url.to_string(),
            last_access: Instant::now(),
        };
        if let Some(previous) = self.by_key.insert(key.to_string(), assignment) {
            self.release(&previous.worker_url);
        }
        let count = self
            .keys_per_worker
            .entry(worker_url.to_string())
            .or_default();
        *count += 1;
        Metrics::set_consistent_hashing_policy_assigned_keys(worker_url, *count);
        Metrics::set_consistent_hashing_policy_cache_entries(self.by_key.len());
    }

    fn release(&mut self, worker_url: &str) {
        if let Some(count) = self.keys_per_worker.get_mut(worker_url) {
            *count = count.saturating_sub(1);
            Metrics::set_consistent_hashing_policy_assigned_keys(worker_url, *count);
        }
    }

    fn evict_idle(&mut self, max_idle: Duration) -> usize {
        let now = Instant::now();
        let idle_keys: Vec<String> = self
            .by_key
            .iter()
            .filter(|(_, assignment)| now.duration_since(assignment.last_access) >= max_idle)
            .map(|(key, _)| key.clone())
            .collect();
        for key in &idle_keys {
            if let Some(assignment) = self.by_key.remove(key) {
                self.release(&assignment.worker_url);
            }
        }
        Metrics::set_consistent_hashing_policy_cache_entries(self.by_key.len());
        idle_keys.len()
    }
}

/// State of the `min_load` assignment mode
#[derive(Debug)]
struct MinLoad {
    load_factor: f64,
    assignments: Arc<Mutex<Assignments>>,
    _eviction_task: Option<PeriodicTask>,
}

#[derive(Debug, Default)]
pub struct ConsistentHashingPolicy {
    min_load: Option<MinLoad>,
}

impl ConsistentHashingPolicy {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_config(config: ConsistentHashingConfig) -> Self {
        if config.assignment_mode != ManualAssignmentMode::MinLoad {
            return Self::default();
        }

        let assignments = Arc::new(Mutex::new(Assignments::default()));

        let eviction_task = if config.eviction_interval_secs > 0 && config.max_idle_secs > 0 {
            let assignments = Arc::clone(&assignments);
            let max_idle = Duration::from_secs(config.max_idle_secs);

            Some(PeriodicTask::spawn(
                config.eviction_interval_secs,
                "ConsistentHashingPolicyEviction",
                move || {
                    let mut assignments = assignments.lock();
                    let evicted_count = assignments.evict_idle(max_idle);
                    if evicted_count > 0 {
                        Metrics::record_consistent_hashing_policy_evictions(evicted_count);
                        info!(
                            "ConsistentHashingPolicy TTL eviction: evicted {} entries, remaining {} (max_idle: {}s)",
                            evicted_count,
                            assignments.by_key.len(),
                            max_idle.as_secs()
                        );
                    }
                },
            ))
        } else {
            None
        };

        Self {
            min_load: Some(MinLoad {
                load_factor: config.load_factor,
                assignments,
                _eviction_task: eviction_task,
            }),
        }
    }

    /// Use consistent hashing to find a worker for the given key.
    /// Uses pre-computed ring from SelectWorkerInfo if available.
    ///
    /// The ring returns a worker URL, which we then map to an index in the workers array.
    /// This correctly handles filtered worker arrays since we match by URL, not by index.
    ///
    /// Complexity: O(n) to build healthy URL map + O(log n) ring lookup + O(k) walk
    fn find_by_consistent_hash(
        workers: &[Arc<dyn Worker>],
        info: &SelectWorkerInfo,
        key: &str,
    ) -> Option<usize> {
        let healthy_indices: Vec<usize> = workers
            .iter()
            .enumerate()
            .filter(|(_, w)| w.is_healthy())
            .map(|(i, _)| i)
            .collect();
        Self::find_by_consistent_hash_among(workers, info, key, &healthy_indices)
    }

    /// Consistent hashing restricted to `candidates` (indices into `workers`): the first of
    /// them clockwise from the key's ring position.
    fn find_by_consistent_hash_among(
        workers: &[Arc<dyn Worker>],
        info: &SelectWorkerInfo,
        key: &str,
        candidates: &[usize],
    ) -> Option<usize> {
        // Build URL→index map for the candidates: O(n) once, O(1) lookups
        let healthy_url_to_idx: HashMap<&str, usize> =
            candidates.iter().map(|&i| (workers[i].url(), i)).collect();

        if healthy_url_to_idx.is_empty() {
            return None;
        }

        // Use pre-computed ring if available
        if let Some(ref ring) = info.hash_ring {
            // O(1) lookup per URL checked instead of O(n)
            let url = ring.find_healthy_url(key, |url| healthy_url_to_idx.contains_key(url))?;
            return healthy_url_to_idx.get(url).copied();
        }

        // Fallback: no ring provided, use simple modulo (less optimal but functional)
        // This shouldn't happen in normal operation as WorkerSelectionStage provides the ring
        let mut healthy_indices: Vec<usize> = healthy_url_to_idx.values().copied().collect();
        healthy_indices.sort_unstable(); // Ensure deterministic order

        // Use blake3 for consistent hashing in fallback too
        let hash = blake3::hash(key.as_bytes());
        let hash_val = u64::from_le_bytes(hash.as_bytes()[..8].try_into().unwrap());
        let idx = (hash_val as usize) % healthy_indices.len();
        Some(healthy_indices[idx])
    }

    /// `min_load` rule for a key without a usable recorded worker: the ring target among
    /// `healthy`, or the least loaded of them (ties in ring order) when the target is
    /// overloaded. Returns the worker and whether load moved the key off its ring target.
    fn assign_by_ring_and_load(
        min_load: &MinLoad,
        workers: &[Arc<dyn Worker>],
        info: &SelectWorkerInfo,
        key: &str,
        healthy: &[usize],
    ) -> Option<(usize, bool)> {
        let target = Self::find_by_consistent_hash_among(workers, info, key, healthy)?;

        let loads: Vec<usize> = healthy.iter().map(|&i| workers[i].load()).collect();
        let total_load: usize = loads.iter().sum();
        if total_load == 0 {
            return Some((target, false));
        }

        // Average load per worker (with +1 to simulate incoming request)
        let avg_load = (total_load + 1) as f64 / healthy.len() as f64;
        if workers[target].load() as f64 <= avg_load * min_load.load_factor {
            return Some((target, false));
        }

        let least_load = loads.iter().copied().min()?;
        let least_loaded: Vec<usize> = healthy
            .iter()
            .zip(&loads)
            .filter(|(_, &load)| load == least_load)
            .map(|(&i, _)| i)
            .collect();
        let idx = Self::find_by_consistent_hash_among(workers, info, key, &least_loaded)?;
        Some((idx, idx != target))
    }

    /// `min_load` mode for a request without `X-SMG-Target-Worker`
    fn select_worker_min_load(
        min_load: &MinLoad,
        workers: &[Arc<dyn Worker>],
        info: &SelectWorkerInfo,
        routing_key: Option<&str>,
    ) -> (Option<usize>, Branch) {
        let healthy = get_healthy_worker_indices(workers);
        if healthy.is_empty() {
            return (None, Branch::NoHealthyWorkers);
        }

        let Some(key) = routing_key else {
            return (
                Some(min_load_select(workers, &healthy)),
                Branch::NoKeyMinLoad,
            );
        };

        // One lock for lookup and assignment: concurrent first requests of a key agree.
        let mut assignments = min_load.assignments.lock();

        let previous_url = match assignments.by_key.get_mut(key) {
            Some(assignment) => {
                assignment.last_access = Instant::now();
                let assigned = healthy
                    .iter()
                    .copied()
                    .find(|&i| workers[i].url() == assignment.worker_url);
                if let Some(idx) = assigned {
                    return (Some(idx), Branch::AssignedHit);
                }
                Some(assignment.worker_url.clone())
            }
            None => None,
        };

        let Some((idx, moved_by_load)) =
            Self::assign_by_ring_and_load(min_load, workers, info, key, &healthy)
        else {
            return (None, Branch::NoHealthyWorkers);
        };
        assignments.record(key, workers[idx].url());

        match previous_url {
            Some(previous_url) => {
                warn!(
                    routing_key = %key,
                    from_worker = %previous_url,
                    to_worker = %workers[idx].url(),
                    "consistent_hashing min_load: routing key moved, its assigned worker is unhealthy"
                );
                (Some(idx), Branch::Failover)
            }
            None if moved_by_load => (Some(idx), Branch::NewKeyMinLoad),
            None => (Some(idx), Branch::NewKeyRing),
        }
    }

    fn select_worker_impl(
        &self,
        workers: &[Arc<dyn Worker>],
        info: &SelectWorkerInfo,
    ) -> (Option<usize>, Branch) {
        if workers.is_empty() {
            return (None, Branch::NoHealthyWorkers);
        }

        let target_worker = extract_target_worker(info.headers);
        let routing_key = extract_routing_key(info.headers);

        // Priority 1: X-SMG-Target-Worker - direct routing by worker index
        // O(1) parse + O(1) bounds check + O(1) health check
        if let Some(idx_str) = target_worker {
            if let Ok(idx) = idx_str.parse::<usize>() {
                if idx < workers.len() && workers[idx].is_healthy() {
                    return (Some(idx), Branch::TargetWorkerHit);
                }
            }
            return (None, Branch::TargetWorkerMiss);
        }

        if let Some(min_load) = &self.min_load {
            return Self::select_worker_min_load(min_load, workers, info, routing_key);
        }

        // Priority 2: X-SMG-Routing-Key - consistent hash routing (O(log n))
        if let Some(key) = routing_key {
            return match Self::find_by_consistent_hash(workers, info, key) {
                Some(idx) => (Some(idx), Branch::RoutingKeyHit),
                None => (None, Branch::NoHealthyWorkers),
            };
        }

        // Priority 3: Implicit routing key from stable headers (session affinity)
        let implicit_key = info.headers.and_then(|h| {
            h.get("authorization")
                .or_else(|| h.get("x-forwarded-for"))
                .or_else(|| h.get("cookie"))
                .and_then(|v| v.to_str().ok())
                .filter(|s| !s.is_empty())
        });

        if let Some(key) = implicit_key {
            return match Self::find_by_consistent_hash(workers, info, key) {
                Some(idx) => (Some(idx), Branch::RoutingKeyHit),
                None => (None, Branch::NoHealthyWorkers),
            };
        }

        // Fallback: random selection (truly anonymous client)
        let healthy_count = workers.iter().filter(|w| w.is_healthy()).count();
        if healthy_count == 0 {
            return (None, Branch::NoHealthyWorkers);
        }

        let random_healthy_idx = rand::rng().random_range(0..healthy_count);
        let idx = workers
            .iter()
            .enumerate()
            .filter(|(_, w)| w.is_healthy())
            .nth(random_healthy_idx)
            .map(|(i, _)| i)
            .unwrap();

        (Some(idx), Branch::RandomFallback)
    }
}

#[async_trait]
impl LoadBalancingPolicy for ConsistentHashingPolicy {
    async fn select_worker(
        &self,
        workers: &[Arc<dyn Worker>],
        info: &SelectWorkerInfo<'_>,
    ) -> Option<usize> {
        let (result, branch) = self.select_worker_impl(workers, info);
        Metrics::record_worker_consistent_hashing_policy_branch(branch.as_str());
        result
    }

    fn name(&self) -> &'static str {
        "consistent_hashing"
    }

    fn needs_load_tracking(&self) -> bool {
        self.min_load.is_some()
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use super::*;
    use crate::core::{BasicWorkerBuilder, HashRing, WorkerType};

    fn headers_with_routing_key(key: &str) -> http::HeaderMap {
        let mut headers = http::HeaderMap::new();
        headers.insert("x-smg-routing-key", key.parse().unwrap());
        headers
    }

    fn headers_with_target_worker(idx: usize) -> http::HeaderMap {
        let mut headers = http::HeaderMap::new();
        headers.insert("x-smg-target-worker", idx.to_string().parse().unwrap());
        headers
    }

    fn create_workers(urls: &[&str]) -> Vec<Arc<dyn Worker>> {
        urls.iter()
            .map(|url| {
                Arc::new(
                    BasicWorkerBuilder::new(*url)
                        .worker_type(WorkerType::Regular)
                        .build(),
                ) as Arc<dyn Worker>
            })
            .collect()
    }

    #[tokio::test]
    async fn test_consistent_routing() {
        let policy = ConsistentHashingPolicy::new();
        let workers = create_workers(&["http://w1:8000", "http://w2:8000", "http://w3:8000"]);

        let headers = headers_with_routing_key("user-123");
        let info = SelectWorkerInfo {
            headers: Some(&headers),
            ..Default::default()
        };

        let (first_result, _) = policy.select_worker_impl(&workers, &info);
        let first_idx = first_result.unwrap();

        // Same key should always route to same worker
        for _ in 0..10 {
            let (result, branch) = policy.select_worker_impl(&workers, &info);
            assert_eq!(result, Some(first_idx));
            assert_eq!(branch, Branch::RoutingKeyHit);
        }
    }

    #[tokio::test]
    async fn test_different_keys_distribute() {
        let policy = ConsistentHashingPolicy::new();
        let workers = create_workers(&["http://w1:8000", "http://w2:8000", "http://w3:8000"]);

        let mut distribution = HashMap::new();
        for i in 0..100 {
            let headers = headers_with_routing_key(&format!("user-{}", i));
            let info = SelectWorkerInfo {
                headers: Some(&headers),
                ..Default::default()
            };
            let (result, _) = policy.select_worker_impl(&workers, &info);
            *distribution.entry(result.unwrap()).or_insert(0) += 1;
        }

        assert!(distribution.len() > 1, "Should distribute across workers");
    }

    #[tokio::test]
    async fn test_target_worker_hit() {
        let policy = ConsistentHashingPolicy::new();
        let workers = create_workers(&["http://w1:8000", "http://w2:8000"]);

        let headers = headers_with_target_worker(1);
        let info = SelectWorkerInfo {
            headers: Some(&headers),
            ..Default::default()
        };

        let (result, branch) = policy.select_worker_impl(&workers, &info);
        assert_eq!(result, Some(1));
        assert_eq!(branch, Branch::TargetWorkerHit);
    }

    #[tokio::test]
    async fn test_target_worker_miss_out_of_bounds() {
        let policy = ConsistentHashingPolicy::new();
        let workers = create_workers(&["http://w1:8000", "http://w2:8000"]);

        let headers = headers_with_target_worker(5); // Out of bounds
        let info = SelectWorkerInfo {
            headers: Some(&headers),
            ..Default::default()
        };

        let (result, branch) = policy.select_worker_impl(&workers, &info);
        assert_eq!(result, None);
        assert_eq!(branch, Branch::TargetWorkerMiss);
    }

    #[tokio::test]
    async fn test_target_worker_miss_unhealthy() {
        let policy = ConsistentHashingPolicy::new();
        let workers = create_workers(&["http://w1:8000", "http://w2:8000"]);
        workers[1].set_healthy(false);

        let headers = headers_with_target_worker(1);
        let info = SelectWorkerInfo {
            headers: Some(&headers),
            ..Default::default()
        };

        let (result, branch) = policy.select_worker_impl(&workers, &info);
        assert_eq!(result, None);
        assert_eq!(branch, Branch::TargetWorkerMiss);
    }

    #[tokio::test]
    async fn test_target_worker_priority_over_routing_key() {
        let policy = ConsistentHashingPolicy::new();
        let workers = create_workers(&["http://w1:8000", "http://w2:8000"]);

        let mut headers = http::HeaderMap::new();
        headers.insert("x-smg-target-worker", "1".parse().unwrap());
        headers.insert("x-smg-routing-key", "some-key".parse().unwrap());

        let info = SelectWorkerInfo {
            headers: Some(&headers),
            ..Default::default()
        };

        let (result, branch) = policy.select_worker_impl(&workers, &info);
        assert_eq!(result, Some(1));
        assert_eq!(branch, Branch::TargetWorkerHit);
    }

    #[tokio::test]
    async fn test_fallback_random_distribution() {
        let policy = ConsistentHashingPolicy::new();
        let workers = create_workers(&["http://w1:8000", "http://w2:8000", "http://w3:8000"]);

        // Without routing headers, should distribute randomly across workers
        let mut distribution = HashMap::new();
        for _ in 0..100 {
            let info = SelectWorkerInfo::default();
            let (result, branch) = policy.select_worker_impl(&workers, &info);
            assert!(result.is_some());
            assert_eq!(branch, Branch::RandomFallback);
            *distribution.entry(result.unwrap()).or_insert(0) += 1;
        }

        // Should distribute across multiple workers (not always same one)
        assert!(
            distribution.len() > 1,
            "Random fallback should distribute across workers"
        );
    }

    #[tokio::test]
    async fn test_no_healthy_workers() {
        let policy = ConsistentHashingPolicy::new();
        let workers = create_workers(&["http://w1:8000"]);
        workers[0].set_healthy(false);

        let headers = headers_with_routing_key("test");
        let info = SelectWorkerInfo {
            headers: Some(&headers),
            ..Default::default()
        };

        let (result, branch) = policy.select_worker_impl(&workers, &info);
        assert_eq!(result, None);
        assert_eq!(branch, Branch::NoHealthyWorkers);
    }

    #[tokio::test]
    async fn test_empty_workers() {
        let policy = ConsistentHashingPolicy::new();
        let workers: Vec<Arc<dyn Worker>> = vec![];

        let info = SelectWorkerInfo::default();
        let (result, branch) = policy.select_worker_impl(&workers, &info);
        assert_eq!(result, None);
        assert_eq!(branch, Branch::NoHealthyWorkers);
    }

    #[tokio::test]
    async fn test_consistent_hash_minimal_redistribution() {
        // Test that consistent hashing moves fewer keys than random redistribution
        let policy = ConsistentHashingPolicy::new();
        let workers = create_workers(&[
            "http://w0:8000",
            "http://w1:8000",
            "http://w2:8000",
            "http://w3:8000",
        ]);
        let ring = Arc::new(HashRing::new(&workers));

        // Record which worker each key routes to with all workers healthy
        let mut key_to_worker_before: HashMap<String, usize> = HashMap::new();
        for i in 0..100 {
            let key = format!("user-{}", i);
            let headers = headers_with_routing_key(&key);
            let info = SelectWorkerInfo {
                headers: Some(&headers),
                hash_ring: Some(ring.clone()),
                ..Default::default()
            };
            let (result, _) = policy.select_worker_impl(&workers, &info);
            key_to_worker_before.insert(key, result.unwrap());
        }

        // Mark worker 1 as unhealthy
        workers[1].set_healthy(false);

        // Record new routing and count how many keys moved
        let mut moved_count = 0;
        for i in 0..100 {
            let key = format!("user-{}", i);
            let headers = headers_with_routing_key(&key);
            let info = SelectWorkerInfo {
                headers: Some(&headers),
                hash_ring: Some(ring.clone()),
                ..Default::default()
            };
            let (result, _) = policy.select_worker_impl(&workers, &info);
            let new_worker = result.unwrap();
            let old_worker = key_to_worker_before[&key];

            if new_worker != old_worker {
                moved_count += 1;
            }
        }

        // With consistent hashing, approximately 1/N keys should move (N = worker count)
        // Random redistribution would move approximately (N-1)/N = 75% of keys
        // Verify we're significantly better than random (< 50% moved)
        let keys_on_failed_worker = key_to_worker_before.values().filter(|&&w| w == 1).count();
        assert!(
            moved_count <= keys_on_failed_worker + 5,
            "Consistent hashing should only move keys from failed worker (+small variance). \
             Expected ~{}, got {}",
            keys_on_failed_worker,
            moved_count
        );
        assert!(
            moved_count < 50,
            "Consistent hashing should move fewer than 50% of keys (random would move ~75%), got {}%",
            moved_count
        );
    }

    #[tokio::test]
    async fn test_routing_key_failover_and_recovery() {
        // Test that when a worker fails, keys move to another worker,
        // and when it recovers, keys return to the original worker
        let policy = ConsistentHashingPolicy::new();
        let workers = create_workers(&["http://w0:8000", "http://w1:8000", "http://w2:8000"]);
        let ring = Arc::new(HashRing::new(&workers));

        // Find which worker a key routes to when all are healthy
        let test_key = "session-abc-123";
        let headers = headers_with_routing_key(test_key);
        let info = SelectWorkerInfo {
            headers: Some(&headers),
            hash_ring: Some(ring.clone()),
            ..Default::default()
        };
        let (result, _) = policy.select_worker_impl(&workers, &info);
        let original_idx = result.unwrap();

        // Mark that worker unhealthy
        workers[original_idx].set_healthy(false);

        // Key should now route to a different healthy worker
        let (failover_result, _) = policy.select_worker_impl(&workers, &info);
        let failover_idx = failover_result.unwrap();
        assert_ne!(
            failover_idx, original_idx,
            "Should failover to different worker"
        );
        assert!(
            workers[failover_idx].is_healthy(),
            "Failover target should be healthy"
        );

        // Failover should be consistent
        for _ in 0..5 {
            let (result, _) = policy.select_worker_impl(&workers, &info);
            assert_eq!(result, Some(failover_idx), "Failover should be consistent");
        }

        // Recover the original worker
        workers[original_idx].set_healthy(true);

        // Key should route back to original worker
        let (recovered_result, _) = policy.select_worker_impl(&workers, &info);
        assert_eq!(
            recovered_result,
            Some(original_idx),
            "Should return to original worker after recovery"
        );
    }

    #[tokio::test]
    async fn test_empty_routing_key_uses_fallback() {
        let policy = ConsistentHashingPolicy::new();
        let workers = create_workers(&["http://w1:8000", "http://w2:8000"]);

        let headers = headers_with_routing_key("");
        let info = SelectWorkerInfo {
            headers: Some(&headers),
            ..Default::default()
        };

        let (result, branch) = policy.select_worker_impl(&workers, &info);
        assert!(result.is_some());
        assert_eq!(branch, Branch::RandomFallback);
    }

    #[tokio::test]
    async fn test_policy_name() {
        let policy = ConsistentHashingPolicy::new();
        assert_eq!(policy.name(), "consistent_hashing");
    }

    // min_load assignment mode

    fn min_load_policy(load_factor: f64) -> ConsistentHashingPolicy {
        ConsistentHashingPolicy::with_config(ConsistentHashingConfig {
            assignment_mode: ManualAssignmentMode::MinLoad,
            load_factor,
            eviction_interval_secs: 0,
            max_idle_secs: 0,
        })
    }

    fn create_workers_with_ring(count: usize) -> (Vec<Arc<dyn Worker>>, Arc<HashRing>) {
        let urls: Vec<String> = (0..count).map(|i| format!("http://w{}:8000", i)).collect();
        let urls: Vec<&str> = urls.iter().map(String::as_str).collect();
        let workers = create_workers(&urls);
        let ring = Arc::new(HashRing::new(&workers));
        (workers, ring)
    }

    fn set_load(worker: &Arc<dyn Worker>, load: usize) {
        worker.reset_load();
        for _ in 0..load {
            worker.increment_load();
        }
    }

    fn route(
        policy: &ConsistentHashingPolicy,
        workers: &[Arc<dyn Worker>],
        ring: &Arc<HashRing>,
        key: &str,
    ) -> (usize, Branch) {
        let headers = headers_with_routing_key(key);
        let info = SelectWorkerInfo {
            headers: Some(&headers),
            hash_ring: Some(ring.clone()),
            ..Default::default()
        };
        let (result, branch) = policy.select_worker_impl(workers, &info);
        (result.unwrap(), branch)
    }

    /// The worker the stateless ring picks for `key` among the healthy workers
    fn ring_target(workers: &[Arc<dyn Worker>], ring: &Arc<HashRing>, key: &str) -> usize {
        route(&ConsistentHashingPolicy::new(), workers, ring, key).0
    }

    fn assigned_keys(policy: &ConsistentHashingPolicy, worker: &Arc<dyn Worker>) -> usize {
        let assignments = policy.min_load.as_ref().unwrap().assignments.lock();
        assignments
            .keys_per_worker
            .get(worker.url())
            .copied()
            .unwrap_or(0)
    }

    #[tokio::test]
    async fn test_without_min_load_is_the_stateless_ring() {
        let (workers, ring) = create_workers_with_ring(4);

        for assignment_mode in [ManualAssignmentMode::Random, ManualAssignmentMode::MinGroup] {
            let policy = ConsistentHashingPolicy::with_config(ConsistentHashingConfig {
                assignment_mode,
                ..Default::default()
            });
            assert!(policy.min_load.is_none());
            assert!(!policy.needs_load_tracking());

            // Load does not matter: every key is on its ring target
            for (i, worker) in workers.iter().enumerate() {
                set_load(worker, i * 20);
            }
            for i in 0..100 {
                let key = format!("seq-{}", i);
                assert_eq!(
                    route(&policy, &workers, &ring, &key),
                    (ring_target(&workers, &ring, &key), Branch::RoutingKeyHit)
                );
            }
        }
    }

    #[tokio::test]
    async fn test_min_load_key_stays_on_its_worker_across_load_changes() {
        let policy = min_load_policy(1.25);
        assert!(policy.needs_load_tracking());
        let (workers, ring) = create_workers_with_ring(4);

        let keys: Vec<String> = (0..50).map(|i| format!("seq-{}", i)).collect();
        let assigned: Vec<usize> = keys
            .iter()
            .map(|key| {
                let (idx, _) = route(&policy, &workers, &ring, key);
                workers[idx].increment_load();
                idx
            })
            .collect();

        // Whatever the loads become, a known key keeps its worker
        for round in 0..20 {
            for (i, worker) in workers.iter().enumerate() {
                set_load(worker, (round * 7 + i * 13) % 50);
            }
            for (key, &idx) in keys.iter().zip(&assigned) {
                assert_eq!(
                    route(&policy, &workers, &ring, key),
                    (idx, Branch::AssignedHit)
                );
            }
        }

        let total: usize = workers.iter().map(|w| assigned_keys(&policy, w)).sum();
        assert_eq!(total, keys.len());
    }

    #[tokio::test]
    async fn test_min_load_new_key_takes_ring_target_when_not_overloaded() {
        let (workers, ring) = create_workers_with_ring(4);

        for load in [0, 8] {
            let policy = min_load_policy(1.25);
            for worker in &workers {
                set_load(worker, load);
            }
            for i in 0..100 {
                let key = format!("seq-{}", i);
                assert_eq!(
                    route(&policy, &workers, &ring, &key),
                    (ring_target(&workers, &ring, &key), Branch::NewKeyRing)
                );
            }
        }
    }

    #[tokio::test]
    async fn test_min_load_new_key_leaves_overloaded_ring_target() {
        let policy = min_load_policy(1.25);
        let (workers, ring) = create_workers_with_ring(4);
        let key = "seq-overload";
        let target = ring_target(&workers, &ring, key);
        let least_loaded = (target + 2) % 4;

        for (i, worker) in workers.iter().enumerate() {
            let load = if i == target {
                10
            } else if i == least_loaded {
                2
            } else {
                3
            };
            set_load(worker, load);
        }
        assert_eq!(
            route(&policy, &workers, &ring, key),
            (least_loaded, Branch::NewKeyMinLoad)
        );

        // The choice is recorded: the key does not go back once its ring target is free
        set_load(&workers[target], 0);
        assert_eq!(
            route(&policy, &workers, &ring, key),
            (least_loaded, Branch::AssignedHit)
        );
    }

    #[tokio::test]
    async fn test_min_load_load_factor_threshold() {
        let (workers, ring) = create_workers_with_ring(4);
        let target = ring_target(&workers, &ring, "seq-threshold");

        // The other workers hold 2 requests each; the average counts the incoming request
        let route_with_target_load = |load_factor: f64, target_load: usize| {
            for (i, worker) in workers.iter().enumerate() {
                set_load(worker, if i == target { target_load } else { 2 });
            }
            route(
                &min_load_policy(load_factor),
                &workers,
                &ring,
                "seq-threshold",
            )
        };

        // 4 <= (6 + 4 + 1) / 4 * 1.5 = 4.125
        assert_eq!(route_with_target_load(1.5, 4), (target, Branch::NewKeyRing));
        // 5 > (6 + 5 + 1) / 4 * 1.5 = 4.5
        let (idx, branch) = route_with_target_load(1.5, 5);
        assert_ne!(idx, target);
        assert_eq!(branch, Branch::NewKeyMinLoad);
        // A larger factor keeps the same key on its ring target
        assert_eq!(route_with_target_load(2.0, 5), (target, Branch::NewKeyRing));
    }

    #[tokio::test]
    async fn test_min_load_least_loaded_ties_follow_the_ring() {
        let policy = min_load_policy(1.25);
        let (workers, ring) = create_workers_with_ring(6);

        for i in 0..50 {
            let key = format!("seq-{}", i);
            let target = ring_target(&workers, &ring, &key);
            for (j, worker) in workers.iter().enumerate() {
                set_load(worker, if j == target { 10 } else { 1 });
            }

            // The first least loaded worker in ring order: where the ring sends the key
            // once the overloaded target is out
            workers[target].set_healthy(false);
            let next_in_ring = ring_target(&workers, &ring, &key);
            workers[target].set_healthy(true);

            assert_eq!(
                route(&policy, &workers, &ring, &key),
                (next_in_ring, Branch::NewKeyMinLoad)
            );
        }
    }

    #[tokio::test]
    async fn test_min_load_no_routing_key_goes_to_least_loaded() {
        let policy = min_load_policy(1.25);
        let (workers, ring) = create_workers_with_ring(4);
        for (worker, load) in workers.iter().zip([5, 3, 1, 4]) {
            set_load(worker, load);
        }

        let no_headers = SelectWorkerInfo {
            hash_ring: Some(ring.clone()),
            ..Default::default()
        };
        // Authorization is an implicit routing key of the stateless ring only
        let mut headers = http::HeaderMap::new();
        headers.insert("authorization", "Bearer token".parse().unwrap());
        let implicit_key = SelectWorkerInfo {
            headers: Some(&headers),
            hash_ring: Some(ring.clone()),
            ..Default::default()
        };

        for _ in 0..20 {
            for info in [&no_headers, &implicit_key] {
                assert_eq!(
                    policy.select_worker_impl(&workers, info),
                    (Some(2), Branch::NoKeyMinLoad)
                );
            }
        }

        workers[2].set_healthy(false);
        assert_eq!(
            policy.select_worker_impl(&workers, &no_headers),
            (Some(1), Branch::NoKeyMinLoad)
        );
        let assignments = policy.min_load.as_ref().unwrap().assignments.lock();
        assert!(assignments.by_key.is_empty());
    }

    #[tokio::test]
    async fn test_min_load_failover_moves_key_for_good() {
        let policy = min_load_policy(1.25);
        let (workers, ring) = create_workers_with_ring(4);
        let key = "seq-failover";

        let (original, branch) = route(&policy, &workers, &ring, key);
        assert_eq!(branch, Branch::NewKeyRing);

        // Deterministic: the next healthy worker in ring order
        workers[original].set_healthy(false);
        let failover = ring_target(&workers, &ring, key);
        assert_ne!(failover, original);
        assert_eq!(
            route(&policy, &workers, &ring, key),
            (failover, Branch::Failover)
        );
        assert_eq!(
            route(&policy, &workers, &ring, key),
            (failover, Branch::AssignedHit)
        );

        // The key stays on its new worker after the old one recovers
        workers[original].set_healthy(true);
        for _ in 0..5 {
            assert_eq!(
                route(&policy, &workers, &ring, key),
                (failover, Branch::AssignedHit)
            );
        }
        assert_eq!(assigned_keys(&policy, &workers[original]), 0);
        assert_eq!(assigned_keys(&policy, &workers[failover]), 1);
    }

    #[tokio::test]
    async fn test_min_load_failover_when_worker_is_filtered_out_or_circuit_open() {
        let policy = min_load_policy(1.25);
        let (workers, ring) = create_workers_with_ring(4);

        // The HTTP router passes only the available workers
        let (original, _) = route(&policy, &workers, &ring, "seq-filtered");
        let available: Vec<Arc<dyn Worker>> = workers
            .iter()
            .filter(|w| w.url() != workers[original].url())
            .cloned()
            .collect();
        let (idx, branch) = route(&policy, &available, &ring, "seq-filtered");
        assert_eq!(branch, Branch::Failover);
        let failover_url = available[idx].url().to_string();
        let (idx, branch) = route(&policy, &workers, &ring, "seq-filtered");
        assert_eq!(branch, Branch::AssignedHit);
        assert_eq!(workers[idx].url(), failover_url);

        let (original, _) = route(&policy, &workers, &ring, "seq-circuit");
        workers[original].circuit_breaker().force_open();
        let (failover, branch) = route(&policy, &workers, &ring, "seq-circuit");
        assert_ne!(failover, original);
        assert_eq!(branch, Branch::Failover);
    }

    #[tokio::test]
    async fn test_min_load_failover_leaves_overloaded_worker() {
        let policy = min_load_policy(1.25);
        let (workers, ring) = create_workers_with_ring(4);
        let key = "seq-failover-overload";

        let (original, _) = route(&policy, &workers, &ring, key);
        workers[original].set_healthy(false);
        let next_in_ring = ring_target(&workers, &ring, key);
        let least_loaded = (0..4)
            .find(|&i| i != original && i != next_in_ring)
            .unwrap();
        for (i, worker) in workers.iter().enumerate() {
            set_load(worker, if i == least_loaded { 1 } else { 10 });
        }

        assert_eq!(
            route(&policy, &workers, &ring, key),
            (least_loaded, Branch::Failover)
        );
    }

    #[tokio::test]
    async fn test_min_load_no_healthy_workers() {
        let policy = min_load_policy(1.25);
        let (workers, ring) = create_workers_with_ring(2);
        route(&policy, &workers, &ring, "seq-0");
        workers[0].set_healthy(false);
        workers[1].set_healthy(false);

        let headers = headers_with_routing_key("seq-0");
        let info = SelectWorkerInfo {
            headers: Some(&headers),
            hash_ring: Some(ring.clone()),
            ..Default::default()
        };
        assert_eq!(
            policy.select_worker_impl(&workers, &info),
            (None, Branch::NoHealthyWorkers)
        );
        // The key keeps its assignment for when its worker is back
        workers[0].set_healthy(true);
        workers[1].set_healthy(true);
        assert_eq!(
            policy.select_worker_impl(&workers, &info).1,
            Branch::AssignedHit
        );
    }

    #[tokio::test]
    async fn test_min_load_target_worker_header_bypasses_assignment() {
        let policy = min_load_policy(1.25);
        let (workers, ring) = create_workers_with_ring(4);
        let key = "seq-target";
        let (assigned, _) = route(&policy, &workers, &ring, key);
        let other = (assigned + 1) % 4;

        let mut headers = headers_with_routing_key(key);
        headers.insert("x-smg-target-worker", other.to_string().parse().unwrap());
        let info = SelectWorkerInfo {
            headers: Some(&headers),
            hash_ring: Some(ring.clone()),
            ..Default::default()
        };
        assert_eq!(
            policy.select_worker_impl(&workers, &info),
            (Some(other), Branch::TargetWorkerHit)
        );

        // The recorded worker of the key is untouched
        assert_eq!(
            route(&policy, &workers, &ring, key),
            (assigned, Branch::AssignedHit)
        );
        assert_eq!(assigned_keys(&policy, &workers[other]), 0);
    }

    #[tokio::test]
    async fn test_min_load_640_keys_over_16_workers() {
        const WORKERS: usize = 16;
        const KEYS: usize = 640;
        let policy = min_load_policy(1.25);
        let (workers, ring) = create_workers_with_ring(WORKERS);

        // 640 sequences start at once: each first request is still running when the next
        // one arrives
        let keys: Vec<String> = (0..KEYS).map(|i| format!("seq-{}", i)).collect();
        let mut on_ring_target = 0;
        let assigned: Vec<usize> = keys
            .iter()
            .map(|key| {
                let (idx, branch) = route(&policy, &workers, &ring, key);
                assert!(matches!(branch, Branch::NewKeyRing | Branch::NewKeyMinLoad));
                if branch == Branch::NewKeyRing {
                    assert_eq!(idx, ring_target(&workers, &ring, key));
                    on_ring_target += 1;
                }
                workers[idx].increment_load();
                idx
            })
            .collect();

        // Spread: a worker takes a new key only while its load is within
        // average * load_factor, and the average ends at 640 / 16 = 40
        let keys_per_worker: Vec<usize> =
            workers.iter().map(|w| assigned_keys(&policy, w)).collect();
        assert_eq!(keys_per_worker.iter().sum::<usize>(), KEYS);
        for (worker, &count) in workers.iter().zip(&keys_per_worker) {
            assert_eq!(count, worker.load());
        }
        let max = *keys_per_worker.iter().max().unwrap();
        let min = *keys_per_worker.iter().min().unwrap();
        assert!(max <= 51, "keys per worker: {:?}", keys_per_worker);
        assert!(min >= 25, "keys per worker: {:?}", keys_per_worker);
        // The ring still places most keys
        assert!(
            on_ring_target > KEYS / 2,
            "on ring target: {}",
            on_ring_target
        );

        // State: later requests of every key, in any order and under any load, reach
        // the worker of the first request
        for round in 0..5 {
            for (i, worker) in workers.iter().enumerate() {
                set_load(worker, (round * 11 + i * 17) % 80);
            }
            for (key, &idx) in keys.iter().zip(&assigned).rev() {
                assert_eq!(
                    route(&policy, &workers, &ring, key),
                    (idx, Branch::AssignedHit)
                );
            }
        }
        let assignments = policy.min_load.as_ref().unwrap().assignments.lock();
        assert_eq!(assignments.by_key.len(), KEYS);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 8)]
    async fn test_min_load_concurrent_requests_of_a_key_agree() {
        const WORKERS: usize = 16;
        const KEYS: usize = 640;
        let policy = Arc::new(min_load_policy(1.25));
        let (workers, ring) = create_workers_with_ring(WORKERS);
        let workers = Arc::new(workers);

        // Four requests per key race on eight threads
        let handles: Vec<_> = (0..KEYS * 4)
            .map(|i| {
                let policy = Arc::clone(&policy);
                let workers = Arc::clone(&workers);
                let ring = Arc::clone(&ring);
                tokio::spawn(async move {
                    let key = format!("seq-{}", i % KEYS);
                    let (idx, _) = route(&policy, &workers, &ring, &key);
                    workers[idx].increment_load();
                    (key, idx)
                })
            })
            .collect();

        let mut worker_of_key: HashMap<String, usize> = HashMap::new();
        for handle in handles {
            let (key, idx) = handle.await.unwrap();
            assert_eq!(*worker_of_key.entry(key).or_insert(idx), idx);
        }
        assert_eq!(worker_of_key.len(), KEYS);

        let total: usize = workers.iter().map(|w| assigned_keys(&policy, w)).sum();
        assert_eq!(total, KEYS);
    }

    #[tokio::test]
    async fn test_min_load_idle_key_eviction() {
        let policy = min_load_policy(1.25);
        let (workers, ring) = create_workers_with_ring(4);
        // max_idle_secs = 0: no eviction task, a key is never dropped
        assert!(policy.min_load.as_ref().unwrap()._eviction_task.is_none());

        for i in 0..20 {
            route(&policy, &workers, &ring, &format!("seq-{}", i));
        }
        let assignments = &policy.min_load.as_ref().unwrap().assignments;
        assert_eq!(assignments.lock().evict_idle(Duration::from_secs(3600)), 0);
        assert_eq!(assignments.lock().by_key.len(), 20);

        assert_eq!(assignments.lock().evict_idle(Duration::ZERO), 20);
        assert!(assignments.lock().by_key.is_empty());
        for worker in &workers {
            assert_eq!(assigned_keys(&policy, worker), 0);
        }

        let policy = ConsistentHashingPolicy::with_config(ConsistentHashingConfig {
            assignment_mode: ManualAssignmentMode::MinLoad,
            ..Default::default()
        });
        assert!(policy.min_load.as_ref().unwrap()._eviction_task.is_some());
    }
}
