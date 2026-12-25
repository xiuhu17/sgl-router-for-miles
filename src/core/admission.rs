//! Per-worker admission control.
//!
//! Bounds the requests the router has in flight on each worker and queues the rest inside the
//! router, so that a worker never holds more than its limit however many clients are connected.
//!
//! Each worker has two FIFO queues. A request recognised as a later turn of a session
//! ([`AdmissionClass::Continuation`]) leaves ahead of every first turn ([`AdmissionClass::First`]),
//! because the worker still holds that session's prefix.
//!
//! A slot is handed straight from the request that frees it to the request at the head of the
//! queue: nothing else is woken, and a request that arrives in between cannot take it.

use std::{
    collections::BTreeMap,
    sync::Arc,
    time::{Duration, Instant},
};

use axum::{http::StatusCode, response::Response};
use dashmap::DashMap;
use parking_lot::Mutex;
use tokio::sync::oneshot;

use crate::{
    config::types::{AdmissionPriorityMode, RouterConfig},
    observability::metrics::Metrics,
    routers::error,
};

/// Error code of the response to a request that found its worker's queue full.
pub const ADMISSION_QUEUE_FULL: &str = "admission_queue_full";
/// Error code of the response to a request that waited in its worker's queue for too long.
pub const ADMISSION_QUEUE_TIMEOUT: &str = "admission_queue_timeout";

/// Which of a worker's two queues a request waits in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AdmissionClass {
    /// A later turn of a session; leaves the queue ahead of every first turn.
    Continuation,
    /// Any other request.
    First,
}

impl AdmissionClass {
    const COUNT: usize = 2;

    fn index(self) -> usize {
        match self {
            AdmissionClass::Continuation => 0,
            AdmissionClass::First => 1,
        }
    }

    /// The value of the `class` metric label.
    pub fn as_str(self) -> &'static str {
        match self {
            AdmissionClass::Continuation => "continuation",
            AdmissionClass::First => "first",
        }
    }
}

/// Why a request was not admitted.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AdmissionRejection {
    /// The worker's queue already held `admission_queue_size` requests.
    QueueFull,
    /// The request waited for `admission_queue_timeout_secs` without getting a slot.
    Timeout,
}

/// Marks a response as an admission rejection, in its extensions.
///
/// The statuses of such responses (429, 408) are among those the router retries; a rejected
/// request must not be retried, since a retry would only rejoin the back of the same queue.
#[derive(Debug, Clone, Copy)]
struct AdmissionRejectionMarker;

impl AdmissionRejection {
    fn reason(self) -> &'static str {
        match self {
            AdmissionRejection::QueueFull => "queue_full",
            AdmissionRejection::Timeout => "timeout",
        }
    }

    /// The response to send to the client.
    pub fn into_response(self) -> Response {
        let mut response = match self {
            AdmissionRejection::QueueFull => error::create_error(
                StatusCode::TOO_MANY_REQUESTS,
                ADMISSION_QUEUE_FULL,
                "The admission queue of the selected worker is full",
            ),
            AdmissionRejection::Timeout => error::create_error(
                StatusCode::REQUEST_TIMEOUT,
                ADMISSION_QUEUE_TIMEOUT,
                "The request waited too long in the admission queue of the selected worker",
            ),
        };
        response.extensions_mut().insert(AdmissionRejectionMarker);
        response
    }

    /// Whether `response` came from [`AdmissionRejection::into_response`].
    pub fn is_rejection<B>(response: &Response<B>) -> bool {
        response
            .extensions()
            .get::<AdmissionRejectionMarker>()
            .is_some()
    }
}

/// One of a worker's slots, held from admission until the request's response body ends.
///
/// Dropping it hands the slot to the request at the head of the worker's queue, or frees it.
pub struct AdmissionPermit {
    /// `None` once the slot was passed on by other means than dropping this permit.
    gate: Option<Arc<WorkerGate>>,
}

impl AdmissionPermit {
    fn new(gate: Arc<WorkerGate>) -> Self {
        Self { gate: Some(gate) }
    }
}

impl Drop for AdmissionPermit {
    fn drop(&mut self) {
        if let Some(gate) = self.gate.take() {
            gate.release();
        }
    }
}

impl std::fmt::Debug for AdmissionPermit {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AdmissionPermit")
            .field("worker", &self.gate.as_ref().map(|gate| &gate.worker))
            .finish()
    }
}

/// The requests of one worker: how many hold a slot, and the ones waiting for one.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AdmissionSnapshot {
    pub in_flight: usize,
    pub queued_continuation: usize,
    pub queued_first: usize,
}

struct GateState {
    in_flight: usize,
    next_seq: u64,
    /// Waiting requests per class, keyed by arrival order: the first entry is the head.
    /// A map rather than a deque so that a request that gives up leaves in O(log n).
    queues: [BTreeMap<u64, oneshot::Sender<AdmissionPermit>>; AdmissionClass::COUNT],
}

impl GateState {
    fn queued(&self) -> usize {
        self.queues.iter().map(BTreeMap::len).sum()
    }
}

struct WorkerGate {
    worker: String,
    max_inflight: usize,
    queue_size: usize,
    state: Mutex<GateState>,
}

impl WorkerGate {
    fn new(worker: &str, max_inflight: usize, queue_size: usize) -> Self {
        Self {
            worker: worker.to_string(),
            max_inflight,
            queue_size,
            state: Mutex::new(GateState {
                in_flight: 0,
                next_seq: 0,
                queues: [BTreeMap::new(), BTreeMap::new()],
            }),
        }
    }

    /// Publish the gauges. Called with the state locked, so that they change in the order the state
    /// does.
    fn publish(&self, state: &GateState) {
        Metrics::set_worker_admission_inflight(&self.worker, state.in_flight);
        for class in [AdmissionClass::Continuation, AdmissionClass::First] {
            Metrics::set_worker_admission_queued(
                &self.worker,
                class.as_str(),
                state.queues[class.index()].len(),
            );
        }
    }

    /// Give up a slot: to the longest-waiting continuation, else to the longest-waiting first turn,
    /// else free it.
    fn release(self: &Arc<Self>) {
        let mut state = self.state.lock();
        loop {
            let head = state
                .queues
                .iter_mut()
                .find_map(|queue| queue.pop_first().map(|(_, waiter)| waiter));
            let Some(waiter) = head else {
                state.in_flight -= 1;
                break;
            };
            match waiter.send(AdmissionPermit::new(self.clone())) {
                Ok(()) => break,
                // That request stopped waiting just now, so the slot is still ours to hand on.
                // Disarm the returned permit: dropping it as it is would release the slot again,
                // under the lock we hold.
                Err(mut permit) => permit.gate = None,
            }
        }
        self.publish(&state);
    }

    /// Take a request that stopped waiting out of its queue. A no-op once the request was handed a
    /// slot.
    fn leave(&self, class: AdmissionClass, seq: u64) {
        let mut state = self.state.lock();
        if state.queues[class.index()].remove(&seq).is_some() {
            self.publish(&state);
        }
    }
}

/// Removes a waiting request from its queue when its wait ends for any reason, including the client
/// disconnecting, which drops the future that waits.
struct QueueEntry<'a> {
    gate: &'a WorkerGate,
    class: AdmissionClass,
    seq: u64,
}

impl Drop for QueueEntry<'_> {
    fn drop(&mut self) {
        self.gate.leave(self.class, self.seq);
    }
}

/// Admission of every worker, each with the same limits.
pub struct AdmissionController {
    max_inflight: usize,
    queue_size: usize,
    queue_timeout: Duration,
    priority_mode: AdmissionPriorityMode,
    gates: DashMap<String, Arc<WorkerGate>>,
}

impl std::fmt::Debug for AdmissionController {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AdmissionController")
            .field("max_inflight", &self.max_inflight)
            .field("queue_size", &self.queue_size)
            .field("queue_timeout", &self.queue_timeout)
            .field("priority_mode", &self.priority_mode)
            .finish_non_exhaustive()
    }
}

impl AdmissionController {
    pub fn new(
        max_inflight: usize,
        queue_size: usize,
        queue_timeout: Duration,
        priority_mode: AdmissionPriorityMode,
    ) -> Self {
        Self {
            max_inflight,
            queue_size,
            queue_timeout,
            priority_mode,
            gates: DashMap::new(),
        }
    }

    /// The controller `config` asks for: none unless it sets `max_inflight_requests_per_worker`.
    pub fn from_config(config: &RouterConfig) -> Option<Arc<Self>> {
        let max_inflight = config.max_inflight_requests_per_worker?;
        Some(Arc::new(Self::new(
            max_inflight,
            config.admission_queue_size,
            Duration::from_secs(config.admission_queue_timeout_secs),
            config.admission_priority,
        )))
    }

    /// The queue a request with this `priority` in its body waits in.
    pub fn classify(&self, priority: Option<i32>) -> AdmissionClass {
        match self.priority_mode {
            AdmissionPriorityMode::Body if priority.is_some_and(|p| p > 0) => {
                AdmissionClass::Continuation
            }
            _ => AdmissionClass::First,
        }
    }

    fn gate(&self, worker: &str) -> Arc<WorkerGate> {
        if let Some(gate) = self.gates.get(worker) {
            return gate.clone();
        }
        self.gates
            .entry(worker.to_string())
            .or_insert_with(|| {
                Arc::new(WorkerGate::new(worker, self.max_inflight, self.queue_size))
            })
            .clone()
    }

    /// Take a slot of `worker`, waiting in its queue while it has none free.
    pub async fn acquire(
        &self,
        worker: &str,
        class: AdmissionClass,
    ) -> Result<AdmissionPermit, AdmissionRejection> {
        let gate = self.gate(worker);
        let start = Instant::now();

        let (entry, waiting) = {
            let mut state = gate.state.lock();
            // A freed slot always goes to the head of the queue, so a free slot means nobody waits.
            if state.in_flight < gate.max_inflight {
                state.in_flight += 1;
                gate.publish(&state);
                drop(state);
                Metrics::record_worker_admission_wait(worker, class.as_str(), Duration::ZERO);
                return Ok(AdmissionPermit::new(gate));
            }
            if state.queued() >= gate.queue_size {
                drop(state);
                return Err(Self::reject(worker, AdmissionRejection::QueueFull));
            }
            let seq = state.next_seq;
            state.next_seq += 1;
            let (sender, waiting) = oneshot::channel();
            state.queues[class.index()].insert(seq, sender);
            gate.publish(&state);
            (
                QueueEntry {
                    gate: &gate,
                    class,
                    seq,
                },
                waiting,
            )
        };

        // If the wait ends without the permit being taken out of `waiting` (timeout, or this future
        // dropped), a permit sent meanwhile is dropped with the channel, which hands the slot to
        // the next request.
        let admitted = tokio::time::timeout(self.queue_timeout, waiting).await;
        drop(entry);
        match admitted {
            Ok(Ok(permit)) => {
                Metrics::record_worker_admission_wait(worker, class.as_str(), start.elapsed());
                Ok(permit)
            }
            // The sender is only ever dropped by sending, so the channel cannot close empty.
            Ok(Err(_)) | Err(_) => Err(Self::reject(worker, AdmissionRejection::Timeout)),
        }
    }

    fn reject(worker: &str, rejection: AdmissionRejection) -> AdmissionRejection {
        Metrics::record_worker_admission_rejected(worker, rejection.reason());
        rejection
    }

    /// The state of `worker`'s admission; all zero for a worker no request was routed to yet.
    pub fn snapshot(&self, worker: &str) -> AdmissionSnapshot {
        match self.gates.get(worker) {
            Some(gate) => {
                let state = gate.state.lock();
                AdmissionSnapshot {
                    in_flight: state.in_flight,
                    queued_continuation: state.queues[AdmissionClass::Continuation.index()].len(),
                    queued_first: state.queues[AdmissionClass::First.index()].len(),
                }
            }
            None => AdmissionSnapshot {
                in_flight: 0,
                queued_continuation: 0,
                queued_first: 0,
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use futures_util::poll;

    use super::*;

    const WORKER: &str = "http://worker:8000";

    fn controller(
        max_inflight: usize,
        queue_size: usize,
        timeout_secs: u64,
    ) -> Arc<AdmissionController> {
        Arc::new(AdmissionController::new(
            max_inflight,
            queue_size,
            Duration::from_secs(timeout_secs),
            AdmissionPriorityMode::Body,
        ))
    }

    fn snapshot(
        in_flight: usize,
        queued_continuation: usize,
        queued_first: usize,
    ) -> AdmissionSnapshot {
        AdmissionSnapshot {
            in_flight,
            queued_continuation,
            queued_first,
        }
    }

    /// Queue a request on its own task; resolves to the permit once it is admitted.
    async fn queue(
        admission: &Arc<AdmissionController>,
        class: AdmissionClass,
    ) -> tokio::task::JoinHandle<Result<AdmissionPermit, AdmissionRejection>> {
        let before = admission.snapshot(WORKER);
        let admission_of_task = admission.clone();
        let handle = tokio::spawn(async move { admission_of_task.acquire(WORKER, class).await });
        // Let the task run up to its wait, so that requests queue in the order of the calls.
        while admission.snapshot(WORKER) == before && !handle.is_finished() {
            tokio::task::yield_now().await;
        }
        handle
    }

    #[test]
    fn classifies_by_the_priority_in_the_body() {
        let body = controller(1, 1, 1);
        assert_eq!(body.classify(Some(1)), AdmissionClass::Continuation);
        assert_eq!(body.classify(Some(7)), AdmissionClass::Continuation);
        assert_eq!(body.classify(Some(0)), AdmissionClass::First);
        assert_eq!(body.classify(Some(-1)), AdmissionClass::First);
        assert_eq!(body.classify(None), AdmissionClass::First);

        let none =
            AdmissionController::new(1, 1, Duration::from_secs(1), AdmissionPriorityMode::None);
        assert_eq!(none.classify(Some(1)), AdmissionClass::First);
        assert_eq!(none.classify(None), AdmissionClass::First);
    }

    #[test]
    fn config_without_a_limit_gives_no_controller() {
        let config = RouterConfig::default();
        assert!(AdmissionController::from_config(&config).is_none());

        let config = RouterConfig {
            max_inflight_requests_per_worker: Some(4),
            admission_queue_size: 9,
            admission_queue_timeout_secs: 5,
            admission_priority: AdmissionPriorityMode::Body,
            ..RouterConfig::default()
        };
        let admission = AdmissionController::from_config(&config).unwrap();
        assert_eq!(admission.max_inflight, 4);
        assert_eq!(admission.queue_size, 9);
        assert_eq!(admission.queue_timeout, Duration::from_secs(5));
        assert_eq!(admission.priority_mode, AdmissionPriorityMode::Body);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn in_flight_never_exceeds_the_limit() {
        const LIMIT: usize = 3;
        let admission = controller(LIMIT, 1000, 60);
        let in_flight = Arc::new(AtomicUsize::new(0));
        let max_in_flight = Arc::new(AtomicUsize::new(0));

        let tasks: Vec<_> = (0..200)
            .map(|i| {
                let admission = admission.clone();
                let in_flight = in_flight.clone();
                let max_in_flight = max_in_flight.clone();
                tokio::spawn(async move {
                    let class = if i % 2 == 0 {
                        AdmissionClass::First
                    } else {
                        AdmissionClass::Continuation
                    };
                    let permit = admission.acquire(WORKER, class).await.unwrap();
                    let now = in_flight.fetch_add(1, Ordering::SeqCst) + 1;
                    max_in_flight.fetch_max(now, Ordering::SeqCst);
                    tokio::time::sleep(Duration::from_millis(1)).await;
                    in_flight.fetch_sub(1, Ordering::SeqCst);
                    drop(permit);
                })
            })
            .collect();
        for task in tasks {
            task.await.unwrap();
        }

        assert_eq!(max_in_flight.load(Ordering::SeqCst), LIMIT);
        assert_eq!(admission.snapshot(WORKER), snapshot(0, 0, 0));
    }

    #[tokio::test]
    async fn workers_have_separate_slots() {
        let admission = controller(1, 0, 60);
        let _first = admission
            .acquire("http://a:1", AdmissionClass::First)
            .await
            .unwrap();
        let _second = admission
            .acquire("http://b:1", AdmissionClass::First)
            .await
            .unwrap();
        assert_eq!(admission.snapshot("http://a:1"), snapshot(1, 0, 0));
        assert_eq!(admission.snapshot("http://b:1"), snapshot(1, 0, 0));
        assert_eq!(
            admission
                .acquire("http://a:1", AdmissionClass::First)
                .await
                .unwrap_err(),
            AdmissionRejection::QueueFull
        );
    }

    #[tokio::test]
    async fn continuations_leave_first_and_each_class_in_arrival_order() {
        let admission = controller(1, 100, 60);
        let holder = admission
            .acquire(WORKER, AdmissionClass::First)
            .await
            .unwrap();

        let first_1 = queue(&admission, AdmissionClass::First).await;
        let continuation_1 = queue(&admission, AdmissionClass::Continuation).await;
        let first_2 = queue(&admission, AdmissionClass::First).await;
        let continuation_2 = queue(&admission, AdmissionClass::Continuation).await;
        assert_eq!(admission.snapshot(WORKER), snapshot(1, 2, 2));

        // Each release admits exactly the next request; nothing else gets through.
        drop(holder);
        let permit = continuation_1.await.unwrap().unwrap();
        assert_eq!(admission.snapshot(WORKER), snapshot(1, 1, 2));
        assert!(!continuation_2.is_finished() && !first_1.is_finished() && !first_2.is_finished());

        drop(permit);
        let permit = continuation_2.await.unwrap().unwrap();
        assert_eq!(admission.snapshot(WORKER), snapshot(1, 0, 2));
        assert!(!first_1.is_finished() && !first_2.is_finished());

        // A continuation that arrives now still leaves ahead of the first turns that waited longer.
        let continuation_3 = queue(&admission, AdmissionClass::Continuation).await;
        drop(permit);
        let permit = continuation_3.await.unwrap().unwrap();
        assert!(!first_1.is_finished() && !first_2.is_finished());

        drop(permit);
        let permit = first_1.await.unwrap().unwrap();
        assert!(!first_2.is_finished());

        drop(permit);
        let permit = first_2.await.unwrap().unwrap();
        assert_eq!(admission.snapshot(WORKER), snapshot(1, 0, 0));

        drop(permit);
        assert_eq!(admission.snapshot(WORKER), snapshot(0, 0, 0));
    }

    #[tokio::test]
    async fn a_full_queue_rejects_at_once() {
        let admission = controller(1, 2, 60);
        let _holder = admission
            .acquire(WORKER, AdmissionClass::First)
            .await
            .unwrap();
        let _waiting_1 = queue(&admission, AdmissionClass::First).await;
        let _waiting_2 = queue(&admission, AdmissionClass::Continuation).await;

        // The size bounds both classes together.
        for class in [AdmissionClass::First, AdmissionClass::Continuation] {
            assert_eq!(
                admission.acquire(WORKER, class).await.unwrap_err(),
                AdmissionRejection::QueueFull
            );
        }
        assert_eq!(admission.snapshot(WORKER), snapshot(1, 1, 1));
    }

    #[tokio::test]
    async fn a_request_that_waits_too_long_is_rejected_and_leaves_the_queue() {
        let timeout = Duration::from_millis(50);
        let admission = AdmissionController::new(1, 10, timeout, AdmissionPriorityMode::None);
        let holder = admission
            .acquire(WORKER, AdmissionClass::First)
            .await
            .unwrap();

        let start = Instant::now();
        let rejection = admission
            .acquire(WORKER, AdmissionClass::First)
            .await
            .unwrap_err();
        assert_eq!(rejection, AdmissionRejection::Timeout);
        assert!(start.elapsed() >= timeout);
        assert_eq!(admission.snapshot(WORKER), snapshot(1, 0, 0));

        // The slot it never got is still the holder's alone to free.
        drop(holder);
        assert_eq!(admission.snapshot(WORKER), snapshot(0, 0, 0));
    }

    #[tokio::test]
    async fn a_request_dropped_while_waiting_leaves_the_queue() {
        let admission = controller(1, 10, 60);
        let holder = admission
            .acquire(WORKER, AdmissionClass::First)
            .await
            .unwrap();
        let gone = queue(&admission, AdmissionClass::Continuation).await;
        let waiting = queue(&admission, AdmissionClass::First).await;
        assert_eq!(admission.snapshot(WORKER), snapshot(1, 1, 1));

        // What a client disconnecting does: the future that waits is dropped.
        gone.abort();
        assert!(gone.await.unwrap_err().is_cancelled());
        assert_eq!(admission.snapshot(WORKER), snapshot(1, 0, 1));

        drop(holder);
        let permit = waiting.await.unwrap().unwrap();
        assert_eq!(admission.snapshot(WORKER), snapshot(1, 0, 0));
        drop(permit);
        assert_eq!(admission.snapshot(WORKER), snapshot(0, 0, 0));
    }

    #[tokio::test]
    async fn a_slot_handed_to_a_request_that_then_goes_away_is_passed_on() {
        let admission = controller(1, 10, 60);
        let holder = admission
            .acquire(WORKER, AdmissionClass::First)
            .await
            .unwrap();

        // A request that is in the queue and is then handed the slot, but never runs again to take
        // it.
        let mut gone = Box::pin(admission.acquire(WORKER, AdmissionClass::Continuation));
        assert!(poll!(gone.as_mut()).is_pending());
        let waiting = queue(&admission, AdmissionClass::First).await;
        assert_eq!(admission.snapshot(WORKER), snapshot(1, 1, 1));

        drop(holder);
        assert_eq!(admission.snapshot(WORKER), snapshot(1, 0, 1));
        assert!(!waiting.is_finished());

        drop(gone);
        let permit = waiting.await.unwrap().unwrap();
        assert_eq!(admission.snapshot(WORKER), snapshot(1, 0, 0));
        drop(permit);
        assert_eq!(admission.snapshot(WORKER), snapshot(0, 0, 0));
    }

    #[tokio::test]
    async fn a_slot_handed_to_the_last_request_that_then_goes_away_is_freed() {
        let admission = controller(1, 10, 60);
        let holder = admission
            .acquire(WORKER, AdmissionClass::First)
            .await
            .unwrap();
        let mut gone = Box::pin(admission.acquire(WORKER, AdmissionClass::First));
        assert!(poll!(gone.as_mut()).is_pending());

        drop(holder);
        assert_eq!(admission.snapshot(WORKER), snapshot(1, 0, 0));
        drop(gone);
        assert_eq!(admission.snapshot(WORKER), snapshot(0, 0, 0));

        // And the worker takes requests again.
        let _permit = admission
            .acquire(WORKER, AdmissionClass::First)
            .await
            .unwrap();
    }

    /// Queue a request whose wait is over but which is not out of the queue yet: nothing receives
    /// from its sender.
    fn queue_a_request_that_stopped_waiting(
        admission: &AdmissionController,
        class: AdmissionClass,
    ) {
        let gate = admission.gate(WORKER);
        let mut state = gate.state.lock();
        let seq = state.next_seq;
        state.next_seq += 1;
        let (sender, _) = oneshot::channel();
        state.queues[class.index()].insert(seq, sender);
    }

    #[tokio::test]
    async fn a_slot_offered_to_a_request_that_stopped_waiting_is_passed_on_or_freed() {
        let admission = controller(1, 10, 60);
        let holder = admission
            .acquire(WORKER, AdmissionClass::First)
            .await
            .unwrap();
        queue_a_request_that_stopped_waiting(&admission, AdmissionClass::Continuation);
        let waiting = queue(&admission, AdmissionClass::First).await;
        assert_eq!(admission.snapshot(WORKER), snapshot(1, 1, 1));

        // The request behind it gets the slot.
        drop(holder);
        assert_eq!(admission.snapshot(WORKER), snapshot(1, 0, 0));
        let permit = waiting.await.unwrap().unwrap();

        // With nobody behind it, the slot is free.
        queue_a_request_that_stopped_waiting(&admission, AdmissionClass::First);
        drop(permit);
        assert_eq!(admission.snapshot(WORKER), snapshot(0, 0, 0));
    }

    /// The value of the series of `rendered` that starts with `series`.
    fn metric(rendered: &str, series: &str) -> f64 {
        let line = rendered
            .lines()
            .find(|line| line.starts_with(series))
            .unwrap_or_else(|| panic!("no series {series} in:\n{rendered}"));
        line.rsplit(' ').next().unwrap().parse().unwrap()
    }

    #[tokio::test]
    async fn metrics_follow_the_state() {
        use metrics_exporter_prometheus::{Matcher, PrometheusBuilder};

        let recorder = PrometheusBuilder::new()
            .set_buckets_for_metric(
                Matcher::Full("smg_worker_admission_wait_seconds".to_string()),
                &crate::observability::metrics::admission_duration_buckets(),
            )
            .unwrap()
            .build_recorder();
        let rendered = recorder.handle();
        // This test's runtime has one thread, so every task of it records here.
        let _recorder = metrics::set_default_local_recorder(&recorder);

        let inflight = format!("smg_worker_admission_inflight{{worker=\"{WORKER}\"}}");
        let queued = |class: &str| {
            format!("smg_worker_admission_queued{{worker=\"{WORKER}\",class=\"{class}\"}}")
        };
        let waited = |class: &str| {
            format!(
                "smg_worker_admission_wait_seconds_count{{worker=\"{WORKER}\",class=\"{class}\"}}"
            )
        };
        let rejected = |reason: &str| {
            format!(
                "smg_worker_admission_rejected_total{{worker=\"{WORKER}\",reason=\"{reason}\"}}"
            )
        };

        let admission = Arc::new(AdmissionController::new(
            2,
            3,
            Duration::from_millis(50),
            AdmissionPriorityMode::Body,
        ));
        let holder_1 = admission
            .acquire(WORKER, AdmissionClass::First)
            .await
            .unwrap();
        let holder_2 = admission
            .acquire(WORKER, AdmissionClass::Continuation)
            .await
            .unwrap();
        let text = rendered.render();
        assert_eq!(metric(&text, &inflight), 2.0);
        assert_eq!(metric(&text, &queued("first")), 0.0);
        assert_eq!(metric(&text, &queued("continuation")), 0.0);
        assert_eq!(metric(&text, &waited("first")), 1.0);
        assert_eq!(metric(&text, &waited("continuation")), 1.0);

        let waiting_first_1 = queue(&admission, AdmissionClass::First).await;
        let waiting_first_2 = queue(&admission, AdmissionClass::First).await;
        let waiting_continuation = queue(&admission, AdmissionClass::Continuation).await;
        let text = rendered.render();
        assert_eq!(metric(&text, &inflight), 2.0);
        assert_eq!(metric(&text, &queued("first")), 2.0);
        assert_eq!(metric(&text, &queued("continuation")), 1.0);

        // One more finds the queue full.
        admission
            .acquire(WORKER, AdmissionClass::First)
            .await
            .unwrap_err();
        assert_eq!(metric(&rendered.render(), &rejected("queue_full")), 1.0);

        // The continuation and the first turn that came first get the two slots; the other first
        // turn times out.
        drop(holder_1);
        drop(holder_2);
        let permit_continuation = waiting_continuation.await.unwrap().unwrap();
        let permit_first = waiting_first_1.await.unwrap().unwrap();
        assert_eq!(
            waiting_first_2.await.unwrap().unwrap_err(),
            AdmissionRejection::Timeout
        );
        let text = rendered.render();
        assert_eq!(metric(&text, &inflight), 2.0);
        assert_eq!(metric(&text, &queued("first")), 0.0);
        assert_eq!(metric(&text, &queued("continuation")), 0.0);
        assert_eq!(metric(&text, &waited("first")), 2.0);
        assert_eq!(metric(&text, &waited("continuation")), 2.0);
        assert_eq!(metric(&text, &rejected("timeout")), 1.0);
        assert_eq!(metric(&text, &rejected("queue_full")), 1.0);
        // Waits are counted in buckets that reach hours.
        assert!(text.contains("smg_worker_admission_wait_seconds_bucket"));
        assert!(text.contains("le=\"14400\""));

        drop(permit_continuation);
        drop(permit_first);
        assert_eq!(metric(&rendered.render(), &inflight), 0.0);
    }

    #[test]
    fn rejections_are_marked_and_told_apart_from_a_worker_s_own_429_and_408() {
        let full = AdmissionRejection::QueueFull.into_response();
        assert_eq!(full.status(), StatusCode::TOO_MANY_REQUESTS);
        assert_eq!(
            error::extract_error_code_from_response(&full),
            ADMISSION_QUEUE_FULL
        );
        assert!(AdmissionRejection::is_rejection(&full));

        let timeout = AdmissionRejection::Timeout.into_response();
        assert_eq!(timeout.status(), StatusCode::REQUEST_TIMEOUT);
        assert_eq!(
            error::extract_error_code_from_response(&timeout),
            ADMISSION_QUEUE_TIMEOUT
        );
        assert!(AdmissionRejection::is_rejection(&timeout));

        let from_worker = error::create_error(StatusCode::TOO_MANY_REQUESTS, "busy", "busy");
        assert!(!AdmissionRejection::is_rejection(&from_worker));
    }
}
