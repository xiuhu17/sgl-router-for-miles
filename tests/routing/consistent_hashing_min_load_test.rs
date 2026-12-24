//! Consistent hashing policy integration tests for the min_load assignment mode
//!
//! Tests that the HTTP router counts running requests per worker for this mode, and that a
//! routing key keeps the worker of its first request.

use std::collections::{HashMap, HashSet};

use axum::{
    body::Body,
    extract::Request,
    http::{header::CONTENT_TYPE, StatusCode},
};
use serde_json::json;
use tower::ServiceExt;

use crate::common::{AppTestContext, TestRouterConfig, TestWorkerConfig};

const ROUTING_KEY_HEADER: &str = "X-SMG-Routing-Key";

#[cfg(test)]
mod consistent_hashing_min_load_tests {
    use super::*;

    /// Send one request and return the worker that served it
    async fn send_request(app: axum::Router, routing_key: Option<&str>) -> String {
        let payload = json!({
            "text": format!("Request for {:?}", routing_key),
            "stream": false
        });

        let mut req = Request::builder()
            .method("POST")
            .uri("/generate")
            .header(CONTENT_TYPE, "application/json");
        if let Some(routing_key) = routing_key {
            req = req.header(ROUTING_KEY_HEADER, routing_key);
        }
        let req = req
            .body(Body::from(serde_json::to_string(&payload).unwrap()))
            .unwrap();

        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);

        resp.headers()
            .get("x-worker-id")
            .expect("Response should have x-worker-id header")
            .to_str()
            .unwrap()
            .to_string()
    }

    fn count_per_worker<'a>(workers: impl Iterator<Item = &'a String>) -> HashMap<String, usize> {
        workers.fold(HashMap::new(), |mut acc, w| {
            *acc.entry(w.clone()).or_default() += 1;
            acc
        })
    }

    /// New keys that arrive while earlier requests are running are spread by load:
    /// with load factor 1.0 no worker ends more than one key above the average
    #[tokio::test]
    async fn test_min_load_concurrent_keys_are_spread_by_load() {
        let config = TestRouterConfig::consistent_hashing_min_load(3920, 1.0);

        let ctx =
            AppTestContext::new_with_config(config, TestWorkerConfig::slow_workers(29940, 4, 500))
                .await;

        let app = ctx.create_app().await;

        let mut handles = Vec::new();
        for i in 0..48 {
            let routing_key = format!("key-{}", i);
            let app_clone = app.clone();
            let handle =
                tokio::spawn(
                    async move { send_request(app_clone, Some(routing_key.as_str())).await },
                );
            handles.push(handle);
        }

        let workers: Vec<String> = futures_util::future::join_all(handles)
            .await
            .into_iter()
            .map(|r| r.unwrap())
            .collect();

        let worker_counts = count_per_worker(workers.iter());
        assert_eq!(
            worker_counts.len(),
            4,
            "min_load should use all 4 workers, got {:?}",
            worker_counts
        );
        for (worker, count) in &worker_counts {
            assert!(
                *count <= 13,
                "Worker {} should have at most 48 / 4 + 1 keys, got {}. Distribution: {:?}",
                worker,
                count,
                worker_counts
            );
        }

        ctx.shutdown().await;
    }

    /// Later requests of a key reach the worker of its first request, whatever the load is
    #[tokio::test]
    async fn test_min_load_sticky_routing() {
        let config = TestRouterConfig::consistent_hashing_min_load(3921, 1.25);

        let ctx =
            AppTestContext::new_with_config(config, TestWorkerConfig::slow_workers(29950, 3, 100))
                .await;

        let app = ctx.create_app().await;

        let mut key_workers: HashMap<String, HashSet<String>> = HashMap::new();
        for _ in 0..4 {
            // Each round all keys are in flight at once, in a different order
            let mut handles = Vec::new();
            for key_id in 0..12 {
                let routing_key = format!("user-{}", key_id);
                let app_clone = app.clone();
                handles.push(tokio::spawn(async move {
                    let worker = send_request(app_clone, Some(routing_key.as_str())).await;
                    (routing_key, worker)
                }));
            }
            for result in futures_util::future::join_all(handles).await {
                let (routing_key, worker) = result.unwrap();
                key_workers.entry(routing_key).or_default().insert(worker);
            }
        }

        assert_eq!(key_workers.len(), 12);
        for (key, workers) in &key_workers {
            assert_eq!(
                workers.len(),
                1,
                "Routing key {} should route to exactly one worker, got {:?}",
                key,
                workers
            );
        }

        ctx.shutdown().await;
    }

    /// Requests without a routing key go to the worker with the fewest running requests
    #[tokio::test]
    async fn test_min_load_requests_without_routing_key_are_balanced() {
        let config = TestRouterConfig::consistent_hashing_min_load(3922, 1.25);

        let ctx =
            AppTestContext::new_with_config(config, TestWorkerConfig::slow_workers(29960, 3, 500))
                .await;

        let app = ctx.create_app().await;

        let mut handles = Vec::new();
        for _ in 0..12 {
            let app_clone = app.clone();
            handles.push(tokio::spawn(
                async move { send_request(app_clone, None).await },
            ));
        }

        let workers: Vec<String> = futures_util::future::join_all(handles)
            .await
            .into_iter()
            .map(|r| r.unwrap())
            .collect();

        let worker_counts = count_per_worker(workers.iter());
        assert_eq!(
            worker_counts.len(),
            3,
            "Keyless requests should use all 3 workers, got {:?}",
            worker_counts
        );
        for (worker, count) in &worker_counts {
            assert_eq!(
                *count, 4,
                "Worker {} should have exactly 4 requests, got {}. Distribution: {:?}",
                worker, count, worker_counts
            );
        }

        ctx.shutdown().await;
    }
}
