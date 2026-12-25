//! Per-worker admission integration tests
//!
//! Requests go through the full app to workers that record what reaches them and hold each request
//! until the test lets it finish, so that the tests see what a worker sees: how many requests it
//! has at once, and in which order they come.

use std::{
    convert::Infallible,
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc, Mutex,
    },
    time::{Duration, Instant},
};

use axum::{
    body::{Body, Bytes},
    extract::{Request, State},
    http::{header::CONTENT_TYPE, StatusCode},
    response::{IntoResponse, Response},
    routing::{get, post},
    Json,
};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use smg::config::{
    AdmissionPriorityMode, ManualAssignmentMode, PolicyConfig, RetryConfig, RouterConfig,
};
use tokio::sync::Semaphore;
use tokio_stream::wrappers::ReceiverStream;
use tower::ServiceExt;

use crate::common::{test_app::register_external_worker, AppTestContext};

/// What a worker saw of the requests sent to it.
#[derive(Default)]
struct Recorded {
    in_flight: AtomicUsize,
    max_in_flight: AtomicUsize,
    /// The `text` of each request, in the order the requests arrived.
    arrivals: Mutex<Vec<String>>,
    /// How many of the next requests to answer with a 500 at once.
    fail_next: Mutex<usize>,
}

impl Recorded {
    fn arrivals(&self) -> Vec<String> {
        self.arrivals.lock().unwrap().clone()
    }
}

/// Counts a request as in flight on its worker until dropped: when the worker has answered, or when
/// the router hung up.
struct InFlight(Arc<Recorded>);

impl InFlight {
    fn enter(recorded: &Arc<Recorded>) -> Self {
        let now = recorded.in_flight.fetch_add(1, Ordering::SeqCst) + 1;
        recorded.max_in_flight.fetch_max(now, Ordering::SeqCst);
        Self(recorded.clone())
    }
}

impl Drop for InFlight {
    fn drop(&mut self) {
        self.0.in_flight.fetch_sub(1, Ordering::SeqCst);
    }
}

struct WorkerState {
    recorded: Arc<Recorded>,
    /// One permit lets one request go on: to its whole answer, or to the first chunk of a streamed
    /// one.
    finish: Semaphore,
    /// One permit lets one streamed answer end.
    finish_stream: Semaphore,
}

/// A worker that holds every request until the test lets it finish.
struct RecordingWorker {
    url: String,
    state: Arc<WorkerState>,
    server: tokio::task::JoinHandle<()>,
}

impl RecordingWorker {
    async fn start() -> Self {
        let state = Arc::new(WorkerState {
            recorded: Arc::default(),
            finish: Semaphore::new(0),
            finish_stream: Semaphore::new(0),
        });
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let app = axum::Router::new()
            .route("/health", get(|| async { "ok" }))
            .route("/generate", post(generate))
            .with_state(state.clone());
        let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        Self { url, state, server }
    }

    fn recorded(&self) -> &Recorded {
        &self.state.recorded
    }

    /// Let `requests` held requests go on, now or once they arrive.
    fn finish(&self, requests: usize) {
        self.state.finish.add_permits(requests);
    }

    /// Never hold a request.
    fn finish_all(&self) {
        self.state.finish.add_permits(Semaphore::MAX_PERMITS / 2);
        self.state
            .finish_stream
            .add_permits(Semaphore::MAX_PERMITS / 2);
    }
}

impl Drop for RecordingWorker {
    fn drop(&mut self) {
        self.server.abort();
    }
}

async fn generate(State(state): State<Arc<WorkerState>>, Json(body): Json<Value>) -> Response {
    let recorded = &state.recorded;
    let text = body["text"].as_str().unwrap_or_default().to_string();
    recorded.arrivals.lock().unwrap().push(text.clone());
    let in_flight = InFlight::enter(recorded);

    {
        let mut fail_next = recorded.fail_next.lock().unwrap();
        if *fail_next > 0 {
            *fail_next -= 1;
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                "a failure the test asked for",
            )
                .into_response();
        }
    }

    state.finish.acquire().await.unwrap().forget();
    if body["stream"].as_bool() != Some(true) {
        return Json(json!({ "text": text })).into_response();
    }

    let (chunks, answer) = tokio::sync::mpsc::channel::<Result<Bytes, Infallible>>(4);
    let state = state.clone();
    tokio::spawn(async move {
        let _in_flight = in_flight;
        let _ = chunks
            .send(Ok(Bytes::from("data: {\"text\": \"first\"}\n\n")))
            .await;
        tokio::select! {
            // The router hung up.
            _ = chunks.closed() => {}
            permit = state.finish_stream.acquire() => {
                permit.unwrap().forget();
                let _ = chunks.send(Ok(Bytes::from("data: [DONE]\n\n"))).await;
            }
        }
    });
    Response::builder()
        .header(CONTENT_TYPE, "text/event-stream")
        .body(Body::from_stream(ReceiverStream::new(answer)))
        .unwrap()
}

/// A router over `workers` recording workers, with `config`.
struct Setup {
    ctx: AppTestContext,
    app: axum::Router,
    workers: Vec<RecordingWorker>,
}

impl Setup {
    async fn new(config: RouterConfig, workers: usize) -> Self {
        let ctx = AppTestContext::new_with_config(config, vec![]).await;
        let mut recording = Vec::new();
        for _ in 0..workers {
            let worker = RecordingWorker::start().await;
            register_external_worker(&ctx.app_context, &worker.url, None);
            recording.push(worker);
        }
        let app = ctx.create_app().await;
        Self {
            ctx,
            app,
            workers: recording,
        }
    }

    /// Send a request, on its own task.
    fn send(&self, request: Request<Body>) -> tokio::task::JoinHandle<Response> {
        let app = self.app.clone();
        tokio::spawn(async move { app.oneshot(request).await.unwrap() })
    }

    /// The requests the router counts on worker `index`: under the manual policy, the ones in
    /// flight and the ones waiting for admission.
    fn load(&self, index: usize) -> usize {
        let url = &self.workers[index].url;
        self.ctx
            .app_context
            .worker_registry
            .get_by_url(url)
            .unwrap()
            .load()
    }

    /// Send a request and wait until the router counts it on some worker, so that requests sent one
    /// after another are admitted, or queue, in that order.
    async fn send_in_order(&self, request: Request<Body>) -> tokio::task::JoinHandle<Response> {
        let total = || {
            (0..self.workers.len())
                .map(|index| self.load(index))
                .sum::<usize>()
        };
        let before = total();
        let response = self.send(request);
        eventually(|| total() == before + 1).await;
        response
    }
}

/// The manual policy, under which the router counts each worker's requests, with per-worker
/// admission.
fn config(max_inflight: usize, queue_size: usize, priority: AdmissionPriorityMode) -> RouterConfig {
    RouterConfig::builder()
        .regular_mode(vec![])
        .policy(PolicyConfig::Manual {
            eviction_interval_secs: 60,
            max_idle_secs: 3600,
            assignment_mode: ManualAssignmentMode::MinLoad,
        })
        .allow_requests_without_routing_key(true)
        .host("127.0.0.1")
        .port(0)
        .max_payload_size(256 * 1024 * 1024)
        .request_timeout_secs(60)
        .worker_startup_timeout_secs(1)
        .worker_startup_check_interval_secs(1)
        .max_inflight_requests_per_worker(Some(max_inflight))
        .admission_queue_size(queue_size)
        .admission_queue_timeout_secs(60)
        .admission_priority(priority)
        // Long enough that a test sees a retry as a late answer.
        .retry_config(RetryConfig {
            max_retries: 3,
            initial_backoff_ms: 3000,
            max_backoff_ms: 3000,
            backoff_multiplier: 1.0,
            jitter_factor: 0.0,
        })
        .build_unchecked()
}

fn request(text: &str) -> RequestBuilder {
    RequestBuilder {
        body: json!({ "text": text, "stream": false }),
        routing_key: None,
    }
}

struct RequestBuilder {
    body: Value,
    routing_key: Option<String>,
}

impl RequestBuilder {
    fn priority(mut self, priority: i32) -> Self {
        self.body["priority"] = json!(priority);
        self
    }

    fn stream(mut self) -> Self {
        self.body["stream"] = json!(true);
        self
    }

    fn routing_key(mut self, key: &str) -> Self {
        self.routing_key = Some(key.to_string());
        self
    }

    fn build(self) -> Request<Body> {
        let mut builder = Request::builder()
            .method("POST")
            .uri("/generate")
            .header(CONTENT_TYPE, "application/json");
        if let Some(key) = self.routing_key {
            builder = builder.header("X-SMG-Routing-Key", key);
        }
        builder.body(Body::from(self.body.to_string())).unwrap()
    }
}

/// Wait until `condition` holds; panic if it does not within 10 seconds.
async fn eventually(condition: impl Fn() -> bool) {
    let start = Instant::now();
    while !condition() {
        assert!(
            start.elapsed() < Duration::from_secs(10),
            "condition not met in 10 seconds"
        );
        tokio::time::sleep(Duration::from_millis(2)).await;
    }
}

/// Long enough for a request that the router wrongly let through to reach its worker.
async fn settle() {
    tokio::time::sleep(Duration::from_millis(100)).await;
}

fn error_code(response: &Response) -> &str {
    response
        .headers()
        .get("X-SMG-Error-Code")
        .map(|value| value.to_str().unwrap())
        .unwrap_or_default()
}

#[cfg(test)]
mod admission_tests {
    use super::*;

    /// However many requests are sent at once, no worker has more than the limit at a time.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn test_workers_never_hold_more_than_the_limit() {
        const LIMIT: usize = 3;
        let setup = Setup::new(config(LIMIT, 1000, AdmissionPriorityMode::None), 2).await;

        let responses: Vec<_> = (0..60)
            .map(|i| setup.send(request(&format!("r{i}")).build()))
            .collect();
        // Both workers fill up, and stay at the limit while requests still wait.
        eventually(|| {
            setup
                .workers
                .iter()
                .all(|worker| worker.recorded().in_flight.load(Ordering::SeqCst) == LIMIT)
        })
        .await;
        settle().await;
        for worker in &setup.workers {
            assert_eq!(worker.recorded().arrivals().len(), LIMIT);
        }

        for worker in &setup.workers {
            worker.finish_all();
        }
        for response in responses {
            assert_eq!(response.await.unwrap().status(), StatusCode::OK);
        }
        let mut served = 0;
        for worker in &setup.workers {
            assert_eq!(
                worker.recorded().max_in_flight.load(Ordering::SeqCst),
                LIMIT
            );
            assert_eq!(worker.recorded().in_flight.load(Ordering::SeqCst), 0);
            served += worker.recorded().arrivals().len();
        }
        assert_eq!(served, 60);
        assert_eq!((setup.load(0), setup.load(1)), (0, 0));
    }

    /// The router counts a waiting request on its worker, so min_load spreads the waiting ones
    /// evenly too.
    #[tokio::test]
    async fn test_waiting_requests_count_towards_a_workers_load() {
        let setup = Setup::new(config(1, 1000, AdmissionPriorityMode::None), 2).await;

        let mut responses = Vec::new();
        for i in 0..8 {
            let key = format!("session-{i}");
            responses.push(
                setup
                    .send_in_order(request(&key).routing_key(&key).build())
                    .await,
            );
        }
        assert_eq!((setup.load(0), setup.load(1)), (4, 4));
        settle().await;
        for worker in &setup.workers {
            assert_eq!(worker.recorded().arrivals().len(), 1);
        }

        for worker in &setup.workers {
            worker.finish_all();
        }
        for response in responses {
            assert_eq!(response.await.unwrap().status(), StatusCode::OK);
        }
        for worker in &setup.workers {
            assert_eq!(worker.recorded().max_in_flight.load(Ordering::SeqCst), 1);
            assert_eq!(worker.recorded().arrivals().len(), 4);
        }
    }

    /// With `body`, the requests that name a priority above 0 reach the worker ahead of the others,
    /// and within each of the two kinds the requests go in the order they came.
    #[tokio::test]
    async fn test_later_turns_reach_the_worker_first() {
        let setup = Setup::new(config(1, 1000, AdmissionPriorityMode::Body), 1).await;
        let worker = &setup.workers[0];

        let mut responses = vec![setup.send_in_order(request("holder").build()).await];
        for built in [
            request("first-1").priority(0),
            request("later-1").priority(1),
            request("first-2"),
            request("later-2").priority(5),
            request("first-3").priority(-1),
        ] {
            responses.push(setup.send_in_order(built.build()).await);
        }
        settle().await;
        assert_eq!(worker.recorded().arrivals(), ["holder"]);

        // Let them through one at a time.
        for served in 1..=6 {
            worker.finish(1);
            eventually(|| setup.load(0) == 6 - served).await;
        }
        assert_eq!(
            worker.recorded().arrivals(),
            ["holder", "later-1", "later-2", "first-1", "first-2", "first-3"]
        );
        assert_eq!(worker.recorded().max_in_flight.load(Ordering::SeqCst), 1);
        for response in responses {
            assert_eq!(response.await.unwrap().status(), StatusCode::OK);
        }
    }

    /// With `none`, a priority in the body changes nothing: the requests go in the order they came.
    #[tokio::test]
    async fn test_arrival_order_without_priority_mode() {
        let setup = Setup::new(config(1, 1000, AdmissionPriorityMode::None), 1).await;
        let worker = &setup.workers[0];

        let mut responses = vec![setup.send_in_order(request("holder").build()).await];
        for built in [
            request("first-1").priority(0),
            request("later-1").priority(1),
            request("first-2"),
            request("later-2").priority(5),
        ] {
            responses.push(setup.send_in_order(built.build()).await);
        }
        worker.finish_all();
        for response in responses {
            assert_eq!(response.await.unwrap().status(), StatusCode::OK);
        }
        assert_eq!(
            worker.recorded().arrivals(),
            ["holder", "first-1", "later-1", "first-2", "later-2"]
        );
    }

    /// A request that finds the queue full gets a 429 at once: the router does not retry it.
    #[tokio::test]
    async fn test_full_queue_rejects_without_retry() {
        let setup = Setup::new(config(1, 1, AdmissionPriorityMode::None), 1).await;
        let worker = &setup.workers[0];

        let holder = setup.send_in_order(request("holder").build()).await;
        let waiting = setup.send_in_order(request("waiting").build()).await;

        let start = Instant::now();
        let rejected = setup.send(request("rejected").build()).await.unwrap();
        // A retry would have come after a backoff of 3 seconds.
        assert!(start.elapsed() < Duration::from_secs(2));
        assert_eq!(rejected.status(), StatusCode::TOO_MANY_REQUESTS);
        assert_eq!(error_code(&rejected), "admission_queue_full");
        // The rejected request is no longer counted on the worker.
        assert_eq!(setup.load(0), 2);

        worker.finish_all();
        assert_eq!(holder.await.unwrap().status(), StatusCode::OK);
        assert_eq!(waiting.await.unwrap().status(), StatusCode::OK);
        assert_eq!(worker.recorded().arrivals(), ["holder", "waiting"]);
    }

    /// A request that waits longer than the timeout gets a 408 then: the router does not retry it.
    #[tokio::test]
    async fn test_queue_timeout_rejects_without_retry() {
        let mut config = config(1, 10, AdmissionPriorityMode::None);
        config.admission_queue_timeout_secs = 1;
        let setup = Setup::new(config, 1).await;
        let worker = &setup.workers[0];

        let holder = setup.send_in_order(request("holder").build()).await;
        let start = Instant::now();
        let timed_out = setup.send(request("timed out").build()).await.unwrap();
        let elapsed = start.elapsed();
        // A retry would have waited for a backoff of 3 seconds, and then for the timeout again.
        assert!(elapsed >= Duration::from_secs(1) && elapsed < Duration::from_secs(3));
        assert_eq!(timed_out.status(), StatusCode::REQUEST_TIMEOUT);
        assert_eq!(error_code(&timed_out), "admission_queue_timeout");
        assert_eq!(setup.load(0), 1);

        // The slot it waited for is not lost: the next request gets it once the holder is done.
        let next = setup.send_in_order(request("next").build()).await;
        worker.finish_all();
        assert_eq!(holder.await.unwrap().status(), StatusCode::OK);
        assert_eq!(next.await.unwrap().status(), StatusCode::OK);
        assert_eq!(worker.recorded().arrivals(), ["holder", "next"]);
    }

    /// A streamed answer keeps its worker's slot until the stream ends, not just until it starts.
    #[tokio::test]
    async fn test_streaming_holds_the_slot_until_the_stream_ends() {
        let setup = Setup::new(config(1, 10, AdmissionPriorityMode::None), 1).await;
        let worker = &setup.workers[0];

        let streamed = setup
            .send_in_order(request("streamed").stream().build())
            .await;
        let next = setup.send_in_order(request("next").build()).await;

        // The stream starts: the client has the response and its first chunk, the worker is not
        // done.
        worker.finish(1);
        let streamed = streamed.await.unwrap();
        assert_eq!(streamed.status(), StatusCode::OK);
        let mut body = streamed.into_body();
        let first = body.frame().await.unwrap().unwrap().into_data().unwrap();
        assert!(first.starts_with(b"data: {"));
        settle().await;
        assert_eq!(worker.recorded().arrivals(), ["streamed"]);
        assert_eq!(setup.load(0), 2);

        // The stream ends: the slot goes to the waiting request.
        worker.state.finish_stream.add_permits(1);
        let rest = body.collect().await.unwrap().to_bytes();
        assert!(rest.ends_with(b"data: [DONE]\n\n"));
        eventually(|| worker.recorded().arrivals() == ["streamed", "next"]).await;
        worker.finish(1);
        assert_eq!(next.await.unwrap().status(), StatusCode::OK);
        assert_eq!(worker.recorded().max_in_flight.load(Ordering::SeqCst), 1);
        eventually(|| setup.load(0) == 0).await;
    }

    /// A client that drops a streamed answer midway gives the slot back.
    #[tokio::test]
    async fn test_dropping_a_stream_midway_returns_the_slot() {
        let setup = Setup::new(config(1, 10, AdmissionPriorityMode::None), 1).await;
        let worker = &setup.workers[0];

        let streamed = setup
            .send_in_order(request("streamed").stream().build())
            .await;
        let next = setup.send_in_order(request("next").build()).await;
        worker.finish(1);
        let mut body = streamed.await.unwrap().into_body();
        body.frame().await.unwrap().unwrap();
        settle().await;
        assert_eq!(worker.recorded().arrivals(), ["streamed"]);

        drop(body);
        eventually(|| worker.recorded().arrivals() == ["streamed", "next"]).await;
        worker.finish(1);
        assert_eq!(next.await.unwrap().status(), StatusCode::OK);
        eventually(|| setup.load(0) == 0).await;
    }

    /// A client that goes away while its request waits takes the request out of the queue, and one
    /// that goes away while its request is on the worker gives the slot back.
    #[tokio::test]
    async fn test_clients_that_go_away_free_their_place() {
        let setup = Setup::new(config(1, 10, AdmissionPriorityMode::None), 1).await;
        let worker = &setup.workers[0];

        let holder = setup.send_in_order(request("holder").build()).await;
        let gone_waiting = setup
            .send_in_order(request("gone while waiting").build())
            .await;
        let next = setup.send_in_order(request("next").build()).await;
        assert_eq!(setup.load(0), 3);

        gone_waiting.abort();
        eventually(|| setup.load(0) == 2).await;
        settle().await;
        assert_eq!(worker.recorded().arrivals(), ["holder"]);

        // The slot is free as soon as the router drops the request, which can be before the worker
        // notices that the router hung up: only here can a worker briefly hold more than the limit.
        holder.abort();
        eventually(|| worker.recorded().arrivals() == ["holder", "next"]).await;
        eventually(|| setup.load(0) == 1).await;
        worker.finish_all();
        assert_eq!(next.await.unwrap().status(), StatusCode::OK);

        // Every slot is free again.
        let after = setup.send(request("after").build()).await.unwrap();
        assert_eq!(after.status(), StatusCode::OK);
        assert_eq!(setup.load(0), 0);
    }

    /// A request the worker fails is retried, and its retry gets a slot again. The failed attempt
    /// gives its slot back at once: another request uses it while the retry backs off.
    async fn retry_after_a_worker_error(stream: bool) {
        const BACKOFF: Duration = Duration::from_millis(2000);
        let mut config = config(1, 10, AdmissionPriorityMode::None);
        config.retry.initial_backoff_ms = BACKOFF.as_millis() as u64;
        config.retry.max_backoff_ms = BACKOFF.as_millis() as u64;
        let setup = Setup::new(config, 1).await;
        let worker = &setup.workers[0];
        worker.finish_all();
        *worker.recorded().fail_next.lock().unwrap() = 1;

        let built = if stream {
            request("retried").stream()
        } else {
            request("retried")
        };
        let retried = setup.send(built.build());
        eventually(|| worker.recorded().arrivals() == ["retried"]).await;

        let start = Instant::now();
        let other = setup.send(request("other").build()).await.unwrap();
        assert_eq!(other.status(), StatusCode::OK);
        assert!(start.elapsed() < BACKOFF * 3 / 4);
        assert_eq!(worker.recorded().arrivals(), ["retried", "other"]);

        let retried = retried.await.unwrap();
        assert_eq!(retried.status(), StatusCode::OK);
        retried.into_body().collect().await.unwrap();
        assert_eq!(
            worker.recorded().arrivals(),
            ["retried", "other", "retried"]
        );
        assert_eq!(worker.recorded().max_in_flight.load(Ordering::SeqCst), 1);
        eventually(|| setup.load(0) == 0).await;
    }

    #[tokio::test]
    async fn test_a_retry_after_a_worker_error_gets_a_slot_again() {
        retry_after_a_worker_error(false).await;
    }

    #[tokio::test]
    async fn test_a_streaming_retry_after_a_worker_error_gets_a_slot_again() {
        retry_after_a_worker_error(true).await;
    }

    /// Without the option the router holds nothing back.
    #[tokio::test]
    async fn test_no_limit_without_the_option() {
        let mut config = config(1, 0, AdmissionPriorityMode::None);
        config.max_inflight_requests_per_worker = None;
        let setup = Setup::new(config, 1).await;
        let worker = &setup.workers[0];

        let responses: Vec<_> = (0..16)
            .map(|i| setup.send(request(&format!("r{i}")).build()))
            .collect();
        eventually(|| worker.recorded().in_flight.load(Ordering::SeqCst) == 16).await;
        worker.finish_all();
        for response in responses {
            assert_eq!(response.await.unwrap().status(), StatusCode::OK);
        }
    }
}
