//! The HTTP side: the parts of the OpenAI API that coding tools use.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use axum::extract::rejection::JsonRejection;
use axum::extract::{DefaultBodyLimit, State};
use axum::http::StatusCode;
use axum::response::sse::{Event as SseEvent, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json as AxumJson, Router};
use base64::prelude::{Engine as _, BASE64_STANDARD};
use serde::Deserialize;
use serde_json::{json, Map, Value as Json};
use tokio::sync::mpsc;
use tokio_stream::wrappers::UnboundedReceiverStream;

use crate::engine::{Event, Job, Part, Sampling, Stats};
use crate::output::{Delta, Parser, StopFilter};
use crate::template::Template;

pub struct App {
    jobs: mpsc::Sender<Job>,
    template: Template,
    name: String,
    ctx: u32,
    options: Options,
    requests: AtomicU64,
}

pub struct Options {
    /// Characters kept of the thinking in earlier messages.
    pub old_thinking: usize,
    pub vision: bool,
}

impl App {
    pub fn new(
        jobs: mpsc::Sender<Job>,
        template: Template,
        name: String,
        ctx: u32,
        options: Options,
    ) -> Arc<Self> {
        Arc::new(Self {
            options,
            jobs,
            template,
            name,
            ctx,
            requests: AtomicU64::new(0),
        })
    }
}

pub fn router(app: Arc<App>) -> Router {
    Router::new()
        .route(
            "/health",
            get(|| async { AxumJson(json!({"status": "ok"})) }),
        )
        .route("/v1/models", get(models))
        .route("/v1/chat/completions", post(chat))
        .layer(DefaultBodyLimit::max(32 * 1024 * 1024))
        .with_state(app)
}

async fn models(State(app): State<Arc<App>>) -> AxumJson<Json> {
    AxumJson(json!({
        "object": "list",
        "data": [{"id": app.name, "object": "model", "owned_by": "local", "context_window": app.ctx}],
    }))
}

#[derive(Deserialize)]
struct ChatRequest {
    messages: Vec<Json>,
    tools: Option<Vec<Json>>,
    tool_choice: Option<Json>,
    stream: Option<bool>,
    stream_options: Option<Json>,
    temperature: Option<f32>,
    top_p: Option<f32>,
    top_k: Option<i32>,
    min_p: Option<f32>,
    repeat_penalty: Option<f32>,
    frequency_penalty: Option<f32>,
    presence_penalty: Option<f32>,
    seed: Option<u32>,
    max_tokens: Option<usize>,
    max_completion_tokens: Option<usize>,
    stop: Option<Json>,
    reasoning_effort: Option<String>,
    chat_template_kwargs: Option<Map<String, Json>>,
}

struct ApiError {
    status: StatusCode,
    code: &'static str,
    message: String,
}

impl ApiError {
    fn bad_request(message: impl Into<String>) -> Self {
        Self {
            status: StatusCode::BAD_REQUEST,
            code: "invalid_request_error",
            message: message.into(),
        }
    }

    fn internal(message: impl Into<String>) -> Self {
        Self {
            status: StatusCode::INTERNAL_SERVER_ERROR,
            code: "server_error",
            message: message.into(),
        }
    }

    fn body(&self) -> Json {
        json!({"error": {"message": self.message, "type": self.code, "code": self.code}})
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        (self.status, AxumJson(self.body())).into_response()
    }
}

/// Images taken out of the messages, and the placeholders left where they were.
#[derive(Default)]
struct Images(Vec<Placeholder>);

/// The text left in a message, and the image it stands for.
type Placeholder = (String, Arc<[u8]>);

impl Images {
    fn add(&mut self, bytes: Vec<u8>) -> String {
        let marker = format!("\u{1}image {:x} {}\u{1}", unique(), self.0.len());
        self.0.push((marker.clone(), bytes.into()));
        marker
    }

    /// Cuts the rendered prompt at the placeholders.
    fn split(&self, prompt: String) -> Vec<Part> {
        let mut parts = Vec::new();
        // The template keeps messages in order, except that it may sort tool results.
        let mut found: Vec<(usize, &Placeholder)> = self
            .0
            .iter()
            .filter_map(|image| Some((prompt.find(&image.0)?, image)))
            .collect();
        found.sort_by_key(|(at, _)| *at);
        let mut done = 0;
        for (at, (marker, bytes)) in found {
            parts.push(Part::Text(prompt[done..at].to_string()));
            parts.push(Part::Image(bytes.clone()));
            done = at + marker.len();
        }
        parts.push(Part::Text(prompt[done..].to_string()));
        parts
    }
}

fn image_bytes(part: &Json) -> Result<Vec<u8>, ApiError> {
    let url = part
        .pointer("/image_url/url")
        .or_else(|| part.pointer("/image_url"))
        .and_then(Json::as_str)
        .ok_or_else(|| ApiError::bad_request("image_url is missing"))?;
    let data = url
        .strip_prefix("data:")
        .and_then(|rest| rest.split_once(";base64,"))
        .ok_or_else(|| ApiError::bad_request("images must be sent as base64 data URLs"))?
        .1;
    BASE64_STANDARD
        .decode(data.trim())
        .map_err(|_| ApiError::bad_request("the image is not valid base64"))
}

/// Keeps the end of long thinking, where the decision usually is.
fn shorten_thinking(message: &mut Json, keep: usize) {
    for key in ["reasoning_content", "reasoning"] {
        let Some(Json::String(text)) = message.get_mut(key) else {
            continue;
        };
        let length = text.chars().count();
        if length <= keep {
            continue;
        }
        *text = match text.char_indices().nth(length - keep) {
            Some((at, _)) => format!("...{}", &text[at..]),
            None => String::new(),
        };
    }
}

/// Clients send OpenAI's shapes; the template wants tool arguments as objects.
fn prepare_messages(
    mut messages: Vec<Json>,
    options: &Options,
) -> Result<(Vec<Json>, Images), ApiError> {
    if messages.is_empty() {
        return Err(ApiError::bad_request("messages is empty"));
    }
    let mut images = Images::default();
    for message in &mut messages {
        shorten_thinking(message, options.old_thinking);
        if let Some(parts) = message.get_mut("content").and_then(Json::as_array_mut) {
            for part in parts {
                match part.get("type").and_then(Json::as_str) {
                    Some("text") => {}
                    Some("image_url") if options.vision => {
                        let marker = images.add(image_bytes(part)?);
                        *part = json!({"type": "text", "text": marker});
                    }
                    Some("image_url") => {
                        return Err(ApiError::bad_request(
                            "the server runs without image support",
                        ))
                    }
                    _ => return Err(ApiError::bad_request("only text and images are supported")),
                }
            }
        }
        let Some(calls) = message.get_mut("tool_calls").and_then(Json::as_array_mut) else {
            continue;
        };
        for call in calls {
            let Some(arguments) = call.pointer_mut("/function/arguments") else {
                continue;
            };
            if let Some(text) = arguments.as_str() {
                *arguments = if text.trim().is_empty() {
                    json!({})
                } else {
                    serde_json::from_str(text)
                        .map_err(|_| ApiError::bad_request("tool call arguments are not JSON"))?
                };
            }
        }
    }
    Ok((messages, images))
}

fn template_variables(
    request: &ChatRequest,
    messages: Vec<Json>,
    tools: &[Json],
) -> Map<String, Json> {
    let mut vars = request.chat_template_kwargs.clone().unwrap_or_default();
    if let Some(effort) = &request.reasoning_effort {
        // The model knows off, low, high and xhigh.
        let effort = match effort.as_str() {
            "none" | "off" => "off",
            "minimal" | "low" => "low",
            "xhigh" | "max" => "xhigh",
            _ => "high",
        };
        vars.entry("reasoning_effort")
            .or_insert_with(|| json!(effort));
    }
    vars.insert("messages".into(), Json::Array(messages));
    if !tools.is_empty() {
        vars.insert("tools".into(), json!(tools));
    }
    vars.insert("add_generation_prompt".into(), json!(true));
    vars
}

fn sampling(r: &ChatRequest, seed: u32) -> Sampling {
    // Defaults are the ones the model's authors recommend.
    Sampling {
        temperature: r.temperature.unwrap_or(1.0),
        top_k: r.top_k.unwrap_or(20),
        top_p: r.top_p.unwrap_or(0.95),
        min_p: r.min_p.unwrap_or(0.0),
        repeat_penalty: r.repeat_penalty.unwrap_or(1.0),
        frequency_penalty: r.frequency_penalty.unwrap_or(0.0),
        presence_penalty: r.presence_penalty.unwrap_or(0.0),
        seed: r.seed.unwrap_or(seed),
    }
}

fn stop_strings(stop: Option<&Json>) -> Vec<String> {
    match stop {
        Some(Json::String(s)) => vec![s.clone()],
        Some(Json::Array(a)) => a
            .iter()
            .filter_map(|v| v.as_str().map(Into::into))
            .collect(),
        _ => Vec::new(),
    }
}

/// One answer being produced: turns engine events into OpenAI deltas.
struct Answer {
    events: mpsc::UnboundedReceiver<Event>,
    parser: Parser,
    stops: StopFilter,
    tool_calls: usize,
    /// Counted here too, for answers cut short by a stop string.
    stats: Stats,
}

enum Step {
    Deltas(Vec<Json>),
    Finished {
        deltas: Vec<Json>,
        reason: &'static str,
        stats: Stats,
    },
    Failed(ApiError),
}

impl Answer {
    async fn next(&mut self) -> Step {
        match self.events.recv().await {
            Some(Event::Text(text)) => {
                self.stats.completion_tokens += 1;
                let (text, stopped) = self.stops.push(&text);
                let mut deltas = self.parser.push(&text);
                if stopped {
                    deltas.extend(self.parser.finish());
                    // Dropping the channel tells the engine to stop generating.
                    self.events.close();
                    return Step::Finished {
                        deltas: self.encode(deltas),
                        reason: "stop",
                        stats: self.stats.clone(),
                    };
                }
                Step::Deltas(self.encode(deltas))
            }
            Some(Event::Done { stats, truncated }) => {
                let rest = self.stops.finish();
                let mut deltas = self.parser.push(&rest);
                deltas.extend(self.parser.finish());
                let deltas = self.encode(deltas);
                let reason = if self.tool_calls > 0 {
                    "tool_calls"
                } else if truncated {
                    "length"
                } else {
                    "stop"
                };
                log_stats(&stats);
                Step::Finished {
                    deltas,
                    reason,
                    stats,
                }
            }
            Some(Event::Started {
                prompt_tokens,
                cached_tokens,
            }) => {
                self.stats.prompt_tokens = prompt_tokens;
                self.stats.cached_tokens = cached_tokens;
                Step::Deltas(Vec::new())
            }
            Some(Event::ContextOverflow { prompt_tokens, ctx }) => Step::Failed(ApiError {
                status: StatusCode::BAD_REQUEST,
                code: "context_length_exceeded",
                message: format!(
                    "maximum context length is {ctx} tokens, but the prompt has {prompt_tokens}"
                ),
            }),
            Some(Event::Error(message)) => Step::Failed(ApiError::internal(message)),
            None => Step::Failed(ApiError::internal("the engine stopped")),
        }
    }

    fn encode(&mut self, deltas: Vec<Delta>) -> Vec<Json> {
        deltas
            .into_iter()
            .map(|delta| match delta {
                Delta::Reasoning(text) => json!({"reasoning_content": text}),
                Delta::Content(text) => json!({"content": text}),
                Delta::ToolCall { name, arguments } => {
                    let index = self.tool_calls;
                    self.tool_calls += 1;
                    let id = format!("call_{:x}_{index}", unique());
                    json!({"tool_calls": [{
                        "index": index,
                        "id": id,
                        "type": "function",
                        "function": {"name": name, "arguments": arguments},
                    }]})
                }
            })
            .collect()
    }
}

fn unique() -> u128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos())
}

fn log_stats(s: &Stats) {
    let speed = |n: usize, t: f64| if t > 0.0 { n as f64 / t } else { 0.0 };
    let new = s.prompt_tokens - s.cached_tokens;
    eprintln!(
        "prompt {} ({} cached, read at {:.0} tok/s) | answer {} at {:.1} tok/s | MTP {}/{}",
        s.prompt_tokens,
        s.cached_tokens,
        speed(new, s.prompt_seconds),
        s.completion_tokens,
        speed(s.completion_tokens, s.generation_seconds),
        s.draft_accepted,
        s.drafted,
    );
}

fn usage(s: &Stats) -> Json {
    json!({
        "prompt_tokens": s.prompt_tokens,
        "completion_tokens": s.completion_tokens,
        "total_tokens": s.prompt_tokens + s.completion_tokens,
        "prompt_tokens_details": {"cached_tokens": s.cached_tokens},
    })
}

async fn chat(
    State(app): State<Arc<App>>,
    body: Result<AxumJson<ChatRequest>, JsonRejection>,
) -> Result<Response, ApiError> {
    let AxumJson(mut request) = body.map_err(|e| ApiError::bad_request(e.body_text()))?;
    let (messages, images) = prepare_messages(std::mem::take(&mut request.messages), &app.options)?;
    let tools = match &request.tool_choice {
        Some(Json::String(choice)) if choice == "none" => Vec::new(),
        _ => request.tools.take().unwrap_or_default(),
    };
    let variables = template_variables(&request, messages, &tools);
    let prompt = app
        .template
        .render(&variables)
        .map_err(|e| ApiError::bad_request(format!("{e:#}")))?;
    // With thinking on, the prompt ends inside an open <think> block.
    let thinking = prompt.trim_end().ends_with("<think>");

    let number = app.requests.fetch_add(1, Ordering::Relaxed);
    let (events_tx, events) = mpsc::unbounded_channel();
    let job = Job {
        prompt: images.split(prompt),
        sampling: sampling(&request, unique() as u32),
        max_tokens: request.max_completion_tokens.or(request.max_tokens),
        events: events_tx,
    };
    app.jobs
        .send(job)
        .await
        .map_err(|_| ApiError::internal("the engine stopped"))?;

    let mut answer = Answer {
        events,
        parser: Parser::new(thinking, tools),
        stops: StopFilter::new(stop_strings(request.stop.as_ref())),
        tool_calls: 0,
        stats: Stats::default(),
    };
    // Wait for the verdict on the prompt, so errors still get a proper HTTP status.
    if let Step::Failed(error) = answer.next().await {
        return Err(error);
    }

    let id = format!("chatcmpl-{:x}-{number}", unique());
    let created = unique() / 1_000_000_000;
    let model = app.name.clone();
    if !request.stream.unwrap_or(false) {
        return complete(answer, id, created, model).await;
    }

    let include_usage = request
        .stream_options
        .as_ref()
        .and_then(|o| o.get("include_usage"))
        .and_then(Json::as_bool)
        .unwrap_or(false);
    let (tx, rx) = mpsc::unbounded_channel::<Result<SseEvent, std::convert::Infallible>>();
    tokio::spawn(async move {
        let chunk = |delta: Json, reason: Option<&str>| {
            json!({
                "id": id, "object": "chat.completion.chunk", "created": created, "model": model,
                "choices": [{"index": 0, "delta": delta, "finish_reason": reason}],
            })
        };
        let send = |value: Json| {
            tx.send(Ok(SseEvent::default().data(value.to_string())))
                .is_ok()
        };
        send(chunk(json!({"role": "assistant"}), None));
        loop {
            let step = tokio::select! {
                step = answer.next() => step,
                // The client left: dropping the answer stops the engine.
                () = tx.closed() => return,
            };
            match step {
                Step::Deltas(deltas) => {
                    for delta in deltas {
                        send(chunk(delta, None));
                    }
                }
                Step::Finished {
                    deltas,
                    reason,
                    stats,
                } => {
                    for delta in deltas {
                        send(chunk(delta, None));
                    }
                    send(chunk(json!({}), Some(reason)));
                    if include_usage {
                        send(json!({
                            "id": id, "object": "chat.completion.chunk", "created": created,
                            "model": model, "choices": [], "usage": usage(&stats),
                        }));
                    }
                    break;
                }
                Step::Failed(error) => {
                    send(error.body());
                    break;
                }
            }
        }
        let _ = tx.send(Ok(SseEvent::default().data("[DONE]")));
    });
    Ok(Sse::new(UnboundedReceiverStream::new(rx))
        .keep_alive(KeepAlive::default())
        .into_response())
}

async fn complete(
    mut answer: Answer,
    id: String,
    created: u128,
    model: String,
) -> Result<Response, ApiError> {
    let mut content = String::new();
    let mut reasoning = String::new();
    let mut calls = Vec::new();
    let mut add = |deltas: Vec<Json>| {
        for delta in deltas {
            if let Some(text) = delta["content"].as_str() {
                content.push_str(text);
            }
            if let Some(text) = delta["reasoning_content"].as_str() {
                reasoning.push_str(text);
            }
            if let Some(call) = delta["tool_calls"].get(0) {
                calls.push(call.clone());
            }
        }
    };
    let (reason, stats) = loop {
        match answer.next().await {
            Step::Deltas(deltas) => add(deltas),
            Step::Finished {
                deltas,
                reason,
                stats,
            } => {
                add(deltas);
                break (reason, stats);
            }
            Step::Failed(error) => return Err(error),
        }
    };
    let mut message = json!({"role": "assistant", "content": content});
    if !reasoning.is_empty() {
        message["reasoning_content"] = json!(reasoning);
    }
    if !calls.is_empty() {
        message["tool_calls"] = json!(calls);
    }
    Ok(AxumJson(json!({
        "id": id, "object": "chat.completion", "created": created as u64, "model": model,
        "choices": [{"index": 0, "message": message, "finish_reason": reason}],
        "usage": usage(&stats),
    }))
    .into_response())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn long_thinking_keeps_only_its_end() {
        let mut message = json!({"reasoning_content": "abcdé-fgh"});
        shorten_thinking(&mut message, 4);
        assert_eq!(message["reasoning_content"], "...-fgh");
        shorten_thinking(&mut message, 100);
        assert_eq!(message["reasoning_content"], "...-fgh");
        shorten_thinking(&mut message, 0);
        assert_eq!(message["reasoning_content"], "");
    }

    #[test]
    fn images_are_cut_out_of_the_prompt_in_order() {
        let mut images = Images::default();
        let first = images.add(vec![1]);
        let second = images.add(vec![2]);
        let parts = images.split(format!("a{first}b{second}c"));
        let seen: Vec<String> = parts
            .iter()
            .map(|p| match p {
                Part::Text(t) => t.clone(),
                Part::Image(b) => format!("image{}", b[0]),
            })
            .collect();
        assert_eq!(seen, ["a", "image1", "b", "image2", "c"]);
    }
}
