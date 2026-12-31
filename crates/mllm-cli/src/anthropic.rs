//! Anthropic Messages API (`POST /v1/messages`) translation and SSE streaming.
//!
//! Enables Claude Code and standard Anthropic SDK clients to run multi-turn
//! tool-calling and extended-thinking sessions against `mllm serve` with full
//! Automatic Prefix Cache (`cache_read_input_tokens`) reporting.

use std::convert::Infallible;
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::Instant;

use axum::Json;
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use mllm_model::{FunctionCall, FunctionDefinition, StreamEvent, StreamOutputParser, ToolCall, ToolDefinition};
use serde::Deserialize;
use serde_json::{Value, json};
use tokio::sync::mpsc;
use tokio_stream::wrappers::UnboundedReceiverStream;

use crate::server::{
    AppState, ChatCompletionRequest, ChatMessage, ContentPart, EngineEvent, ImageUrlField,
    MessageContent, REQ_COUNTER, StopSpec, build_engine_job, parse_completion,
};

#[derive(Debug, Deserialize)]
#[serde(untagged)]
pub enum AnthropicSystem {
    Text(String),
    Blocks(Vec<AnthropicSystemBlock>),
}

#[derive(Debug, Deserialize)]
pub struct AnthropicSystemBlock {
    #[serde(default)]
    pub text: String,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
pub enum AnthropicContent {
    Text(String),
    Blocks(Vec<Value>),
}

#[derive(Debug, Deserialize)]
pub struct AnthropicMessage {
    pub role: String,
    pub content: AnthropicContent,
}

#[derive(Debug, Deserialize)]
pub struct AnthropicTool {
    pub name: String,
    #[serde(default)]
    pub description: Option<String>,
    #[serde(default)]
    pub input_schema: Option<Value>,
}

#[derive(Debug, Deserialize)]
pub struct AnthropicThinking {
    #[serde(rename = "type")]
    pub thinking_type: String,
    #[serde(default)]
    #[allow(dead_code)]
    pub budget_tokens: Option<usize>,
}

#[derive(Debug, Deserialize)]
pub struct AnthropicMessagesRequest {
    pub model: Option<String>,
    pub messages: Vec<AnthropicMessage>,
    #[serde(default)]
    pub system: Option<AnthropicSystem>,
    #[serde(default = "default_anthropic_max_tokens")]
    pub max_tokens: usize,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub top_p: Option<f32>,
    #[serde(default)]
    pub stream: bool,
    #[serde(default)]
    pub stop_sequences: Vec<String>,
    #[serde(default)]
    pub tools: Vec<AnthropicTool>,
    #[serde(default)]
    pub tool_choice: Option<Value>,
    #[serde(default)]
    pub thinking: Option<AnthropicThinking>,
}

fn default_anthropic_max_tokens() -> usize {
    1024
}

fn extract_tool_result_text(content: Option<&Value>) -> String {
    match content {
        None | Some(Value::Null) => String::new(),
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(arr)) => {
            let mut out = String::new();
            for item in arr {
                if let Some(t) = item.get("text").and_then(Value::as_str) {
                    if !out.is_empty() {
                        out.push('\n');
                    }
                    out.push_str(t);
                }
            }
            out
        }
        Some(other) => other.to_string(),
    }
}

fn map_anthropic_tool_choice(tc: Option<Value>) -> Result<Option<Value>, String> {
    let Some(v) = tc else {
        return Ok(None);
    };
    let kind = v
        .get("type")
        .and_then(Value::as_str)
        .ok_or_else(|| "anthropic tool_choice requires `type`".to_string())?;
    match kind {
        "auto" => Ok(Some(json!("auto"))),
        "none" => Ok(Some(json!("none"))),
        "any" => Ok(Some(json!("required"))),
        "tool" => {
            let name = v
                .get("name")
                .and_then(Value::as_str)
                .filter(|n| !n.is_empty())
                .ok_or_else(|| "anthropic tool_choice type=tool requires `name`".to_string())?;
            Ok(Some(json!({
                "type": "function",
                "function": { "name": name }
            })))
        }
        other => Err(format!("unsupported anthropic tool_choice type: {other}")),
    }
}

/// Translates an Anthropic `POST /v1/messages` request into our unified `ChatCompletionRequest`.
pub fn translate_anthropic_request(
    req: AnthropicMessagesRequest,
) -> Result<ChatCompletionRequest, String> {
    let mut messages: Vec<ChatMessage> = Vec::new();

    if let Some(sys) = req.system {
        let sys_text = match sys {
            AnthropicSystem::Text(s) => s,
            AnthropicSystem::Blocks(blocks) => blocks
                .into_iter()
                .map(|b| b.text)
                .filter(|s| !s.is_empty())
                .collect::<Vec<_>>()
                .join("\n"),
        };
        if !sys_text.is_empty() {
            messages.push(ChatMessage {
                role: "system".to_string(),
                content: Some(MessageContent::Text(sys_text)),
                tool_calls: Vec::new(),
                tool_call_id: None,
                name: None,
            });
        }
    }

    for msg in req.messages {
        match msg.content {
            AnthropicContent::Text(s) => {
                messages.push(ChatMessage {
                    role: msg.role,
                    content: Some(MessageContent::Text(s)),
                    tool_calls: Vec::new(),
                    tool_call_id: None,
                    name: None,
                });
            }
            AnthropicContent::Blocks(blocks) => {
                let mut parts: Vec<ContentPart> = Vec::new();
                let mut tool_calls: Vec<ToolCall> = Vec::new();
                let mut tool_results: Vec<ChatMessage> = Vec::new();

                for block in blocks {
                    let btype = block.get("type").and_then(Value::as_str).unwrap_or("");
                    match btype {
                        "text" => {
                            if let Some(text) = block.get("text").and_then(Value::as_str) {
                                parts.push(ContentPart::Text {
                                    text: text.to_string(),
                                });
                            }
                        }
                        "thinking" | "redacted_thinking" => {
                            // Past assistant thinking blocks are intentionally omitted from
                            // follow-up prompt history (standard Claude/Qwen convention).
                        }
                        "image" => {
                            if let Some(src) = block.get("source") {
                                let stype = src.get("type").and_then(Value::as_str).unwrap_or("");
                                if stype == "base64" {
                                    let media = src
                                        .get("media_type")
                                        .and_then(Value::as_str)
                                        .unwrap_or("image/png");
                                    if let Some(data) = src.get("data").and_then(Value::as_str) {
                                        parts.push(ContentPart::ImageUrl {
                                            image_url: ImageUrlField {
                                                url: format!("data:{media};base64,{data}"),
                                            },
                                        });
                                    }
                                } else if stype == "url"
                                    && let Some(url) = src.get("url").and_then(Value::as_str)
                                {
                                    parts.push(ContentPart::ImageUrl {
                                        image_url: ImageUrlField {
                                            url: url.to_string(),
                                        },
                                    });
                                }
                            }
                        }
                        "tool_use" => {
                            let id = block
                                .get("id")
                                .and_then(Value::as_str)
                                .unwrap_or("toolu_0")
                                .to_string();
                            let name = block
                                .get("name")
                                .and_then(Value::as_str)
                                .unwrap_or("")
                                .to_string();
                            let input = block.get("input").cloned().unwrap_or_else(|| json!({}));
                            let arguments = serde_json::to_string(&input)
                                .unwrap_or_else(|_| "{}".to_string());
                            tool_calls.push(ToolCall {
                                id,
                                call_type: "function".to_string(),
                                function: FunctionCall { name, arguments },
                            });
                        }
                        "tool_result" => {
                            let tool_use_id = block
                                .get("tool_use_id")
                                .and_then(Value::as_str)
                                .map(str::to_string);
                            let text = extract_tool_result_text(block.get("content"));
                            tool_results.push(ChatMessage {
                                role: "tool".to_string(),
                                content: Some(MessageContent::Text(text)),
                                tool_calls: Vec::new(),
                                tool_call_id: tool_use_id,
                                name: None,
                            });
                        }
                        _ => {}
                    }
                }

                // Emit tool_result blocks first (in Anthropic user turns, tool_results precede any trailing text).
                messages.extend(tool_results);

                if !parts.is_empty() || !tool_calls.is_empty() {
                    let content = if parts.is_empty() {
                        None
                    } else if parts.len() == 1
                        && matches!(&parts[0], ContentPart::Text { .. })
                    {
                        match parts.into_iter().next().unwrap() {
                            ContentPart::Text { text } => Some(MessageContent::Text(text)),
                            _ => unreachable!(),
                        }
                    } else {
                        Some(MessageContent::Parts(parts))
                    };
                    messages.push(ChatMessage {
                        role: msg.role,
                        content,
                        tool_calls,
                        tool_call_id: None,
                        name: None,
                    });
                }
            }
        }
    }

    let tools: Vec<ToolDefinition> = req
        .tools
        .into_iter()
        .map(|t| ToolDefinition {
            tool_type: "function".to_string(),
            function: FunctionDefinition {
                name: t.name,
                description: t.description,
                parameters: t.input_schema,
            },
        })
        .collect();

    let tool_choice = map_anthropic_tool_choice(req.tool_choice)?;
    let enable_thinking = req
        .thinking
        .map(|t| !t.thinking_type.eq_ignore_ascii_case("disabled"));
    let stop = if req.stop_sequences.is_empty() {
        None
    } else {
        Some(StopSpec::Multiple(req.stop_sequences))
    };

    Ok(ChatCompletionRequest {
        model: req.model,
        messages,
        max_tokens: req.max_tokens,
        max_completion_tokens: None,
        temperature: req.temperature.unwrap_or(0.0),
        top_p: req.top_p.unwrap_or(0.9),
        seed: 42,
        stream: req.stream,
        tools,
        tool_choice,
        response_format: None,
        stop,
        enable_thinking,
        reasoning_effort: None,
    })
}

fn map_stop_reason(finish_reason: &str, has_tool_calls: bool) -> &'static str {
    if has_tool_calls {
        "tool_use"
    } else if finish_reason == "length" {
        "max_tokens"
    } else {
        "end_turn"
    }
}

fn send_sse(
    tx: &mpsc::UnboundedSender<Result<Event, Infallible>>,
    event_name: &str,
    payload: Value,
) -> bool {
    tx.send(Ok(Event::default()
        .event(event_name)
        .data(payload.to_string())))
        .is_ok()
}

pub async fn messages_handler(
    State(state): State<Arc<AppState>>,
    Json(req): Json<AnthropicMessagesRequest>,
) -> Response {
    let req_num = REQ_COUNTER.fetch_add(1, Ordering::Relaxed);
    let msg_id = format!("msg_mllm_{req_num}");
    let stream = req.stream;
    let requested_model = req.model.clone();
    let _enqueued_at = Instant::now();

    let chat_req = match translate_anthropic_request(req) {
        Ok(r) => r,
        Err(error) => {
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({
                    "type": "error",
                    "error": { "type": "invalid_request_error", "message": error }
                })),
            )
                .into_response();
        }
    };

    let (active_id, active_type) = state.active_model_info();
    let model_name = requested_model.clone().unwrap_or(active_id);

    let (tx, mut rx) = mpsc::unbounded_channel::<EngineEvent>();
    let job = match build_engine_job(chat_req, requested_model, tx) {
        Ok(job) => job,
        Err(error) => {
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({
                    "type": "error",
                    "error": { "type": "invalid_request_error", "message": error }
                })),
            )
                .into_response();
        }
    };
    let enable_thinking = job.enable_thinking;

    if state.job_tx.send(job).is_err() {
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({
                "type": "error",
                "error": { "type": "api_error", "message": "engine worker unavailable" }
            })),
        )
            .into_response();
    }

    if stream {
        let (sse_tx, sse_rx) = mpsc::unbounded_channel::<Result<Event, Infallible>>();
        tokio::spawn(async move {
            let mut model_type = active_type;
            let mut initial_in_thought = model_type.starts_with("qwen4") && enable_thinking;
            let mut parser =
                StreamOutputParser::new_with_thinking(&model_type, req_num, initial_in_thought);

            // Track open Anthropic content block state: None | Some((index, "thinking"|"text"))
            let mut open_block: Option<(usize, &'static str)> = None;
            let mut next_block_idx: usize = 0;
            let mut sent_start = false;

            let ensure_started = |sent_start: &mut bool| -> bool {
                if !*sent_start {
                    *sent_start = true;
                    return send_sse(
                        &sse_tx,
                        "message_start",
                        json!({
                            "type": "message_start",
                            "message": {
                                "id": msg_id,
                                "type": "message",
                                "role": "assistant",
                                "model": model_name,
                                "content": [],
                                "stop_reason": Value::Null,
                                "stop_sequence": Value::Null,
                                "usage": {
                                    "input_tokens": 0,
                                    "cache_creation_input_tokens": 0,
                                    "cache_read_input_tokens": 0,
                                    "output_tokens": 0
                                }
                            }
                        }),
                    );
                }
                true
            };

            let close_open_block = |open_block: &mut Option<(usize, &'static str)>| -> bool {
                if let Some((idx, _)) = open_block.take() {
                    return send_sse(
                        &sse_tx,
                        "content_block_stop",
                        json!({ "type": "content_block_stop", "index": idx }),
                    );
                }
                true
            };

            let emit_sev = |sev: StreamEvent,
                                sent_start: &mut bool,
                                open_block: &mut Option<(usize, &'static str)>,
                                next_block_idx: &mut usize|
             -> bool {
                if !ensure_started(sent_start) {
                    return false;
                }
                match sev {
                    StreamEvent::Reasoning(r) => {
                        if r.is_empty() {
                            return true;
                        }
                        if !matches!(open_block, Some((_, "thinking"))) {
                            if !close_open_block(open_block) {
                                return false;
                            }
                            let idx = *next_block_idx;
                            *next_block_idx += 1;
                            if !send_sse(
                                &sse_tx,
                                "content_block_start",
                                json!({
                                    "type": "content_block_start",
                                    "index": idx,
                                    "content_block": { "type": "thinking", "thinking": "" }
                                }),
                            ) {
                                return false;
                            }
                            *open_block = Some((idx, "thinking"));
                        }
                        let idx = open_block.unwrap().0;
                        send_sse(
                            &sse_tx,
                            "content_block_delta",
                            json!({
                                "type": "content_block_delta",
                                "index": idx,
                                "delta": { "type": "thinking_delta", "thinking": r }
                            }),
                        )
                    }
                    StreamEvent::Content(c) => {
                        if c.is_empty() {
                            return true;
                        }
                        if !matches!(open_block, Some((_, "text"))) {
                            if !close_open_block(open_block) {
                                return false;
                            }
                            let idx = *next_block_idx;
                            *next_block_idx += 1;
                            if !send_sse(
                                &sse_tx,
                                "content_block_start",
                                json!({
                                    "type": "content_block_start",
                                    "index": idx,
                                    "content_block": { "type": "text", "text": "" }
                                }),
                            ) {
                                return false;
                            }
                            *open_block = Some((idx, "text"));
                        }
                        let idx = open_block.unwrap().0;
                        send_sse(
                            &sse_tx,
                            "content_block_delta",
                            json!({
                                "type": "content_block_delta",
                                "index": idx,
                                "delta": { "type": "text_delta", "text": c }
                            }),
                        )
                    }
                    StreamEvent::ToolCall { call, .. } => {
                        if !close_open_block(open_block) {
                            return false;
                        }
                        let idx = *next_block_idx;
                        *next_block_idx += 1;
                        if !send_sse(
                            &sse_tx,
                            "content_block_start",
                            json!({
                                "type": "content_block_start",
                                "index": idx,
                                "content_block": {
                                    "type": "tool_use",
                                    "id": call.id,
                                    "name": call.function.name,
                                    "input": {}
                                }
                            }),
                        ) {
                            return false;
                        }
                        if !call.function.arguments.is_empty()
                            && !send_sse(
                                &sse_tx,
                                "content_block_delta",
                                json!({
                                    "type": "content_block_delta",
                                    "index": idx,
                                    "delta": {
                                        "type": "input_json_delta",
                                        "partial_json": call.function.arguments
                                    }
                                }),
                            )
                        {
                            return false;
                        }
                        send_sse(
                            &sse_tx,
                            "content_block_stop",
                            json!({ "type": "content_block_stop", "index": idx }),
                        )
                    }
                }
            };

            while let Some(ev) = rx.recv().await {
                match ev {
                    EngineEvent::ModelSwitched(new_type) => {
                        model_type = new_type;
                        initial_in_thought = model_type.starts_with("qwen4") && enable_thinking;
                        parser = StreamOutputParser::new_with_thinking(
                            &model_type,
                            req_num,
                            initial_in_thought,
                        );
                    }
                    EngineEvent::Delta(piece) => {
                        for sev in parser.push(&piece) {
                            if !emit_sev(sev, &mut sent_start, &mut open_block, &mut next_block_idx)
                            {
                                return;
                            }
                        }
                    }
                    EngineEvent::Done {
                        info,
                        finish_reason,
                    } => {
                        for sev in parser.finish() {
                            if !emit_sev(sev, &mut sent_start, &mut open_block, &mut next_block_idx)
                            {
                                return;
                            }
                        }
                        let _ = ensure_started(&mut sent_start);
                        let _ = close_open_block(&mut open_block);
                        let stop_reason = map_stop_reason(finish_reason, parser.has_tool_calls());
                        let uncached_input = info.prompt_tokens.saturating_sub(info.cached_tokens);
                        let _ = send_sse(
                            &sse_tx,
                            "message_delta",
                            json!({
                                "type": "message_delta",
                                "delta": {
                                    "stop_reason": stop_reason,
                                    "stop_sequence": Value::Null
                                },
                                "usage": {
                                    "input_tokens": uncached_input,
                                    "cache_creation_input_tokens": 0,
                                    "cache_read_input_tokens": info.cached_tokens,
                                    "output_tokens": info.completion_tokens
                                }
                            }),
                        );
                        let _ = send_sse(&sse_tx, "message_stop", json!({ "type": "message_stop" }));
                        return;
                    }
                    EngineEvent::Error(msg) => {
                        let _ = send_sse(
                            &sse_tx,
                            "error",
                            json!({
                                "type": "error",
                                "error": { "type": "api_error", "message": msg }
                            }),
                        );
                        return;
                    }
                }
            }
        });

        let stream = UnboundedReceiverStream::new(sse_rx);
        Sse::new(stream)
            .keep_alive(KeepAlive::default())
            .into_response()
    } else {
        let mut raw_text = String::new();
        let mut model_type = active_type;
        while let Some(ev) = rx.recv().await {
            match ev {
                EngineEvent::ModelSwitched(new_type) => {
                    model_type = new_type;
                }
                EngineEvent::Delta(piece) => raw_text.push_str(&piece),
                EngineEvent::Done {
                    info,
                    finish_reason,
                } => {
                    let initial_in_thought = model_type.starts_with("qwen4") && enable_thinking;
                    let parsed =
                        parse_completion(&model_type, &raw_text, req_num, initial_in_thought, false);
                    let mut content_blocks: Vec<Value> = Vec::new();
                    if let Some(rc) = parsed.reasoning_content
                        && !rc.is_empty()
                    {
                        content_blocks.push(json!({
                            "type": "thinking",
                            "thinking": rc
                        }));
                    }
                    if let Some(text) = parsed.content
                        && !text.is_empty()
                    {
                        content_blocks.push(json!({
                            "type": "text",
                            "text": text
                        }));
                    }
                    let has_tools = !parsed.tool_calls.is_empty();
                    for tc in parsed.tool_calls {
                        let input: Value = serde_json::from_str(&tc.function.arguments)
                            .unwrap_or_else(|_| json!({ "raw": tc.function.arguments }));
                        content_blocks.push(json!({
                            "type": "tool_use",
                            "id": tc.id,
                            "name": tc.function.name,
                            "input": input
                        }));
                    }
                    let stop_reason = map_stop_reason(finish_reason, has_tools);
                    let uncached_input = info.prompt_tokens.saturating_sub(info.cached_tokens);
                    return Json(json!({
                        "id": msg_id,
                        "type": "message",
                        "role": "assistant",
                        "model": model_name,
                        "content": content_blocks,
                        "stop_reason": stop_reason,
                        "stop_sequence": Value::Null,
                        "usage": {
                            "input_tokens": uncached_input,
                            "cache_creation_input_tokens": 0,
                            "cache_read_input_tokens": info.cached_tokens,
                            "output_tokens": info.completion_tokens
                        }
                    }))
                    .into_response();
                }
                EngineEvent::Error(msg) => {
                    return (
                        StatusCode::INTERNAL_SERVER_ERROR,
                        Json(json!({
                            "type": "error",
                            "error": { "type": "api_error", "message": msg }
                        })),
                    )
                        .into_response();
                }
            }
        }
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({
                "type": "error",
                "error": { "type": "api_error", "message": "engine worker terminated unexpectedly" }
            })),
        )
            .into_response()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn translates_anthropic_tools_thinking_and_tool_results() {
        let req: AnthropicMessagesRequest = serde_json::from_value(json!({
            "model": "claude-sonnet-4-20250514",
            "max_tokens": 512,
            "system": [{ "type": "text", "text": "You are a coding assistant." }],
            "thinking": { "type": "enabled", "budget_tokens": 1024 },
            "tools": [{
                "name": "read_file",
                "description": "Read a file",
                "input_schema": { "type": "object", "properties": { "path": { "type": "string" } } }
            }],
            "tool_choice": { "type": "tool", "name": "read_file" },
            "messages": [
                { "role": "user", "content": "Inspect main.rs" },
                {
                    "role": "assistant",
                    "content": [
                        { "type": "thinking", "thinking": "Let me read main.rs" },
                        { "type": "tool_use", "id": "toolu_1", "name": "read_file", "input": { "path": "src/main.rs" } }
                    ]
                },
                {
                    "role": "user",
                    "content": [
                        { "type": "tool_result", "tool_use_id": "toolu_1", "content": "fn main() {}" },
                        { "type": "text", "text": "Summarize it." }
                    ]
                }
            ]
        }))
        .unwrap();

        let chat = translate_anthropic_request(req).unwrap();
        assert_eq!(chat.enable_thinking, Some(true));
        assert_eq!(chat.tools.len(), 1);
        assert_eq!(chat.tools[0].function.name, "read_file");
        assert_eq!(
            chat.tool_choice,
            Some(json!({ "type": "function", "function": { "name": "read_file" } }))
        );
        // system + user + assistant(tool_call) + tool(result) + user(text)
        assert_eq!(chat.messages.len(), 5);
        assert_eq!(chat.messages[0].role, "system");
        assert_eq!(chat.messages[2].role, "assistant");
        assert_eq!(chat.messages[2].tool_calls.len(), 1);
        assert_eq!(chat.messages[2].tool_calls[0].id, "toolu_1");
        assert_eq!(chat.messages[3].role, "tool");
        assert_eq!(chat.messages[3].tool_call_id.as_deref(), Some("toolu_1"));
        assert_eq!(chat.messages[4].role, "user");
    }
}
