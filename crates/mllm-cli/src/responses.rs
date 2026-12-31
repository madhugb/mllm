//! OpenAI Responses API (`POST /v1/responses`) translation and SSE streaming.

use std::convert::Infallible;
use std::sync::Arc;
use std::sync::atomic::Ordering;

use axum::Json;
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use mllm_model::{
    FunctionCall, FunctionDefinition, ResponseFormat, StreamEvent, StreamOutputParser, ToolCall,
    ToolDefinition,
};
use serde::Deserialize;
use serde_json::{Value, json};
use tokio::sync::mpsc;
use tokio_stream::wrappers::UnboundedReceiverStream;

use crate::server::{
    AppState, ChatCompletionRequest, ChatMessage, ContentPart, EngineEvent, ImageUrlField,
    MessageContent, REQ_COUNTER, build_engine_job, parse_completion, unix_timestamp,
};

#[derive(Debug, Deserialize)]
#[serde(untagged)]
pub enum ResponsesInput {
    Text(String),
    Items(Vec<Value>),
}

#[derive(Debug, Deserialize)]
pub struct ResponsesReasoning {
    #[serde(default)]
    pub effort: Option<String>,
}

#[derive(Debug, Deserialize)]
pub struct ResponsesTextConfig {
    #[serde(default)]
    pub format: Option<ResponseFormat>,
}

#[derive(Debug, Deserialize)]
pub struct ResponsesRequest {
    pub model: Option<String>,
    pub input: ResponsesInput,
    #[serde(default)]
    pub instructions: Option<String>,
    #[serde(default)]
    pub max_output_tokens: Option<usize>,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub top_p: Option<f32>,
    #[serde(default)]
    pub stream: bool,
    #[serde(default)]
    pub tools: Vec<Value>,
    #[serde(default)]
    pub tool_choice: Option<Value>,
    #[serde(default)]
    pub reasoning: Option<ResponsesReasoning>,
    #[serde(default)]
    pub text: Option<ResponsesTextConfig>,
}

fn parse_responses_tool(v: Value) -> Option<ToolDefinition> {
    let kind = v.get("type").and_then(Value::as_str).unwrap_or("function");
    if kind != "function" {
        return None;
    }
    if let Some(f) = v.get("function") {
        let name = f.get("name")?.as_str()?.to_string();
        return Some(ToolDefinition {
            tool_type: "function".to_string(),
            function: FunctionDefinition {
                name,
                description: f
                    .get("description")
                    .and_then(Value::as_str)
                    .map(str::to_string),
                parameters: f.get("parameters").cloned(),
            },
        });
    }
    let name = v.get("name")?.as_str()?.to_string();
    Some(ToolDefinition {
        tool_type: "function".to_string(),
        function: FunctionDefinition {
            name,
            description: v
                .get("description")
                .and_then(Value::as_str)
                .map(str::to_string),
            parameters: v.get("parameters").cloned(),
        },
    })
}

fn map_responses_tool_choice(tc: Option<Value>) -> Option<Value> {
    let v = tc?;
    if v.is_string() {
        return Some(v);
    }
    if v.get("type").and_then(Value::as_str) == Some("function")
        && let Some(name) = v.get("name").and_then(Value::as_str)
    {
        return Some(json!({
            "type": "function",
            "function": { "name": name }
        }));
    }
    Some(v)
}

pub fn translate_responses_request(req: ResponsesRequest) -> Result<ChatCompletionRequest, String> {
    let mut messages: Vec<ChatMessage> = Vec::new();

    if let Some(instr) = req.instructions
        && !instr.is_empty()
    {
        messages.push(ChatMessage {
            role: "system".to_string(),
            content: Some(MessageContent::Text(instr)),
            tool_calls: Vec::new(),
            tool_call_id: None,
            name: None,
        });
    }

    match req.input {
        ResponsesInput::Text(s) => {
            messages.push(ChatMessage {
                role: "user".to_string(),
                content: Some(MessageContent::Text(s)),
                tool_calls: Vec::new(),
                tool_call_id: None,
                name: None,
            });
        }
        ResponsesInput::Items(items) => {
            for item in items {
                let itype = item.get("type").and_then(Value::as_str).unwrap_or("message");
                match itype {
                    "function_call" => {
                        let call_id = item
                            .get("call_id")
                            .or_else(|| item.get("id"))
                            .and_then(Value::as_str)
                            .unwrap_or("call_0")
                            .to_string();
                        let name = item
                            .get("name")
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .to_string();
                        let arguments = item
                            .get("arguments")
                            .and_then(Value::as_str)
                            .unwrap_or("{}")
                            .to_string();
                        messages.push(ChatMessage {
                            role: "assistant".to_string(),
                            content: None,
                            tool_calls: vec![ToolCall {
                                id: call_id,
                                call_type: "function".to_string(),
                                function: FunctionCall { name, arguments },
                            }],
                            tool_call_id: None,
                            name: None,
                        });
                    }
                    "function_call_output" => {
                        let call_id = item
                            .get("call_id")
                            .and_then(Value::as_str)
                            .map(str::to_string);
                        let output = match item.get("output") {
                            Some(Value::String(s)) => s.clone(),
                            Some(v) => v.to_string(),
                            None => String::new(),
                        };
                        messages.push(ChatMessage {
                            role: "tool".to_string(),
                            content: Some(MessageContent::Text(output)),
                            tool_calls: Vec::new(),
                            tool_call_id: call_id,
                            name: None,
                        });
                    }
                    _ => {
                        let role = item
                            .get("role")
                            .and_then(Value::as_str)
                            .unwrap_or("user")
                            .to_string();
                        let content = match item.get("content") {
                            Some(Value::String(s)) => Some(MessageContent::Text(s.clone())),
                            Some(Value::Array(arr)) => {
                                let mut parts = Vec::new();
                                for p in arr {
                                    let ptype = p.get("type").and_then(Value::as_str).unwrap_or("");
                                    match ptype {
                                        "input_text" | "output_text" | "text" => {
                                            if let Some(t) = p.get("text").and_then(Value::as_str) {
                                                parts.push(ContentPart::Text {
                                                    text: t.to_string(),
                                                });
                                            }
                                        }
                                        "input_image" | "image_url" => {
                                            let url = p
                                                .get("image_url")
                                                .and_then(|u| {
                                                    u.as_str().or_else(|| {
                                                        u.get("url").and_then(Value::as_str)
                                                    })
                                                })
                                                .map(str::to_string);
                                            if let Some(url) = url {
                                                parts.push(ContentPart::ImageUrl {
                                                    image_url: ImageUrlField { url },
                                                });
                                            }
                                        }
                                        _ => {}
                                    }
                                }
                                if parts.is_empty() {
                                    None
                                } else {
                                    Some(MessageContent::Parts(parts))
                                }
                            }
                            _ => None,
                        };
                        messages.push(ChatMessage {
                            role,
                            content,
                            tool_calls: Vec::new(),
                            tool_call_id: None,
                            name: None,
                        });
                    }
                }
            }
        }
    }

    let tools: Vec<ToolDefinition> = req.tools.into_iter().filter_map(parse_responses_tool).collect();
    let tool_choice = map_responses_tool_choice(req.tool_choice);
    let reasoning_effort = req.reasoning.and_then(|r| r.effort);
    let response_format = req.text.and_then(|t| t.format);

    Ok(ChatCompletionRequest {
        model: req.model,
        messages,
        max_tokens: req.max_output_tokens.unwrap_or(1024),
        max_completion_tokens: None,
        temperature: req.temperature.unwrap_or(0.0),
        top_p: req.top_p.unwrap_or(0.9),
        seed: 42,
        stream: req.stream,
        tools,
        tool_choice,
        response_format,
        stop: None,
        enable_thinking: None,
        reasoning_effort,
    })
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

pub async fn responses_handler(
    State(state): State<Arc<AppState>>,
    Json(req): Json<ResponsesRequest>,
) -> Response {
    let req_num = REQ_COUNTER.fetch_add(1, Ordering::Relaxed);
    let resp_id = format!("resp_mllm_{req_num}");
    let created = unix_timestamp();
    let stream = req.stream;
    let requested_model = req.model.clone();

    let chat_req = match translate_responses_request(req) {
        Ok(r) => r,
        Err(error) => {
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({ "error": { "message": error } })),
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
                Json(json!({ "error": { "message": error } })),
            )
                .into_response();
        }
    };
    let json_output = job
        .response_format
        .as_ref()
        .is_some_and(ResponseFormat::is_json);
    let enable_thinking = job.enable_thinking;

    if state.job_tx.send(job).is_err() {
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({ "error": { "message": "engine worker unavailable" } })),
        )
            .into_response();
    }

    if stream {
        let (sse_tx, sse_rx) = mpsc::unbounded_channel::<Result<Event, Infallible>>();
        tokio::spawn(async move {
            let mut model_type = active_type;
            let mut initial_in_thought =
                model_type.starts_with("qwen4") && !json_output && enable_thinking;
            let mut parser =
                StreamOutputParser::new_with_thinking(&model_type, req_num, initial_in_thought);

            let _ = send_sse(
                &sse_tx,
                "response.created",
                json!({
                    "type": "response.created",
                    "response": {
                        "id": resp_id,
                        "object": "response",
                        "created_at": created,
                        "status": "in_progress",
                        "model": model_name,
                        "output": []
                    }
                }),
            );

            let msg_item_id = format!("msg_mllm_{req_num}");
            let mut msg_opened = false;
            let mut full_text = String::new();
            let mut full_reasoning = String::new();
            let mut tool_items: Vec<Value> = Vec::new();
            let mut output_index: usize = 0;

            let handle_sev = |sev: StreamEvent,
                                  msg_opened: &mut bool,
                                  full_text: &mut String,
                                  full_reasoning: &mut String,
                                  tool_items: &mut Vec<Value>,
                                  output_index: &mut usize|
             -> bool {
                match sev {
                    StreamEvent::Reasoning(r) => {
                        if r.is_empty() {
                            return true;
                        }
                        full_reasoning.push_str(&r);
                        send_sse(
                            &sse_tx,
                            "response.reasoning_summary_text.delta",
                            json!({
                                "type": "response.reasoning_summary_text.delta",
                                "delta": r
                            }),
                        )
                    }
                    StreamEvent::Content(c) => {
                        if c.is_empty() {
                            return true;
                        }
                        if !*msg_opened {
                            *msg_opened = true;
                            let idx = *output_index;
                            *output_index += 1;
                            if !send_sse(
                                &sse_tx,
                                "response.output_item.added",
                                json!({
                                    "type": "response.output_item.added",
                                    "output_index": idx,
                                    "item": {
                                        "id": msg_item_id,
                                        "type": "message",
                                        "role": "assistant",
                                        "status": "in_progress",
                                        "content": []
                                    }
                                }),
                            ) {
                                return false;
                            }
                        }
                        full_text.push_str(&c);
                        send_sse(
                            &sse_tx,
                            "response.output_text.delta",
                            json!({
                                "type": "response.output_text.delta",
                                "item_id": msg_item_id,
                                "content_index": 0,
                                "delta": c
                            }),
                        )
                    }
                    StreamEvent::ToolCall { call, .. } => {
                        let idx = *output_index;
                        *output_index += 1;
                        let fc_id = format!("fc_mllm_{req_num}_{idx}");
                        let item = json!({
                            "id": fc_id,
                            "type": "function_call",
                            "call_id": call.id,
                            "name": call.function.name,
                            "arguments": call.function.arguments,
                            "status": "completed"
                        });
                        if !send_sse(
                            &sse_tx,
                            "response.output_item.added",
                            json!({
                                "type": "response.output_item.added",
                                "output_index": idx,
                                "item": {
                                    "id": fc_id,
                                    "type": "function_call",
                                    "call_id": call.id,
                                    "name": call.function.name,
                                    "arguments": "",
                                    "status": "in_progress"
                                }
                            }),
                        ) {
                            return false;
                        }
                        if !send_sse(
                            &sse_tx,
                            "response.function_call_arguments.delta",
                            json!({
                                "type": "response.function_call_arguments.delta",
                                "item_id": fc_id,
                                "output_index": idx,
                                "delta": call.function.arguments
                            }),
                        ) {
                            return false;
                        }
                        if !send_sse(
                            &sse_tx,
                            "response.output_item.done",
                            json!({
                                "type": "response.output_item.done",
                                "output_index": idx,
                                "item": item
                            }),
                        ) {
                            return false;
                        }
                        tool_items.push(item);
                        true
                    }
                }
            };

            while let Some(ev) = rx.recv().await {
                match ev {
                    EngineEvent::ModelSwitched(new_type) => {
                        model_type = new_type;
                        initial_in_thought =
                            model_type.starts_with("qwen4") && !json_output && enable_thinking;
                        parser = StreamOutputParser::new_with_thinking(
                            &model_type,
                            req_num,
                            initial_in_thought,
                        );
                    }
                    EngineEvent::Delta(piece) => {
                        let events = if json_output {
                            vec![StreamEvent::Content(piece)]
                        } else {
                            parser.push(&piece)
                        };
                        for sev in events {
                            if !handle_sev(
                                sev,
                                &mut msg_opened,
                                &mut full_text,
                                &mut full_reasoning,
                                &mut tool_items,
                                &mut output_index,
                            ) {
                                return;
                            }
                        }
                    }
                    EngineEvent::Done { info, .. } => {
                        for sev in parser.finish() {
                            if !handle_sev(
                                sev,
                                &mut msg_opened,
                                &mut full_text,
                                &mut full_reasoning,
                                &mut tool_items,
                                &mut output_index,
                            ) {
                                return;
                            }
                        }
                        let mut final_output: Vec<Value> = Vec::new();
                        if !full_reasoning.is_empty() {
                            final_output.push(json!({
                                "id": format!("rs_mllm_{req_num}"),
                                "type": "reasoning",
                                "summary": [{ "type": "summary_text", "text": full_reasoning }]
                            }));
                        }
                        if msg_opened {
                            let msg_item = json!({
                                "id": msg_item_id,
                                "type": "message",
                                "role": "assistant",
                                "status": "completed",
                                "content": [{
                                    "type": "output_text",
                                    "text": full_text,
                                    "annotations": []
                                }]
                            });
                            let _ = send_sse(
                                &sse_tx,
                                "response.output_text.done",
                                json!({
                                    "type": "response.output_text.done",
                                    "item_id": msg_item_id,
                                    "content_index": 0,
                                    "text": full_text
                                }),
                            );
                            let _ = send_sse(
                                &sse_tx,
                                "response.output_item.done",
                                json!({
                                    "type": "response.output_item.done",
                                    "output_index": 0,
                                    "item": msg_item
                                }),
                            );
                            final_output.push(msg_item);
                        }
                        final_output.extend(tool_items);
                        let _ = send_sse(
                            &sse_tx,
                            "response.completed",
                            json!({
                                "type": "response.completed",
                                "response": {
                                    "id": resp_id,
                                    "object": "response",
                                    "created_at": created,
                                    "status": "completed",
                                    "model": model_name,
                                    "output": final_output,
                                    "output_text": full_text,
                                    "usage": {
                                        "input_tokens": info.prompt_tokens,
                                        "input_tokens_details": { "cached_tokens": info.cached_tokens },
                                        "output_tokens": info.completion_tokens,
                                        "total_tokens": info.prompt_tokens + info.completion_tokens
                                    }
                                }
                            }),
                        );
                        return;
                    }
                    EngineEvent::Error(msg) => {
                        let _ = send_sse(
                            &sse_tx,
                            "error",
                            json!({ "type": "error", "message": msg }),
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
                EngineEvent::Done { info, .. } => {
                    let initial_in_thought =
                        model_type.starts_with("qwen4") && !json_output && enable_thinking;
                    let parsed = parse_completion(
                        &model_type,
                        &raw_text,
                        req_num,
                        initial_in_thought,
                        json_output,
                    );
                    let mut output: Vec<Value> = Vec::new();
                    if let Some(rc) = parsed.reasoning_content
                        && !rc.is_empty()
                    {
                        output.push(json!({
                            "id": format!("rs_mllm_{req_num}"),
                            "type": "reasoning",
                            "summary": [{ "type": "summary_text", "text": rc }]
                        }));
                    }
                    let output_text = parsed.content.clone().unwrap_or_default();
                    if !output_text.is_empty() {
                        output.push(json!({
                            "id": format!("msg_mllm_{req_num}"),
                            "type": "message",
                            "role": "assistant",
                            "status": "completed",
                            "content": [{
                                "type": "output_text",
                                "text": output_text,
                                "annotations": []
                            }]
                        }));
                    }
                    for (idx, tc) in parsed.tool_calls.into_iter().enumerate() {
                        output.push(json!({
                            "id": format!("fc_mllm_{req_num}_{idx}"),
                            "type": "function_call",
                            "call_id": tc.id,
                            "name": tc.function.name,
                            "arguments": tc.function.arguments,
                            "status": "completed"
                        }));
                    }
                    return Json(json!({
                        "id": resp_id,
                        "object": "response",
                        "created_at": created,
                        "status": "completed",
                        "model": model_name,
                        "output": output,
                        "output_text": output_text,
                        "usage": {
                            "input_tokens": info.prompt_tokens,
                            "input_tokens_details": { "cached_tokens": info.cached_tokens },
                            "output_tokens": info.completion_tokens,
                            "total_tokens": info.prompt_tokens + info.completion_tokens
                        }
                    }))
                    .into_response();
                }
                EngineEvent::Error(msg) => {
                    return (
                        StatusCode::INTERNAL_SERVER_ERROR,
                        Json(json!({ "error": { "message": msg } })),
                    )
                        .into_response();
                }
            }
        }
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "error": { "message": "engine worker terminated unexpectedly" } })),
        )
            .into_response()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn translates_responses_api_input_tools_and_function_outputs() {
        let req: ResponsesRequest = serde_json::from_value(json!({
            "model": "qwen4:35b",
            "instructions": "Be concise.",
            "max_output_tokens": 256,
            "tools": [{
                "type": "function",
                "name": "get_weather",
                "description": "Fetch weather",
                "parameters": { "type": "object", "properties": { "city": { "type": "string" } } }
            }],
            "tool_choice": { "type": "function", "name": "get_weather" },
            "input": [
                { "role": "user", "content": [{ "type": "input_text", "text": "Weather in NYC?" }] },
                { "type": "function_call", "call_id": "call_1", "name": "get_weather", "arguments": "{\"city\":\"NYC\"}" },
                { "type": "function_call_output", "call_id": "call_1", "output": "{\"temp\": 72}" }
            ]
        }))
        .unwrap();

        let chat = translate_responses_request(req).unwrap();
        assert_eq!(chat.max_tokens, 256);
        assert_eq!(chat.tools.len(), 1);
        assert_eq!(chat.tools[0].function.name, "get_weather");
        assert_eq!(
            chat.tool_choice,
            Some(json!({ "type": "function", "function": { "name": "get_weather" } }))
        );
        assert_eq!(chat.messages.len(), 4);
        assert_eq!(chat.messages[0].role, "system");
        assert_eq!(chat.messages[2].role, "assistant");
        assert_eq!(chat.messages[2].tool_calls[0].id, "call_1");
        assert_eq!(chat.messages[3].role, "tool");
        assert_eq!(chat.messages[3].tool_call_id.as_deref(), Some("call_1"));
    }
}
