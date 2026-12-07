//! Native Tool Calling, Reasoning (`<think>` / `<|channel>thought`), Stop Sequences,
//! and Constrained JSON Output support for Gemma 4 and Qwen/ChatML models.

use serde::{Deserialize, Serialize};
use serde_json::Value;

// ============================================================================
// OpenAI-Compatible Tool & ResponseFormat Types
// ============================================================================

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct FunctionDefinition {
    pub name: String,
    #[serde(default)]
    pub description: Option<String>,
    #[serde(default)]
    pub parameters: Option<Value>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ToolDefinition {
    #[serde(rename = "type")]
    pub tool_type: String,
    pub function: FunctionDefinition,
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize)]
pub struct FunctionCall {
    pub name: String,
    pub arguments: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize)]
pub struct ToolCall {
    pub id: String,
    #[serde(rename = "type")]
    pub call_type: String,
    pub function: FunctionCall,
}

#[derive(Debug, Clone)]
pub struct ChatMsg {
    pub role: String,
    pub content: String,
    pub tool_calls: Vec<ToolCall>,
    pub tool_call_id: Option<String>,
    pub name: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct JsonSchemaSpec {
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    pub description: Option<String>,
    #[serde(default)]
    pub schema: Option<Value>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ResponseFormat {
    Text,
    JsonObject,
    JsonSchema { json_schema: JsonSchemaSpec },
}

impl ResponseFormat {
    pub fn is_json(&self) -> bool {
        matches!(self, ResponseFormat::JsonObject | ResponseFormat::JsonSchema { .. })
    }

    /// Generates a concise system instruction describing the JSON format/schema.
    pub fn system_instruction(&self) -> Option<String> {
        match self {
            ResponseFormat::Text => None,
            ResponseFormat::JsonObject => Some(
                "Respond ONLY with a single valid JSON object. Do not include markdown fences or extra text."
                    .to_string(),
            ),
            ResponseFormat::JsonSchema { json_schema } => {
                let mut s = String::from(
                    "Respond ONLY with a single valid JSON object matching this JSON Schema (no markdown fences or extra text):\n",
                );
                if let Some(schema) = &json_schema.schema {
                    s.push_str(&serde_json::to_string(schema).unwrap_or_default());
                } else {
                    s.push_str("{}");
                }
                Some(s)
            }
        }
    }
}

// ============================================================================
// Native Prompt Formatting (Gemma 4 & Qwen/ChatML)
// ============================================================================

/// Formats an OpenAI message list + optional tool definitions into Gemma 4's official
/// `<|turn>` / `<|tool>` / `<|tool_call>` / `<|tool_response>` chat template.
pub fn format_gemma4_chat(
    messages: &[ChatMsg],
    tools: &[ToolDefinition],
    enable_thinking: bool,
    response_format: Option<&ResponseFormat>,
) -> String {
    let mut s = String::from("<bos>");
    let rf_instr = response_format.and_then(ResponseFormat::system_instruction);
    let has_first_sys = messages
        .first()
        .is_some_and(|m| m.role == "system" || m.role == "developer");

    let mut start_idx = 0usize;
    if enable_thinking || !tools.is_empty() || has_first_sys || rf_instr.is_some() {
        s.push_str("<|turn>system\n");
        if enable_thinking {
            s.push_str("<|think|>\n");
        }
        if has_first_sys {
            s.push_str(messages[0].content.trim());
            start_idx = 1;
        }
        if let Some(instr) = &rf_instr {
            if has_first_sys && !messages[0].content.trim().is_empty() {
                s.push('\n');
            }
            s.push_str(instr);
        }
        for tool in tools {
            s.push_str("<|tool>");
            format_gemma4_tool_declaration(&mut s, &tool.function);
            s.push_str("<tool|>");
        }
        s.push_str("<turn|>\n");
    }

    let loop_msgs = &messages[start_idx..];
    let mut prev_type: Option<&str> = None;

    for (idx, msg) in loop_msgs.iter().enumerate() {
        if msg.role == "tool" {
            continue; // Handled inline right after the preceding assistant tool_calls message
        }
        prev_type = None;
        let role = if msg.role == "assistant" {
            "model"
        } else {
            msg.role.as_str()
        };
        s.push_str("<|turn>");
        s.push_str(role);
        s.push('\n');

        if !msg.tool_calls.is_empty() {
            for tc in &msg.tool_calls {
                s.push_str("<|tool_call>call:");
                s.push_str(&tc.function.name);
                s.push('{');
                if let Ok(Value::Object(map)) = serde_json::from_str::<Value>(&tc.function.arguments) {
                    let mut keys: Vec<&String> = map.keys().collect();
                    keys.sort();
                    for (ki, k) in keys.iter().enumerate() {
                        if ki > 0 {
                            s.push(',');
                        }
                        s.push_str(k);
                        s.push(':');
                        format_gemma4_arg(&mut s, &map[*k], false);
                    }
                } else {
                    s.push_str(tc.function.arguments.trim());
                }
                s.push_str("}<tool_call|>");
            }
            prev_type = Some("tool_call");
        }

        // Forward-scan consecutive role: "tool" responses following assistant tool_calls
        let mut emitted_tool_resp = false;
        if !msg.tool_calls.is_empty() {
            for follow in &loop_msgs[idx + 1..] {
                if follow.role != "tool" {
                    break;
                }
                let mut fn_name = follow
                    .name
                    .as_deref()
                    .unwrap_or("unknown");
                if let Some(tc_id) = &follow.tool_call_id {
                    for tc in &msg.tool_calls {
                        if &tc.id == tc_id {
                            fn_name = tc.function.name.as_str();
                            break;
                        }
                    }
                }
                s.push_str("<|tool_response>response:");
                s.push_str(fn_name);
                s.push('{');
                if let Ok(Value::Object(map)) = serde_json::from_str::<Value>(&follow.content) {
                    let mut keys: Vec<&String> = map.keys().collect();
                    keys.sort();
                    for (ki, k) in keys.iter().enumerate() {
                        if ki > 0 {
                            s.push(',');
                        }
                        s.push_str(k);
                        s.push(':');
                        format_gemma4_arg(&mut s, &map[*k], false);
                    }
                } else {
                    s.push_str("value:");
                    format_gemma4_arg(&mut s, &Value::String(follow.content.clone()), false);
                }
                s.push_str("}<tool_response|>");
                emitted_tool_resp = true;
                prev_type = Some("tool_response");
            }
        }

        let trimmed = msg.content.trim();
        if !trimmed.is_empty() {
            s.push_str(trimmed);
        }

        if prev_type == Some("tool_call") && !emitted_tool_resp {
            s.push_str("<|tool_response>");
        } else if !(emitted_tool_resp && trimmed.is_empty()) {
            s.push_str("<turn|>\n");
        }
    }

    if prev_type != Some("tool_response") && prev_type != Some("tool_call") {
        s.push_str("<|turn>model\n");
        if !enable_thinking {
            s.push_str("<|channel>thought\n<channel|>");
        }
    }

    s
}

fn format_gemma4_tool_declaration(out: &mut String, func: &FunctionDefinition) {
    out.push_str("declaration:");
    out.push_str(&func.name);
    out.push_str("{description:<|\"|>");
    if let Some(desc) = &func.description {
        out.push_str(desc);
    }
    out.push_str("<|\"|>");
    if let Some(Value::Object(params)) = &func.parameters {
        out.push_str(",parameters:{");
        let mut first = true;
        if let Some(Value::Object(props)) = params.get("properties") {
            out.push_str("properties:{");
            let req_list: Vec<String> = params
                .get("required")
                .and_then(|v| v.as_array())
                .map(|arr| {
                    arr.iter()
                        .filter_map(|x| x.as_str().map(String::from))
                        .collect()
                })
                .unwrap_or_default();
            format_gemma4_properties(out, props, &req_list);
            out.push('}');
            first = false;
        }
        if let Some(Value::Array(req)) = params.get("required")
            && !req.is_empty()
        {
            if !first {
                out.push(',');
            }
            out.push_str("required:[");
            for (i, item) in req.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                out.push_str("<|\"|>");
                if let Some(rs) = item.as_str() {
                    out.push_str(rs);
                }
                out.push_str("<|\"|>");
            }
            out.push(']');
            first = false;
        }
        if let Some(ty) = params.get("type").and_then(|v| v.as_str()) {
            if !first {
                out.push(',');
            }
            out.push_str("type:<|\"|>");
            out.push_str(&ty.to_uppercase());
            out.push_str("<|\"|>");
        }
        out.push('}');
    }
    out.push('}');
}

fn format_gemma4_properties(
    out: &mut String,
    props: &serde_json::Map<String, Value>,
    _required: &[String],
) {
    let mut keys: Vec<&String> = props.keys().collect();
    keys.sort();
    for (i, key) in keys.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str(key);
        out.push_str(":{");
        if let Value::Object(val) = &props[*key] {
            let mut comma = false;
            if let Some(desc) = val.get("description").and_then(|v| v.as_str()) {
                out.push_str("description:<|\"|>");
                out.push_str(desc);
                out.push_str("<|\"|>");
                comma = true;
            }
            if let Some(en) = val.get("enum") {
                if comma {
                    out.push(',');
                }
                out.push_str("enum:");
                format_gemma4_arg(out, en, true);
                comma = true;
            }
            if let Some(Value::Object(sub_props)) = val.get("properties") {
                if comma {
                    out.push(',');
                }
                out.push_str("properties:{");
                format_gemma4_properties(out, sub_props, &[]);
                out.push('}');
                comma = true;
            }
            if let Some(ty) = val.get("type").and_then(|v| v.as_str()) {
                if comma {
                    out.push(',');
                }
                out.push_str("type:<|\"|>");
                out.push_str(&ty.to_uppercase());
                out.push_str("<|\"|>");
            }
        }
        out.push('}');
    }
}

fn format_gemma4_arg(out: &mut String, val: &Value, escape_keys: bool) {
    match val {
        Value::String(s) => {
            out.push_str("<|\"|>");
            out.push_str(s);
            out.push_str("<|\"|>");
        }
        Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Value::Number(n) => out.push_str(&n.to_string()),
        Value::Null => out.push_str("null"),
        Value::Array(arr) => {
            out.push('[');
            for (i, item) in arr.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                format_gemma4_arg(out, item, escape_keys);
            }
            out.push(']');
        }
        Value::Object(map) => {
            out.push('{');
            let mut keys: Vec<&String> = map.keys().collect();
            keys.sort();
            for (i, k) in keys.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                if escape_keys {
                    out.push_str("<|\"|>");
                    out.push_str(k);
                    out.push_str("<|\"|>");
                } else {
                    out.push_str(k);
                }
                out.push(':');
                format_gemma4_arg(out, &map[*k], escape_keys);
            }
            out.push('}');
        }
    }
}

/// Formats an OpenAI message list + optional tool definitions into Qwen / ChatML format
/// (used for Qwen 2.5, Qwen 3, and Qwen 3.5).
pub fn format_qwen_chat(
    model_type: &str,
    messages: &[ChatMsg],
    tools: &[ToolDefinition],
    enable_thinking: bool,
    response_format: Option<&ResponseFormat>,
) -> (String, Option<String>) {
    let (s, mut cps) = format_qwen_chat_with_checkpoints(
        model_type,
        messages,
        tools,
        enable_thinking,
        response_format,
    );
    let sys_prefix = if !cps.is_empty() && cps[0].starts_with("<|im_start|>system\n") {
        Some(cps.remove(0))
    } else {
        None
    };
    (s, sys_prefix)
}

/// Formats a Qwen 3/3.5/4 chat prompt and returns stable exact-prefix checkpoint strings:
/// 1. System prompt (+ tool schemas) boundary `<|im_start|>system\n...<|im_end|>\n`
/// 2. Turn boundary right before generation (`...<|im_start|>assistant\n<think></think>` on Qwen 4,
///    or `...<|im_start|>assistant\n` on Qwen 3/3.5), so multi-turn agentic sessions (e.g. OpenCode)
///    get exact DeltaNet + KV + MTP cache hits on EVERY turn instead of re-prefilling from the system prompt!
pub fn format_qwen_chat_with_checkpoints(
    model_type: &str,
    messages: &[ChatMsg],
    tools: &[ToolDefinition],
    enable_thinking: bool,
    response_format: Option<&ResponseFormat>,
) -> (String, Vec<String>) {
    let is_qwen4 = model_type.starts_with("qwen4");
    let mut s = String::new();
    let mut checkpoints: Vec<String> = Vec::new();
    let rf_instr = response_format.and_then(ResponseFormat::system_instruction);

    if is_qwen4 {
        // Official Qwen 4 chat_template.jinja layout:
        // 1. Control system block: "Reasoning effort is set to off|high." (+ tools + response_format)
        // 2. Any leading user-supplied system/developer messages
        // 3. Conversation turns with `<think></think>` + native XML `<tool_call>` in assistant history
        // 4. Generation prompt `<|im_start|>assistant\n<think></think>` (off) or `<|im_start|>assistant\n<think>` (on)
        let effort = if enable_thinking { "high" } else { "off" };
        let mut ctrl_sys = format!("Reasoning effort is set to {effort}.");
        if let Some(instr) = &rf_instr {
            ctrl_sys.push_str("\n\n");
            ctrl_sys.push_str(instr);
        }
        if !tools.is_empty() {
            ctrl_sys.push_str(
                "\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\n\
                 You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n",
            );
            for tool in tools {
                if let Ok(js) = serde_json::to_string(tool) {
                    ctrl_sys.push_str(&js);
                    ctrl_sys.push('\n');
                }
            }
            ctrl_sys.push_str(
                "</tools>\n\nIf you choose to call a function, use exactly this format:\n\
                 <tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>",
            );
        }
        s.push_str("<|im_start|>system\n");
        s.push_str(&ctrl_sys);
        s.push_str("<|im_end|>\n");

        let mut start_idx = 0usize;
        while start_idx < messages.len()
            && (messages[start_idx].role == "system" || messages[start_idx].role == "developer")
        {
            s.push_str("<|im_start|>system\n");
            s.push_str(messages[start_idx].content.trim());
            s.push_str("<|im_end|>\n");
            start_idx += 1;
        }
        checkpoints.push(s.clone());

        for msg in &messages[start_idx..] {
            if msg.role == "tool" {
                s.push_str("<|im_start|>tool\n");
                s.push_str(&msg.content);
                s.push_str("\n<|im_end|>\n");
            } else if msg.role == "assistant" {
                s.push_str("<|im_start|>assistant\n<think></think>");
                let trimmed = msg.content.trim();
                if !trimmed.is_empty() {
                    s.push_str(trimmed);
                }
                for tc in &msg.tool_calls {
                    format_qwen4_xml_tool_call(&mut s, tc);
                }
                s.push_str("<|im_end|>\n");
            } else {
                let role = if msg.role == "developer" {
                    "system"
                } else {
                    msg.role.as_str()
                };
                s.push_str("<|im_start|>");
                s.push_str(role);
                s.push('\n');
                if !msg.content.is_empty() {
                    s.push_str(&msg.content);
                }
                s.push_str("<|im_end|>\n");
            }
        }

        s.push_str("<|im_start|>assistant\n<think>");
        if !enable_thinking {
            s.push_str("</think>");
        }
        if messages.len() > start_idx {
            checkpoints.push(s.clone());
        }
        return (s, checkpoints);
    }

    let has_first_sys = messages
        .first()
        .is_some_and(|m| m.role == "system" || m.role == "developer");

    let mut start_idx = 0usize;
    let mut sys_body = String::new();
    if has_first_sys {
        sys_body.push_str(messages[0].content.trim());
        start_idx = 1;
    } else if !tools.is_empty() || rf_instr.is_some() {
        sys_body.push_str("You are a helpful assistant.");
    }
    if let Some(instr) = &rf_instr {
        if !sys_body.is_empty() {
            sys_body.push_str("\n\n");
        }
        sys_body.push_str(instr);
    }
    if !tools.is_empty() {
        if !sys_body.is_empty() {
            sys_body.push_str("\n\n");
        }
        sys_body.push_str(
            "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n\
             You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n",
        );
        for tool in tools {
            if let Ok(js) = serde_json::to_string(tool) {
                sys_body.push_str(&js);
                sys_body.push('\n');
            }
        }
        sys_body.push_str(
            "</tools>\n\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n\
             <tool_call>\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call>",
        );
    }

    if !sys_body.is_empty() {
        let block = format!("<|im_start|>system\n{sys_body}<|im_end|>\n");
        s.push_str(&block);
        checkpoints.push(block);
    }

    for msg in &messages[start_idx..] {
        if msg.role == "tool" {
            s.push_str("<|im_start|>user\n<tool_response>\n");
            s.push_str(&msg.content);
            s.push_str("\n</tool_response><|im_end|>\n");
        } else {
            let role = if msg.role == "developer" {
                "system"
            } else {
                msg.role.as_str()
            };
            s.push_str("<|im_start|>");
            s.push_str(role);
            s.push('\n');
            if !msg.content.is_empty() {
                s.push_str(&msg.content);
            }
            for tc in &msg.tool_calls {
                if !msg.content.is_empty() {
                    s.push('\n');
                }
                let args_val: Value =
                    serde_json::from_str(&tc.function.arguments).unwrap_or(Value::Object(Default::default()));
                let call_obj = serde_json::json!({
                    "name": tc.function.name,
                    "arguments": args_val,
                });
                s.push_str("<tool_call>\n");
                s.push_str(&call_obj.to_string());
                s.push_str("\n</tool_call>");
            }
            s.push_str("<|im_end|>\n");
        }
    }

    s.push_str("<|im_start|>assistant\n");
    if messages.len() > start_idx {
        checkpoints.push(s.clone());
    }
    if model_type.starts_with("qwen3") && !enable_thinking {
        s.push_str("<think>\n\n</think>\n\n");
    }
    (s, checkpoints)
}

fn format_qwen4_xml_tool_call(out: &mut String, tc: &ToolCall) {
    out.push_str("<tool_call>\n<function=");
    out.push_str(&tc.function.name);
    out.push_str(">\n");
    if let Ok(Value::Object(map)) = serde_json::from_str::<Value>(&tc.function.arguments) {
        for (k, v) in &map {
            out.push_str("<parameter=");
            out.push_str(k);
            out.push_str(">\n");
            match v {
                Value::String(sv) => out.push_str(sv),
                other => out.push_str(&other.to_string()),
            }
            out.push_str("\n</parameter>\n");
        }
    }
    out.push_str("</function>\n</tool_call>");
}

// ============================================================================
// Native Output Parsing (Reasoning + Tool Calls for Gemma 4 & Qwen)
// ============================================================================

#[derive(Debug, Clone, Default)]
pub struct ParsedCompletion {
    pub content: Option<String>,
    pub reasoning_content: Option<String>,
    pub tool_calls: Vec<ToolCall>,
}

/// Parses raw model output (preserving structural special tags like `<|channel>`, `<|tool_call>`,
/// `<|"|>`, `<think>`, `<tool_call>`) into clean OpenAI `content`, `reasoning_content`, and `tool_calls`.
pub fn parse_model_output(model_type: &str, raw: &str, call_id_seed: u64) -> ParsedCompletion {
    parse_model_output_with_thinking(model_type, raw, call_id_seed, false)
}

/// Like `parse_model_output`, with `initial_in_thought = true` when the prompt already pre-opened
/// `<think>` (e.g. Qwen 4 with `enable_thinking = true`).
pub fn parse_model_output_with_thinking(
    model_type: &str,
    raw: &str,
    call_id_seed: u64,
    initial_in_thought: bool,
) -> ParsedCompletion {
    if model_type.starts_with("gemma4") {
        parse_gemma4_output(raw, call_id_seed)
    } else {
        parse_qwen_output_inner(raw, call_id_seed, initial_in_thought)
    }
}

fn parse_gemma4_output(raw: &str, call_id_seed: u64) -> ParsedCompletion {
    let mut rest = raw;
    let mut reasoning_parts: Vec<String> = Vec::new();
    let mut tool_calls: Vec<ToolCall> = Vec::new();
    let mut content_buf = String::new();
    let mut call_idx = 0u64;

    while !rest.is_empty() {
        // 1. Check `<|channel>thought\n...<channel|>`
        if let Some(after_open) = rest.strip_prefix("<|channel>") {
            if let Some(end) = after_open.find("<channel|>") {
                let inner = &after_open[..end];
                let thought = inner
                    .strip_prefix("thought\n")
                    .or_else(|| inner.strip_prefix("thought"))
                    .unwrap_or(inner)
                    .trim();
                if !thought.is_empty() {
                    reasoning_parts.push(thought.to_string());
                }
                rest = &after_open[end + "<channel|>".len()..];
                continue;
            } else {
                // Unclosed thought channel (hit max_tokens during thinking)
                let thought = after_open
                    .strip_prefix("thought\n")
                    .or_else(|| after_open.strip_prefix("thought"))
                    .unwrap_or(after_open)
                    .trim();
                if !thought.is_empty() {
                    reasoning_parts.push(thought.to_string());
                }
                break;
            }
        }

        // 2. Check `<|tool_call>call:name{...}<tool_call|>`
        if let Some(after_tc) = rest.strip_prefix("<|tool_call>") {
            let (raw_body, closed, next_rest) = if let Some(end) = after_tc.find("<tool_call|>") {
                (&after_tc[..end], true, &after_tc[end + "<tool_call|>".len()..])
            } else {
                (after_tc, false, "")
            };
            if let Some(tc) = parse_gemma4_single_tool_call(raw_body.trim(), call_id_seed, call_idx) {
                call_idx += 1;
                tool_calls.push(tc);
            } else {
                // Never silently drop unparsed tool call text.
                content_buf.push_str("<|tool_call>");
                content_buf.push_str(raw_body);
                if closed {
                    content_buf.push_str("<tool_call|>");
                }
            }
            rest = next_rest;
            continue;
        }

        // Advance to next tag or end
        let next_ch = rest.find("<|channel>").unwrap_or(rest.len());
        let next_tc = rest.find("<|tool_call>").unwrap_or(rest.len());
        let next = next_ch.min(next_tc);
        if next == 0 {
            // Defensive progress
            let ch = rest.chars().next().unwrap();
            content_buf.push(ch);
            rest = &rest[ch.len_utf8()..];
        } else {
            content_buf.push_str(&rest[..next]);
            rest = &rest[next..];
        }
    }

    let reasoning_content = if reasoning_parts.is_empty() {
        None
    } else {
        Some(reasoning_parts.join("\n"))
    };
    let trimmed = content_buf.trim().to_string();
    let content = if trimmed.is_empty() && !tool_calls.is_empty() {
        None
    } else {
        Some(trimmed)
    };
    ParsedCompletion {
        content,
        reasoning_content,
        tool_calls,
    }
}

fn parse_gemma4_single_tool_call(body: &str, seed: u64, idx: u64) -> Option<ToolCall> {
    let stripped = body.strip_prefix("call:")?;
    let brace_pos = stripped.find('{')?;
    let name = stripped[..brace_pos].trim().to_string();
    let raw_args = stripped[brace_pos..].trim();
    let json_args = gemma4_object_to_json(raw_args)
        .map(|v| v.to_string())
        .unwrap_or_else(|| "{}".to_string());
    Some(ToolCall {
        id: format!("call_{seed}_{idx}"),
        call_type: "function".to_string(),
        function: FunctionCall {
            name,
            arguments: json_args,
        },
    })
}

/// Converts Gemma 4's compact argument syntax (`{city:<|"|>Tokyo<|"|>,units:<|"|>celsius<|"|>,days:3}`)
/// into a standard `serde_json::Value`.
pub fn gemma4_object_to_json(input: &str) -> Option<Value> {
    let mut p = Gemma4ArgParser { s: input, pos: 0 };
    p.skip_ws();
    p.parse_value()
}

struct Gemma4ArgParser<'a> {
    s: &'a str,
    pos: usize,
}

impl<'a> Gemma4ArgParser<'a> {
    fn rest(&self) -> &'a str {
        &self.s[self.pos..]
    }

    fn skip_ws(&mut self) {
        while let Some(ch) = self.rest().chars().next() {
            if ch.is_whitespace() {
                self.pos += ch.len_utf8();
            } else {
                break;
            }
        }
    }

    fn parse_value(&mut self) -> Option<Value> {
        self.skip_ws();
        let r = self.rest();
        if r.starts_with('{') {
            self.parse_object()
        } else if r.starts_with('[') {
            self.parse_array()
        } else if r.starts_with("<|\"|>") {
            self.parse_gemma_string().map(Value::String)
        } else if r.starts_with('"') {
            self.parse_json_string().map(Value::String)
        } else if r.starts_with("true") {
            self.pos += 4;
            Some(Value::Bool(true))
        } else if r.starts_with("false") {
            self.pos += 5;
            Some(Value::Bool(false))
        } else if r.starts_with("null") {
            self.pos += 4;
            Some(Value::Null)
        } else {
            self.parse_number_or_bare()
        }
    }

    fn parse_gemma_string(&mut self) -> Option<String> {
        if !self.rest().starts_with("<|\"|>") {
            return None;
        }
        self.pos += "<|\"|>".len();
        let end = self.rest().find("<|\"|>")?;
        let val = self.rest()[..end].to_string();
        self.pos += end + "<|\"|>".len();
        Some(val)
    }

    fn parse_json_string(&mut self) -> Option<String> {
        let mut out = String::new();
        self.pos += 1; // skip opening '"'
        let mut escaped = false;
        while let Some(ch) = self.rest().chars().next() {
            self.pos += ch.len_utf8();
            if escaped {
                match ch {
                    'n' => out.push('\n'),
                    't' => out.push('\t'),
                    'r' => out.push('\r'),
                    _ => out.push(ch),
                }
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                return Some(out);
            } else {
                out.push(ch);
            }
        }
        Some(out)
    }

    fn parse_object(&mut self) -> Option<Value> {
        self.pos += 1; // '{'
        let mut map = serde_json::Map::new();
        loop {
            self.skip_ws();
            if self.rest().starts_with('}') {
                self.pos += 1;
                return Some(Value::Object(map));
            }
            if self.rest().is_empty() {
                return Some(Value::Object(map));
            }
            let key = if self.rest().starts_with("<|\"|>") {
                self.parse_gemma_string()?
            } else if self.rest().starts_with('"') {
                self.parse_json_string()?
            } else {
                let start = self.pos;
                while let Some(ch) = self.rest().chars().next() {
                    if ch == ':' || ch == '}' || ch == ',' || ch.is_whitespace() {
                        break;
                    }
                    self.pos += ch.len_utf8();
                }
                self.s[start..self.pos].to_string()
            };
            self.skip_ws();
            if self.rest().starts_with(':') {
                self.pos += 1;
            }
            let val = self.parse_value()?;
            map.insert(key, val);
            self.skip_ws();
            if self.rest().starts_with(',') {
                self.pos += 1;
            }
        }
    }

    fn parse_array(&mut self) -> Option<Value> {
        self.pos += 1; // '['
        let mut items = Vec::new();
        loop {
            self.skip_ws();
            if self.rest().starts_with(']') {
                self.pos += 1;
                return Some(Value::Array(items));
            }
            if self.rest().is_empty() {
                return Some(Value::Array(items));
            }
            items.push(self.parse_value()?);
            self.skip_ws();
            if self.rest().starts_with(',') {
                self.pos += 1;
            }
        }
    }

    fn parse_number_or_bare(&mut self) -> Option<Value> {
        let start = self.pos;
        while let Some(ch) = self.rest().chars().next() {
            if matches!(ch, ',' | '}' | ']') || ch.is_whitespace() {
                break;
            }
            self.pos += ch.len_utf8();
        }
        let tok = &self.s[start..self.pos];
        if tok.is_empty() {
            return None;
        }
        if let Ok(i) = tok.parse::<i64>() {
            Some(Value::Number(i.into()))
        } else if let Ok(f) = tok.parse::<f64>()
            && let Some(n) = serde_json::Number::from_f64(f)
        {
            Some(Value::Number(n))
        } else {
            Some(Value::String(tok.to_string()))
        }
    }
}

fn parse_qwen_output_inner(
    raw: &str,
    call_id_seed: u64,
    initial_in_thought: bool,
) -> ParsedCompletion {
    let mut rest = raw;
    let mut reasoning_parts: Vec<String> = Vec::new();
    let mut tool_calls: Vec<ToolCall> = Vec::new();
    let mut content_buf = String::new();
    let mut call_idx = 0u64;

    if initial_in_thought {
        rest = rest.strip_prefix("<think>").unwrap_or(rest);
        if let Some(end) = rest.find("</think>") {
            let thought = rest[..end].trim();
            if !thought.is_empty() {
                reasoning_parts.push(thought.to_string());
            }
            rest = &rest[end + "</think>".len()..];
        } else {
            let thought = rest.trim();
            if !thought.is_empty() {
                reasoning_parts.push(thought.to_string());
            }
            rest = "";
        }
    }

    while !rest.is_empty() {
        if let Some(after_think) = rest.strip_prefix("<think>") {
            if let Some(end) = after_think.find("</think>") {
                let thought = after_think[..end].trim();
                if !thought.is_empty() {
                    reasoning_parts.push(thought.to_string());
                }
                rest = &after_think[end + "</think>".len()..];
                continue;
            } else {
                let thought = after_think.trim();
                if !thought.is_empty() {
                    reasoning_parts.push(thought.to_string());
                }
                break;
            }
        }

        if let Some(after_tc) = rest.strip_prefix("<tool_call>") {
            let close_pos = after_tc.find("</tool_call>");
            let next_open_pos = after_tc.find("<tool_call>");
            let (raw_body, closed, next_rest) = match (close_pos, next_open_pos) {
                (Some(c), Some(o)) if o < c => (&after_tc[..o], false, &after_tc[o..]),
                (Some(c), _) => (&after_tc[..c], true, &after_tc[c + "</tool_call>".len()..]),
                (None, Some(o)) => (&after_tc[..o], false, &after_tc[o..]),
                (None, None) => (after_tc, false, ""),
            };
            if let Some(tc) = parse_qwen_single_tool_call(raw_body.trim(), call_id_seed, call_idx) {
                tool_calls.push(tc);
                call_idx += 1;
            } else {
                // Never silently drop unparsed tool call text.
                content_buf.push_str("<tool_call>");
                content_buf.push_str(raw_body);
                if closed {
                    content_buf.push_str("</tool_call>");
                }
            }
            rest = next_rest;
            continue;
        }

        let next_th = rest.find("<think>").unwrap_or(rest.len());
        let next_tc = rest.find("<tool_call>").unwrap_or(rest.len());
        let next = next_th.min(next_tc);
        if next == 0 {
            let ch = rest.chars().next().unwrap();
            content_buf.push(ch);
            rest = &rest[ch.len_utf8()..];
        } else {
            content_buf.push_str(&rest[..next]);
            rest = &rest[next..];
        }
    }

    let reasoning_content = if reasoning_parts.is_empty() {
        None
    } else {
        Some(reasoning_parts.join("\n"))
    };
    let trimmed = content_buf.trim().to_string();
    let content = if trimmed.is_empty() && !tool_calls.is_empty() {
        None
    } else {
        Some(trimmed)
    };
    ParsedCompletion {
        content,
        reasoning_content,
        tool_calls,
    }
}

fn strip_single_newline_wrap(s: &str) -> &str {
    let s = s.strip_prefix("\r\n").or_else(|| s.strip_prefix('\n')).unwrap_or(s);
    s.strip_suffix("\r\n").or_else(|| s.strip_suffix('\n')).unwrap_or(s)
}

fn parse_qwen_xml_tool_call(body: &str, seed: u64, idx: u64) -> Option<ToolCall> {
    let fn_start = body.find("<function=")?;
    let after_eq = &body[fn_start + "<function=".len()..];
    let gt = after_eq.find('>')?;
    let name = after_eq[..gt]
        .trim()
        .trim_matches(|c| c == '"' || c == '\'')
        .to_string();
    if name.is_empty() {
        return None;
    }
    let mut rest = &after_eq[gt + 1..];
    if let Some(fn_end) = rest.find("</function>") {
        rest = &rest[..fn_end];
    }
    let mut map = serde_json::Map::new();
    while let Some(p_start) = rest.find("<parameter=") {
        let after_p = &rest[p_start + "<parameter=".len()..];
        let p_gt = after_p.find('>')?;
        let key = after_p[..p_gt]
            .trim()
            .trim_matches(|c| c == '"' || c == '\'')
            .to_string();
        let after_val = &after_p[p_gt + 1..];
        let (raw_slice, next_rest) = if let Some(p_end) = after_val.find("</parameter>") {
            (&after_val[..p_end], &after_val[p_end + "</parameter>".len()..])
        } else if let Some(next_p) = after_val.find("<parameter=") {
            (&after_val[..next_p], &after_val[next_p..])
        } else {
            // Tolerate a missing closing </parameter> on the final parameter.
            (after_val, "")
        };
        let unwrapped = strip_single_newline_wrap(raw_slice);
        let trimmed = unwrapped.trim();
        let val = match serde_json::from_str::<Value>(trimmed) {
            Ok(Value::String(_)) | Err(_) => Value::String(unwrapped.to_string()),
            Ok(non_string) => non_string,
        };
        map.insert(key, val);
        rest = next_rest;
    }
    Some(ToolCall {
        id: format!("call_{seed}_{idx}"),
        call_type: "function".to_string(),
        function: FunctionCall {
            name,
            arguments: Value::Object(map).to_string(),
        },
    })
}

/// Incremental streaming output event for SSE `/v1/chat/completions` (`stream: true`).
#[derive(Debug, Clone, PartialEq)]
pub enum StreamEvent {
    Reasoning(String),
    Content(String),
    ToolCall { index: usize, call: ToolCall },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StreamMode {
    Content,
    Thought { strip_header: bool },
    ToolCall,
}

/// Incremental tag-aware streaming parser that splits Gemma 4 (`<|channel>thought...<channel|>`,
/// `<|tool_call>...<tool_call|>`) and Qwen (`<think>...</think>`, `<tool_call>...</tool_call>`)
/// tokens into clean OpenAI `delta.reasoning_content`, `delta.content`, and `delta.tool_calls`
/// without leaking partial structural tags or silently dropping unparsed blocks.
pub struct StreamOutputParser {
    is_gemma4: bool,
    call_id_seed: u64,
    call_idx: u64,
    fallback_tool_calls: usize,
    mode: StreamMode,
    buf: String,
}

impl StreamOutputParser {
    pub fn new(model_type: &str, call_id_seed: u64) -> Self {
        Self::new_with_thinking(model_type, call_id_seed, false)
    }

    pub fn new_with_thinking(
        model_type: &str,
        call_id_seed: u64,
        initial_in_thought: bool,
    ) -> Self {
        let is_gemma4 = model_type.starts_with("gemma4");
        let mode = if initial_in_thought && !is_gemma4 {
            StreamMode::Thought { strip_header: false }
        } else {
            StreamMode::Content
        };
        Self {
            is_gemma4,
            call_id_seed,
            call_idx: 0,
            fallback_tool_calls: 0,
            mode,
            buf: String::new(),
        }
    }

    pub fn has_tool_calls(&self) -> bool {
        self.call_idx > 0
    }

    pub fn tool_call_count(&self) -> u64 {
        self.call_idx
    }

    pub fn fallback_tool_call_count(&self) -> usize {
        self.fallback_tool_calls
    }

    pub fn push(&mut self, delta: &str) -> Vec<StreamEvent> {
        if delta.is_empty() {
            return Vec::new();
        }
        self.buf.push_str(delta);
        self.drain(false)
    }

    pub fn finish(&mut self) -> Vec<StreamEvent> {
        self.drain(true)
    }

    fn parse_single_tool_call(&self, body: &str) -> Option<ToolCall> {
        if self.is_gemma4 {
            parse_gemma4_single_tool_call(body, self.call_id_seed, self.call_idx)
        } else {
            parse_qwen_single_tool_call(body, self.call_id_seed, self.call_idx)
        }
    }

    fn drain(&mut self, eof: bool) -> Vec<StreamEvent> {
        let (thought_open, thought_close, tool_open, tool_close) = if self.is_gemma4 {
            ("<|channel>", "<channel|>", "<|tool_call>", "<tool_call|>")
        } else {
            ("<think>", "</think>", "<tool_call>", "</tool_call>")
        };
        let mut events = Vec::new();

        loop {
            if self.buf.is_empty() {
                break;
            }
            match self.mode {
                StreamMode::Content => {
                    if self.buf.starts_with(thought_open) {
                        self.buf.drain(..thought_open.len());
                        self.mode = StreamMode::Thought {
                            strip_header: self.is_gemma4,
                        };
                        continue;
                    }
                    if self.buf.starts_with(tool_open) {
                        self.buf.drain(..tool_open.len());
                        self.mode = StreamMode::ToolCall;
                        continue;
                    }
                    let next_th = self.buf.find(thought_open);
                    let next_tc = self.buf.find(tool_open);
                    if let Some(pos) = match (next_th, next_tc) {
                        (Some(a), Some(b)) => Some(a.min(b)),
                        (Some(a), None) | (None, Some(a)) => Some(a),
                        (None, None) => None,
                    } {
                        if pos > 0 {
                            let text: String = self.buf.drain(..pos).collect();
                            events.push(StreamEvent::Content(text));
                        }
                        continue;
                    }
                    let hold = if eof {
                        0
                    } else {
                        longest_suffix_prefix_len(&self.buf, &[thought_open, tool_open])
                    };
                    let emit_len = self.buf.len() - hold;
                    if emit_len > 0 {
                        let text: String = self.buf.drain(..emit_len).collect();
                        events.push(StreamEvent::Content(text));
                    }
                    break;
                }
                StreamMode::Thought { strip_header } => {
                    if strip_header {
                        if self.buf.starts_with("thought\n") {
                            self.buf.drain(.."thought\n".len());
                            self.mode = StreamMode::Thought { strip_header: false };
                            continue;
                        }
                        if !eof && "thought\n".starts_with(self.buf.as_str()) {
                            break;
                        }
                        if self.buf.starts_with("thought") {
                            self.buf.drain(.."thought".len());
                        }
                        self.mode = StreamMode::Thought { strip_header: false };
                        continue;
                    }
                    if !self.is_gemma4 && self.buf.starts_with(thought_open) {
                        self.buf.drain(..thought_open.len());
                        continue;
                    }
                    if let Some(pos) = self.buf.find(thought_close) {
                        if pos > 0 {
                            let text: String = self.buf.drain(..pos).collect();
                            events.push(StreamEvent::Reasoning(text));
                        }
                        self.buf.drain(..thought_close.len());
                        self.mode = StreamMode::Content;
                        continue;
                    }
                    let hold = if eof {
                        0
                    } else {
                        longest_suffix_prefix_len(&self.buf, &[thought_close])
                    };
                    let emit_len = self.buf.len() - hold;
                    if emit_len > 0 {
                        let text: String = self.buf.drain(..emit_len).collect();
                        events.push(StreamEvent::Reasoning(text));
                    }
                    break;
                }
                StreamMode::ToolCall => {
                    let close_pos = self.buf.find(tool_close);
                    let next_open_pos = self.buf.find(tool_open);
                    // If the model forgot `</tool_call>` before starting a second `<tool_call>`,
                    // flush the first block before the nested `tool_open`.
                    if let Some(next_open) = next_open_pos
                        && close_pos.is_none_or(|c| next_open < c)
                    {
                        let raw_body = self.buf[..next_open].to_string();
                        self.buf.drain(..next_open + tool_open.len());
                        if let Some(call) = self.parse_single_tool_call(raw_body.trim()) {
                            let idx = self.call_idx as usize;
                            self.call_idx += 1;
                            events.push(StreamEvent::ToolCall { index: idx, call });
                        } else if !raw_body.trim().is_empty() {
                            self.fallback_tool_calls += 1;
                            events.push(StreamEvent::Content(format!("{tool_open}{raw_body}")));
                        }
                        continue;
                    }
                    if let Some(pos) = close_pos {
                        let raw_body = self.buf[..pos].to_string();
                        self.buf.drain(..pos + tool_close.len());
                        self.mode = StreamMode::Content;
                        if let Some(call) = self.parse_single_tool_call(raw_body.trim()) {
                            let idx = self.call_idx as usize;
                            self.call_idx += 1;
                            events.push(StreamEvent::ToolCall { index: idx, call });
                        } else {
                            self.fallback_tool_calls += 1;
                            events.push(StreamEvent::Content(format!(
                                "{tool_open}{raw_body}{tool_close}"
                            )));
                        }
                        continue;
                    }
                    if eof {
                        let raw_body = std::mem::take(&mut self.buf);
                        self.mode = StreamMode::Content;
                        if let Some(call) = self.parse_single_tool_call(raw_body.trim()) {
                            let idx = self.call_idx as usize;
                            self.call_idx += 1;
                            events.push(StreamEvent::ToolCall { index: idx, call });
                        } else {
                            self.fallback_tool_calls += 1;
                            events.push(StreamEvent::Content(format!("{tool_open}{raw_body}")));
                        }
                    }
                    break;
                }
            }
        }
        events
    }
}

fn longest_suffix_prefix_len(s: &str, tags: &[&str]) -> usize {
    let sb = s.as_bytes();
    let mut best = 0usize;
    for tag in tags {
        let tb = tag.as_bytes();
        let max_k = sb.len().min(tb.len().saturating_sub(1));
        for k in (1..=max_k).rev() {
            if sb.ends_with(&tb[..k]) {
                if k > best {
                    best = k;
                }
                break;
            }
        }
    }
    best
}

fn parse_qwen_single_tool_call(body: &str, seed: u64, idx: u64) -> Option<ToolCall> {
    if let Ok(val) = serde_json::from_str::<Value>(body)
        && let Some(name) = val.get("name").and_then(|v| v.as_str())
    {
        let args = match val.get("arguments") {
            Some(Value::String(s)) => s.clone(),
            Some(other) => other.to_string(),
            None => "{}".to_string(),
        };
        return Some(ToolCall {
            id: format!("call_{seed}_{idx}"),
            call_type: "function".to_string(),
            function: FunctionCall {
                name: name.to_string(),
                arguments: args,
            },
        });
    }
    parse_qwen_xml_tool_call(body, seed, idx)
}

/// Checks if `accumulated` ends with or contains any stop sequence; if so returns the
/// truncated prefix before the earliest stop sequence.
pub fn find_stop_sequence(accumulated: &str, stops: &[String]) -> Option<usize> {
    let mut best: Option<usize> = None;
    for stop in stops {
        if stop.is_empty() {
            continue;
        }
        if let Some(pos) = accumulated.find(stop.as_str()) {
            best = Some(match best {
                Some(cur) => cur.min(pos),
                None => pos,
            });
        }
    }
    best
}

// ============================================================================
// Incremental JSON Syntax State Machine (For Guaranteed-Valid Constrained JSON)
// ============================================================================

#[derive(Debug, Clone, PartialEq, Eq)]
enum ContainerKind {
    Object,
    Array,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum JsonExpect {
    Value,
    ObjectKeyOrClose,
    ObjectKeyRequired,
    ObjectColon,
    ObjectCommaOrClose,
    ArrayValueOrClose,
    ArrayCommaOrClose,
    InString {
        escaped: bool,
        unicode_rem: u8,
        is_key: bool,
    },
    InNumber {
        leading_zero: bool,
        has_dot: bool,
        has_exp: bool,
        exp_sign_allowed: bool,
        need_digit: bool,
    },
    InLiteral {
        target: &'static [u8],
        pos: usize,
    },
    Done,
}

/// Byte-level incremental JSON syntax automaton supporting fast speculative cloning
/// to mask invalid tokens during constrained decoding (`response_format: json_object | json_schema`).
#[derive(Debug, Clone)]
pub struct JsonGrammarState {
    stack: Vec<ContainerKind>,
    expect: JsonExpect,
}

impl Default for JsonGrammarState {
    fn default() -> Self {
        Self::new_object()
    }
}

impl JsonGrammarState {
    /// Creates a grammar state requiring a top-level JSON object (`{ ... }`).
    pub fn new_object() -> Self {
        Self {
            stack: Vec::new(),
            expect: JsonExpect::Value,
        }
    }

    pub fn is_done(&self) -> bool {
        self.expect == JsonExpect::Done
    }

    /// Returns `true` if feeding `bytes` leaves the automaton in a valid prefix state.
    pub fn accepts_bytes(&self, bytes: &[u8]) -> bool {
        if bytes.is_empty() {
            return false;
        }
        let mut copy = self.clone();
        copy.feed_bytes(bytes)
    }

    /// Advances the automaton by `bytes`; returns `false` if any byte violates JSON syntax.
    pub fn feed_bytes(&mut self, bytes: &[u8]) -> bool {
        for &b in bytes {
            if !self.feed_byte(b) {
                return false;
            }
        }
        true
    }

    fn finish_value(&mut self) {
        match self.stack.last() {
            None => self.expect = JsonExpect::Done,
            Some(ContainerKind::Object) => self.expect = JsonExpect::ObjectCommaOrClose,
            Some(ContainerKind::Array) => self.expect = JsonExpect::ArrayCommaOrClose,
        }
    }

    fn feed_byte(&mut self, b: u8) -> bool {
        match self.expect.clone() {
            JsonExpect::Done => matches!(b, b' ' | b'\n' | b'\r' | b'\t'),
            JsonExpect::InString {
                escaped,
                unicode_rem,
                is_key,
            } => {
                if unicode_rem > 0 {
                    if b.is_ascii_hexdigit() {
                        self.expect = JsonExpect::InString {
                            escaped: false,
                            unicode_rem: unicode_rem - 1,
                            is_key,
                        };
                        true
                    } else {
                        false
                    }
                } else if escaped {
                    match b {
                        b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't' => {
                            self.expect = JsonExpect::InString {
                                escaped: false,
                                unicode_rem: 0,
                                is_key,
                            };
                            true
                        }
                        b'u' => {
                            self.expect = JsonExpect::InString {
                                escaped: false,
                                unicode_rem: 4,
                                is_key,
                            };
                            true
                        }
                        _ => false,
                    }
                } else if b == b'\\' {
                    self.expect = JsonExpect::InString {
                        escaped: true,
                        unicode_rem: 0,
                        is_key,
                    };
                    true
                } else if b == b'"' {
                    if is_key {
                        self.expect = JsonExpect::ObjectColon;
                    } else {
                        self.finish_value();
                    }
                    true
                } else if b < 0x20 {
                    false // Unescaped control characters are illegal in JSON strings
                } else {
                    true
                }
            }
            JsonExpect::InLiteral { target, pos } => {
                if b == target[pos] {
                    if pos + 1 == target.len() {
                        self.finish_value();
                    } else {
                        self.expect = JsonExpect::InLiteral {
                            target,
                            pos: pos + 1,
                        };
                    }
                    true
                } else {
                    false
                }
            }
            JsonExpect::InNumber {
                leading_zero,
                has_dot,
                has_exp,
                exp_sign_allowed,
                need_digit,
            } => {
                if b.is_ascii_digit() {
                    if leading_zero && !has_dot && !has_exp {
                        return false; // RFC 8259 forbids leading zeros like 01
                    }
                    let next_leading_zero = need_digit && !has_dot && !has_exp && b == b'0';
                    self.expect = JsonExpect::InNumber {
                        leading_zero: next_leading_zero,
                        has_dot,
                        has_exp,
                        exp_sign_allowed: false,
                        need_digit: false,
                    };
                    true
                } else if !need_digit && !has_dot && !has_exp && b == b'.' {
                    self.expect = JsonExpect::InNumber {
                        leading_zero: false,
                        has_dot: true,
                        has_exp,
                        exp_sign_allowed: false,
                        need_digit: true,
                    };
                    true
                } else if !need_digit && !has_exp && (b == b'e' || b == b'E') {
                    self.expect = JsonExpect::InNumber {
                        leading_zero: false,
                        has_dot,
                        has_exp: true,
                        exp_sign_allowed: true,
                        need_digit: true,
                    };
                    true
                } else if exp_sign_allowed && (b == b'+' || b == b'-') {
                    self.expect = JsonExpect::InNumber {
                        leading_zero: false,
                        has_dot,
                        has_exp,
                        exp_sign_allowed: false,
                        need_digit: true,
                    };
                    true
                } else if !need_digit {
                    // Number ended; re-dispatch byte in post-value state
                    self.finish_value();
                    self.feed_byte(b)
                } else {
                    false
                }
            }
            JsonExpect::Value => {
                if matches!(b, b' ' | b'\n' | b'\r' | b'\t') {
                    return true;
                }
                // Enforce root must be `{` (JSON object)
                if self.stack.is_empty() && b != b'{' {
                    return false;
                }
                self.start_value(b)
            }
            JsonExpect::ObjectKeyOrClose => {
                if matches!(b, b' ' | b'\n' | b'\r' | b'\t') {
                    return true;
                }
                if b == b'"' {
                    self.expect = JsonExpect::InString {
                        escaped: false,
                        unicode_rem: 0,
                        is_key: true,
                    };
                    true
                } else if b == b'}' {
                    self.stack.pop();
                    self.finish_value();
                    true
                } else {
                    false
                }
            }
            JsonExpect::ObjectKeyRequired => {
                if matches!(b, b' ' | b'\n' | b'\r' | b'\t') {
                    return true;
                }
                if b == b'"' {
                    self.expect = JsonExpect::InString {
                        escaped: false,
                        unicode_rem: 0,
                        is_key: true,
                    };
                    true
                } else {
                    false
                }
            }
            JsonExpect::ObjectColon => {
                if matches!(b, b' ' | b'\n' | b'\r' | b'\t') {
                    return true;
                }
                if b == b':' {
                    self.expect = JsonExpect::Value;
                    true
                } else {
                    false
                }
            }
            JsonExpect::ObjectCommaOrClose => {
                if matches!(b, b' ' | b'\n' | b'\r' | b'\t') {
                    return true;
                }
                if b == b',' {
                    // After comma, a key string is strictly required (no trailing comma in JSON)
                    self.expect = JsonExpect::ObjectKeyRequired;
                    true
                } else if b == b'}' {
                    self.stack.pop();
                    self.finish_value();
                    true
                } else {
                    false
                }
            }
            JsonExpect::ArrayValueOrClose => {
                if matches!(b, b' ' | b'\n' | b'\r' | b'\t') {
                    return true;
                }
                if b == b']' {
                    self.stack.pop();
                    self.finish_value();
                    true
                } else {
                    self.start_value(b)
                }
            }
            JsonExpect::ArrayCommaOrClose => {
                if matches!(b, b' ' | b'\n' | b'\r' | b'\t') {
                    return true;
                }
                if b == b',' {
                    self.expect = JsonExpect::Value;
                    true
                } else if b == b']' {
                    self.stack.pop();
                    self.finish_value();
                    true
                } else {
                    false
                }
            }
        }
    }

    fn start_value(&mut self, b: u8) -> bool {
        match b {
            b'{' => {
                self.stack.push(ContainerKind::Object);
                self.expect = JsonExpect::ObjectKeyOrClose;
                true
            }
            b'[' => {
                self.stack.push(ContainerKind::Array);
                self.expect = JsonExpect::ArrayValueOrClose;
                true
            }
            b'"' => {
                self.expect = JsonExpect::InString {
                    escaped: false,
                    unicode_rem: 0,
                    is_key: false,
                };
                true
            }
            b't' => {
                self.expect = JsonExpect::InLiteral {
                    target: b"true",
                    pos: 1,
                };
                true
            }
            b'f' => {
                self.expect = JsonExpect::InLiteral {
                    target: b"false",
                    pos: 1,
                };
                true
            }
            b'n' => {
                self.expect = JsonExpect::InLiteral {
                    target: b"null",
                    pos: 1,
                };
                true
            }
            b'-' => {
                self.expect = JsonExpect::InNumber {
                    leading_zero: false,
                    has_dot: false,
                    has_exp: false,
                    exp_sign_allowed: false,
                    need_digit: true,
                };
                true
            }
            b'0' => {
                self.expect = JsonExpect::InNumber {
                    leading_zero: true,
                    has_dot: false,
                    has_exp: false,
                    exp_sign_allowed: false,
                    need_digit: false,
                };
                true
            }
            b'1'..=b'9' => {
                self.expect = JsonExpect::InNumber {
                    leading_zero: false,
                    has_dot: false,
                    has_exp: false,
                    exp_sign_allowed: false,
                    need_digit: false,
                };
                true
            }
            _ => false,
        }
    }
}

/// Fast lazy top-K constrained JSON token picker:
/// Checks top-64 logits first (< 2 µs); falls back to full vocabulary scan only if none match.
/// Guarantees 100% syntactically valid JSON output!
pub fn pick_json_constrained_token(
    logits: &[f32],
    state: &JsonGrammarState,
    eos_ids: &[u32],
    decode_bytes: impl Fn(u32) -> Vec<u8>,
) -> Option<u32> {
    if state.is_done() {
        return eos_ids.first().copied();
    }

    // Fast path: find top-64 candidates by logit value
    let mut top: Vec<(usize, f32)> = Vec::with_capacity(65);
    let mut min_val = f32::NEG_INFINITY;
    for (idx, &v) in logits.iter().enumerate() {
        if v.is_nan() {
            continue;
        }
        if top.len() < 64 {
            top.push((idx, v));
            if top.len() == 64 {
                top.sort_by(|a, b| b.1.total_cmp(&a.1));
                min_val = top[63].1;
            }
        } else if v > min_val {
            top[63] = (idx, v);
            let mut j = 63;
            while j > 0 && top[j].1 > top[j - 1].1 {
                top.swap(j, j - 1);
                j -= 1;
            }
            min_val = top[63].1;
        }
    }
    if top.len() < 64 {
        top.sort_by(|a, b| b.1.total_cmp(&a.1));
    }

    for &(tok_id, _) in &top {
        let tid = tok_id as u32;
        if eos_ids.contains(&tid) {
            continue;
        }
        let bytes = decode_bytes(tid);
        if state.accepts_bytes(&bytes) {
            return Some(tid);
        }
    }

    // Fallback: full vocabulary scan to find highest-logit valid JSON token
    let mut best: Option<(u32, f32)> = None;
    for (idx, &v) in logits.iter().enumerate() {
        if !v.is_finite() {
            continue;
        }
        if let Some((_, bv)) = best
            && v <= bv
        {
            continue;
        }
        let tid = idx as u32;
        if eos_ids.contains(&tid) {
            continue;
        }
        let bytes = decode_bytes(tid);
        if state.accepts_bytes(&bytes) {
            best = Some((tid, v));
        }
    }
    best.map(|(id, _)| id)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_gemma4_tool_call_and_reasoning_parse() {
        let raw = "<|channel>thought\nI should check Tokyo weather.<channel|>\
                   <|tool_call>call:get_weather{city:<|\"|>Tokyo<|\"|>,days:3,metric:true}<tool_call|>";
        let parsed = parse_model_output("gemma4", raw, 1);
        assert_eq!(
            parsed.reasoning_content.as_deref(),
            Some("I should check Tokyo weather.")
        );
        assert_eq!(parsed.content, None);
        assert_eq!(parsed.tool_calls.len(), 1);
        assert_eq!(parsed.tool_calls[0].function.name, "get_weather");
        let args: Value = serde_json::from_str(&parsed.tool_calls[0].function.arguments).unwrap();
        assert_eq!(args["city"], "Tokyo");
        assert_eq!(args["days"], 3);
        assert_eq!(args["metric"], true);
    }

    #[test]
    fn test_qwen_tool_call_and_reasoning_parse() {
        let raw = "<think>\nNeed weather tool.\n</think>\n<tool_call>\n\
                   {\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}\n</tool_call>";
        let parsed = parse_model_output("qwen3_5", raw, 2);
        assert_eq!(parsed.reasoning_content.as_deref(), Some("Need weather tool."));
        assert_eq!(parsed.tool_calls.len(), 1);
        assert_eq!(parsed.tool_calls[0].function.name, "get_weather");
        let args: Value = serde_json::from_str(&parsed.tool_calls[0].function.arguments).unwrap();
        assert_eq!(args["city"], "Paris");
    }

    #[test]
    fn test_json_grammar_state_machine() {
        let mut st = JsonGrammarState::new_object();
        assert!(!st.accepts_bytes(b"Here is your JSON:"));
        assert!(!st.accepts_bytes(b"```json"));
        assert!(!st.accepts_bytes(b"{\"a\": 1, }"));
        assert!(!st.accepts_bytes(b"{\"a\": 01}"));
        assert!(!st.accepts_bytes(b"{\"a\": 1e+-2}"));
        assert!(st.feed_bytes(
            b"{\"city\": \"Tokyo\", \"temp\": 21.5, \"zero\": 0, \"exp\": 1e-2, \"tags\": [\"sunny\", null], \"ok\": true}"
        ));
        assert!(st.is_done());
        assert!(!st.accepts_bytes(b"extra"));
        assert!(st.accepts_bytes(b"\n"));
    }

    #[test]
    fn test_stream_output_parser_split_tags() {
        let mut p = StreamOutputParser::new("gemma4", 7);
        let chunks = [
            "<|chan",
            "nel>thou",
            "ght\nPlan",
            "ning...<chan",
            "nel|><|tool_",
            "call>call:get_weather{city:<|\"|>Paris<|\"|>}<tool_",
            "call|>Done!",
        ];
        let mut reasoning = String::new();
        let mut content = String::new();
        let mut calls = Vec::new();
        for c in chunks {
            for ev in p.push(c) {
                match ev {
                    StreamEvent::Reasoning(s) => reasoning.push_str(&s),
                    StreamEvent::Content(s) => content.push_str(&s),
                    StreamEvent::ToolCall { call, .. } => calls.push(call),
                }
            }
        }
        for ev in p.finish() {
            match ev {
                StreamEvent::Reasoning(s) => reasoning.push_str(&s),
                StreamEvent::Content(s) => content.push_str(&s),
                StreamEvent::ToolCall { call, .. } => calls.push(call),
            }
        }
        assert_eq!(reasoning, "Planning...");
        assert_eq!(content, "Done!");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].function.name, "get_weather");
        assert_eq!(calls[0].function.arguments, r#"{"city":"Paris"}"#);
    }

    #[test]
    fn test_gemma4_tool_prompt_formatting() {
        let tools = vec![ToolDefinition {
            tool_type: "function".into(),
            function: FunctionDefinition {
                name: "get_weather".into(),
                description: Some("Get weather for a city".into()),
                parameters: Some(serde_json::json!({
                    "type": "object",
                    "properties": {
                        "city": {"type": "string", "description": "City name"}
                    },
                    "required": ["city"]
                })),
            },
        }];
        let msgs = vec![ChatMsg {
            role: "user".into(),
            content: "Weather in Tokyo?".into(),
            tool_calls: vec![],
            tool_call_id: None,
            name: None,
        }];
        let prompt = format_gemma4_chat(&msgs, &tools, false, None);
        assert!(prompt.contains("<|tool>declaration:get_weather{"));
        assert!(prompt.contains("required:[<|\"|>city<|\"|>]"));
        assert!(prompt.ends_with("<|turn>model\n<|channel>thought\n<channel|>"));
    }

    #[test]
    fn test_qwen4_chat_template_native_xml_and_checkpoints() {
        let tools = vec![ToolDefinition {
            tool_type: "function".into(),
            function: FunctionDefinition {
                name: "shell".into(),
                description: Some("Run shell".into()),
                parameters: Some(serde_json::json!({
                    "type": "object",
                    "properties": {"command": {"type": "string"}}
                })),
            },
        }];
        let msgs = vec![
            ChatMsg {
                role: "system".into(),
                content: "Be concise.".into(),
                tool_calls: vec![],
                tool_call_id: None,
                name: None,
            },
            ChatMsg {
                role: "user".into(),
                content: "List files".into(),
                tool_calls: vec![],
                tool_call_id: None,
                name: None,
            },
            ChatMsg {
                role: "assistant".into(),
                content: String::new(),
                tool_calls: vec![ToolCall {
                    id: "call_1".into(),
                    call_type: "function".into(),
                    function: FunctionCall {
                        name: "shell".into(),
                        arguments: r#"{"command":"ls -la"}"#.into(),
                    },
                }],
                tool_call_id: None,
                name: None,
            },
            ChatMsg {
                role: "tool".into(),
                content: "README.md".into(),
                tool_calls: vec![],
                tool_call_id: Some("call_1".into()),
                name: Some("shell".into()),
            },
        ];

        let (prompt, cps) = format_qwen_chat_with_checkpoints("qwen4_moe", &msgs, &tools, false, None);
        assert!(prompt.starts_with("<|im_start|>system\nReasoning effort is set to off."));
        assert!(prompt.contains("<|im_start|>assistant\n<think></think><tool_call>\n<function=shell>\n<parameter=command>\nls -la\n</parameter>\n</function>\n</tool_call><|im_end|>\n"));
        assert!(!prompt.contains(r#"{"arguments""#));
        assert!(prompt.ends_with("<|im_start|>assistant\n<think></think>"));
        assert_eq!(cps.len(), 2);
        assert!(prompt.starts_with(&cps[0]));
        assert_eq!(cps[1], prompt);

        // With thinking enabled, generation prompt opens `<think>` without closing it.
        let (prompt_think, _) = format_qwen_chat_with_checkpoints("qwen4_moe", &msgs, &tools, true, None);
        assert!(prompt_think.starts_with("<|im_start|>system\nReasoning effort is set to high."));
        assert!(prompt_think.ends_with("<|im_start|>assistant\n<think>"));
    }

    #[test]
    fn test_stream_output_parser_qwen4_tool_call_edge_cases_never_drop() {
        // 1. Unclosed <tool_call> and missing </parameter> at EOF still parses cleanly.
        let mut p = StreamOutputParser::new("qwen4_moe", 10);
        let mut events = p.push("<tool_call>\n<function=edit>\n<parameter=oldString>\n    let x = 1;\n</function>");
        events.extend(p.finish());
        assert_eq!(p.fallback_tool_call_count(), 0);
        assert_eq!(events.len(), 1);
        match &events[0] {
            StreamEvent::ToolCall { call, .. } => {
                assert_eq!(call.function.name, "edit");
                let args: Value = serde_json::from_str(&call.function.arguments).unwrap();
                assert_eq!(args["oldString"], "    let x = 1;");
            }
            other => panic!("expected ToolCall, got {other:?}"),
        }

        // 2. Malformed <tool_call> falls back to Content instead of silently dropping!
        let mut p2 = StreamOutputParser::new("qwen4_moe", 11);
        let mut ev2 = p2.push("<tool_call>\n{\"name\": \"shell\", \"arguments\": \"broken \\s\"}\n</tool_call>");
        ev2.extend(p2.finish());
        assert_eq!(p2.fallback_tool_call_count(), 1);
        let text: String = ev2
            .into_iter()
            .filter_map(|e| match e {
                StreamEvent::Content(s) => Some(s),
                _ => None,
            })
            .collect();
        assert!(text.contains("<tool_call>"));
        assert!(text.contains("shell"));

        // 3. Two consecutive tool calls where the first omitted </tool_call>.
        let mut p3 = StreamOutputParser::new("qwen4_moe", 12);
        let mut ev3 = p3.push(
            "<tool_call>\n<function=read>\n<parameter=path>\na.rs\n</parameter>\n</function>\n\
             <tool_call>\n<function=read>\n<parameter=path>\nb.rs\n</parameter>\n</function>\n</tool_call>",
        );
        ev3.extend(p3.finish());
        let calls: Vec<ToolCall> = ev3
            .into_iter()
            .filter_map(|e| match e {
                StreamEvent::ToolCall { call, .. } => Some(call),
                _ => None,
            })
            .collect();
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].function.name, "read");
        assert_eq!(calls[1].function.name, "read");
    }

    #[test]
    fn test_stream_output_parser_qwen4_initial_in_thought() {
        let mut p = StreamOutputParser::new_with_thinking("qwen4_moe", 20, true);
        let mut events = p.push("Thinking step 1...");
        events.extend(p.push(" done.</think>Final answer."));
        events.extend(p.finish());
        let mut reasoning = String::new();
        let mut content = String::new();
        for ev in events {
            match ev {
                StreamEvent::Reasoning(s) => reasoning.push_str(&s),
                StreamEvent::Content(s) => content.push_str(&s),
                StreamEvent::ToolCall { .. } => {}
            }
        }
        assert_eq!(reasoning, "Thinking step 1... done.");
        assert_eq!(content, "Final answer.");

        let parsed = parse_model_output_with_thinking(
            "qwen4_moe",
            "Thinking step 1... done.</think>Final answer.",
            20,
            true,
        );
        assert_eq!(parsed.reasoning_content.as_deref(), Some("Thinking step 1... done."));
        assert_eq!(parsed.content.as_deref(), Some("Final answer."));
    }
}
