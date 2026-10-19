// assistant/claude.rs
//
// Streaming answers from Claude (Messages API over SSE). Rust has no official
// Anthropic SDK, so this speaks the HTTP API directly.

use futures_util::StreamExt;
use serde::Deserialize;
use serde_json::json;

const MESSAGES_URL: &str = "https://api.anthropic.com/v1/messages";
const ANTHROPIC_VERSION: &str = "2023-06-01";
/// Fast and cheap enough to answer live; a full short answer measured at ~1.5s
pub const DEFAULT_ANSWER_MODEL: &str = "claude-haiku-5-5";
/// Models offered for live answers. Sonnet answers with more care but took ~2-2.7s to
/// its first word in the same test.
pub const ANSWER_MODELS: &[&str] = &[DEFAULT_ANSWER_MODEL, "claude-sonnet-5-5"];

/// Credentials and model used for live answers (separate from the summary model)
#[derive(Clone)]
pub struct AnswerApi {
    pub api_key: String,
    pub model: String,
}

/// Latency matters more than depth here. Sonnet 5.5 rejects `disabled` and turns
/// thinking off with `between_tools` instead.
fn thinking_off(model: &str) -> serde_json::Value {
    if model.starts_with("claude-sonnet-5-5") {
        json!({"type": "between_tools"})
    } else {
        json!({"type": "disabled"})
    }
}
const MAX_TOKENS: u32 = 400;

const SYSTEM_PROMPT: &str = "Você é um assistente ao vivo numa reunião de trabalho. \
Quem lê suas respostas é o usuário, que vai falar a resposta na reunião. \
Responda em português do Brasil, direto ao ponto, em no máximo 3 frases curtas. \
A transcrição é automática e pode ter erros ou cortes; interprete pelo contexto. \
Se faltar informação para responder, diga em uma frase o que seria preciso saber.";

#[derive(Debug, Deserialize)]
struct StreamData {
    #[serde(rename = "type")]
    kind: String,
    delta: Option<StreamDelta>,
    error: Option<StreamError>,
}

#[derive(Debug, Deserialize)]
struct StreamDelta {
    #[serde(rename = "type")]
    kind: Option<String>,
    text: Option<String>,
    stop_reason: Option<String>,
}

#[derive(Debug, Deserialize)]
struct StreamError {
    message: String,
}

pub fn user_prompt(context: &str, question: Option<&str>) -> String {
    match question {
        Some(question) => format!(
            "Conversa recente:\n{}\n\nPergunta detectada (pode estar incompleta):\n{}",
            context, question
        ),
        None => format!(
            "Conversa recente:\n{}\n\nResponda à pergunta ou dúvida mais recente dessa conversa.",
            context
        ),
    }
}

/// Handle one SSE `data:` payload. Returns Ok(true) when the stream is finished.
fn handle_data(data: &str, on_text: &mut impl FnMut(&str)) -> Result<bool, String> {
    let Ok(event) = serde_json::from_str::<StreamData>(data) else {
        return Ok(false);
    };
    match event.kind.as_str() {
        "content_block_delta" => {
            if let Some(delta) = event.delta {
                if delta.kind.as_deref() == Some("text_delta") {
                    if let Some(text) = delta.text {
                        on_text(&text);
                    }
                }
            }
            Ok(false)
        }
        "message_delta" => match event.delta.and_then(|d| d.stop_reason) {
            Some(reason) if reason == "refusal" => Err("Claude recusou responder".to_string()),
            _ => Ok(false),
        },
        "message_stop" => Ok(true),
        "error" => Err(event
            .error
            .map(|e| e.message)
            .unwrap_or_else(|| "Claude stream error".to_string())),
        _ => Ok(false),
    }
}

pub async fn stream_answer(
    client: &reqwest::Client,
    api: &AnswerApi,
    prompt: String,
    mut on_text: impl FnMut(&str),
) -> Result<(), String> {
    let body = json!({
        "model": api.model,
        "max_tokens": MAX_TOKENS,
        "stream": true,
        "thinking": thinking_off(&api.model),
        "output_config": {"effort": "low"},
        "system": SYSTEM_PROMPT,
        "messages": [{"role": "user", "content": prompt}],
    });

    let response = client
        .post(MESSAGES_URL)
        .header("x-api-key", &api.api_key)
        .header("anthropic-version", ANTHROPIC_VERSION)
        .json(&body)
        .send()
        .await
        .map_err(|e| format!("Claude request failed: {}", e))?;

    let status = response.status();
    if !status.is_success() {
        let body = response.text().await.unwrap_or_default();
        return Err(format!("Claude returned {}: {}", status, body));
    }

    let mut stream = response.bytes_stream();
    let mut buffer = String::new();
    while let Some(chunk) = stream.next().await {
        let chunk = chunk.map_err(|e| format!("Claude stream failed: {}", e))?;
        buffer.push_str(&String::from_utf8_lossy(&chunk));
        while let Some(newline) = buffer.find('\n') {
            let line: String = buffer.drain(..=newline).collect();
            if let Some(data) = line.trim_end().strip_prefix("data:") {
                if handle_data(data.trim(), &mut on_text)? {
                    return Ok(());
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn collects_text_deltas_until_stop() {
        let mut text = String::new();
        let mut push = |t: &str| text.push_str(t);
        let delta = r#"{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"Olá"}}"#;
        assert_eq!(handle_data(delta, &mut push), Ok(false));
        assert_eq!(handle_data(r#"{"type":"ping"}"#, &mut push), Ok(false));
        assert_eq!(handle_data(r#"{"type":"message_stop"}"#, &mut push), Ok(true));
        assert_eq!(text, "Olá");
    }

    #[test]
    fn turns_thinking_off_per_model() {
        assert_eq!(thinking_off("claude-haiku-5-5")["type"], "disabled");
        assert_eq!(thinking_off("claude-sonnet-5-5")["type"], "between_tools");
    }

    #[test]
    fn reports_errors_and_refusals() {
        let mut ignore = |_: &str| {};
        let error = r#"{"type":"error","error":{"type":"overloaded_error","message":"Overloaded"}}"#;
        assert_eq!(handle_data(error, &mut ignore), Err("Overloaded".to_string()));
        let refusal = r#"{"type":"message_delta","delta":{"stop_reason":"refusal"},"usage":{"output_tokens":1}}"#;
        assert!(handle_data(refusal, &mut ignore).is_err());
    }
}
