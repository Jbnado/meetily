// assistant/deepgram_stream.rs
//
// Deepgram live streaming protocol helpers (WebSocket URL, audio encoding, result parsing).

use serde::Deserialize;

const DEEPGRAM_LIVE_URL: &str = "wss://api.deepgram.com/v1/listen";

/// Build the live listen URL. Interim results let the assistant judge a question
/// before the speaker finishes; endpointing marks where an utterance ends.
pub fn listen_url(model: &str, language: &str, sample_rate: u32) -> String {
    format!(
        "{}?model={}&language={}&encoding=linear16&sample_rate={}&channels=1\
         &interim_results=true&smart_format=true&punctuate=true\
         &endpointing=300&utterance_end_ms=1000",
        DEEPGRAM_LIVE_URL, model, language, sample_rate
    )
}

/// Encode f32 samples as little-endian 16-bit PCM
pub fn to_linear16(samples: &[f32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(samples.len() * 2);
    for &sample in samples {
        let value = (sample.clamp(-1.0, 1.0) * i16::MAX as f32) as i16;
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    bytes
}

#[derive(Debug, PartialEq)]
pub enum StreamEvent {
    /// Hypothesis for the audio since the last final result; replaced by the next one
    Interim(String),
    /// Finalized text; `speech_final` marks the end of the utterance
    Final { text: String, speech_final: bool },
    /// Deepgram detected a gap after the last word (fallback when endpointing misses)
    UtteranceEnd,
    Other,
}

#[derive(Debug, Deserialize)]
struct LiveMessage {
    #[serde(rename = "type")]
    kind: String,
    channel: Option<LiveChannel>,
    is_final: Option<bool>,
    speech_final: Option<bool>,
}

#[derive(Debug, Deserialize)]
struct LiveChannel {
    alternatives: Vec<LiveAlternative>,
}

#[derive(Debug, Deserialize)]
struct LiveAlternative {
    transcript: String,
}

pub fn parse_message(text: &str) -> StreamEvent {
    let Ok(message) = serde_json::from_str::<LiveMessage>(text) else {
        return StreamEvent::Other;
    };
    match message.kind.as_str() {
        "Results" => {
            let transcript = message
                .channel
                .and_then(|channel| channel.alternatives.into_iter().next())
                .map(|alt| alt.transcript.trim().to_string())
                .unwrap_or_default();
            if message.is_final.unwrap_or(false) {
                StreamEvent::Final {
                    text: transcript,
                    speech_final: message.speech_final.unwrap_or(false),
                }
            } else {
                StreamEvent::Interim(transcript)
            }
        }
        "UtteranceEnd" => StreamEvent::UtteranceEnd,
        _ => StreamEvent::Other,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_interim_and_final_results() {
        let interim = r#"{"type":"Results","channel":{"alternatives":[{"transcript":"você sabe "}]},"is_final":false,"speech_final":false}"#;
        assert_eq!(parse_message(interim), StreamEvent::Interim("você sabe".into()));

        let fin = r#"{"type":"Results","channel":{"alternatives":[{"transcript":"Você sabe por quê?"}]},"is_final":true,"speech_final":true}"#;
        assert_eq!(
            parse_message(fin),
            StreamEvent::Final { text: "Você sabe por quê?".into(), speech_final: true }
        );
    }

    #[test]
    fn parses_utterance_end_and_ignores_metadata() {
        assert_eq!(parse_message(r#"{"type":"UtteranceEnd","last_word_end":2.1}"#), StreamEvent::UtteranceEnd);
        assert_eq!(parse_message(r#"{"type":"Metadata","request_id":"x"}"#), StreamEvent::Other);
        assert_eq!(parse_message("not json"), StreamEvent::Other);
    }

    #[test]
    fn encodes_linear16() {
        assert_eq!(to_linear16(&[0.0, 1.0, -1.0]), vec![0, 0, 0xff, 0x7f, 0x01, 0x80]);
    }
}
