// audio/transcription/deepgram_provider.rs
//
// Deepgram cloud transcription provider (pre-recorded API, one request per VAD chunk).

use super::provider::{TranscriptionError, TranscriptionProvider, TranscriptResult};
use async_trait::async_trait;
use log::{info, warn};
use serde::Deserialize;
use std::time::{Duration, Instant};

const DEEPGRAM_LISTEN_URL: &str = "https://api.deepgram.com/v1/listen";
pub const DEFAULT_DEEPGRAM_MODEL: &str = "nova-3";
const SAMPLE_RATE: u32 = 16000;
const REQUEST_TIMEOUT: Duration = Duration::from_secs(30);
// Deepgram closes idle keep-alive connections; drop ours before that happens
const POOL_IDLE_TIMEOUT: Duration = Duration::from_secs(15);
const MAX_ATTEMPTS: u32 = 3;
const RETRY_BACKOFF: Duration = Duration::from_millis(300);

/// Deepgram transcription provider (sends each speech chunk to the Deepgram REST API)
pub struct DeepgramProvider {
    client: reqwest::Client,
    api_key: String,
    model: String,
}

#[derive(Debug, Deserialize)]
struct DeepgramResponse {
    results: DeepgramResults,
}

#[derive(Debug, Deserialize)]
struct DeepgramResults {
    channels: Vec<DeepgramChannel>,
}

#[derive(Debug, Deserialize)]
struct DeepgramChannel {
    alternatives: Vec<DeepgramAlternative>,
}

#[derive(Debug, Deserialize)]
struct DeepgramAlternative {
    transcript: String,
    confidence: Option<f32>,
}

impl DeepgramProvider {
    pub fn new(api_key: String, model: String) -> Result<Self, String> {
        let client = reqwest::Client::builder()
            .timeout(REQUEST_TIMEOUT)
            .pool_idle_timeout(POOL_IDLE_TIMEOUT)
            .build()
            .map_err(|e| format!("Failed to build HTTP client: {}", e))?;

        let model = if model.trim().is_empty() {
            DEFAULT_DEEPGRAM_MODEL.to_string()
        } else {
            model
        };

        Ok(Self { client, api_key, model })
    }

    async fn send(&self, wav: Vec<u8>, language: &str) -> Result<reqwest::Response, reqwest::Error> {
        self.client
            .post(DEEPGRAM_LISTEN_URL)
            .query(&[
                ("model", self.model.as_str()),
                ("language", language),
                ("smart_format", "true"),
                ("punctuate", "true"),
            ])
            .header("Authorization", format!("Token {}", self.api_key))
            .header("Content-Type", "audio/wav")
            .body(wav)
            .send()
            .await
    }
}

/// Transient failures worth retrying: dropped connections, timeouts, rate limits and 5xx
fn is_retryable_status(status: reqwest::StatusCode) -> bool {
    status == reqwest::StatusCode::TOO_MANY_REQUESTS || status.is_server_error()
}

/// Map the app language preference to a Deepgram language parameter.
/// Brazilian Portuguese is the default for "pt" since Deepgram distinguishes pt-BR / pt-PT.
pub fn deepgram_language(language: Option<&str>) -> String {
    match language.map(str::trim) {
        None | Some("") | Some("auto") | Some("auto-translate") => "multi".to_string(),
        Some("pt") => "pt-BR".to_string(),
        Some(code) => code.to_string(),
    }
}

/// Encode 16kHz mono f32 samples as a 16-bit PCM WAV file in memory
pub fn encode_wav_pcm16(samples: &[f32], sample_rate: u32) -> Vec<u8> {
    let data_len = (samples.len() * 2) as u32;
    let mut wav = Vec::with_capacity(44 + data_len as usize);

    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&(36 + data_len).to_le_bytes());
    wav.extend_from_slice(b"WAVE");
    wav.extend_from_slice(b"fmt ");
    wav.extend_from_slice(&16u32.to_le_bytes()); // fmt chunk size
    wav.extend_from_slice(&1u16.to_le_bytes()); // PCM
    wav.extend_from_slice(&1u16.to_le_bytes()); // mono
    wav.extend_from_slice(&sample_rate.to_le_bytes());
    wav.extend_from_slice(&(sample_rate * 2).to_le_bytes()); // byte rate
    wav.extend_from_slice(&2u16.to_le_bytes()); // block align
    wav.extend_from_slice(&16u16.to_le_bytes()); // bits per sample
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&data_len.to_le_bytes());

    for &sample in samples {
        let value = (sample.clamp(-1.0, 1.0) * i16::MAX as f32) as i16;
        wav.extend_from_slice(&value.to_le_bytes());
    }

    wav
}

#[async_trait]
impl TranscriptionProvider for DeepgramProvider {
    async fn transcribe(
        &self,
        audio: Vec<f32>,
        language: Option<String>,
    ) -> std::result::Result<TranscriptResult, TranscriptionError> {
        let language = deepgram_language(language.as_deref());
        let wav = encode_wav_pcm16(&audio, SAMPLE_RATE);
        let started = Instant::now();

        let mut attempt = 1;
        let response = loop {
            let error = match self.send(wav.clone(), &language).await {
                Ok(response) if response.status().is_success() => break response,
                Ok(response) => {
                    let status = response.status();
                    let body = response.text().await.unwrap_or_default();
                    let message = format!("Deepgram returned {}: {}", status, body);
                    if !is_retryable_status(status) {
                        warn!("{}", message);
                        return Err(TranscriptionError::EngineFailed(message));
                    }
                    message
                }
                Err(e) => format!("Deepgram request failed: {}", e),
            };

            if attempt >= MAX_ATTEMPTS {
                warn!("{} (giving up after {} attempts)", error, attempt);
                return Err(TranscriptionError::EngineFailed(error));
            }
            warn!("{} (attempt {}/{}, retrying)", error, attempt, MAX_ATTEMPTS);
            tokio::time::sleep(RETRY_BACKOFF * attempt).await;
            attempt += 1;
        };

        let parsed: DeepgramResponse = response
            .json()
            .await
            .map_err(|e| TranscriptionError::EngineFailed(format!("Invalid Deepgram response: {}", e)))?;

        let alternative = parsed
            .results
            .channels
            .into_iter()
            .next()
            .and_then(|channel| channel.alternatives.into_iter().next());

        let (text, confidence) = match alternative {
            Some(alt) => (alt.transcript.trim().to_string(), alt.confidence),
            None => (String::new(), None),
        };

        info!(
            "Deepgram ({}, {}) transcribed {:.1}s of audio in {}ms",
            self.model,
            language,
            audio.len() as f32 / SAMPLE_RATE as f32,
            started.elapsed().as_millis()
        );

        Ok(TranscriptResult {
            text,
            confidence,
            is_partial: false,
        })
    }

    async fn is_model_loaded(&self) -> bool {
        // Cloud provider: always ready once an API key is configured
        !self.api_key.is_empty()
    }

    async fn get_current_model(&self) -> Option<String> {
        Some(self.model.clone())
    }

    fn provider_name(&self) -> &'static str {
        "Deepgram"
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn portuguese_maps_to_brazilian_portuguese() {
        assert_eq!(deepgram_language(Some("pt")), "pt-BR");
    }

    #[test]
    fn auto_detect_maps_to_multilingual() {
        assert_eq!(deepgram_language(None), "multi");
        assert_eq!(deepgram_language(Some("auto")), "multi");
        assert_eq!(deepgram_language(Some("auto-translate")), "multi");
    }

    #[test]
    fn retries_only_transient_statuses() {
        assert!(is_retryable_status(reqwest::StatusCode::TOO_MANY_REQUESTS));
        assert!(is_retryable_status(reqwest::StatusCode::BAD_GATEWAY));
        assert!(!is_retryable_status(reqwest::StatusCode::UNAUTHORIZED));
        assert!(!is_retryable_status(reqwest::StatusCode::BAD_REQUEST));
    }

    #[test]
    fn other_languages_pass_through() {
        assert_eq!(deepgram_language(Some("es")), "es");
    }

    #[test]
    fn wav_header_and_samples_are_encoded() {
        let wav = encode_wav_pcm16(&[0.0, 1.0, -1.0], 16000);
        assert_eq!(&wav[0..4], b"RIFF");
        assert_eq!(&wav[8..12], b"WAVE");
        assert_eq!(wav.len(), 44 + 6);
        assert_eq!(u32::from_le_bytes(wav[24..28].try_into().unwrap()), 16000);
        assert_eq!(i16::from_le_bytes([wav[46], wav[47]]), i16::MAX);
    }
}
