// audio/transcription/deepgram_provider.rs
//
// Deepgram cloud transcription provider (pre-recorded API, one request per VAD chunk).

use super::provider::{TranscriptionError, TranscriptionProvider, TranscriptResult};
use async_trait::async_trait;
use bytes::Bytes;
use log::{info, warn};
use crate::audio::speaker_turns::Utterance;
use serde::Deserialize;
use std::path::Path;
use std::time::{Duration, Instant};

const DEEPGRAM_LISTEN_URL: &str = "https://api.deepgram.com/v1/listen";
pub const DEFAULT_DEEPGRAM_MODEL: &str = "nova-3";
const SAMPLE_RATE: u32 = 16000;
const REQUEST_TIMEOUT: Duration = Duration::from_secs(30);
const FILE_REQUEST_TIMEOUT: Duration = Duration::from_secs(30 * 60);
// Deepgram closes idle keep-alive connections; drop ours before that happens
const POOL_IDLE_TIMEOUT: Duration = Duration::from_secs(15);
const MAX_ATTEMPTS: u32 = 3;
const RETRY_BACKOFF: Duration = Duration::from_millis(300);

/// Deepgram transcription provider (sends each speech chunk to the Deepgram REST API)
pub struct DeepgramProvider {
    client: reqwest::Client,
    /// For whole recordings: the upload and the processing of hours of audio take minutes
    file_client: reqwest::Client,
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

        let file_client = reqwest::Client::builder()
            .timeout(FILE_REQUEST_TIMEOUT)
            .pool_idle_timeout(POOL_IDLE_TIMEOUT)
            .build()
            .map_err(|e| format!("Failed to build HTTP client: {}", e))?;

        let model = if model.trim().is_empty() {
            DEFAULT_DEEPGRAM_MODEL.to_string()
        } else {
            model
        };

        Ok(Self { client, file_client, api_key, model })
    }

    async fn send(
        &self,
        client: &reqwest::Client,
        audio: Bytes,
        content_type: &str,
        language: &str,
        options: &[(&str, &str)],
    ) -> Result<reqwest::Response, reqwest::Error> {
        client
            .post(DEEPGRAM_LISTEN_URL)
            .query(&[
                ("model", self.model.as_str()),
                ("language", language),
                ("smart_format", "true"),
                ("punctuate", "true"),
            ])
            .query(options)
            .header("Authorization", format!("Token {}", self.api_key))
            .header("Content-Type", content_type)
            .body(audio)
            .send()
            .await
    }

    /// Send audio to Deepgram, retrying transient failures
    async fn request(
        &self,
        client: &reqwest::Client,
        audio: Bytes,
        content_type: &str,
        language: &str,
        options: &[(&str, &str)],
    ) -> Result<reqwest::Response, TranscriptionError> {
        let mut attempt = 1;
        loop {
            let error = match self.send(client, audio.clone(), content_type, language, options).await {
                Ok(response) if response.status().is_success() => return Ok(response),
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
        }
    }

    /// Transcribe a whole recording in one request, telling the voices apart.
    /// `audio` is the recording file as stored (any container Deepgram accepts).
    pub async fn transcribe_file_diarized(
        &self,
        audio: Bytes,
        content_type: &str,
        language: Option<&str>,
    ) -> Result<DiarizedTranscript, TranscriptionError> {
        let language = deepgram_language(language);
        let started = Instant::now();

        let response = self
            .request(
                &self.file_client,
                audio,
                content_type,
                &language,
                &[("diarize", "true"), ("utterances", "true")],
            )
            .await?;

        let body = response
            .text()
            .await
            .map_err(|e| TranscriptionError::EngineFailed(format!("Could not read the Deepgram response: {}", e)))?;
        let transcript = parse_diarized(&body).map_err(TranscriptionError::EngineFailed)?;

        info!(
            "Deepgram ({}, {}) transcribed {:.1}s of audio with diarization in {}ms ({} utterances)",
            self.model,
            language,
            transcript.duration_s,
            started.elapsed().as_millis(),
            transcript.utterances.len()
        );

        Ok(transcript)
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

/// A whole recording transcribed in one request, with the voice of each utterance
#[derive(Debug, Clone, PartialEq)]
pub struct DiarizedTranscript {
    pub duration_s: f64,
    pub utterances: Vec<Utterance>,
}

#[derive(Debug, Deserialize)]
struct DiarizedResponse {
    metadata: DiarizedMetadata,
    results: DiarizedResults,
}

#[derive(Debug, Deserialize)]
struct DiarizedMetadata {
    duration: f64,
}

#[derive(Debug, Deserialize)]
struct DiarizedResults {
    #[serde(default)]
    utterances: Vec<DeepgramUtterance>,
}

#[derive(Debug, Deserialize)]
struct DeepgramUtterance {
    start: f64,
    end: f64,
    transcript: String,
    #[serde(default)]
    speaker: u32,
}

fn parse_diarized(body: &str) -> Result<DiarizedTranscript, String> {
    let parsed: DiarizedResponse =
        serde_json::from_str(body).map_err(|e| format!("Invalid Deepgram response: {}", e))?;

    Ok(DiarizedTranscript {
        duration_s: parsed.metadata.duration,
        utterances: parsed
            .results
            .utterances
            .into_iter()
            .map(|utterance| Utterance {
                start_s: utterance.start,
                end_s: utterance.end,
                speaker: utterance.speaker,
                text: utterance.transcript.trim().to_string(),
            })
            .collect(),
    })
}

/// Content type Deepgram should be told for a stored recording
pub fn audio_content_type(path: &Path) -> &'static str {
    let extension = path
        .extension()
        .map(|ext| ext.to_string_lossy().to_lowercase())
        .unwrap_or_default();

    match extension.as_str() {
        "mp4" | "m4a" => "audio/mp4",
        "wav" => "audio/wav",
        "mp3" => "audio/mpeg",
        "flac" => "audio/flac",
        "ogg" => "audio/ogg",
        "webm" => "audio/webm",
        _ => "application/octet-stream",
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
        let wav = Bytes::from(encode_wav_pcm16(&audio, SAMPLE_RATE));
        let started = Instant::now();

        let response = self.request(&self.client, wav, "audio/wav", &language, &[]).await?;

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
    fn diarized_response_gives_each_utterance_its_voice() {
        let body = r#"{
            "metadata": { "duration": 12.5 },
            "results": {
                "channels": [],
                "utterances": [
                    { "start": 0.4, "end": 2.0, "confidence": 0.9, "transcript": "Bom dia.", "speaker": 0 },
                    { "start": 2.3, "end": 4.1, "confidence": 0.8, "transcript": "Oi, tudo bem?", "speaker": 1 }
                ]
            }
        }"#;

        let transcript = parse_diarized(body).unwrap();

        assert_eq!(transcript.duration_s, 12.5);
        assert_eq!(
            transcript.utterances,
            vec![
                Utterance { start_s: 0.4, end_s: 2.0, speaker: 0, text: "Bom dia.".to_string() },
                Utterance { start_s: 2.3, end_s: 4.1, speaker: 1, text: "Oi, tudo bem?".to_string() },
            ]
        );
    }

    #[test]
    fn diarized_response_without_speech_has_no_utterances() {
        let transcript = parse_diarized(r#"{ "metadata": { "duration": 3.0 }, "results": { "channels": [] } }"#).unwrap();
        assert!(transcript.utterances.is_empty());
    }

    #[test]
    fn recording_container_is_sent_with_its_own_content_type() {
        assert_eq!(audio_content_type(Path::new("audio.mp4")), "audio/mp4");
        assert_eq!(audio_content_type(Path::new("AUDIO.WAV")), "audio/wav");
        assert_eq!(audio_content_type(Path::new("audio.xyz")), "application/octet-stream");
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
