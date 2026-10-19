// assistant/session.rs
//
// One live assistant session: streams meeting audio to Deepgram, asks Jev whether the
// utterance in progress is a question, and streams a Claude answer as soon as it is.

use super::claude;
use super::deepgram_stream::{self, StreamEvent};
use super::jev::{self, QuestionCheck};
use futures_util::{SinkExt, StreamExt};
use log::{info, warn};
use std::collections::VecDeque;
use std::time::{Duration, Instant};
use tauri::{AppHandle, Emitter, Runtime};
use tokio::sync::mpsc::{self, UnboundedReceiver, UnboundedSender};
use tokio::task::JoinHandle;
use tokio_tungstenite::tungstenite::client::IntoClientRequest;
use tokio_tungstenite::tungstenite::Message;

const DEEPGRAM_MODEL: &str = "nova-3";
/// Deepgram closes a live socket after ~10s without data; keep it open through pauses
const KEEPALIVE_INTERVAL: Duration = Duration::from_secs(5);
const RECONNECT_DELAY: Duration = Duration::from_secs(2);
const HISTORY_UTTERANCES: usize = 30;
/// Claude sees the whole meeting so it can answer from something said long ago.
/// About 2h of speech; past that the oldest part is dropped.
const MEETING_MAX_CHARS: usize = 120_000;
/// Partial utterances shorter than this rarely carry a judgeable question
const MIN_WORDS_TO_CHECK: usize = 4;
/// Before the speaker finishes, only answer when Jev is confident on both judgments
const INTERIM_QUESTION_THRESHOLD: f32 = 0.8;
const ANSWERABLE_THRESHOLD: f32 = 0.6;
/// A finished utterance no longer needs the "clear enough yet" judgment
const FINAL_QUESTION_THRESHOLD: f32 = 0.7;
/// Re-answer when the final question grew this much past what was answered early
const REANSWER_EXTRA_WORDS: usize = 4;

pub enum Command {
    AnswerNow,
    Stop,
}

pub struct SessionConfig {
    pub deepgram_key: String,
    pub answer: claude::AnswerApi,
    pub typesafe_key: Option<String>,
    pub language: String,
}

#[derive(Clone, serde::Serialize)]
pub struct StatusEvent {
    pub state: &'static str,
    pub message: Option<String>,
}

#[derive(Clone, serde::Serialize)]
struct CaptionEvent {
    text: String,
}

#[derive(Clone, serde::Serialize)]
pub struct AnswerStartEvent {
    pub id: u64,
    pub question: String,
    /// "auto" (detected by Jev) or "manual" (Responder agora)
    pub source: &'static str,
    /// True when the answer started before the speaker finished the question
    pub before_end: bool,
    pub check: Option<QuestionCheck>,
}

#[derive(Clone, serde::Serialize)]
pub struct AnswerDeltaEvent {
    pub id: u64,
    pub text: String,
}

#[derive(Clone, serde::Serialize)]
pub struct AnswerDoneEvent {
    pub id: u64,
    pub first_token_ms: Option<u128>,
    pub total_ms: u128,
    pub error: Option<String>,
}

pub fn emit_status<R: Runtime>(app: &AppHandle<R>, state: &'static str, message: Option<String>) {
    let _ = app.emit("assistant-status", StatusEvent { state, message });
}

fn word_count(text: &str) -> usize {
    text.split_whitespace().count()
}

pub fn should_answer(check: &QuestionCheck, is_final: bool) -> bool {
    if is_final {
        check.is_question >= FINAL_QUESTION_THRESHOLD
    } else {
        check.is_question >= INTERIM_QUESTION_THRESHOLD && check.answerable_now >= ANSWERABLE_THRESHOLD
    }
}

pub fn needs_reanswer(answered: &str, final_text: &str) -> bool {
    word_count(final_text) >= word_count(answered) + REANSWER_EXTRA_WORDS
}

/// Rolling transcript built from Deepgram interim/final results
#[derive(Default)]
pub struct LiveTranscript {
    /// Recent utterances, the context Jev judges each utterance in
    history: VecDeque<String>,
    /// Every utterance of the session, for Claude
    meeting: VecDeque<String>,
    meeting_chars: usize,
    finals: String,
    interim: String,
    utterance_id: u64,
}

impl LiveTranscript {
    pub fn current(&self) -> String {
        let mut text = self.finals.clone();
        if !self.interim.is_empty() {
            if !text.is_empty() {
                text.push(' ');
            }
            text.push_str(&self.interim);
        }
        text
    }

    pub fn context(&self) -> String {
        self.history.iter().cloned().collect::<Vec<_>>().join("\n")
    }

    pub fn meeting(&self) -> String {
        self.meeting.iter().cloned().collect::<Vec<_>>().join("\n")
    }

    fn set_interim(&mut self, text: String) {
        self.interim = text;
    }

    fn push_final(&mut self, text: &str) {
        self.interim.clear();
        if text.is_empty() {
            return;
        }
        if !self.finals.is_empty() {
            self.finals.push(' ');
        }
        self.finals.push_str(text);
    }

    /// Close the utterance in progress; returns its id and text when it had any words
    fn finish(&mut self) -> Option<(u64, String)> {
        let text = self.current();
        self.finals.clear();
        self.interim.clear();
        if text.is_empty() {
            return None;
        }
        let id = self.utterance_id;
        self.utterance_id += 1;
        self.history.push_back(text.clone());
        while self.history.len() > HISTORY_UTTERANCES {
            self.history.pop_front();
        }
        self.meeting_chars += text.len();
        self.meeting.push_back(text.clone());
        while self.meeting_chars > MEETING_MAX_CHARS {
            match self.meeting.pop_front() {
                Some(old) => self.meeting_chars -= old.len(),
                None => break,
            }
        }
        Some((id, text))
    }
}

struct JevResult {
    utterance_id: u64,
    text: String,
    is_final: bool,
    result: Result<QuestionCheck, String>,
}

struct Session<R: Runtime> {
    app: AppHandle<R>,
    config: SessionConfig,
    http: reqwest::Client,
    transcript: LiveTranscript,
    jev_tx: UnboundedSender<JevResult>,
    jev_in_flight: bool,
    pending_final: Option<(u64, String)>,
    pending_interim: bool,
    /// Utterance answered automatically, with the question text that was sent
    answered: Option<(u64, String)>,
    answer_task: Option<JoinHandle<()>>,
}

impl<R: Runtime> Session<R> {
    fn handle_event(&mut self, event: StreamEvent) {
        match event {
            StreamEvent::Interim(text) => {
                self.transcript.set_interim(text);
                self.on_progress();
            }
            StreamEvent::Final { text, speech_final } => {
                self.transcript.push_final(&text);
                if speech_final {
                    self.finish_utterance();
                } else {
                    self.on_progress();
                }
            }
            StreamEvent::UtteranceEnd => self.finish_utterance(),
            StreamEvent::Other => {}
        }
    }

    fn on_progress(&mut self) {
        let text = self.transcript.current();
        let _ = self.app.emit("assistant-caption", CaptionEvent { text: text.clone() });
        let id = self.transcript.utterance_id;
        if word_count(&text) < MIN_WORDS_TO_CHECK || self.answered.as_ref().is_some_and(|(a, _)| *a == id) {
            return;
        }
        if self.jev_in_flight {
            self.pending_interim = true;
        } else {
            self.check(id, text, false);
        }
    }

    fn finish_utterance(&mut self) {
        let Some((id, text)) = self.transcript.finish() else {
            return;
        };
        let _ = self.app.emit("assistant-caption", CaptionEvent { text: String::new() });

        if let Some((answered_id, answered_text)) = self.answered.clone() {
            if answered_id == id {
                // Answered early from a partial question; redo it if the question kept going
                if needs_reanswer(&answered_text, &text) {
                    info!("Assistant: question grew after early answer, re-answering");
                    self.start_answer(id, text, "auto", false, None);
                }
                return;
            }
        }
        if self.jev_in_flight {
            self.pending_final = Some((id, text));
        } else {
            self.check(id, text, true);
        }
    }

    fn check(&mut self, utterance_id: u64, text: String, is_final: bool) {
        let Some(key) = self.config.typesafe_key.clone() else {
            return;
        };
        self.jev_in_flight = true;
        let http = self.http.clone();
        let context = self.transcript.context();
        let tx = self.jev_tx.clone();
        tokio::spawn(async move {
            let result = jev::check_question(&http, &key, &context, &text).await;
            let _ = tx.send(JevResult { utterance_id, text, is_final, result });
        });
    }

    fn handle_jev(&mut self, jev: JevResult) {
        self.jev_in_flight = false;
        match jev.result {
            Ok(check) => {
                let already = self.answered.as_ref().is_some_and(|(a, _)| *a == jev.utterance_id);
                if !already && should_answer(&check, jev.is_final) {
                    info!(
                        "Assistant: question detected (q={:.2}, ready={:.2}, final={})",
                        check.is_question, check.answerable_now, jev.is_final
                    );
                    self.start_answer(jev.utterance_id, jev.text, "auto", !jev.is_final, Some(check));
                }
            }
            Err(e) => warn!("Assistant: {}", e),
        }

        if let Some((id, text)) = self.pending_final.take() {
            self.check(id, text, true);
        } else if std::mem::take(&mut self.pending_interim) {
            self.on_progress();
        }
    }

    fn answer_now(&mut self) {
        let current = self.transcript.current();
        let mut context = self.transcript.meeting();
        if !current.is_empty() {
            context.push('\n');
            context.push_str(&current);
        }
        if context.trim().is_empty() {
            emit_status(&self.app, "listening", Some("Ainda não há fala para responder".into()));
            return;
        }
        let question = if current.is_empty() {
            self.transcript.history.back().cloned().unwrap_or_default()
        } else {
            current
        };
        let id = super::next_answer_id();
        spawn_answer(
            self.app.clone(),
            self.http.clone(),
            self.config.answer.clone(),
            id,
            question,
            claude::user_prompt(&context, None),
            "manual",
            false,
            None,
        );
    }

    fn start_answer(
        &mut self,
        utterance_id: u64,
        question: String,
        source: &'static str,
        before_end: bool,
        check: Option<QuestionCheck>,
    ) {
        if let Some(task) = self.answer_task.take() {
            if self.answered.as_ref().is_some_and(|(a, _)| *a == utterance_id) {
                task.abort();
            }
        }
        self.answered = Some((utterance_id, question.clone()));
        let id = super::next_answer_id();
        let prompt = claude::user_prompt(&self.transcript.meeting(), Some(&question));
        self.answer_task = Some(spawn_answer(
            self.app.clone(),
            self.http.clone(),
            self.config.answer.clone(),
            id,
            question,
            prompt,
            source,
            before_end,
            check,
        ));
    }
}

#[allow(clippy::too_many_arguments)]
pub fn spawn_answer<R: Runtime>(
    app: AppHandle<R>,
    http: reqwest::Client,
    api: claude::AnswerApi,
    id: u64,
    question: String,
    prompt: String,
    source: &'static str,
    before_end: bool,
    check: Option<QuestionCheck>,
) -> JoinHandle<()> {
    tokio::spawn(async move {
        let started = Instant::now();
        // The card only shows up once the answer is known not to be a skip, so
        // non-questions never flash on screen
        let mut start = Some(AnswerStartEvent { id, question, source, before_end, check });
        let mut opening = String::new();
        let mut skipped = false;
        let mut first_token_ms = None;
        let result = claude::stream_answer(&http, &api, prompt, |text| {
            if skipped {
                return;
            }
            let text = if let Some(event) = start.take() {
                opening.push_str(text);
                match claude::opening(&opening) {
                    claude::Opening::Undecided => {
                        start = Some(event);
                        return;
                    }
                    claude::Opening::Skip => {
                        skipped = true;
                        return;
                    }
                    claude::Opening::Answer => {
                        let _ = app.emit("assistant-answer-start", event);
                        opening.as_str()
                    }
                }
            } else {
                text
            };
            first_token_ms.get_or_insert_with(|| started.elapsed().as_millis());
            let _ = app.emit("assistant-answer-delta", AnswerDeltaEvent { id, text: text.to_string() });
        })
        .await;
        let total_ms = started.elapsed().as_millis();
        // Nothing worth answering. A click on Responder agora still gets a word back.
        if (result.is_ok() && start.is_some()) || skipped {
            info!("Assistant answer {} ({}): no question to answer, skipped", id, source);
            if source != "manual" {
                return;
            }
            if let Some(event) = start.take() {
                let _ = app.emit("assistant-answer-start", event);
            }
            let text = "Não encontrei uma pergunta para responder.".to_string();
            let _ = app.emit("assistant-answer-delta", AnswerDeltaEvent { id, text });
        }
        if let Err(e) = &result {
            warn!("Assistant answer {} failed: {}", id, e);
            if let Some(event) = start.take() {
                let _ = app.emit("assistant-answer-start", event);
            }
        } else {
            info!(
                "Assistant answer {} ({}, {}): first token {:?}ms, total {}ms",
                id, source, api.model, first_token_ms, total_ms
            );
        }
        let _ = app.emit(
            "assistant-answer-done",
            AnswerDoneEvent { id, first_token_ms, total_ms, error: result.err() },
        );
    })
}

pub async fn run<R: Runtime>(
    app: AppHandle<R>,
    config: SessionConfig,
    mut audio_rx: UnboundedReceiver<(Vec<f32>, u32)>,
    mut command_rx: UnboundedReceiver<Command>,
) {
    let (jev_tx, mut jev_rx) = mpsc::unbounded_channel();
    let mut session = Session {
        app: app.clone(),
        config,
        http: reqwest::Client::new(),
        transcript: LiveTranscript::default(),
        jev_tx,
        jev_in_flight: false,
        pending_final: None,
        pending_interim: false,
        answered: None,
        answer_task: None,
    };
    if session.config.typesafe_key.is_none() {
        emit_status(&app, "waiting_audio", Some("Sem chave TypeSafe: só o Responder agora funciona".into()));
    } else {
        emit_status(&app, "waiting_audio", None);
    }

    'session: loop {
        // The socket needs the sample rate, which arrives with the first audio chunk
        let first = tokio::select! {
            chunk = audio_rx.recv() => match chunk {
                Some(chunk) => chunk,
                None => break 'session,
            },
            command = command_rx.recv() => match command {
                Some(Command::AnswerNow) => { session.answer_now(); continue 'session; }
                Some(Command::Stop) | None => break 'session,
            },
        };
        let (first_samples, sample_rate) = first;

        let url = deepgram_stream::listen_url(DEEPGRAM_MODEL, &session.config.language, sample_rate);
        let mut request = match url.into_client_request() {
            Ok(request) => request,
            Err(e) => {
                emit_status(&app, "error", Some(format!("URL inválida do Deepgram: {}", e)));
                break 'session;
            }
        };
        let auth = format!("Token {}", session.config.deepgram_key);
        match auth.parse() {
            Ok(value) => {
                request.headers_mut().insert("Authorization", value);
            }
            Err(_) => {
                emit_status(&app, "error", Some("Chave do Deepgram inválida".into()));
                break 'session;
            }
        }

        emit_status(&app, "connecting", None);
        let socket = match tokio_tungstenite::connect_async(request).await {
            Ok((socket, _)) => socket,
            Err(e) => {
                warn!("Assistant: Deepgram connection failed: {}", e);
                emit_status(&app, "error", Some(format!("Falha ao conectar no Deepgram: {}", e)));
                tokio::time::sleep(RECONNECT_DELAY).await;
                continue 'session;
            }
        };
        info!("Assistant: Deepgram live stream connected ({} Hz, {})", sample_rate, session.config.language);
        emit_status(&app, "listening", None);

        let (mut sink, mut stream) = socket.split();
        if sink.send(Message::Binary(deepgram_stream::to_linear16(&first_samples))).await.is_err() {
            continue 'session;
        }
        let mut keepalive = tokio::time::interval(KEEPALIVE_INTERVAL);
        let mut last_audio = Instant::now();

        loop {
            tokio::select! {
                chunk = audio_rx.recv() => {
                    let Some((samples, _)) = chunk else { break 'session };
                    last_audio = Instant::now();
                    if sink.send(Message::Binary(deepgram_stream::to_linear16(&samples))).await.is_err() {
                        warn!("Assistant: Deepgram socket closed while sending, reconnecting");
                        continue 'session;
                    }
                }
                message = stream.next() => match message {
                    Some(Ok(Message::Text(text))) => session.handle_event(deepgram_stream::parse_message(&text)),
                    Some(Ok(Message::Close(frame))) => {
                        warn!("Assistant: Deepgram closed the stream: {:?}", frame);
                        continue 'session;
                    }
                    Some(Ok(_)) => {}
                    Some(Err(e)) => {
                        warn!("Assistant: Deepgram stream error: {}", e);
                        continue 'session;
                    }
                    None => continue 'session,
                },
                jev = jev_rx.recv() => {
                    if let Some(jev) = jev {
                        session.handle_jev(jev);
                    }
                }
                _ = keepalive.tick() => {
                    if last_audio.elapsed() >= KEEPALIVE_INTERVAL {
                        let _ = sink.send(Message::Text(r#"{"type":"KeepAlive"}"#.into())).await;
                    }
                }
                command = command_rx.recv() => match command {
                    Some(Command::AnswerNow) => session.answer_now(),
                    Some(Command::Stop) | None => {
                        let _ = sink.send(Message::Text(r#"{"type":"CloseStream"}"#.into())).await;
                        break 'session;
                    }
                },
            }
        }
    }

    info!("Assistant: session ended");
    emit_status(&app, "off", None);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn check(is_question: f32, answerable_now: f32) -> QuestionCheck {
        QuestionCheck { is_question, answerable_now }
    }

    #[test]
    fn answers_partial_question_only_when_clear() {
        assert!(should_answer(&check(0.91, 0.75), false));
        assert!(!should_answer(&check(0.91, 0.57), false));
        assert!(!should_answer(&check(0.6, 0.9), false));
    }

    #[test]
    fn finished_question_ignores_readiness() {
        assert!(should_answer(&check(0.75, 0.1), true));
        assert!(!should_answer(&check(0.5, 0.9), true));
    }

    #[test]
    fn reanswers_only_when_question_grew() {
        assert!(!needs_reanswer("você sabe por que o índice", "você sabe por que o índice caiu?"));
        assert!(needs_reanswer(
            "você sabe por que o índice",
            "você sabe por que o índice da tabela de pedidos deixou lento?"
        ));
    }

    #[test]
    fn live_transcript_joins_finals_and_interim() {
        let mut transcript = LiveTranscript::default();
        transcript.push_final("Bernardo,");
        transcript.set_interim("você sabe".into());
        assert_eq!(transcript.current(), "Bernardo, você sabe");

        transcript.push_final("você sabe por quê?");
        assert_eq!(transcript.current(), "Bernardo, você sabe por quê?");

        assert_eq!(transcript.finish(), Some((0, "Bernardo, você sabe por quê?".into())));
        assert_eq!(transcript.current(), "");
        assert_eq!(transcript.context(), "Bernardo, você sabe por quê?");
        assert_eq!(transcript.finish(), None);
    }
}
