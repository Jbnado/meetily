// assistant/mod.rs
//
// Live meeting assistant. Off by default and enabled explicitly per recording: while on,
// the mixed meeting audio is streamed to Deepgram, TypeSafe Jev flags questions in the
// partial transcript, and Claude streams a short answer.

pub mod claude;
pub mod deepgram_stream;
pub mod jev;
pub mod session;

use crate::audio::transcription::deepgram_provider::deepgram_language;
use crate::database::repositories::setting::SettingsRepository;
use crate::state::AppState;
use log::{info, warn};
use session::{Command, SessionConfig};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;
use tauri::{AppHandle, Manager, Runtime};
use tokio::sync::mpsc::{self, UnboundedSender};

const CONFIG_FILE: &str = "assistant.json";

static ACTIVE: AtomicBool = AtomicBool::new(false);
static AUDIO_TAP: Mutex<Option<UnboundedSender<(Vec<f32>, u32)>>> = Mutex::new(None);
static COMMANDS: Mutex<Option<UnboundedSender<Command>>> = Mutex::new(None);

/// Called by the audio pipeline for every mixed window. A no-op unless the assistant is on.
pub fn push_audio(samples: &[f32], sample_rate: u32) {
    if !ACTIVE.load(Ordering::Relaxed) {
        return;
    }
    if let Ok(tap) = AUDIO_TAP.lock() {
        if let Some(tx) = tap.as_ref() {
            let _ = tx.send((samples.to_vec(), sample_rate));
        }
    }
}

#[derive(Default, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "camelCase")]
struct AssistantFileConfig {
    /// TypeSafe key for Jev, which flags questions in the live transcript
    typesafe_api_key: Option<String>,
    /// Anthropic key for live answers; falls back to the Claude summary key when unset
    anthropic_api_key: Option<String>,
    /// Claude model for live answers (see `claude::ANSWER_MODELS`)
    answer_model: Option<String>,
}

fn save_file_config<R: Runtime>(app: &AppHandle<R>, config: &AssistantFileConfig) -> Result<(), String> {
    let json = serde_json::to_string_pretty(config).map_err(|e| e.to_string())?;
    std::fs::write(config_path(app)?, json).map_err(|e| format!("Failed to save assistant config: {}", e))
}

fn config_path<R: Runtime>(app: &AppHandle<R>) -> Result<PathBuf, String> {
    app.path()
        .app_data_dir()
        .map(|dir| dir.join(CONFIG_FILE))
        .map_err(|e| format!("Failed to resolve app data dir: {}", e))
}

fn load_file_config<R: Runtime>(app: &AppHandle<R>) -> AssistantFileConfig {
    config_path(app)
        .ok()
        .and_then(|path| std::fs::read_to_string(path).ok())
        .and_then(|json| serde_json::from_str(&json).ok())
        .unwrap_or_default()
}

fn non_empty(value: Option<String>) -> Option<String> {
    value.map(|v| v.trim().to_string()).filter(|v| !v.is_empty())
}

/// Summary's Anthropic key: the Claude provider key, or the Custom OpenAI key when it points at Anthropic
async fn summary_anthropic_key(state: &AppState) -> Option<String> {
    let pool = state.db_manager.pool();
    if let Some(key) = non_empty(SettingsRepository::get_api_key(pool, "claude").await.ok().flatten()) {
        return Some(key);
    }
    match SettingsRepository::get_custom_openai_config(pool).await {
        Ok(Some(config)) if config.endpoint.contains("anthropic.com") => non_empty(config.api_key),
        _ => None,
    }
}

fn answer_model(config: &AssistantFileConfig) -> String {
    config
        .answer_model
        .clone()
        .filter(|m| claude::ANSWER_MODELS.contains(&m.as_str()))
        .unwrap_or_else(|| claude::DEFAULT_ANSWER_MODEL.to_string())
}

/// Live answer API: the assistant's own key, else the summary's Anthropic key
async fn answer_api<R: Runtime>(app: &AppHandle<R>, state: &AppState) -> Result<claude::AnswerApi, String> {
    let config = load_file_config(app);
    let api_key = match non_empty(config.anthropic_api_key.clone()) {
        Some(key) => key,
        None => summary_anthropic_key(state)
            .await
            .ok_or("Configure a chave do Claude em Configurações > Assistente")?,
    };
    Ok(claude::AnswerApi { api_key, model: answer_model(&config) })
}

#[derive(serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub struct AssistantConfigStatus {
    has_typesafe_key: bool,
    has_deepgram_key: bool,
    /// The assistant has its own Anthropic key
    has_anthropic_key: bool,
    /// No own key needed: the summary's Anthropic key can be used instead
    has_summary_anthropic_key: bool,
    answer_model: String,
    answer_models: Vec<String>,
    running: bool,
}

#[tauri::command]
pub async fn assistant_get_config<R: Runtime>(
    app: AppHandle<R>,
    state: tauri::State<'_, AppState>,
) -> Result<AssistantConfigStatus, String> {
    let deepgram = SettingsRepository::get_transcript_api_key(state.db_manager.pool(), "deepgram")
        .await
        .ok()
        .flatten();
    let config = load_file_config(&app);
    Ok(AssistantConfigStatus {
        has_typesafe_key: non_empty(config.typesafe_api_key.clone()).is_some(),
        has_deepgram_key: non_empty(deepgram).is_some(),
        has_anthropic_key: non_empty(config.anthropic_api_key.clone()).is_some(),
        has_summary_anthropic_key: summary_anthropic_key(&state).await.is_some(),
        answer_model: answer_model(&config),
        answer_models: claude::ANSWER_MODELS.iter().map(|m| m.to_string()).collect(),
        running: ACTIVE.load(Ordering::Relaxed),
    })
}

/// Update assistant settings. Omitted fields are kept; an empty key removes it.
#[tauri::command]
pub async fn assistant_save_config<R: Runtime>(
    app: AppHandle<R>,
    typesafe_api_key: Option<String>,
    anthropic_api_key: Option<String>,
    answer_model: Option<String>,
) -> Result<(), String> {
    let mut config = load_file_config(&app);
    if let Some(key) = typesafe_api_key {
        config.typesafe_api_key = non_empty(Some(key));
    }
    if let Some(key) = anthropic_api_key {
        config.anthropic_api_key = non_empty(Some(key));
    }
    if let Some(model) = answer_model {
        if !claude::ANSWER_MODELS.contains(&model.as_str()) {
            return Err(format!("Modelo não suportado: {}", model));
        }
        config.answer_model = Some(model);
    }
    save_file_config(&app, &config)
}

#[tauri::command]
pub async fn assistant_start<R: Runtime>(
    app: AppHandle<R>,
    state: tauri::State<'_, AppState>,
) -> Result<(), String> {
    if ACTIVE.load(Ordering::Relaxed) {
        return Ok(());
    }
    let deepgram_key = non_empty(
        SettingsRepository::get_transcript_api_key(state.db_manager.pool(), "deepgram")
            .await
            .map_err(|e| e.to_string())?,
    )
    .ok_or("Configure a chave do Deepgram em Configurações > Transcription")?;
    let answer = answer_api(&app, &state).await?;
    let typesafe_key = non_empty(load_file_config(&app).typesafe_api_key);
    let language = deepgram_language(crate::get_language_preference_internal().as_deref());

    let (audio_tx, audio_rx) = mpsc::unbounded_channel();
    let (command_tx, command_rx) = mpsc::unbounded_channel();
    *AUDIO_TAP.lock().map_err(|e| e.to_string())? = Some(audio_tx);
    *COMMANDS.lock().map_err(|e| e.to_string())? = Some(command_tx);
    ACTIVE.store(true, Ordering::Relaxed);

    info!(
        "Assistant: starting (language={}, jev={}, model={})",
        language,
        typesafe_key.is_some(),
        answer.model
    );
    let config = SessionConfig { deepgram_key, answer, typesafe_key, language };
    tauri::async_runtime::spawn(async move {
        session::run(app, config, audio_rx, command_rx).await;
        ACTIVE.store(false, Ordering::Relaxed);
        if let Ok(mut tap) = AUDIO_TAP.lock() {
            *tap = None;
        }
        if let Ok(mut commands) = COMMANDS.lock() {
            *commands = None;
        }
    });
    Ok(())
}

#[tauri::command]
pub async fn assistant_stop() -> Result<(), String> {
    ACTIVE.store(false, Ordering::Relaxed);
    if let Ok(mut tap) = AUDIO_TAP.lock() {
        *tap = None;
    }
    if let Some(commands) = COMMANDS.lock().map_err(|e| e.to_string())?.take() {
        let _ = commands.send(Command::Stop);
    }
    Ok(())
}

/// Answer the latest question now. Uses the live session when the assistant is on;
/// otherwise answers from the transcript text the frontend already has.
#[tauri::command]
pub async fn assistant_answer_now<R: Runtime>(
    app: AppHandle<R>,
    state: tauri::State<'_, AppState>,
    context: Option<String>,
) -> Result<(), String> {
    if let Some(commands) = COMMANDS.lock().map_err(|e| e.to_string())?.as_ref() {
        if commands.send(Command::AnswerNow).is_ok() {
            return Ok(());
        }
    }

    let context = non_empty(context).ok_or("Ainda não há transcrição para responder")?;
    let answer = answer_api(&app, &state).await?;
    let question = context.lines().last().unwrap_or_default().to_string();
    let id = next_answer_id();
    session::spawn_answer(
        app,
        reqwest::Client::new(),
        answer,
        id,
        question,
        claude::user_prompt(&context, None),
        "manual",
        false,
        None,
    );
    if !ACTIVE.load(Ordering::Relaxed) {
        warn!("Assistant: answering from the saved transcript (assistant is off)");
    }
    Ok(())
}

/// Answer ids unique across sessions and manual answers, so the panel never mixes them up
pub fn next_answer_id() -> u64 {
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    NEXT.fetch_add(1, Ordering::Relaxed)
}
