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
    typesafe_api_key: Option<String>,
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

/// Anthropic key: the Claude summary key, or the Custom OpenAI key when it points at Anthropic
async fn anthropic_key(state: &AppState) -> Option<String> {
    let pool = state.db_manager.pool();
    if let Some(key) = non_empty(SettingsRepository::get_api_key(pool, "claude").await.ok().flatten()) {
        return Some(key);
    }
    match SettingsRepository::get_custom_openai_config(pool).await {
        Ok(Some(config)) if config.endpoint.contains("anthropic.com") => non_empty(config.api_key),
        _ => None,
    }
}

#[derive(serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub struct AssistantConfigStatus {
    has_typesafe_key: bool,
    has_deepgram_key: bool,
    has_anthropic_key: bool,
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
    Ok(AssistantConfigStatus {
        has_typesafe_key: non_empty(load_file_config(&app).typesafe_api_key).is_some(),
        has_deepgram_key: non_empty(deepgram).is_some(),
        has_anthropic_key: anthropic_key(&state).await.is_some(),
        running: ACTIVE.load(Ordering::Relaxed),
    })
}

#[tauri::command]
pub async fn assistant_save_typesafe_key<R: Runtime>(app: AppHandle<R>, api_key: String) -> Result<(), String> {
    let path = config_path(&app)?;
    let mut config = load_file_config(&app);
    config.typesafe_api_key = non_empty(Some(api_key));
    let json = serde_json::to_string_pretty(&config).map_err(|e| e.to_string())?;
    std::fs::write(path, json).map_err(|e| format!("Failed to save assistant config: {}", e))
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
    .ok_or("Configure a chave do Deepgram em Transcript Settings")?;
    let anthropic_key = anthropic_key(&state)
        .await
        .ok_or("Configure uma chave do Claude (Anthropic) nas configurações de resumo")?;
    let typesafe_key = non_empty(load_file_config(&app).typesafe_api_key);
    let language = deepgram_language(crate::get_language_preference_internal().as_deref());

    let (audio_tx, audio_rx) = mpsc::unbounded_channel();
    let (command_tx, command_rx) = mpsc::unbounded_channel();
    *AUDIO_TAP.lock().map_err(|e| e.to_string())? = Some(audio_tx);
    *COMMANDS.lock().map_err(|e| e.to_string())? = Some(command_tx);
    ACTIVE.store(true, Ordering::Relaxed);

    info!("Assistant: starting (language={}, jev={})", language, typesafe_key.is_some());
    let config = SessionConfig { deepgram_key, anthropic_key, typesafe_key, language };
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
    let anthropic_key = anthropic_key(&state)
        .await
        .ok_or("Configure uma chave do Claude (Anthropic) nas configurações de resumo")?;
    let question = context.lines().last().unwrap_or_default().to_string();
    let id = next_answer_id();
    session::spawn_answer(
        app,
        reqwest::Client::new(),
        anthropic_key,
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
