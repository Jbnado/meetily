//! Record-only mode: nothing is transcribed while the meeting runs. The recording is
//! sent to Deepgram in one request once it stops, which also tells the voices apart.
//!
//! Without a live transcript there is no record of when the microphone was the one
//! talking, which is what names the user's own voice afterwards. So the spans the live
//! path would have transcribed are kept here and saved next to the recording.

use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;

use anyhow::Result;

use super::speaker_turns::LabelledSpan;

const SPANS_FILE: &str = "speaker_spans.json";

static ENABLED: AtomicBool = AtomicBool::new(false);
static SPANS: SpeakerSpanLog = SpeakerSpanLog::new();

pub fn is_enabled() -> bool {
    ENABLED.load(Ordering::SeqCst)
}

/// The mode belongs to Deepgram: a local engine keeps transcribing live even when the
/// switch was left on, because nothing would send its recording anywhere afterwards.
pub fn skips_live_transcription(enabled: bool, provider_name: &str) -> bool {
    enabled && provider_name == "Deepgram"
}

#[tauri::command]
pub async fn set_record_only_mode(enabled: bool) -> Result<(), String> {
    ENABLED.store(enabled, Ordering::SeqCst);
    log::info!("Record-only mode set to {}", enabled);
    Ok(())
}

/// The spans of the recording in progress
pub fn spans() -> &'static SpeakerSpanLog {
    &SPANS
}

/// Who was talking when, for one recording
pub struct SpeakerSpanLog {
    spans: Mutex<Vec<LabelledSpan>>,
}

impl SpeakerSpanLog {
    pub const fn new() -> Self {
        Self { spans: Mutex::new(Vec::new()) }
    }

    /// Forget the previous recording
    pub fn reset(&self) {
        self.lock().clear();
    }

    pub fn note(&self, start_s: f64, end_s: f64, speaker: &str) {
        self.lock().push((start_s, end_s, speaker.to_string()));
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Vec<LabelledSpan>> {
        self.spans.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// Save the spans next to the recording. Writes nothing when there are none.
    pub fn save(&self, meeting_folder: &Path) -> Result<()> {
        let spans = self.lock().clone();
        if spans.is_empty() {
            return Ok(());
        }
        std::fs::write(meeting_folder.join(SPANS_FILE), serde_json::to_vec(&spans)?)?;
        Ok(())
    }
}

/// The spans saved with a recording; empty when it has none
pub fn read_spans(meeting_folder: &Path) -> Vec<LabelledSpan> {
    let Ok(saved) = std::fs::read(meeting_folder.join(SPANS_FILE)) else {
        return Vec::new();
    };
    serde_json::from_slice(&saved).unwrap_or_else(|e| {
        log::warn!("Could not read {}: {}", SPANS_FILE, e);
        Vec::new()
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn meeting_folder(name: &str) -> std::path::PathBuf {
        let folder = std::env::temp_dir().join(format!("meetily-record-only-{}-{}", name, std::process::id()));
        let _ = std::fs::remove_dir_all(&folder);
        std::fs::create_dir_all(&folder).unwrap();
        folder
    }

    #[test]
    fn only_deepgram_stops_transcribing_live_in_record_only_mode() {
        assert!(skips_live_transcription(true, "Deepgram"));
        assert!(!skips_live_transcription(true, "Parakeet (direct)"));
        assert!(!skips_live_transcription(true, "Whisper (direct)"));
        assert!(!skips_live_transcription(false, "Deepgram"));
    }

    #[test]
    fn spans_saved_with_a_recording_are_read_back() {
        let folder = meeting_folder("roundtrip");
        let log = SpeakerSpanLog::new();
        log.note(0.0, 4.5, "me");
        log.note(5.0, 9.0, "others");

        log.save(&folder).unwrap();

        assert_eq!(
            read_spans(&folder),
            vec![(0.0, 4.5, "me".to_string()), (5.0, 9.0, "others".to_string())]
        );
        let _ = std::fs::remove_dir_all(&folder);
    }

    #[test]
    fn a_recording_without_saved_spans_has_none() {
        let folder = meeting_folder("missing");

        assert!(read_spans(&folder).is_empty());
        let _ = std::fs::remove_dir_all(&folder);
    }

    #[test]
    fn a_recording_with_no_speech_leaves_no_spans_file() {
        let folder = meeting_folder("empty");

        SpeakerSpanLog::new().save(&folder).unwrap();

        assert!(!folder.join(SPANS_FILE).exists());
        let _ = std::fs::remove_dir_all(&folder);
    }

    #[test]
    fn a_new_recording_starts_without_the_spans_of_the_previous_one() {
        let folder = meeting_folder("reset");
        let log = SpeakerSpanLog::new();
        log.note(0.0, 4.5, "me");

        log.reset();
        log.note(1.0, 2.0, "others");
        log.save(&folder).unwrap();

        assert_eq!(read_spans(&folder), vec![(1.0, 2.0, "others".to_string())]);
        let _ = std::fs::remove_dir_all(&folder);
    }
}
