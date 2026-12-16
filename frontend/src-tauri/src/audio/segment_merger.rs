// audio/segment_merger.rs
//
// Joins the short speech bursts the live VAD produces into longer clips before
// they are transcribed.
//
// The live VAD closes a segment at every 500ms pause, so conversational speech
// reaches the ASR engine as 1-3s clips. A clip that short carries no sentence
// context and comes back with invented words and mangled names; the same speech
// sent as one 8-15s clip transcribes cleanly. The price is latency: a burst is
// held back until enough speech has piled up or the speaker has gone quiet.

use super::recording_state::DeviceType;
use super::vad::SpeechSegment;

const SAMPLE_RATE_HZ: f64 = 16000.0;

/// A merged clip is sent as soon as it is at least this long
pub const MERGE_TARGET_MS: f64 = 8000.0;
/// Bursts are not joined when the result would be longer than this
pub const MERGE_MAX_MS: f64 = 15000.0;
/// Longest pause bridged between two bursts
pub const MERGE_MAX_GAP_MS: f64 = 1500.0;
/// Silence after which a held clip is sent on its own. Longer than the gap, since
/// the VAD reports the start of speech a moment after it begins.
pub const MERGE_QUIET_RELEASE_MS: f64 = MERGE_MAX_GAP_MS + 500.0;

/// A speech clip and who mostly spoke in it
pub type LabelledSegment = (SpeechSegment, DeviceType);

/// Holds back short speech segments and joins neighbours from the same speaker
#[derive(Default)]
pub struct SegmentMerger {
    pending: Option<LabelledSegment>,
}

impl SegmentMerger {
    pub fn new() -> Self {
        Self::default()
    }

    /// Add a VAD segment; returns the clips that are now ready to transcribe
    pub fn push(&mut self, segment: SpeechSegment, speaker: DeviceType) -> Vec<LabelledSegment> {
        let mut ready = Vec::new();

        let held = match self.pending.take() {
            Some((held, held_speaker)) => {
                let gap_ms = segment.start_timestamp_ms - held.end_timestamp_ms;
                let joined_ms = segment.end_timestamp_ms - held.start_timestamp_ms;
                if held_speaker == speaker && gap_ms <= MERGE_MAX_GAP_MS && joined_ms <= MERGE_MAX_MS {
                    join(held, segment)
                } else {
                    ready.push((held, held_speaker));
                    segment
                }
            }
            None => segment,
        };

        if held.end_timestamp_ms - held.start_timestamp_ms >= MERGE_TARGET_MS {
            ready.push((held, speaker));
        } else {
            self.pending = Some((held, speaker));
        }
        ready
    }

    /// The held clip, once nothing more can join it at `now_ms`.
    ///
    /// `speech_since_ms` is when the speech still being spoken began, if any. The
    /// VAD only hands a segment over when it ends, so a burst in progress that
    /// started close enough keeps the clip waiting for it.
    pub fn take_stale(&mut self, now_ms: f64, speech_since_ms: Option<f64>) -> Option<LabelledSegment> {
        let held_end_ms = self.pending.as_ref()?.0.end_timestamp_ms;
        let stale = match speech_since_ms {
            Some(since_ms) => since_ms - held_end_ms > MERGE_MAX_GAP_MS,
            None => now_ms - held_end_ms > MERGE_QUIET_RELEASE_MS,
        };
        if stale {
            self.pending.take()
        } else {
            None
        }
    }

    /// The held clip, at the end of the recording
    pub fn flush(&mut self) -> Option<LabelledSegment> {
        self.pending.take()
    }
}

/// One clip covering both segments, with the pause between them as silence
fn join(mut first: SpeechSegment, second: SpeechSegment) -> SpeechSegment {
    let gap_ms = (second.start_timestamp_ms - first.end_timestamp_ms).max(0.0);
    let gap_samples = (gap_ms * SAMPLE_RATE_HZ / 1000.0).round() as usize;
    first.samples.resize(first.samples.len() + gap_samples, 0.0);
    first.samples.extend_from_slice(&second.samples);
    first.end_timestamp_ms = second.end_timestamp_ms;
    first.confidence = first.confidence.min(second.confidence);
    first
}

#[cfg(test)]
mod tests {
    use super::*;

    fn segment(start_ms: f64, end_ms: f64) -> SpeechSegment {
        let samples = ((end_ms - start_ms) * SAMPLE_RATE_HZ / 1000.0) as usize;
        SpeechSegment {
            samples: vec![0.5; samples],
            start_timestamp_ms: start_ms,
            end_timestamp_ms: end_ms,
            confidence: 0.9,
        }
    }

    fn mic() -> DeviceType {
        DeviceType::Microphone
    }

    #[test]
    fn short_segment_is_held_back() {
        let mut merger = SegmentMerger::new();
        assert!(merger.push(segment(0.0, 1200.0), mic()).is_empty());
    }

    #[test]
    fn nearby_segments_from_one_speaker_become_one_clip() {
        let mut merger = SegmentMerger::new();
        merger.push(segment(0.0, 1200.0), mic());
        merger.push(segment(1800.0, 3000.0), mic());

        let (clip, speaker) = merger.flush().expect("held clip");
        assert_eq!(speaker, mic());
        assert_eq!(clip.start_timestamp_ms, 0.0);
        assert_eq!(clip.end_timestamp_ms, 3000.0);
        // The pause stays in the audio, so the clip is as long as the time it covers
        assert_eq!(clip.samples.len(), 48000);
        assert!(merger.flush().is_none());
    }

    #[test]
    fn pause_between_joined_segments_is_silence() {
        let mut merger = SegmentMerger::new();
        merger.push(segment(0.0, 1000.0), mic());
        merger.push(segment(1500.0, 2500.0), mic());

        let (clip, _) = merger.flush().expect("held clip");
        assert!(clip.samples[16000..24000].iter().all(|&s| s == 0.0));
        assert_eq!(clip.samples[15999], 0.5);
        assert_eq!(clip.samples[24000], 0.5);
    }

    #[test]
    fn clip_is_sent_once_it_reaches_the_target_length() {
        let mut merger = SegmentMerger::new();
        assert!(merger.push(segment(0.0, 4000.0), mic()).is_empty());

        let ready = merger.push(segment(4500.0, 8500.0), mic());
        assert_eq!(ready.len(), 1);
        assert_eq!(ready[0].0.start_timestamp_ms, 0.0);
        assert_eq!(ready[0].0.end_timestamp_ms, 8500.0);
        assert!(merger.flush().is_none());
    }

    #[test]
    fn long_segment_passes_straight_through() {
        let mut merger = SegmentMerger::new();
        let ready = merger.push(segment(0.0, 9000.0), mic());
        assert_eq!(ready.len(), 1);
        assert_eq!(ready[0].0.samples.len(), 144000);
        assert!(merger.flush().is_none());
    }

    #[test]
    fn speaker_change_sends_the_held_clip_separately() {
        let mut merger = SegmentMerger::new();
        merger.push(segment(0.0, 1200.0), mic());

        let ready = merger.push(segment(1500.0, 2500.0), DeviceType::System);
        assert_eq!(ready.len(), 1);
        assert_eq!(ready[0].1, mic());
        assert_eq!(ready[0].0.end_timestamp_ms, 1200.0);

        let (held, speaker) = merger.flush().expect("held clip");
        assert_eq!(speaker, DeviceType::System);
        assert_eq!(held.start_timestamp_ms, 1500.0);
    }

    #[test]
    fn long_pause_is_not_bridged() {
        let mut merger = SegmentMerger::new();
        merger.push(segment(0.0, 1200.0), mic());

        let ready = merger.push(segment(1200.0 + MERGE_MAX_GAP_MS + 1.0, 4000.0), mic());
        assert_eq!(ready.len(), 1);
        assert_eq!(ready[0].0.end_timestamp_ms, 1200.0);
    }

    #[test]
    fn segments_are_not_joined_past_the_maximum_length() {
        let mut merger = SegmentMerger::new();
        merger.push(segment(0.0, 7000.0), mic());

        // 7s held + 9s new would be 16.5s; both go out on their own
        let ready = merger.push(segment(7500.0, 16500.0), mic());
        assert_eq!(ready.len(), 2);
        assert_eq!(ready[0].0.end_timestamp_ms, 7000.0);
        assert_eq!(ready[1].0.start_timestamp_ms, 7500.0);
        assert!(merger.flush().is_none());
    }

    #[test]
    fn held_clip_is_released_after_the_speaker_goes_quiet() {
        let mut merger = SegmentMerger::new();
        merger.push(segment(0.0, 1200.0), mic());

        assert!(merger.take_stale(1200.0 + MERGE_QUIET_RELEASE_MS, None).is_none());
        let (clip, _) = merger.take_stale(1200.0 + MERGE_QUIET_RELEASE_MS + 1.0, None).expect("stale clip");
        assert_eq!(clip.end_timestamp_ms, 1200.0);
        assert!(merger.take_stale(60_000.0, None).is_none());
    }

    #[test]
    fn held_clip_waits_for_a_burst_that_is_still_being_spoken() {
        // The VAD only hands over a segment once it ends, long after the held clip
        // would have gone stale; the speech in progress is what keeps it waiting.
        let mut merger = SegmentMerger::new();
        merger.push(segment(0.0, 1200.0), mic());

        assert!(merger.take_stale(5000.0, Some(1700.0)).is_none());
        merger.push(segment(1700.0, 5200.0), mic());

        let (clip, _) = merger.flush().expect("held clip");
        assert_eq!(clip.start_timestamp_ms, 0.0);
        assert_eq!(clip.end_timestamp_ms, 5200.0);
    }

    #[test]
    fn held_clip_is_released_when_the_next_burst_started_too_late_to_join() {
        let mut merger = SegmentMerger::new();
        merger.push(segment(0.0, 1200.0), mic());

        let started = 1200.0 + MERGE_MAX_GAP_MS + 1.0;
        let (clip, _) = merger.take_stale(started + 300.0, Some(started)).expect("stale clip");
        assert_eq!(clip.end_timestamp_ms, 1200.0);
    }

    #[test]
    fn flush_on_empty_merger_returns_nothing() {
        assert!(SegmentMerger::new().flush().is_none());
    }
}
