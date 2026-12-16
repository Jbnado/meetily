// audio/speaker_turns.rs
//
// Turns a diarized transcript (who said what, utterance by utterance) into the
// segments the app stores: one per stretch of speech by the same person, each
// labelled "me" or "speaker_N".

use std::collections::HashMap;

/// Label of the person recording (their microphone)
pub const SPEAKER_ME: &str = "me";

/// Pauses up to this long do not end someone's turn
const MAX_PAUSE_IN_TURN_S: f64 = 2.0;
/// A turn longer than this is cut at the next pause, to keep segments readable
const MAX_TURN_S: f64 = 30.0;

/// Where a segment of the transcript being replaced sat in the recording, and who spoke it
pub type LabelledSpan = (f64, f64, String); // (start_s, end_s, speaker)

/// One utterance as the diarizer returned it; `speaker` is its number for that voice
#[derive(Debug, Clone, PartialEq)]
pub struct Utterance {
    pub start_s: f64,
    pub end_s: f64,
    pub speaker: u32,
    pub text: String,
}

/// Join consecutive utterances of the same voice into turns
pub fn merge_into_turns(utterances: &[Utterance]) -> Vec<Utterance> {
    let mut turns: Vec<Utterance> = Vec::new();

    for utterance in utterances {
        if utterance.text.trim().is_empty() {
            continue;
        }

        match turns.last_mut() {
            Some(turn)
                if turn.speaker == utterance.speaker
                    && utterance.start_s - turn.end_s <= MAX_PAUSE_IN_TURN_S
                    && utterance.end_s - turn.start_s <= MAX_TURN_S =>
            {
                turn.end_s = utterance.end_s;
                turn.text.push(' ');
                turn.text.push_str(utterance.text.trim());
            }
            _ => turns.push(Utterance {
                text: utterance.text.trim().to_string(),
                ..utterance.clone()
            }),
        }
    }

    turns
}

fn overlap_s(utterance: &Utterance, span: &LabelledSpan) -> f64 {
    (utterance.end_s.min(span.1) - utterance.start_s.max(span.0)).max(0.0)
}

/// Name each diarized voice: "me" for the one that matches the microphone in the
/// transcript being replaced, "speaker_1", "speaker_2"... for the rest, in order of appearance
pub fn name_speakers(utterances: &[Utterance], previous: &[LabelledSpan]) -> HashMap<u32, String> {
    // Voices in order of appearance, with the time each overlapped microphone / other segments
    let mut voices: Vec<(u32, f64, f64)> = Vec::new(); // (voice, on_microphone_s, elsewhere_s)
    for utterance in utterances {
        let index = match voices.iter().position(|(voice, _, _)| *voice == utterance.speaker) {
            Some(index) => index,
            None => {
                voices.push((utterance.speaker, 0.0, 0.0));
                voices.len() - 1
            }
        };
        for span in previous {
            let shared_s = overlap_s(utterance, span);
            if span.2 == SPEAKER_ME {
                voices[index].1 += shared_s;
            } else {
                voices[index].2 += shared_s;
            }
        }
    }

    let me = voices
        .iter()
        .filter(|(_, on_microphone_s, elsewhere_s)| on_microphone_s > elsewhere_s)
        .max_by(|a, b| a.1.total_cmp(&b.1))
        .map(|(voice, _, _)| *voice);

    let mut names = HashMap::new();
    let mut next_number = 1;
    for (voice, _, _) in &voices {
        if Some(*voice) == me {
            names.insert(*voice, SPEAKER_ME.to_string());
        } else {
            names.insert(*voice, format!("speaker_{}", next_number));
            next_number += 1;
        }
    }
    names
}

#[cfg(test)]
mod tests {
    use super::*;

    fn said(start_s: f64, end_s: f64, speaker: u32, text: &str) -> Utterance {
        Utterance { start_s, end_s, speaker, text: text.to_string() }
    }

    fn span(start_s: f64, end_s: f64, speaker: &str) -> LabelledSpan {
        (start_s, end_s, speaker.to_string())
    }

    #[test]
    fn utterances_of_one_voice_become_one_turn() {
        let turns = merge_into_turns(&[said(0.0, 2.0, 0, "Bom dia."), said(2.5, 5.0, 0, "Tudo bem?")]);
        assert_eq!(turns, vec![said(0.0, 5.0, 0, "Bom dia. Tudo bem?")]);
    }

    #[test]
    fn a_change_of_voice_starts_a_new_turn() {
        let turns = merge_into_turns(&[said(0.0, 2.0, 0, "Bom dia."), said(2.1, 3.0, 1, "Oi.")]);
        assert_eq!(turns, vec![said(0.0, 2.0, 0, "Bom dia."), said(2.1, 3.0, 1, "Oi.")]);
    }

    #[test]
    fn a_long_pause_starts_a_new_turn() {
        let turns = merge_into_turns(&[said(0.0, 2.0, 0, "Bom dia."), said(9.0, 10.0, 0, "Voltei.")]);
        assert_eq!(turns.len(), 2);
    }

    #[test]
    fn a_turn_does_not_grow_past_the_maximum_length() {
        let turns = merge_into_turns(&[
            said(0.0, 20.0, 0, "Primeira parte."),
            said(20.5, 40.0, 0, "Segunda parte."),
        ]);
        assert_eq!(turns.len(), 2);
    }

    #[test]
    fn the_voice_heard_on_the_microphone_is_me() {
        let utterances = [said(0.0, 4.0, 0, "a"), said(5.0, 9.0, 1, "b")];
        let previous = [span(0.0, 4.0, "others"), span(5.0, 9.0, "me")];
        let names = name_speakers(&utterances, &previous);
        assert_eq!(names[&1], "me");
        assert_eq!(names[&0], "speaker_1");
    }

    #[test]
    fn other_voices_are_numbered_in_order_of_appearance() {
        let utterances = [said(0.0, 4.0, 2, "a"), said(5.0, 9.0, 0, "b"), said(10.0, 12.0, 2, "c")];
        let names = name_speakers(&utterances, &[]);
        assert_eq!(names[&2], "speaker_1");
        assert_eq!(names[&0], "speaker_2");
    }

    #[test]
    fn only_one_voice_is_me() {
        // Both voices overlap microphone segments; the one with more microphone time wins
        let utterances = [said(0.0, 10.0, 0, "a"), said(10.0, 13.0, 1, "b")];
        let previous = [span(0.0, 10.0, "me"), span(10.0, 13.0, "me")];
        let names = name_speakers(&utterances, &previous);
        assert_eq!(names[&0], "me");
        assert_eq!(names[&1], "speaker_1");
    }

    #[test]
    fn a_voice_mostly_heard_on_system_audio_is_not_me() {
        let utterances = [said(0.0, 10.0, 0, "a")];
        let previous = [span(0.0, 2.0, "me"), span(2.0, 10.0, "others")];
        assert_eq!(name_speakers(&utterances, &previous)[&0], "speaker_1");
    }
}
