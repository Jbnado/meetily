import type { TranscriptSpeaker } from '@/types';

// A voice told apart after the meeting: 'speaker_1', 'speaker_2'...
const NUMBERED_SPEAKER = /^speaker_(\d+)$/;

// Display label for who spoke a segment ('me' = microphone, 'others' = system audio)
export function speakerLabel(speaker?: TranscriptSpeaker | null): string | null {
  if (speaker === 'me') return 'Você';
  if (speaker === 'others') return 'Outros';
  const numbered = speaker?.match(NUMBERED_SPEAKER);
  return numbered ? `Falante ${numbered[1]}` : null;
}

// "Você: " / "Outros: " prefix for plain-text transcripts (copy, summary); empty when unknown
export function speakerPrefix(speaker?: TranscriptSpeaker | null): string {
  const label = speakerLabel(speaker);
  return label ? `${label}: ` : '';
}

// Normalize untyped speaker values (event payloads, IndexedDB, DB rows)
export function toSpeaker(value: unknown): TranscriptSpeaker | null {
  if (value === 'me' || value === 'others') return value;
  return typeof value === 'string' && NUMBERED_SPEAKER.test(value) ? (value as TranscriptSpeaker) : null;
}
