import type { TranscriptSpeaker } from '@/types';

// Display label for who spoke a segment ('me' = microphone, 'others' = system audio)
export function speakerLabel(speaker?: TranscriptSpeaker | null): string | null {
  if (speaker === 'me') return 'Você';
  if (speaker === 'others') return 'Outros';
  return null;
}

// "Você: " / "Outros: " prefix for plain-text transcripts (copy, summary); empty when unknown
export function speakerPrefix(speaker?: TranscriptSpeaker | null): string {
  const label = speakerLabel(speaker);
  return label ? `${label}: ` : '';
}

// Normalize untyped speaker values (event payloads, IndexedDB, DB rows)
export function toSpeaker(value: unknown): TranscriptSpeaker | null {
  return value === 'me' || value === 'others' ? value : null;
}
