import { invoke } from '@tauri-apps/api/core';
import { listen, UnlistenFn } from '@tauri-apps/api/event';
import { toast } from 'sonner';
import { configService } from '@/services/configService';

/**
 * Record-only mode: nothing is transcribed while the meeting runs. When the recording
 * stops, the whole file goes to Deepgram in one request, which also tells the voices apart.
 */

const STORAGE_KEY = 'recordOnlyMode';
const DEFAULT_MODEL = 'nova-3';

export const RETRANSCRIPTION_COMPLETE_EVENT = 'retranscription-complete';

export function isRecordOnlyMode(): boolean {
  if (typeof window === 'undefined') return false;
  return localStorage.getItem(STORAGE_KEY) === 'true';
}

export function saveRecordOnlyMode(enabled: boolean): void {
  if (typeof window !== 'undefined') {
    localStorage.setItem(STORAGE_KEY, String(enabled));
  }
  syncRecordOnlyMode(enabled);
}

/**
 * Whether the recording that just stopped still needs its transcript. The mode belongs to
 * Deepgram: with a local engine the meeting was transcribed live, switch or no switch.
 */
export async function transcribesAfterRecording(): Promise<boolean> {
  if (!isRecordOnlyMode()) return false;
  const config = await configService.getTranscriptConfig().catch(() => null);
  return config?.provider === 'deepgram';
}

/** Tell the Rust core, which keeps the mode only in memory */
export function syncRecordOnlyMode(enabled: boolean): void {
  invoke('set_record_only_mode', { enabled }).catch(err =>
    console.error('Failed to sync record-only mode to Rust:', err)
  );
}

interface RetranscriptionEvent {
  meeting_id: string;
  message?: string;
  segments_count?: number;
  error?: string;
}

/**
 * Send a saved recording to Deepgram and replace the meeting's (empty) transcript with
 * the result. Returns once the request has started; a toast follows it to the end.
 */
export async function transcribeRecording(meetingId: string, meetingFolderPath: string): Promise<void> {
  const toastId = toast.loading('Transcribing the recording with Deepgram…', {
    description: 'You can keep using the app. The transcript appears when it is done.',
  });

  const unlisteners: UnlistenFn[] = [];
  const stopListening = () => unlisteners.splice(0).forEach(unlisten => unlisten());
  const forThisMeeting = (handle: (payload: RetranscriptionEvent) => void) =>
    (event: { payload: RetranscriptionEvent }) => {
      if (event.payload.meeting_id === meetingId) handle(event.payload);
    };

  try {
    unlisteners.push(
      await listen<RetranscriptionEvent>('retranscription-progress', forThisMeeting(payload => {
        toast.loading('Transcribing the recording with Deepgram…', { id: toastId, description: payload.message });
      })),
      await listen<RetranscriptionEvent>(RETRANSCRIPTION_COMPLETE_EVENT, forThisMeeting(payload => {
        stopListening();
        toast.success('Transcript ready', {
          id: toastId,
          description: `${payload.segments_count ?? 0} segments, with the voices told apart.`,
        });
      })),
      await listen<RetranscriptionEvent>('retranscription-error', forThisMeeting(payload => {
        stopListening();
        toast.error('Could not transcribe the recording', {
          id: toastId,
          description: `${payload.error ?? 'Unknown error'}. The audio is saved; use Retranscribe on the meeting to try again.`,
          duration: 20000,
        });
      })),
    );

    const language = localStorage.getItem('primaryLanguage');
    const config = await configService.getTranscriptConfig().catch(() => null);
    const model = config?.provider === 'deepgram' && config.model ? config.model : DEFAULT_MODEL;

    await invoke('start_retranscription_command', {
      meetingId,
      meetingFolderPath,
      language: !language || language === 'auto' ? null : language,
      model,
      provider: 'deepgram',
    });
  } catch (err) {
    stopListening();
    const message = typeof err === 'string' ? err : (err as Error)?.message || String(err);
    toast.error('Could not transcribe the recording', {
      id: toastId,
      description: `${message}. The audio is saved; use Retranscribe on the meeting to try again.`,
      duration: 20000,
    });
  }
}
