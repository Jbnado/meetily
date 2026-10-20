'use client';

import { useEffect, useState } from 'react';
import { invoke } from '@tauri-apps/api/core';
import { listen, UnlistenFn } from '@tauri-apps/api/event';
import { Sparkles, MessageCircleQuestion, Loader2 } from 'lucide-react';
import { toast } from 'sonner';
import { Button } from '@/components/ui/button';
import { Switch } from '@/components/ui/switch';
import { useTranscripts } from '@/contexts/TranscriptContext';
import { useRecordingState } from '@/contexts/RecordingStateContext';
import { speakerPrefix } from '@/lib/speaker';

/**
 * AssistantPanel Component
 *
 * Live meeting assistant. Off by default and reset on every recording: when switched on,
 * the backend streams audio to Deepgram, TypeSafe Jev flags questions and Claude answers.
 * "Responder agora" answers the latest question once, with or without the switch on.
 */

const MAX_ANSWERS = 10;
// Roughly a 1h meeting; Claude answers from anything said in it
const CONTEXT_TRANSCRIPTS = 600;

type AssistantState = 'off' | 'waiting_audio' | 'connecting' | 'listening' | 'error';

interface ConfigStatus {
  hasTypesafeKey: boolean;
  hasDeepgramKey: boolean;
  hasAnthropicKey: boolean;
  hasSummaryAnthropicKey: boolean;
  running: boolean;
}

interface Answer {
  id: number;
  question: string;
  source: 'auto' | 'manual';
  beforeEnd: boolean;
  text: string;
  done: boolean;
  firstTokenMs?: number;
  totalMs?: number;
  error?: string;
}

const STATE_LABELS: Record<AssistantState, string> = {
  off: 'Desligado',
  waiting_audio: 'Aguardando áudio',
  connecting: 'Conectando',
  listening: 'Ouvindo',
  error: 'Erro',
};

function formatSeconds(ms?: number) {
  return ms === undefined ? '—' : `${(ms / 1000).toFixed(1).replace('.', ',')} s`;
}

export function AssistantPanel() {
  const { transcripts } = useTranscripts();
  const { isRecording } = useRecordingState();
  const [enabled, setEnabled] = useState(false);
  const [state, setState] = useState<AssistantState>('off');
  const [statusMessage, setStatusMessage] = useState<string | null>(null);
  const [caption, setCaption] = useState('');
  const [answers, setAnswers] = useState<Answer[]>([]);
  const [config, setConfig] = useState<ConfigStatus | null>(null);

  // Re-read on every recording so changes made in Settings show up
  useEffect(() => {
    invoke<ConfigStatus>('assistant_get_config').then(setConfig).catch(console.error);
  }, [isRecording]);

  useEffect(() => {
    const unlisteners: Promise<UnlistenFn>[] = [
      listen<{ state: AssistantState; message: string | null }>('assistant-status', ({ payload }) => {
        setState(payload.state);
        setStatusMessage(payload.message);
        if (payload.state === 'off') {
          setEnabled(false);
          setCaption('');
        }
      }),
      listen<{ text: string }>('assistant-caption', ({ payload }) => setCaption(payload.text)),
      listen<{ id: number; question: string; source: 'auto' | 'manual'; before_end: boolean }>(
        'assistant-answer-start',
        ({ payload }) => {
          setAnswers(prev => [
            {
              id: payload.id,
              question: payload.question,
              source: payload.source,
              beforeEnd: payload.before_end,
              text: '',
              done: false,
            },
            ...prev,
          ].slice(0, MAX_ANSWERS));
        }
      ),
      listen<{ id: number; text: string }>('assistant-answer-delta', ({ payload }) => {
        setAnswers(prev => prev.map(a => (a.id === payload.id ? { ...a, text: a.text + payload.text } : a)));
      }),
      listen<{ id: number; first_token_ms: number | null; total_ms: number; error: string | null }>(
        'assistant-answer-done',
        ({ payload }) => {
          setAnswers(prev =>
            prev.map(a =>
              a.id === payload.id
                ? {
                    ...a,
                    done: true,
                    firstTokenMs: payload.first_token_ms ?? undefined,
                    totalMs: payload.total_ms,
                    error: payload.error ?? undefined,
                  }
                : a
            )
          );
        }
      ),
    ];
    return () => {
      unlisteners.forEach(p => p.then(unlisten => unlisten()));
    };
  }, []);

  // Never keep streaming after the recording ends; the next recording starts with it off
  useEffect(() => {
    if (!isRecording && enabled) {
      invoke('assistant_stop').catch(console.error);
      setEnabled(false);
    }
  }, [isRecording, enabled]);

  const toggle = async (on: boolean) => {
    try {
      if (on) {
        await invoke('assistant_start');
        setEnabled(true);
      } else {
        await invoke('assistant_stop');
        setEnabled(false);
      }
    } catch (error) {
      toast.error('Não foi possível ligar o assistente', { description: String(error) });
      setEnabled(false);
    }
  };

  const answerNow = async () => {
    const context = transcripts
      .slice(-CONTEXT_TRANSCRIPTS)
      .map(t => speakerPrefix(t.speaker) + t.text)
      .join('\n');
    try {
      await invoke('assistant_answer_now', { context });
    } catch (error) {
      toast.error('Não foi possível responder', { description: String(error) });
    }
  };

  if (!isRecording && answers.length === 0) {
    return null;
  }

  const setupHint = !config
    ? null
    : !config.hasDeepgramKey
      ? 'Falta a chave do Deepgram para ligar o assistente.'
      : !config.hasAnthropicKey && !config.hasSummaryAnthropicKey
        ? 'Falta a chave do Claude para responder.'
        : !config.hasTypesafeKey
          ? 'Sem a chave do Jev, só o Responder agora funciona.'
          : null;

  const busy = state === 'connecting' || state === 'waiting_audio';

  return (
    <aside className="w-[360px] shrink-0 border-l border-gray-200 bg-white flex flex-col overflow-hidden">
      <div className="p-4 border-b border-gray-200 space-y-3">
        <div className="flex items-center justify-between">
          <div className="flex items-center gap-2">
            <Sparkles className="w-4 h-4 text-gray-700" />
            <span className="font-semibold text-gray-900">Assistente</span>
            {enabled && (
              <span className="text-xs text-gray-500 flex items-center gap-1">
                {busy && <Loader2 className="w-3 h-3 animate-spin" />}
                {STATE_LABELS[state]}
              </span>
            )}
          </div>
          <Switch
            checked={enabled}
            onCheckedChange={toggle}
            disabled={!isRecording}
            title={isRecording ? 'Detecta perguntas e responde sozinho' : 'Comece a gravar para ligar'}
          />
        </div>

        <Button
          variant="outline"
          size="sm"
          className="w-full"
          onClick={answerNow}
          disabled={!enabled && transcripts.length === 0}
        >
          <MessageCircleQuestion />
          Responder agora
        </Button>

        {statusMessage && <p className="text-xs text-amber-700">{statusMessage}</p>}

        {setupHint && <p className="text-xs text-gray-500">{setupHint} Veja em Configurações &gt; Assistente.</p>}

        {enabled && caption && (
          <p className="text-xs text-gray-500 italic line-clamp-3" title="Transcrição ao vivo">
            {caption}
          </p>
        )}
      </div>

      {/* Bottom padding keeps the last card clear of the floating recording controls */}
      <div className="flex-1 overflow-y-auto p-4 pb-28 space-y-3">
        {answers.length === 0 && (
          <p className="text-sm text-gray-400 text-center pt-6">
            {enabled
              ? 'Quando alguém fizer uma pergunta, a resposta aparece aqui.'
              : 'Ligue o assistente ou clique em Responder agora.'}
          </p>
        )}
        {answers.map(answer => (
          <div key={answer.id} className="rounded-lg border border-gray-200 p-3 space-y-2">
            <div className="flex items-start justify-between gap-2">
              <p className="text-xs text-gray-500 line-clamp-2">{answer.question || 'Última pergunta'}</p>
              <span className="text-[10px] uppercase tracking-wide text-gray-400 shrink-0">
                {answer.source === 'manual' ? 'manual' : answer.beforeEnd ? 'antecipada' : 'auto'}
              </span>
            </div>
            {answer.error ? (
              <p className="text-sm text-red-600">{answer.error}</p>
            ) : (
              <p className="text-sm text-gray-900 whitespace-pre-wrap">
                {answer.text || <Loader2 className="w-4 h-4 animate-spin text-gray-400" />}
              </p>
            )}
            {answer.done && !answer.error && (
              <p className="text-[11px] text-gray-400">
                primeira palavra em {formatSeconds(answer.firstTokenMs)} · total {formatSeconds(answer.totalMs)}
              </p>
            )}
          </div>
        ))}
      </div>
    </aside>
  );
}
