'use client';

import { useCallback, useEffect, useState } from 'react';
import { invoke } from '@tauri-apps/api/core';
import { listen, UnlistenFn } from '@tauri-apps/api/event';
import { Sparkles, MessageCircleQuestion, Loader2 } from 'lucide-react';
import { toast } from 'sonner';
import { Button } from '@/components/ui/button';
import { Switch } from '@/components/ui/switch';
import { Input } from '@/components/ui/input';
import { useTranscripts } from '@/contexts/TranscriptContext';
import { useRecordingState } from '@/contexts/RecordingStateContext';

/**
 * AssistantPanel Component
 *
 * Live meeting assistant. Off by default and reset on every recording: when switched on,
 * the backend streams audio to Deepgram, TypeSafe Jev flags questions and Claude answers.
 * "Responder agora" answers the latest question once, with or without the switch on.
 */

const MAX_ANSWERS = 10;
const CONTEXT_TRANSCRIPTS = 40;

type AssistantState = 'off' | 'waiting_audio' | 'connecting' | 'listening' | 'error';

interface ConfigStatus {
  hasTypesafeKey: boolean;
  hasDeepgramKey: boolean;
  hasAnthropicKey: boolean;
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
  const [typesafeKey, setTypesafeKey] = useState('');

  const refreshConfig = useCallback(() => {
    invoke<ConfigStatus>('assistant_get_config').then(setConfig).catch(console.error);
  }, []);

  useEffect(() => {
    refreshConfig();
  }, [refreshConfig]);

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
      .map(t => t.text)
      .join('\n');
    try {
      await invoke('assistant_answer_now', { context });
    } catch (error) {
      toast.error('Não foi possível responder', { description: String(error) });
    }
  };

  const saveTypesafeKey = async () => {
    try {
      await invoke('assistant_save_typesafe_key', { apiKey: typesafeKey });
      setTypesafeKey('');
      refreshConfig();
      toast.success('Chave da TypeSafe salva');
    } catch (error) {
      toast.error('Falha ao salvar a chave', { description: String(error) });
    }
  };

  if (!isRecording && answers.length === 0) {
    return null;
  }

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

        {config && !config.hasTypesafeKey && (
          <div className="space-y-2">
            <p className="text-xs text-gray-500">
              Sem chave da TypeSafe, a detecção automática fica desligada.
            </p>
            <div className="flex gap-2">
              <Input
                type="password"
                placeholder="Chave da TypeSafe"
                value={typesafeKey}
                onChange={e => setTypesafeKey(e.target.value)}
                className="h-8 text-xs"
              />
              <Button size="sm" onClick={saveTypesafeKey} disabled={!typesafeKey.trim()}>
                Salvar
              </Button>
            </div>
          </div>
        )}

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
