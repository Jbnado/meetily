'use client';

import { useCallback, useEffect, useState } from 'react';
import { invoke } from '@tauri-apps/api/core';
import { AudioLines, CheckCircle2, CircleAlert, MessageSquareText, Sparkles, Radar } from 'lucide-react';
import { toast } from 'sonner';
import { Button } from '@/components/ui/button';
import { Input } from '@/components/ui/input';
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select';

/**
 * AssistantSettings Component
 *
 * Settings for the live meeting assistant, with a plain explanation of each service it
 * uses. Keys are stored locally in the app data folder (assistant.json), apart from the
 * summary settings.
 */

interface ConfigStatus {
  hasTypesafeKey: boolean;
  hasDeepgramKey: boolean;
  hasAnthropicKey: boolean;
  hasSummaryAnthropicKey: boolean;
  answerModel: string;
  answerModels: string[];
  running: boolean;
}

const MODEL_LABELS: Record<string, string> = {
  'claude-haiku-5-5': 'Claude Haiku 5.5: mais rápido (~1,5 s), recomendado',
  'claude-sonnet-5-5': 'Claude Sonnet 5.5: mais caprichado, mais lento (~2-3 s)',
};

function KeyStatus({ ok, okLabel, missingLabel }: { ok: boolean; okLabel: string; missingLabel: string }) {
  return ok ? (
    <span className="flex items-center gap-1 text-xs text-green-700">
      <CheckCircle2 className="h-3.5 w-3.5" /> {okLabel}
    </span>
  ) : (
    <span className="flex items-center gap-1 text-xs text-amber-700">
      <CircleAlert className="h-3.5 w-3.5" /> {missingLabel}
    </span>
  );
}

function KeyField({
  placeholder,
  isSet,
  onSave,
}: {
  placeholder: string;
  isSet: boolean;
  onSave: (key: string) => Promise<void>;
}) {
  const [value, setValue] = useState('');
  return (
    <div className="flex gap-2">
      <Input
        type="password"
        placeholder={isSet ? 'Chave configurada. Cole outra para trocar' : placeholder}
        value={value}
        onChange={e => setValue(e.target.value)}
      />
      <Button
        onClick={async () => {
          await onSave(value);
          setValue('');
        }}
        disabled={!value.trim()}
      >
        Salvar
      </Button>
      {isSet && (
        <Button variant="outline" onClick={() => onSave('')}>
          Remover
        </Button>
      )}
    </div>
  );
}

function Step({
  icon: Icon,
  title,
  children,
}: {
  icon: typeof Sparkles;
  title: string;
  children: React.ReactNode;
}) {
  return (
    <div className="bg-white rounded-lg border border-gray-200 p-6 shadow-sm space-y-3">
      <div className="flex items-center gap-2">
        <Icon className="h-5 w-5 text-gray-600" />
        <h3 className="text-lg font-semibold text-gray-900">{title}</h3>
      </div>
      {children}
    </div>
  );
}

export function AssistantSettings() {
  const [config, setConfig] = useState<ConfigStatus | null>(null);

  const refresh = useCallback(() => {
    invoke<ConfigStatus>('assistant_get_config').then(setConfig).catch(console.error);
  }, []);

  useEffect(() => {
    refresh();
  }, [refresh]);

  const save = async (fields: { typesafeApiKey?: string; anthropicApiKey?: string; answerModel?: string }) => {
    try {
      await invoke('assistant_save_config', fields);
      toast.success('Configuração do assistente salva');
      refresh();
    } catch (error) {
      toast.error('Falha ao salvar', { description: String(error) });
    }
  };

  if (!config) {
    return null;
  }

  return (
    <div className="space-y-6">
      <div className="bg-white rounded-lg border border-gray-200 p-6 shadow-sm space-y-2">
        <div className="flex items-center gap-2">
          <Sparkles className="h-5 w-5 text-gray-600" />
          <h3 className="text-lg font-semibold text-gray-900">Assistente ao vivo</h3>
        </div>
        <p className="text-sm text-gray-600">
          Durante uma gravação, detecta perguntas e dúvidas na conversa (suas ou de quem fala com você) e
          mostra uma resposta curta em poucos segundos, num painel ao lado da transcrição.
        </p>
        <p className="text-sm text-gray-600">
          Fica <strong>desligado por padrão</strong>: você liga na chave do painel quando quiser, a cada
          gravação, e ele desliga sozinho quando a gravação termina. Desligado, não gasta nada. O botão{' '}
          <strong>Responder agora</strong> responde a última pergunta uma vez, mesmo com a chave desligada.
        </p>
        <p className="text-sm text-gray-600">Ele usa três serviços, nesta ordem:</p>
      </div>

      <Step icon={AudioLines} title="1. Deepgram: transcrição ao vivo">
        <p className="text-sm text-gray-600">
          Transcreve enquanto a pessoa ainda está falando, com texto parcial a cada fração de segundo. É o
          que permite agir antes de a pergunta terminar. Usa a mesma chave da aba Transcription.
        </p>
        <p className="text-xs text-gray-500">
          Custo: cobrado à parte da transcrição normal, só enquanto o assistente está ligado.
        </p>
        <KeyStatus
          ok={config.hasDeepgramKey}
          okLabel="Chave do Deepgram configurada"
          missingLabel="Configure a chave do Deepgram na aba Transcription"
        />
      </Step>

      <Step icon={Radar} title="2. Jev (TypeSafe): detecta a pergunta">
        <p className="text-sm text-gray-600">
          O Jev é um modelo que não escreve texto: ele só decide. A cada frase parcial, responde com uma
          probabilidade (em ~0,3 s) a duas perguntas: <em>&quot;isso é uma pergunta ou dúvida?&quot;</em> e{' '}
          <em>&quot;já dá para começar a responder?&quot;</em>. Quando as duas passam do limite, o Claude é
          acionado, muitas vezes antes de a pessoa terminar de falar. Ele também ignora frases que não pedem
          resposta, como um &quot;né?&quot; no fim da frase.
        </p>
        <p className="text-xs text-gray-500">
          Custo: centavos por hora com o assistente ligado. Sem esta chave, a detecção automática fica
          desligada e só o Responder agora funciona.
        </p>
        <KeyStatus
          ok={config.hasTypesafeKey}
          okLabel="Chave da TypeSafe configurada"
          missingLabel="Sem chave: detecção automática desligada"
        />
        <KeyField
          placeholder="Chave da TypeSafe (typesafe.ai)"
          isSet={config.hasTypesafeKey}
          onSave={key => save({ typesafeApiKey: key })}
        />
      </Step>

      <Step icon={MessageSquareText} title="3. Claude: escreve a resposta">
        <p className="text-sm text-gray-600">
          Recebe a conversa recente e a pergunta detectada e escreve uma resposta curta em português, que
          aparece no painel palavra por palavra. É separado do Claude do resumo: tem chave e modelo próprios.
        </p>
        <p className="text-xs text-gray-500">
          Se deixar a chave vazia, o assistente usa a chave do Claude da aba Summary.
        </p>
        <KeyStatus
          ok={config.hasAnthropicKey || config.hasSummaryAnthropicKey}
          okLabel={config.hasAnthropicKey ? 'Chave própria configurada' : 'Usando a chave do Claude da aba Summary'}
          missingLabel="Configure uma chave da Anthropic aqui ou na aba Summary"
        />
        <KeyField
          placeholder="Chave da Anthropic (opcional)"
          isSet={config.hasAnthropicKey}
          onSave={key => save({ anthropicApiKey: key })}
        />
        <div className="space-y-1">
          <label className="text-sm font-medium text-gray-700">Modelo da resposta</label>
          <Select value={config.answerModel} onValueChange={model => save({ answerModel: model })}>
            <SelectTrigger>
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              {config.answerModels.map(model => (
                <SelectItem key={model} value={model}>
                  {MODEL_LABELS[model] ?? model}
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
          <p className="text-xs text-gray-500">Mudanças valem na próxima vez que você ligar o assistente.</p>
        </div>
      </Step>
    </div>
  );
}
