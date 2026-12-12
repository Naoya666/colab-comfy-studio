/** Typed API client, replayable cursor SSE reader, and helpers for the built-in LLM Prompt Assistant. */

import { apiFetch, sessionToken } from './gpu-api';
import { isAnyMossLayoutJson } from './moss-layout';

export type LlmUrlMode = 'auto_v1' | 'exact_prefix';
export type LlmPresetScope = 'creation' | 'reverse';
export type LlmOutputMode = 'auto' | 'single' | 'dual' | 'workflow_json';
export type LlmMessageRole = 'system' | 'user' | 'assistant';

export interface LlmOutboundStatus {
  mode: 'direct' | 'proxy';
  proxy_configured: boolean;
  proxy_source: 'explicit' | 'env' | null;
  allow_private_endpoints: boolean;
  allowed_private_hosts: string[];
}

export interface LlmProvider {
  id: string;
  name: string;
  state: 'enabled' | 'disabled';
  version: number;
  base_url: string;
  url_mode: LlmUrlMode;
  canonical_target: string;
  api_key_configured: boolean;
  api_key_hint: string;
  model: string;
  supports_vision: boolean;
  supports_prefill: boolean;
  supports_stream_usage: boolean;
  timeout_seconds: number;
  extra_headers_keys: string[];
  last_test_status: string;
  last_test_at?: string | null;
  last_test_error: string;
  created_at?: string | null;
  updated_at?: string | null;
}

export interface LlmDefaults {
  default_text_provider_id: string | null;
  default_vision_provider_id: string | null;
  default_creation_preset_id: string;
  default_reverse_preset_id: string;
  image_max_edge: 0 | 1024 | 1536 | 2048;
  image_jpeg_quality: number;
  max_attached_images: number;
  retention_max_generations: number;
}

export interface LlmConfig {
  defaults: LlmDefaults;
  providers: LlmProvider[];
  outbound: LlmOutboundStatus;
}

export interface LlmProviderDraft {
  provider_id?: string;
  name?: string;
  state?: 'enabled' | 'disabled';
  base_url?: string;
  url_mode?: LlmUrlMode;
  api_key?: string;
  clear_api_key?: boolean;
  model?: string;
  supports_vision?: boolean;
  supports_prefill?: boolean;
  supports_stream_usage?: boolean;
  timeout_seconds?: number;
  extra_headers?: Record<string, string>;
  clear_extra_headers?: boolean;
}

export interface LlmModelsResponse {
  models: string[];
  count: number;
  latency_ms: number;
  models_url: string;
}

export interface LlmTestResponse {
  ok: boolean;
  model: string;
  latency_ms: number;
  reply_preview: string;
  chat_url: string;
  checked_at: string;
}

export interface LlmSampling {
  temperature: number;
  top_p: number;
  max_tokens: number;
  frequency_penalty: number;
  presence_penalty: number;
}

export interface LlmPostprocess {
  strip_think_tags: boolean;
  positive_tag: string;
  negative_tag: string;
  custom_extract_regex: string;
}

export interface LlmMessageBlock {
  id: string;
  name: string;
  role: LlmMessageRole;
  enabled: boolean;
  attach_images: boolean;
  content: string;
}

export interface LlmPreset {
  id: string;
  name: string;
  description: string;
  scope: LlmPresetScope;
  output_mode: LlmOutputMode;
  readonly: boolean;
  provider_id: string | null;
  model_override: string | null;
  sampling: LlmSampling;
  messages: LlmMessageBlock[];
  prefill_stitch: boolean;
  skip_prefill_if_unsupported: boolean;
  postprocess: LlmPostprocess;
  created_at?: string | null;
  updated_at?: string | null;
}

export interface LlmEffectiveSlots {
  positive_key: string | null;
  negative_key: string | null;
  negative_effective: boolean;
  negative_disabled_reason: string;
  json_param_key: string | null;
  json_schema: Record<string, unknown> | null;
  reference_slots: { key: string; label: string; has_image: boolean }[];
}

export interface LlmDryRunResult {
  effective_slots: LlmEffectiveSlots;
  dialect: 'anima' | 'natural';
  resolved_output_mode: 'single' | 'dual' | 'workflow_json';
  workflow_context: string;
  messages: {
    role: LlmMessageRole;
    name?: string;
    content: string | ({ type: 'text'; text: string } | { type: 'image_placeholder'; label: string })[];
  }[];
  prefill_text: string;
  warnings: string[];
}

export interface LlmStagedImage {
  stage_id: string;
  width: number;
  height: number;
  orig_width: number;
  orig_height: number;
  size_bytes: number;
  expires_at: number;
  thumbnail: string;
}

export interface LlmAttachedImageInput {
  source: 'stage' | 'asset' | 'workflow_ref';
  stage_id?: string | null;
  asset_id?: string | null;
  label: string;
}

export interface LlmAttachedImageSummary {
  index: number;
  label: string;
  source: string;
  asset_id?: string | null;
  width?: number | null;
  height?: number | null;
  has_thumb: boolean;
  thumb_url?: string | null;
}

export interface LlmParsedOutput {
  positive: string;
  negative: string;
  json_output: Record<string, unknown> | unknown[] | null;
  json_schema_warnings: string[];
  fallback_used: boolean;
  parse_warning: string;
}

export interface LlmUsage {
  prompt_tokens?: number;
  completion_tokens?: number;
  total_tokens?: number;
}

export interface LlmGeneration {
  id: string;
  project_id?: string | null;
  state: 'running' | 'completed' | 'cancelled' | 'failed';
  workflow_id?: string | null;
  workflow_key: string;
  workflow_version: string;
  workflow_title: string;
  dialect: 'anima' | 'natural';
  effective_slots: LlmEffectiveSlots;
  provider_id?: string | null;
  provider_version?: number | null;
  provider_name: string;
  canonical_target: string;
  model: string;
  preset_id: string;
  preset_name: string;
  output_mode: 'single' | 'dual' | 'workflow_json';
  parent_generation_id?: string | null;
  user_input: string;
  attached_images: LlmAttachedImageSummary[];
  parsed: LlmParsedOutput;
  usage?: LlmUsage | null;
  truncated: boolean;
  duration_ms: number;
  error_code: string;
  error_message: string;
  warnings: string[];
  raw_output?: string;
  thinking?: string;
  rendered_messages_preview?: LlmDryRunResult['messages'];
  last_seq?: number;
  started_at?: string | null;
  checkpoint_at?: string | null;
  finished_at?: string | null;
  created_at?: string | null;
  updated_at?: string | null;
}

export interface LlmStartGenerationInput {
  workflow_id?: string | null;
  params_snapshot?: Record<string, unknown>;
  preset_id?: string;
  provider_id?: string | null;
  model_override?: string | null;
  expected_provider_id: string;
  expected_provider_version: number;
  expected_target: string;
  expected_model: string;
  user_input: string;
  current_prompt?: string;
  current_negative_prompt?: string;
  attached_images?: LlmAttachedImageInput[];
  parent_generation_id?: string | null;
  draft_positive?: string | null;
  draft_negative?: string | null;
  draft_json?: unknown;
}

export interface LlmStartGenerationResponse {
  generation_id: string;
  state: LlmGeneration['state'];
  reused: boolean;
  generation: LlmGeneration;
}

export interface LlmStreamSnapshot {
  seq: number;
  generation_id: string;
  state: LlmGeneration['state'];
  thinking: string;
  raw_output: string;
  parsed: LlmParsedOutput;
  usage?: LlmUsage | null;
  truncated: boolean;
  duration_ms: number;
  error_code: string;
  error_message: string;
  warnings: string[];
}

export interface LlmStreamCallbacks {
  onSnapshot: (snap: LlmStreamSnapshot, seq: number) => void;
  onThinkingDelta: (delta: string, seq: number) => void;
  onContentDelta: (delta: string, seq: number) => void;
  onTerminal: (eventType: 'done' | 'cancelled' | 'error', payload: LlmStreamSnapshot, seq: number) => void;
  onConnectionError?: (err: Error) => void;
}

// ---------------------------------------------------------------------------
// Settings & Providers
// ---------------------------------------------------------------------------

export const getLlmConfig = (signal?: AbortSignal) =>
  apiFetch<LlmConfig>('/api/settings/llm/config', { signal });

export const patchLlmDefaults = (patch: Partial<LlmDefaults>) =>
  apiFetch<LlmDefaults>('/api/settings/llm/defaults', {
    method: 'PATCH',
    body: JSON.stringify(patch),
  });

export const createLlmProvider = (body: LlmProviderDraft) =>
  apiFetch<LlmProvider>('/api/settings/llm/providers', {
    method: 'POST',
    body: JSON.stringify(body),
  });

export const updateLlmProvider = (providerId: string, body: LlmProviderDraft) =>
  apiFetch<LlmProvider>(`/api/settings/llm/providers/${encodeURIComponent(providerId)}`, {
    method: 'PATCH',
    body: JSON.stringify(body),
  });

export const deleteLlmProvider = (providerId: string) =>
  apiFetch<{ deleted: boolean; id: string }>(`/api/settings/llm/providers/${encodeURIComponent(providerId)}`, {
    method: 'DELETE',
  });

export const fetchLlmProviderModels = (body: LlmProviderDraft) =>
  apiFetch<LlmModelsResponse>('/api/settings/llm/providers/models', {
    method: 'POST',
    body: JSON.stringify(body),
  }, 45000);

export const testLlmProviderModel = (body: LlmProviderDraft) =>
  apiFetch<LlmTestResponse>('/api/settings/llm/providers/test', {
    method: 'POST',
    body: JSON.stringify(body),
  }, 60000);

// ---------------------------------------------------------------------------
// Presets
// ---------------------------------------------------------------------------

export const listLlmPresets = (scope?: LlmPresetScope, signal?: AbortSignal) => {
  const qs = scope ? `?scope=${encodeURIComponent(scope)}` : '';
  return apiFetch<{ presets: LlmPreset[] }>(`/api/llm/presets${qs}`, { signal }).then((res) => res.presets);
};

export const createLlmPreset = (body: Omit<LlmPreset, 'id' | 'readonly' | 'created_at' | 'updated_at'>) =>
  apiFetch<LlmPreset>('/api/llm/presets', {
    method: 'POST',
    body: JSON.stringify(body),
  });

export const updateLlmPreset = (presetId: string, body: Partial<LlmPreset>) =>
  apiFetch<LlmPreset>(`/api/llm/presets/${encodeURIComponent(presetId)}`, {
    method: 'PATCH',
    body: JSON.stringify(body),
  });

export const deleteLlmPreset = (presetId: string) =>
  apiFetch<{ deleted: boolean; id: string }>(`/api/llm/presets/${encodeURIComponent(presetId)}`, {
    method: 'DELETE',
  });

export const exportLlmPresets = (params?: { preset_id?: string; scope?: LlmPresetScope }) => {
  const sp = new URLSearchParams();
  if (params?.preset_id) sp.set('preset_id', params.preset_id);
  if (params?.scope) sp.set('scope', params.scope);
  const qs = sp.toString() ? `?${sp.toString()}` : '';
  return apiFetch<{ format: 'ccs-llm-preset'; schema_version: 1; presets: LlmPreset[] }>(
    `/api/llm/presets/export${qs}`,
  );
};

export const importLlmPresets = (bundle: unknown) =>
  apiFetch<{ imported: LlmPreset[]; count: number }>('/api/llm/presets/import', {
    method: 'POST',
    body: JSON.stringify(bundle),
  });

export const dryRunLlmPreset = (body: {
  preset?: Partial<LlmPreset>;
  preset_id?: string;
  workflow_id?: string | null;
  params_snapshot?: Record<string, unknown>;
  user_input?: string;
  current_prompt?: string;
  current_negative_prompt?: string;
  attached_image_labels?: string[];
  previous_positive?: string;
  previous_negative?: string;
  previous_json?: string;
  supports_prefill?: boolean;
  output_style?: string;
}) =>
  apiFetch<LlmDryRunResult>('/api/llm/presets/dry-run', {
    method: 'POST',
    body: JSON.stringify(body),
  });

// ---------------------------------------------------------------------------
// Image Staging & Generations
// ---------------------------------------------------------------------------

export const stageLlmImage = (file: File | Blob) => {
  const form = new FormData();
  form.append('image', file, file instanceof File ? file.name : 'pasted.png');
  return apiFetch<LlmStagedImage>('/api/llm/stage-image', {
    method: 'POST',
    body: form,
  }, 45000);
};

export const deleteLlmStagedImage = (stageId: string) =>
  apiFetch<{ deleted: boolean; stage_id: string }>(`/api/llm/stage-image/${encodeURIComponent(stageId)}`, {
    method: 'DELETE',
  });

export const startLlmGeneration = (body: LlmStartGenerationInput, idempotencyKey: string) =>
  apiFetch<LlmStartGenerationResponse>('/api/llm/generations', {
    method: 'POST',
    headers: { 'Idempotency-Key': idempotencyKey },
    body: JSON.stringify(body),
  }, 30000);

export const cancelLlmGeneration = (generationId: string) =>
  apiFetch<LlmGeneration>(`/api/llm/generations/${encodeURIComponent(generationId)}/cancel`, {
    method: 'POST',
    body: JSON.stringify({}),
  });

export const listLlmGenerations = (
  params?: {
    workflow_key?: string | null;
    state?: string | null;
    q?: string | null;
    limit?: number;
    offset?: number;
    include_summary?: boolean;
  },
  signal?: AbortSignal,
) => {
  const sp = new URLSearchParams();
  if (params?.workflow_key) sp.set('workflow_key', params.workflow_key);
  if (params?.state) sp.set('state', params.state);
  if (params?.q) sp.set('q', params.q);
  if (params?.limit) sp.set('limit', String(params.limit));
  if (params?.offset) sp.set('offset', String(params.offset));
  if (params?.include_summary) sp.set('include_summary', 'true');
  const qs = sp.toString() ? `?${sp.toString()}` : '';
  return apiFetch<{
    items: LlmGeneration[]; total: number; limit: number; offset: number;
    state_counts?: Record<string, number>; terminal_ids?: string[];
  }>(
    `/api/llm/generations${qs}`,
    { signal },
  );
};

export const getLlmGeneration = (generationId: string, signal?: AbortSignal) =>
  apiFetch<LlmGeneration>(`/api/llm/generations/${encodeURIComponent(generationId)}`, { signal });

export const deleteLlmGeneration = (generationId: string) =>
  apiFetch<{ deleted: boolean; id: string }>(`/api/llm/generations/${encodeURIComponent(generationId)}`, {
    method: 'DELETE',
  });

export const clearLlmGenerations = (body?: { state?: string | null; older_than_days?: number; generation_ids?: string[] }) =>
  apiFetch<{ deleted: number; thumbs_deleted: number }>('/api/llm/generations/clear', {
    method: 'POST',
    body: JSON.stringify(body || {}),
  });

// ---------------------------------------------------------------------------
// Replayable Cursor SSE Client (fetch streaming with Last-Event-ID / after_seq)
// ---------------------------------------------------------------------------

export function subscribeLlmGenerationStream(
  generationId: string,
  callbacks: LlmStreamCallbacks,
  options?: { initialAfterSeq?: number | null; maxReconnects?: number },
): () => void {
  const controller = new AbortController();
  let stopped = false;
  let lastSeq: number | null = options?.initialAfterSeq ?? null;
  let attempts = 0;
  const maxReconnects = options?.maxReconnects ?? 6;

  async function run() {
    while (!stopped) {
      const qs = lastSeq !== null ? `?after_seq=${encodeURIComponent(String(lastSeq))}` : '';
      const headers: Record<string, string> = { Accept: 'text/event-stream' };
      const token = sessionToken();
      if (token) headers['Authorization'] = `Bearer ${token}`;
      if (lastSeq !== null) headers['Last-Event-ID'] = String(lastSeq);

      try {
        const resp = await fetch(`/api/llm/generations/${encodeURIComponent(generationId)}/stream${qs}`, {
          method: 'GET',
          headers,
          credentials: 'include',
          signal: controller.signal,
        });
        if (!resp.ok || !resp.body) {
          throw new Error(`SSE 连接失败（HTTP ${resp.status}）`);
        }
        const reader = resp.body.getReader();
        const decoder = new TextDecoder('utf-8');
        let buf = '';
        let eventName = '';
        let eventId = '';
        let dataLines: string[] = [];
        let gotTerminal = false;
        let madeProgress = false;

        const dispatchEvent = () => {
          const ev = eventName.trim();
          const rawData = dataLines.join('\n').trim();
          const parsedSeq = eventId.trim() && /^\d+$/.test(eventId.trim()) ? Number(eventId.trim()) : (lastSeq ?? 0);
          eventName = '';
          eventId = '';
          dataLines = [];
          if (!ev || !rawData) return;
          let payload: unknown;
          try {
            payload = JSON.parse(rawData);
          } catch {
            return;
          }
          if (parsedSeq > (lastSeq ?? -1)) {
            lastSeq = parsedSeq;
            madeProgress = true;
          }
          if (ev === 'snapshot') {
            const snap = payload as LlmStreamSnapshot;
            if (typeof snap.seq === 'number' && snap.seq > (lastSeq ?? -1)) {
              lastSeq = snap.seq;
              madeProgress = true;
            }
            callbacks.onSnapshot(snap, lastSeq ?? 0);
            if (snap.state === 'completed' || snap.state === 'cancelled' || snap.state === 'failed') {
              gotTerminal = true;
            }
          } else if (ev === 'thinking_delta') {
            const d = (payload as { delta?: string }).delta || '';
            if (d) {
              madeProgress = true;
              callbacks.onThinkingDelta(d, lastSeq ?? 0);
            }
          } else if (ev === 'content_delta') {
            const d = (payload as { delta?: string }).delta || '';
            if (d) {
              madeProgress = true;
              callbacks.onContentDelta(d, lastSeq ?? 0);
            }
          } else if (ev === 'done' || ev === 'cancelled' || ev === 'error') {
            gotTerminal = true;
            madeProgress = true;
            callbacks.onTerminal(ev, payload as LlmStreamSnapshot, lastSeq ?? 0);
          }
        };

        while (!stopped) {
          const { value, done } = await reader.read();
          if (done) break;
          buf += decoder.decode(value, { stream: true });
          const lines = buf.split(/\r?\n/);
          buf = lines.pop() ?? '';
          for (const line of lines) {
            if (line === '') {
              dispatchEvent();
            } else if (line.startsWith('event:')) {
              eventName = line.slice(6);
            } else if (line.startsWith('id:')) {
              eventId = line.slice(3);
            } else if (line.startsWith('data:')) {
              dataLines.push(line.slice(5).replace(/^ /, ''));
            }
          }
        }
        if (dataLines.length) dispatchEvent();
        if (gotTerminal || stopped) return;
        if (madeProgress) {
          attempts = 0;
        }
        attempts += 1;
        if (attempts > maxReconnects) {
          callbacks.onConnectionError?.(new Error('流式连接意外中断'));
          return;
        }
      } catch (err) {
        if (stopped || controller.signal.aborted) return;
        attempts += 1;
        if (attempts > maxReconnects) {
          callbacks.onConnectionError?.(err instanceof Error ? err : new Error('流式连接断开'));
          return;
        }
      }
      const delayMs = Math.min(3000, 400 * Math.max(1, attempts));
      await new Promise<void>((resolve) => {
        if (stopped || controller.signal.aborted) {
          resolve();
          return;
        }
        const onAbort = () => {
          window.clearTimeout(timer);
          resolve();
        };
        const timer = window.setTimeout(() => {
          controller.signal.removeEventListener('abort', onAbort);
          resolve();
        }, delayMs);
        controller.signal.addEventListener('abort', onAbort, { once: true });
      });
    }
  }

  void run();
  return () => {
    stopped = true;
    controller.abort();
  };
}

// ---------------------------------------------------------------------------
// Helpers: Provider Target Resolution, Cross-Workflow Backfill Compatibility
// ---------------------------------------------------------------------------

export function presetUsesRawJson(preset?: Pick<LlmPreset, 'messages'> | null): boolean {
  if (!preset) return false;
  return preset.messages.some((blk) => blk.enabled && blk.content.includes('{{workflow_raw_json}}'));
}

export function resolveEffectiveTargetProvider(
  config: LlmConfig | null,
  {
    overrideProviderId,
    preset,
    hasAttachedImages,
  }: {
    overrideProviderId?: string | null;
    preset?: LlmPreset | null;
    hasAttachedImages: boolean;
  },
): {
  provider: LlmProvider | null;
  model: string;
  autoSwitchedToVision: boolean;
  reason?: string;
} {
  if (!config) return { provider: null, model: '', autoSwitchedToVision: false, reason: '配置加载中' };
  const enabled = config.providers.filter((p) => p.state === 'enabled');
  const byId = new Map(enabled.map((p) => [p.id, p]));

  let chosen: LlmProvider | null = null;
  let autoSwitchedToVision = false;

  if (overrideProviderId && byId.has(overrideProviderId)) {
    chosen = byId.get(overrideProviderId)!;
  } else if (hasAttachedImages) {
    const visionId = config.defaults.default_vision_provider_id;
    const textId = config.defaults.default_text_provider_id;
    if (visionId && byId.has(visionId) && byId.get(visionId)!.supports_vision) {
      chosen = byId.get(visionId)!;
      if (visionId !== textId) autoSwitchedToVision = true;
    } else if (textId && byId.has(textId) && byId.get(textId)!.supports_vision) {
      chosen = byId.get(textId)!;
    } else {
      chosen = enabled.find((p) => p.supports_vision) ?? null;
      if (chosen && chosen.id !== textId) autoSwitchedToVision = true;
    }
    if (!chosen) {
      return {
        provider: null,
        model: '',
        autoSwitchedToVision: false,
        reason: '当前附带了图片，但尚未配置支持视觉能力的 LLM 渠道',
      };
    }
  } else {
    const presetPid = preset?.provider_id || null;
    const textId = config.defaults.default_text_provider_id;
    if (presetPid && byId.has(presetPid)) {
      chosen = byId.get(presetPid)!;
    } else if (textId && byId.has(textId)) {
      chosen = byId.get(textId)!;
    } else {
      chosen = enabled[0] ?? null;
    }
  }

  if (!chosen) {
    return {
      provider: null,
      model: '',
      autoSwitchedToVision: false,
      reason: '尚未配置可用 LLM 渠道，请前往设置 → 通知与外部服务添加',
    };
  }
  if (hasAttachedImages && !chosen.supports_vision) {
    return {
      provider: chosen,
      model: preset?.model_override || chosen.model,
      autoSwitchedToVision: false,
      reason: `渠道「${chosen.name}」未启用视觉能力，请切换至支持视觉的渠道`,
    };
  }
  const model = (preset?.model_override || chosen.model || '').trim();
  if (!model) {
    return {
      provider: chosen,
      model: '',
      autoSwitchedToVision,
      reason: `渠道「${chosen.name}」尚未设置默认模型`,
    };
  }
  return { provider: chosen, model, autoSwitchedToVision };
}

export interface BackfillCompatibility {
  canBackfill: boolean;
  isCrossWorkflow: boolean;
  allowNegative: boolean;
  notice: string;
}

export function evaluateBackfillCompatibility(
  generation: Pick<LlmGeneration, 'workflow_key' | 'workflow_version' | 'output_mode' | 'parsed'>,
  currentWorkflow: {
    workflow_key?: string | null;
    workflow_version?: string | number | null;
    isJsonMode: boolean;
    allowMossLayout?: boolean;
    hasEffectiveNegative: boolean;
    jsonSchemaKeys?: string[];
  },
): BackfillCompatibility {
  const isCrossWorkflow = Boolean(
    generation.workflow_key
    && currentWorkflow.workflow_key
    && (generation.workflow_key !== currentWorkflow.workflow_key
      || (generation.workflow_version && String(generation.workflow_version) !== String(currentWorkflow.workflow_version ?? ''))),
  );
  const genIsJson = generation.output_mode === 'workflow_json' || generation.parsed?.json_output != null;
  const genIsMossLayout = Boolean(
    genIsJson && isAnyMossLayoutJson(generation.parsed?.json_output ?? generation.parsed?.positive),
  );

  if (genIsJson && !currentWorkflow.isJsonMode && !(currentWorkflow.allowMossLayout && genIsMossLayout)) {
    return {
      canBackfill: false,
      isCrossWorkflow,
      allowNegative: false,
      notice: '该历史记录为结构化 JSON 产出，当前工作流为纯文本模式，禁止直接覆盖（可复制文本或手工编辑）。',
    };
  }
  if (!genIsJson && currentWorkflow.isJsonMode) {
    return {
      canBackfill: false,
      isCrossWorkflow,
      allowNegative: false,
      notice: '该历史记录为纯文本产出，当前工作流需要结构化 JSON 格式，请手工编辑后再应用。',
    };
  }
  if (genIsJson && currentWorkflow.isJsonMode && currentWorkflow.jsonSchemaKeys?.length) {
    const obj = generation.parsed?.json_output;
    if (obj && typeof obj === 'object' && !Array.isArray(obj)) {
      const keys = Object.keys(obj);
      const allowed = new Set(currentWorkflow.jsonSchemaKeys);
      const overlap = keys.filter((k) => allowed.has(k));
      if (keys.length > 0 && overlap.length === 0) {
        return {
          canBackfill: false,
          isCrossWorkflow,
          allowNegative: false,
          notice: '该历史 JSON 字段与当前工作流 Schema 完全不兼容，请使用复制或手工编辑。',
        };
      }
    }
  }
  if (isCrossWorkflow) {
    return {
      canBackfill: true,
      isCrossWorkflow: true,
      allowNegative: currentWorkflow.hasEffectiveNegative,
      notice: currentWorkflow.hasEffectiveNegative
        ? '提示：该记录来自其他工作流，回填前请确认方言与槽位适配。'
        : '提示：该记录来自其他工作流；当前工作流无有效负向槽位，已自动取消勾选负向。',
    };
  }
  return {
    canBackfill: true,
    isCrossWorkflow: false,
    allowNegative: currentWorkflow.hasEffectiveNegative,
    notice: '',
  };
}
