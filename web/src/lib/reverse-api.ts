/** Image reverse-prompting API client and formatting helpers (unidirectional over api-client). */

import { apiFetch, apiPost, apiWrite } from './api-client';
import { fallbackImageFilename } from './clipboard-paste';
import type { GpuSpecKey } from './gpu-spec-order';
import type { RateSource } from './rate-format';
import type { V020Provider } from './v020-types';

export type ReverseStyle = 'english_detailed' | 'english_concise' | 'danbooru_tags' | 'chinese_detailed' | 'workflow_json';

export interface ReverseBinding {
  workflow_id: string;
  workflow_key?: string;
  workflow_version: string | number;
}

export interface ReverseTagItem {
  raw_tag?: string;
  tag: string;
  category?: 'general' | 'character' | 'rating';
  score: number;
}

export interface ReverseRatingItem {
  raw_tag?: string;
  tag: string;
  score: number;
}

export type ReverseProvider = V020Provider | 'hf_space' | 'llm_api';

export interface HfReverseSettings {
  default_space_url: string;
  space_url: string;
  effective_space_url: string;
  is_custom_space: boolean;
  hf_token_configured: boolean;
  hf_token_hint?: string | null;
  last_checked?: string | null;
}

export interface HfReverseSettingsSaveRequest {
  space_url?: string;
  hf_token?: string;
  clear_token?: boolean;
  reset_defaults?: boolean;
}

export interface HfReverseTestResult {
  space_url: string;
  runtime_url: string;
  api_prefix: string;
  has_predict: boolean;
  checked_at: string;
}

export interface ReverseRequestInfo {
  model_key: string;
  model_label: string;
  tag_model_key?: string | null;
  tag_model_label?: string | null;
  output_style: ReverseStyle;
  workflow_binding?: ReverseBinding | null;
  extra_instruction?: string;
  wd14_general_threshold?: number;
  wd14_character_threshold?: number;
  wd14_general_mcut?: boolean;
  wd14_character_mcut?: boolean;
  wd14_keep_rating?: boolean;
  wd14_replace_underscores?: boolean;
  source_summary?: {
    source_kind: 'upload' | 'url' | 'asset';
    source_host?: string;
    orig_width: number;
    orig_height: number;
    retained?: boolean;
    has_thumbnail?: boolean;
  };
  target_mode: 'create_new' | 'reuse_instance' | 'hf_space' | 'llm_api';
  effective_spec: GpuSpecKey;
  borrowed_native: boolean;
  hf_space_url?: string | null;
  hf_space_custom?: boolean;
  llm_provider_id?: string | null;
  llm_provider_version?: number | null;
  llm_provider_name?: string | null;
  llm_canonical_target?: string | null;
  llm_model?: string | null;
  llm_preset_id?: string | null;
  llm_preset_name?: string | null;
}

export interface ReverseResult {
  prompt_text: string;
  caption_text?: string | null;
  tags_text?: string | null;
  tag_model_key?: string | null;
  tag_model_label?: string | null;
  tag_engine?: string | null;
  engine?: string;
  model_key?: string;
  output_style?: ReverseStyle;
  format: 'text' | 'tags' | 'json' | 'dual';
  json_valid?: boolean | null;
  parsed_json?: unknown;
  tags?: ReverseTagItem[] | null;
  ratings?: ReverseRatingItem[] | null;
  candidate_floor?: number | null;
  general_candidate_floor?: number | null;
  character_candidate_floor?: number | null;
  effective_general_threshold?: number | null;
  effective_character_threshold?: number | null;
  general_mcut_applied?: boolean;
  character_mcut_applied?: boolean;
  candidates_truncated?: boolean;
  empty_at_threshold?: boolean;
  inference_seconds?: number;
  thinking?: string | null;
  usage?: { prompt_tokens?: number; completion_tokens?: number; total_tokens?: number } | null;
  llm_provider_name?: string | null;
  llm_model?: string | null;
  llm_preset_id?: string | null;
  llm_preset_name?: string | null;
  truncated?: boolean;
}

export function reverseJobThumbnailUrl(jobId: string): string {
  return `/api/gpu/reverse/jobs/${encodeURIComponent(jobId)}/thumbnail`;
}

export interface ReverseModel {
  model_key: string;
  label: string;
  family: 'wd14' | 'joycaption' | 'qwen_vl' | 'llm_api';
  engine?: string;
  min_compute?: string;
  min_vram_gb?: number;
  output_styles: ReverseStyle[];
}

export interface ReverseCatalog {
  models: ReverseModel[];
  specs: {
    key: GpuSpecKey;
    name?: string;
    hourly_rate?: number | null;
    rate_source?: RateSource;
    rate_sample_count?: number;
    rate_stale_window?: boolean;
    rate_latest_local_date?: string | null;
    eligible_models: string[];
  }[];
  spec_error?: string | null;
  hf_space?: HfReverseSettings;
  llm_vision_providers?: {
    id: string;
    name: string;
    version: number;
    canonical_target: string;
    model: string;
    supports_vision: boolean;
    state: string;
  }[];
  llm_defaults?: {
    default_vision_provider_id?: string | null;
    default_reverse_preset_id?: string | null;
    image_max_edge?: number;
  };
  llm_reverse_max_edge?: number;
}

export interface ReverseStage {
  staged_image_id: string;
  orig_width: number;
  orig_height: number;
  expires_at: number;
  thumbnail: string;
  embedded_prompt: { detected: boolean; prompt_text?: string; format?: string };
}

export interface ReverseSelection {
  model_key: string;
  tag_model_key?: string | null;
  provider: ReverseProvider;
  compute_spec: GpuSpecKey | null;
  account_id: string | null;
  account_selection_strategy?: 'smart' | 'round_robin' | 'max_balance' | 'idle_first' | null;
  lifecycle: 'save' | 'smart' | 'retain';
  retain_idle_minutes: number;
  max_runtime_minutes: number;
  llm_provider_id?: string | null;
  llm_preset_id?: string | null;
  expected_provider_version?: number | null;
  expected_target?: string | null;
  expected_model?: string | null;
}

export interface ReverseTarget {
  target_mode: ReverseRequestInfo['target_mode'];
  target_instance_id?: string;
  instance_pool: 'creation' | 'native' | 'hf_space' | 'llm_api';
  instance_label?: string;
  effective_spec?: GpuSpecKey;
  hourly_rate?: number | null;
  rate_source?: RateSource;
  rate_sample_count?: number;
  rate_stale_window?: boolean;
  rate_latest_local_date?: string | null;
  idle_deadline_at?: number | null;
  spec_relation?: 'match' | 'upgrade' | 'downgrade';
  cached_model_hit?: boolean;
  space_url?: string;
  is_custom_space?: boolean;
  hf_token_configured?: boolean;
  llm_provider_id?: string | null;
  llm_provider_version?: number | null;
  llm_provider_name?: string | null;
  llm_canonical_target?: string | null;
  llm_model?: string | null;
  effective_max_edge?: number;
  selectable: boolean;
  reason?: string;
  warning?: string;
  will_shorten_lifetime?: boolean;
  shortening_reasons?: string[];
}

export interface ReversePreview {
  create_new: ReverseTarget;
  reusable_instances: ReverseTarget[];
}

export interface ReverseSubmission extends ReverseSelection {
  staged_image_id: string;
  output_style: ReverseStyle;
  target_mode: ReverseTarget['target_mode'];
  target_instance_id: string | null;
  expected_space_url?: string;
  confirm_lifetime_shortening: boolean;
  workflow_id?: string;
  workflow_version?: string | number;
  extra_instruction: string;
  wd14_general_threshold: number;
  wd14_character_threshold: number;
  wd14_general_mcut?: boolean;
  wd14_character_mcut?: boolean;
  wd14_keep_rating: boolean;
  wd14_replace_underscores: boolean;
}

export interface GpuJobSummaryReverseRequest {
  model_key?: string;
  model_label?: string;
  tag_model_label?: string | null;
  output_style?: ReverseStyle;
  target_mode?: ReverseRequestInfo['target_mode'];
  effective_spec?: GpuSpecKey;
  borrowed_native?: boolean;
  hf_space_custom?: boolean;
  source_summary?: {
    has_thumbnail?: boolean;
  };
}

export interface ReverseNativeSession {
  id: string;
  state: string;
  gpu_label: string;
  started_at: number;
  ended_at?: number;
  actual_cu?: number | null;
  estimated_cu?: number | null;
}

/** Structural reverse job response compatible with GpuJob without importing gpu-api. */
export type ReverseJobRecord = {
  id: string;
  job_id?: string;
  job_kind?: string;
  state?: string;
  provider?: ReverseProvider;
  reverse_request?: ReverseRequestInfo;
  reverse_result?: ReverseResult;
  created_at?: string;
  updated_at?: string;
};

export const REVERSE_STYLE_LABELS: Record<ReverseStyle, string> = {
  english_detailed: '详细英文',
  english_concise: '简洁英文',
  danbooru_tags: 'Danbooru 标签',
  chinese_detailed: '详细中文',
  workflow_json: '工作流 JSON',
};

export function formatReverseModelLabel(request?: ReverseRequestInfo | GpuJobSummaryReverseRequest | null): string {
  if (!request) return '图片反推';
  const modelLabel = request.model_label || '图片反推';
  if (
    'tag_model_key' in request
    && request.tag_model_key
    && request.tag_model_key !== request.model_key
    && request.tag_model_label
  ) {
    return `${modelLabel} + ${request.tag_model_label}`;
  }
  if (!('tag_model_key' in request) && request.tag_model_label && request.tag_model_label !== modelLabel) {
    return `${modelLabel} + ${request.tag_model_label}`;
  }
  return modelLabel;
}

export function formatReverseStyleLabel(request?: ReverseRequestInfo | GpuJobSummaryReverseRequest | null): string {
  if (!request || !request.output_style) return '';
  const base = REVERSE_STYLE_LABELS[request.output_style] || request.output_style;
  const hasTagModel = ('tag_model_key' in request && Boolean(request.tag_model_key)) || Boolean(request.tag_model_label);
  return hasTagModel ? `${base} + Danbooru 标签` : base;
}

export const getReverseCatalog = (
  provider: ReverseProvider,
  accountId: string,
  signal?: AbortSignal,
  accountSelectionStrategy?: string,
) =>
  apiFetch<ReverseCatalog>(
    `/api/gpu/reverse/catalog?${new URLSearchParams({
      provider,
      ...(accountId ? { account_id: accountId } : {}),
      ...(!accountId && accountSelectionStrategy ? { account_selection_strategy: accountSelectionStrategy } : {}),
    })}`,
    { signal },
    45000,
  );

export const stageReverseImage = (
  source: File | { source_kind: 'url'; url: string } | { source_kind: 'asset'; asset_id: string },
) => {
  if (source instanceof File) {
    const form = new FormData();
    form.append('image', source, source.name || fallbackImageFilename(source.type));
    return apiFetch<ReverseStage>('/api/gpu/reverse/stage', { method: 'POST', body: form }, 45000);
  }
  return apiFetch<ReverseStage>('/api/gpu/reverse/stage', apiPost(source), 45000);
};

export const deleteReverseStage = (id: string) =>
  apiFetch<{ deleted: boolean }>(`/api/gpu/reverse/stage/${encodeURIComponent(id)}`, { method: 'DELETE' });

export const previewReverseJob = (body: ReverseSelection) =>
  apiFetch<ReversePreview>('/api/gpu/reverse/preview', apiPost(body), 60000);

export const createReverseJob = <T = ReverseJobRecord>(body: ReverseSubmission, key: string) =>
  apiFetch<T>('/api/gpu/reverse/jobs', apiWrite('POST', body, key), 60000);

export const getReverseNativeSession = (jobId: string) =>
  apiFetch<ReverseNativeSession>(`/api/gpu/reverse/jobs/${encodeURIComponent(jobId)}/native-session`);

export const getHfReverseSettings = () =>
  apiFetch<HfReverseSettings>('/api/settings/reverse-hf-space', { cache: 'no-store' });

export const saveHfReverseSettings = (body: HfReverseSettingsSaveRequest) =>
  apiFetch<HfReverseSettings>('/api/settings/reverse-hf-space', {
    method: 'PUT',
    body: JSON.stringify(body),
  });

export const testHfReverseSettings = (body?: { space_url?: string; hf_token?: string; clear_token?: boolean }) =>
  apiFetch<HfReverseTestResult>('/api/settings/reverse-hf-space/test', apiPost(body || {}), 30000);
