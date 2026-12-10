import { apiFetch } from './gpu-api';
import type { FixedPromptConfig } from './fixed-prompts';

export type NativeFormFieldKind =
  | 'prompt_positive'
  | 'prompt_negative'
  | 'image'
  | 'video'
  | 'seed'
  | 'int'
  | 'float'
  | 'bool'
  | 'select'
  | 'text'
  | 'textarea';

export type NativeVideoProfile = {
  h3_mode: 'keyframes' | 'continue' | 'ref' | null;
  has_load_video: boolean;
  has_save_video: boolean;
  seedvr2_video: boolean;
  default_fps: number | null;
  max_keyframes: number;
  max_ref_images: number;
};

export type NativeFormField = {
  key: string;
  node_id: string;
  class_type: string;
  node_title: string;
  input_name: string;
  label: string;
  kind: NativeFormFieldKind;
  default: unknown;
  section: 'prompt' | 'image' | 'video' | 'size' | 'options' | 'sampler' | 'lora' | 'custom' | 'params';
  min?: number;
  max?: number;
  step?: number;
  options?: string[];
  option_labels?: Record<string, string>;
  quick_values?: number[];
  visible_when?: { key: string; equals: unknown };
  optional?: boolean;
  virtual?: string;
  tooltip?: string;
  pinned?: boolean;
  is_json?: boolean;
  image_role?: 'image' | 'mask';
  mask_mode?: 'bw_image' | 'alpha';
  base_image_key?: string;
};

export type NativeAvailableInput = {
  node_id: string;
  class_type: string;
  node_title: string;
  input_name: string;
  kind: string;
  default: unknown;
  already_exposed: boolean;
  category?: 'model' | 'param';
  options?: string[];
};

export type NativeCustomFormFieldSpec = {
  node_id: string;
  input_name: string;
  label?: string;
  kind?: string;
};

export type NativeWorkflowPreset = {
  id: string;
  name: string;
  starred: boolean;
  cover_asset_id?: string | null;
  include_main_prompt?: boolean;
  values: Record<string, unknown>;
  fixed_prompts?: FixedPromptConfig | null;
  created_at?: number | null;
  updated_at?: number | null;
};

export type NativeCreateSchemaResponse = {
  runnable: boolean;
  format: 'api' | 'ui';
  source: 'comfy' | 'warmup';
  path: string;
  source_origin: string;
  node_count: number;
  bound_api_path?: string | null;
  bound_api_stale?: boolean;
  canvas_captured_api_available?: boolean;
  reason?: string;
  paired_api_workflow?: { source: 'warmup' | 'comfy'; path: string } | null;
  fields: NativeFormField[];
  available_inputs: NativeAvailableInput[];
  video_profile?: NativeVideoProfile | null;
  custom_fields: NativeCustomFormFieldSpec[];
  fixed_prompts?: FixedPromptConfig | null;
  presets?: NativeWorkflowPreset[];
  object_info_source?: 'live' | 'cache' | 'none';
  display_name?: string | null;
  description?: string | null;
  category?: string | null;
  cover_asset_id?: string | null;
  llm_prompt_notes?: string | null;
  preset_id?: string | null;
};

export type NativeCreateUploadResponse = {
  name: string;
  subfolder: string;
  type: string;
};

export type NativeCreateSubmittedItem = {
  prompt_id: string;
  number?: number | null;
  used_seed?: number | null;
  resolved_values: Record<string, unknown>;
  item_index?: number;
  title?: string;
};

export type NativeCreateSubmitResponse = {
  client_id: string;
  source: 'comfy' | 'warmup';
  path: string;
  items: NativeCreateSubmittedItem[];
};

export type NativeCreateBatchItemInput = {
  title?: string;
  values: Record<string, unknown>;
  batch_count?: number;
  randomize_seed?: boolean;
};

export type NativeCreateBatchFailedItem = {
  item_index: number;
  title?: string;
  error: string;
};

export type NativeCreateBatchSubmitResponse = {
  client_id: string;
  source: 'comfy' | 'warmup';
  path: string;
  items: NativeCreateSubmittedItem[];
  failed_items: NativeCreateBatchFailedItem[];
  partial: boolean;
};

export type NativeCreateOutputItem = {
  node_id: string;
  filename: string;
  subfolder: string;
  type: string;
  media_kind: 'image' | 'video' | 'audio';
  view_url: string;
};

export type NativeCreatePromptStatus = {
  state: 'queued' | 'running' | 'completed' | 'failed' | 'offline' | 'unknown';
  queue_position: number | null;
  error: string | null;
  outputs: NativeCreateOutputItem[];
};

export type NativeCreateStatusResponse = {
  online: boolean;
  items: Record<string, NativeCreatePromptStatus>;
};

export async function getNativeCreateSchema(
  source: 'comfy' | 'warmup',
  path: string,
  signal?: AbortSignal,
): Promise<NativeCreateSchemaResponse> {
  const qs = new URLSearchParams({ source, path }).toString();
  return apiFetch<NativeCreateSchemaResponse>(`/api/gpu/native/create/schema?${qs}`, { signal });
}

export async function uploadNativeCreateImageFile(file: File): Promise<NativeCreateUploadResponse> {
  const form = new FormData();
  form.append('file', file);
  return apiFetch<NativeCreateUploadResponse>(
    '/api/gpu/native/create/upload-image',
    { method: 'POST', body: form },
    30000,
  );
}

export async function uploadNativeCreateStudioAsset(studioAssetId: string): Promise<NativeCreateUploadResponse> {
  return apiFetch<NativeCreateUploadResponse>('/api/gpu/native/create/upload-image', {
    method: 'POST',
    body: JSON.stringify({ studio_asset_id: studioAssetId }),
  });
}

export async function uploadNativeCreateVideoFile(file: File): Promise<NativeCreateUploadResponse> {
  const form = new FormData();
  form.append('file', file);
  return apiFetch<NativeCreateUploadResponse>(
    '/api/gpu/native/create/upload-video',
    { method: 'POST', body: form },
    120000,
  );
}

export async function uploadNativeCreateVideoAsset(studioAssetId: string): Promise<NativeCreateUploadResponse> {
  return apiFetch<NativeCreateUploadResponse>(
    '/api/gpu/native/create/upload-video',
    {
      method: 'POST',
      body: JSON.stringify({ studio_asset_id: studioAssetId }),
    },
    120000,
  );
}

const PLACEHOLDER_INPUT_NAMES = new Set([
  'input_image.png',
  'input_mask.png',
  'input_first_frame.jpg',
  'input_ref_1.jpg',
  'input_ref_2.jpg',
  'input_ref_3.jpg',
  'source_clip.mp4',
  'example.png',
]);

export function buildNativeInputViewUrl(rawPath: string): string | null {
  const clean = String(rawPath || '').trim().replace(/^\/+/, '');
  if (!clean || PLACEHOLDER_INPUT_NAMES.has(clean.toLowerCase())) return null;
  const parts = clean.split('/').filter(Boolean);
  if (!parts.length) return null;
  const filename = parts.pop()!;
  const subfolder = parts.join('/');
  const qs = new URLSearchParams({ filename, subfolder, type: 'input' }).toString();
  return `/api/gpu/native/create/view?${qs}`;
}

export type NativeModelPrepItem = {
  category?: string;
  name?: string;
  state: 'ready' | 'downloading' | 'pending' | 'failed' | string;
  source?: string | null;
  host?: string | null;
  bytes?: number;
  total_bytes?: number;
  size?: number;
  error?: string | null;
  cache_hit?: boolean;
};

export type NativeModelPrepResult = {
  id?: string;
  state?: 'ready' | 'preparing' | 'failed' | 'partial_disk_limit' | string;
  skipped?: boolean;
  message?: string | null;
  models?: NativeModelPrepItem[];
};

export async function prepareNativeCreateModels(body: {
  source: 'comfy' | 'warmup';
  path: string;
  values: Record<string, unknown>;
}): Promise<NativeModelPrepResult> {
  return apiFetch<NativeModelPrepResult>(
    '/api/gpu/native/create/prepare',
    {
      method: 'POST',
      body: JSON.stringify(body),
    },
    30000,
  );
}

export async function getNativeModelPreparationStatus(
  ident: string,
  signal?: AbortSignal,
): Promise<NativeModelPrepResult> {
  return apiFetch<NativeModelPrepResult>(
    `/api/gpu/native/model-preparation/${encodeURIComponent(ident)}`,
    { signal },
    20000,
  );
}

export async function submitNativeCreate(body: {
  source: 'comfy' | 'warmup';
  path: string;
  values: Record<string, unknown>;
  batch_count?: number;
  randomize_seed?: boolean;
}): Promise<NativeCreateSubmitResponse> {
  return apiFetch<NativeCreateSubmitResponse>('/api/gpu/native/create/submit', {
    method: 'POST',
    body: JSON.stringify(body),
  });
}

export async function submitNativeCreateBatch(body: {
  source: 'comfy' | 'warmup';
  path: string;
  base_values?: Record<string, unknown>;
  items: NativeCreateBatchItemInput[];
  randomize_seed?: boolean;
  continue_on_error?: boolean;
}): Promise<NativeCreateBatchSubmitResponse> {
  return apiFetch<NativeCreateBatchSubmitResponse>(
    '/api/gpu/native/create/submit-batch',
    {
      method: 'POST',
      body: JSON.stringify(body),
    },
    120000,
  );
}

export async function getNativeCreateStatus(
  promptIds: string[],
  signal?: AbortSignal,
): Promise<NativeCreateStatusResponse> {
  const qs = new URLSearchParams({ prompt_ids: promptIds.join(',') }).toString();
  return apiFetch<NativeCreateStatusResponse>(`/api/gpu/native/create/status?${qs}`, { signal });
}

export async function interruptNativeCreate(): Promise<{ interrupted: boolean }> {
  return apiFetch<{ interrupted: boolean }>('/api/gpu/native/create/interrupt', {
    method: 'POST',
  });
}

export async function saveNativeCreateFixedPrompts(
  source: 'comfy' | 'warmup',
  path: string,
  fixedPrompts: FixedPromptConfig,
): Promise<{ source: string; path: string; fixed_prompts: FixedPromptConfig | null }> {
  return apiFetch('/api/gpu/native/create/fixed-prompts', {
    method: 'PUT',
    body: JSON.stringify({ source, path, fixed_prompts: fixedPrompts }),
  });
}

export async function createNativeCreatePreset(body: {
  source: 'comfy' | 'warmup';
  path: string;
  name: string;
  values: Record<string, unknown>;
  fixed_prompts?: FixedPromptConfig | null;
  include_main_prompt?: boolean;
  starred?: boolean;
  cover_asset_id?: string | null;
}): Promise<NativeWorkflowPreset> {
  return apiFetch<NativeWorkflowPreset>('/api/gpu/native/create/presets', {
    method: 'POST',
    body: JSON.stringify(body),
  });
}

export async function updateNativeCreatePreset(
  presetId: string,
  body: {
    source: 'comfy' | 'warmup';
    path: string;
    name?: string;
    values?: Record<string, unknown>;
    fixed_prompts?: FixedPromptConfig | null;
    include_main_prompt?: boolean;
    starred?: boolean;
    cover_asset_id?: string | null;
  },
): Promise<NativeWorkflowPreset> {
  return apiFetch<NativeWorkflowPreset>(`/api/gpu/native/create/presets/${encodeURIComponent(presetId)}`, {
    method: 'PATCH',
    body: JSON.stringify(body),
  });
}

export async function deleteNativeCreatePreset(
  presetId: string,
  source: 'comfy' | 'warmup',
  path: string,
): Promise<{ deleted: boolean; id: string }> {
  const qs = new URLSearchParams({ source, path }).toString();
  return apiFetch(`/api/gpu/native/create/presets/${encodeURIComponent(presetId)}?${qs}`, {
    method: 'DELETE',
  });
}
