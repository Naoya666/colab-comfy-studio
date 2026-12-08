import { apiFetch } from './gpu-api';

export type NativeFormFieldKind =
  | 'prompt_positive'
  | 'prompt_negative'
  | 'image'
  | 'seed'
  | 'int'
  | 'float'
  | 'bool'
  | 'select'
  | 'text'
  | 'textarea';

export type NativeFormField = {
  key: string;
  node_id: string;
  class_type: string;
  node_title: string;
  input_name: string;
  label: string;
  kind: NativeFormFieldKind;
  default: unknown;
  section: 'prompt' | 'image' | 'size' | 'sampler' | 'lora' | 'custom' | 'params';
  min?: number;
  max?: number;
  step?: number;
  options?: string[];
  pinned?: boolean;
};

export type NativeAvailableInput = {
  node_id: string;
  class_type: string;
  node_title: string;
  input_name: string;
  kind: string;
  default: unknown;
  already_exposed: boolean;
};

export type NativeCustomFormFieldSpec = {
  node_id: string;
  input_name: string;
  label?: string;
  kind?: string;
};

export type NativeCreateSchemaResponse = {
  runnable: boolean;
  format: 'api' | 'ui';
  source: 'comfy' | 'warmup';
  path: string;
  source_origin: string;
  node_count: number;
  reason?: string;
  fields: NativeFormField[];
  available_inputs: NativeAvailableInput[];
  custom_fields: NativeCustomFormFieldSpec[];
  display_name?: string | null;
  description?: string | null;
  category?: string | null;
  cover_asset_id?: string | null;
  llm_prompt_notes?: string | null;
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
};

export type NativeCreateSubmitResponse = {
  client_id: string;
  source: 'comfy' | 'warmup';
  path: string;
  items: NativeCreateSubmittedItem[];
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
