import { apiFetch } from './gpu-api';
import type { WorkflowPrefsResponse } from './native-model-prep';
import type { WorkspaceOverview, WorkspaceWorkflowItem } from './native-workspace';

export type NativeWorkflowContentResponse = {
  source: 'comfy' | 'archived' | 'warmup';
  path: string;
  source_origin?: 'live_comfy' | 'drive' | string;
  workflow: Record<string, unknown>;
  is_ui_graph: boolean;
  is_api_graph: boolean;
  drive_account_id?: string | null;
};

export type FetchNativeWorkflowUrlResponse = {
  kind: 'json' | 'png';
  format: 'ui' | 'api' | 'both';
  workflow: Record<string, unknown>;
  ui_graph?: Record<string, unknown> | null;
  api_graph?: Record<string, unknown> | null;
  source_name?: string | null;
  source_host?: string | null;
  note?: string | null;
  warnings: string[];
  preview_data_url?: string | null;
};

export type NativeWorkflowImportTarget = 'comfy' | 'warmup';

export type NativeWorkflowImportMetadata = {
  display_name?: string | null;
  description?: string | null;
  category?: string | null;
  cover_asset_id?: string | null;
  llm_prompt_notes?: string | null;
  favorite?: boolean;
  hidden?: boolean;
};

export type NativeWorkflowImportRequest = {
  path: string;
  workflow: Record<string, unknown>;
  target?: NativeWorkflowImportTarget;
  overwrite?: boolean;
  convert_api_to_canvas?: boolean;
  metadata?: NativeWorkflowImportMetadata;
};

export type NativeWorkflowImportResponse = {
  mode: 'online' | 'offline';
  source: NativeWorkflowImportTarget;
  path: string;
  converted_to_canvas?: boolean;
  size_bytes?: number;
  drive_account_id?: string | null;
  file_id?: string;
  prefs?: WorkflowPrefsResponse;
};

export type NativeWorkflowPrefItemPatch = {
  source: 'comfy' | 'warmup';
  path: string;
  category?: string | null;
  hidden?: boolean;
  favorite?: boolean;
  display_name?: string | null;
  description?: string | null;
  cover_asset_id?: string | null;
  llm_prompt_notes?: string | null;
  form_fields?: Array<{
    node_id: string;
    input_name: string;
    label?: string;
    kind?: string;
  }>;
};

export type NativeWorkflowPrefsPatchRequest = {
  account_id?: string;
  add_category?: string;
  rename_category?: { from: string; to: string };
  delete_category?: string;
  reorder_categories?: string[];
  items?: NativeWorkflowPrefItemPatch[];
};

export type NativeWorkflowWorkspaceActionRequest = {
  action: 'archive' | 'restore' | 'trash';
  workflows: Array<{ source: string; path: string }>;
  linked_plugins?: string[];
};

export type PendingNativeWorkflowImport = {
  token: string;
  filename: string;
  workflow: Record<string, unknown>;
  isApiOnly: boolean;
  sourceHint?: string;
  thumbUrl?: string;
  suggestedTitle?: string;
};

export async function getNativeWorkspaceOverview(refresh = false, signal?: AbortSignal): Promise<WorkspaceOverview> {
  const qs = refresh ? '?refresh=1' : '';
  return apiFetch<WorkspaceOverview>(`/api/gpu/native/workspace/overview${qs}`, { signal });
}

export async function getNativeWorkflowPrefs(signal?: AbortSignal): Promise<WorkflowPrefsResponse> {
  return apiFetch<WorkflowPrefsResponse>('/api/gpu/native/workflow-prefs', { signal });
}

export async function patchNativeWorkflowPrefs(patch: NativeWorkflowPrefsPatchRequest): Promise<WorkflowPrefsResponse> {
  return apiFetch<WorkflowPrefsResponse>('/api/gpu/native/workflow-prefs', {
    method: 'PATCH',
    body: JSON.stringify(patch),
  });
}

export async function getNativeWorkflowContent(
  source: 'comfy' | 'archived' | 'warmup',
  path: string,
  signal?: AbortSignal,
): Promise<NativeWorkflowContentResponse> {
  const qs = new URLSearchParams({ source, path }).toString();
  return apiFetch<NativeWorkflowContentResponse>(`/api/gpu/native/workflows/content?${qs}`, { signal });
}

export async function fetchNativeWorkflowUrl(url: string): Promise<FetchNativeWorkflowUrlResponse> {
  return apiFetch<FetchNativeWorkflowUrlResponse>('/api/gpu/native/workflows/fetch-url', {
    method: 'POST',
    body: JSON.stringify({ url }),
  });
}

export async function importNativeWorkflow(payload: NativeWorkflowImportRequest): Promise<NativeWorkflowImportResponse> {
  return apiFetch<NativeWorkflowImportResponse>('/api/gpu/native/workflows/import', {
    method: 'POST',
    body: JSON.stringify(payload),
  });
}

export async function runNativeWorkspaceWorkflowAction(
  payload: NativeWorkflowWorkspaceActionRequest,
): Promise<Record<string, unknown>> {
  return apiFetch<Record<string, unknown>>('/api/gpu/native/workspace/workflows/action', {
    method: 'POST',
    body: JSON.stringify(payload),
  });
}

/** Map workspace workflow source to the preference key source (archived shares comfy prefs). */
export function nativeWorkflowPrefSource(source: WorkspaceWorkflowItem['source']): 'comfy' | 'warmup' {
  return source === 'warmup' ? 'warmup' : 'comfy';
}

/** Build the canonical workflow preference key (`comfy:<path>` or `warmup:<path>`). */
export function nativeWorkflowPrefKey(item: Pick<WorkspaceWorkflowItem, 'source' | 'path'>): string {
  return `${nativeWorkflowPrefSource(item.source)}:${item.path}`;
}

/** Human-friendly workflow title: prefers custom display_name, falls back to filename stem. */
export function nativeWorkflowTitle(item: Pick<WorkspaceWorkflowItem, 'path' | 'display_name'>): string {
  const custom = (item.display_name || '').trim();
  if (custom) return custom;
  const leaf = item.path.split('/').pop() || item.path;
  return leaf.replace(/\.json$/i, '') || leaf;
}

export type CoverTone =
  | 'krea'
  | 'moss'
  | 'anima'
  | 'illustrious'
  | 'flux'
  | 'sdxl'
  | 'upscale'
  | 'video'
  | 'default';

/** Pick a tasteful cover fallback tone from category or filename keywords. */
export function nativeCoverTone(category?: string | null, path?: string): CoverTone {
  const haystack = `${category || ''} ${path || ''}`.toLowerCase();
  if (/krea|z-image|zimage|qwen/.test(haystack)) return 'krea';
  if (/moss|pony|nunchaku/.test(haystack)) return 'moss';
  if (/anima|anime|二次元|动漫/.test(haystack)) return 'anima';
  if (/illustrious|noob|wai|ilxl/.test(haystack)) return 'illustrious';
  if (/flux|kontext|chroma|klein/.test(haystack)) return 'flux';
  if (/sdxl|sd3|sd15|sd1\.5/.test(haystack)) return 'sdxl';
  if (/upscale|seedvr|超分|放大|精修|detail/.test(haystack)) return 'upscale';
  if (/wan|video|ltx|hunyuan|i2v|t2v|视频/.test(haystack)) return 'video';
  return 'default';
}

/** Build a short 1-3 character initial monogram for workflows without a cover image. */
export function nativeCoverInitial(title: string, category?: string | null): string {
  const source = (category || title || 'WF').trim();
  const asciiWords = source.match(/[A-Za-z0-9]+/g);
  if (asciiWords && asciiWords.length > 0) {
    const first = asciiWords[0];
    if (first.length <= 4) return first.toUpperCase();
    return first.slice(0, 3).toUpperCase();
  }
  return Array.from(source).slice(0, 2).join('') || 'WF';
}

/** Detect whether a JSON object looks like a ComfyUI UI canvas workflow (`nodes: [...]`). */
export function isUiWorkflowGraph(value: unknown): value is Record<string, unknown> {
  if (!value || typeof value !== 'object' || Array.isArray(value)) return false;
  const rec = value as Record<string, unknown>;
  return Array.isArray(rec.nodes);
}

/** Detect whether a JSON object looks like a ComfyUI API prompt graph (`{ "1": { class_type, inputs } }`). */
export function isApiPromptGraph(value: unknown): value is Record<string, unknown> {
  if (!value || typeof value !== 'object' || Array.isArray(value)) return false;
  const entries = Object.values(value as Record<string, unknown>);
  if (!entries.length) return false;
  return entries.every(
    (entry) =>
      Boolean(entry)
      && typeof entry === 'object'
      && !Array.isArray(entry)
      && typeof (entry as Record<string, unknown>).class_type === 'string'
      && Boolean((entry as Record<string, unknown>).inputs)
      && typeof (entry as Record<string, unknown>).inputs === 'object',
  );
}

/** Normalize a user-supplied filename to a safe `.json` path for Native ComfyUI import. */
export function normalizeImportFilename(raw: string): string {
  const cleaned = raw
    .trim()
    .replace(/\\/g, '/')
    .replace(/^\/+|\/+$/g, '')
    .replace(/\.(png|webp|jpg|jpeg)$/i, '')
    .replace(/\.\./g, '_');
  if (!cleaned) return '';
  return cleaned.toLowerCase().endsWith('.json') ? cleaned : `${cleaned}.json`;
}
