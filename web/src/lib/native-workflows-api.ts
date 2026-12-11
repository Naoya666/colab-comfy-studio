import { apiFetch } from './gpu-api';
import type { WorkflowPrefsResponse } from './native-model-prep';
import type { WorkspaceOverview, WorkspaceWorkflowItem } from './native-workspace';
import type { ExtractedWorkflow } from './png-workflow';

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
  format: 'ui' | 'api' | 'both' | 'parameters';
  workflow?: Record<string, unknown> | null;
  ui_graph?: Record<string, unknown> | null;
  api_graph?: Record<string, unknown> | null;
  extraction?: ExtractedWorkflow | null;
  file_size?: number | null;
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
  preset_id?: string | null;
  favorite?: boolean;
  hidden?: boolean;
};

export type NativeWorkflowImportRequest = {
  path: string;
  workflow: Record<string, unknown>;
  api_workflow?: Record<string, unknown> | null;
  bind_api?: boolean;
  target?: NativeWorkflowImportTarget;
  overwrite?: boolean;
  convert_api_to_canvas?: boolean;
  metadata?: NativeWorkflowImportMetadata;
};

export type NativeWorkflowImportResponse = {
  mode: 'online' | 'offline';
  source: NativeWorkflowImportTarget;
  path: string;
  bound_api_path?: string | null;
  converted_to_canvas?: boolean;
  size_bytes?: number;
  drive_account_id?: string | null;
  file_id?: string;
  prefs?: WorkflowPrefsResponse;
};

export type BindNativeWorkflowApiRequest = {
  canvas_path: string;
  api_workflow?: Record<string, unknown>;
  api_path?: string;
  warmup_path?: string;
  use_captured?: boolean;
  source_asset_id?: string;
  cover_asset_id?: string;
  set_cover_if_empty?: boolean;
};

export type BindNativeWorkflowApiResponse = {
  canvas_path: string;
  bound_api_path: string;
  mode: 'online' | 'offline' | 'existing';
  bound_api_updated_at?: number | null;
  cover_assigned?: boolean;
  cover_asset_id?: string | null;
};

export type NativeOutputWorkflowResponse = {
  file_id: string;
  filename: string;
  mime: string;
  workflow_key?: string | null;
  workflow_title?: string | null;
  has_api_graph: boolean;
  api_graph?: Record<string, unknown> | null;
  api_node_count: number;
  has_ui_graph: boolean;
  ui_graph?: Record<string, unknown> | null;
  ui_node_count: number;
};

export type UnbindNativeWorkflowApiResponse = {
  canvas_path: string;
  unbound: boolean;
  previous_api_path?: string | null;
  deleted_warmup_file?: boolean;
};

export type ExportTavernTemplateResponse = {
  workflow_key: string;
  workflow_title: string;
  filename: string;
  template: Record<string, unknown>;
  replaced: string[];
  missing: string[];
  drive_account_id?: string | null;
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
  items: Array<{ source: string; path: string }>;
  overwrite?: boolean;
  also_plugins?: {
    action: 'disable' | 'remove';
    paths: string[];
    force_in_use?: boolean;
  };
  account_id?: string;
};

export type PendingNativeWorkflowImport = {
  token: string;
  filename: string;
  workflow: Record<string, unknown>;
  apiWorkflow?: Record<string, unknown> | null;
  extracted?: ExtractedWorkflow | null;
  isApiOnly: boolean;
  sourceHint?: string;
  thumbUrl?: string;
  suggestedTitle?: string;
};

const OVERVIEW_STORAGE_KEY = 'studio-native-workspace-overview-v1';
const OVERVIEW_STORAGE_MAX_AGE_MS = 24 * 60 * 60 * 1000;

let _memoryOverview: WorkspaceOverview | null = null;
let _inflightOverview: Promise<WorkspaceOverview> | null = null;

function readStoredOverview(): WorkspaceOverview | null {
  if (typeof window === 'undefined' || typeof window.localStorage === 'undefined') return null;
  try {
    const raw = window.localStorage.getItem(OVERVIEW_STORAGE_KEY);
    if (!raw) return null;
    const parsed = JSON.parse(raw) as { savedAt?: number; data?: WorkspaceOverview };
    if (!parsed || typeof parsed.savedAt !== 'number' || !parsed.data || typeof parsed.data !== 'object') {
      return null;
    }
    if (Date.now() - parsed.savedAt > OVERVIEW_STORAGE_MAX_AGE_MS) {
      return null;
    }
    if (!parsed.data.workflows) return null;
    return parsed.data;
  } catch {
    return null;
  }
}

function writeStoredOverview(data: WorkspaceOverview): void {
  if (typeof window === 'undefined' || typeof window.localStorage === 'undefined') return;
  try {
    window.localStorage.setItem(
      OVERVIEW_STORAGE_KEY,
      JSON.stringify({ savedAt: Date.now(), data }),
    );
  } catch {
    /* ignore storage quota or private-mode errors */
  }
}

/** Return the most recent cached WorkspaceOverview (in-memory or localStorage) for instant initial render. */
export function peekCachedWorkspaceOverview(): WorkspaceOverview | null {
  if (_memoryOverview) return _memoryOverview;
  const stored = readStoredOverview();
  if (stored) _memoryOverview = stored;
  return stored;
}

/** Clear client-side cached WorkspaceOverview (e.g. on logout). */
export function clearCachedWorkspaceOverview(): void {
  _memoryOverview = null;
  _inflightOverview = null;
  if (typeof window !== 'undefined' && typeof window.localStorage !== 'undefined') {
    try {
      window.localStorage.removeItem(OVERVIEW_STORAGE_KEY);
    } catch {
      /* ignore */
    }
  }
}

export async function getNativeWorkspaceOverview(refresh = false, signal?: AbortSignal): Promise<WorkspaceOverview> {
  if (!refresh && !signal && _inflightOverview) {
    return _inflightOverview;
  }
  const qs = refresh ? '?refresh=1' : '';
  const req = apiFetch<WorkspaceOverview>(`/api/gpu/native/workspace/overview${qs}`, { signal }).then((data) => {
    _memoryOverview = data;
    writeStoredOverview(data);
    return data;
  });
  if (!refresh && !signal) {
    _inflightOverview = req.finally(() => {
      if (_inflightOverview === req) _inflightOverview = null;
    });
    return _inflightOverview;
  }
  return req;
}

export async function getNativeWorkflowPrefs(signal?: AbortSignal): Promise<WorkflowPrefsResponse> {
  return apiFetch<WorkflowPrefsResponse>('/api/gpu/native/workflow-prefs', { signal });
}

export async function patchNativeWorkflowPrefs(patch: NativeWorkflowPrefsPatchRequest): Promise<WorkflowPrefsResponse> {
  const res = await apiFetch<WorkflowPrefsResponse>('/api/gpu/native/workflow-prefs', {
    method: 'PATCH',
    body: JSON.stringify(patch),
  });
  return res;
}

export async function getNativeWorkflowContent(
  source: 'comfy' | 'archived' | 'warmup',
  path: string,
  signal?: AbortSignal,
): Promise<NativeWorkflowContentResponse> {
  const qs = new URLSearchParams({ source, path }).toString();
  return apiFetch<NativeWorkflowContentResponse>(`/api/gpu/native/workflows/content?${qs}`, { signal });
}

export async function fetchNativeWorkflowUrl(
  url: string,
  options?: { allowPreview?: boolean },
): Promise<FetchNativeWorkflowUrlResponse> {
  return apiFetch<FetchNativeWorkflowUrlResponse>('/api/gpu/native/workflows/fetch-url', {
    method: 'POST',
    body: JSON.stringify({
      url,
      ...(options?.allowPreview ? { allow_preview: true } : {}),
    }),
  });
}

export async function importNativeWorkflow(payload: NativeWorkflowImportRequest): Promise<NativeWorkflowImportResponse> {
  const res = await apiFetch<NativeWorkflowImportResponse>('/api/gpu/native/workflows/import', {
    method: 'POST',
    body: JSON.stringify(payload),
  });
  _memoryOverview = null;
  return res;
}

export async function getNativeOutputWorkflow(
  fileId: string,
  signal?: AbortSignal,
): Promise<NativeOutputWorkflowResponse> {
  return apiFetch<NativeOutputWorkflowResponse>(
    `/api/gpu/native/outputs/${encodeURIComponent(fileId)}/workflow`,
    { signal },
  );
}

export async function bindNativeWorkflowApi(payload: BindNativeWorkflowApiRequest): Promise<BindNativeWorkflowApiResponse> {
  const res = await apiFetch<BindNativeWorkflowApiResponse>('/api/gpu/native/workflows/bind-api', {
    method: 'POST',
    body: JSON.stringify(payload),
  });
  _memoryOverview = null;
  return res;
}

export async function unbindNativeWorkflowApi(
  canvasPath: string,
  deleteWarmupFile = false,
): Promise<UnbindNativeWorkflowApiResponse> {
  const qs = new URLSearchParams({
    canvas_path: canvasPath,
    ...(deleteWarmupFile ? { delete_warmup_file: 'true' } : {}),
  }).toString();
  const res = await apiFetch<UnbindNativeWorkflowApiResponse>(`/api/gpu/native/workflows/bind-api?${qs}`, {
    method: 'DELETE',
  });
  _memoryOverview = null;
  return res;
}

export async function exportNativeWorkflowTavern(
  source: 'comfy' | 'warmup',
  path: string,
  includeFixedPrompts = true,
): Promise<ExportTavernTemplateResponse> {
  const qs = new URLSearchParams({
    source,
    path,
    include_fixed_prompts: includeFixedPrompts ? 'true' : 'false',
  }).toString();
  return apiFetch<ExportTavernTemplateResponse>(`/api/gpu/native/workflows/export-tavern?${qs}`);
}

export async function runNativeWorkspaceWorkflowAction(
  payload: NativeWorkflowWorkspaceActionRequest,
): Promise<Record<string, unknown>> {
  const res = await apiFetch<Record<string, unknown>>('/api/gpu/native/workspace/workflows/action', {
    method: 'POST',
    body: JSON.stringify(payload),
  });
  _memoryOverview = null;
  return res;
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

/** Encode a Drive native output file ID for workflow/preset cover_asset_id storage. */
export function nativeCoverAssetId(fileId: string): string {
  const cleaned = fileId.trim();
  if (!cleaned) return '';
  return cleaned.startsWith('native:') ? cleaned : `native:${cleaned}`;
}

/** Resolve a workflow/preset cover_asset_id to an image URL (supports Drive native outputs and legacy local assets). */
export function nativeWorkflowCoverUrl(coverAssetId?: string | null, thumb = true): string | null {
  const raw = typeof coverAssetId === 'string' ? coverAssetId.trim() : '';
  if (!raw) return null;
  if (raw.startsWith('native:')) {
    const fileId = raw.slice('native:'.length).trim();
    if (!fileId) return null;
    return `/api/gpu/native/outputs/${encodeURIComponent(fileId)}/${thumb ? 'thumbnail' : 'content'}`;
  }
  return `/api/assets/${encodeURIComponent(raw)}/${thumb ? 'thumbnail' : 'download'}`;
}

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

export type BuiltinNativePresetModel = {
  category: string;
  name: string;
  label: string;
  approx_gb: number;
  url?: string | null;
};

export type BuiltinNativePreset = {
  id: string;
  tier: 'core' | 'advanced';
  category: 'image' | 'video' | 'upscale';
  category_label: string;
  title: string;
  subtitle: string;
  description: string;
  recommended_gpu: string;
  tags: string[];
  default_path: string;
  default_category: string;
  node_count: number;
  model_count: number;
  total_approx_gb: number;
  models: BuiltinNativePresetModel[];
  installed: boolean;
  installed_source?: 'comfy' | 'warmup' | null;
  installed_path?: string | null;
};

export type ListNativePresetsResponse = {
  presets: BuiltinNativePreset[];
  drive_account_id?: string | null;
};

export type ImportNativePresetResponse = NativeWorkflowImportResponse & {
  preset_id: string;
  title: string;
};

export async function listNativePresets(signal?: AbortSignal): Promise<ListNativePresetsResponse> {
  return apiFetch<ListNativePresetsResponse>('/api/gpu/native/presets', { signal }, 20000);
}

export async function importNativePreset(
  presetId: string,
  body?: {
    path?: string;
    overwrite?: boolean;
    target?: 'comfy' | 'warmup';
    category?: string;
    account_id?: string;
  },
): Promise<ImportNativePresetResponse> {
  return apiFetch<ImportNativePresetResponse>(
    `/api/gpu/native/presets/${encodeURIComponent(presetId)}/import`,
    {
      method: 'POST',
      body: JSON.stringify(body || {}),
    },
    60000,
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
