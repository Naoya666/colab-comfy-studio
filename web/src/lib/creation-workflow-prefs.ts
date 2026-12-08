import type { GalleryAsset, GpuWorkflow } from './gpu-api';
import { assetUrl } from './gpu-api';
import { UPSCALE_WORKFLOW_KEYS, workflowTitle, workflowUsage } from './workflow-copy';

export interface CreationWorkflowPrefItem {
  family: string | null;
  hidden: boolean;
  favorite: boolean;
  cover_asset_id: string | null;
  cover_disabled: boolean;
  display_title: string | null;
  short_note: string | null;
  llm_prompt_notes?: string | null;
  last_used_at: number | null;
}

export interface CreationWorkflowPrefs {
  schema: number;
  families: string[];
  items: Record<string, CreationWorkflowPrefItem>;
  auto_covers: Record<string, string>;
}

export interface CreationWorkflowPrefItemPatch {
  workflow_key: string;
  family?: string | null;
  hidden?: boolean;
  favorite?: boolean;
  cover_asset_id?: string | null;
  cover_disabled?: boolean;
  display_title?: string | null;
  short_note?: string | null;
  llm_prompt_notes?: string | null;
  touch_used?: boolean;
}

export interface CreationWorkflowPrefsPatch {
  add_family?: string;
  rename_family?: { from: string; to: string };
  delete_family?: string;
  reorder_families?: string[];
  items?: CreationWorkflowPrefItemPatch[];
}

export type WorkflowPickerViewMode = 'card' | 'list';
export type WorkflowPickerSortMode = 'smart' | 'recent' | 'name';

export const DEFAULT_CREATION_FAMILIES = [
  'Krea2',
  'MOSS',
  'Anima',
  'Illustrious',
  'Flux',
  'SDXL',
  '超分修复',
  '视频',
] as const;

export const EMPTY_CREATION_WORKFLOW_PREFS: CreationWorkflowPrefs = {
  schema: 1,
  families: [...DEFAULT_CREATION_FAMILIES],
  items: {},
  auto_covers: {},
};

export const UNCATEGORIZED_FAMILY = '__uncategorized__';
export const ALL_FAMILY_FILTER = '__all__';
export const FAVORITE_FAMILY_FILTER = '__favorites__';
export const RECENT_FAMILY_FILTER = '__recent__';

const VIEW_MODE_STORAGE_KEY = 'ccs.create.wfPicker.viewMode';
const SORT_MODE_STORAGE_KEY = 'ccs.create.wfPicker.sortMode';

export function readPickerViewMode(): WorkflowPickerViewMode {
  try {
    const raw = window.localStorage.getItem(VIEW_MODE_STORAGE_KEY);
    return raw === 'list' ? 'list' : 'card';
  } catch {
    return 'card';
  }
}

export function writePickerViewMode(mode: WorkflowPickerViewMode): void {
  try {
    window.localStorage.setItem(VIEW_MODE_STORAGE_KEY, mode);
  } catch {
    // ignore storage errors
  }
}

export function readPickerSortMode(): WorkflowPickerSortMode {
  try {
    const raw = window.localStorage.getItem(SORT_MODE_STORAGE_KEY);
    return raw === 'recent' || raw === 'name' ? raw : 'smart';
  } catch {
    return 'smart';
  }
}

export function writePickerSortMode(mode: WorkflowPickerSortMode): void {
  try {
    window.localStorage.setItem(SORT_MODE_STORAGE_KEY, mode);
  } catch {
    // ignore storage errors
  }
}

type WorkflowSample = Pick<GpuWorkflow, 'workflow_key' | 'model_id' | 'title' | 'description' | 'manifest'>;

const FAMILY_PATTERNS: Array<{ canonical: string; regex: RegExp }> = [
  { canonical: 'Krea2', regex: /krea[\s_-]?2|krea2|\bkrea\b|dasiwa/i },
  { canonical: 'MOSS', regex: /\bmoss\b|moss[\s_-]?image/i },
  { canonical: 'Anima', regex: /\banima\b/i },
  { canonical: 'Illustrious', regex: /illustrious|\bnoobai\b/i },
  { canonical: 'Flux', regex: /\bflux\b/i },
  { canonical: 'SDXL', regex: /\bsdxl\b|\bpony\b/i },
];

const STANDALONE_UPSCALE_KEY_SET = new Set<string>(UPSCALE_WORKFLOW_KEYS);

function isVideoWorkflow(wf: WorkflowSample): boolean {
  const key = String(wf.workflow_key || '').toLowerCase();
  const title = workflowTitle(wf).toLowerCase();
  return /(i2v|t2v|ref2v|video)/.test(key) || /视频/.test(title);
}

function isStandaloneUpscaleWorkflow(wf: WorkflowSample): boolean {
  const key = String(wf.workflow_key || '').trim().toLowerCase();
  if (STANDALONE_UPSCALE_KEY_SET.has(key)) return true;
  if (/(^|[-_])(upscale|refine|seedvr2)([-_]|$)/.test(key) && !/(t2i|hires)/.test(key)) {
    return true;
  }
  const title = workflowTitle(wf).toLowerCase();
  const isHiresT2i = /(t2i|hires|文生图|转绘|细化)/.test(`${key} ${title}`);
  if (!isHiresT2i && /(upscale|seedvr2|超分|精修)/.test(`${key} ${title}`)) {
    return true;
  }
  return false;
}

function findAvailableFamily(families: string[], target: string): string | null {
  const low = target.toLowerCase();
  return families.find((f) => f.toLowerCase() === low) || null;
}

/**
 * Infer a single primary base-model family for a workflow when the user has not manually assigned one.
 * Rules:
 * 1. Video workflows -> "视频" (if present in families)
 * 2. Upscale / refine workflows -> "超分修复" (if present in families)
 * 3. Primary base model match: earliest match in title/key/model_id wins (so multi-stage combos like
 *    "Anima×Illustrious" -> Anima, "Krea-2 + MOSS" -> Krea2).
 */
export function inferWorkflowFamily(
  workflow: WorkflowSample,
  availableFamilies: string[],
): string | null {
  if (!availableFamilies.length) return null;
  const key = String(workflow.workflow_key || '').trim();
  if (key.toLowerCase() === 'demo-mock') return null;

  if (isVideoWorkflow(workflow)) {
    const vid = findAvailableFamily(availableFamilies, '视频');
    if (vid) return vid;
  }

  if (isStandaloneUpscaleWorkflow(workflow)) {
    const up = findAvailableFamily(availableFamilies, '超分修复');
    if (up) return up;
  }

  const titleText = workflowTitle(workflow);
  const keyText = key;
  const modelText = String(workflow.model_id || '');
  const haystack = `${titleText} ${keyText} ${modelText}`;

  let best: { family: string; index: number; length: number } | null = null;
  const consider = (family: string, index: number, length: number) => {
    if (index < 0) return;
    if (!best || index < best.index || (index === best.index && length > best.length)) {
      best = { family, index, length };
    }
  };

  for (const { canonical, regex } of FAMILY_PATTERNS) {
    const avail = findAvailableFamily(availableFamilies, canonical);
    if (!avail) continue;
    const match = regex.exec(haystack);
    if (match) {
      consider(avail, match.index, match[0].length);
    }
  }

  // Also match any custom user-defined family directly against title/key/model_id.
  const lowerHaystack = haystack.toLowerCase();
  for (const fam of availableFamilies) {
    if (fam === '超分修复' || fam === '视频') continue;
    const token = fam.trim().toLowerCase();
    if (token.length < 2) continue;
    const idx = lowerHaystack.indexOf(token);
    if (idx >= 0) {
      consider(fam, idx, token.length);
    }
  }

  return best ? (best as { family: string }).family : null;
}

export function getPrefItem(
  prefs: CreationWorkflowPrefs | null | undefined,
  workflowKey: string,
): CreationWorkflowPrefItem | null {
  if (!prefs?.items || !workflowKey) return null;
  return prefs.items[workflowKey] || null;
}

export function resolveWorkflowFamily(
  workflow: WorkflowSample,
  prefs: CreationWorkflowPrefs | null | undefined,
): { family: string | null; isAuto: boolean } {
  const families = prefs?.families || [...DEFAULT_CREATION_FAMILIES];
  const item = getPrefItem(prefs, workflow.workflow_key);
  if (item?.family) {
    const valid = findAvailableFamily(families, item.family);
    if (valid) return { family: valid, isAuto: false };
  }
  return {
    family: inferWorkflowFamily(workflow, families),
    isAuto: true,
  };
}

export function resolveWorkflowDisplayTitle(
  workflow: WorkflowSample,
  prefs: CreationWorkflowPrefs | null | undefined,
): string {
  const item = getPrefItem(prefs, workflow.workflow_key);
  const custom = item?.display_title?.trim();
  return custom || workflowTitle(workflow);
}

export function resolveWorkflowShortNote(
  workflow: WorkflowSample,
  prefs: CreationWorkflowPrefs | null | undefined,
): string {
  const item = getPrefItem(prefs, workflow.workflow_key);
  return item?.short_note?.trim() || '';
}

export function resolveWorkflowSummaryLine(
  workflow: WorkflowSample,
  prefs: CreationWorkflowPrefs | null | undefined,
  fallbackModelName = '',
): string {
  const note = resolveWorkflowShortNote(workflow, prefs);
  if (note) return note;
  return workflowUsage(workflow) || fallbackModelName || '';
}

export interface ResolvedWorkflowCover {
  assetId: string | null;
  url: string | null;
  source: 'manual' | 'auto' | 'disabled' | 'none';
}

export function workflowAssetCoverUrl(
  assetId: string | null | undefined,
  gallery: GalleryAsset[] = [],
  thumbnail = true,
): string | null {
  if (!assetId) return null;
  const found = gallery.find((a) => a.id === assetId);
  if (found) {
    if (!thumbnail && found.local_offloaded) {
      return found.imgbed?.url || assetUrl(found, true);
    }
    return assetUrl(found, thumbnail);
  }
  return thumbnail
    ? `/api/assets/${encodeURIComponent(assetId)}/thumbnail`
    : `/api/assets/${encodeURIComponent(assetId)}/content`;
}

export function resolveWorkflowCover(
  workflowKey: string,
  prefs: CreationWorkflowPrefs | null | undefined,
  gallery: GalleryAsset[] = [],
  thumbnail = true,
): ResolvedWorkflowCover {
  const item = getPrefItem(prefs, workflowKey);
  if (item?.cover_disabled) {
    return { assetId: null, url: null, source: 'disabled' };
  }
  if (item?.cover_asset_id) {
    return {
      assetId: item.cover_asset_id,
      url: workflowAssetCoverUrl(item.cover_asset_id, gallery, thumbnail),
      source: 'manual',
    };
  }
  const autoId = prefs?.auto_covers?.[workflowKey] || null;
  if (autoId) {
    return {
      assetId: autoId,
      url: workflowAssetCoverUrl(autoId, gallery, thumbnail),
      source: 'auto',
    };
  }
  return { assetId: null, url: null, source: 'none' };
}

export function buildWorkflowSearchText(
  workflow: WorkflowSample,
  prefs: CreationWorkflowPrefs | null | undefined,
  resolvedFamily?: string | null,
): string {
  const item = getPrefItem(prefs, workflow.workflow_key);
  return [
    item?.display_title,
    item?.short_note,
    workflowTitle(workflow),
    workflowUsage(workflow),
    workflow.workflow_key,
    workflow.model_id,
    resolvedFamily,
  ]
    .filter(Boolean)
    .join(' ')
    .toLowerCase();
}

export function familyBadgeTone(family: string | null): string {
  const low = (family || '').toLowerCase();
  if (low.includes('krea')) return 'krea';
  if (low.includes('moss')) return 'moss';
  if (low.includes('anima')) return 'anima';
  if (low.includes('illustrious') || low.includes('noob')) return 'illustrious';
  if (low.includes('flux')) return 'flux';
  if (low.includes('sdxl') || low.includes('pony')) return 'sdxl';
  if (low.includes('超分') || low.includes('修复') || low.includes('upscale')) return 'upscale';
  if (low.includes('视频') || low.includes('video')) return 'video';
  return 'default';
}

export function familyBadgeInitial(family: string | null, title: string): string {
  const src = (family || title || 'W').trim();
  if (/^[\u4e00-\u9fa5]/.test(src)) return src.slice(0, 2);
  return src.slice(0, 2).toUpperCase();
}

export function sortWorkflowEntries<T extends { key: string; title: string; favorite: boolean; lastUsedAt: number }>(
  entries: T[],
  mode: WorkflowPickerSortMode,
): T[] {
  const copy = [...entries];
  copy.sort((a, b) => {
    if (mode === 'name') {
      return a.title.localeCompare(b.title, 'zh-CN');
    }
    if (mode === 'recent') {
      if (b.lastUsedAt !== a.lastUsedAt) return b.lastUsedAt - a.lastUsedAt;
      if (a.favorite !== b.favorite) return a.favorite ? -1 : 1;
      return a.title.localeCompare(b.title, 'zh-CN');
    }
    // smart: favorite -> recently used -> name
    if (a.favorite !== b.favorite) return a.favorite ? -1 : 1;
    if (b.lastUsedAt !== a.lastUsedAt) return b.lastUsedAt - a.lastUsedAt;
    return a.title.localeCompare(b.title, 'zh-CN');
  });
  return copy;
}

/**
 * Pick the highest-priority visible (non-hidden) workflow entry in a target category.
 * Returns null when every workflow in the category is hidden so callers never silently
 * auto-select a hidden workflow and bypass the "显示已隐藏" toggle.
 */
export function selectVisibleCategoryEntry<T extends { key: string }>(
  candidates: T[],
  prefs: CreationWorkflowPrefs | null | undefined,
  toSortable: (item: T) => { title: string; favorite: boolean; lastUsedAt: number },
): T | null {
  const visible = candidates.filter((item) => !getPrefItem(prefs, item.key)?.hidden);
  if (!visible.length) return null;
  const sorted = sortWorkflowEntries(
    visible.map((item) => ({
      key: item.key,
      item,
      ...toSortable(item),
    })),
    'smart',
  );
  return sorted[0]?.item ?? null;
}
