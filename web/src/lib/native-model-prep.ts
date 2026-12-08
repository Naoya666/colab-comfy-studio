export type PreparedModel = {
  category: string;
  name: string;
  state: 'pending' | 'downloading' | 'ready' | 'failed';
  source?: 'external' | 'drive' | 'local';
  host?: string;
  error?: string;
  fallback?: string;
  bytes?: number;
  total?: number;
  seconds?: number;
  attempt?: number;
  integrity?: string;
};

export type DriveWorkflowItem = {
  source: 'comfy' | 'warmup';
  path: string;
  size: number;
  modified_at: number;
  category?: string | null;
  hidden?: boolean;
  favorite?: boolean;
  last_prepared_at?: number | null;
  display_name?: string | null;
  description?: string | null;
  cover_asset_id?: string | null;
  llm_prompt_notes?: string | null;
};

export type WorkflowSortMode = 'recent_prep' | 'modified' | 'name';

export type WorkflowFilterCategory = '__all__' | '__favorites__' | '__uncategorized__' | string;

export type WorkflowPrefItem = {
  category: string | null;
  hidden: boolean;
  favorite: boolean;
  last_prepared_at: number | null;
  display_name?: string | null;
  description?: string | null;
  cover_asset_id?: string | null;
  llm_prompt_notes?: string | null;
};

export type WorkflowPrefsResponse = {
  schema?: number;
  drive_account_id?: string | null;
  categories: string[];
  items: Record<string, WorkflowPrefItem>;
};

export type WorkflowCountSummary = {
  totalAll: number;
  totalVisible: number;
  hiddenCount: number;
  favoriteCount: number;
  uncategorizedCount: number;
  byCategory: Record<string, number>;
};

export type EvictedLocalModel = {
  category: string;
  name: string;
  size: number;
  last_used_at?: number | null;
};

export type Preparation = {
  state: 'preparing' | 'ready' | 'failed';
  models: PreparedModel[];
  message?: string;
  evicted?: EvictedLocalModel[];
};

export type CategoryTone = 'core' | 'lora' | 'aux';

export type CategoryBadge = {
  short: string;
  raw: string;
  tone: CategoryTone;
};

export type PrepSummary = {
  total: number;
  ready: number;
  downloading: number;
  pending: number;
  failed: number;
  sources: {
    local: number;
    drive: number;
    external: number;
  };
  bytes: number;
  totalBytes: number;
  percent: number | null;
  elapsedSeconds: number | null;
  headline: string;
};

const CATEGORY_MAP: Record<string, { short: string; tone: CategoryTone }> = {
  diffusion_models: { short: 'UNET', tone: 'core' },
  unet: { short: 'UNET', tone: 'core' },
  unets: { short: 'UNET', tone: 'core' },
  checkpoints: { short: 'CKPT', tone: 'core' },
  text_encoders: { short: 'CLIP', tone: 'core' },
  clip: { short: 'CLIP', tone: 'core' },
  t5: { short: 'CLIP', tone: 'core' },
  clip_vision: { short: 'CLIP-V', tone: 'core' },
  vae: { short: 'VAE', tone: 'core' },
  vae_approx: { short: 'VAE', tone: 'core' },
  llm: { short: 'LLM', tone: 'core' },
  loras: { short: 'LoRA', tone: 'lora' },
  lora: { short: 'LoRA', tone: 'lora' },
  controlnet: { short: 'CN', tone: 'aux' },
  controlnets: { short: 'CN', tone: 'aux' },
  upscale_models: { short: 'UPSCALE', tone: 'aux' },
  embeddings: { short: 'EMB', tone: 'aux' },
  ipadapter: { short: 'IP-A', tone: 'aux' },
  style_models: { short: 'STYLE', tone: 'aux' },
  inpaint: { short: 'INPAINT', tone: 'aux' },
  gligen: { short: 'GLIGEN', tone: 'aux' },
  audio_encoders: { short: 'AUDIO', tone: 'aux' },
  sams: { short: 'SAM', tone: 'aux' },
  ultralytics: { short: 'DET', tone: 'aux' },
  seedvr2: { short: 'SEEDVR2', tone: 'aux' },
  facerestore_models: { short: 'FACE', tone: 'aux' },
  insightface: { short: 'FACE', tone: 'aux' },
};

const STATE_PRIORITY: Record<PreparedModel['state'], number> = {
  failed: 0,
  downloading: 1,
  pending: 2,
  ready: 3,
};

/** Map a ComfyUI model directory category to a compact badge label and tone. */
export function formatModelCategoryBadge(category: string): CategoryBadge {
  const raw = String(category || '').trim();
  const key = raw.toLowerCase();
  const mapped = CATEGORY_MAP[key];
  if (mapped) {
    return { short: mapped.short, raw, tone: mapped.tone };
  }
  const normalized = key.replace(/_models?$/, '').toUpperCase().slice(0, 8);
  return {
    short: normalized || 'MODEL',
    raw: raw || 'MODEL',
    tone: 'aux',
  };
}

/** Split a model relative path into muted directory prefix and emphasized filename. */
export function splitModelName(name: string): { dir: string; file: string } {
  const normalized = String(name || '');
  const slashIdx = Math.max(normalized.lastIndexOf('/'), normalized.lastIndexOf('\\'));
  if (slashIdx < 0) {
    return { dir: '', file: normalized };
  }
  return {
    dir: normalized.slice(0, slashIdx + 1),
    file: normalized.slice(slashIdx + 1),
  };
}

/** Stable sort putting failures and active downloads first, ready items last. */
export function sortPreparedModels(models: PreparedModel[]): PreparedModel[] {
  return models
    .map((model, index) => ({ model, index }))
    .sort((a, b) => {
      const diff = (STATE_PRIORITY[a.model.state] ?? 9) - (STATE_PRIORITY[b.model.state] ?? 9);
      return diff !== 0 ? diff : a.index - b.index;
    })
    .map((entry) => entry.model);
}

/** Aggregate counts, transfer progress, sources, and summary headline for a preparation job. */
export function summarizePreparation(result: Preparation): PrepSummary {
  const models = Array.isArray(result.models) ? result.models : [];
  let ready = 0;
  let downloading = 0;
  let pending = 0;
  let failed = 0;
  const sources = { local: 0, drive: 0, external: 0 };
  let bytes = 0;
  let totalBytes = 0;
  let elapsedSum = 0;
  let hasElapsed = false;

  for (const model of models) {
    if (model.state === 'ready') ready += 1;
    else if (model.state === 'downloading') downloading += 1;
    else if (model.state === 'pending') pending += 1;
    else if (model.state === 'failed') failed += 1;

    if (model.source === 'local') sources.local += 1;
    else if (model.source === 'drive') sources.drive += 1;
    else if (model.source === 'external') sources.external += 1;

    if (typeof model.total === 'number' && model.total > 0) {
      totalBytes += model.total;
      const modelBytes = model.state === 'ready' ? model.total : Math.min(model.total, Math.max(0, model.bytes || 0));
      bytes += modelBytes;
    }

    if (typeof model.seconds === 'number' && Number.isFinite(model.seconds)) {
      elapsedSum += model.seconds;
      hasElapsed = true;
    }
  }

  const total = models.length;
  let percent: number | null = null;
  if (totalBytes > 0) {
    percent = Math.min(100, Math.max(0, Math.round((bytes / totalBytes) * 100)));
  } else if (total > 0 && downloading === 0) {
    percent = Math.round((ready / total) * 100);
  }

  let headline = result.message?.trim() || '';
  if (!headline) {
    if (result.state === 'preparing') {
      headline = total > 0 ? `正在准备模型（${ready} / ${total}）` : '正在解析并检查模型…';
    } else if (result.state === 'ready') {
      headline = total > 0 ? `${ready} / ${total} 个模型已就绪` : '此工作流未识别出模型文件，可补充显式依赖。';
    } else {
      headline = total > 0 ? `${ready} / ${total} 就绪，${failed} 个失败` : '模型准备失败，请核对模型库和下方原因。';
    }
  }

  return {
    total,
    ready,
    downloading,
    pending,
    failed,
    sources,
    bytes,
    totalBytes,
    percent,
    elapsedSeconds: hasElapsed ? Number(elapsedSum.toFixed(1)) : null,
    headline,
  };
}

/** Count entries in explicit model dependency JSON; returns null when non-empty JSON is invalid or not an array. */
export function countExplicitDeclarations(raw: string): number | null {
  const trimmed = raw.trim();
  if (!trimmed) return 0;
  try {
    const parsed = JSON.parse(trimmed);
    return Array.isArray(parsed) ? parsed.length : null;
  } catch {
    return null;
  }
}

export function formatMiB(bytes: number): string {
  if (bytes >= 1024 ** 3) {
    return `${(bytes / 1024 ** 3).toFixed(2)} GiB`;
  }
  return `${(bytes / 1024 ** 2).toFixed(1)} MiB`;
}

export function formatKiB(bytes: number): string {
  return bytes < 1024 ? `${bytes} B` : `${(bytes / 1024).toFixed(1)} KiB`;
}

export function formatDuration(seconds: number): string {
  if (!Number.isFinite(seconds) || seconds <= 0) return '0s';
  if (seconds < 60) {
    return Number.isInteger(seconds) ? `${seconds}s` : `${seconds.toFixed(1)}s`;
  }
  const rounded = Math.round(seconds);
  const m = Math.floor(rounded / 60);
  const s = rounded % 60;
  return `${m}m ${s}s`;
}

export function workflowItemKey(item: Pick<DriveWorkflowItem, 'source' | 'path'>): string {
  return `${item.source}:${item.path}`;
}

/** Merge VPS workflow preferences back into a list of Drive workflow items. */
export function applyPrefsToWorkflows(
  workflows: DriveWorkflowItem[],
  prefs: Pick<WorkflowPrefsResponse, 'categories' | 'items'>,
): DriveWorkflowItem[] {
  const validCategories = new Set(prefs.categories || []);
  const map = prefs.items || {};
  return workflows.map((item) => {
    const pref = map[workflowItemKey(item)];
    if (!pref) {
      return {
        ...item,
        category: null,
        hidden: false,
        favorite: false,
        last_prepared_at: null,
        display_name: null,
        description: null,
        cover_asset_id: null,
        llm_prompt_notes: null,
      };
    }
    const category = pref.category && validCategories.has(pref.category) ? pref.category : null;
    return {
      ...item,
      category,
      hidden: Boolean(pref.hidden),
      favorite: Boolean(pref.favorite),
      last_prepared_at: typeof pref.last_prepared_at === 'number' && Number.isFinite(pref.last_prepared_at)
        ? pref.last_prepared_at
        : null,
      display_name: pref.display_name ?? null,
      description: pref.description ?? null,
      cover_asset_id: pref.cover_asset_id ?? null,
      llm_prompt_notes: pref.llm_prompt_notes ?? null,
    };
  });
}

/** Sort workflows by favorite + recent preparation (default), modified time, or path name. */
export function sortDriveWorkflows(
  items: DriveWorkflowItem[],
  mode: WorkflowSortMode = 'recent_prep',
): DriveWorkflowItem[] {
  const copy = [...items];
  copy.sort((a, b) => {
    if (mode === 'recent_prep') {
      const favDiff = (b.favorite ? 1 : 0) - (a.favorite ? 1 : 0);
      if (favDiff !== 0) return favDiff;
      const aPrep = typeof a.last_prepared_at === 'number' && a.last_prepared_at > 0 ? a.last_prepared_at : 0;
      const bPrep = typeof b.last_prepared_at === 'number' && b.last_prepared_at > 0 ? b.last_prepared_at : 0;
      if (bPrep !== aPrep) return bPrep - aPrep;
      const modDiff = (b.modified_at || 0) - (a.modified_at || 0);
      if (modDiff !== 0) return modDiff;
      return a.path.localeCompare(b.path, undefined, { numeric: true, sensitivity: 'base' });
    }
    if (mode === 'modified') {
      const modDiff = (b.modified_at || 0) - (a.modified_at || 0);
      if (modDiff !== 0) return modDiff;
      return a.path.localeCompare(b.path, undefined, { numeric: true, sensitivity: 'base' });
    }
    return a.path.localeCompare(b.path, undefined, { numeric: true, sensitivity: 'base' });
  });
  return copy;
}

/** Filter Drive workflows by visibility, architecture category / favorite, and search text. */
export function filterDriveWorkflows(
  items: DriveWorkflowItem[],
  opts: {
    query?: string;
    category?: WorkflowFilterCategory;
    showHidden?: boolean;
    hiddenOnly?: boolean;
  } = {},
): DriveWorkflowItem[] {
  const query = (opts.query || '').trim().toLowerCase();
  const category = opts.category || '__all__';
  const showHidden = Boolean(opts.showHidden);
  const hiddenOnly = Boolean(opts.hiddenOnly);

  return items.filter((item) => {
    const isHidden = Boolean(item.hidden);
    if (hiddenOnly) {
      if (!isHidden) return false;
    } else if (!showHidden && isHidden) {
      return false;
    }

    if (category === '__favorites__') {
      if (!item.favorite) return false;
    } else if (category === '__uncategorized__') {
      if (item.category) return false;
    } else if (category !== '__all__') {
      if (item.category !== category) return false;
    }

    if (query) {
      const haystack = `${item.path} ${item.display_name || ''} ${item.description || ''} ${item.category || ''} ${item.source === 'warmup' ? 'api warmup' : ''}`.toLowerCase();
      if (!haystack.includes(query)) return false;
    }
    return true;
  });
}

/** Compute visible/hidden/favorite/category counts for filter chips. */
export function summarizeWorkflowCounts(
  items: DriveWorkflowItem[],
  categories: string[],
  opts: { includeHiddenInBuckets?: boolean } = {},
): WorkflowCountSummary {
  const byCategory: Record<string, number> = {};
  for (const cat of categories) {
    byCategory[cat] = 0;
  }
  let totalVisible = 0;
  let hiddenCount = 0;
  let favoriteCount = 0;
  let uncategorizedCount = 0;

  for (const item of items) {
    const isHidden = Boolean(item.hidden);
    if (isHidden) hiddenCount += 1;
    else totalVisible += 1;

    if (!opts.includeHiddenInBuckets && isHidden) continue;
    if (item.favorite) favoriteCount += 1;
    if (item.category && Object.prototype.hasOwnProperty.call(byCategory, item.category)) {
      byCategory[item.category] += 1;
    } else if (item.category) {
      byCategory[item.category] = (byCategory[item.category] || 0) + 1;
    } else {
      uncategorizedCount += 1;
    }
  }

  return {
    totalAll: items.length,
    totalVisible,
    hiddenCount,
    favoriteCount,
    uncategorizedCount,
    byCategory,
  };
}

const BACKUP_OR_TEST_RE = /(?:原始备份|备份|backup|acceptance|smoke|(^|[-_./\s])(bak|test|tmp|old)([-_./\s]|$|\.json))/i;

/** Detect common backup or smoke-test workflow filenames for quick bulk selection. */
export function isBackupOrTestWorkflow(path: string): boolean {
  const normalized = String(path || '').trim();
  if (!normalized) return false;
  return BACKUP_OR_TEST_RE.test(normalized);
}

function normalizeMatchToken(value: string): string {
  return value.toLowerCase().replace(/\s+/g, '');
}

/** Match an unclassified workflow path against existing user categories (longest match wins). */
export function matchCategoryByName(path: string, categories: string[]): string | null {
  const raw = String(path || '').trim();
  if (!raw || !categories.length) return null;
  const compactPath = normalizeMatchToken(raw);
  const rawLower = raw.toLowerCase();
  const ordered = [...categories]
    .filter((c) => c.trim().length > 0)
    .sort((a, b) => normalizeMatchToken(b).length - normalizeMatchToken(a).length || a.localeCompare(b));

  for (const cat of ordered) {
    const compactCat = normalizeMatchToken(cat);
    if (!compactCat) continue;
    if (rawLower.includes(cat.toLowerCase()) || compactPath.includes(compactCat)) {
      return cat;
    }
  }
  return null;
}

/** Format last_prepared_at epoch seconds into compact Chinese relative text. */
export function formatRelativePreparedAt(ts?: number | null, nowMs = Date.now()): string {
  if (typeof ts !== 'number' || !Number.isFinite(ts) || ts <= 0) return '未预热';
  const diffSec = Math.max(0, Math.floor(nowMs / 1000 - ts));
  if (diffSec < 60) return '刚刚预热';
  if (diffSec < 3600) return `${Math.floor(diffSec / 60)} 分钟前`;
  if (diffSec < 86400) return `${Math.floor(diffSec / 3600)} 小时前`;
  if (diffSec < 86400 * 14) return `${Math.floor(diffSec / 86400)} 天前`;
  const d = new Date(ts * 1000);
  if (Number.isNaN(d.getTime())) return '已预热';
  const mm = String(d.getMonth() + 1).padStart(2, '0');
  const dd = String(d.getDate()).padStart(2, '0');
  return `${mm}-${dd}`;
}
