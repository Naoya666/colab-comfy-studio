import type { GalleryAsset, GpuManifest, GpuPreset, GpuWorkflow } from './gpu-api';
import { assetUrl } from './gpu-api';
import {
  isFixedPromptActive,
  normalizeFixedPromptConfig,
  type FixedPromptConfig,
} from './fixed-prompts';
import { parameterKey, parameterList } from './ui-helpers';
import { normalizeTagCompareKey, parsePromptTag, splitPromptTags } from './prompt-tags';

export type PresetCompatibility = 'exact' | 'family';

export interface WorkflowPresetEntry {
  preset: GpuPreset;
  compatibility: PresetCompatibility;
  sourceVersion: string | null;
}

export interface SimilarPresetMatch {
  preset: GpuPreset;
  score: number;
  shared: string[];
}

const zhCollator = new Intl.Collator('zh-CN', { numeric: true });

const STYLE_STOPWORDS = new Set([
  'masterpiece',
  'best quality',
  'high quality',
  'great quality',
  'good quality',
  'amazing quality',
  'very aesthetic',
  'aesthetic',
  'absurdres',
  'highres',
  'incredibly absurdres',
  'newest',
  'recent',
  'latest',
  'no text',
  '1girl',
  'solo',
  'official art',
  'official style',
  'score 9',
  'score 8 up',
  'score 7 up',
]);

function normalizeSearch(value: string): string {
  return String(value || '').normalize('NFKC').toLowerCase().replace(/_/g, ' ');
}

/** 根据当前工作流筛选同族可用预设（当前版本标记 exact，同族其他版本标记 family）。 */
export function presetsForWorkflow(
  presets: GpuPreset[],
  activeWorkflow: GpuWorkflow | null | undefined,
  workflows: GpuWorkflow[],
): WorkflowPresetEntry[] {
  if (!activeWorkflow) return [];
  const wfById = new Map(workflows.map((wf) => [wf.id, wf]));
  const activeKey = activeWorkflow.workflow_key;
  const matched: WorkflowPresetEntry[] = [];

  for (const preset of presets) {
    if (preset.workflow_version_id === activeWorkflow.id) {
      matched.push({
        preset,
        compatibility: 'exact',
        sourceVersion: preset.workflow_version != null
          ? String(preset.workflow_version)
          : String(activeWorkflow.workflow_version),
      });
      continue;
    }
    const wf = wfById.get(preset.workflow_version_id);
    const presetKey = preset.workflow_key || wf?.workflow_key || null;
    if (presetKey && presetKey === activeKey) {
      const ver = preset.workflow_version ?? wf?.workflow_version ?? null;
      matched.push({
        preset,
        compatibility: 'family',
        sourceVersion: ver != null ? String(ver) : null,
      });
    }
  }

  return sortPresetEntries(matched);
}

/** 排序规则：星标置顶 → 当前版本优先于同族旧版本 → 中文自然排序。 */
export function sortPresetEntries(entries: WorkflowPresetEntry[]): WorkflowPresetEntry[] {
  return [...entries].sort((a, b) => {
    const starDiff = (b.preset.starred ? 1 : 0) - (a.preset.starred ? 1 : 0);
    if (starDiff !== 0) return starDiff;
    const compatDiff = (a.compatibility === 'exact' ? 0 : 1) - (b.compatibility === 'exact' ? 0 : 1);
    if (compatDiff !== 0) return compatDiff;
    return zhCollator.compare(a.preset.name || '', b.preset.name || '');
  });
}

/** 按关键词（名称 / 固定词 / 覆盖主提示词）与收藏状态过滤预设。 */
export function filterPresetEntries(
  entries: WorkflowPresetEntry[],
  opts: { query?: string; onlyStarred?: boolean; promptKey?: string },
): WorkflowPresetEntry[] {
  const words = normalizeSearch(opts.query || '').trim().split(/\s+/).filter(Boolean);
  const pKey = opts.promptKey || 'prompt';
  return entries.filter(({ preset }) => {
    if (opts.onlyStarred && !preset.starred) return false;
    if (!words.length) return true;
    const customPromptOverride = typeof preset.overrides?.[pKey] === 'string' ? preset.overrides[pKey] : '';
    const promptOverride = pKey !== 'prompt' && typeof preset.overrides?.prompt === 'string' ? preset.overrides.prompt : '';
    const negOverride = typeof preset.overrides?.negative_prompt === 'string' ? preset.overrides.negative_prompt : '';
    const posFixed = preset.fixed_prompts?.positive?.text || '';
    const negFixed = preset.fixed_prompts?.negative?.text || '';
    const haystack = normalizeSearch([preset.name, posFixed, negFixed, customPromptOverride, promptOverride, negOverride].join(' '));
    return words.every((w) => haystack.includes(w));
  });
}

/**
 * 将预设的 overrides 按当前工作流的 manifest 过滤，安全支持同族不同版本的预设套用。
 * 返回可应用的参数和被跳过的已废弃参数名列表。
 */
export function resolvePresetOverridesForManifest(
  preset: GpuPreset,
  manifest: GpuManifest | null | undefined,
): { appliedOverrides: Record<string, unknown>; droppedKeys: string[] } {
  const raw = preset.overrides || {};
  if (!manifest) {
    return { appliedOverrides: { ...raw }, droppedKeys: [] };
  }
  const plist = parameterList(manifest);
  const validKeys = new Set(plist.map((p, idx) => parameterKey(p, idx)));
  const appliedOverrides: Record<string, unknown> = {};
  const droppedKeys: string[] = [];
  for (const [k, v] of Object.entries(raw)) {
    if (validKeys.has(k)) appliedOverrides[k] = v;
    else droppedKeys.push(k);
  }
  return { appliedOverrides, droppedKeys };
}

/** 返回预设的封面缩略图/原图 URL（跨项目可用，兼容图床卸载素材）。 */
export function presetCoverUrl(
  preset: GpuPreset | null | undefined,
  gallery: GalleryAsset[] = [],
  thumbnail = true,
): string | null {
  const assetId = preset?.cover_asset_id;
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
    : `/api/assets/${encodeURIComponent(assetId)}/download`;
}

/** 生成精简的预设属性徽章列表，便于在下拉菜单和预览卡片中快速辨识。 */
export function summarizePresetBadges(
  entry: WorkflowPresetEntry,
  promptKey = 'prompt',
): string[] {
  const { preset, compatibility, sourceVersion } = entry;
  const badges: string[] = [];
  if (compatibility === 'family' && sourceVersion) {
    badges.push(`v${sourceVersion} 兼容`);
  }
  const w = Number(preset.overrides?.width);
  const h = Number(preset.overrides?.height);
  if (w > 0 && h > 0) badges.push(`${w}×${h}`);
  if (preset.fixed_prompts) {
    const pos = isFixedPromptActive(preset.fixed_prompts.positive);
    const neg = isFixedPromptActive(preset.fixed_prompts.negative);
    if (pos && neg) badges.push('正/负固定词');
    else if (pos) badges.push('正固定词');
    else if (neg) badges.push('负固定词');
  }
  const mainVal = preset.overrides?.[promptKey];
  if (typeof mainVal === 'string' && mainVal.trim()) {
    badges.push('含主提示词');
  }
  return badges;
}

function stableStringify(value: unknown): string {
  if (value === null || value === undefined) return '';
  if (typeof value !== 'object') return JSON.stringify(value);
  if (Array.isArray(value)) return `[${value.map(stableStringify).join(',')}]`;
  const obj = value as Record<string, unknown>;
  const keys = Object.keys(obj).sort();
  return `{${keys.map((k) => `${JSON.stringify(k)}:${stableStringify(obj[k])}`).join(',')}}`;
}

/** 判断当前工作区参数/固定提示词相对已选预设是否存在未保存改动。 */
export function isPresetDirty(
  preset: GpuPreset | null,
  currentParams: Record<string, unknown>,
  currentFixed: FixedPromptConfig,
  manifest: GpuManifest | null | undefined,
  promptKey: string,
): boolean {
  if (!preset) return false;
  const { appliedOverrides } = resolvePresetOverridesForManifest(preset, manifest);
  for (const [key, expected] of Object.entries(appliedOverrides)) {
    const actual = currentParams[key];
    if (stableStringify(actual) !== stableStringify(expected)) {
      return true;
    }
  }
  if (preset.fixed_prompts) {
    const expectedFixed = normalizeFixedPromptConfig(preset.fixed_prompts);
    const actualFixed = normalizeFixedPromptConfig(currentFixed);
    if (stableStringify(expectedFixed) !== stableStringify(actualFixed)) {
      return true;
    }
  } else if (
    isFixedPromptActive(currentFixed.positive) || isFixedPromptActive(currentFixed.negative)
  ) {
    // 预设未存固定词但当前启用了固定词
    return true;
  }
  // 如果预设本来包含主提示词且当前主提示词变了（上面 overrides 循环已覆盖）
  void promptKey;
  return false;
}

function extractComparisonTokens(preset: GpuPreset, promptKey = 'prompt'): Set<string> {
  const mainVal = preset.overrides?.[promptKey] ?? preset.overrides?.prompt;
  const parts = [
    preset.fixed_prompts?.positive?.text || '',
    typeof mainVal === 'string' ? mainVal : '',
  ].filter(Boolean);
  const set = new Set<string>();
  for (const text of parts) {
    for (const tok of splitPromptTags(text)) {
      if (tok.kind === 'break') continue;
      const p = parsePromptTag(tok.raw);
      if (p.muted) continue;
      const norm = normalizeTagCompareKey(p.content);
      if (!norm || norm.length < 2 || STYLE_STOPWORDS.has(norm)) continue;
      if (/^year\s+\d{4}$/.test(norm)) continue;
      set.add(norm);
    }
  }
  return set;
}

/** 离线计算与 target 最相似的预设（基于固定/主提示词的 Jaccard 重合度）。 */
export function findSimilarPresets(
  target: GpuPreset | null,
  pool: GpuPreset[],
  limit = 6,
  promptKey = 'prompt',
): SimilarPresetMatch[] {
  if (!target) return [];
  const base = extractComparisonTokens(target, promptKey);
  if (!base.size) return [];
  const scored: SimilarPresetMatch[] = [];
  for (const item of pool) {
    if (item.id === target.id) continue;
    const other = extractComparisonTokens(item, promptKey);
    if (!other.size) continue;
    const shared: string[] = [];
    for (const tok of base) {
      if (other.has(tok)) shared.push(tok);
    }
    if (!shared.length) continue;
    const unionSize = base.size + other.size - shared.length;
    const score = Math.round((shared.length / unionSize) * 100);
    scored.push({ preset: item, score, shared });
  }
  scored.sort((a, b) => b.score - a.score || b.shared.length - a.shared.length);
  return scored.slice(0, limit);
}
