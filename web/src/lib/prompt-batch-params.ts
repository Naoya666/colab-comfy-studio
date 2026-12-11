/**
 * 批量分镜参数解析、双作用域（全部 / 当前）覆写与动态 NativeFormField 映射桥接层。
 */

import type { NativeFormField } from './native-create-api';
import type { ParsedLora, ParsedPromptItem, ParsedPromptParams } from './prompt-parser';

export type BatchParamKey =
  | 'width'
  | 'height'
  | 'steps'
  | 'cfg'
  | 'shift'
  | 'seed'
  | 'sampler'
  | 'scheduler'
  | 'denoise';

export function remainingBatchEntries(
  requested: readonly { batch_count: number; randomize_seed: boolean }[],
  submitted: readonly { item_index?: number }[],
) {
  const accepted = new Map<number, number>();
  for (const { item_index: index } of submitted) {
    if (index !== undefined) accepted.set(index, (accepted.get(index) ?? 0) + 1);
  }
  return requested.flatMap((entry, index) => {
    const acceptedCount = accepted.get(index) ?? 0;
    const remaining = entry.batch_count - acceptedCount;
    return remaining > 0
      ? [{ index, batch_count: remaining, randomize_seed: entry.randomize_seed || acceptedCount > 0 }]
      : [];
  });
}

export const BATCH_PARAM_KEYS: readonly BatchParamKey[] = [
  'width',
  'height',
  'steps',
  'cfg',
  'shift',
  'seed',
  'sampler',
  'scheduler',
  'denoise',
];

export const SAMPLER_OPTIONS = [
  'euler',
  'er_sde',
  'res_multistep',
  'euler_ancestral',
  'heun',
  'dpmpp_2s_ancestral',
  'dpmpp_2m',
  'dpmpp_2m_sde',
  'dpmpp_3m_sde',
  'uni_pc',
  'ddim',
] as const;

export const SCHEDULER_OPTIONS = [
  'simple',
  'normal',
  'karras',
  'exponential',
  'sgm_uniform',
  'beta',
  'ddim_uniform',
  'linear_quadratic',
  'kl_optimal',
] as const;

export type ResolutionTierId = '1K' | '2K' | '4K';

export const RESOLUTION_TIERS: ReadonlyArray<{ id: ResolutionTierId; label: string; hint: string }> = [
  { id: '1K', label: '1K', hint: '~1024px' },
  { id: '2K', label: '2K', hint: '~2048px' },
  { id: '4K', label: '4K', hint: '~4096px' },
];

export type AspectRatioId = '1:1' | '2:3' | '3:2' | '3:4' | '4:3' | '16:9' | '9:16';

export const ASPECT_RATIOS: ReadonlyArray<{ id: AspectRatioId; label: string; short: string; ratio: number }> = [
  { id: '1:1', label: '1:1 方图', short: '1:1', ratio: 1 },
  { id: '2:3', label: '2:3 竖图', short: '2:3', ratio: 2 / 3 },
  { id: '3:2', label: '3:2 横图', short: '3:2', ratio: 3 / 2 },
  { id: '3:4', label: '3:4 竖屏', short: '3:4', ratio: 3 / 4 },
  { id: '4:3', label: '4:3 横屏', short: '4:3', ratio: 4 / 3 },
  { id: '16:9', label: '16:9 宽屏', short: '16:9', ratio: 16 / 9 },
  { id: '9:16', label: '9:16 竖屏', short: '9:16', ratio: 9 / 16 },
];

export const RESOLUTION_TABLE: Record<ResolutionTierId, Record<AspectRatioId, [number, number]>> = {
  '1K': {
    '1:1': [1024, 1024],
    '2:3': [832, 1248],
    '3:2': [1248, 832],
    '3:4': [864, 1152],
    '4:3': [1152, 864],
    '16:9': [1280, 720],
    '9:16': [720, 1280],
  },
  '2K': {
    '1:1': [2048, 2048],
    '2:3': [1664, 2496],
    '3:2': [2496, 1664],
    '3:4': [1728, 2304],
    '4:3': [2304, 1728],
    '16:9': [2560, 1440],
    '9:16': [1440, 2560],
  },
  '4K': {
    '1:1': [4096, 4096],
    '2:3': [2688, 4032],
    '3:2': [4032, 2688],
    '3:4': [3072, 4096],
    '4:3': [4096, 3072],
    '16:9': [3840, 2160],
    '9:16': [2160, 3840],
  },
};

export function resolveImageSize(tier: ResolutionTierId = '1K', ratio: AspectRatioId = '1:1'): [number, number] {
  return RESOLUTION_TABLE[tier]?.[ratio] || RESOLUTION_TABLE['1K'][ratio] || RESOLUTION_TABLE['1K']['1:1'];
}

export function detectImageTierAndRatio(
  width: unknown,
  height: unknown,
): { tier: ResolutionTierId | null; ratio: AspectRatioId | null } {
  const w = Number(width);
  const h = Number(height);
  if (!Number.isFinite(w) || !Number.isFinite(h) || w <= 0 || h <= 0) {
    return { tier: null, ratio: null };
  }
  for (const tier of RESOLUTION_TIERS) {
    const map = RESOLUTION_TABLE[tier.id];
    for (const r of ASPECT_RATIOS) {
      const [tw, th] = map[r.id];
      if (tw === w && th === h) return { tier: tier.id, ratio: r.id };
    }
  }
  return { tier: null, ratio: null };
}

export function inferTierAndRatio(
  width: unknown,
  height: unknown,
): { tier: ResolutionTierId; ratio: AspectRatioId } {
  const exact = detectImageTierAndRatio(width, height);
  if (exact.tier && exact.ratio) return { tier: exact.tier, ratio: exact.ratio };
  const w = Number(width);
  const h = Number(height);
  if (!Number.isFinite(w) || !Number.isFinite(h) || w <= 0 || h <= 0) {
    return { tier: '1K', ratio: '1:1' };
  }
  const maxDim = Math.max(w, h);
  const tier: ResolutionTierId = maxDim <= 1600 ? '1K' : maxDim <= 3072 ? '2K' : '4K';
  const curRatio = w / h;
  let bestRatio: AspectRatioId = '1:1';
  let bestDiff = Infinity;
  for (const r of ASPECT_RATIOS) {
    const diff = Math.abs(curRatio - r.ratio);
    if (diff < bestDiff) {
      bestDiff = diff;
      bestRatio = r.id;
    }
  }
  return { tier, ratio: bestRatio };
}

export function highResVramLevel(width: unknown, height: unknown): '' | '4K' {
  const exact = detectImageTierAndRatio(width, height);
  if (exact.tier === '4K') return '4K';
  const w = Number(width);
  const h = Number(height);
  if (!Number.isFinite(w) || !Number.isFinite(h) || w <= 0 || h <= 0) return '';
  if (Math.max(w, h) >= 3500 || w * h >= 8_000_000) return '4K';
  return '';
}

export type MossVariant = 'base' | 'sft' | null;

export const MOSS_VARIANT_PRESETS = {
  base: {
    variant: 'base' as const,
    label: 'MOSS Base',
    width: 896,
    height: 1344,
    steps: 36,
    cfg: 3.2,
    shift: 5.0,
    sampler: 'euler',
    scheduler: 'sgm_uniform',
  },
  sft: {
    variant: 'sft' as const,
    label: 'MOSS SFT',
    width: 832,
    height: 1248,
    steps: 28,
    cfg: 3.5,
    shift: 3.5,
    sampler: 'er_sde',
    scheduler: 'simple',
  },
};

export function detectMossVariantFromMeta(
  path?: string | null,
  presetId?: string | null,
  title?: string | null,
  availableDefaults?: string[],
): MossVariant {
  const joined = [path, presetId, title, ...(availableDefaults || [])]
    .filter((v): v is string => typeof v === 'string' && Boolean(v.trim()))
    .join(' ')
    .toLowerCase();
  if (!/\bmoss(?:[-_ ]?image)?\b/.test(joined.replace(/[_./\\-]+/g, ' '))) {
    return null;
  }
  if (/sft/.test(joined)) return 'sft';
  return 'base';
}

export function getMossParamWarnings(variant: MossVariant, params: Record<string, unknown> = {}): string[] {
  if (variant !== 'base' && variant !== 'sft') return [];
  const num = (v: unknown): number | null =>
    v === '' || v === null || v === undefined || typeof v === 'boolean' ? null : Number(v);
  const shift = num(params.shift);
  const steps = num(params.steps);
  const cfg = num(params.cfg);
  const width = num(params.width);
  const height = num(params.height);
  const warnings: string[] = [];

  if (variant === 'base') {
    if (shift !== null && Number.isFinite(shift) && shift < 4.3) {
      warnings.push(`当前为 MOSS Base，Shift ${shift} 偏低（建议 4.5~5.5，默认 5.0）`);
    }
    if (steps !== null && Number.isFinite(steps) && steps < 30) {
      warnings.push(`MOSS Base 采样步数 ${steps} 偏少（建议 32~45 步）`);
    }
    if (cfg !== null && Number.isFinite(cfg) && cfg < 2.9) {
      warnings.push(`MOSS Base CFG ${cfg} 偏低（建议 3.0~3.5）`);
    }
    if (
      width !== null
      && height !== null
      && Number.isFinite(width)
      && Number.isFinite(height)
      && width > 0
      && height > 0
      && width * height > 2_200_000
    ) {
      warnings.push(`MOSS Base 直出 ${width}×${height} 像素偏高，建议 1K~1.5K（如 896×1344）出图后再超分`);
    }
  } else if (variant === 'sft') {
    if (shift !== null && Number.isFinite(shift) && shift > 4.3) {
      warnings.push(`当前为 MOSS SFT，Shift ${shift} 偏高（建议 3.2~3.8，默认 3.5）`);
    }
    if (shift !== null && Number.isFinite(shift) && shift < 2.5) {
      warnings.push(`当前为 MOSS SFT，Shift ${shift} 过低（建议 3.2~3.8）`);
    }
  }
  return warnings;
}

const hasOwn = (obj: Record<string, unknown> | undefined, key: string): boolean =>
  Boolean(obj && Object.prototype.hasOwnProperty.call(obj, key) && obj[key] !== undefined);

export function clampBatchCount(value: unknown, fallback = 1, max = 20): number {
  const raw = value === '' || value === null || value === undefined ? fallback : value;
  const num = Number(raw);
  const fb = Number(fallback);
  const base = Number.isFinite(num) ? Math.round(num) : Number.isFinite(fb) ? Math.round(fb) : 1;
  return Math.max(1, Math.min(max, base));
}

export function sanitizeParamValue(key: BatchParamKey, raw: unknown): number | string | undefined {
  if (raw === '' || raw === null || raw === undefined || typeof raw === 'boolean') return undefined;
  if (key === 'sampler' || key === 'scheduler') {
    const str = String(raw).trim();
    return str || undefined;
  }
  const num = Number(raw);
  if (!Number.isFinite(num)) return undefined;
  if (key === 'width' || key === 'height' || key === 'steps') {
    return num > 0 ? Math.round(num) : undefined;
  }
  if (key === 'seed') {
    return Math.trunc(num);
  }
  if (key === 'shift') {
    return num >= 0 && num <= 100 ? num : undefined;
  }
  if (key === 'cfg' || key === 'denoise') {
    return num >= 0 ? num : undefined;
  }
  return undefined;
}

export type BatchParamOverrides = Partial<Record<BatchParamKey, number | string>>;

export interface ResolvedBatchItemParams {
  display: Partial<Record<BatchParamKey, number | string>>;
  effective: ParsedPromptParams;
  overriddenKeys: BatchParamKey[];
  parsedKeys: BatchParamKey[];
}

export function resolveBatchItemParams(
  baseParams: ParsedPromptParams = {},
  parsedParams: ParsedPromptParams = {},
  globalOverrides: BatchParamOverrides = {},
  itemOverride: BatchParamOverrides = {},
  options: { isVideo?: boolean; hasShift?: boolean } = {},
): ResolvedBatchItemParams {
  const { isVideo = false, hasShift } = options;
  const display: Partial<Record<BatchParamKey, number | string>> = {};
  const effective: ParsedPromptParams = {};
  const overriddenKeys: BatchParamKey[] = [];
  const parsedKeys: BatchParamKey[] = [];

  for (const key of BATCH_PARAM_KEYS) {
    if (isVideo && (key === 'cfg' || key === 'denoise' || key === 'shift')) continue;

    const itemHas = hasOwn(itemOverride as Record<string, unknown>, key);
    const globalHas = hasOwn(globalOverrides as Record<string, unknown>, key);
    const parsedVal = sanitizeParamValue(key, parsedParams?.[key]);
    const baseVal = sanitizeParamValue(key, baseParams?.[key]);

    if (key === 'shift') {
      if (hasShift === false) continue;
      if (hasShift === undefined && !itemHas && !globalHas && parsedVal === undefined && baseVal === undefined) {
        continue;
      }
    }

    if (itemHas) {
      display[key] = itemOverride[key];
    } else if (globalHas) {
      display[key] = globalOverrides[key];
    } else if (parsedVal !== undefined) {
      display[key] = parsedVal;
    } else if (baseVal !== undefined) {
      display[key] = baseVal;
    } else {
      display[key] = '';
    }

    if (itemHas || globalHas) overriddenKeys.push(key);
    if (parsedVal !== undefined) parsedKeys.push(key);

    if (key === 'denoise') {
      const hasDenoiseTouch =
        sanitizeParamValue(key, itemOverride?.[key]) !== undefined
        || sanitizeParamValue(key, globalOverrides?.[key]) !== undefined
        || parsedVal !== undefined;
      if (!hasDenoiseTouch) continue;
    }

    const candidates = [
      itemHas ? sanitizeParamValue(key, itemOverride[key]) : undefined,
      globalHas ? sanitizeParamValue(key, globalOverrides[key]) : undefined,
      parsedVal,
      baseVal,
    ];
    const picked = candidates.find((v) => v !== undefined);
    if (picked !== undefined) {
      (effective as Record<string, number | string>)[key] = picked;
    }
  }

  return { display, effective, overriddenKeys, parsedKeys };
}

export function applyParamEdit(args: {
  scope: 'all' | 'current';
  index: number;
  key: BatchParamKey;
  value: number | string;
  globalOverrides?: BatchParamOverrides;
  itemOverrides?: Record<number, BatchParamOverrides>;
}): {
  globalOverrides: BatchParamOverrides;
  itemOverrides: Record<number, BatchParamOverrides>;
} {
  const { scope, index, key, value, globalOverrides = {}, itemOverrides = {} } = args;
  if (scope === 'all') {
    const nextGlobal: BatchParamOverrides = { ...globalOverrides, [key]: value };
    const nextItemOverrides: Record<number, BatchParamOverrides> = {};
    for (const [k, entry] of Object.entries(itemOverrides || {})) {
      if (!entry || typeof entry !== 'object') continue;
      const rest: BatchParamOverrides = { ...entry };
      delete rest[key];
      if (Object.keys(rest).length > 0) {
        nextItemOverrides[Number(k)] = rest;
      }
    }
    return { globalOverrides: nextGlobal, itemOverrides: nextItemOverrides };
  }

  return {
    globalOverrides,
    itemOverrides: {
      ...itemOverrides,
      [index]: {
        ...(itemOverrides?.[index] || {}),
        [key]: value,
      },
    },
  };
}

export function applySizePresetEdit(args: {
  scope: 'all' | 'current';
  index: number;
  width: number;
  height: number;
  globalOverrides?: BatchParamOverrides;
  itemOverrides?: Record<number, BatchParamOverrides>;
}) {
  const step1 = applyParamEdit({
    scope: args.scope,
    index: args.index,
    key: 'width',
    value: args.width,
    globalOverrides: args.globalOverrides,
    itemOverrides: args.itemOverrides,
  });
  return applyParamEdit({
    scope: args.scope,
    index: args.index,
    key: 'height',
    value: args.height,
    globalOverrides: step1.globalOverrides,
    itemOverrides: step1.itemOverrides,
  });
}

export function hasDifferingParsedValues(
  items: ParsedPromptItem[] = [],
  baseParams: ParsedPromptParams = {},
  keys: BatchParamKey[] = ['width', 'height', 'steps', 'cfg', 'shift'],
): boolean {
  if (!Array.isArray(items) || items.length <= 1) return false;
  for (const key of keys) {
    const seen = new Set<string>();
    for (const item of items) {
      const parsedVal = sanitizeParamValue(key, item?.params?.[key]);
      const baseVal = sanitizeParamValue(key, baseParams?.[key]);
      const val = parsedVal !== undefined ? parsedVal : baseVal;
      seen.add(val === undefined ? '__unset__' : String(val));
      if (seen.size > 1) return true;
    }
  }
  return false;
}

export interface BatchItemEdit {
  prompt?: string;
  negative_prompt?: string;
}

export interface BatchSubmission {
  title: string;
  prompt: string;
  negative_prompt: string;
  params: ParsedPromptParams;
  loras: ParsedLora[];
  n: number;
}

export function buildBatchSubmissions(
  items: ParsedPromptItem[] = [],
  options: {
    edits?: Record<number, BatchItemEdit>;
    baseParams?: ParsedPromptParams;
    globalOverrides?: BatchParamOverrides;
    itemOverrides?: Record<number, BatchParamOverrides>;
    countPerItem?: number;
    isVideo?: boolean;
    hasShift?: boolean;
  } = {},
): BatchSubmission[] {
  const {
    edits = {},
    baseParams = {},
    globalOverrides = {},
    itemOverrides = {},
    countPerItem = 1,
    isVideo = false,
    hasShift,
  } = options;
  const safeCount = clampBatchCount(countPerItem, 1, 20);
  return (items || []).map((it, idx) => {
    const resolved = resolveBatchItemParams(
      baseParams,
      it?.params || {},
      globalOverrides,
      itemOverrides?.[idx] || {},
      { isVideo, hasShift },
    );
    return {
      title: it?.title || `图 ${idx + 1}`,
      prompt: edits?.[idx]?.prompt ?? it?.prompt ?? '',
      negative_prompt: edits?.[idx]?.negative_prompt ?? it?.negative_prompt ?? '',
      params: resolved.effective,
      loras: it?.loras || [],
      n: safeCount,
    };
  });
}

// ─────────────── Dynamic NativeFormField Schema Bridge ───────────────

export interface NativeSchemaParamBridge {
  positiveField: NativeFormField | null;
  negativeField: NativeFormField | null;
  widthField: NativeFormField | null;
  heightField: NativeFormField | null;
  stepsField: NativeFormField | null;
  cfgField: NativeFormField | null;
  shiftField: NativeFormField | null;
  seedField: NativeFormField | null;
  samplerField: NativeFormField | null;
  schedulerField: NativeFormField | null;
  denoiseField: NativeFormField | null;
  loraFields: NativeFormField[];
  baseParams: ParsedPromptParams;
}

export function inspectNativeBatchSchema(
  fields: NativeFormField[] = [],
  formValues: Record<string, unknown> = {},
): NativeSchemaParamBridge {
  const findByKey = (key: string) => fields.find((f) => f.key === key) || null;

  const positiveField = fields.find((f) => f.kind === 'prompt_positive') || null;
  const negativeField = fields.find((f) => f.kind === 'prompt_negative') || null;
  const widthField = findByKey('width');
  const heightField = findByKey('height');
  const stepsField = findByKey('steps') || fields.find((f) => f.input_name === 'steps') || null;
  const cfgField =
    findByKey('cfg')
    || findByKey('guidance')
    || fields.find((f) => f.input_name === 'cfg' || f.input_name === 'guidance')
    || null;
  const shiftField =
    fields.find((f) => f.input_name === 'shift')
    || fields.find((f) => f.key.startsWith('shift_') && f.input_name.includes('shift'))
    || null;
  const seedField = findByKey('seed') || fields.find((f) => f.kind === 'seed') || null;
  const samplerField =
    findByKey('sampler_name') || fields.find((f) => f.input_name === 'sampler_name') || null;
  const schedulerField =
    findByKey('scheduler') || fields.find((f) => f.input_name === 'scheduler') || null;
  const denoiseField = findByKey('denoise') || fields.find((f) => f.input_name === 'denoise') || null;
  const loraFields = fields.filter((f) => f.section === 'lora');

  const valOf = (field: NativeFormField | null): unknown =>
    field ? (formValues[field.key] !== undefined ? formValues[field.key] : field.default) : undefined;

  const baseParams: ParsedPromptParams = {};
  const setSanitized = (key: BatchParamKey, raw: unknown) => {
    const clean = sanitizeParamValue(key, raw);
    if (clean !== undefined) (baseParams as Record<string, number | string>)[key] = clean;
  };
  setSanitized('width', valOf(widthField));
  setSanitized('height', valOf(heightField));
  setSanitized('steps', valOf(stepsField));
  setSanitized('cfg', valOf(cfgField));
  setSanitized('shift', valOf(shiftField));
  setSanitized('seed', valOf(seedField));
  setSanitized('sampler', valOf(samplerField));
  setSanitized('scheduler', valOf(schedulerField));
  setSanitized('denoise', valOf(denoiseField));

  return {
    positiveField,
    negativeField,
    widthField,
    heightField,
    stepsField,
    cfgField,
    shiftField,
    seedField,
    samplerField,
    schedulerField,
    denoiseField,
    loraFields,
    baseParams,
  };
}

function normalizeLoraToken(raw: string): string {
  return String(raw || '')
    .split(/[\\/]/)
    .pop()!
    .replace(/\.safetensors$/i, '')
    .replace(/[^a-zA-Z0-9\u4e00-\u9fff]+/g, '')
    .toLowerCase();
}

export interface LoraMatchResult {
  matched: Array<{ lora: ParsedLora; field: NativeFormField }>;
  unmatched: ParsedLora[];
}

export function matchParsedLorasToFields(
  loras: ParsedLora[],
  loraFields: NativeFormField[],
): LoraMatchResult {
  const matched: Array<{ lora: ParsedLora; field: NativeFormField }> = [];
  const unmatched: ParsedLora[] = [];
  if (!loras.length) return { matched, unmatched };

  const candidates = loraFields.map((field) => {
    const labelSuffix = field.label.replace(/^LoRA\s*权重\s*·\s*/i, '');
    return {
      field,
      tokens: [normalizeLoraToken(labelSuffix), normalizeLoraToken(field.node_title)].filter(Boolean),
    };
  });

  for (const lora of loras) {
    const target = normalizeLoraToken(lora.name);
    if (!target) {
      unmatched.push(lora);
      continue;
    }
    const exact = candidates.find((c) => c.tokens.some((t) => t === target));
    const partial =
      exact
      || candidates.find((c) => c.tokens.some((t) => t.length >= 3 && (t.includes(target) || target.includes(t))));
    if (partial) {
      matched.push({ lora, field: partial.field });
    } else {
      unmatched.push(lora);
    }
  }

  return { matched, unmatched };
}

function alignDimension(value: number, field: NativeFormField | null): number {
  const step = Math.max(1, Number(field?.step || 8) || 8);
  const min = Math.max(step, Number(field?.min || 64) || 64);
  const max = Math.max(min, Number(field?.max || 4096) || 4096);
  const rounded = Math.round(value / step) * step;
  return Math.max(min, Math.min(max, rounded));
}

export interface MappedNativeSubmission {
  values: Record<string, unknown>;
  randomizeSeed: boolean;
  ignoredParamKeys: BatchParamKey[];
  matchedLoras: Array<{ lora: ParsedLora; field: NativeFormField }>;
  unmatchedLoras: ParsedLora[];
}

export function mapBatchSubmissionToNativeValues(
  submission: BatchSubmission,
  bridge: NativeSchemaParamBridge,
  options: {
    baseFormValues: Record<string, unknown>;
    defaultRandomizeSeed: boolean;
    stripUnmatchedLoras?: boolean;
    stripLoraFn?: (text: string, predicate?: (lora: ParsedLora) => boolean) => string;
    composePositive?: (raw: string) => string;
    composeNegative?: (raw: string) => string;
  },
): MappedNativeSubmission {
  const {
    baseFormValues,
    defaultRandomizeSeed,
    stripUnmatchedLoras = true,
    stripLoraFn,
    composePositive,
    composeNegative,
  } = options;

  const values: Record<string, unknown> = { ...baseFormValues };
  const ignoredParamKeys: BatchParamKey[] = [];

  const loraMatch = matchParsedLorasToFields(submission.loras || [], bridge.loraFields);
  const matchedNames = new Set(loraMatch.matched.map((m) => m.lora.name.toLowerCase()));

  // 应用命中的 LoRA 强度到对应工作流节点字段
  for (const { lora, field } of loraMatch.matched) {
    const min = typeof field.min === 'number' ? field.min : -2.0;
    const max = typeof field.max === 'number' ? field.max : 3.0;
    values[field.key] = Math.max(min, Math.min(max, lora.strength));
  }

  // 根据策略从提示词中剥离 LoRA 标签（已命中工作流节点的总是剥离，未命中的默认剥离且可切换）
  let cleanedPrompt = submission.prompt;
  if (stripLoraFn && cleanedPrompt.includes('<lora:')) {
    cleanedPrompt = stripLoraFn(cleanedPrompt, (lora) => {
      if (matchedNames.has(lora.name.toLowerCase())) return true;
      return stripUnmatchedLoras;
    });
  }

  if (bridge.positiveField) {
    values[bridge.positiveField.key] = composePositive ? composePositive(cleanedPrompt) : cleanedPrompt;
  }
  if (bridge.negativeField) {
    values[bridge.negativeField.key] = composeNegative
      ? composeNegative(submission.negative_prompt)
      : submission.negative_prompt;
  }

  const p = submission.params || {};
  if (p.width !== undefined) {
    if (bridge.widthField) values[bridge.widthField.key] = alignDimension(p.width, bridge.widthField);
    else ignoredParamKeys.push('width');
  }
  if (p.height !== undefined) {
    if (bridge.heightField) values[bridge.heightField.key] = alignDimension(p.height, bridge.heightField);
    else ignoredParamKeys.push('height');
  }
  if (p.steps !== undefined) {
    if (bridge.stepsField) values[bridge.stepsField.key] = p.steps;
    else ignoredParamKeys.push('steps');
  }
  if (p.cfg !== undefined) {
    if (bridge.cfgField) values[bridge.cfgField.key] = p.cfg;
    else ignoredParamKeys.push('cfg');
  }
  if (p.shift !== undefined) {
    if (bridge.shiftField) values[bridge.shiftField.key] = p.shift;
    else ignoredParamKeys.push('shift');
  }
  if (p.denoise !== undefined) {
    if (bridge.denoiseField) values[bridge.denoiseField.key] = p.denoise;
    else ignoredParamKeys.push('denoise');
  }
  if (p.sampler !== undefined) {
    if (bridge.samplerField) values[bridge.samplerField.key] = p.sampler;
    else ignoredParamKeys.push('sampler');
  }
  if (p.scheduler !== undefined) {
    if (bridge.schedulerField) values[bridge.schedulerField.key] = p.scheduler;
    else ignoredParamKeys.push('scheduler');
  }

  let randomizeSeed = defaultRandomizeSeed;
  if (p.seed !== undefined) {
    if (bridge.seedField) {
      if (p.seed >= 0) {
        values[bridge.seedField.key] = p.seed;
        randomizeSeed = false;
      } else {
        randomizeSeed = true;
      }
    } else {
      ignoredParamKeys.push('seed');
    }
  }

  return {
    values,
    randomizeSeed,
    ignoredParamKeys,
    matchedLoras: loraMatch.matched,
    unmatchedLoras: loraMatch.unmatched,
  };
}
