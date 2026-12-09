import type { FixedPromptSlot } from './fixed-prompts';

export type MossCanvasType = 'single' | 'multi_panel' | 'collage';
export type MossItemLabel = 'character' | 'object' | 'text';
export type MossBBox = [number, number, number, number];

export interface MossLayoutItem {
  label: MossItemLabel;
  caption: string;
  text?: string;
  tags?: string[];
  palette?: string[];
  bbox: MossBBox;
}

export interface MossLayoutSummary {
  meta?: string[];
  canvas?: MossCanvasType;
  caption: string;
  palette?: string[];
}

export interface MossLayoutDraft {
  width: number;
  height: number;
  bbox_coord_space: 'abs';
  bbox_format: 'xyxy';
  summary: MossLayoutSummary;
  items: MossLayoutItem[];
}

export interface MossLayoutPresetItem {
  label: MossItemLabel;
  caption: string;
  text?: string;
  box: [number, number, number, number];
}

export interface MossLayoutPreset {
  id: string;
  label: string;
  canvas: MossCanvasType;
  meta: string[];
  caption: string;
  items: MossLayoutPresetItem[];
}

export interface ParseMossLayoutResult {
  ok: boolean;
  draft: MossLayoutDraft | null;
  outOfBounds: boolean;
  hasTextItems: boolean;
  sourceWidth?: number;
  sourceHeight?: number;
  error: string;
}

export const MOSS_AI_LAYOUT_PRESET_ID = 'builtin:creation_moss_layout';

export const MOSS_CANVAS_TYPES: ReadonlyArray<readonly [MossCanvasType, string]> = [
  ['single', '单画幅海报 / 插画'],
  ['multi_panel', '多格漫画分镜'],
  ['collage', '拼贴视觉页'],
];

export const MOSS_ITEM_LABELS: ReadonlyArray<readonly [MossItemLabel, string]> = [
  ['character', '角色主体'],
  ['object', '物体 / 分格 / 场景'],
  ['text', '文字 / 标题 / 拟声词'],
];

export const MOSS_LABEL_SHORT: Record<MossItemLabel, string> = {
  character: '角色',
  object: '物体/分格',
  text: '文字',
};

const MOSS_WORKFLOW_RE = /\bmoss(?:[-_ ]?image)?\b/i;
const NEG_TEXT_CONFLICT_RE = /(?:^|,)\s*(?:text|words|letters|typography|speech bubbles?|dialogue)\s*(?:,|$)/i;
const NEG_TEXT_CONFLICT_TOKENS = new Set([
  'text',
  'words',
  'letters',
  'typography',
  'speech bubble',
  'speech bubbles',
  'dialogue',
]);

export function isMossWorkflowMeta(
  workflowPath?: string | null,
  presetId?: string | null,
  title?: string | null,
): boolean {
  const haystack = `${workflowPath || ''} ${presetId || ''} ${title || ''}`.replace(/[_./\\-]+/g, ' ');
  return MOSS_WORKFLOW_RE.test(haystack);
}

export function snap16(value: unknown, fallback = 832): number {
  const n = Number(value);
  if (!Number.isFinite(n) || n <= 0) return fallback;
  return Math.max(256, Math.round(n / 16) * 16);
}

function ceil16(value: unknown, fallback = 832): number {
  const n = Number(value);
  if (!Number.isFinite(n) || n <= 0) return fallback;
  return Math.max(256, Math.ceil(n / 16) * 16);
}

function normalizeLabel(raw: unknown): MossItemLabel {
  if (raw === 'character' || raw === 'object' || raw === 'text') return raw;
  const low = String(raw || '').trim().toLowerCase();
  if (low === 'character' || low === 'person' || low === 'portrait') return 'character';
  if (low === 'text' || low === 'title' || low === 'typography' || low === 'caption') return 'text';
  return 'object';
}

function normalizeCanvas(raw: unknown): MossCanvasType {
  if (raw === 'single' || raw === 'multi_panel' || raw === 'collage') return raw;
  return 'single';
}

function enclosePixelBox(box: MossBBox, width: number, height: number, label: string): MossBBox {
  if (!Array.isArray(box) || box.length !== 4) {
    throw new Error(`${label} bbox 必须是 [x1, y1, x2, y2]`);
  }
  const nums = box.map(Number);
  if (nums.some((v) => !Number.isFinite(v))) {
    throw new Error(`${label} bbox 必须包含 4 个有效数字`);
  }
  const [x1, y1, x2, y2] = nums;
  if (!(x1 < x2 && y1 < y2)) {
    throw new Error(`${label} 宽高必须大于 0`);
  }
  if (x1 < 0 || y1 < 0 || x2 > width || y2 > height) {
    throw new Error(`${label} 越出 ${width}×${height} 画布范围`);
  }
  const halfW = Math.trunc(width / 2);
  const halfH = Math.trunc(height / 2);
  const cy1 = Math.floor(Math.round(y1 * 1e9) / 1e9) - halfH;
  const cx1 = Math.floor(Math.round(x1 * 1e9) / 1e9) - halfW;
  const cy2 = Math.ceil(Math.round(y2 * 1e9) / 1e9) - halfH;
  const cx2 = Math.ceil(Math.round(x2 * 1e9) / 1e9) - halfW;
  if (!(cy1 < cy2 && cx1 < cx2)) {
    throw new Error(`${label} 坐标框过小`);
  }
  return [cy1, cx1, cy2, cx2];
}

/**
 * Compile a top-left `abs` + `xyxy` Layout draft into MOSS-Image's native
 * single-line `abs_centralized` + `yxyx` JSON prompt string.
 */
export function compileMossLayout(draft: MossLayoutDraft): string {
  if (!draft || typeof draft !== 'object' || Array.isArray(draft)) {
    throw new Error('Layout 草稿必须是 JSON 对象');
  }
  const { width, height, bbox_coord_space, bbox_format, summary, items } = draft;
  for (const [name, val] of [
    ['width', width],
    ['height', height],
  ] as const) {
    if (!Number.isInteger(val) || val <= 0 || val % 16 !== 0) {
      throw new Error(`${name} 必须是 16 的正整数倍（当前：${val}）`);
    }
  }
  if (bbox_coord_space !== 'abs') {
    throw new Error('草稿 bbox_coord_space 必须为 "abs"');
  }
  if (bbox_format !== 'xyxy') {
    throw new Error('草稿 bbox_format 必须为 "xyxy"');
  }
  if (!Array.isArray(items) || items.length === 0) {
    throw new Error('items 至少需要 1 个排版区块');
  }
  if (!summary || typeof summary !== 'object' || typeof summary.caption !== 'string' || !summary.caption.trim()) {
    throw new Error('summary.caption 不能为空');
  }
  if (summary.canvas !== undefined && !['single', 'multi_panel', 'collage'].includes(summary.canvas)) {
    throw new Error('summary.canvas 必须是 single、multi_panel 或 collage');
  }

  const outSummary: Record<string, unknown> = {
    ...(Array.isArray(summary.meta) && summary.meta.length
      ? { meta: summary.meta.map(String).map((s) => s.trim()).filter(Boolean) }
      : {}),
    ...(summary.canvas ? { canvas: summary.canvas } : {}),
    caption: summary.caption.trim(),
    ...(Array.isArray(summary.palette) && summary.palette.length
      ? { palette: summary.palette.map(String).map((s) => s.trim()).filter(Boolean) }
      : {}),
  };

  const compiledItems = items.map((item, idx) => {
    const loc = `第 ${idx + 1} 个区块`;
    if (!item || typeof item !== 'object') throw new Error(`${loc} 格式无效`);
    if (!['object', 'character', 'text'].includes(item.label)) {
      throw new Error(`${loc} 类别必须是 character、object 或 text`);
    }
    if (typeof item.caption !== 'string' || !item.caption.trim()) {
      throw new Error(`${loc} 的视觉描述 caption 不能为空`);
    }
    if (item.label === 'text' && (typeof item.text !== 'string' || !item.text.trim())) {
      throw new Error(`${loc} 是文字区块，必须填写要渲染的准确文字`);
    }
    return {
      label: item.label,
      caption: item.caption.trim(),
      ...(typeof item.text === 'string' && item.text.length ? { text: item.text } : {}),
      ...(Array.isArray(item.tags) && item.tags.length ? { tags: item.tags.map(String).filter(Boolean) } : {}),
      ...(Array.isArray(item.palette) && item.palette.length
        ? { palette: item.palette.map(String).filter(Boolean) }
        : {}),
      bbox: enclosePixelBox(item.bbox, width, height, loc),
    };
  });

  return JSON.stringify({
    summary: outSummary,
    items: compiledItems,
    bbox_coord_space: 'abs_centralized',
    bbox_format: 'yxyx',
  });
}

function unwrapJsonString(raw: unknown): string {
  if (!raw || typeof raw !== 'string') return '';
  const trimmed = raw.trim();
  const fenced = trimmed.match(/^```(?:json)?\s*([\s\S]*?)\s*```$/i);
  if (fenced) return fenced[1].trim();
  const embeddedFence = trimmed.match(/```(?:json)?\s*\r?\n([\s\S]*?)\r?\n?\s*```/i);
  if (embeddedFence) return embeddedFence[1].trim();
  if (!trimmed.startsWith('{')) {
    const first = trimmed.indexOf('{');
    const last = trimmed.lastIndexOf('}');
    if (first >= 0 && last > first) {
      return trimmed.slice(first, last + 1).trim();
    }
  }
  return trimmed;
}

/** True when `text` is a compiled MOSS-Image native `abs_centralized` + `yxyx` layout prompt. */
export function isMossLayoutPrompt(text: unknown): boolean {
  if (!text || typeof text !== 'string') return false;
  const cleaned = unwrapJsonString(text);
  if (!cleaned.startsWith('{') || !cleaned.endsWith('}')) return false;
  try {
    const parsed = JSON.parse(cleaned) as Record<string, unknown>;
    const summary = parsed?.summary as Record<string, unknown> | undefined;
    return Boolean(
      parsed
        && typeof parsed === 'object'
        && !Array.isArray(parsed)
        && typeof summary?.caption === 'string'
        && summary.caption.trim()
        && Array.isArray(parsed.items)
        && parsed.items.length > 0
        && parsed.bbox_coord_space === 'abs_centralized'
        && parsed.bbox_format === 'yxyx',
    );
  } catch {
    return false;
  }
}

/** True when `raw` is either an `abs/xyxy` draft or compiled `abs_centralized/yxyx` MOSS Layout object/JSON. */
export function isAnyMossLayoutJson(raw: unknown): boolean {
  let obj: Record<string, unknown> | null = null;
  if (raw && typeof raw === 'object' && !Array.isArray(raw)) {
    obj = raw as Record<string, unknown>;
  } else if (typeof raw === 'string') {
    const cleaned = unwrapJsonString(raw);
    if (!cleaned.startsWith('{') || !cleaned.endsWith('}')) return false;
    try {
      const parsed = JSON.parse(cleaned) as unknown;
      if (parsed && typeof parsed === 'object' && !Array.isArray(parsed)) {
        obj = parsed as Record<string, unknown>;
      }
    } catch {
      return false;
    }
  }
  if (!obj) return false;
  const summary = obj.summary as Record<string, unknown> | undefined;
  const items = obj.items;
  if (!summary || typeof summary !== 'object' || typeof summary.caption !== 'string') return false;
  if (!Array.isArray(items) || items.length === 0) return false;
  const coordSpace = obj.bbox_coord_space;
  const bboxFormat = obj.bbox_format;
  if (coordSpace === 'abs_centralized' && bboxFormat === 'yxyx') return true;
  if (coordSpace === 'abs' && bboxFormat === 'xyxy') return true;
  // Also recognize LLM draft objects where items have label + caption + 4-number bbox
  return items.every(
    (it) =>
      Boolean(it && typeof it === 'object')
      && Array.isArray((it as Record<string, unknown>).bbox)
      && ((it as Record<string, unknown>).bbox as unknown[]).length === 4,
  );
}

export function parseMossLayoutPrompt(
  raw: unknown,
  width = 832,
  height = 1248,
): ParseMossLayoutResult {
  const targetW = snap16(width, 832);
  const targetH = snap16(height, 1248);

  let parsed: Record<string, unknown>;
  if (raw && typeof raw === 'object' && !Array.isArray(raw)) {
    parsed = raw as Record<string, unknown>;
  } else {
    const cleaned = unwrapJsonString(raw);
    if (!cleaned.startsWith('{')) {
      return { ok: false, draft: null, outOfBounds: false, hasTextItems: false, error: '内容不是 JSON 对象' };
    }
    try {
      const obj = JSON.parse(cleaned) as unknown;
      if (!obj || typeof obj !== 'object' || Array.isArray(obj)) {
        return { ok: false, draft: null, outOfBounds: false, hasTextItems: false, error: '内容不是 JSON 对象' };
      }
      parsed = obj as Record<string, unknown>;
    } catch (e) {
      const msg = e instanceof Error ? e.message : String(e);
      return { ok: false, draft: null, outOfBounds: false, hasTextItems: false, error: `JSON 解析失败：${msg}` };
    }
  }

  const rawSummary = parsed.summary as Record<string, unknown> | undefined;
  const rawItems = parsed.items;
  if (!rawSummary || typeof rawSummary !== 'object' || typeof rawSummary.caption !== 'string' || !rawSummary.caption.trim() || !Array.isArray(rawItems) || !rawItems.length) {
    return { ok: false, draft: null, outOfBounds: false, hasTextItems: false, error: '缺少 summary.caption 或 items' };
  }

  let outOfBounds = false;
  let sourceW = targetW;
  let sourceH = targetH;
  let items: MossLayoutItem[];

  const coordSpace = parsed.bbox_coord_space;
  const bboxFormat = parsed.bbox_format;

  if (coordSpace === 'abs_centralized' && bboxFormat === 'yxyx') {
    const halfW = Math.trunc(targetW / 2);
    const halfH = Math.trunc(targetH / 2);
    let maxAbsX = 0;
    let maxAbsY = 0;
    for (const rawItem of rawItems) {
      const item = rawItem as Record<string, unknown>;
      if (!Array.isArray(item?.bbox) || item.bbox.length !== 4) {
        return { ok: false, draft: null, outOfBounds: false, hasTextItems: false, error: '存在格式错误的 bbox' };
      }
      const [cy1, cx1, cy2, cx2] = item.bbox.map(Number);
      if ([cy1, cx1, cy2, cx2].some((v) => !Number.isFinite(v))) {
        return { ok: false, draft: null, outOfBounds: false, hasTextItems: false, error: 'bbox 包含非法数字' };
      }
      maxAbsX = Math.max(maxAbsX, Math.abs(cx1), Math.abs(cx2));
      maxAbsY = Math.max(maxAbsY, Math.abs(cy1), Math.abs(cy2));
      if (cx1 < -halfW || cx2 > halfW || cy1 < -halfH || cy2 > halfH) {
        outOfBounds = true;
      }
    }
    if (outOfBounds) {
      sourceW = Math.max(targetW, ceil16(Math.ceil(maxAbsX * 2), targetW));
      sourceH = Math.max(targetH, ceil16(Math.ceil(maxAbsY * 2), targetH));
    }
    const useHalfW = Math.trunc(sourceW / 2);
    const useHalfH = Math.trunc(sourceH / 2);
    items = rawItems.map((rawItem) => {
      const item = rawItem as Record<string, unknown>;
      const [cy1, cx1, cy2, cx2] = (item.bbox as unknown[]).map(Number);
      const label = normalizeLabel(item.label);
      return {
        label,
        caption: String(item.caption || ''),
        ...(typeof item.text === 'string' && item.text.length ? { text: item.text } : {}),
        ...(Array.isArray(item.tags) ? { tags: item.tags.map(String) } : {}),
        ...(Array.isArray(item.palette) ? { palette: item.palette.map(String) } : {}),
        bbox: [cx1 + useHalfW, cy1 + useHalfH, cx2 + useHalfW, cy2 + useHalfH] as MossBBox,
      };
    });
  } else if (
    (coordSpace === 'abs' && bboxFormat === 'xyxy')
    || (coordSpace === undefined && bboxFormat === undefined)
  ) {
    const hasExplicitW = Number.isFinite(Number(parsed.width)) && Number(parsed.width) > 0;
    const hasExplicitH = Number.isFinite(Number(parsed.height)) && Number(parsed.height) > 0;
    sourceW = hasExplicitW ? snap16(parsed.width, targetW) : targetW;
    sourceH = hasExplicitH ? snap16(parsed.height, targetH) : targetH;
    outOfBounds = sourceW !== targetW || sourceH !== targetH;
    let maxX = 0;
    let maxY = 0;
    items = rawItems.map((rawItem) => {
      const item = rawItem as Record<string, unknown>;
      const rawBox = Array.isArray(item?.bbox) && item.bbox.length === 4 ? item.bbox : [0, 0, 128, 128];
      const [x1, y1, x2, y2] = rawBox.map((n) => (Number.isFinite(Number(n)) ? Math.round(Number(n)) : 0));
      maxX = Math.max(maxX, x1, x2);
      maxY = Math.max(maxY, y1, y2);
      if (x1 < 0 || y1 < 0 || x2 > targetW || y2 > targetH) outOfBounds = true;
      const label = normalizeLabel(item?.label);
      return {
        label,
        caption: String(item?.caption || ''),
        ...(typeof item?.text === 'string' && item.text.length ? { text: item.text } : {}),
        ...(Array.isArray(item?.tags) ? { tags: item.tags.map(String) } : {}),
        ...(Array.isArray(item?.palette) ? { palette: item.palette.map(String) } : {}),
        bbox: [x1, y1, x2, y2] as MossBBox,
      };
    });
    if (!hasExplicitW && maxX > sourceW) {
      sourceW = ceil16(maxX, sourceW);
      outOfBounds = true;
    }
    if (!hasExplicitH && maxY > sourceH) {
      sourceH = ceil16(maxY, sourceH);
      outOfBounds = true;
    }
  } else {
    return {
      ok: false,
      draft: null,
      outOfBounds: false,
      hasTextItems: false,
      error: '仅支持 abs_centralized/yxyx 或 abs/xyxy 格式',
    };
  }

  const draft: MossLayoutDraft = {
    width: sourceW,
    height: sourceH,
    bbox_coord_space: 'abs',
    bbox_format: 'xyxy',
    summary: {
      meta: Array.isArray(rawSummary.meta) ? rawSummary.meta.map(String).filter(Boolean) : [],
      canvas: normalizeCanvas(rawSummary.canvas),
      caption: String(rawSummary.caption || ''),
      ...(Array.isArray(rawSummary.palette) ? { palette: rawSummary.palette.map(String).filter(Boolean) } : {}),
    },
    items,
  };

  return {
    ok: true,
    draft,
    outOfBounds,
    hasTextItems: items.some((it) => it.label === 'text'),
    sourceWidth: sourceW,
    sourceHeight: sourceH,
    error: '',
  };
}

export function fitMossLayoutToCanvas(
  draft: MossLayoutDraft,
  newWidth: number,
  newHeight: number,
): MossLayoutDraft {
  const targetW = snap16(newWidth, 832);
  const targetH = snap16(newHeight, 1248);
  const oldW = Number(draft?.width) || targetW;
  const oldH = Number(draft?.height) || targetH;
  const sx = targetW / oldW;
  const sy = targetH / oldH;

  const items: MossLayoutItem[] = (draft.items || []).map((item) => {
    const [rawX1, rawY1, rawX2, rawY2] = item.bbox || [0, 0, oldW, oldH];
    const ox1 = Math.min(rawX1, rawX2);
    const oy1 = Math.min(rawY1, rawY2);
    const ox2 = Math.max(rawX1, rawX2);
    const oy2 = Math.max(rawY1, rawY2);
    let x1 = Math.max(0, Math.min(targetW - 16, Math.round(ox1 * sx)));
    let y1 = Math.max(0, Math.min(targetH - 16, Math.round(oy1 * sy)));
    let x2 = Math.max(x1 + 16, Math.min(targetW, Math.round(ox2 * sx)));
    let y2 = Math.max(y1 + 16, Math.min(targetH, Math.round(oy2 * sy)));
    if (x2 - x1 < 16) x1 = Math.max(0, x2 - 16);
    if (y2 - y1 < 16) y1 = Math.max(0, y2 - 16);
    return { ...item, bbox: [x1, y1, x2, y2] as MossBBox };
  });

  return {
    ...draft,
    width: targetW,
    height: targetH,
    bbox_coord_space: 'abs',
    bbox_format: 'xyxy',
    items,
  };
}

export function rescaleCompiledMossLayout(
  promptText: string,
  targetWidth: number,
  targetHeight: number,
): string {
  const parsed = parseMossLayoutPrompt(promptText, targetWidth, targetHeight);
  if (!parsed.ok || !parsed.draft) return promptText;
  const fitted = fitMossLayoutToCanvas(parsed.draft, targetWidth, targetHeight);
  return compileMossLayout(fitted);
}

export function injectTriggerIntoMossLayout(promptText: string, trigger: string): string {
  const cleanTrigger = String(trigger || '').trim();
  if (!cleanTrigger) return promptText || '';
  if (!isMossLayoutPrompt(promptText)) {
    const cur = String(promptText || '');
    if (cur.includes(cleanTrigger)) return cur;
    return `${cur}${cur ? ', ' : ''}${cleanTrigger}`;
  }
  const parsed = JSON.parse(unwrapJsonString(promptText)) as { summary: { caption: string } };
  const cap = String(parsed.summary?.caption || '').trim();
  if (cap.toLowerCase().includes(cleanTrigger.toLowerCase())) return promptText;
  parsed.summary.caption = `${cleanTrigger}, ${cap}`;
  return JSON.stringify(parsed);
}

/**
 * Safely compose a FixedPromptSlot into a compiled MOSS Layout JSON's `summary.caption`
 * so the JSON structure stays 100% valid for MOSS-Image.
 */
export function composeFixedPromptIntoMossLayout(
  promptText: string,
  slot: FixedPromptSlot | null | undefined,
): string {
  if (!slot || !slot.enabled || !isMossLayoutPrompt(promptText)) return promptText;
  const fixedText = String(slot.text || '').trim();
  if (!fixedText) return promptText;
  const sep = slot.separator === 'newline' ? '\n' : slot.separator === 'space' ? ' ' : ', ';
  try {
    const parsed = JSON.parse(unwrapJsonString(promptText)) as {
      summary?: { caption?: string };
    };
    if (!parsed?.summary || typeof parsed.summary.caption !== 'string') return promptText;
    const cap = parsed.summary.caption.trim();
    if (cap.toLowerCase().includes(fixedText.toLowerCase())) return promptText;
    parsed.summary.caption =
      slot.position === 'suffix'
        ? (cap ? `${cap}${sep}${fixedText}` : fixedText)
        : (cap ? `${fixedText}${sep}${cap}` : fixedText);
    return JSON.stringify(parsed);
  } catch {
    return promptText;
  }
}

export function hasNegativeTextConflicts(negativePrompt: string): boolean {
  if (!negativePrompt) return false;
  return NEG_TEXT_CONFLICT_RE.test(negativePrompt);
}

export function stripNegativeTextConflicts(negativePrompt: string): string {
  if (!negativePrompt || typeof negativePrompt !== 'string') return '';
  return negativePrompt
    .split(',')
    .map((part) => part.trim())
    .filter((part) => part && !NEG_TEXT_CONFLICT_TOKENS.has(part.toLowerCase()))
    .join(', ');
}

/**
 * Build the structured `moss_layout_draft` snapshot passed inside `params_snapshot`
 * to `/api/llm/generations` so the LLM sees exact numbered boxes `#1..#N` and coordinates.
 */
export function buildMossLayoutDraftSnapshotForLlm(
  draft: MossLayoutDraft,
  lockCoordinates: boolean,
): Record<string, unknown> {
  return {
    width: draft.width,
    height: draft.height,
    canvas: draft.summary.canvas || 'single',
    lock_coordinates: lockCoordinates,
    summary: {
      meta: draft.summary.meta || [],
      caption: draft.summary.caption || '',
    },
    items: draft.items.map((item, idx) => ({
      index: idx + 1,
      label: item.label,
      bbox: [...item.bbox],
      caption: item.caption || '',
      ...(item.label === 'text' ? { text: item.text || '' } : {}),
    })),
  };
}

/**
 * Generate a numbered starter instruction template for the current boxes on the canvas,
 * e.g. `#1（角色）：...`, `#2（文字）：...`.
 */
export function buildNumberedBoxInstructionTemplate(draft: MossLayoutDraft): string {
  const lines = ['整体画风与光影：'];
  draft.items.forEach((item, idx) => {
    const badge = MOSS_LABEL_SHORT[item.label] || item.label;
    lines.push(`#${idx + 1}（${badge}）：`);
  });
  return lines.join('\n');
}

export interface ApplyLlmMossLayoutResult {
  ok: boolean;
  draft: MossLayoutDraft | null;
  updatedBoxes: number;
  totalBoxes: number;
  preservedCoords: boolean;
  error: string;
}

/**
 * Merge LLM-generated MOSS Layout JSON back into the active canvas draft.
 * - When `preserveCoordinates` is true, keeps the exact user-drawn box count and `bbox` coordinates,
 *   mapping LLM items by `index` (`#1..#N`) first and then by array position.
 * - When `preserveCoordinates` is false, adopts the LLM's boxes fitted cleanly to `currentDraft.width × height`.
 */
export function applyLlmMossLayoutToDraft(
  currentDraft: MossLayoutDraft,
  llmOutput: unknown,
  opts: { preserveCoordinates?: boolean } = {},
): ApplyLlmMossLayoutResult {
  const preserveCoordinates = (opts.preserveCoordinates ?? true) && currentDraft.items.length > 0;

  // First try raw JSON extraction to inspect optional explicit `index` fields
  let rawObj: Record<string, unknown> | null = null;
  if (llmOutput && typeof llmOutput === 'object' && !Array.isArray(llmOutput)) {
    rawObj = llmOutput as Record<string, unknown>;
  } else if (typeof llmOutput === 'string') {
    const cleaned = unwrapJsonString(llmOutput);
    try {
      const parsedJson = JSON.parse(cleaned) as unknown;
      if (parsedJson && typeof parsedJson === 'object' && !Array.isArray(parsedJson)) {
        rawObj = parsedJson as Record<string, unknown>;
      }
    } catch (err) {
      return {
        ok: false,
        draft: null,
        updatedBoxes: 0,
        totalBoxes: currentDraft.items.length,
        preservedCoords: preserveCoordinates,
        error: `AI 输出不是合法 JSON：${err instanceof Error ? err.message : String(err)}`,
      };
    }
  }

  if (!rawObj) {
    return {
      ok: false,
      draft: null,
      updatedBoxes: 0,
      totalBoxes: currentDraft.items.length,
      preservedCoords: preserveCoordinates,
      error: 'AI 输出为空或不是 JSON 对象',
    };
  }

  if (!preserveCoordinates) {
    const parsed = parseMossLayoutPrompt(rawObj, currentDraft.width, currentDraft.height);
    if (!parsed.ok || !parsed.draft) {
      return {
        ok: false,
        draft: null,
        updatedBoxes: 0,
        totalBoxes: currentDraft.items.length,
        preservedCoords: false,
        error: parsed.error || '无法解析 AI 生成的 MOSS 坐标排版',
      };
    }
    const fitted = fitMossLayoutToCanvas(parsed.draft, currentDraft.width, currentDraft.height);
    // Guarantee non-empty text for text items
    const sanitizedItems: MossLayoutItem[] = fitted.items.map((it) => ({
      ...it,
      caption: it.caption.trim() || 'Clean visual element inside this layout region.',
      ...(it.label === 'text' ? { text: (it.text || '').trim() || '主标题' } : {}),
    }));
    return {
      ok: true,
      draft: { ...fitted, items: sanitizedItems },
      updatedBoxes: sanitizedItems.length,
      totalBoxes: sanitizedItems.length,
      preservedCoords: false,
      error: '',
    };
  }

  // Coordinate-locked backfill: match #1..#N by explicit `index` or positional fallback, keeping user bboxes verbatim
  const rawSummary = rawObj.summary as Record<string, unknown> | undefined;
  const rawItems = Array.isArray(rawObj.items) ? rawObj.items : [];
  if (!rawItems.length && (!rawSummary || typeof rawSummary.caption !== 'string')) {
    return {
      ok: false,
      draft: null,
      updatedBoxes: 0,
      totalBoxes: currentDraft.items.length,
      preservedCoords: true,
      error: 'AI 输出缺少 summary 或 items 字段',
    };
  }

  const byOneBasedIndex = new Map<number, Record<string, unknown>>();
  rawItems.forEach((entry) => {
    if (!entry || typeof entry !== 'object' || Array.isArray(entry)) return;
    const rec = entry as Record<string, unknown>;
    const idxNum = Number(rec.index);
    if (Number.isInteger(idxNum) && idxNum >= 1 && idxNum <= currentDraft.items.length && !byOneBasedIndex.has(idxNum)) {
      byOneBasedIndex.set(idxNum, rec);
    }
  });

  let updatedBoxes = 0;
  const nextItems: MossLayoutItem[] = currentDraft.items.map((orig, idx) => {
    const matched =
      byOneBasedIndex.get(idx + 1)
      || (rawItems[idx] && typeof rawItems[idx] === 'object' && !Array.isArray(rawItems[idx])
        ? (rawItems[idx] as Record<string, unknown>)
        : null);
    if (!matched) return orig;

    const nextCaption = typeof matched.caption === 'string' && matched.caption.trim()
      ? matched.caption.trim()
      : orig.caption;
    const nextLabel = matched.label ? normalizeLabel(matched.label) : orig.label;
    const nextText =
      nextLabel === 'text'
        ? (typeof matched.text === 'string' && matched.text.trim() ? matched.text : orig.text || '主标题')
        : undefined;

    updatedBoxes += 1;
    const nextItem: MossLayoutItem = {
      ...orig,
      label: nextLabel,
      caption: nextCaption,
      bbox: [...orig.bbox] as MossBBox,
    };
    if (nextLabel === 'text') {
      nextItem.text = nextText;
    } else {
      delete nextItem.text;
    }
    return nextItem;
  });

  const nextSummary: MossLayoutSummary = {
    ...currentDraft.summary,
    ...(rawSummary && typeof rawSummary.caption === 'string' && rawSummary.caption.trim()
      ? { caption: rawSummary.caption.trim() }
      : {}),
    ...(rawSummary && Array.isArray(rawSummary.meta) && rawSummary.meta.length
      ? { meta: rawSummary.meta.map(String).map((s) => s.trim()).filter(Boolean) }
      : {}),
    ...(rawSummary && typeof rawSummary.canvas === 'string'
      ? { canvas: normalizeCanvas(rawSummary.canvas) }
      : {}),
  };

  return {
    ok: true,
    draft: {
      ...currentDraft,
      summary: nextSummary,
      items: nextItems,
    },
    updatedBoxes,
    totalBoxes: nextItems.length,
    preservedCoords: true,
    error: '',
  };
}

/**
 * Normalize an LLM-produced MOSS Layout JSON (abs/xyxy or abs_centralized/yxyx)
 * directly into compiled official `abs_centralized/yxyx` single-line JSON for NativeCreatePage.
 */
export function normalizeLlmMossLayoutToCompiled(
  raw: unknown,
  targetWidth: number,
  targetHeight: number,
): { ok: true; compiled: string; width: number; height: number; hasTextItems: boolean } | { ok: false; error: string } {
  const w16 = snap16(targetWidth, 832);
  const h16 = snap16(targetHeight, 1248);
  const parsed = parseMossLayoutPrompt(raw, w16, h16);
  if (!parsed.ok || !parsed.draft) {
    return { ok: false, error: parsed.error || '无法解析 MOSS 排版 JSON' };
  }
  const fitted = fitMossLayoutToCanvas(parsed.draft, w16, h16);
  const sanitized: MossLayoutDraft = {
    ...fitted,
    items: fitted.items.map((it) => ({
      ...it,
      caption: it.caption.trim() || 'Visual element inside layout box.',
      ...(it.label === 'text' ? { text: (it.text || '').trim() || '主标题' } : {}),
    })),
  };
  try {
    const compiled = compileMossLayout(sanitized);
    return {
      ok: true,
      compiled,
      width: sanitized.width,
      height: sanitized.height,
      hasTextItems: sanitized.items.some((it) => it.label === 'text'),
    };
  } catch (err) {
    return { ok: false, error: err instanceof Error ? err.message : String(err) };
  }
}

export const MOSS_LAYOUT_PRESETS: MossLayoutPreset[] = [
  {
    id: 'poster-guochao',
    label: '国潮书法海报',
    canvas: 'single',
    meta: ['poster', 'editorial', 'guochao'],
    caption:
      'A dramatic Chinese dark-fantasy key visual poster in lush ink-and-gouache illustration, glowing vermilion maple leaves drifting across warm obsidian shadows, bold layered depth typography.',
    items: [
      {
        label: 'text',
        caption:
          'Massive vertical Chinese brush calligraphy headline in rich vermilion ink layered cleanly behind the heroine shoulders for editorial depth, crisp strokes.',
        text: '山海\n绘卷',
        box: [0.06, 0.05, 0.42, 0.44],
      },
      {
        label: 'character',
        caption:
          'Full three-quarter hero portrait of a striking Chinese swordswoman in flowing crimson-and-black embroidered silk robes, chin turned over shoulder, razor-sharp eyes, loose strands caught in rim light, hair partially overlapping the large calligraphy behind her.',
        box: [0.16, 0.14, 0.9, 0.92],
      },
      {
        label: 'text',
        caption:
          'Sleek cream serif vertical or stacked bilingual sub-headline in the upper-right negative space, crisp spacing.',
        text: 'SHANHAI SCROLL\nEPISODE I',
        box: [0.56, 0.06, 0.94, 0.17],
      },
      {
        label: 'text',
        caption: 'Small carved vermilion square seal stamp beside crisp gold issue caption near bottom-right corner.',
        text: '绘卷印',
        box: [0.76, 0.78, 0.92, 0.87],
      },
      {
        label: 'text',
        caption: 'Thin minimalist light-cream editorial billing bar centered along the very bottom margin.',
        text: 'SPECIAL EDITION · STUDIO ARCHIVE · 2026',
        box: [0.08, 0.91, 0.92, 0.97],
      },
    ],
  },
  {
    id: 'poster-movie',
    label: '电影主视觉海报',
    canvas: 'single',
    meta: ['movie poster', 'cinematic'],
    caption:
      'A theatrical widescreen-inspired vertical cinema key visual poster with dramatic chiaroscuro rim lighting, volumetric mist, rich painterly texture, and razor-sharp film billing typography.',
    items: [
      {
        label: 'text',
        caption: 'Monumental metallic gold-and-ivory serif movie title centered across the upper sky negative space.',
        text: 'NIGHT PATROL\n夜巡者',
        box: [0.08, 0.05, 0.92, 0.21],
      },
      {
        label: 'character',
        caption:
          'Dramatic low-angle medium hero silhouette standing amidst swirling mist and glowing embers, crisp rim light carving hair and silhouette edges.',
        box: [0.12, 0.18, 0.88, 0.86],
      },
      {
        label: 'text',
        caption: 'Subtle crisp uppercase film tagline tucked cleanly between chest light and bottom credits.',
        text: 'EVERY THREAD HAS A WITNESS',
        box: [0.14, 0.82, 0.86, 0.88],
      },
      {
        label: 'text',
        caption: 'Compact condensed studio credit billing block centered along bottom edge.',
        text: 'DIRECTED IN MOSS IMAGE · IMAX SPECIAL',
        box: [0.1, 0.9, 0.9, 0.97],
      },
    ],
  },
  {
    id: 'poster-magazine',
    label: '潮流杂志封面',
    canvas: 'single',
    meta: ['magazine cover', 'editorial'],
    caption:
      'High-contrast modern art magazine cover editorial photography-meets-illustration aesthetic on deep charcoal satin background, sharp layered masthead typography behind hair.',
    items: [
      {
        label: 'text',
        caption:
          'Ultra-bold condensed crimson sans-serif magazine masthead spanning full top width, partially occluded behind the character hair.',
        text: 'CRIMSON',
        box: [0.05, 0.04, 0.95, 0.2],
      },
      {
        label: 'character',
        caption:
          'Confident fashion-editorial upper-body hero pose looking sharply into lens under crisp studio rim lighting, hair crown overlapping the masthead letterforms.',
        box: [0.16, 0.13, 0.88, 0.94],
      },
      {
        label: 'text',
        caption: 'Clean cream feature headline callout stacked on the left middle margin.',
        text: 'ISSUE 09\n光影重塑',
        box: [0.05, 0.44, 0.34, 0.59],
      },
      {
        label: 'text',
        caption: 'Crisp compact vertical issue number tag in upper right corner.',
        text: 'VOL. 36\n特刊',
        box: [0.74, 0.23, 0.94, 0.34],
      },
    ],
  },
  {
    id: 'comic-popout-3',
    label: '破框爆裂三格',
    canvas: 'multi_panel',
    meta: ['comic', 'manga'],
    caption:
      'A dynamic vertical 3-panel graphic novel page with crisp black panel borders, bright white gutters, dramatic pop-out frame bleed, expressive ink lineart and rich gouache color.',
    items: [
      {
        label: 'character',
        caption:
          'Top hero panel occupying upper 58 percent with diagonal dynamic perspective: heroine lunging forward with flowing crimson ribbons and weapon edge aggressively breaking past the black bottom panel border into the white gutter.',
        box: [0.04, 0.04, 0.96, 0.59],
      },
      {
        label: 'text',
        caption:
          'Sharp tilted hand-lettered white-outlined crimson comic action sound effect bursting across the pop-out border.',
        text: '铿——！',
        box: [0.58, 0.47, 0.93, 0.61],
      },
      {
        label: 'character',
        caption:
          'Bottom-left inset panel with bold tilted black frame and deep crimson backdrop: tight face close-up capturing sharp focused eyes and fluttering hair strands.',
        box: [0.04, 0.63, 0.48, 0.96],
      },
      {
        label: 'object',
        caption:
          'Bottom-right detail panel: crisp extreme close-up of fingers tightly gripping sword hilt or fluttering silk sleeve dusted with glowing sparks.',
        box: [0.52, 0.63, 0.96, 0.96],
      },
    ],
  },
  {
    id: 'comic-tension-4',
    label: '左通栏四格张力',
    canvas: 'multi_panel',
    meta: ['comic', 'manga'],
    caption:
      'Structured 4-panel illustrated comic page layout with crisp black panel borders, white gutters, deliberate asymmetric size hierarchy, rich ink-and-watercolor shading.',
    items: [
      {
        label: 'character',
        caption:
          'Left tall hero panel occupying full height and 54 percent width: atmospheric three-quarter shot anchoring the character posture, weight and surroundings cleanly.',
        box: [0.04, 0.04, 0.56, 0.96],
      },
      {
        label: 'text',
        caption:
          'Small clean white rounded speech bubble tucked inside the upper corner of the left hero panel with tail pointing toward the character.',
        text: '找到了。',
        box: [0.07, 0.08, 0.3, 0.17],
      },
      {
        label: 'object',
        caption: 'Top-right narrow detail panel: extreme close-up of key prop, lantern glow or emblem in crisp lighting.',
        box: [0.6, 0.04, 0.96, 0.32],
      },
      {
        label: 'object',
        caption: 'Middle-right detail panel: crisp close-up of gripping hands or fabric tension detail.',
        box: [0.6, 0.36, 0.96, 0.64],
      },
      {
        label: 'character',
        caption: 'Bottom-right reaction panel: tight eye-level facial close-up reacting with sharp side-eye gaze toward left.',
        box: [0.6, 0.68, 0.96, 0.96],
      },
    ],
  },
  {
    id: 'comic-dual-contrast',
    label: '撞色双格封面',
    canvas: 'multi_panel',
    meta: ['comic', 'graphic novel'],
    caption:
      'Bold two-panel high-contrast graphic novel page contrasting a moody detailed top illustration with a flat vermilion-and-black color-blocked bottom close-up panel.',
    items: [
      {
        label: 'character',
        caption:
          'Top 62 percent main panel with crisp black ink border: atmospheric medium full shot in cool lantern shadow and dramatic rim light.',
        box: [0.04, 0.04, 0.96, 0.62],
      },
      {
        label: 'object',
        caption:
          'Bottom graphic color-blocked panel set against solid pure vermilion background with bold stark ink eye close-up and high contrast shadows.',
        box: [0.04, 0.66, 0.96, 0.96],
      },
      {
        label: 'text',
        caption: 'Bold slanted cream comic caption banner anchored cleanly inside top-right corner of the bottom crimson panel.',
        text: '夜色已深——',
        box: [0.56, 0.69, 0.92, 0.81],
      },
    ],
  },
];

export interface MossLayoutReferenceImage {
  id: string;
  label: string;
  imageUrl: string;
  prompt?: string;
  width?: number;
  height?: number;
  seed?: number | null;
  source?: 'session' | 'gallery' | 'upload';
}

export interface MossLayoutLaunchRequest {
  token: string;
  imageUrl: string;
  label: string;
  prompt?: string;
  width?: number;
  height?: number;
  seed?: number | null;
  workflowKey?: string | null;
}

export interface ExtractedPngMossLayout {
  found: boolean;
  prompt: string;
  width?: number;
  height?: number;
  seed?: number | null;
}

export function buildBlankMossLayoutDraft(
  width = 832,
  height = 1248,
  opts: { triggerPrefix?: string } = {},
): MossLayoutDraft {
  const W = snap16(width, 832);
  const H = snap16(height, 1248);
  const trigger = String(opts.triggerPrefix || '').trim();
  return {
    width: W,
    height: H,
    bbox_coord_space: 'abs',
    bbox_format: 'xyxy',
    summary: {
      meta: [],
      canvas: 'single',
      caption: trigger || '',
    },
    items: [],
  };
}

function collectMossJsonCandidate(val: unknown, out: string[]): void {
  if (typeof val === 'string') {
    const trimmed = val.trim();
    if (trimmed.length >= 24 && trimmed.includes('"items"') && isAnyMossLayoutJson(trimmed)) {
      out.push(trimmed);
    }
    return;
  }
  if (Array.isArray(val)) {
    for (const item of val) collectMossJsonCandidate(item, out);
  }
}

/**
 * Inspect ComfyUI PNG metadata (`prompt` API graph, `workflow` canvas graph, `parameters`, `metadata`)
 * to recover an embedded MOSS-Image layout JSON prompt, original resolution, and seed.
 */
export function extractMossLayoutFromExtractedPng(extracted: {
  prompt?: Record<string, unknown>;
  workflow?: Record<string, unknown>;
  parameters?: string;
  metadata?: Array<{ keyword: string; text: string }>;
  image_width?: number;
  image_height?: number;
} | null | undefined): ExtractedPngMossLayout {
  if (!extracted) return { found: false, prompt: '' };

  const candidates: string[] = [];
  let graphWidth: number | undefined;
  let graphHeight: number | undefined;
  let seed: number | null = null;

  // 1. Scan ComfyUI API `prompt` graph (most authoritative for actual run values)
  if (extracted.prompt && typeof extracted.prompt === 'object') {
    for (const nodeVal of Object.values(extracted.prompt)) {
      if (!nodeVal || typeof nodeVal !== 'object' || Array.isArray(nodeVal)) continue;
      const node = nodeVal as Record<string, unknown>;
      const inputs = node.inputs;
      if (!inputs || typeof inputs !== 'object' || Array.isArray(inputs)) continue;
      const rec = inputs as Record<string, unknown>;
      for (const v of Object.values(rec)) {
        collectMossJsonCandidate(v, candidates);
      }
      const w = Number(rec.width);
      const h = Number(rec.height);
      if (Number.isFinite(w) && w >= 256 && Number.isFinite(h) && h >= 256 && (!graphWidth || !graphHeight)) {
        graphWidth = w;
        graphHeight = h;
      }
      if (seed === null) {
        const s = Number(rec.seed ?? rec.noise_seed);
        if (Number.isInteger(s) && s >= 0) seed = s;
      }
    }
  }

  // 2. Scan visual `workflow.nodes[].widgets_values` as fallback
  if (!candidates.length && extracted.workflow && typeof extracted.workflow === 'object') {
    const nodes = (extracted.workflow as Record<string, unknown>).nodes;
    if (Array.isArray(nodes)) {
      for (const n of nodes) {
        if (!n || typeof n !== 'object') continue;
        const widgets = (n as Record<string, unknown>).widgets_values;
        collectMossJsonCandidate(widgets, candidates);
      }
    }
  }

  // 3. Scan A1111 `parameters` & raw PNG text `metadata`
  if (!candidates.length && extracted.parameters) {
    collectMossJsonCandidate(extracted.parameters, candidates);
  }
  if (!candidates.length && Array.isArray(extracted.metadata)) {
    for (const m of extracted.metadata) {
      collectMossJsonCandidate(m?.text, candidates);
    }
  }

  // Prefer compiled abs_centralized/yxyx prompt if multiple candidates exist
  const chosen = candidates.find((c) => isMossLayoutPrompt(c)) || candidates[0] || '';
  const rawW = (extracted.image_width && extracted.image_width >= 256 ? extracted.image_width : graphWidth);
  const rawH = (extracted.image_height && extracted.image_height >= 256 ? extracted.image_height : graphHeight);

  return {
    found: Boolean(chosen),
    prompt: chosen,
    ...(rawW ? { width: snap16(rawW) } : {}),
    ...(rawH ? { height: snap16(rawH) } : {}),
    ...(seed !== null ? { seed } : {}),
  };
}

export function buildMossLayoutPreset(
  presetId: string,
  width = 832,
  height = 1248,
  opts: { triggerPrefix?: string } = {},
): MossLayoutDraft {
  const preset = MOSS_LAYOUT_PRESETS.find((p) => p.id === presetId) || MOSS_LAYOUT_PRESETS[0];
  const W = snap16(width, 832);
  const H = snap16(height, 1248);
  const trigger = String(opts.triggerPrefix || '').trim();
  const baseCaption = preset.caption;
  const caption =
    trigger && !baseCaption.toLowerCase().includes(trigger.toLowerCase())
      ? `${trigger}, ${baseCaption}`
      : baseCaption;

  return {
    width: W,
    height: H,
    bbox_coord_space: 'abs',
    bbox_format: 'xyxy',
    summary: {
      meta: [...preset.meta],
      canvas: preset.canvas,
      caption,
    },
    items: preset.items.map((it) => {
      const [rx1, ry1, rx2, ry2] = it.box;
      const x1 = Math.max(0, Math.min(W - 16, Math.round(rx1 * W)));
      const y1 = Math.max(0, Math.min(H - 16, Math.round(ry1 * H)));
      const x2 = Math.max(x1 + 16, Math.min(W, Math.round(rx2 * W)));
      const y2 = Math.max(y1 + 16, Math.min(H, Math.round(ry2 * H)));
      return {
        label: it.label,
        caption: it.caption,
        ...(it.text ? { text: it.text } : {}),
        bbox: [x1, y1, x2, y2] as MossBBox,
      };
    }),
  };
}
