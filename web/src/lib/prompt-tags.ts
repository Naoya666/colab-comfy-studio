/**
 * ComfyUI 双语 Tag 胶囊解析、权重格式化、原位屏蔽与整理小魔杖纯函数模块。
 *
 * - 解析兼容 ComfyUI 标准 (tag:1.2) / (tag) / NAI 1.2::tag:: / {tag} / [tag]
 * - 默认输出 ComfyUI CLIP 标准权重格式 (tag:1.2)
 * - 原位屏蔽使用 /*tag*\/ 包裹，提交生成前由 stripMutedTags() 自动剥离
 * - 自动识别并保护自然语言长句段落 (prose)，避免被逗号拆碎
 */

export type PromptTokenKind = 'tag' | 'break' | 'prose';

export interface PromptToken {
  kind: PromptTokenKind;
  raw: string;
}

export type WeightSyntax = 'plain' | 'comfy' | 'paren_plain' | 'nai' | 'brace' | 'bracket';

export interface ParsedPromptTag {
  content: string;
  weight: number;
  muted: boolean;
  syntax: WeightSyntax;
  isArtist: boolean;
}

export interface TidyResult {
  text: string;
  changed: boolean;
  message: string;
}

const BREAK_TOKEN = '\n';

const QUALITY_BOILERPLATE = new Set([
  'masterpiece',
  'best_quality',
  'high_quality',
  'great_quality',
  'good_quality',
  'amazing_quality',
  'very_aesthetic',
  'aesthetic',
  'absurdres',
  'incredibly_absurdres',
  'highres',
  'ultra_detailed',
  'extremely_detailed',
  'official_art',
  'official_style',
  'newest',
  'recent',
  'latest',
  'early',
  'mid',
  'late',
  'score_9',
  'score_8_up',
  'score_7_up',
  'score_6_up',
  'score_5_up',
  'score_4_up',
  'source_anime',
]);

export function normalizeTagCompareKey(s: string): string {
  return String(s || '')
    .trim()
    .toLowerCase()
    .replace(/\\([()[\]{}])/g, '$1')
    .replace(/[_\s]+/g, ' ')
    .trim();
}

function normKey(s: string): string {
  return String(s || '')
    .trim()
    .toLowerCase()
    .replace(/\\([()[\]{}])/g, '$1')
    .replace(/\s+/g, '_');
}

function isEscaped(s: string, idx: number): boolean {
  let slashes = 0;
  for (let i = idx - 1; i >= 0 && s[i] === '\\'; i -= 1) slashes += 1;
  return slashes % 2 === 1;
}

/** 检查 s 的首字符 open 与尾字符 close 是否构成完整包裹整个字符串的配对括号。 */
function hasMatchingOuterPair(s: string, open: string, close: string): boolean {
  if (s.length < 2 || s[0] !== open || s[s.length - 1] !== close) return false;
  if (isEscaped(s, s.length - 1)) return false;
  let depth = 0;
  for (let i = 0; i < s.length; i += 1) {
    if (s[i] === '\\') {
      i += 1;
      continue;
    }
    if (s[i] === open) depth += 1;
    else if (s[i] === close) {
      depth -= 1;
      if (depth === 0 && i < s.length - 1) return false;
      if (depth < 0) return false;
    }
  }
  return depth === 0;
}

function peelOuterWrappers(s: string, open: string, close: string): { count: number; inner: string } {
  let cur = s;
  let count = 0;
  while (hasMatchingOuterPair(cur, open, close)) {
    count += 1;
    cur = cur.slice(1, -1).trim();
  }
  return { count, inner: cur };
}

export function isLoraTag(content: string): boolean {
  return /^<(?:lora|lyco|hypernet):[^>]+>$/i.test(String(content || '').trim());
}

export function isArtistToken(content: string): boolean {
  const c = String(content || '').trim();
  if (/^(?:artist:|by\s+)/i.test(c)) return true;
  // Anima artist prefix: @artist_name (avoid matching emails or multi-word sentences)
  return /^@[^\s@,:;]+$/.test(c);
}

export function isWildcardToken(content: string): boolean {
  const c = String(content || '').trim();
  if (/^__[^_\n\r]+__$/.test(c)) return true;
  if (/^<[^<>:\n\r/\\]+:[^<>\n\r]+>$/.test(c) && !isLoraTag(c)) return true;
  return false;
}

const SINGLE_MUTED_RE = /^\/\*((?:(?!\*\/)[\s\S])*)\*\/$/;
const COMFY_WEIGHT_RE = /^\(([\s\S]+?)\s*:\s*(-?\d*\.?\d+)\s*\)$/;

/** 判断一整行是否为自然语言段落，避免被逗号拆成碎块。 */
export function isProseLine(rawLine: string): boolean {
  let s = String(rawLine || '').trim();
  if (!s) return false;
  const cm = SINGLE_MUTED_RE.exec(s);
  if (cm) s = cm[1].trim();
  if (!s) return false;

  if (/^text\s*:/i.test(s)) return true;
  if (s.includes('::')) return false;
  if (COMFY_WEIGHT_RE.test(s) && hasMatchingOuterPair(s, '(', ')')) return false;

  // 高逗号密度的短标签列表（如含缩写 "St. Louis" 或结尾颜文字 "..."）不应被误判为自然语言
  const commaParts = s.includes(',') ? s.split(',').map((x) => x.trim()).filter(Boolean) : [];
  if (commaParts.length >= 4) {
    const avgLen = commaParts.reduce((acc, x) => acc + x.length, 0) / commaParts.length;
    if (avgLen < 28) return false;
  }

  // 多句英文/中英混合自然语言
  if (s.length >= 45 && /[.!?。！？]\s+[A-Z\u4e00-\u9fff]/.test(s)) return true;
  if (s.length >= 50 && /[.!?。！？]$/.test(s) && (s.includes(' ') || /[\u4e00-\u9fff]/.test(s))) return true;
  // 中文自然语言长句（不含英文逗号但字数较长）
  if (!s.includes(',') && /[\u4e00-\u9fff]/.test(s) && s.length >= 24 && /[，。！？；：]/.test(s)) return true;
  // 无逗号的长英文描述
  if (!s.includes(',') && s.length >= 40 && s.split(/\s+/).length >= 6) return true;
  // 含逗号但每个分段平均都很长的散文段
  if (s.length >= 90 && commaParts.length > 0) {
    const avg = commaParts.reduce((acc, x) => acc + x.length, 0) / commaParts.length;
    if (avg >= 38) return true;
  }
  return false;
}

export function collapseBreaks(tokens: PromptToken[]): PromptToken[] {
  const out: PromptToken[] = [];
  let breakRun = 0;
  for (const item of tokens) {
    if (item.kind === 'break') {
      if (!out.length) continue;
      breakRun += 1;
      if (breakRun <= 2) out.push(item);
    } else {
      breakRun = 0;
      out.push(item);
    }
  }
  while (out.length && out[out.length - 1].kind === 'break') out.pop();
  return out;
}

function matchPromptDelimiters(text: string) {
  const openers = new Map<number, number>();
  const closers = new Set<number>();
  const brackets: Record<string, number[]> = { '(': [], '[': [], '{': [], '<': [] };
  const closingBrackets: Record<string, string> = { ')': '(', ']': '[', '}': '{', '>': '<' };
  const weights: number[] = [];
  const weightPrefix = /-?\d*\.?\d+::/y;
  let inComment = false;

  for (let i = 0; i < text.length; i += 1) {
    const ch = text[i];
    const next = text[i + 1];
    if (inComment) {
      if (ch === '*' && next === '/') {
        inComment = false;
        i += 1;
      }
      continue;
    }
    if (ch === '\\' && next !== undefined && next !== '\n') {
      i += 1;
      continue;
    }
    if (ch === '/' && next === '*') {
      inComment = true;
      i += 1;
      continue;
    }

    if (i === 0 || /[\s,(\[{:]/.test(text[i - 1])) {
      weightPrefix.lastIndex = i;
      if (weightPrefix.test(text)) {
        weights.push(i);
        i = weightPrefix.lastIndex - 1;
        continue;
      }
    }

    let opener: number | undefined;
    if (ch === ':' && next === ':') {
      opener = weights.pop();
    } else {
      // LoRA tags stay on one line. An emoticon can contain an unmatched angle bracket.
      if (ch === ',' || ch === '\n') brackets['<'].length = 0;
      if (brackets[ch]) brackets[ch].push(i);
      if (closingBrackets[ch]) opener = brackets[closingBrackets[ch]].pop();
    }
    if (opener !== undefined) {
      openers.set(opener, i);
      closers.add(i);
    }
    if (ch === ':' && next === ':') i += 1;
  }
  return { openers, closers };
}

/** 将提示词文本拆分为 token 列表: tag / break / prose。 */
export function splitPromptTags(value: string): PromptToken[] {
  const s = String(value ?? '').replace(/\r\n?/g, '\n');
  if (!s.trim()) return [];
  const out: PromptToken[] = [];
  let buf = '';
  let depth = 0;
  let inComment = false;
  let inChoice = false;
  const { openers, closers } = matchPromptDelimiters(s);
  const lines = s.split('\n');
  let offset = 0;

  const flushBuf = () => {
    const t = buf.trim();
    if (t) out.push({ kind: 'tag', raw: t });
    buf = '';
  };

  for (let li = 0; li < lines.length; li += 1) {
    const line = lines[li];
    const lineStart = offset;
    const lineEnd = lineStart + line.length;
    offset = lineEnd + 1;
    if (li > 0 && depth === 0 && !inComment && !inChoice) {
      flushBuf();
      out.push({ kind: 'break', raw: BREAK_TOKEN });
    } else if (li > 0) {
      buf += '\n';
    }

    if (depth === 0 && !inComment && !inChoice && isProseLine(line)) {
      let hasMultilineGroup = false;
      for (let index = lineStart; index < lineEnd; index += 1) {
        if ((openers.get(index) ?? -1) >= lineEnd) {
          hasMultilineGroup = true;
          break;
        }
      }
      if (!hasMultilineGroup) {
        flushBuf();
        out.push({ kind: 'prose', raw: line.trim() });
        continue;
      }
    }

    for (let i = 0; i < line.length; i += 1) {
      const ch = line[i];
      const next = line[i + 1];

      if (!inComment && ch === '\\' && next !== undefined) {
        buf += ch + next;
        i += 1;
        continue;
      }

      if (!inComment && ch === '/' && next === '*') {
        inComment = true;
        buf += '/*';
        i += 1;
        continue;
      }
      if (inComment) {
        if (ch === '*' && next === '/') {
          inComment = false;
          buf += '*/';
          i += 1;
        } else {
          buf += ch;
        }
        continue;
      }

      if (ch === '|' && next === '|') {
        inChoice = !inChoice;
        buf += '||';
        i += 1;
        continue;
      }

      const index = lineStart + i;
      if (openers.has(index)) depth += 1;
      if (closers.has(index) && depth > 0) depth -= 1;

      if (ch === ',' && depth === 0 && !inChoice) {
        flushBuf();
      } else {
        buf += ch;
      }
    }
  }
  flushBuf();
  return collapseBreaks(out);
}

/** token 列表 -> 提示词文本 */
export function joinPromptTags(tokens: PromptToken[]): string {
  let text = '';
  let needSep = false;
  for (const item of tokens) {
    if (item.kind === 'break') {
      text += '\n';
      needSep = false;
      continue;
    }
    const raw = String(item.raw || '').trim();
    if (!raw) continue;
    text += (needSep ? ', ' : '') + raw;
    needSep = true;
  }
  return text;
}

/** 解析单个标签: 是否屏蔽 / 核心内容 / 权重 / 语法类型 / 是否画师标签。 */
export function parsePromptTag(raw: string): ParsedPromptTag {
  let s = String(raw || '').trim();
  let muted = false;
  const cm = SINGLE_MUTED_RE.exec(s);
  if (cm) {
    muted = true;
    s = cm[1].trim();
  }

  let content = s;
  let weight = 1;
  let syntax: WeightSyntax = 'plain';

  let m: RegExpExecArray | null = null;
  if (hasMatchingOuterPair(s, '(', ')') && (m = COMFY_WEIGHT_RE.exec(s))) {
    content = m[1].trim();
    weight = parseFloat(m[2]);
    syntax = 'comfy';
  } else if ((m = /^(-?\d*\.?\d+)::([\s\S]*?)::$/.exec(s))) {
    content = m[2].trim();
    weight = parseFloat(m[1]);
    syntax = 'nai';
  } else if ((m = /^(-?\d*\.?\d+)::([\s\S]+)$/.exec(s))) {
    content = m[2].trim();
    weight = parseFloat(m[1]);
    syntax = 'nai';
  } else if (hasMatchingOuterPair(s, '{', '}')) {
    const { count: n, inner } = peelOuterWrappers(s, '{', '}');
    // 排除 Dynamic Prompts 语法 {cat|dog}
    if (inner && !inner.includes('|')) {
      content = inner;
      weight = Number(Math.pow(1.05, n).toFixed(2));
      syntax = 'brace';
    }
  } else if (hasMatchingOuterPair(s, '[', ']')) {
    const { count: n, inner } = peelOuterWrappers(s, '[', ']');
    // 排除调度语法 [day:night:0.5]
    if (inner && !inner.includes(':')) {
      content = inner;
      weight = Number(Math.pow(1 / 1.05, n).toFixed(2));
      syntax = 'bracket';
    }
  } else if (hasMatchingOuterPair(s, '(', ')')) {
    // 迭代剥离外层圆括号，支持 ((masterpiece:1.2)) 与 ( (foo) )
    let cur = s;
    let outerCount = 0;
    while (hasMatchingOuterPair(cur, '(', ')')) {
      const comfyMatch = COMFY_WEIGHT_RE.exec(cur);
      if (comfyMatch) {
        const innerVal = comfyMatch[1].trim();
        const baseW = parseFloat(comfyMatch[2]);
        if (innerVal && Number.isFinite(baseW)) {
          content = innerVal;
          weight = Number((baseW * Math.pow(1.1, outerCount)).toFixed(2));
          syntax = 'comfy';
          cur = '';
          break;
        }
      }
      outerCount += 1;
      cur = cur.slice(1, -1).trim();
    }
    if (cur && syntax === 'plain' && outerCount > 0) {
      content = cur;
      weight = Number(Math.pow(1.1, outerCount).toFixed(2));
      syntax = 'paren_plain';
    }
  }

  if (!Number.isFinite(weight)) weight = 1;
  const isArtist = isArtistToken(content);
  return { content, weight, muted, syntax, isArtist };
}

/** 序列化标签为 ComfyUI CLIP 标准权重格式 (tag:1.2)，屏蔽态使用 /*...*\/ 包裹。 */
export function formatPromptTag({
  content,
  weight = 1,
  muted = false,
}: {
  content: string;
  weight?: number;
  muted?: boolean;
}): string {
  const c = String(content || '').trim();
  if (!c) return '';
  const w = Math.abs(weight - 1) < 0.005 ? 1 : Math.round(weight * 100) / 100;
  const core = w === 1 ? c : `(${c}:${w})`;
  return muted ? `/*${core}*/` : core;
}

/** 快速检测提示词是否包含原位屏蔽标签。 */
export function hasMutedTags(text: string): boolean {
  return /\/\*[\s\S]*?\*\//.test(String(text || ''));
}

/** 统计原位屏蔽标签数量。 */
export function countMutedTags(text: string): number {
  if (!hasMutedTags(text)) return 0;
  return splitPromptTags(text).filter((item) => item.kind !== 'break' && parsePromptTag(item.raw).muted).length;
}

/** 生成提交专用: 剔除所有原位屏蔽注释标签（含散文或混合标签内的行内注释），未包含注释时原样返回。 */
export function stripMutedTags(text: string): string {
  const s = String(text ?? '');
  if (!hasMutedTags(s)) return s;
  const tokens = splitPromptTags(s);
  const kept: PromptToken[] = [];
  for (const item of tokens) {
    if (item.kind === 'break') {
      kept.push(item);
      continue;
    }
    if (parsePromptTag(item.raw).muted) continue;
    if (hasMutedTags(item.raw)) {
      const cleaned = item.raw
        .replace(/\/\*[\s\S]*?\*\//g, ' ')
        .replace(/\s{2,}/g, ' ')
        .replace(/\s+,/g, ',')
        .replace(/,\s*,+/g, ',')
        .replace(/^,\s*|\s*,$/g, '')
        .trim();
      if (cleaned) kept.push({ ...item, raw: cleaned });
    } else {
      kept.push(item);
    }
  }
  return joinPromptTags(collapseBreaks(kept));
}

/** 判断标签内容是否为画师串（支持 @artist、artist:a、by a 及多画师权重块）。 */
export function isArtistContent(content: string): boolean {
  const c = String(content || '').trim();
  if (!c) return false;
  if (c.includes(',') || c.includes('，')) {
    const parts = c.split(/[,，]/).map((x) => x.trim()).filter(Boolean);
    return parts.length > 0 && parts.every((x) => isArtistToken(x));
  }
  return isArtistToken(c);
}

/** 判断标签内容是否为常见质量词 / 画师词 / 年代词（剥离画风时移除）。 */
export function isStyleBoilerplate(content: string): boolean {
  const c = String(content || '').trim();
  if (!c) return false;
  if (isArtistContent(c)) return true;
  const k = normKey(c);
  if (QUALITY_BOILERPLATE.has(k)) return true;
  if (/^year[_\s]+(?:19|20)\d{2}$/i.test(c)) return true;
  if (/^(?:19|20)\d{2}s?$/i.test(c)) return true;
  if (c.includes(',')) {
    const parts = c.split(',').map((x) => x.trim()).filter(Boolean);
    if (parts.length > 0 && parts.every((x) => isStyleBoilerplate(x))) return true;
  }
  return false;
}

/** 1) 清洗并去重（规整中文标点、多余空格，去重时优先保留未屏蔽及自定义权重版本）。 */
export function tidyCleanDedupe(text: string): TidyResult {
  const raw = String(text ?? '').replace(/\r\n?/g, '\n');
  if (!raw.trim()) return { text: '', changed: false, message: '提示词为空，无需整理' };

  const initialTokens = splitPromptTags(raw);
  const expanded: PromptToken[] = [];
  let fixedComma = 0;

  for (const tok of initialTokens) {
    if (tok.kind !== 'tag') {
      expanded.push(tok);
      continue;
    }
    const p = parsePromptTag(tok.raw);
    if (!p.muted && /[，、；]/.test(tok.raw) && !/[\u4e00-\u9fff]/.test(tok.raw.replace(/[，、；]/g, ''))) {
      const normalized = tok.raw.replace(/[，、；]+/g, ', ');
      fixedComma += 1;
      expanded.push(...splitPromptTags(normalized));
    } else {
      expanded.push(tok);
    }
  }

  const keyToOutIdx = new Map<string, number>();
  const kept: PromptToken[] = [];
  let dupRemoved = 0;

  for (const tok of expanded) {
    if (tok.kind !== 'tag') {
      kept.push(tok);
      continue;
    }
    const p = parsePromptTag(tok.raw);
    const cleanContent = p.content.replace(/\s{2,}/g, ' ').trim();
    if (!cleanContent) continue;

    let cleanRaw = tok.raw.trim();
    if (cleanContent !== p.content) {
      cleanRaw = formatPromptTag({ content: cleanContent, weight: p.weight, muted: p.muted });
    }

    if (/^BREAK$/.test(cleanContent)) {
      kept.push({ ...tok, raw: cleanRaw });
      continue;
    }

    const key = normKey(cleanContent);
    if (!keyToOutIdx.has(key)) {
      keyToOutIdx.set(key, kept.length);
      kept.push({ ...tok, raw: cleanRaw });
    } else {
      dupRemoved += 1;
      const prevIdx = keyToOutIdx.get(key)!;
      const prevP = parsePromptTag(kept[prevIdx].raw);
      const betterMute = prevP.muted && !p.muted;
      const sameMuteBetterWeight = prevP.muted === p.muted && prevP.weight === 1 && p.weight !== 1;
      if (betterMute || sameMuteBetterWeight) {
        kept[prevIdx] = { ...tok, raw: cleanRaw };
      }
    }
  }

  const nextText = joinPromptTags(collapseBreaks(kept));
  const changed = nextText !== raw.trim();
  const details: string[] = [];
  if (dupRemoved > 0) details.push(`去重 ${dupRemoved} 个`);
  if (fixedComma > 0) details.push(`修正中文标点 ${fixedComma} 处`);
  const message = !changed
    ? '提示词已经很整齐'
    : details.length
      ? `整理完成（${details.join('，')}）`
      : '已规整多余空格与逗号';
  return { text: nextText, changed, message };
}

/** 2) 统一权重语法为 ComfyUI 标准格式 (tag:1.2)，支持从 NAI 1.2::tag:: / {} / [] / (tag) 转换。 */
export function tidyNormalizeComfyWeights(text: string): TidyResult {
  const raw = String(text ?? '');
  if (!raw.trim()) return { text: '', changed: false, message: '提示词为空，无需转换' };

  const tokens = splitPromptTags(raw);
  let converted = 0;
  const next = tokens.map((tok) => {
    if (tok.kind !== 'tag') return tok;
    const p = parsePromptTag(tok.raw);
    const canonical = formatPromptTag({ content: p.content, weight: p.weight, muted: p.muted });
    if (
      p.syntax === 'nai'
      || p.syntax === 'brace'
      || p.syntax === 'bracket'
      || p.syntax === 'paren_plain'
      || (p.syntax === 'comfy' && canonical !== tok.raw.trim())
    ) {
      if (canonical !== tok.raw.trim()) {
        converted += 1;
        return { ...tok, raw: canonical };
      }
    }
    return tok;
  });

  const nextText = joinPromptTags(collapseBreaks(next));
  const changed = converted > 0 && nextText !== raw;
  return {
    text: changed ? nextText : raw,
    changed,
    message: changed
      ? `已将 ${converted} 处权重统一为 ComfyUI 格式 (tag:1.2)`
      : '未发现需要转换的权重语法（NAI :: / {} / [] / 多层括号）',
  };
}

/** 3) 剥离画风/质量/年代词，只保留画面主体。 */
export function tidyStripStyleBoilerplate(text: string): TidyResult {
  const raw = String(text ?? '');
  if (!raw.trim()) return { text: '', changed: false, message: '提示词为空' };

  const tokens = splitPromptTags(raw);
  let removed = 0;
  const kept: PromptToken[] = [];
  for (const tok of tokens) {
    if (tok.kind === 'tag' && isStyleBoilerplate(parsePromptTag(tok.raw).content)) {
      removed += 1;
      continue;
    }
    kept.push(tok);
  }
  if (!removed) {
    return { text: raw, changed: false, message: '未检测到常见质量词、画师词或年代词' };
  }
  const nextText = joinPromptTags(collapseBreaks(kept));
  return {
    text: nextText,
    changed: nextText !== raw.trim(),
    message: `已剥离 ${removed} 条画风/质量/年代词`,
  };
}

/** 4) 仅保留画师标签（@artist / artist: / by ...）。 */
export function tidyExtractArtists(text: string): TidyResult {
  const raw = String(text ?? '');
  if (!raw.trim()) return { text: '', changed: false, message: '提示词为空' };

  const tokens = splitPromptTags(raw);
  const artists = tokens.filter((tok) => tok.kind === 'tag' && isArtistContent(parsePromptTag(tok.raw).content));
  if (!artists.length) {
    return { text: raw, changed: false, message: '未检测到画师标签（@xxx、artist:xxx 或 by xxx）' };
  }
  const nextText = joinPromptTags(artists);
  return {
    text: nextText,
    changed: nextText !== raw.trim(),
    message: `已提取 ${artists.length} 条画师标签`,
  };
}
