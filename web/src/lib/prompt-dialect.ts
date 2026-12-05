/**
 * 模型提示词方言适配：区分 Anima/Booru 标签系与 Krea2/MOSS 自然语言系。
 *
 * - Anima / Booru 模式：画师默认加 @ 前缀（可切换 artist: / by / 无），字面括号默认转义 \( \)，保留质量/评分/角色词。
 * - Krea 2 / MOSS 自然语言模式：不加 @ / artist: 前缀、不加反斜杠括号转义；默认折叠/不展示 Booru 专用词（可一键开关显示）。
 */

export type PromptDialect = 'anima' | 'natural';
export type ArtistPrefixMode = '@' | 'artist:' | 'by ' | 'none';

const ANIMA_RE = /\b(?:anima|illustrious|noobai|noob|pony|sdxl|sd15|nai|anime[-_ ]?tag)\b/i;
const NATURAL_RE = /\b(?:krea2?|moss|flux|qwen|minimax|wan|hunyuan|sd3|z[-_ ]?image|i2v|t2v|ref2v|video)\b/i;

export function detectWorkflowDialect(
  workflowKey?: string | null,
  modelId?: string | null,
  title?: string | null,
): PromptDialect {
  const haystack = `${workflowKey || ''} ${modelId || ''} ${title || ''}`;
  if (ANIMA_RE.test(haystack)) return 'anima';
  if (NATURAL_RE.test(haystack)) return 'natural';
  return 'anima';
}

export function dialectLabel(dialect: PromptDialect): string {
  return dialect === 'anima' ? 'Anima / Booru' : 'Krea 2 / MOSS 自然语言';
}

export function escapeComfyParens(text: string): string {
  return String(text || '').replace(/(?<!\\)([()])/g, '\\$1');
}

export function unescapeComfyParens(text: string): string {
  return String(text || '').replace(/\\([()])/g, '$1');
}

export function stripArtistPrefix(raw: string): string {
  return String(raw || '')
    .trim()
    .replace(/^(?:artist:|by\s+|@)/i, '')
    .trim();
}

export function formatArtistTag(
  rawTag: string,
  {
    dialect,
    artistPrefix,
    escapeParens = true,
  }: {
    dialect: PromptDialect;
    artistPrefix?: ArtistPrefixMode;
    escapeParens?: boolean;
  },
): string {
  const clean = stripArtistPrefix(unescapeComfyParens(rawTag)).replace(/_/g, ' ');
  if (!clean) return '';
  if (dialect === 'natural') {
    return clean;
  }
  const mode: ArtistPrefixMode = artistPrefix ?? '@';
  let body = clean;
  if (mode === '@') {
    // Anima @artist tags use underscores or compact tokens without spaces when single-tag style
    body = clean.replace(/\s+/g, '_');
  }
  const escaped = escapeParens ? escapeComfyParens(body) : body;
  if (mode === '@') return `@${escaped}`;
  if (mode === 'artist:') return `artist:${escaped}`;
  if (mode === 'by ') return `by ${escaped}`;
  return escaped;
}

export function formatTagForDialect(
  rawTag: string,
  {
    dialect,
    isArtist = false,
    artistPrefix,
    escapeParens = true,
  }: {
    dialect: PromptDialect;
    isArtist?: boolean;
    artistPrefix?: ArtistPrefixMode;
    escapeParens?: boolean;
  },
): string {
  const trimmed = String(rawTag || '').trim();
  if (!trimmed) return '';
  // Preserve Wildcard / LoRA tokens verbatim
  if (/^__[^_\n\r]+__$/.test(trimmed) || /^<[^<>:\n\r]+:[^<>\n\r]+>$/.test(trimmed)) {
    return trimmed;
  }
  if (isArtist) {
    return formatArtistTag(trimmed, { dialect, artistPrefix, escapeParens });
  }
  if (dialect === 'natural') {
    return unescapeComfyParens(trimmed);
  }
  return escapeParens ? escapeComfyParens(trimmed) : trimmed;
}

function splitCleanCommaParts(text: string): string[] {
  return String(text || '')
    .split(',')
    .map((s) => s.trim())
    .filter(Boolean);
}

export function appendTagsToPrompt(current: string, incomingTags: string[]): string {
  const cleanedIncoming = incomingTags.map((t) => String(t || '').trim()).filter(Boolean);
  if (!cleanedIncoming.length) return current;
  const cur = String(current || '').trim();
  if (!cur) return cleanedIncoming.join(', ');

  const existingKeys = new Set(
    splitCleanCommaParts(cur).map((part) => part.toLowerCase().replace(/\\([()])/g, '$1')),
  );
  const toAdd: string[] = [];
  for (const tag of cleanedIncoming) {
    const key = tag.toLowerCase().replace(/\\([()])/g, '$1');
    if (existingKeys.has(key)) continue;
    existingKeys.add(key);
    toAdd.push(tag);
  }
  if (!toAdd.length) return cur;
  const sep = /,\s*$/.test(cur) ? ' ' : ', ';
  return `${cur}${sep}${toAdd.join(', ')}`;
}

export function replacePromptWithTags(tags: string[]): string {
  const seen = new Set<string>();
  const out: string[] = [];
  for (const raw of tags) {
    const t = String(raw || '').trim();
    if (!t) continue;
    const key = t.toLowerCase().replace(/\\([()])/g, '$1');
    if (seen.has(key)) continue;
    seen.add(key);
    out.push(t);
  }
  return out.join(', ');
}
