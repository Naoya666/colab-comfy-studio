/**
 * 混排分镜稿 / 多提示词批量解析器
 * 自动容忍 Markdown 标题、代码块、参数表、<think> 思维链（含未闭合）与文末分析说明，
 * 拆分为结构化的多条 { title, prompt, negative_prompt, params, loras }。
 */

export interface ParsedLora {
  name: string;
  strength: number;
}

export interface ParsedPromptParams {
  width?: number;
  height?: number;
  steps?: number;
  cfg?: number;
  shift?: number;
  seed?: number;
  sampler?: string;
  scheduler?: string;
  denoise?: number;
}

export interface ParsedPromptItem {
  title: string;
  prompt: string;
  negative_prompt: string;
  params: ParsedPromptParams;
  loras: ParsedLora[];
}

export const SAMPLER_MAP: Record<string, string> = {
  'euler a': 'euler_ancestral',
  'euler_a': 'euler_ancestral',
  'euler ancestral': 'euler_ancestral',
  'euler_ancestral': 'euler_ancestral',
  'euler': 'euler',
  'er_sde': 'er_sde',
  'er sde': 'er_sde',
  'ersde': 'er_sde',
  'res_multistep': 'res_multistep',
  'res multistep': 'res_multistep',
  'heun': 'heun',
  'dpmpp_2s_ancestral': 'dpmpp_2s_ancestral',
  'dpm++ 2s ancestral': 'dpmpp_2s_ancestral',
  'dpm++ 2m': 'dpmpp_2m',
  'dpmpp_2m': 'dpmpp_2m',
  'dpm++ 2m karras': 'dpmpp_2m',
  'dpm++ 2m sde': 'dpmpp_2m_sde',
  'dpmpp_2m_sde': 'dpmpp_2m_sde',
  'dpm++ 2m sde karras': 'dpmpp_2m_sde',
  'dpm++ 3m sde': 'dpmpp_3m_sde',
  'dpmpp_3m_sde': 'dpmpp_3m_sde',
  'uni_pc': 'uni_pc',
  'unipc': 'uni_pc',
  'ddim': 'ddim',
};

export const SCHEDULER_MAP: Record<string, string> = {
  'normal': 'normal',
  'karras': 'karras',
  'exponential': 'exponential',
  'sgm_uniform': 'sgm_uniform',
  'simple': 'simple',
  'ddim_uniform': 'ddim_uniform',
  'beta': 'beta',
  'linear_quadratic': 'linear_quadratic',
  'linear quadratic': 'linear_quadratic',
  'kl_optimal': 'kl_optimal',
  'kl optimal': 'kl_optimal',
};

const LORA_TAG_RE = /<lora:([^:>]+)(?::([+-]?[0-9]+(?:\.[0-9]+)?))?>/gi;

/**
 * 与 moss-layout.ts 同口径的轻量 MOSS 坐标排版 JSON 检测，避免被混排解析器误拆。
 */
function isMossLayoutLikeJson(text: string): boolean {
  if (!text || typeof text !== 'string') return false;
  let cleaned = text.trim();
  const fenced = cleaned.match(/^```(?:json)?\s*([\s\S]*?)\s*```$/i);
  if (fenced) cleaned = fenced[1].trim();
  if (!cleaned.startsWith('{') || !cleaned.endsWith('}')) return false;
  try {
    const obj = JSON.parse(cleaned) as Record<string, unknown>;
    if (!obj || typeof obj !== 'object' || Array.isArray(obj)) return false;
    const summary = obj.summary as Record<string, unknown> | undefined;
    const isCompiled =
      obj.bbox_coord_space === 'abs_centralized' && obj.bbox_format === 'yxyx';
    const isDraft = obj.bbox_coord_space === 'abs' && obj.bbox_format === 'xyxy';
    return Boolean(
      (isCompiled || isDraft)
      && typeof summary?.caption === 'string'
      && summary.caption.trim()
      && Array.isArray(obj.items)
      && obj.items.length > 0,
    );
  } catch {
    return false;
  }
}

export function extractLoras(text: string): ParsedLora[] {
  if (!text || typeof text !== 'string') return [];
  const loras: ParsedLora[] = [];
  const regex = new RegExp(LORA_TAG_RE.source, 'gi');
  let match: RegExpExecArray | null;
  while ((match = regex.exec(text)) !== null) {
    const parsedStrength = match[2] !== undefined ? parseFloat(match[2]) : 1.0;
    loras.push({
      name: match[1].trim(),
      strength: Number.isFinite(parsedStrength) ? parsedStrength : 1.0,
    });
  }
  return loras;
}

/**
 * 从提示词文本中剥离全部（或指定名称的）<lora:name:strength> 标签并清理多余逗号与空格。
 */
export function stripLoraTags(text: string, predicate?: (lora: ParsedLora) => boolean): string {
  if (!text || typeof text !== 'string') return '';
  const regex = new RegExp(LORA_TAG_RE.source, 'gi');
  const replaced = text.replace(regex, (full, rawName: string, rawStrength?: string) => {
    const strength = rawStrength !== undefined ? parseFloat(rawStrength) : 1.0;
    const lora: ParsedLora = {
      name: String(rawName || '').trim(),
      strength: Number.isFinite(strength) ? strength : 1.0,
    };
    if (predicate && !predicate(lora)) return full;
    return '';
  });
  return replaced
    .replace(/\s*[,，]\s*(?:[,，]\s*)+/g, ', ')
    .replace(/^\s*[,，]\s*|\s*[,，]\s*$/g, '')
    .replace(/[ \t]{2,}/g, ' ')
    .replace(/\n{3,}/g, '\n\n')
    .trim();
}

export function containsMixedPrompt(text: string): boolean {
  if (!text || typeof text !== 'string') return false;
  if (isMossLayoutLikeJson(text)) return false;
  return /(?:negative\s+prompt|uc\s*[:：]|undesired\s+content|负向|反向|负面|关键帧|分镜|镜头\s*[0-9一二三四五六七八九十]|scene\s*[0-9a-z]|shot\s*[0-9a-z]|prompt\s*[:：]|\*\*prompt\*\*)/i.test(
    text,
  );
}

function unwrapCodeBlocks(text: string): string {
  if (!text || typeof text !== 'string') return '';
  return text.replace(/```(?:[a-zA-Z0-9_-]+)?\s*([\s\S]*?)```/g, '$1').trim();
}

function lookupSampler(raw: string): string | undefined {
  const key = raw.toLowerCase().replace(/\s+/g, ' ').trim();
  return SAMPLER_MAP[key];
}

function lookupScheduler(raw: string): string | undefined {
  const key = raw.toLowerCase().replace(/\s+/g, ' ').trim();
  return SCHEDULER_MAP[key];
}

/**
 * 从一行或多行中抽取各种格式的参数，并从文本中剥离参数表和参数行。
 */
function extractAndStripParams(text: string, paramsTarget: ParsedPromptParams): string {
  if (!text) return '';
  let cleaned = text;

  // 1. Markdown 表格行：| 尺寸 | 896x1280 |
  const tableRowRegex = /\|\s*([^|\n]+?)\s*\|\s*([^|\n]+?)\s*\|/g;
  let match: RegExpExecArray | null;
  while ((match = tableRowRegex.exec(cleaned)) !== null) {
    const k = match[1].trim().toLowerCase();
    const v = match[2].trim().replace(/[`*]/g, '');
    if (k.includes('尺寸') || k.includes('size') || k.includes('分辨率')) {
      const dims = v.split(/[x*×]/i).map((s) => parseInt(s.trim(), 10));
      if (dims.length === 2 && !Number.isNaN(dims[0]) && !Number.isNaN(dims[1])) {
        paramsTarget.width = dims[0];
        paramsTarget.height = dims[1];
      }
    } else if (k.includes('step') || k.includes('步数')) {
      const n = parseInt(v, 10);
      if (!Number.isNaN(n)) paramsTarget.steps = n;
    } else if (k.includes('cfg') || k.includes('guidance') || k.includes('引导')) {
      const n = parseFloat(v);
      if (!Number.isNaN(n)) paramsTarget.cfg = n;
    } else if (k.includes('shift') || k.includes('流调度') || k.includes('偏移')) {
      const shiftMatch = v.match(/(?:shift\s*[:：=]?\s*)?([0-9]+(?:\.[0-9]+)?)/i);
      if (shiftMatch) {
        const n = parseFloat(shiftMatch[1]);
        if (!Number.isNaN(n)) paramsTarget.shift = n;
      }
    } else if (k.includes('denoise') || k.includes('重绘') || k.includes('降噪')) {
      const n = parseFloat(v);
      if (!Number.isNaN(n)) paramsTarget.denoise = n;
    } else if (k.includes('seed') || k.includes('种子')) {
      const n = parseInt(v, 10);
      if (!Number.isNaN(n)) paramsTarget.seed = n;
    } else if (k.includes('sampler') || k.includes('采样器')) {
      const sParts = v.split(/[\/,、]+|\s{2,}/).map((p) => p.trim()).filter(Boolean);
      const s1 = sParts[0] || '';
      const s2 = sParts[1] || '';
      const mappedSampler = lookupSampler(s1);
      const mappedScheduler = lookupScheduler(s2);
      if (mappedSampler) paramsTarget.sampler = mappedSampler;
      if (mappedScheduler) paramsTarget.scheduler = mappedScheduler;
    } else if (k.includes('scheduler') || k.includes('调度器')) {
      const mappedScheduler = lookupScheduler(v);
      if (mappedScheduler) paramsTarget.scheduler = mappedScheduler;
    }
  }

  // 2. 独立参数行：**896x1280 | Steps 32 | CFG 3.2 | euler / simple** 或 **推荐尺寸**: `896x1344` | **Steps**: `32`
  const inlineParamRegex =
    /(?:^|\n)\s*(?:\*\*)?(?:(?:推荐尺寸|尺寸|size|steps|步数|cfg|guidance|shift|偏移|denoise|重绘|sampler|scheduler|调度器|采样器)\*{0,2}\s*[:：]?\*{0,2}\s*[`*]?[^|\n`]+[`*]?\s*(?:\||\s{2,}))+[\s\S]*?(?=\n|$)/gi;

  // 全文通用参数扫描（兼容 **Steps**: `28`、**Steps:** 28、Steps: 28 等 Markdown 粗体变体）
  const generalParamTokens: Array<{ regex: RegExp; fn: (m: RegExpExecArray) => void }> = [
    {
      regex: /(?:尺寸|size|推荐尺寸)\*{0,2}\s*[:：]?\*{0,2}\s*[`*]?([0-9]{3,4})\s*[x*×]\s*([0-9]{3,4})[`*]?/i,
      fn: (m) => {
        paramsTarget.width = parseInt(m[1], 10);
        paramsTarget.height = parseInt(m[2], 10);
      },
    },
    {
      regex: /(?:^|[|\s*`])([0-9]{3,4})\s*[x*×]\s*([0-9]{3,4})(?:[|\s*`]|$)/,
      fn: (m) => {
        if (!paramsTarget.width) {
          paramsTarget.width = parseInt(m[1], 10);
          paramsTarget.height = parseInt(m[2], 10);
        }
      },
    },
    {
      regex: /(?:steps|步数)\*{0,2}\s*[:：]?\*{0,2}\s*[`*]?([0-9]+)[`*]?/i,
      fn: (m) => {
        paramsTarget.steps = parseInt(m[1], 10);
      },
    },
    {
      regex: /(?:cfg(?:\s+scale)?|guidance)\*{0,2}\s*[:：]?\*{0,2}\s*[`*]?([0-9.]+)[`*]?/i,
      fn: (m) => {
        paramsTarget.cfg = parseFloat(m[1]);
      },
    },
    {
      regex: /(?:shift|偏移)\*{0,2}\s*[:：=]?\*{0,2}\s*[`*]?([0-9]+(?:\.[0-9]+)?)[`*]?/i,
      fn: (m) => {
        paramsTarget.shift = parseFloat(m[1]);
      },
    },
    {
      regex: /(?:denoise(?:ing)?(?:\s+strength)?|重绘(?:幅度)?|降噪(?:强度)?)\*{0,2}\s*[:：=]?\*{0,2}\s*[`*]?([0-9]+(?:\.[0-9]+)?)[`*]?/i,
      fn: (m) => {
        paramsTarget.denoise = parseFloat(m[1]);
      },
    },
    {
      regex: /(?:seed|种子)\*{0,2}\s*[:：]?\*{0,2}\s*[`*]?([0-9\-]+)[`*]?/i,
      fn: (m) => {
        paramsTarget.seed = parseInt(m[1], 10);
      },
    },
    {
      regex: /(?:sampler|采样器)\*{0,2}\s*[:：]?\*{0,2}\s*[`*]?([A-Za-z0-9_+\s]+?)(?:[`*]|\/|\s*,\s*|\||$)/i,
      fn: (m) => {
        const mapped = lookupSampler(m[1]);
        if (mapped) paramsTarget.sampler = mapped;
      },
    },
    {
      regex: /(?:scheduler|调度器)\*{0,2}\s*[:：]?\*{0,2}\s*[`*]?([A-Za-z0-9_]+)[`*]?/i,
      fn: (m) => {
        const mapped = lookupScheduler(m[1]);
        if (mapped) paramsTarget.scheduler = mapped;
      },
    },
    {
      regex:
        /\b(euler_ancestral|euler|er_sde|res_multistep|heun|dpmpp_2s_ancestral|dpm\+\+\s*2m(?:\s*sde)?|uni_pc|ddim)\s*\/\s*(simple|normal|karras|sgm_uniform|beta|exponential|ddim_uniform|linear_quadratic|kl_optimal)\b/i,
      fn: (m) => {
        paramsTarget.sampler = lookupSampler(m[1]) || m[1].toLowerCase();
        paramsTarget.scheduler = lookupScheduler(m[2]) || m[2].toLowerCase();
      },
    },
  ];

  for (const item of generalParamTokens) {
    const m = item.regex.exec(cleaned);
    if (m) item.fn(m);
  }

  // 清洗参数表格与行
  cleaned = cleaned.replace(/\|[^\n]+\|\n\s*\|[-:\s|]+\|\n(?:\s*\|[^\n]+\|\n?)*/g, '');
  cleaned = cleaned.replace(inlineParamRegex, '');
  cleaned = cleaned.replace(/(?:^|\n)\s*\*\*[0-9xX×\s|A-Za-z0-9_./:：`\-—]+\*\*\s*(?=\n|$)/g, '');
  cleaned = cleaned.replace(/(?:^|\n)\s*(?:推荐尺寸|尺寸|Steps|CFG|Guidance|Shift|Denoise|Sampler|Scheduler)[^\n]+(?=\n|$)/gi, '');
  cleaned = cleaned.replace(
    /(?:^|\n)\s*(?:#{1,4}\s*)?(?:\*{1,2})?(?:(?:推荐参数|生成参数|参数配置|Recommended\s+Parameters?)\s*[:：]?|参数\s*[:：])(?:\*{1,2})?\s*(?=\n|$)/gi,
    '',
  );

  return cleaned.trim();
}

/**
 * 剥离大模型的思维链（含未闭合 <think>）、设计分析及文末备注。
 * 已清理个人化硬编码词，仅保留通用分镜/提示词分析结构识别。
 */
function stripNotesAndThinking(text: string): string {
  if (!text || typeof text !== 'string') return '';
  let cleaned = text;

  // 1. 思维链标签：<think> ... </think> 与未闭合的 <think> ... EOF
  cleaned = cleaned.replace(/<think>[\s\S]*?<\/think>/gi, '');
  cleaned = cleaned.replace(/<think>[\s\S]*$/gi, '');

  // 2. 尾部说明段落/备注段落（包括 ## 备注、## 参数、## 说明 直到文末）
  cleaned = cleaned.replace(
    /(?:^|\n)\s*(?:---|___|\*\*\*)\s*(?:\n+\s*#{1,4}\s*(?:参数|备注|说明|设计思路|思维链|提示词结构|分析|注意|注意事项|解释|Parameters?|Notes?)[\s\S]*)?$/gi,
    '',
  );
  cleaned = cleaned.replace(
    /(?:^|\n)#{1,4}\s*(?:参数|备注|说明|设计思路|思维链|提示词结构|分析|注意|注意事项|解释|Parameters?|Notes?)\b[\s\S]*$/gi,
    '',
  );

  // 3. 剥离文末通用分析说明段落（如 **光影与构图**是这张的核心... 或 - **触发词**... 直到文末）
  cleaned = cleaned.replace(
    /(?:^|\n)\s*(?:[-*]\s*)?\*\*(?:触发词|设计思路|构图分析|光影分析|光影与构图|提示词结构|反向提示词说明|负面说明|参数说明|注意事项|备注|说明)[^\n]*\*\*[\s\S]*$/gi,
    '',
  );

  return cleaned.trim();
}

/**
 * 剥离标头行
 */
function stripTitleLines(text: string): string {
  if (!text) return '';
  return text
    .trim()
    .replace(/^(?:\*{1,3}|#{1,4}\s*)?(?:关键帧|图|分镜|镜头|Shot|Scene)\s*[0-9a-zA-Z一二三四五六七八九十]*[：:\s\-—_*]*[^\n]*/i, '')
    .trim()
    .replace(
      /^(?:\*{1,3}|#{1,4}\s*)?(?:负面提示词|负向提示词|反向提示词|Negative(?:\s+prompt)?|UC|Undesired\s+Content)\s*[0-9a-zA-Z一二三四五六七八九十]*\*{0,3}[：:\s\-—_*]*/i,
      '',
    )
    .trim()
    .replace(
      /^(?:\*{1,3}|#{1,4}\s*)?(?:Prompt|Positive(?:\s+prompt)?|正向提示词|正面提示词)\s*[0-9a-zA-Z一二三四五六七八九十]*\*{0,3}[：:\s\-—_*]*/i,
      '',
    )
    .trim();
}

/**
 * 解析单块正负词与参数内容
 */
export function parseSingleBlock(raw: string, title = ''): ParsedPromptItem {
  if (!raw || typeof raw !== 'string') {
    return { title: title || '图 1', prompt: '', negative_prompt: '', params: {}, loras: [] };
  }

  let processed = stripNotesAndThinking(raw);
  const params: ParsedPromptParams = {};
  processed = extractAndStripParams(processed, params);

  let prompt = '';
  let negative_prompt = '';

  const negMarkerRegex =
    /(?:^|\n|\r\n)\s*(?:(?:---|___|\*\*\*)\s*[\r\n]+)?\s*(?:\*{1,3}|#{1,4}\s*)?(?:Negative\s+Prompt|Negative|UC|Undesired\s+Content|负面提示词|负向提示词|反向提示词|负面|负向|反向|【负面提示词】|【负向提示词】|【反向提示词】)\s*[0-9a-zA-Z一二三四五六七八九十]*[：:\s\-—_*]*\s*/i;

  if (negMarkerRegex.test(processed)) {
    const parts = processed.split(negMarkerRegex);
    const rawPos = parts[0] || '';
    const rawNeg = stripNotesAndThinking(parts.slice(1).join('\n') || '');

    prompt = stripTitleLines(unwrapCodeBlocks(rawPos));
    negative_prompt = stripTitleLines(unwrapCodeBlocks(rawNeg));
  } else {
    const mdParts = processed.split(/(?:^|\n)#{1,4}\s*(?:负向|反向|负面|Negative|UC)\b[^\n]*/i);
    if (mdParts.length > 1) {
      const rawPos = mdParts[0]
        .replace(/(?:^|\n)#{1,4}\s*(?:正向|正面|Positive|Prompt|关键帧|分镜|镜头)[^\n]*/i, '')
        .trim();
      const rawNeg = mdParts.slice(1).join('\n').trim();
      prompt = stripTitleLines(unwrapCodeBlocks(rawPos));
      negative_prompt = stripTitleLines(unwrapCodeBlocks(rawNeg));
    } else {
      prompt = stripTitleLines(unwrapCodeBlocks(processed));
    }
  }

  negative_prompt = extractAndStripParams(negative_prompt, params);
  negative_prompt = stripNotesAndThinking(negative_prompt);

  prompt = prompt.replace(/^[`*~,，\s\-_—]+|[`*~,，\s\-_—]+$/g, '').trim();
  negative_prompt = negative_prompt.replace(/^[`*~,，\s\-_—]+|[`*~,，\s\-_—]+$/g, '').trim();

  return {
    title: title || '图 1',
    prompt,
    negative_prompt,
    params,
    loras: extractLoras(prompt),
  };
}

function parseJsonObjectItem(obj: Record<string, unknown>, idx: number): ParsedPromptItem {
  const rawTitle = typeof obj.title === 'string' && obj.title.trim() ? obj.title.trim() : `图 ${idx + 1}`;
  const rawPrompt =
    typeof obj.prompt === 'string'
      ? obj.prompt
      : typeof obj.positive === 'string'
        ? obj.positive
        : typeof obj.positive_prompt === 'string'
          ? obj.positive_prompt
          : '';
  const rawNeg =
    typeof obj.negative_prompt === 'string'
      ? obj.negative_prompt
      : typeof obj.negative === 'string'
        ? obj.negative
        : '';

  const nestedParams =
    obj.params && typeof obj.params === 'object' && !Array.isArray(obj.params)
      ? (obj.params as Record<string, unknown>)
      : {};
  const src: Record<string, unknown> = { ...obj, ...nestedParams };
  const params: ParsedPromptParams = {};

  const num = (v: unknown): number | undefined => {
    if (v === '' || v === null || v === undefined || typeof v === 'boolean') return undefined;
    const n = Number(v);
    return Number.isFinite(n) ? n : undefined;
  };
  const width = num(src.width);
  const height = num(src.height);
  const steps = num(src.steps);
  const cfg = num(src.cfg ?? src.guidance);
  const shift = num(src.shift);
  const seed = num(src.seed);
  const denoise = num(src.denoise);
  if (width !== undefined && width > 0) params.width = Math.round(width);
  if (height !== undefined && height > 0) params.height = Math.round(height);
  if (steps !== undefined && steps > 0) params.steps = Math.round(steps);
  if (cfg !== undefined && cfg >= 0) params.cfg = cfg;
  if (shift !== undefined && shift >= 0) params.shift = shift;
  if (seed !== undefined) params.seed = Math.trunc(seed);
  if (denoise !== undefined && denoise >= 0) params.denoise = denoise;

  const rawSampler = src.sampler ?? src.sampler_name;
  if (typeof rawSampler === 'string' && rawSampler.trim()) {
    params.sampler = lookupSampler(rawSampler) || rawSampler.trim();
  }
  if (typeof src.scheduler === 'string' && src.scheduler.trim()) {
    params.scheduler = lookupScheduler(src.scheduler) || src.scheduler.trim();
  }

  const prompt = rawPrompt.trim();
  const negative_prompt = rawNeg.trim();
  const explicitLoras: ParsedLora[] = Array.isArray(obj.loras)
    ? obj.loras
        .filter((x): x is Record<string, unknown> => Boolean(x && typeof x === 'object'))
        .map((x) => ({
          name: String(x.name || '').trim(),
          strength: Number.isFinite(Number(x.strength)) ? Number(x.strength) : 1.0,
        }))
        .filter((x) => Boolean(x.name))
    : [];
  const loras = explicitLoras.length > 0 ? explicitLoras : extractLoras(prompt);

  return {
    title: rawTitle,
    prompt,
    negative_prompt,
    params,
    loras,
  };
}

/**
 * 多图切分与识别（覆盖 ### 关键帧 / ### 分镜 / **Prompt**: / 图1 / Scene 1 / JSON 数组 / 数字列表等混合排版）
 */
export function parseMultiPrompts(raw: string): ParsedPromptItem[] {
  if (!raw || typeof raw !== 'string') return [];
  const text = raw.trim();
  if (!text) return [];
  if (isMossLayoutLikeJson(text)) return [];

  // 1. JSON 数组（兼容字符串数组与结构化分镜对象数组）
  const jsonCandidate = unwrapCodeBlocks(text);
  if (jsonCandidate.startsWith('[') && jsonCandidate.endsWith(']')) {
    try {
      const arr = JSON.parse(jsonCandidate) as unknown;
      if (Array.isArray(arr) && arr.length > 0) {
        return arr.map((item, idx) => {
          if (typeof item === 'string') return parseSingleBlock(item, `图 ${idx + 1}`);
          if (item && typeof item === 'object' && !Array.isArray(item)) {
            return parseJsonObjectItem(item as Record<string, unknown>, idx);
          }
          return parseSingleBlock(String(item), `图 ${idx + 1}`);
        });
      }
    } catch {
      /* fallback to text parsing */
    }
  }

  const globalParams: ParsedPromptParams = {};
  extractAndStripParams(text, globalParams);
  const globalCleaned = stripNotesAndThinking(text);

  // 截断到文末非图片段落（## 参数 / ## 备注）
  const endMarkerMatch =
    /(?:^|\n)\s*(?:---|___|\*\*\*)\s*(?:\n+\s*#{1,4}\s*(?:参数|备注|说明|Parameters?|Notes?))|(?:^|\n)#{1,4}\s*(?:参数|备注|说明|Parameters?|Notes?)/i.exec(
      globalCleaned,
    );
  const effectiveLength = endMarkerMatch ? endMarkerMatch.index : globalCleaned.length;

  // 2. 多图分段标头匹配：
  // (a) ### 关键帧：... / ### 分镜 1：... / ### 镜头 1 / ### Scene 1...
  // (b) **Prompt**: ...
  // (c) 图 1: ... / 第 1 镜 ...
  const itemSplitRegex =
    /(?:^|\n)\s*(?:(?:#{1,4}\s*(?:关键帧|分镜|镜头|Scene|Shot|Image|图|图片)\s*([0-9a-zA-Z一二三四五六七八九十]*)[：:\s\-—_]*([^\n`]*))|(?:\*\*(?:Prompt|Positive(?:\s+Prompt)?)\*\*\s*[:：]?)|(?:(?:第\s*[0-9一二三四五六七八九十]+\s*(?:张|图|镜)|图|图片)\s*([0-9a-zA-Z一二三四五六七八九十]+)[：:\s\-—_]*([^\n`]*)))/gi;

  const matches: Array<{ index: number; length: number; title: string }> = [];
  let m: RegExpExecArray | null;
  let counter = 1;
  while ((m = itemSplitRegex.exec(globalCleaned)) !== null) {
    if (m.index >= effectiveLength) break;

    const matchedStr = m[0] || '';
    if (/负面|负向|反向|negative/i.test(matchedStr)) {
      continue;
    }

    // 避免 “### 分镜 1：...” 后紧跟 “**Prompt**:” 时把同一镜拆成两条空块
    if (
      /^\s*\*\*(?:Prompt|Positive(?:\s+Prompt)?)\*\*/i.test(matchedStr.trim())
      && matches.length > 0
    ) {
      const prev = matches[matches.length - 1];
      const between = globalCleaned.slice(prev.index + prev.length, m.index).trim();
      if (!between) {
        continue;
      }
    }

    const tagId = m[1] || m[3] || `${counter}`;
    const tagDesc = (m[2] || m[4] || '').trim().replace(/[*`#]/g, '');

    let title = `图 ${tagId || counter}`;
    if (tagDesc && !tagDesc.startsWith('`')) {
      title += ` · ${tagDesc.slice(0, 18)}`;
    }

    matches.push({
      index: m.index,
      length: m[0].length,
      title,
    });
    counter++;
  }

  if (matches.length >= 2) {
    const results: ParsedPromptItem[] = [];
    for (let i = 0; i < matches.length; i++) {
      const start = matches[i].index + matches[i].length;
      const end = i + 1 < matches.length ? matches[i + 1].index : effectiveLength;
      const chunk = globalCleaned.slice(start, end).trim();
      if (chunk) {
        const item = parseSingleBlock(chunk, matches[i].title);
        item.params = { ...globalParams, ...item.params };
        results.push(item);
      }
    }
    if (results.length > 0) return results;
  }

  // 3. 兜底数字编号列表 (1. ... 2. ...)
  const numSplitRegex = /(?:^|\n)\s*([0-9]{1,2})[\.、]\s+/g;
  const numMatches: Array<{ index: number; length: number; title: string }> = [];
  while ((m = numSplitRegex.exec(globalCleaned)) !== null) {
    if (m.index >= effectiveLength) break;
    numMatches.push({ index: m.index, length: m[0].length, title: `图 ${m[1]}` });
  }

  if (numMatches.length >= 2) {
    const results: ParsedPromptItem[] = [];
    for (let i = 0; i < numMatches.length; i++) {
      const start = numMatches[i].index + numMatches[i].length;
      const end = i + 1 < numMatches.length ? numMatches[i + 1].index : effectiveLength;
      const chunk = globalCleaned.slice(start, end).trim();
      if (chunk) {
        const item = parseSingleBlock(chunk, numMatches[i].title);
        item.params = { ...globalParams, ...item.params };
        results.push(item);
      }
    }
    if (results.length > 0) return results;
  }

  // 4. 单图降级
  const single = parseSingleBlock(globalCleaned, matches[0]?.title || '图 1');
  single.params = { ...globalParams, ...single.params };
  return [single];
}

export function parsePromptText(raw: string): ParsedPromptItem {
  const list = parseMultiPrompts(raw);
  return list[0] || { title: '图 1', prompt: '', negative_prompt: '', params: {}, loras: [] };
}
