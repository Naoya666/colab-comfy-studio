import type { GpuParameter } from './gpu-api';

export type JsonPromptSeparator = 'comma' | 'space' | 'newline';

export function joinJsonTextParts(first: string, second: string, separator: JsonPromptSeparator): string {
  const a = first.trim();
  const b = second.trim();
  if (!a) return b;
  if (!b) return a;
  if (separator === 'newline') {
    return `${first.replace(/[ \t\r\n]+$/, '')}\n${second.replace(/^[ \t\r\n]+/, '')}`;
  }
  if (separator === 'space') {
    return `${a} ${b}`;
  }
  if (/\n$/.test(a) || /^\n/.test(b)) {
    return `${a.replace(/[ \t]+$/, '')}\n${b.replace(/^[ \t]+/, '')}`;
  }
  if (/[,;:]$/.test(a)) {
    const cleanB = b.replace(/^[,，、;；\s]+/, '');
    return cleanB ? `${a} ${cleanB}` : a;
  }
  if (/[，、；：]$/.test(a)) {
    const cleanB = b.replace(/^[,，、;；\s]+/, '');
    return cleanB ? `${a}${cleanB}` : a;
  }
  if (/^[,，、;；]/.test(b)) {
    const cleanB = b.replace(/^[,，、;；\s]+/, '');
    return cleanB ? `${a}, ${cleanB}` : a;
  }
  return `${a}, ${b}`;
}

export type JsonContainer = Record<string, unknown> | unknown[];

export interface JsonSchemaOption {
  value: string | number | boolean;
  label?: string;
}

export interface JsonSchemaNode {
  type?: 'object' | 'array' | 'string' | 'number' | 'integer' | 'boolean';
  label?: string;
  description?: string;
  placeholder?: string;
  multiline?: boolean;
  enum?: Array<string | number | boolean>;
  choices?: Array<string | number | boolean>;
  options?: Array<JsonSchemaOption | string | number | boolean>;
  default?: unknown;
  properties?: Record<string, JsonSchemaNode>;
  fields?: Record<string, JsonSchemaNode>;
  items?: JsonSchemaNode;
  item_presets?: Array<{ label: string; value: Record<string, unknown> }>;
  collapsed?: boolean;
  summary_path?: string;
  trigger_target?: string;
}

export type ParseJsonPromptResult =
  | { ok: true; value: JsonContainer }
  | { ok: false; error: string };

const FENCE_RE = /^\s*```(?:json)?\s*\r?\n([\s\S]*?)\r?\n?\s*```\s*$/i;

function isPlainObject(value: unknown): value is Record<string, unknown> {
  return Boolean(value && typeof value === 'object' && !Array.isArray(value));
}

export function isJsonParameter(param?: GpuParameter | null): boolean {
  if (!param || typeof param !== 'object') return false;
  const kind = String(param.type || '').trim().toLowerCase();
  if (kind === 'json') return true;
  if (String(param.format || '').trim().toLowerCase() === 'json') return true;
  if (String(param.widget || '').trim().toLowerCase() === 'json') return true;
  if (isPlainObject(param.json_schema)) return true;
  return false;
}

export function isStructuredParam(param?: GpuParameter | null): boolean {
  if (!param || typeof param !== 'object') return false;
  const kind = String(param.type || '').trim().toLowerCase();
  return isJsonParameter(param) || kind === 'object' || kind === 'array';
}

export function stripMarkdownJsonFence(raw: string): string {
  const trimmed = raw.trim();
  const match = FENCE_RE.exec(trimmed);
  return match ? match[1].trim() : trimmed;
}

export function parseJsonPrompt(
  value: unknown,
  opts: { allowEmpty?: boolean } = {},
): ParseJsonPromptResult {
  if (isPlainObject(value) || Array.isArray(value)) {
    return { ok: true, value: structuredCloneSafe(value) as JsonContainer };
  }
  if (typeof value === 'string') {
    const cleaned = stripMarkdownJsonFence(value);
    if (!cleaned) {
      if (opts.allowEmpty) return { ok: true, value: {} };
      return { ok: false, error: 'JSON 输入不能为空' };
    }
    try {
      const parsed: unknown = JSON.parse(cleaned);
      if (!isPlainObject(parsed) && !Array.isArray(parsed)) {
        return { ok: false, error: '结构化 JSON 根节点必须是对象（{...}）或数组（[...]）' };
      }
      return { ok: true, value: parsed };
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'JSON 语法错误';
      return { ok: false, error: `JSON 语法无效：${msg}` };
    }
  }
  return { ok: false, error: '结构化 JSON 必须是对象、数组或合法的 JSON 字符串' };
}

export function tryParseJsonContainer(value: unknown): JsonContainer | null {
  if (isPlainObject(value) || Array.isArray(value)) {
    return value;
  }
  if (typeof value !== 'string') return null;
  const cleaned = stripMarkdownJsonFence(value);
  if (!cleaned || (!cleaned.startsWith('{') && !cleaned.startsWith('['))) return null;
  const parsed = parseJsonPrompt(cleaned);
  return parsed.ok ? parsed.value : null;
}

export function structuredCloneSafe<T>(value: T): T {
  if (value === null || value === undefined || typeof value !== 'object') return value;
  return JSON.parse(JSON.stringify(value)) as T;
}

function isEmptyJsonValue(value: unknown): boolean {
  if (value === null || value === undefined) return true;
  if (typeof value === 'string') return value.trim() === '';
  if (Array.isArray(value)) return value.length === 0;
  if (isPlainObject(value)) return Object.keys(value).length === 0;
  return false;
}

export function pruneEmptyJson(value: unknown, isRoot = true): unknown {
  if (isPlainObject(value)) {
    const next: Record<string, unknown> = {};
    for (const [key, item] of Object.entries(value)) {
      const pruned = pruneEmptyJson(item, false);
      if (!isEmptyJsonValue(pruned)) {
        next[key] = pruned;
      }
    }
    return isRoot || Object.keys(next).length > 0 ? next : {};
  }
  if (Array.isArray(value)) {
    const next: unknown[] = [];
    for (const item of value) {
      const pruned = pruneEmptyJson(item, false);
      if (!isEmptyJsonValue(pruned)) {
        next.push(pruned);
      }
    }
    return isRoot || next.length > 0 ? next : [];
  }
  if (typeof value === 'string') return value.trim();
  return value;
}

export function serializeJsonPrompt(
  value: unknown,
  spec?: GpuParameter | null,
  opts: { prune?: boolean; pretty?: boolean } = {},
): string {
  const parsed = typeof value === 'string'
    ? parseJsonPrompt(value, { allowEmpty: true })
    : parseJsonPrompt(value, { allowEmpty: true });
  const container = parsed.ok ? parsed.value : {};
  const shouldPrune = opts.prune ?? (spec?.json_prune_empty !== undefined ? Boolean(spec.json_prune_empty) : true);
  const target = shouldPrune ? pruneEmptyJson(container) : container;
  const pretty = opts.pretty ?? (String(spec?.json_serialize || 'compact').toLowerCase() === 'pretty');
  return pretty ? JSON.stringify(target, null, 2) : JSON.stringify(target);
}

export function schemaProperties(schema?: JsonSchemaNode | null): Record<string, JsonSchemaNode> {
  if (!schema || typeof schema !== 'object') return {};
  if (isPlainObject(schema.properties)) return schema.properties;
  if (isPlainObject(schema.fields)) return schema.fields;
  return {};
}

export function schemaOptions(schema?: JsonSchemaNode | null): Array<{ value: string; label: string }> {
  if (!schema || typeof schema !== 'object') return [];
  const raw = schema.options || schema.choices || schema.enum;
  if (!Array.isArray(raw)) return [];
  return raw.map((item) => {
    if (isPlainObject(item) && 'value' in item) {
      return {
        value: String(item.value),
        label: item.label ? String(item.label) : String(item.value),
      };
    }
    return { value: String(item), label: String(item) };
  });
}

function isEnumSchema(schema?: JsonSchemaNode | null): boolean {
  return schemaOptions(schema).length > 0;
}

function stringAlreadyContains(haystack: string, needle: string): boolean {
  const target = needle.trim().toLowerCase();
  if (!target) return true;
  const text = haystack.trim().toLowerCase();
  if (text === target) return true;
  const segments = text.split(/[,，、\n]+/).map((part) => part.trim()).filter(Boolean);
  return segments.includes(target);
}

function canonicalKey(value: unknown): string {
  if (Array.isArray(value)) {
    return `[${value.map(canonicalKey).join(',')}]`;
  }
  if (isPlainObject(value)) {
    const entries = Object.keys(value)
      .sort()
      .map((k) => `${JSON.stringify(k)}:${canonicalKey(value[k])}`);
    return `{${entries.join(',')}}`;
  }
  return JSON.stringify(value);
}

/**
 * Merge a fixed JSON fragment into the main JSON value.
 * Mirrors api/app/gpu/json_prompt.py::merge_json_prompt:
 * - Main value comes first; shared string fields append fixed text (unless enum or duplicate).
 * - Nested objects deep-merge preserving main key order.
 * - Arrays append non-duplicate items from fixed.
 */
export function mergeJsonPrompt(
  mainVal: unknown,
  fixedVal: unknown,
  opts: { separator?: JsonPromptSeparator; schema?: JsonSchemaNode | null } = {},
): unknown {
  const separator = opts.separator || 'comma';
  const schema = opts.schema || null;

  if (isEmptyJsonValue(fixedVal)) return structuredCloneSafe(mainVal);
  if (isEmptyJsonValue(mainVal)) return structuredCloneSafe(fixedVal);

  if (isPlainObject(mainVal) && isPlainObject(fixedVal)) {
    const props = schemaProperties(schema);
    const merged: Record<string, unknown> = {};
    for (const [key, mItem] of Object.entries(mainVal)) {
      if (Object.prototype.hasOwnProperty.call(fixedVal, key)) {
        merged[key] = mergeJsonPrompt(mItem, fixedVal[key], {
          separator,
          schema: props[key] || null,
        });
      } else {
        merged[key] = structuredCloneSafe(mItem);
      }
    }
    for (const [key, fItem] of Object.entries(fixedVal)) {
      if (!Object.prototype.hasOwnProperty.call(mainVal, key)) {
        merged[key] = structuredCloneSafe(fItem);
      }
    }
    return merged;
  }

  if (Array.isArray(mainVal) && Array.isArray(fixedVal)) {
    const result: unknown[] = mainVal.filter((item) => !isEmptyJsonValue(item)).map(structuredCloneSafe);
    const seenStrings = new Set(
      result.filter((item): item is string => typeof item === 'string').map((s) => s.trim().toLowerCase()),
    );
    const seenObjects = new Set(
      result.filter((item) => typeof item !== 'string').map((item) => canonicalKey(item)),
    );
    for (const item of fixedVal) {
      if (isEmptyJsonValue(item)) continue;
      if (typeof item === 'string') {
        const norm = item.trim().toLowerCase();
        if (!seenStrings.has(norm)) {
          seenStrings.add(norm);
          result.push(item);
        }
      } else {
        const sig = canonicalKey(item);
        if (!seenObjects.has(sig)) {
          seenObjects.add(sig);
          result.push(structuredCloneSafe(item));
        }
      }
    }
    return result;
  }

  if (typeof mainVal === 'string' && typeof fixedVal === 'string') {
    if (isEnumSchema(schema)) return mainVal;
    if (stringAlreadyContains(mainVal, fixedVal)) return mainVal;
    return joinJsonTextParts(mainVal, fixedVal, separator);
  }

  return structuredCloneSafe(mainVal);
}

export function getPathValue(root: unknown, path: string): unknown {
  if (!path) return root;
  const segments = path.split('.').filter(Boolean);
  let cur: unknown = root;
  for (const seg of segments) {
    if (isPlainObject(cur) && Object.prototype.hasOwnProperty.call(cur, seg)) {
      cur = cur[seg];
    } else if (Array.isArray(cur) && /^\d+$/.test(seg)) {
      cur = cur[Number(seg)];
    } else {
      return undefined;
    }
  }
  return cur;
}

export function setPathValue(root: Record<string, unknown>, path: string, nextValue: unknown): Record<string, unknown> {
  const segments = path.split('.').filter(Boolean);
  if (!segments.length) return root;
  const clone = structuredCloneSafe(root);
  let cursor: Record<string, unknown> = clone;
  for (let i = 0; i < segments.length - 1; i += 1) {
    const seg = segments[i];
    if (!isPlainObject(cursor[seg])) {
      cursor[seg] = {};
    }
    cursor = cursor[seg] as Record<string, unknown>;
  }
  cursor[segments[segments.length - 1]] = structuredCloneSafe(nextValue);
  return clone;
}

export function extractJsonSummary(value: unknown, summaryPath?: string | null): string {
  const parsed = tryParseJsonContainer(value);
  if (!parsed) return '';

  const candidates = [
    ...(summaryPath ? [summaryPath] : []),
    'summary.caption',
    'caption',
    'subject',
    'prompt',
    'description',
    'scene',
    'summary.description',
  ];
  for (const path of candidates) {
    const found = getPathValue(parsed, path);
    if (typeof found === 'string' && found.trim()) {
      return found.trim();
    }
  }

  // Fallback: collect first meaningful string values via DFS (skip short label-only keys if possible).
  const fallbackTexts: string[] = [];
  const walk = (node: unknown, depth = 0) => {
    if (depth > 8 || fallbackTexts.length >= 3) return;
    if (typeof node === 'string') {
      const cleaned = node.trim();
      if (cleaned) fallbackTexts.push(cleaned);
      return;
    }
    if (Array.isArray(node)) {
      for (const item of node) walk(item, depth + 1);
      return;
    }
    if (isPlainObject(node)) {
      for (const [k, v] of Object.entries(node)) {
        if (k === 'label' || k === 'canvas') continue;
        walk(v, depth + 1);
      }
    }
  };
  walk(parsed);
  return fallbackTexts.join(' · ');
}

export function inferSchemaFromValue(value: unknown, keyName?: string): JsonSchemaNode {
  if (isPlainObject(value)) {
    const properties: Record<string, JsonSchemaNode> = {};
    for (const [k, v] of Object.entries(value)) {
      properties[k] = inferSchemaFromValue(v, k);
    }
    return { type: 'object', label: keyName, properties };
  }
  if (Array.isArray(value)) {
    const firstObj = value.find((item) => isPlainObject(item));
    if (firstObj && isPlainObject(firstObj)) {
      const mergedKeys: Record<string, unknown> = {};
      for (const item of value) {
        if (isPlainObject(item)) {
          for (const [k, v] of Object.entries(item)) {
            if (!(k in mergedKeys)) mergedKeys[k] = v;
          }
        }
      }
      return {
        type: 'array',
        label: keyName,
        items: inferSchemaFromValue(mergedKeys),
      };
    }
    return {
      type: 'array',
      label: keyName,
      items: { type: 'string' },
    };
  }
  if (typeof value === 'boolean') return { type: 'boolean', label: keyName };
  if (typeof value === 'number') {
    return { type: Number.isInteger(value) ? 'integer' : 'number', label: keyName };
  }
  const text = typeof value === 'string' ? value : '';
  const multiline = text.length > 56 || text.includes('\n') || /caption|desc|action|composition|prompt|detail|scene/i.test(keyName || '');
  return { type: 'string', label: keyName, multiline };
}

export function defaultValueFromSchema(schema?: JsonSchemaNode | null): unknown {
  if (!schema) return {};
  if (schema.default !== undefined) return structuredCloneSafe(schema.default);
  const props = schemaProperties(schema);
  if (schema.type === 'object' || Object.keys(props).length > 0) {
    const out: Record<string, unknown> = {};
    for (const [k, child] of Object.entries(props)) {
      out[k] = defaultValueFromSchema(child);
    }
    return out;
  }
  if (schema.type === 'array') return [];
  if (schema.type === 'boolean') return false;
  if (schema.type === 'integer' || schema.type === 'number') return 0;
  return '';
}

export interface TriggerTargetOption {
  path: string;
  kind: 'string_array' | 'string';
  label: string;
}

export function findCandidateTriggerPaths(
  sampleObj: unknown,
  schema?: JsonSchemaNode | null,
): TriggerTargetOption[] {
  const options: TriggerTargetOption[] = [];
  const seen = new Set<string>();
  const add = (path: string, kind: 'string_array' | 'string', label: string) => {
    if (!path || seen.has(path)) return;
    seen.add(path);
    options.push({ path, kind, label });
  };

  if (schema?.trigger_target) {
    const val = getPathValue(sampleObj, schema.trigger_target);
    add(
      schema.trigger_target,
      Array.isArray(val) ? 'string_array' : 'string',
      `${schema.trigger_target}（推荐）`,
    );
  }

  const walkSchema = (node: JsonSchemaNode | null | undefined, prefix: string) => {
    if (!node) return;
    const props = schemaProperties(node);
    for (const [key, child] of Object.entries(props)) {
      const path = prefix ? `${prefix}.${key}` : key;
      if (child.type === 'array' && (!child.items || child.items.type === 'string')) {
        add(path, 'string_array', child.label ? `${child.label} (${path})` : path);
      } else if (child.type === 'string' && !isEnumSchema(child)) {
        add(path, 'string', child.label ? `${child.label} (${path})` : path);
      } else if (child.type === 'object' || Object.keys(schemaProperties(child)).length > 0) {
        walkSchema(child, path);
      }
    }
  };
  walkSchema(schema, '');

  const walkObj = (node: unknown, prefix: string, depth = 0) => {
    if (depth > 4 || !isPlainObject(node)) return;
    for (const [key, val] of Object.entries(node)) {
      const path = prefix ? `${prefix}.${key}` : key;
      if (Array.isArray(val) && val.every((item) => typeof item === 'string')) {
        add(path, 'string_array', path);
      } else if (typeof val === 'string') {
        add(path, 'string', path);
      } else if (isPlainObject(val)) {
        walkObj(val, path, depth + 1);
      }
    }
  };
  walkObj(sampleObj, '');

  // Prioritize meta/tags string arrays first, then caption/style strings.
  options.sort((a, b) => {
    const score = (item: TriggerTargetOption) => {
      if (schema?.trigger_target && item.path === schema.trigger_target) return 0;
      if (item.kind === 'string_array' && /meta|tag|style|trigger/i.test(item.path)) return 1;
      if (item.kind === 'string_array') return 2;
      if (/caption|style|prompt/i.test(item.path)) return 3;
      return 4;
    };
    return score(a) - score(b);
  });

  if (!options.length) {
    options.push({ path: 'summary.meta', kind: 'string_array', label: 'summary.meta' });
  }
  return options;
}

export function hasTriggerWordInJson(
  fixedJsonText: string,
  word: string,
  targetPath: string,
  kind: 'string_array' | 'string',
): boolean {
  const target = word.trim().toLowerCase();
  if (!target) return false;
  const parsed = tryParseJsonContainer(fixedJsonText);
  if (!parsed || !isPlainObject(parsed)) return false;
  const current = getPathValue(parsed, targetPath);
  if (kind === 'string_array' && Array.isArray(current)) {
    return current.some((item) => typeof item === 'string' && item.trim().toLowerCase() === target);
  }
  if (typeof current === 'string') {
    return stringAlreadyContains(current, word);
  }
  return false;
}

export function toggleTriggerWordInJson(
  fixedJsonText: string,
  word: string,
  targetPath: string,
  kind: 'string_array' | 'string',
  separator: JsonPromptSeparator,
): string {
  const cleanWord = word.trim();
  if (!cleanWord) return fixedJsonText;
  const parsed = tryParseJsonContainer(fixedJsonText);
  const root: Record<string, unknown> = parsed && isPlainObject(parsed) ? structuredCloneSafe(parsed) : {};
  const current = getPathValue(root, targetPath);
  const targetLower = cleanWord.toLowerCase();

  let nextFieldValue: unknown;
  if (kind === 'string_array') {
    const list = Array.isArray(current) ? current.filter((item): item is string => typeof item === 'string') : [];
    if (list.some((item) => item.trim().toLowerCase() === targetLower)) {
      nextFieldValue = list.filter((item) => item.trim().toLowerCase() !== targetLower);
    } else {
      nextFieldValue = [...list, cleanWord];
    }
  } else {
    const text = typeof current === 'string' ? current : '';
    if (stringAlreadyContains(text, cleanWord)) {
      const parts = text.split(/[,，、\n]+/).map((p) => p.trim()).filter(Boolean);
      nextFieldValue = parts.filter((p) => p.toLowerCase() !== targetLower).join(', ');
    } else {
      nextFieldValue = joinJsonTextParts(text, cleanWord, separator);
    }
  }

  const updated = pruneEmptyJson(setPathValue(root, targetPath, nextFieldValue));
  if (isPlainObject(updated) && Object.keys(updated).length === 0) return '';
  return JSON.stringify(updated, null, 2);
}
