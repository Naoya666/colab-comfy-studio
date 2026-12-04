let dictPromise: Promise<Record<string, string>> | null = null;

export const RATING_ZH_LABELS: Record<string, string> = {
  general: '全年龄',
  sensitive: '轻微擦边',
  questionable: '高擦边',
  explicit: 'R18 露骨',
};

export function loadDanbooruTagDict(): Promise<Record<string, string>> {
  if (!dictPromise) {
    dictPromise = import('../data/danbooru-tags-zh.json?raw')
      .then((mod) => Object.assign(Object.create(null), JSON.parse(mod.default)) as Record<string, string>)
      .catch(() => Object.create(null) as Record<string, string>);
  }
  return dictPromise;
}

export function normalizeDanbooruKey(tag: string): string {
  return tag
    .trim()
    .toLowerCase()
    .replace(/\\([()])/g, '$1')
    .replace(/\s+/g, '_');
}

function ownString(dict: Record<string, string>, key: string): string | null {
  if (!key || !Object.prototype.hasOwnProperty.call(dict, key)) return null;
  const val = dict[key];
  return typeof val === 'string' && val ? val : null;
}

export function lookupDanbooruZh(
  dict: Record<string, string> | null | undefined,
  rawTag?: string | null,
  displayTag?: string | null,
): string | null {
  if (!dict) return null;
  if (rawTag) {
    const found = ownString(dict, normalizeDanbooruKey(rawTag));
    if (found) return found;
  }
  if (displayTag) {
    const found = ownString(dict, normalizeDanbooruKey(displayTag));
    if (found) return found;
  }
  return null;
}

export function ratingZhLabel(tag: string): string {
  const key = normalizeDanbooruKey(tag);
  return Object.prototype.hasOwnProperty.call(RATING_ZH_LABELS, key) ? RATING_ZH_LABELS[key] : '';
}
