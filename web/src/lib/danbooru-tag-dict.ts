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
      .then((mod) => JSON.parse(mod.default) as Record<string, string>)
      .catch(() => ({}));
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

export function lookupDanbooruZh(
  dict: Record<string, string> | null | undefined,
  rawTag?: string | null,
  displayTag?: string | null,
): string | null {
  if (!dict) return null;
  if (rawTag) {
    const key = normalizeDanbooruKey(rawTag);
    if (dict[key]) return dict[key];
  }
  if (displayTag) {
    const key = normalizeDanbooruKey(displayTag);
    if (dict[key]) return dict[key];
  }
  return null;
}

export function ratingZhLabel(tag: string): string {
  return RATING_ZH_LABELS[normalizeDanbooruKey(tag)] || '';
}
