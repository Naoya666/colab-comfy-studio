export const GALLERY_PAGE_SIZE_OPTIONS = [24, 48, 96] as const;
export type GalleryPageSize = (typeof GALLERY_PAGE_SIZE_OPTIONS)[number];
export const DEFAULT_GALLERY_PAGE_SIZE: GalleryPageSize = 48;

const GALLERY_PAGE_SIZE_STORAGE_KEY = 'studio.gallery.pageSize';

export function isGalleryPageSize(value: unknown): value is GalleryPageSize {
  return typeof value === 'number' && (GALLERY_PAGE_SIZE_OPTIONS as readonly number[]).includes(value);
}

export function loadGalleryPageSize(): GalleryPageSize {
  try {
    const raw = window.localStorage.getItem(GALLERY_PAGE_SIZE_STORAGE_KEY);
    const parsed = raw ? Number.parseInt(raw, 10) : NaN;
    if (isGalleryPageSize(parsed)) return parsed;
  } catch {
    // ignore storage errors in private mode / SSR
  }
  return DEFAULT_GALLERY_PAGE_SIZE;
}

export function saveGalleryPageSize(size: GalleryPageSize): void {
  try {
    window.localStorage.setItem(GALLERY_PAGE_SIZE_STORAGE_KEY, String(size));
  } catch {
    // ignore storage errors
  }
}

export function computeTotalPages(totalItems: number, pageSize: number): number {
  if (totalItems <= 0 || pageSize <= 0) return 1;
  return Math.max(1, Math.ceil(totalItems / pageSize));
}

export function clampGalleryPage(page: number, totalItems: number, pageSize: number): number {
  const totalPages = computeTotalPages(totalItems, pageSize);
  const normalized = Number.isFinite(page) ? Math.floor(page) : 1;
  return Math.min(Math.max(1, normalized), totalPages);
}

export type PaginationToken = number | 'ellipsis-left' | 'ellipsis-right';

export function buildPaginationTokens(currentPage: number, totalPages: number): PaginationToken[] {
  const total = Math.max(1, Math.floor(totalPages));
  const current = Math.min(Math.max(1, Math.floor(currentPage)), total);
  if (total <= 7) {
    return Array.from({ length: total }, (_, idx) => idx + 1);
  }
  if (current <= 4) {
    return [1, 2, 3, 4, 5, 'ellipsis-right', total];
  }
  if (current >= total - 3) {
    return [1, 'ellipsis-left', total - 4, total - 3, total - 2, total - 1, total];
  }
  return [1, 'ellipsis-left', current - 1, current, current + 1, 'ellipsis-right', total];
}

export type GalleryDatePresetKey = 'today' | '7d' | '30d' | 'month' | 'all';

export const GALLERY_DATE_PRESETS: { key: GalleryDatePresetKey; label: string }[] = [
  { key: 'today', label: '今天' },
  { key: '7d', label: '近 7 天' },
  { key: '30d', label: '近 30 天' },
  { key: 'month', label: '本月' },
  { key: 'all', label: '全部' },
];

export function localTodayIsoFallback(): string {
  const now = new Date();
  const y = now.getFullYear();
  const m = String(now.getMonth() + 1).padStart(2, '0');
  const d = String(now.getDate()).padStart(2, '0');
  return `${y}-${m}-${d}`;
}

export function shiftIsoDate(isoDate: string, deltaDays: number): string {
  const [y, m, d] = isoDate.split('-').map(Number);
  const dt = new Date(Date.UTC(y, m - 1, d + deltaDays));
  const yyyy = dt.getUTCFullYear();
  const mm = String(dt.getUTCMonth() + 1).padStart(2, '0');
  const dd = String(dt.getUTCDate()).padStart(2, '0');
  return `${yyyy}-${mm}-${dd}`;
}

export function galleryDatePresetRange(today: string, preset: GalleryDatePresetKey): { start: string; end: string } {
  if (preset === 'all') return { start: '', end: '' };
  if (preset === 'today') return { start: today, end: today };
  if (preset === '7d') return { start: shiftIsoDate(today, -6), end: today };
  if (preset === '30d') return { start: shiftIsoDate(today, -29), end: today };
  return { start: `${today.slice(0, 7)}-01`, end: today };
}

export function matchGalleryDatePreset(today: string, startDate: string, endDate: string): GalleryDatePresetKey | null {
  for (const preset of GALLERY_DATE_PRESETS) {
    const range = galleryDatePresetRange(today, preset.key);
    if (startDate === range.start && endDate === range.end) return preset.key;
  }
  return null;
}

export function formatGalleryDateRangeLabel(today: string, startDate: string, endDate: string): string {
  if (!startDate && !endDate) return '全部日期';
  const preset = matchGalleryDatePreset(today, startDate, endDate);
  if (preset === 'today') return `今天 · ${today.slice(5)}`;
  if (preset === '7d') return `近 7 天 · ${startDate.slice(5)} ~ ${endDate.slice(5)}`;
  if (preset === '30d') return `近 30 天 · ${startDate.slice(5)} ~ ${endDate.slice(5)}`;
  if (preset === 'month') return `本月 · ${startDate.slice(5)} ~ ${endDate.slice(5)}`;
  if (startDate && endDate) return startDate === endDate ? startDate : `${startDate} ~ ${endDate}`;
  return startDate ? `${startDate} 起` : `截至 ${endDate}`;
}
