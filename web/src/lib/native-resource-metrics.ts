export type MetricTone = 'normal' | 'warn' | 'danger';

export const DISK_DANGER_BYTES = 5 * 1024 ** 3;
export const DEFAULT_DISK_WARN_GB = 20;

export function formatBytes(bytes: number | null | undefined): string {
  if (bytes == null || !Number.isFinite(bytes) || bytes < 0) return '—';
  const gib = 1024 ** 3;
  const mib = 1024 ** 2;
  const kib = 1024;
  if (bytes >= gib) return `${(bytes / gib).toFixed(bytes >= 100 * gib ? 0 : 2)} GiB`;
  if (bytes >= mib) return `${(bytes / mib).toFixed(bytes >= 100 * mib ? 0 : 1)} MiB`;
  if (bytes >= kib) return `${(bytes / kib).toFixed(1)} KiB`;
  return `${Math.round(bytes)} B`;
}

export function formatGiB(bytes?: number | null, digits = 1): string {
  if (bytes == null || !Number.isFinite(bytes)) return '—';
  return `${(bytes / 1024 ** 3).toFixed(digits)} GiB`;
}

export function formatDiskFreeGiB(bytes?: number | null): string {
  if (bytes == null || !Number.isFinite(bytes)) return '—';
  const gib = bytes / 1024 ** 3;
  return `${gib.toFixed(gib < 10 ? 2 : 1)} GiB`;
}

export function ratioTone(pct: number): MetricTone {
  if (pct >= 95) return 'danger';
  if (pct >= 85) return 'warn';
  return 'normal';
}

export function resolveDiskMinFreeGb(minFreeGb?: number | null): number {
  if (minFreeGb != null && Number.isFinite(minFreeGb) && minFreeGb > 0) {
    return minFreeGb;
  }
  return DEFAULT_DISK_WARN_GB;
}

export function diskFreeTone(bytes?: number | null, minFreeGb?: number | null): MetricTone {
  if (bytes == null || !Number.isFinite(bytes)) return 'normal';
  if (bytes < DISK_DANGER_BYTES) return 'danger';
  const warnBytes = Math.max(DISK_DANGER_BYTES, resolveDiskMinFreeGb(minFreeGb) * 1024 ** 3);
  if (bytes < warnBytes) return 'warn';
  return 'normal';
}

export interface DiskMetricSummary {
  freeBytes: number | null;
  totalBytes: number | null;
  usedBytes: number | null;
  usedPct: number | null;
  hasCapacity: boolean;
  tone: MetricTone;
  minFreeGb: number;
}

export function computeDiskMetric({
  freeBytes,
  totalBytes,
  usedBytes,
  minFreeGb,
}: {
  freeBytes?: number | null;
  totalBytes?: number | null;
  usedBytes?: number | null;
  minFreeGb?: number | null;
}): DiskMetricSummary {
  const free = freeBytes != null && Number.isFinite(freeBytes) ? Math.max(0, freeBytes) : null;
  const total = totalBytes != null && Number.isFinite(totalBytes) && totalBytes > 0 ? totalBytes : null;
  let used = usedBytes != null && Number.isFinite(usedBytes) ? Math.max(0, usedBytes) : null;
  if (used == null && total != null && free != null) {
    used = Math.max(0, total - free);
  }
  const hasCapacity = total != null && used != null;
  const usedPct = total != null && used != null ? Math.max(0, Math.min(100, (used / total) * 100)) : null;
  const resolvedMinFreeGb = resolveDiskMinFreeGb(minFreeGb);
  return {
    freeBytes: free,
    totalBytes: total,
    usedBytes: used,
    usedPct,
    hasCapacity,
    tone: diskFreeTone(free, resolvedMinFreeGb),
    minFreeGb: resolvedMinFreeGb,
  };
}
