export type RateSource = 'live' | 'dynamic' | 'reference' | 'fallback' | null;

export interface RateSourceMeta {
  rate_source?: RateSource;
  rate_sample_count?: number;
  rate_stale_window?: boolean;
  rate_latest_local_date?: string | null;
}

export function formatRateSourceTag(meta?: RateSourceMeta | null): string {
  if (!meta?.rate_source) return '';
  if (meta.rate_source === 'live') return '实时';
  if (meta.rate_source === 'dynamic') {
    if (meta.rate_stale_window) {
      return meta.rate_latest_local_date
        ? `历史实测 · ${meta.rate_latest_local_date}`
        : '历史实测';
    }
    return meta.rate_sample_count
      ? `近期实测 · ${meta.rate_sample_count}次`
      : '近期实测';
  }
  if (meta.rate_source === 'reference') return '参考';
  if (meta.rate_source === 'fallback') return '兜底';
  return '';
}

export function formatRateOptionSuffix(meta?: RateSourceMeta | null): string {
  if (!meta?.rate_source) return '';
  if (meta.rate_source === 'live') return '实时';
  if (meta.rate_source === 'dynamic') {
    if (meta.rate_stale_window) {
      return meta.rate_latest_local_date
        ? `历史实测 ${meta.rate_latest_local_date.slice(5)}`
        : '历史实测';
    }
    return '近期实测';
  }
  if (meta.rate_source === 'reference') return '参考';
  if (meta.rate_source === 'fallback') return '兜底';
  return '';
}

export function formatRateDeltaPct(deltaRatio?: number | null): string | null {
  if (deltaRatio == null || !Number.isFinite(deltaRatio)) return null;
  const pct = Math.round(deltaRatio * 100);
  if (pct === 0) return '持平';
  return pct > 0 ? `+${pct}%` : `${pct}%`;
}

export function formatHourlyRateOption(
  hourlyRate?: number | null,
  meta?: RateSourceMeta | null,
): string {
  if (hourlyRate == null || !Number.isFinite(hourlyRate)) return '估算费率未知';
  const suffix = formatRateOptionSuffix(meta);
  return `${hourlyRate.toFixed(2)} CU/h${suffix ? `（${suffix}）` : ''}`;
}
