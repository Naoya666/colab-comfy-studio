export const RENEWAL_PRESETS = [
  { minutes: 10, label: '+10 分钟' },
  { minutes: 30, label: '+30 分钟' },
  { minutes: 60, label: '+1 小时' },
] as const;

export const DEFAULT_RENEWAL_MINUTES = 30;
export const MAX_RENEWAL_MINUTES = 1440;

export function parseEpochSeconds(value: string | number | null | undefined): number | null {
  if (value == null || value === '') return null;
  if (typeof value === 'number') {
    return Number.isFinite(value) && value > 0 ? value : null;
  }
  const asNum = Number(value);
  if (Number.isFinite(asNum) && asNum > 0) return asNum;
  const parsedMs = Date.parse(value);
  return Number.isFinite(parsedMs) && parsedMs > 0 ? parsedMs / 1000 : null;
}

export function formatRemainingDuration(deadlineEpoch: number | null, nowSec: number): string {
  if (deadlineEpoch == null) return '未设置';
  const rem = Math.max(0, Math.ceil(deadlineEpoch - nowSec));
  if (rem <= 0) return '即将到期';
  const hours = Math.floor(rem / 3600);
  const mins = Math.floor((rem % 3600) / 60);
  const secs = rem % 60;
  if (hours > 0) {
    return mins > 0 ? `剩余 ${hours} 小时 ${mins} 分钟` : `剩余 ${hours} 小时`;
  }
  if (mins > 0) {
    return secs > 0 && mins < 10 ? `剩余 ${mins} 分 ${secs} 秒` : `剩余 ${mins} 分钟`;
  }
  return `剩余 ${secs} 秒`;
}

export interface RenewalPreviewInput {
  idleDeadline?: string | number | null;
  hardDeadline?: string | number | null;
  nowSec: number;
  addMinutes: number;
  extendHardDeadline: boolean;
}

export interface RenewalPreview {
  valid: boolean;
  addMinutes: number;
  currentIdleEpoch: number | null;
  currentHardEpoch: number | null;
  baseEpoch: number;
  rawTargetEpoch: number;
  exceedsHardDeadline: boolean;
  willClampToHard: boolean;
  effectiveIdleEpoch: number;
  effectiveHardEpoch: number | null;
  hardExtendedByMinutes: number;
  hasNoEffect: boolean;
}

export function computeRenewalPreview({
  idleDeadline,
  hardDeadline,
  nowSec,
  addMinutes,
  extendHardDeadline,
}: RenewalPreviewInput): RenewalPreview {
  const validMinutes = Number.isFinite(addMinutes) && addMinutes >= 1 && addMinutes <= MAX_RENEWAL_MINUTES;
  const safeMinutes = validMinutes ? Math.floor(addMinutes) : 0;
  const currentIdleEpoch = parseEpochSeconds(idleDeadline);
  const currentHardEpoch = parseEpochSeconds(hardDeadline);
  const baseEpoch = currentIdleEpoch != null ? Math.max(nowSec, currentIdleEpoch) : nowSec;
  const rawTargetEpoch = baseEpoch + safeMinutes * 60;
  const exceedsHardDeadline = Boolean(
    validMinutes && currentHardEpoch != null && rawTargetEpoch > currentHardEpoch,
  );
  const willClampToHard = Boolean(exceedsHardDeadline && !extendHardDeadline);
  const effectiveIdleEpoch =
    currentHardEpoch != null && !extendHardDeadline
      ? Math.min(rawTargetEpoch, currentHardEpoch)
      : rawTargetEpoch;
  const effectiveHardEpoch =
    currentHardEpoch == null
      ? null
      : extendHardDeadline && rawTargetEpoch > currentHardEpoch
        ? rawTargetEpoch
        : currentHardEpoch;
  const hardExtendedByMinutes =
    currentHardEpoch != null && effectiveHardEpoch != null && effectiveHardEpoch > currentHardEpoch
      ? Math.max(1, Math.ceil((effectiveHardEpoch - currentHardEpoch) / 60))
      : 0;
  const hasNoEffect = Boolean(
    validMinutes && currentIdleEpoch != null && effectiveIdleEpoch <= currentIdleEpoch,
  );
  return {
    valid: validMinutes,
    addMinutes: safeMinutes,
    currentIdleEpoch,
    currentHardEpoch,
    baseEpoch,
    rawTargetEpoch,
    exceedsHardDeadline,
    willClampToHard,
    effectiveIdleEpoch,
    effectiveHardEpoch,
    hardExtendedByMinutes,
    hasNoEffect,
  };
}
