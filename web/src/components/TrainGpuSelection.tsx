import { useEffect, useId, useMemo, useState, type ReactNode } from 'react';
import { RefreshCw } from 'lucide-react';
import {
  apiFetch,
  getGpuComputeSpecs,
  getGpuSettings,
  getGpuSpecOrder,
  type ComputeSpec,
  type GpuSpecKey,
} from '../lib/gpu-api';
import { resolveGpuCheckRequest } from '../lib/colab-check';
import {
  DEFAULT_GPU_SPEC_ORDER,
  formatGpuSpecName,
  gpuSpecId,
  normalizeGpuSpecKey,
} from '../lib/gpu-spec-order';
import { formatHourlyRateOption } from '../lib/rate-format';
import type { GpuAccount } from './AccountDirectory';
import styles from './TrainStudio.module.css';

export const FALLBACK_VRAM_GB: Record<string, number> = {
  T4: 15,
  L4: 24,
  G4: 24,
  A100: 40,
  H100: 80,
};

export function specVramGb(
  spec: Record<string, unknown> | GpuSpecKey | null | undefined,
  liveSpec?: ComputeSpec | null,
): number {
  if (liveSpec?.vram_gb && Number.isFinite(liveSpec.vram_gb)) {
    return liveSpec.vram_gb;
  }
  const norm = normalizeGpuSpecKey(spec);
  if (!norm) return 15;
  return FALLBACK_VRAM_GB[norm.accelerator] ?? 15;
}

export function defaultTrainSpecForMinVram(
  minVramGb: number,
  current?: Record<string, unknown> | GpuSpecKey | null,
  order: readonly GpuSpecKey[] = DEFAULT_GPU_SPEC_ORDER,
): GpuSpecKey {
  const norm = normalizeGpuSpecKey(current);
  if (norm && specVramGb(norm) >= minVramGb) {
    return norm;
  }
  if (!norm && minVramGb <= 24) {
    const l4 = order.find((s) => s.accelerator === 'L4');
    if (l4) return normalizeGpuSpecKey(l4) || { variant: 'VARIANT_GPU', accelerator: 'L4', shape: 'SHAPE_STANDARD' };
  }
  const match = order.find((s) => specVramGb(s) >= minVramGb);
  return normalizeGpuSpecKey(match) || { variant: 'VARIANT_GPU', accelerator: 'L4', shape: 'SHAPE_STANDARD' };
}

function specOptionValue(spec: Record<string, unknown> | GpuSpecKey | null | undefined): string {
  const id = gpuSpecId(spec);
  return id || 'L4:SHAPE_STANDARD';
}

export function TrainGpuSelection({
  accountId,
  value,
  onChange,
  minVramGb = 15,
  label = 'GPU 实例规格（仅向上升配抢卡）',
  id,
  helperText,
  compact = false,
}: {
  accountId?: string | null;
  value: GpuSpecKey;
  onChange: (spec: GpuSpecKey) => void;
  minVramGb?: number;
  label?: string;
  id?: string;
  helperText?: ReactNode;
  compact?: boolean;
}) {
  const autoId = useId();
  const selectId = id || autoId;
  const [liveSpecs, setLiveSpecs] = useState<ComputeSpec[]>([]);
  const [specOrder, setSpecOrder] = useState<GpuSpecKey[]>(DEFAULT_GPU_SPEC_ORDER);
  const [accountName, setAccountName] = useState('');
  const [fallbackReason, setFallbackReason] = useState('');
  const [loading, setLoading] = useState(false);
  const [refreshTick, setRefreshTick] = useState(0);

  useEffect(() => {
    let live = true;
    void getGpuSpecOrder().then((res) => {
      if (live && Array.isArray(res.ordered_specs) && res.ordered_specs.length) {
        setSpecOrder(res.ordered_specs);
      }
    }).catch(() => {});
    return () => { live = false; };
  }, []);

  useEffect(() => {
    let live = true;
    setLiveSpecs([]);
    setAccountName('');
    setFallbackReason('');
    setLoading(true);

    async function load() {
      try {
        const [accounts, settings] = await Promise.all([
          apiFetch<GpuAccount[]>('/api/gpu/accounts'),
          getGpuSettings(),
        ]);
        if (!live) return;
        const request = resolveGpuCheckRequest(settings, accounts, accountId || null);
        if (request.provider !== 'colab') {
          setFallbackReason(
            request.reason === 'offline'
              ? '当前为离线模式，已展示完整参考规格列表。'
              : request.reason === 'real_disabled'
                ? '真实 GPU 开关未启用，已展示完整参考规格列表。'
                : accountId
                  ? '所选账号未连接 Colab 或已停用，已展示完整参考规格列表。'
                  : '账号池暂无已连接 Colab 的启用账号，已展示完整参考规格列表。',
          );
          return;
        }
        setAccountName(accounts.find((a) => a.account_id === request.accountId)?.alias || request.accountId);
        const fetched = await getGpuComputeSpecs('colab', request.accountId);
        if (!live) return;
        const eligibleGpu = fetched.filter(
          (s) => s.eligible === true
            && typeof s.key === 'object'
            && ['GPU', 'VARIANT_GPU'].includes(String(s.key?.variant || '')),
        );
        if (eligibleGpu.length > 0) {
          setLiveSpecs(eligibleGpu);
        } else {
          setFallbackReason('当前账号未返回可用 GPU 列表，已展示完整参考规格。');
        }
      } catch (e) {
        if (live) {
          setFallbackReason(`${e instanceof Error ? e.message : '规格查询失败'}（已回退参考规格列表）`);
        }
      } finally {
        if (live) setLoading(false);
      }
    }

    void load();
    return () => { live = false; };
  }, [accountId, refreshTick]);

  const orderedEntries = useMemo(() => {
    const orderRank = new Map<string, number>();
    specOrder.forEach((item, idx) => {
      const k = gpuSpecId(item);
      if (k && !orderRank.has(k)) orderRank.set(k, idx);
    });

    if (liveSpecs.length > 0) {
      const dedup = new Map<string, { key: GpuSpecKey; live: ComputeSpec }>();
      for (const spec of liveSpecs) {
        const norm = normalizeGpuSpecKey(spec.key as Record<string, unknown>);
        if (!norm) continue;
        const k = specOptionValue(norm);
        if (!dedup.has(k)) dedup.set(k, { key: norm, live: spec });
      }
      return Array.from(dedup.entries())
        .sort(([a], [b]) => (orderRank.get(a) ?? 999) - (orderRank.get(b) ?? 999))
        .map(([val, entry]) => ({ value: val, key: entry.key, live: entry.live as ComputeSpec | null }));
    }

    return specOrder
      .map((item) => normalizeGpuSpecKey(item))
      .filter((item): item is GpuSpecKey => Boolean(item))
      .map((norm) => ({ value: specOptionValue(norm), key: norm, live: null as ComputeSpec | null }));
  }, [liveSpecs, specOrder]);

  const normalizedValue = normalizeGpuSpecKey(value) || {
    variant: 'VARIANT_GPU',
    accelerator: 'L4',
    shape: 'SHAPE_STANDARD',
  };
  const currentValue = specOptionValue(normalizedValue);
  const currentInList = orderedEntries.some((entry) => entry.value === currentValue);
  const currentVram = specVramGb(
    normalizedValue,
    orderedEntries.find((entry) => entry.value === currentValue)?.live,
  );
  const currentTooLow = currentVram < minVramGb;

  return (
    <div className={styles.fieldGroup}>
      <label htmlFor={selectId}>{label}</label>
      <select
        id={selectId}
        value={currentValue}
        onChange={(e) => {
          const picked = orderedEntries.find((entry) => entry.value === e.target.value);
          if (picked) onChange(picked.key);
        }}
      >
        {!currentInList && (
          <option value={currentValue}>
            {formatGpuSpecName(normalizedValue)} · {currentVram} GB 显存
            {currentTooLow ? `（低于 ${minVramGb} GB 门槛）` : '（当前已选，提交时校验）'}
          </option>
        )}
        {orderedEntries.map((entry) => {
          const vram = specVramGb(entry.key, entry.live);
          const belowMin = vram < minVramGb;
          const rateText = entry.live
            ? ` · ${formatHourlyRateOption(entry.live.reference_rate_hourly, entry.live)}`
            : '';
          return (
            <option key={entry.value} value={entry.value} disabled={belowMin}>
              {formatGpuSpecName(entry.key)} · {vram} GB 显存{rateText}
              {belowMin ? `（低于 ${minVramGb} GB 门槛）` : ''}
            </option>
          );
        })}
      </select>

      {helperText && <span className="muted small">{helperText}</span>}

      <div className={styles.gpuSelectMeta}>
        <span className="muted small">
          {liveSpecs.length > 0 && accountName
            ? (compact ? `账号：${accountName}` : `已查询账号「${accountName}」支持的规格与费率（有资格不代表当前一定有空闲卡）`)
            : fallbackReason || (loading ? '正在查询账号支持的 GPU…' : '完整 Colab GPU 规格列表')}
        </span>
        <button
          type="button"
          className="button ghost small"
          disabled={loading}
          onClick={() => setRefreshTick((n) => n + 1)}
        >
          <RefreshCw size={12} className={loading ? styles.spin : undefined} aria-hidden />
          {loading ? '查询中…' : '刷新 GPU 规格'}
        </button>
      </div>
    </div>
  );
}
