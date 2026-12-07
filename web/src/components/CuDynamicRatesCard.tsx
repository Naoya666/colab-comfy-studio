import { useCallback, useEffect, useState } from 'react';
import { ChevronDown, ChevronRight, Gauge, RefreshCw, RotateCcw, Undo2 } from 'lucide-react';
import {
  apiMessage,
  getCuRates,
  recalculateCuRates,
  resetCuRates,
  type CuSessionKind,
  type DynamicRatesOverview,
  type DynamicRateSpecItem,
} from '../lib/gpu-api';
import { formatRateDeltaPct } from '../lib/rate-format';
import { cuNumber, formatDateTime } from '../lib/ui-helpers';
import { Card } from './ui';
import styles from '../gpu.module.css';

const SESSION_KIND_LABELS: Record<CuSessionKind, string> = {
  single_job: '单次任务',
  smart_reuse: '智能复用',
  multi_domain: '跨域复用',
  native_comfy: '原生 ComfyUI',
  prep: '缓存准备',
  model_transfer: '模型库下载',
  smoke: '冒烟测试',
};

function sessionKindLabel(kind?: string): string {
  if (!kind) return '未知类型';
  return SESSION_KIND_LABELS[kind as CuSessionKind] || kind;
}

export function CuDynamicRatesCard({
  canEdit,
  refreshSignal,
}: {
  canEdit: boolean;
  refreshSignal?: number | string | null;
}) {
  const [data, setData] = useState<DynamicRatesOverview | null>(null);
  const [loading, setLoading] = useState(false);
  const [busyAction, setBusyAction] = useState<string | null>(null);
  const [confirmResetAll, setConfirmResetAll] = useState(false);
  const [expanded, setExpanded] = useState<Record<string, boolean>>({});
  const [feedback, setFeedback] = useState('');
  const [error, setError] = useState('');

  const loadRates = useCallback(async (forceRefresh = false) => {
    setLoading(true);
    setError('');
    try {
      const result = await getCuRates(forceRefresh ? { refresh: true } : undefined);
      setData(result);
    } catch (cause) {
      setError(apiMessage(cause));
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void loadRates(false);
  }, [loadRates, refreshSignal]);

  async function handleReset(specId?: string | null, label?: string) {
    const key = specId || '__all__';
    setBusyAction(`reset:${key}`);
    setError('');
    setFeedback('');
    setConfirmResetAll(false);
    try {
      const updated = await resetCuRates(specId);
      setData(updated);
      setFeedback(specId ? `已将 ${label || specId} 重置为参考费率，后续新结算的会话将重新参与动态计算。` : '已将全部规格重置为参考费率，后续新结算的会话将重新参与动态计算。');
    } catch (cause) {
      setError(apiMessage(cause));
    } finally {
      setBusyAction(null);
    }
  }

  async function handleRecalculate(specId?: string | null, label?: string) {
    const key = specId || '__all__';
    setBusyAction(`recalc:${key}`);
    setError('');
    setFeedback('');
    setConfirmResetAll(false);
    try {
      const updated = await recalculateCuRates(specId, true);
      setData(updated);
      setFeedback(specId ? `已恢复 ${label || specId} 的历史样本重算。` : '已恢复全部规格的历史样本重算。');
    } catch (cause) {
      setError(apiMessage(cause));
    } finally {
      setBusyAction(null);
    }
  }

  function toggleExpanded(specId: string) {
    setExpanded(prev => ({ ...prev, [specId]: !prev[specId] }));
  }

  const specs: DynamicRateSpecItem[] = data?.specs || [];
  const dynamicCount = specs.filter(item => item.rate_source === 'dynamic').length;

  return (
    <Card
      icon={<Gauge size={17} strokeWidth={1.6} aria-hidden />}
      title="各规格动态费率概览"
      aside={
        <div className={styles.dynamicRateHeaderActions}>
          <button
            type="button"
            className="button secondary small"
            disabled={loading || Boolean(busyAction)}
            onClick={() => { setFeedback(''); void loadRates(true); }}
          >
            <RefreshCw size={14} strokeWidth={1.8} className={loading ? styles.spin : undefined} aria-hidden />
            {loading ? '刷新中…' : '刷新'}
          </button>
          {canEdit && data?.has_active_reset && (
            <button
              type="button"
              className="button ghost small"
              disabled={Boolean(busyAction)}
              onClick={() => void handleRecalculate(null)}
            >
              <Undo2 size={14} strokeWidth={1.8} aria-hidden />
              {busyAction === 'recalc:__all__' ? '恢复中…' : '恢复历史计算'}
            </button>
          )}
          {canEdit && dynamicCount > 0 && !confirmResetAll && (
            <button
              type="button"
              className="button ghost small"
              disabled={Boolean(busyAction)}
              onClick={() => setConfirmResetAll(true)}
            >
              <RotateCcw size={14} strokeWidth={1.8} aria-hidden />
              重置全部
            </button>
          )}
          {canEdit && confirmResetAll && (
            <div className={styles.dynamicRateConfirm}>
              <button
                type="button"
                className="button danger small"
                disabled={Boolean(busyAction)}
                onClick={() => void handleReset(null)}
              >
                {busyAction === 'reset:__all__' ? '重置中…' : '确认重置全部'}
              </button>
              <button
                type="button"
                className="button ghost small"
                disabled={Boolean(busyAction)}
                onClick={() => setConfirmResetAll(false)}
              >
                取消
              </button>
            </div>
          )}
        </div>
      }
    >
      <div className={styles.stack}>
        <p className="muted small">
          基于已结算的独占历史会话（优先单次 ≥ {data?.preferred_min_duration_minutes ?? 15} 分钟，不足时回退 ≥ {data?.min_duration_minutes ?? 5} 分钟，并自动排除余额异常波动会话）动态计算：优先取近 {data?.window_days ?? 30} 天内最多 {data?.max_samples ?? 5} 次的中位数；
          超过 {data?.window_days ?? 30} 天未使用的规格沿用更早历史实测并标注日期；无有效历史时退回参考费率。
        </p>

        {feedback && <p className="status" role="status">{feedback}</p>}
        {error && <p className="status error" role="alert">{error}</p>}

        {!data && loading && <p className="muted small">正在加载各规格费率…</p>}

        {data && (
          <div className={styles.cuList}>
            {specs.map(item => {
              const isOpen = Boolean(expanded[item.spec_id]);
              const isDynamic = item.rate_source === 'dynamic';
              const deltaText = formatRateDeltaPct(item.delta_ratio);
              const deltaTone = item.delta_ratio == null ? undefined
                : item.delta_ratio > 0.05 ? 'up' : item.delta_ratio < -0.05 ? 'down' : 'flat';
              const resetBusy = busyAction === `reset:${item.spec_id}`;
              const recalcBusy = busyAction === `recalc:${item.spec_id}`;
              return (
                <div key={item.spec_id} className={styles.dynamicRateRowWrap}>
                  <div className={styles.dynamicRateRow}>
                    <div className={styles.dynamicRateIdentity}>
                      <div className={styles.dynamicRateTitleLine}>
                        <strong>{item.label}</strong>
                        {isDynamic && !item.stale_window && (
                          <span className="pill" data-tone="accent">近期实测 · {item.sample_count} 次</span>
                        )}
                        {isDynamic && item.stale_window && (
                          <span className="pill" data-tone="warn">
                            历史实测{item.latest_local_date ? ` · ${item.latest_local_date}` : ''}（超 {data.window_days} 天）
                          </span>
                        )}
                        {!isDynamic && (
                          <span className="pill">参考费率</span>
                        )}
                        {item.reset_at != null && !isDynamic && (
                          <span className="muted small">已手动重置</span>
                        )}
                      </div>
                      <div className={styles.dynamicRateSub}>
                        <span>
                          参考费率：{item.static_reference_rate_hourly != null ? `${cuNumber(item.static_reference_rate_hourly)} CU/h` : '未知'}
                        </span>
                        {deltaText && (
                          <span className={styles.dynamicRateDelta} data-tone={deltaTone}>
                            较参考 {deltaText}
                          </span>
                        )}
                        {isDynamic && item.latest_local_date && !item.stale_window && (
                          <span>最近样本：{item.latest_local_date}</span>
                        )}
                      </div>
                    </div>

                    <div className={styles.dynamicRateValue}>
                      {item.effective_rate_hourly != null ? (
                        <>
                          <strong>{cuNumber(item.effective_rate_hourly)}</strong>
                          <em>CU/h</em>
                        </>
                      ) : (
                        <span className="muted small">未知</span>
                      )}
                    </div>

                    <div className={styles.dynamicRateActions}>
                      <button
                        type="button"
                        className="button ghost small"
                        disabled={item.sample_count === 0}
                        aria-expanded={isOpen}
                        onClick={() => toggleExpanded(item.spec_id)}
                      >
                        {isOpen ? <ChevronDown size={14} aria-hidden /> : <ChevronRight size={14} aria-hidden />}
                        {item.sample_count > 0 ? `样本明细 (${item.sample_count})` : '暂无样本'}
                      </button>
                      {canEdit && item.sample_count > 0 && (
                        <button
                          type="button"
                          className="button ghost small"
                          disabled={Boolean(busyAction)}
                          title="忽略当前及更早历史，退回参考费率"
                          onClick={() => void handleReset(item.spec_id, item.label)}
                        >
                          <RotateCcw size={13} aria-hidden />
                          {resetBusy ? '重置中…' : '重置'}
                        </button>
                      )}
                      {canEdit && item.reset_at != null && (
                        <button
                          type="button"
                          className="button ghost small"
                          disabled={Boolean(busyAction)}
                          title="清除重置截断，从历史记录重新计算"
                          onClick={() => void handleRecalculate(item.spec_id, item.label)}
                        >
                          <Undo2 size={13} aria-hidden />
                          {recalcBusy ? '恢复中…' : '恢复历史'}
                        </button>
                      )}
                    </div>
                  </div>

                  {isOpen && item.samples.length > 0 && (
                    <div className={styles.dynamicRateSamples}>
                      <div className={styles.dynamicRateSamplesHead}>
                        <span>参与中位数计算的 {item.samples.length} 条独占历史会话</span>
                        <strong>中位数：{cuNumber(item.dynamic_rate_hourly)} CU/h</strong>
                      </div>
                      <div className={styles.dynamicRateSampleTable}>
                        {item.samples.map((sample, idx) => (
                          <div key={`${sample.instance_id || idx}-${sample.ended_at || idx}`} className={styles.dynamicRateSampleRow}>
                            <div className={styles.dynamicRateSampleMeta}>
                              <span>
                                {sample.ended_at != null ? formatDateTime(sample.ended_at * 1000) : (sample.local_date || '—')}
                              </span>
                              <span className="pill">{sessionKindLabel(sample.session_kind)}</span>
                              {sample.account_alias && <span className="muted small">{sample.account_alias}</span>}
                              {!sample.in_window && <span className="muted small">超 {data.window_days} 天</span>}
                            </div>
                            <div className={styles.dynamicRateSampleNums}>
                              <span className="muted small">{sample.duration_minutes.toFixed(1)} 分钟</span>
                              <span className="muted small">{cuNumber(sample.actual_cu)} CU</span>
                              <strong>{cuNumber(sample.rate_hourly)} CU/h</strong>
                            </div>
                          </div>
                        ))}
                      </div>
                    </div>
                  )}
                </div>
              );
            })}
          </div>
        )}
      </div>
    </Card>
  );
}
