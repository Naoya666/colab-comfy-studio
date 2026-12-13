import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { Activity, RefreshCw, Square, Timer, Trash2 } from 'lucide-react';
import {
  acknowledgeInstanceAuthLost,
  apiMessage,
  cancelRecoveryPlan,
  clearGpuInstanceHistory,
  getRecoveryStatus,
  listGpuHistoryInstances,
  setInstanceRetention,
  stopInstance,
  type GpuInstanceSummary,
  type RecoveryPlan,
} from '../lib/gpu-api';
import { InstanceWorkbench } from './InstanceWorkbench';
import { formatInstanceTime as formatTime } from '../lib/instance-time';
import {
  computeRenewalPreview,
  DEFAULT_RENEWAL_MINUTES,
  formatRemainingDuration,
  MAX_RENEWAL_MINUTES,
  RENEWAL_PRESETS,
} from '../lib/instance-renewal';
import { gpuLabel } from '../lib/gpu-label';
import {
  domainBadgeLabel,
  domainBadgeTone,
  formatVmElapsed,
} from '../lib/instance-display';
import {
  instanceFilterToHistoryParams,
  instanceSummaryId,
  isActiveInstanceSummary,
  matchesInstanceHistoryFilter,
  mergeCursorPage,
  overlayLiveSummaries,
  refreshHistoryRows,
  type InstanceCenterFilter,
} from '../lib/history-pagination';
import { useBodyScrollLock } from '../lib/modal-scroll-lock';
import { useSmartPoll } from '../lib/smart-poll';
import { ConfirmDialog } from './Feedback';
import styles from './v020.module.css';

type Filter = InstanceCenterFilter;
type Action = 'retain' | 'stop';
const COLLAPSED_LIMIT = 5;

export interface InstanceCenterProps {
  instances?: GpuInstanceSummary[];
  activeInstancesCount?: number;
  historyRefreshSeq?: number;
  selectedInstanceId?: string;
  onSelectInstanceId?: (id: string) => void;
  recoveryPlans?: RecoveryPlan[];
  active?: boolean;
  compactHeader?: boolean;
  onOpenWorkbench?: (instance: GpuInstanceSummary) => void;
  onOpenNative?: () => void;
  onRefresh?: () => void;
}

let keySequence = 0;
function newIdempotencyKey(prefix: string): string {
  keySequence += 1;
  return `${prefix}-${Date.now().toString(36)}-${keySequence.toString(36)}`;
}

function instanceId(instance: Pick<GpuInstanceSummary, 'id' | 'instance_id'>): string {
  return instance.id || instance.instance_id || '';
}

function normalizedInstance(instance: GpuInstanceSummary): GpuInstanceSummary {
  const id = instanceId(instance);
  return { ...instance, id, instance_id: instance.instance_id || id };
}

function shortId(value?: string | null): string {
  const raw = String(value || '').trim();
  if (!raw) return '—';
  return raw.length > 14 ? `#${raw.slice(0, 8)}` : raw;
}

function label(instance: GpuInstanceSummary): string {
  const id = instanceId(instance);
  return instance.instance_label || (id ? `实例 ${shortId(id)}` : '未命名实例');
}

function stateLabel(value?: string): string {
  return ({
    requested: '请求中', allocating: '分配中', ready: '就绪', busy: '运行中',
    retained_idle: '保留空闲', transferring: '域转移中', releasing: '释放中', deleted: '已删除',
    unknown: '未知', cleanup_pending: '待清理', quarantined: '保护隔离',
  } as Record<string, string>)[String(value || '')] || value || '状态未知';
}

function poolLabel(pool?: string): string {
  return ({
    native: '原生 ComfyUI',
    reverse: '反推运行时',
    cpu_transfer: 'CPU 传输',
    training: '炼丹池',
  } as Record<string, string>)[String(pool || 'native')] || String(pool);
}

function recoveryStateLabel(state?: string): string {
  return ({
    scheduled: '等待重试分配',
    dispatching: '拉起继任实例中',
    cancelling: '等待远端释放确认',
    restoring_env: '后台恢复本地模型',
    recovered: '已恢复',
    exhausted: '已耗尽重试',
    aborted_fatal: '已中止',
    aborted_vps_outage: 'VPS 失联保护放弃',
    cancelled: '已取消',
  } as Record<string, string>)[String(state || '')] || String(state || '恢复中');
}

function recoverySpecLabel(spec?: Record<string, unknown> | null): string {
  if (!spec) return '原规格';
  const acc = typeof spec.accelerator === 'string' ? spec.accelerator : '';
  const shape = typeof spec.shape === 'string' && spec.shape !== 'standard' ? ` ${spec.shape}` : '';
  return acc ? `${acc}${shape}` : '原规格';
}

function isHistory(instance: GpuInstanceSummary): boolean {
  return ['deleted', 'unknown', 'cleanup_pending', 'quarantined'].includes(String(instance.state || '').toLowerCase());
}

function isActive(instance: GpuInstanceSummary): boolean {
  return ['requested', 'allocating', 'preparing', 'ready', 'busy', 'retained_idle', 'transferring', 'releasing'].includes(String(instance.state || '').toLowerCase());
}

function isRetained(instance: GpuInstanceSummary): boolean {
  return instance.state === 'retained_idle' && !instance.runtime_deleted;
}

function remainingCountdownText(deadline: string | number | null | undefined, nowSec: number): string | null {
  if (deadline == null || deadline === '') return null;
  const epoch = typeof deadline === 'number' ? deadline : (Number.isFinite(Number(deadline)) ? Number(deadline) : Date.parse(deadline) / 1000);
  if (!Number.isFinite(epoch)) return null;
  const rem = Math.max(0, Math.ceil(epoch - nowSec));
  if (rem <= 0) return '即将到期';
  const mins = Math.floor(rem / 60);
  const secs = rem % 60;
  return mins > 0 ? `剩余 ${mins} 分 ${secs} 秒` : `剩余 ${secs} 秒`;
}

function errorText(cause: unknown): string {
  return apiMessage(cause);
}

const DOMAIN_TONE_CLASS: Record<ReturnType<typeof domainBadgeTone>, string> = {
  native: styles.domainNative,
  reverse: styles.domainCreation,
  cpu: styles.domainCpu,
  training: styles.domainTraining,
};

export function InstanceCenter({
  instances = [],
  activeInstancesCount,
  historyRefreshSeq = 0,
  selectedInstanceId = '',
  onSelectInstanceId,
  recoveryPlans,
  active = true,
  compactHeader = false,
  onOpenWorkbench,
  onOpenNative,
  onRefresh,
}: InstanceCenterProps) {
  const [filter, setFilter] = useState<Filter>('all');
  const [expanded, setExpanded] = useState(false);
  const [historyItems, setHistoryItems] = useState<GpuInstanceSummary[]>([]);
  const [historyNextCursor, setHistoryNextCursor] = useState<string | null>(null);
  const [historyLoaded, setHistoryLoaded] = useState(false);
  const [historyLoading, setHistoryLoading] = useState(false);
  const [historyLoadingMore, setHistoryLoadingMore] = useState(false);
  const [historyError, setHistoryError] = useState('');
  const historyRequestRef = useRef<AbortController | null>(null);
  const historySeqRef = useRef(0);
  useEffect(() => {
    const updated = refreshHistoryRows(historyItems, instances, instanceSummaryId);
    if (updated !== historyItems) setHistoryItems((prev) => prev === historyItems ? updated : prev);
  }, [historyItems, instances]);
  const [clearingHistory, setClearingHistory] = useState(false);
  const [authLostInstance, setAuthLostInstance] = useState<GpuInstanceSummary | null>(null);
  const [confirmClearHistory, setConfirmClearHistory] = useState(false);
  const [workbench, setWorkbench] = useState<GpuInstanceSummary | null>(null);
  const [confirm, setConfirm] = useState<{ action: Action; instance: GpuInstanceSummary } | null>(null);
  const [retainMinutes, setRetainMinutes] = useState(DEFAULT_RENEWAL_MINUTES);
  const [trainingRetMode, setTrainingRetMode] = useState<'save' | 'retain'>('retain');
  const [extendHardDeadline, setExtendHardDeadline] = useState(false);

  useBodyScrollLock(Boolean(confirm || authLostInstance));
  const [busy, setBusy] = useState<string | null>(null);
  const [status, setStatus] = useState('');
  const [error, setError] = useState('');
  const [localActivePlans, setLocalActivePlans] = useState<RecoveryPlan[]>([]);
  const hasParentRecoveryPlans = recoveryPlans !== undefined;
  const activePlans = hasParentRecoveryPlans ? recoveryPlans : localActivePlans;
  const [clockSec, setClockSec] = useState(() => Math.floor(Date.now() / 1000));
  const keyRef = useRef<Record<string, string>>({});

  async function writeOffAuthLost() {
    if (!authLostInstance) return;
    const id = instanceId(authLostInstance);
    setBusy(`writeoff:${id}`);
    setError('');
    try {
      await acknowledgeInstanceAuthLost(id);
      setAuthLostInstance(null);
      setStatus('实例已本地核销，远端释放未确认。');
      await onRefresh?.();
    } catch (cause) {
      setError(apiMessage(cause));
    } finally {
      setBusy(null);
    }
  }

  const refreshRecovery = useCallback(async (signal?: AbortSignal) => {
    if (hasParentRecoveryPlans) return;
    try {
      const res = await getRecoveryStatus(signal);
      if (!signal?.aborted) setLocalActivePlans(res.active_plans || []);
    } catch {
      // Recovery status is supplemental; do not disrupt the instance list on transient read errors.
    }
  }, [hasParentRecoveryPlans]);

  useSmartPoll(refreshRecovery, {
    enabled: active && !hasParentRecoveryPlans,
    active: active && (localActivePlans.length > 0 || instances.length > 0),
    activeMs: localActivePlans.length > 0 ? 4000 : 15000,
    idleMs: 15000,
  });

  const loadInstanceHistory = useCallback(async (cursor: string | null = null) => {
    const isLoadMore = Boolean(cursor);
    historyRequestRef.current?.abort();
    const controller = new AbortController();
    historyRequestRef.current = controller;
    const seq = ++historySeqRef.current;
    if (isLoadMore) {
      setHistoryLoadingMore(true);
    } else {
      setHistoryLoading(true);
    }
    setHistoryError('');
    try {
      const params = instanceFilterToHistoryParams(filter);
      const page = await listGpuHistoryInstances({ limit: 20, cursor, ...params }, controller.signal);
      if (controller.signal.aborted || seq !== historySeqRef.current) return;
      setHistoryItems((prev) => (
        isLoadMore
          ? mergeCursorPage(prev, page.items, instanceSummaryId)
          : mergeCursorPage([], page.items, instanceSummaryId)
      ));
      setHistoryNextCursor(page.next_cursor);
      setHistoryLoaded(true);
    } catch (cause) {
      if (!controller.signal.aborted && seq === historySeqRef.current) {
        setHistoryError(apiMessage(cause));
      }
    } finally {
      if (!controller.signal.aborted && seq === historySeqRef.current) {
        setHistoryLoading(false);
        setHistoryLoadingMore(false);
      }
    }
  }, [filter]);

  useEffect(() => {
    if (!active) return;
    setHistoryNextCursor(null);
    void loadInstanceHistory(null);
    return () => {
      historyRequestRef.current?.abort();
    };
  }, [active, loadInstanceHistory, historyRefreshSeq]);

  const rows = useMemo(() => {
    const merged = historyLoaded
      ? overlayLiveSummaries(
        historyItems,
        instances,
        instanceSummaryId,
        (item) => matchesInstanceHistoryFilter(item, filter),
        isActiveInstanceSummary,
      )
      : instances;
    const seen = new Set<string>();
    return merged.map(normalizedInstance).filter((item) => {
      const id = instanceId(item);
      if (!id || seen.has(id)) return false;
      seen.add(id);
      return true;
    }).sort((a, b) => (Date.parse(b.created_at || '') || 0) - (Date.parse(a.created_at || '') || 0));
  }, [historyLoaded, historyItems, instances, filter]);

  const activeWorkbenchTarget = useMemo<GpuInstanceSummary | null>(() => {
    const targetId = selectedInstanceId || (workbench ? instanceId(workbench) : '');
    if (!targetId) return null;
    const matched = rows.find((item) => instanceId(item) === targetId)
      || instances.find((item) => instanceId(item) === targetId);
    if (matched) return normalizedInstance(matched);
    if (workbench && instanceId(workbench) === targetId) return normalizedInstance(workbench);
    return { id: targetId, instance_id: targetId };
  }, [selectedInstanceId, workbench, rows, instances]);

  const needsLiveClock = useMemo(
    () => confirm?.action === 'retain'
      || activePlans.some((plan) => Boolean(plan.next_retry_at))
      || rows.some((row) => isActive(row) && (Boolean(row.vm_allocated_at) || Boolean(row.native_bootstrap_failed))),
    [confirm?.action, activePlans, rows],
  );

  useEffect(() => {
    if (!active || !needsLiveClock) return;
    let timer: number | undefined;
    const stop = () => {
      if (timer !== undefined) {
        window.clearInterval(timer);
        timer = undefined;
      }
    };
    const start = () => {
      stop();
      if (typeof document !== 'undefined' && document.hidden) return;
      setClockSec(Math.floor(Date.now() / 1000));
      timer = window.setInterval(() => setClockSec(Math.floor(Date.now() / 1000)), 1000);
    };
    const onVisibilityChange = () => {
      if (document.hidden) stop();
      else start();
    };
    start();
    if (typeof document !== 'undefined') {
      document.addEventListener('visibilitychange', onVisibilityChange);
    }
    return () => {
      stop();
      if (typeof document !== 'undefined') {
        document.removeEventListener('visibilitychange', onVisibilityChange);
      }
    };
  }, [active, needsLiveClock]);

  async function cancelPlan(plan: RecoveryPlan) {
    if (busy) return;
    setBusy(`cancel-plan:${plan.plan_id}`);
    setError('');
    setStatus('正在取消自动恢复计划…');
    try {
      const res = await cancelRecoveryPlan(plan.plan_id, `instance-center-cancel:${plan.plan_id}`);
      setStatus(res.state === 'cancelling' ? '已提交取消，等待在途租约确认释放。' : '已取消自动恢复计划。');
      if (!hasParentRecoveryPlans) {
        await refreshRecovery();
      }
      onRefresh?.();
    } catch (cause) {
      setError(errorText(cause));
    } finally {
      setBusy(null);
    }
  }

  const loadedActiveCount = rows.filter((instance) => isActive(instance) && !isHistory(instance)).length;
  const activeCount = typeof activeInstancesCount === 'number' && filter === 'all'
    ? Math.max(activeInstancesCount, loadedActiveCount)
    : loadedActiveCount;
  const retainedCount = rows.filter(isRetained).length;
  const historyCount = rows.filter(isHistory).length;
  const clearableCount = rows.filter((instance) => instance.state === 'deleted').length;
  const pendingCleanupCount = rows.filter((instance) => isHistory(instance) && instance.state !== 'deleted').length;
  const hasMoreHistory = Boolean(historyNextCursor);
  const hasClearableHistory = clearableCount > 0 || (hasMoreHistory && (filter === 'all' || filter === 'history'));
  const filtered = rows.filter((instance) => {
    if (filter === 'active') return isActive(instance) && !isHistory(instance);
    if (filter === 'retained') return isRetained(instance);
    if (filter === 'history') return isHistory(instance);
    return true;
  });
  const visibleRows = expanded ? filtered : filtered.slice(0, COLLAPSED_LIMIT);

  async function clearHistory() {
    if (clearingHistory || !hasClearableHistory) return;
    setClearingHistory(true);
    setError('');
    setStatus('');
    try {
      const { cleared } = await clearGpuInstanceHistory();
      setConfirmClearHistory(false);
      onRefresh?.();
      void loadInstanceHistory(null);
      setStatus(cleared ? `已清除 ${cleared} 条实例历史。` : '没有可清除的实例历史。');
    } catch (cause) {
      setError(errorText(cause));
    } finally {
      setClearingHistory(false);
    }
  }

  function openRenewalModal(instance: GpuInstanceSummary) {
    setError('');
    setRetainMinutes(
      instance.instance_pool === 'training' && typeof instance.retain_idle_minutes === 'number' && instance.retain_idle_minutes > 0
        ? Math.min(60, Math.max(5, instance.retain_idle_minutes))
        : DEFAULT_RENEWAL_MINUTES,
    );
    setTrainingRetMode(instance.retention_mode === 'save' ? 'save' : 'retain');
    setExtendHardDeadline(false);
    setConfirm({ action: 'retain', instance });
  }

  function keyFor(action: Action, id: string, suffix = '') {
    const operation = suffix ? `${action}:${id}:${suffix}` : `${action}:${id}`;
    return keyRef.current[operation] ||= newIdempotencyKey(`instance-${action}`);
  }

  function clearKey(action: Action, id: string, suffix = '') {
    const operation = suffix ? `${action}:${id}:${suffix}` : `${action}:${id}`;
    delete keyRef.current[operation];
  }

  function updateAfterWrite(_result: GpuInstanceSummary, message: string) {
    setStatus(message);
    setError('');
    onRefresh?.();
    void loadInstanceHistory(null);
  }

  const confirmInstance = useMemo(() => {
    if (!confirm) return null;
    const id = instanceId(confirm.instance);
    return rows.find((item) => instanceId(item) === id) || confirm.instance;
  }, [confirm, rows]);

  const renewalPreview = useMemo(() => {
    if (confirm?.action !== 'retain' || !confirmInstance) return null;
    return computeRenewalPreview({
      idleDeadline: confirmInstance.idle_deadline_at,
      hardDeadline: confirmInstance.hard_deadline_at,
      nowSec: clockSec,
      addMinutes: retainMinutes,
      extendHardDeadline,
    });
  }, [confirm?.action, confirmInstance, clockSec, retainMinutes, extendHardDeadline]);

  async function submitAction() {
    if (!confirm || !confirmInstance || busy) return;
    const { action } = confirm;
    const instance = confirmInstance;
    const id = instanceId(instance);
    if (!id) return;
    setBusy(`${action}:${id}`); setError(''); setStatus('正在等待服务端确认…');
    try {
      if (action === 'retain') {
        const isTrainingPool = instance.instance_pool === 'training';
        const effectiveRetMode: 'save' | 'retain' = isTrainingPool ? trainingRetMode : 'retain';
        const minutes = effectiveRetMode === 'save' ? 0 : Math.floor(retainMinutes);
        if (effectiveRetMode === 'retain' && (!Number.isFinite(minutes) || minutes < 1 || minutes > MAX_RENEWAL_MINUTES)) {
          setError(`请输入 1 ~ ${MAX_RENEWAL_MINUTES} 之间的续期分钟数。`);
          setBusy(null);
          return;
        }
        const shouldExtendHard = Boolean(
          (isTrainingPool && extendHardDeadline)
          || (renewalPreview?.exceedsHardDeadline && extendHardDeadline),
        );
        const version = typeof instance.version === 'number' && Number.isFinite(instance.version) ? instance.version : 0;
        const keySuffix = `${version}:${effectiveRetMode}:${minutes}:${shouldExtendHard ? 1 : 0}`;
        const result = await setInstanceRetention(id, {
          retention_mode: effectiveRetMode,
          idle_minutes: minutes,
          ...(isTrainingPool && instance.state !== 'retained_idle'
            ? { extend_mode: 'reset' as const }
            : { extend_mode: 'extend' as const }),
          extend_hard_deadline: shouldExtendHard,
          expected_version: version,
        }, keyFor(action, id, keySuffix)) as unknown as GpuInstanceSummary;
        clearKey(action, id, keySuffix);
        updateAfterWrite(
          result,
          effectiveRetMode === 'save'
            ? (shouldExtendHard ? '已改为完成后立即释放，并顺延会话硬上限。' : '已改为完成后立即释放。')
            : shouldExtendHard
              ? `已确认续期 ${minutes} 分钟，并同步顺延会话上限。`
              : `已确认续期 ${minutes} 分钟。`,
        );
      } else {
        const result = await stopInstance(id, keyFor(action, id)) as unknown as GpuInstanceSummary;
        clearKey(action, id);
        updateAfterWrite(result, '已确认停止请求；实例仍需等待远端释放完成。');
      }
      setConfirm(null);
    } catch (cause) {
      setError(errorText(cause)); setStatus('操作未确认；再次重试会复用同一幂等键。');
    } finally { setBusy(null); }
  }

  function chooseWorkbench(instance: GpuInstanceSummary) {
    const normalized = normalizedInstance(instance);
    onOpenWorkbench?.(normalized);
    onSelectInstanceId?.(instanceId(normalized));
    setWorkbench(normalized);
  }

  return <section className={styles.center} aria-label="实例中心">
    {activeWorkbenchTarget ? (
      <InstanceWorkbench
        instance={activeWorkbenchTarget}
        onBack={() => {
          setWorkbench(null);
          onSelectInstanceId?.('');
        }}
        onOpenNative={onOpenNative}
        onRetain={(inst) => openRenewalModal(inst)}
        onStop={(inst) => { setError(''); setConfirm({ action: 'stop', instance: inst }); }}
        onRefresh={() => { onRefresh?.(); void refreshRecovery(); void loadInstanceHistory(null); }}
      />
    ) : <>
    <div className={styles.sectionHeader}>
      <div>
        {!compactHeader && <p className={styles.eyebrow}>资源管理</p>}
        <h2>实例中心</h2>
        <p className={styles.muted}>
          {compactHeader
            ? '管理在线与历史实例，支持续租、释放与运维诊断。'
            : '查看真实实例角色与状态，支持续租、停止与在线运维诊断。'}
        </p>
      </div>
      <button type="button" className={styles.iconButton} aria-label="刷新实例" disabled={historyLoading} onClick={() => { onRefresh?.(); void refreshRecovery(); void loadInstanceHistory(null); }}><RefreshCw size={18} aria-hidden /></button>
    </div>
    {status && <p className={styles.status} role="status">{status}</p>}
    {error && <p className={styles.error} role="alert">{error}</p>}
    {historyError && historyError !== error && <p className={styles.error} role="alert">{historyError}</p>}
    {activePlans.length > 0 && (
      <div className={styles.recoveryPlanStack} aria-label="自动恢复中的计划">
        {activePlans.map((plan) => {
          const countdown = plan.next_retry_at ? Math.max(0, Math.ceil(plan.next_retry_at - clockSec)) : 0;
          const displayRound = plan.state === 'restoring_env'
            ? Math.max(1, plan.rounds_used)
            : Math.min(plan.rounds_used + 1, plan.max_rounds);
          return (
            <article className={styles.recoveryPlanCard} key={plan.plan_id}>
              <div className={styles.cardTop}>
                <div className={styles.minWidth}>
                  <h3>
                    自动恢复 · {poolLabel(plan.pool)}（第 {displayRound}/{plan.max_rounds} 轮）
                  </h3>
                  <p className={styles.muted}>
                    {plan.account_alias_snapshot || (plan.account_id ? `账号 ${shortId(plan.account_id)}` : '原账号')} · {recoverySpecLabel(plan.requested_spec)}
                    {plan.source_instance_id ? ` · 接替 ${shortId(plan.source_instance_id)}` : ''}
                    {plan.state === 'scheduled' && countdown > 0 ? ` · ${countdown}s 后重试` : ''}
                  </p>
                </div>
                <span className={`${styles.badge} ${styles.recoveryBadge}`}>{recoveryStateLabel(plan.state)}</span>
              </div>
              {plan.model_restore && plan.state === 'restoring_env' && (
                <p className={styles.muted}>
                  后台恢复本地模型：{plan.model_restore.completed} / {plan.model_restore.total}
                  {plan.model_restore.skipped > 0 ? `（跳过 ${plan.model_restore.skipped}）` : ''}
                </p>
              )}
              {plan.last_error_message && <p className={styles.muted}>{plan.last_error_message}</p>}
              {plan.state !== 'cancelling' && (
                <div className={styles.cardActions}>
                  <button
                    type="button"
                    className={styles.buttonDanger}
                    disabled={busy === `cancel-plan:${plan.plan_id}`}
                    onClick={() => void cancelPlan(plan)}
                  >
                    {busy === `cancel-plan:${plan.plan_id}` ? '正在取消…' : '取消自动恢复'}
                  </button>
                </div>
              )}
            </article>
          );
        })}
      </div>
    )}
    <div className={styles.toolbar}>
      <div className={styles.filterGroup} role="group" aria-label="实例筛选">
        {([
          ['all', '全部', rows.length],
          ['active', '活动', activeCount],
          ['retained', '保留', retainedCount],
          ['history', '历史', historyCount],
        ] as const).map(([value, text, count]) => (
          <button
            key={value}
            type="button"
            className={styles.filterButton}
            aria-pressed={filter === value}
            onClick={() => { setFilter(value); setExpanded(false); }}
          >
            <span>{text}</span>
            <span className={styles.filterCount}>{count}</span>
          </button>
        ))}
      </div>
      <button type="button" className={styles.buttonSecondary} disabled={!hasClearableHistory || clearingHistory} onClick={() => setConfirmClearHistory(true)}>
        <Trash2 size={15} aria-hidden />{clearingHistory ? '正在清除…' : '清除全部已释放实例历史'}
      </button>
    </div>
    {filter === 'history' && !hasClearableHistory && pendingCleanupCount > 0 && (
      <p className={styles.muted}>有 {pendingCleanupCount} 条实例处于待清理或异常状态，确认远端释放后才可清除。</p>
    )}
    {!filtered.length ? <div className={styles.empty}><strong>{rows.length ? '当前筛选没有实例' : '还没有实例'}</strong><span>{rows.length ? '切换筛选查看其他状态。' : '提交任务后，服务端分配的实例会显示在这里。'}</span></div> : <div className={styles.instanceMeta} id="instance-center-list">
      {visibleRows.map((instance) => {
        const id = instanceId(instance);
        const isQuarantined = instance.state === 'quarantined';
        const canMutate = !isHistory(instance) && instance.state !== 'releasing';
        const authLost = isQuarantined && instance.quarantine_reason === 'credential_revoked';
        const canStop = !authLost && (canMutate || isQuarantined);
        const canRetain = canMutate && instance.instance_pool !== 'cpu_transfer' && !instance.native_bootstrap_failed;
        const state = instance.remote_delete_source === 'provider_runtime_missing' ? '已回收' : stateLabel(instance.state);
        const domainText = domainBadgeLabel(instance);
        const domainToneClass = DOMAIN_TONE_CLASS[domainBadgeTone(instance)];
        const nativeFailedStandby = Boolean(instance.native_bootstrap_failed && instance.state === 'retained_idle');
        const standbyRemain = nativeFailedStandby ? remainingCountdownText(instance.idle_deadline_at, clockSec) : null;
        return <article className={styles.instanceCard} id={`instance-card-${id}`} key={id}>
          <div className={styles.cardTop}>
            <div className={styles.minWidth}>
              <h3 title={id}>{label(instance)}</h3>
              <p className={styles.muted}>
                {instance.account_alias_snapshot || (instance.account_id ? `账号 ${shortId(instance.account_id)}` : '账号未确认')} · {instance.provider || '运行时未确认'}
                {instance.parent_instance_id ? ` · 接替 ${shortId(instance.parent_instance_id)}` : ''}
                {instance.replaced_by_instance_id ? ` · 已由 ${shortId(instance.replaced_by_instance_id)} 接替` : ''}
              </p>
            </div>
            <div className={styles.badgeGroup}>
              <span className={`${styles.badge} ${styles.domainBadge} ${domainToneClass}`} data-domain-badge={instance.instance_pool || 'native'}>
                {domainText}
              </span>
              {instance.recovery_source === 'auto_recovery' && (
                <span className={`${styles.badge} ${styles.recoveryBadge}`} title={`恢复组 ${instance.recovery_group_id || ''}`}>
                  自动恢复 #{instance.recovery_generation ?? 1}
                </span>
              )}
              <span className={`${styles.badge} ${instance.state === 'ready' || instance.state === 'busy' || instance.state === 'retained_idle' ? styles.good : isQuarantined ? styles.bad : ''}`}>{state}</span>
            </div>
          </div>

          {nativeFailedStandby && (
            <div className={styles.standbyAlert} role="status" aria-label="原生启动失败待命提示">
              <strong>原生 ComfyUI 启动失败，GPU 正在干净待命{standbyRemain ? `（${standbyRemain}）` : '（10 分钟）'}</strong>
              <span>{instance.native_bootstrap_error || '已清理失败残留，未销毁物理 GPU。可直接前往原生页修改参数原地重试，或手动停止释放。'}</span>
              <div className={styles.cardActions}>
                {onOpenNative && <button type="button" className={styles.buttonSecondary} onClick={onOpenNative}>前往原生页重试</button>}
              </div>
            </div>
          )}

          {authLost && <div className={styles.quarantineAlert} role="alert">
            <strong>账号凭证已失效 · 无法确认远端释放</strong>
            <span>重新授权原账号后会自动重检清理。也可确认放弃并在本地核销。</span>
            <div className={styles.cardActions}>
              <a className={styles.buttonSecondary} href="#/settings/accounts">前往重授权</a>
              <button type="button" className={styles.buttonDanger} disabled={Boolean(busy)} onClick={() => { setError(''); setAuthLostInstance(instance); }}>确认放弃并本地核销</button>
            </div>
          </div>}
          {isQuarantined && !authLost && (
            <div className={styles.quarantineAlert} role="alert" aria-label="数据保护隔离告警">
              <strong>保护性隔离告警：{instance.quarantine_reason === 'aborted_unsynced' ? '检测到原生 ComfyUI 存在未上传的 Drive 缓存' : '运行时状态未确认'}</strong>
              <span>为避免未同步数据丢失，系统已中止清理且未自动销毁此 GPU（仍在产生 CU 计费）。请确认数据安全后，点击下方「停止」按钮手动释放实例。</span>
            </div>
          )}

          <div className={styles.detailGrid}>
            <div className={styles.metaCell}><span>实例角色</span><b>{domainText}</b></div>
            <div className={styles.metaCell}><span>GPU</span><b>{gpuLabel(instance)}</b></div>
            <div className={styles.metaCell}><span>物理卡已运行</span><b>{formatVmElapsed(instance.vm_allocated_at, clockSec)}</b></div>
            <div className={styles.metaCell}><span>实例 ID</span><b title={id}>{shortId(id)}</b></div>
            <div className={styles.metaCell}><span>当前任务</span><b title={instance.current_job_id || ''}>{instance.current_job_id ? shortId(instance.current_job_id) : '空闲'}</b></div>
            <div className={styles.metaCell}><span>空闲回收</span><b>{formatTime(instance.idle_deadline_at)}</b></div>
          </div>
          <div className={styles.cardActions}>
            <button type="button" className={styles.buttonSecondary} onClick={() => chooseWorkbench(instance)}>
              <Activity size={15} aria-hidden />{canMutate ? '运维台' : '历史诊断'}
            </button>
            {canMutate && <button type="button" className={styles.buttonSecondary} disabled={!canRetain || busy === `retain:${id}`} title="延长空闲回收时间" onClick={() => openRenewalModal(instance)}><Timer size={15} aria-hidden />续期</button>}
            {canStop && <button type="button" className={styles.buttonDanger} disabled={busy === `stop:${id}`} onClick={() => setConfirm({ action: 'stop', instance })}><Square size={14} aria-hidden />{isQuarantined ? '强制停止' : '停止'}</button>}
          </div>
        </article>;
      })}
    </div>}
    {filtered.length > COLLAPSED_LIMIT && <button type="button" className={styles.buttonSecondary} aria-controls="instance-center-list"
      aria-expanded={expanded} onClick={() => setExpanded((current) => !current)}>
      {expanded ? '收起，仅显示最新 5 条' : `展开其余 ${filtered.length - COLLAPSED_LIMIT} 条`}
    </button>}
    {hasMoreHistory && (expanded || filtered.length <= COLLAPSED_LIMIT) && (
      <button
        type="button"
        className={styles.buttonSecondary}
        disabled={historyLoadingMore}
        onClick={() => {
          setExpanded(true);
          if (historyNextCursor) void loadInstanceHistory(historyNextCursor);
        }}
      >
        {historyLoadingMore ? '正在加载更多历史实例…' : '加载更多历史实例'}
      </button>
    )}
    </>}

    {authLostInstance && <div className={styles.sheetBackdrop} role="presentation">
      <div className={styles.sheet} role="dialog" aria-modal="true" aria-labelledby="auth-lost-writeoff-title">
        <h3 id="auth-lost-writeoff-title">确认本地核销「{label(authLostInstance)}」？</h3>
        <p className={styles.muted}>核销后控制面将停止跟踪此远端实例，Colab 实例可能仍在运行并计费。</p>
        {error && <p className={styles.error} role="alert">{error}</p>}
        <div className={styles.sheetActions}>
          <button type="button" className={styles.buttonSecondary} disabled={Boolean(busy)} onClick={() => setAuthLostInstance(null)}>取消</button>
          <button type="button" className={styles.buttonDanger} disabled={Boolean(busy)} onClick={() => void writeOffAuthLost()}>确认核销</button>
        </div>
      </div>
    </div>}
    {confirm && confirmInstance && <div className={styles.sheetBackdrop} role="presentation" onClick={() => { if (!busy) setConfirm(null); }}>
      <div className={styles.sheet} role="dialog" aria-modal="true" aria-labelledby="instance-confirm-title" onClick={(event) => event.stopPropagation()}>
        <h3 id="instance-confirm-title">
          {confirm.action === 'stop'
            ? (confirmInstance.state === 'quarantined' ? '确认强制停止隔离实例？' : '确认停止实例？')
            : `续期实例 · ${label(confirmInstance)}`}
        </h3>
        {confirm.action === 'stop' ? (
          <p className={styles.muted}>
            {confirmInstance.state === 'transferring'
              ? '实例正在执行域转移，确认停止将安全中止转移并释放实例。'
              : confirmInstance.state === 'quarantined'
                ? '该实例处于数据保护隔离态，请确认已处理未同步缓存；强制停止将直接销毁远端 Colab GPU。'
                : '服务端会将实例标记为释放中；远端删除完成前不会显示为已删除。'}
          </p>
        ) : (
          <>
            <p className={styles.muted}>
              {domainBadgeLabel(confirmInstance)} · {gpuLabel(confirmInstance)}
              {confirmInstance.vm_allocated_at ? ` · 物理卡已运行 ${formatVmElapsed(confirmInstance.vm_allocated_at, clockSec)}` : ''}
            </p>
            {renewalPreview && (
              <div className={styles.renewalSummaryGrid}>
                <div className={styles.renewalSummaryCell}>
                  <span>当前空闲回收</span>
                  <b>{formatTime(renewalPreview.currentIdleEpoch)}</b>
                  <small>{formatRemainingDuration(renewalPreview.currentIdleEpoch, clockSec)}</small>
                </div>
                {renewalPreview.currentHardEpoch != null ? (
                  <div className={styles.renewalSummaryCell}>
                    <span>会话硬上限</span>
                    <b>{formatTime(renewalPreview.currentHardEpoch)}</b>
                    <small>{formatRemainingDuration(renewalPreview.currentHardEpoch, clockSec)}</small>
                  </div>
                ) : (
                  <div className={styles.renewalSummaryCell}>
                    <span>会话硬上限</span>
                    <b>无固定上限</b>
                    <small>单次任务超时独立计算</small>
                  </div>
                )}
              </div>
            )}
            {confirmInstance.instance_pool === 'training' && (
              <div className={styles.renewalPresetRow} role="group" aria-label="炼丹完成后策略">
                <button
                  type="button"
                  className={styles.renewalPresetBtn}
                  data-selected={trainingRetMode === 'save' ? 'true' : 'false'}
                  onClick={() => { setTrainingRetMode('save'); setError(''); }}
                >
                  完成后立即释放
                </button>
                <button
                  type="button"
                  className={styles.renewalPresetBtn}
                  data-selected={trainingRetMode === 'retain' ? 'true' : 'false'}
                  onClick={() => { setTrainingRetMode('retain'); setError(''); }}
                >
                  完成后保留 / 空闲续期
                </button>
              </div>
            )}
            {(confirmInstance.instance_pool !== 'training' || trainingRetMode === 'retain') && (
              <>
                <div className={styles.renewalPresetRow} role="group" aria-label="快捷续期时长">
                  {RENEWAL_PRESETS.map((preset) => (
                    <button
                      key={preset.minutes}
                      type="button"
                      className={styles.renewalPresetBtn}
                      data-selected={retainMinutes === preset.minutes ? 'true' : 'false'}
                      onClick={() => { setRetainMinutes(preset.minutes); setError(''); }}
                    >
                      {preset.label}
                    </button>
                  ))}
                </div>
                <label className={styles.field}>
                  <span>自定义续期时长（分钟，在当前空闲回收时间基础上延长）</span>
                  <input
                    type="number"
                    min={1}
                    max={MAX_RENEWAL_MINUTES}
                    step={1}
                    value={retainMinutes}
                    onChange={(event) => { setRetainMinutes(Number(event.target.value) || 0); setError(''); }}
                  />
                </label>
              </>
            )}
            {confirmInstance.instance_pool === 'training' && !renewalPreview?.exceedsHardDeadline && (
              <div className={styles.renewalHardBox} role="status">
                <label className={styles.renewalCheckbox}>
                  <input
                    type="checkbox"
                    checked={extendHardDeadline}
                    onChange={(event) => { setExtendHardDeadline(event.target.checked); setError(''); }}
                  />
                  <span>同时顺延炼丹会话硬上限（并同步延展提前早停触发线）</span>
                </label>
              </div>
            )}
            {renewalPreview?.exceedsHardDeadline && (
              <div className={styles.renewalHardBox} role="status">
                <span>
                  {renewalPreview.hasNoEffect && !extendHardDeadline
                    ? `当前已触及会话硬上限（${formatTime(renewalPreview.currentHardEpoch)}），勾选下方选项顺延上限后方可继续续期。`
                    : `本次续期目标（${formatTime(renewalPreview.rawTargetEpoch)}）将超过当前会话硬上限（${formatTime(renewalPreview.currentHardEpoch)}）。如不顺延，系统仍会在硬上限时间自动回收。`}
                </span>
                <label className={styles.renewalCheckbox}>
                  <input
                    type="checkbox"
                    checked={extendHardDeadline}
                    onChange={(event) => { setExtendHardDeadline(event.target.checked); setError(''); }}
                  />
                  <span>同时顺延会话硬上限至 {formatTime(renewalPreview.rawTargetEpoch)}</span>
                </label>
              </div>
            )}
            {renewalPreview?.valid && (
              <div className={styles.renewalPreviewBox} role="status">
                <strong>续期后预计回收：{formatTime(renewalPreview.effectiveIdleEpoch)}</strong>
                <span className={styles.muted}>
                  {renewalPreview.hardExtendedByMinutes > 0
                    ? `会话硬上限将同步顺延约 ${renewalPreview.hardExtendedByMinutes} 分钟至 ${formatTime(renewalPreview.effectiveHardEpoch)}。`
                    : renewalPreview.willClampToHard
                      ? `受限于当前会话硬上限，实际仅可延长至 ${formatTime(renewalPreview.effectiveIdleEpoch)}。`
                      : '续期不重置 Colab 上游物理运行时总时长，且仍受账号 CU 预算保护约束。'}
                </span>
              </div>
            )}
          </>
        )}
        {error && <p className={styles.error} role="alert">{error}</p>}
        <div className={styles.sheetActions}>
          <button type="button" className={styles.buttonSecondary} onClick={() => { if (!busy) setConfirm(null); }}>取消</button>
          <button
            type="button"
            className={confirm.action === 'stop' ? styles.buttonDanger : styles.button}
            disabled={
              Boolean(busy)
              || (confirm.action === 'retain'
                && confirmInstance.instance_pool !== 'training'
                && (!renewalPreview?.valid || renewalPreview.hasNoEffect))
            }
            onClick={() => void submitAction()}
          >
            {busy ? '提交中…' : confirm.action === 'stop' ? '确认停止' : '确认续期'}
          </button>
        </div>
      </div>
    </div>}
    <ConfirmDialog
      open={confirmClearHistory}
      title="清除已释放实例历史？"
      description="将隐藏全部已释放的实例记录，包含尚未加载的记录，不受当前筛选限制。关联任务和 CU 用量仍可查询。"
      confirmLabel="确认清除"
      danger
      busy={clearingHistory}
      onCancel={() => setConfirmClearHistory(false)}
      onConfirm={() => void clearHistory()}
    />
  </section>;
}
