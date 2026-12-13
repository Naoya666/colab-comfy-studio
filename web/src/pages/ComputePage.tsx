import { useCallback, useEffect, useMemo, useRef, useState, type ReactNode } from 'react';
import {
  Activity,
  BarChart3,
  HardDrive,
  Info,
  RefreshCw,
  Search,
  Server,
  Shield,
  Square,
  X,
  Zap,
} from 'lucide-react';
import {
  apiMessage,
  getGpuUsage,
  queryCcuBalance,
  type CcuAnomaly,
  type ComputeSpec,
  type GpuInstanceSummary,
  type GpuSettings,
  type GpuUsage,
  type GpuUsageOverview,
  type RecoveryPlan,
} from '../lib/gpu-api';
import type { ComputeSubTab } from '../lib/route-state';
import { CuDynamicRatesCard } from '../components/CuDynamicRatesCard';
import { CuGuardSettings } from '../components/CuGuardSettings';
import { CuSessionDetails } from '../components/CuSessionDetails';
import { ComputeSpecs } from '../components/ComputeSpecs';
import { InstanceCenter } from '../components/InstanceCenter';
import { RuntimeTelemetryCard } from '../components/RuntimeTelemetryCard';
import { Card, Segmented } from '../components/ui';
import styles from '../gpu.module.css';
import { cuNumber, formatDateTime, shown } from '../lib/ui-helpers';

const ACTIVE_INSTANCE_STATES = new Set([
  'requested',
  'allocating',
  'preparing',
  'ready',
  'busy',
  'retained_idle',
  'transferring',
  'releasing',
]);

function CcuAccountBalanceList({ usage, error }: { usage: GpuUsageOverview | null; error: string }) {
  const colabAccounts = (usage?.accounts || []).filter(snapshot => snapshot.colab_connected !== false
    || snapshot.colab_auth_state === 'reauth_required' || snapshot.colab_auth_state === 'client_misconfigured');
  const failedCount = colabAccounts.filter(snapshot => snapshot.error === 'sample_failed').length;

  return (
    <div className={styles.cuBalanceBlock}>
      {error && <p className="status error" role="alert">{error}</p>}
      {usage && (
        <>
          <div className={styles.cuBalanceHead}>
            <span className={styles.cuBalanceTitle}>Colab 账号余额</span>
            <div className={styles.cuBalanceBadges}>
              <span className="pill">{colabAccounts.filter(snapshot => snapshot.colab_connected !== false).length} 个已授权</span>
              {failedCount > 0 && <span className="pill danger">{failedCount} 个查询失败</span>}
            </div>
          </div>

          {!colabAccounts.length ? (
            <p className="muted small">暂无已授权 Colab 的账号。可在「设置」中完成 Colab 授权后查询余额。</p>
          ) : (
            <div className={styles.cuBalanceList} role="status">
              {colabAccounts.map(snapshot => {
                const authLabel = snapshot.colab_auth_state === 'client_misconfigured' ? 'OAuth 配置异常 · 暂停更新'
                  : snapshot.colab_auth_state === 'reauth_required' ? '授权已失效 · 暂停更新' : null;
                const tone = authLabel || snapshot.error ? 'error' : snapshot.below_floor ? 'warn' : snapshot.balance != null ? 'ok' : 'idle';
                return (
                  <div key={snapshot.account_id} className={styles.cuBalanceRow}>
                    <div className={styles.cuBalanceIdentity}>
                      <div className={styles.cuBalanceNameRow}>
                        <span className={styles.cuBalanceDot} data-tone={tone} aria-hidden />
                        <strong>{snapshot.alias || snapshot.account_id}</strong>
                        {snapshot.below_floor && <span className="pill danger">触及底线</span>}
                        {(authLabel || snapshot.error) && <span className="pill danger">{authLabel || '最近查询失败'}</span>}
                      </div>
                      <span className={styles.cuBalanceSub}>
                        今日扣费 {cuNumber(snapshot.today_actual_cu)} CU
                        {snapshot.sampled_at != null ? ` · 更新于 ${formatDateTime(snapshot.sampled_at * 1000)}` : ' · 尚未查询'}
                      </span>
                    </div>
                    <div className={styles.cuBalanceRight}>
                      <div className={styles.cuBalanceAmount} data-empty={snapshot.balance == null}>
                        {snapshot.balance == null ? (
                          <span className="muted small">{snapshot.error ? '读取失败' : '未查询'}</span>
                        ) : (
                          <><strong>{cuNumber(snapshot.balance)}</strong><em>CU</em></>
                        )}
                      </div>
                    </div>
                  </div>
                );
              })}
            </div>
          )}
        </>
      )}
    </div>
  );
}

function anomalyHeadline(items: CcuAnomaly[]): string {
  if (items.some(item => item.kind === 'historical_orphan' || (item.historical_orphan_count ?? 0) > 0)) {
    return '检测到未纳管 Colab 运行时（含项目历史残留孤儿）';
  }
  if (items.every(item => item.kind === 'external_parallel')) {
    return '检测到项目外并行的 Colab 运行时';
  }
  return '检测到未纳管 / 空转 Colab 运行时';
}

function shortEndpoint(endpoint?: string | null): string {
  const raw = String(endpoint || '').trim();
  if (!raw) return '';
  return raw.length > 6 ? `…${raw.slice(-6)}` : raw;
}

export function ComputePage({
  settings,
  usage,
  canEditGuard,
  subTab = 'instances',
  onSubTabChange,
  onRefreshUsage,
  instances = [],
  activeInstancesCount,
  nativeReady = false,
  historyRefreshSeq = 0,
  selectedInstanceId = '',
  onSelectInstanceId,
  recoveryPlans,
  onStop,
  onCheck,
  onClearSpecs,
  onOpenWorkbench,
  onOpenNative,
  onRefreshInstances,
  loadingStop,
  loadingCheck,
  specs = [],
  specsNote = '',
  error = '',
  activeJobsCount = 0,
  tasksSlot,
}: {
  settings: GpuSettings | null;
  usage: GpuUsageOverview | null;
  canEditGuard: boolean;
  subTab?: ComputeSubTab;
  onSubTabChange?: (next: ComputeSubTab) => void;
  onRefreshUsage: () => Promise<void>;
  instances?: GpuInstanceSummary[];
  activeInstancesCount?: number;
  nativeReady?: boolean;
  historyRefreshSeq?: number;
  selectedInstanceId?: string;
  onSelectInstanceId?: (id: string) => void;
  recoveryPlans?: RecoveryPlan[];
  onStop?: () => void;
  onCheck?: () => void;
  onClearSpecs?: () => void;
  onOpenWorkbench?: (instance: GpuInstanceSummary) => void;
  onOpenNative?: () => void;
  onRefreshInstances?: () => void;
  loadingStop?: boolean;
  loadingCheck?: boolean;
  specs?: ComputeSpec[];
  specsNote?: string;
  error?: string;
  activeJobsCount?: number;
  tasksSlot?: ReactNode;
}) {
  const [localSubTab, setLocalSubTab] = useState<ComputeSubTab>(subTab);
  const activeSubTab = onSubTabChange ? subTab : localSubTab;
  const [visitedTabs, setVisitedTabs] = useState<Set<ComputeSubTab>>(() => new Set([activeSubTab]));
  const [queryingBalance, setQueryingBalance] = useState(false);
  const [balanceError, setBalanceError] = useState('');
  const [billingUsage, setBillingUsage] = useState<GpuUsage | null>(null);
  const billingSeqRef = useRef(0);

  const loadBillingUsage = useCallback(async (signal?: AbortSignal) => {
    const seq = ++billingSeqRef.current;
    try {
      const fullUsage = await getGpuUsage(signal);
      if (!signal?.aborted && seq === billingSeqRef.current) {
        setBillingUsage(fullUsage);
      }
    } catch {
      /* retain previous billing ledger snapshot on transient read failure */
    }
  }, []);

  const billingSyncKey = `${usage?.today_actual_cu ?? ''}:${usage?.active_runtimes ?? ''}:${usage?.ccu?.sampled_at ?? ''}:${usage?.local_date ?? ''}`;

  useEffect(() => {
    if (activeSubTab !== 'billing') return;
    const controller = new AbortController();
    void loadBillingUsage(controller.signal);
    return () => controller.abort();
  }, [activeSubTab, billingSyncKey, loadBillingUsage]);

  const effectiveBillingUsage = useMemo<GpuUsage | null>(() => {
    if (!billingUsage) return null;
    return {
      ...billingUsage,
      ...(usage?.today_actual_cu !== undefined ? { today_actual_cu: usage.today_actual_cu } : {}),
      ...(usage?.active_runtimes !== undefined ? { active_runtimes: usage.active_runtimes } : {}),
      ...(usage?.guard ? { guard: usage.guard } : {}),
      ...(usage?.ccu ? { ccu: usage.ccu } : {}),
    };
  }, [billingUsage, usage]);

  useEffect(() => {
    setVisitedTabs((prev) => (prev.has(activeSubTab) ? prev : new Set(prev).add(activeSubTab)));
  }, [activeSubTab]);

  function selectSubTab(next: ComputeSubTab) {
    if (next === activeSubTab) return;
    if (onSubTabChange) {
      onSubTabChange(next);
    } else {
      setLocalSubTab(next);
    }
  }

  const realEnabled = Boolean(settings?.real_enabled) && settings?.offline_mode !== true;
  const actual = usage?.today_actual_cu;
  const limit = usage?.guard?.daily_limit_cu;
  const dailyPct = limit != null && actual != null
    ? (limit === 0 ? '已达上限' : `${Math.round((actual / limit) * 100)}%`)
    : '不限';
  const dailyRatio = limit != null && actual != null
    ? (limit === 0 ? 100 : Math.max(0, Math.min(100, (actual / limit) * 100)))
    : null;

  const loadedActiveInstanceCount = useMemo(
    () => instances.filter((item) => !item.runtime_deleted && ACTIVE_INSTANCE_STATES.has(String(item.state || '').toLowerCase())).length,
    [instances],
  );
  const activeInstanceCount = typeof activeInstancesCount === 'number'
    ? activeInstancesCount
    : loadedActiveInstanceCount;
  const onlineCount = Math.max(Number(usage?.active_runtimes ?? 0), activeInstanceCount);
  const usableBalance = usage?.ccu?.usable_balance ?? usage?.ccu?.total_balance;

  const guard = usage?.guard;
  const hasHardTrip = Boolean(guard?.hard_tripped_accounts && guard.hard_tripped_accounts.length > 0);
  const hasSoftTrip = Boolean(guard?.soft_tripped);
  const hasGuardAlert = hasHardTrip || hasSoftTrip;
  const unresolved = (usage?.ccu?.anomalies || []).filter((item) => !item.resolved_at);

  const failedBalanceCount = (usage?.accounts || []).filter(
    (snapshot) => snapshot.colab_connected !== false && snapshot.error === 'sample_failed',
  ).length;
  const hasSpecsOutput = Boolean(specsNote || specs.length > 0);

  async function handleQueryBalance() {
    setQueryingBalance(true);
    setBalanceError('');
    try {
      await queryCcuBalance();
      await onRefreshUsage();
      if (activeSubTab === 'billing') {
        await loadBillingUsage();
      }
    } catch (e) {
      setBalanceError(apiMessage(e));
    } finally {
      setQueryingBalance(false);
    }
  }

  function handleCheckGpu() {
    if (activeSubTab !== 'instances') {
      selectSubTab('instances');
    }
    onCheck?.();
  }

  return (
    <div className={`${styles.stack} ${styles.computePage}`}>
      <div className={styles.computeHeader}>
        <div className={styles.computeTitleRow}>
          <h2><Activity size={20} strokeWidth={1.6} aria-hidden />监控</h2>
          <span className={`pill ${realEnabled ? 'solid' : ''}`}>{realEnabled ? '真实 GPU' : '模拟模式'}</span>
        </div>
        <div className={styles.computeQuickActions}>
          <button
            className="button secondary small"
            disabled={loadingCheck}
            type="button"
            onClick={handleCheckGpu}
          >
            <Search size={14} strokeWidth={1.8} aria-hidden />
            {loadingCheck ? '检查中…' : '检查可用 GPU'}
          </button>
          <button
            className={`button small ${onlineCount > 0 ? 'danger' : 'secondary'}`}
            disabled={loadingStop}
            type="button"
            onClick={onStop}
          >
            <Square size={13} strokeWidth={1.8} aria-hidden />
            {loadingStop ? '停止中…' : '停止全部任务'}
          </button>
        </div>
      </div>

      <section className={styles.computeKpiStrip} aria-label="监控核心摘要">
        <div className={styles.computeKpiCell} data-tone={onlineCount > 0 ? 'active' : undefined}>
          <span className={styles.computeKpiLabel}>在线机器</span>
          <strong className={styles.computeKpiValue}>
            {onlineCount}<em>台</em>
          </strong>
          <small className="muted">
            {onlineCount > 0 ? '后台运行中' : '当前空闲'}
          </small>
        </div>

        <div className={styles.computeKpiCell} data-tone={hasSoftTrip ? 'warn' : undefined}>
          <span className={styles.computeKpiLabel}>今日扣费</span>
          <strong className={styles.computeKpiValue}>
            {cuNumber(actual)}<em>CU</em>
          </strong>
          {dailyRatio != null ? (
            <div className={styles.computeKpiProgressWrap}>
              <div className={styles.meterTrack} aria-hidden="true">
                <span
                  className={styles.meterFill}
                  data-tone={hasSoftTrip || dailyRatio >= 95 ? 'danger' : dailyRatio >= 80 ? 'warn' : 'normal'}
                  style={{ width: `${dailyRatio}%` }}
                />
              </div>
              <small className="muted">上限 {cuNumber(limit)} · {dailyPct}</small>
            </div>
          ) : (
            <small className="muted">未设今日上限</small>
          )}
        </div>

        <div className={styles.computeKpiCell} data-tone={hasHardTrip ? 'danger' : undefined}>
          <div className={styles.computeKpiLabelRow}>
            <span className={styles.computeKpiLabel}>当前剩余</span>
            <button
              type="button"
              className={styles.computeKpiRefresh}
              disabled={queryingBalance}
              aria-label="查询剩余 CU"
              title="查询剩余 CU"
              onClick={() => void handleQueryBalance()}
            >
              <RefreshCw size={13} strokeWidth={1.8} className={queryingBalance ? styles.spin : undefined} aria-hidden />
            </button>
          </div>
          <strong className={styles.computeKpiValue}>
            {cuNumber(usableBalance)}<em>CU</em>
          </strong>
          <small className="muted">
            {usage?.ccu?.sampled_at ? formatDateTime(usage.ccu.sampled_at * 1000) : '尚未查询'}
          </small>
        </div>
      </section>

      {(hasHardTrip || hasSoftTrip || unresolved.length > 0 || balanceError || error) && (
        <div className={styles.computeAlerts}>
          {hasHardTrip && (
            <div className={`status error ${styles.computeAlertRow}`} role="alert">
              <span>强制熔断 · {guard?.message}</span>
              {activeSubTab !== 'guard' && (
                <button type="button" className="button ghost small" onClick={() => selectSubTab('guard')}>
                  查看保护
                </button>
              )}
            </div>
          )}
          {hasSoftTrip && (
            <div className={`${styles.cuWarning} ${styles.computeAlertRow}`} role="status">
              <span>温和熔断 · {guard?.daily_message}</span>
              {activeSubTab !== 'guard' && (
                <button type="button" className="button ghost small" onClick={() => selectSubTab('guard')}>
                  调整上限
                </button>
              )}
            </div>
          )}
          {unresolved.length > 0 && (
            <div
              className={`${unresolved.some(item => item.kind === 'historical_orphan') ? 'status error' : styles.cuWarning} ${styles.anomalyAlertBox}`}
              role="alert"
            >
              <div className={styles.anomalyAlertHead}>
                <span>{anomalyHeadline(unresolved)}</span>
              </div>
              <div className={styles.anomalyItemList}>
                {unresolved.map((item) => {
                  const totalRemote = Number(item.assignments ?? 0);
                  const managed = Number(item.managed_count ?? 0);
                  const untracked = Number(item.untracked_count ?? Math.max(0, totalRemote - managed));
                  const runtimes = item.untracked_runtimes || [];
                  const unlisted = Number(item.unlisted_count ?? 0);
                  return (
                    <div key={item.account_id} className={styles.anomalyItemRow}>
                      <span className={styles.anomalyItemSummary}>
                        <strong>{item.alias || item.account_id}</strong>
                        <span>
                          云端 {shown(totalRemote)} 台 / 本项目 {shown(managed)} 台（未纳管 {shown(untracked)} 台）
                        </span>
                        {item.rate != null && item.rate > 0 && (
                          <span>· {cuNumber(item.rate)} CU/h</span>
                        )}
                      </span>
                      {(runtimes.length > 0 || unlisted > 0) && (
                        <span className={styles.anomalySpecChips}>
                          {runtimes.map((rt) => {
                            const isOrphan = rt.origin === 'historical_orphan';
                            const tail = shortEndpoint(rt.endpoint);
                            return (
                              <span
                                key={`${item.account_id}:${rt.endpoint}`}
                                className={styles.anomalyChip}
                                data-origin={isOrphan ? 'historical_orphan' : 'external'}
                              >
                                {rt.spec_label || '未知规格'} · {isOrphan ? '历史孤儿' : '项目外'}
                                {tail ? ` · ${tail}` : ''}
                              </span>
                            );
                          })}
                          {unlisted > 0 && (
                            <span className={styles.anomalyChip} data-origin="external">
                              另有 {unlisted} 台未在隧道列表（可能为网页版 Colab）
                            </span>
                          )}
                        </span>
                      )}
                    </div>
                  );
                })}
              </div>
            </div>
          )}
          {balanceError && <p className="status error" role="alert">{balanceError}</p>}
          {error && <p className="status error" role="alert">{error}</p>}
        </div>
      )}

      <div className={styles.computeSubBar}>
        <Segmented<ComputeSubTab>
          ariaLabel="监控分类"
          value={activeSubTab}
          onChange={selectSubTab}
          options={[
            {
              value: 'instances',
              icon: <Server size={15} strokeWidth={1.7} aria-hidden />,
              label: (
                <span className={styles.computeTabLabel}>
                  <span>实例</span>
                  {activeInstanceCount > 0 && (
                    <span className={styles.computeTabBadge}>{activeInstanceCount}</span>
                  )}
                </span>
              ),
            },
            {
              value: 'tasks',
              icon: <Zap size={15} strokeWidth={1.7} aria-hidden />,
              label: (
                <span className={styles.computeTabLabel}>
                  <span>任务</span>
                  {activeJobsCount > 0 && (
                    <span className={styles.computeTabBadge}>{activeJobsCount}</span>
                  )}
                </span>
              ),
            },
            {
              value: 'billing',
              icon: <BarChart3 size={15} strokeWidth={1.7} aria-hidden />,
              label: (
                <span className={styles.computeTabLabel}>
                  <span>用量账单</span>
                  {failedBalanceCount > 0 && (
                    <span className={styles.computeTabDot} data-tone="danger" aria-label="有账号查询失败" />
                  )}
                </span>
              ),
            },
            {
              value: 'guard',
              icon: <Shield size={15} strokeWidth={1.7} aria-hidden />,
              label: (
                <span className={styles.computeTabLabel}>
                  <span>保护费率</span>
                  {hasGuardAlert && (
                    <span
                      className={styles.computeTabDot}
                      data-tone={hasHardTrip ? 'danger' : 'warn'}
                      aria-label="CU 熔断保护已触发"
                    />
                  )}
                </span>
              ),
            },
          ]}
        />
      </div>

      {(visitedTabs.has('instances') || activeSubTab === 'instances') && (
        <div
          className={styles.stack}
          hidden={activeSubTab !== 'instances'}
          style={activeSubTab === 'instances' ? undefined : { display: 'none' }}
        >
          {hasSpecsOutput && (
            <Card
              icon={<Search size={16} strokeWidth={1.7} aria-hidden />}
              title="可用 GPU 检查结果"
              aside={
                onClearSpecs && (
                  <button
                    type="button"
                    className={styles.iconGhost}
                    aria-label="收起检查结果"
                    title="收起检查结果"
                    onClick={onClearSpecs}
                  >
                    <X size={15} aria-hidden />
                  </button>
                )
              }
            >
              <div className={styles.stack}>
                {specsNote && <p className="muted small" role="status">{specsNote}</p>}
                {specs.length > 0 && <ComputeSpecs specs={specs} />}
              </div>
            </Card>
          )}

          <RuntimeTelemetryCard
            settings={settings}
            instances={instances}
            nativeReady={nativeReady}
            active={activeSubTab === 'instances'}
          />

          <InstanceCenter
            compactHeader
            active={activeSubTab === 'instances'}
            instances={instances}
            activeInstancesCount={activeInstancesCount}
            historyRefreshSeq={historyRefreshSeq}
            selectedInstanceId={selectedInstanceId}
            onSelectInstanceId={onSelectInstanceId}
            recoveryPlans={recoveryPlans}
            onOpenWorkbench={onOpenWorkbench}
            onOpenNative={onOpenNative}
            onRefresh={onRefreshInstances}
          />
        </div>
      )}

      {(visitedTabs.has('tasks') || activeSubTab === 'tasks') && (
        <div
          className={styles.stack}
          hidden={activeSubTab !== 'tasks'}
          style={activeSubTab === 'tasks' ? undefined : { display: 'none' }}
        >
          {tasksSlot}
        </div>
      )}

      {(visitedTabs.has('billing') || activeSubTab === 'billing') && (
        <div
          className={styles.stack}
          hidden={activeSubTab !== 'billing'}
          style={activeSubTab === 'billing' ? undefined : { display: 'none' }}
        >
          <Card
            icon={<HardDrive size={17} strokeWidth={1.6} aria-hidden />}
            title="CU 用量"
            aside={
              <button
                type="button"
                className="button secondary small"
                disabled={queryingBalance}
                onClick={() => void handleQueryBalance()}
              >
                <RefreshCw size={14} strokeWidth={1.8} className={queryingBalance ? styles.spin : undefined} aria-hidden />
                {queryingBalance ? '查询中…' : '查询剩余 CU'}
              </button>
            }
          >
            <div className={styles.grid2}>
              <div className={styles.statBox}>
                <small className="muted">今日扣费 · {usage?.local_date || '—'}</small>
                <strong>{cuNumber(actual)}<em> CU</em></strong>
                {limit != null && actual != null && (
                  <>
                    <small>{cuNumber(actual)} / {cuNumber(limit)} CU</small>
                    <progress aria-label="今日 CU 上限使用进度" max={limit || 1} value={limit === 0 ? 1 : Math.min(actual, limit)} />
                  </>
                )}
              </div>
              <div className={styles.statBox}>
                <small className="muted">今日额度使用率</small>
                <strong>{dailyPct}</strong>
                <small className="muted">{limit == null ? '未设置今日总上限' : `今日上限 ${cuNumber(limit)} CU`}</small>
              </div>
              <div className={styles.statBox}>
                <small className="muted">历史累计扣费</small>
                <strong>{cuNumber(effectiveBillingUsage?.history_actual_cu)}<em> CU</em></strong>
              </div>
              <div className={styles.statBox}>
                <small className="muted">当前剩余 CU</small>
                <strong>{cuNumber(usableBalance)}<em> CU</em></strong>
                {usage?.ccu?.stale_balance != null && (
                  <small className="muted">失效账号最后余额 {cuNumber(usage.ccu.stale_balance)} CU</small>
                )}
                {usage?.ccu?.sampled_at && (
                  <small className="muted">{formatDateTime(usage.ccu.sampled_at * 1000)}</small>
                )}
              </div>
            </div>
            <CcuAccountBalanceList usage={usage} error={balanceError} />
          </Card>

          <CuSessionDetails usage={effectiveBillingUsage} />
        </div>
      )}

      {(visitedTabs.has('guard') || activeSubTab === 'guard') && (
        <div
          className={styles.stack}
          hidden={activeSubTab !== 'guard'}
          style={activeSubTab === 'guard' ? undefined : { display: 'none' }}
        >
          <CuGuardSettings guard={usage?.guard} canEdit={canEditGuard} onSaved={onRefreshUsage} />
          <CuDynamicRatesCard
            canEdit={canEditGuard}
            refreshSignal={effectiveBillingUsage?.recent_sessions_count ?? effectiveBillingUsage?.history_actual_cu ?? usage?.today_actual_cu ?? null}
          />
          <div className={styles.note}>
            <Info size={16} strokeWidth={1.6} aria-hidden />
            <span>
              {realEnabled
                ? '每日扣费来自 Google 账户余额流水，按工作台时区切日。'
                : '模拟模式的数据仅供演示，不代表真实账单。'}
              {' '}当前产物存放：{settings?.storage === 'drive' ? 'Google 云盘' : '本站服务器'}。
            </span>
          </div>
        </div>
      )}
    </div>
  );
}
