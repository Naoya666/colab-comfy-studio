import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  AlertTriangle,
  Boxes,
  Cloud,
  CloudOff,
  ExternalLink,
  FolderArchive,
  HardDrive,
  Image as ImageIcon,
  Info,
  RefreshCw,
  RotateCcw,
  ShieldAlert,
  Trash2,
} from 'lucide-react';
import { apiMessage } from '../lib/gpu-api';
import {
  buildQuotaBarModel,
  cleanupNativeOrphanPluginArchives,
  createIdempotencyKey,
  DEFAULT_DRIVE_DELETE_MODE,
  deleteAllNativeEnvCaches,
  executeDriveCleanup,
  getDriveCleanupJob,
  getDriveStorageMisc,
  getDriveStorageModels,
  getDriveStorageOutputsSummary,
  getDriveStorageOverview,
  getDriveStorageTrash,
  listDriveStorageAccounts,
  previewDriveCleanup,
  reconcileDriveCleanupJob,
  resolveTrashDisplayTime,
  type DriveCleanupAction,
  type DriveCleanupJob,
  type DriveCleanupPreview,
  type DriveDeleteMode,
  type DriveMiscGovernanceResponse,
  type DriveModelsGovernanceResponse,
  type DriveOutputsSummary,
  type DriveStorageAccountsResponse,
  type DriveStorageOverview,
  type DriveStorageTrashResponse,
} from '../lib/drive-storage';
import type { StorageFocus } from '../lib/route-state';
import { formatDateTime } from '../lib/ui-helpers';
import { DriveCleanupConfirmModal } from './DriveCleanupConfirmModal';
import { ConfirmDialog } from './Feedback';
import { formatStorageBytes } from './LocalStorageGovernance';
import styles from '../gpu.module.css';
import driveStyles from './DriveStorageGovernance.module.css';

type ModelFilterChip = 'all_on_drive' | 'unreferenced' | 'unknown' | 'offloadable' | 'no_source';

interface PendingCleanupRequest {
  action: DriveCleanupAction;
  delete_mode: DriveDeleteMode;
  params: Record<string, unknown>;
}

export function DriveStorageGovernance({
  canEdit,
  compact = false,
  focus,
  onOpenAccounts,
  onOpenNativeWorkspace,
}: {
  canEdit: boolean;
  compact?: boolean;
  focus?: StorageFocus;
  onOpenAccounts?: () => void;
  onOpenNativeWorkspace?: () => void;
}) {
  const [accountsData, setAccountsData] = useState<DriveStorageAccountsResponse | null>(null);
  const [selectedAccountId, setSelectedAccountId] = useState<string>('');
  const [overview, setOverview] = useState<DriveStorageOverview | null>(null);
  const [trashData, setTrashData] = useState<DriveStorageTrashResponse | null>(null);
  const [modelsData, setModelsData] = useState<DriveModelsGovernanceResponse | null>(null);
  const [outputsSummary, setOutputsSummary] = useState<DriveOutputsSummary | null>(null);
  const [miscData, setMiscData] = useState<DriveMiscGovernanceResponse | null>(null);

  const [loading, setLoading] = useState(true);
  const [refreshing, setRefreshing] = useState(false);
  const [error, setError] = useState('');
  const [notice, setNotice] = useState('');

  const [trashTab, setTrashTab] = useState<'cleanable' | 'restricted'>('cleanable');
  const [bucketsOpen, setBucketsOpen] = useState(!compact);
  const [modelFilter, setModelFilter] = useState<ModelFilterChip>('all_on_drive');
  const [outputsTab, setOutputsTab] = useState<'month' | 'workflow' | 'subfolder' | 'top50'>('month');
  const [outputAgeDays, setOutputAgeDays] = useState<number>(30);
  const [outputMediaType, setOutputMediaType] = useState<'all' | 'image' | 'video'>('all');
  const [offloadIncludeFav, setOffloadIncludeFav] = useState(false);
  const [offloadAllowStripped, setOffloadAllowStripped] = useState(false);
  const [selectedModelIds, setSelectedModelIds] = useState<Set<string>>(() => new Set());
  const [selectedWildIds, setSelectedWildIds] = useState<Set<string>>(() => new Set());
  const [selectedOutputIds, setSelectedOutputIds] = useState<Set<string>>(() => new Set());
  const [selectedInputIds, setSelectedInputIds] = useState<Set<string>>(() => new Set());
  const [selectedOtherIds, setSelectedOtherIds] = useState<Set<string>>(() => new Set());
  const [selectedTrashIds, setSelectedTrashIds] = useState<Set<string>>(() => new Set());
  const [wsCleanupBusy, setWsCleanupBusy] = useState(false);
  const [wsCleanupError, setWsCleanupError] = useState('');
  const [pendingWsCleanup, setPendingWsCleanup] = useState<{
    kind: 'env_cache' | 'orphan_plugins';
    accountId: string;
    accountLabel: string;
    count: number;
    bytes: number;
  } | null>(null);
  const wsCleanupBusyRef = useRef(false);

  // Unified preview_id modal & job execution state
  const [previewBusy, setPreviewBusy] = useState(false);
  const [repreviewBusy, setRepreviewBusy] = useState(false);
  const [pendingRequest, setPendingRequest] = useState<PendingCleanupRequest | null>(null);
  const [pendingPreview, setPendingPreview] = useState<DriveCleanupPreview | null>(null);
  const [pendingIdempotencyKey, setPendingIdempotencyKey] = useState<string>('');
  const [executeBusy, setExecuteBusy] = useState(false);
  const executeBusyRef = useRef(false);
  const [modalError, setModalError] = useState('');
  const [activeJob, setActiveJob] = useState<DriveCleanupJob | null>(null);
  const [reconcilingJob, setReconcilingJob] = useState(false);

  const loadAbortRef = useRef<AbortController | null>(null);
  const loadSeqRef = useRef(0);
  const overviewSectionRef = useRef<HTMLElement | null>(null);
  const modelsSectionRef = useRef<HTMLElement | null>(null);
  const outputsSectionRef = useRef<HTMLElement | null>(null);
  const trashSectionRef = useRef<HTMLElement | null>(null);
  const miscSectionRef = useRef<HTMLElement | null>(null);

  useEffect(() => () => {
    loadSeqRef.current += 1;
    loadAbortRef.current?.abort();
    loadAbortRef.current = null;
  }, []);

  const loadAccountData = useCallback(
    async (accountId: string, opts: { refresh?: boolean; signal?: AbortSignal } = {}): Promise<boolean> => {
      loadAbortRef.current?.abort();
      const controller = new AbortController();
      loadAbortRef.current = controller;
      const seq = ++loadSeqRef.current;

      const externalSignal = opts.signal;
      const onExternalAbort = () => controller.abort();
      if (externalSignal) {
        if (externalSignal.aborted) {
          controller.abort();
          return false;
        }
        externalSignal.addEventListener('abort', onExternalAbort, { once: true });
      }

      const signal = controller.signal;
      const isRefresh = Boolean(opts.refresh);
      if (isRefresh) setRefreshing(true);
      else setLoading(true);
      setError('');
      try {
        let ov: DriveStorageOverview;
        let tr: DriveStorageTrashResponse;
        let ml: DriveModelsGovernanceResponse;
        let outSum: DriveOutputsSummary | null;
        let misc: DriveMiscGovernanceResponse | null;

        if (isRefresh) {
          ov = await getDriveStorageOverview(
            { accountId: accountId || undefined, refresh: true },
            signal,
          );
          if (signal.aborted || seq !== loadSeqRef.current) return false;
          [tr, ml, outSum, misc] = await Promise.all([
            getDriveStorageTrash(
              { accountId: accountId || undefined, refresh: false },
              signal,
            ),
            getDriveStorageModels(
              { accountId: accountId || undefined, refresh: false },
              signal,
            ),
            getDriveStorageOutputsSummary(
              { accountId: accountId || undefined, refresh: true },
              signal,
            ).catch(() => null),
            getDriveStorageMisc(
              { accountId: accountId || undefined, refresh: false },
              signal,
            ).catch(() => null),
          ]);
        } else {
          [ov, tr, ml, outSum, misc] = await Promise.all([
            getDriveStorageOverview(
              { accountId: accountId || undefined, refresh: false },
              signal,
            ),
            getDriveStorageTrash(
              { accountId: accountId || undefined, refresh: false },
              signal,
            ),
            getDriveStorageModels(
              { accountId: accountId || undefined, refresh: false },
              signal,
            ),
            getDriveStorageOutputsSummary(
              { accountId: accountId || undefined, refresh: false },
              signal,
            ).catch(() => null),
            getDriveStorageMisc(
              { accountId: accountId || undefined, refresh: false },
              signal,
            ).catch(() => null),
          ]);
        }
        if (signal.aborted || seq !== loadSeqRef.current) return false;
        setOverview(ov);
        setTrashData(tr);
        setModelsData(ml);
        setOutputsSummary(outSum);
        setMiscData(misc);
        setSelectedModelIds(new Set());
        setSelectedWildIds(new Set());
        setSelectedOutputIds(new Set());
        setSelectedInputIds(new Set());
        setSelectedOtherIds(new Set());
        setSelectedTrashIds(new Set());
        if (!accountId && ov.account_id) {
          setSelectedAccountId(ov.account_id);
        }
        return true;
      } catch (cause) {
        if (signal.aborted || seq !== loadSeqRef.current) return false;
        // Strict explicit account errors are displayed directly without silent fallback
        setOverview(null);
        setTrashData(null);
        setModelsData(null);
        setOutputsSummary(null);
        setMiscData(null);
        setError(apiMessage(cause));
        return false;
      } finally {
        if (externalSignal) {
          externalSignal.removeEventListener('abort', onExternalAbort);
        }
        if (loadAbortRef.current === controller) {
          loadAbortRef.current = null;
        }
        if (!signal.aborted && seq === loadSeqRef.current) {
          setLoading(false);
          setRefreshing(false);
        }
      }
    },
    [],
  );

  useEffect(() => {
    const controller = new AbortController();
    let alive = true;
    (async () => {
      setLoading(true);
      setError('');
      try {
        const acctRes = await listDriveStorageAccounts(controller.signal);
        if (!alive || controller.signal.aborted) return;
        setAccountsData(acctRes);
        const initialId = acctRes.recommended_account_id || acctRes.accounts[0]?.account_id || '';
        setSelectedAccountId(initialId);
        if (initialId) {
          await loadAccountData(initialId, { signal: controller.signal });
        } else {
          const ov = await getDriveStorageOverview({}, controller.signal);
          if (!alive || controller.signal.aborted) return;
          setOverview(ov);
          setLoading(false);
        }
      } catch (cause) {
        if (!alive || controller.signal.aborted) return;
        setError(apiMessage(cause));
        setLoading(false);
      }
    })();
    return () => {
      alive = false;
      controller.abort();
    };
  }, [loadAccountData]);

  useEffect(() => {
    if (focus === 'trash' && trashSectionRef.current) {
      trashSectionRef.current.scrollIntoView({ behavior: 'smooth', block: 'start' });
    } else if (focus === 'models' && modelsSectionRef.current) {
      modelsSectionRef.current.scrollIntoView({ behavior: 'smooth', block: 'start' });
    } else if (focus === 'outputs' && outputsSectionRef.current) {
      outputsSectionRef.current.scrollIntoView({ behavior: 'smooth', block: 'start' });
    } else if (focus === 'misc' && miscSectionRef.current) {
      miscSectionRef.current.scrollIntoView({ behavior: 'smooth', block: 'start' });
    }
  }, [focus, loading]);

  // Poll running background cleanup job
  useEffect(() => {
    if (!activeJob || !['queued', 'running', 'reconciling'].includes(activeJob.state)) return;
    let alive = true;
    const timer = window.setInterval(() => {
      void getDriveCleanupJob(activeJob.job_id)
        .then((next) => {
          if (!alive) return;
          setActiveJob(next);
          if (!['queued', 'running', 'reconciling'].includes(next.state)) {
            void loadAccountData(selectedAccountId, { refresh: true });
          }
        })
        .catch(() => {});
    }, 1500);
    return () => {
      alive = false;
      window.clearInterval(timer);
    };
  }, [activeJob, loadAccountData, selectedAccountId]);

  const handleSelectAccount = (accountId: string) => {
    setSelectedAccountId(accountId);
    setActiveJob(null);
    setNotice('');
    if (!wsCleanupBusyRef.current) {
      setPendingWsCleanup(null);
      setWsCleanupError('');
    }
    void loadAccountData(accountId, { refresh: false });
  };

  const handleRefreshScan = () => {
    if (refreshing || loading) return;
    void loadAccountData(selectedAccountId, { refresh: true }).then((applied) => {
      if (!applied) return;
      void listDriveStorageAccounts().then(setAccountsData).catch(() => {});
    });
  };

  const openPreview = async (
    action: DriveCleanupAction,
    params: Record<string, unknown> = {},
    deleteMode: DriveDeleteMode = DEFAULT_DRIVE_DELETE_MODE,
  ) => {
    if (!canEdit || previewBusy) return;
    setPreviewBusy(true);
    setModalError('');
    setNotice('');
    try {
      const req: PendingCleanupRequest = { action, delete_mode: deleteMode, params };
      const prev = await previewDriveCleanup({
        account_id: selectedAccountId || overview?.account_id || undefined,
        action,
        delete_mode: deleteMode,
        params,
      });
      if (prev.item_count === 0) {
        setNotice('预演结果：当前没有满足条件的可执行项目。');
        return;
      }
      setPendingRequest(req);
      setPendingPreview(prev);
      setPendingIdempotencyKey(createIdempotencyKey(`cleanup-${prev.preview_id}`));
    } catch (cause) {
      setError(`预演失败：${apiMessage(cause)}`);
    } finally {
      setPreviewBusy(false);
    }
  };

  const handleRepreview = async (nextDeleteMode?: DriveDeleteMode) => {
    if (!pendingRequest || repreviewBusy) return;
    setRepreviewBusy(true);
    setModalError('');
    try {
      const mode = nextDeleteMode || pendingRequest.delete_mode;
      const nextReq: PendingCleanupRequest = { ...pendingRequest, delete_mode: mode };
      const prev = await previewDriveCleanup({
        account_id: selectedAccountId || overview?.account_id || undefined,
        action: nextReq.action,
        delete_mode: mode,
        params: nextReq.params,
      });
      setPendingRequest(nextReq);
      setPendingPreview(prev);
      setPendingIdempotencyKey(createIdempotencyKey(`cleanup-${prev.preview_id}`));
    } catch (cause) {
      setModalError(apiMessage(cause));
    } finally {
      setRepreviewBusy(false);
    }
  };

  const handleConfirmExecute = async () => {
    if (!pendingPreview || executeBusyRef.current) return;
    executeBusyRef.current = true;
    setExecuteBusy(true);
    setModalError('');
    try {
      const idemKey = pendingIdempotencyKey || `cleanup-${pendingPreview.preview_id}`;
      const job = await executeDriveCleanup(pendingPreview.preview_id, idemKey);
      setPendingPreview(null);
      setPendingRequest(null);
      setPendingIdempotencyKey('');
      setActiveJob(job);
      if (['completed', 'completed_with_errors', 'needs_reconcile', 'failed'].includes(job.state)) {
        setNotice(
          `作业完成：成功 ${job.succeeded_count} 项，跳过 ${job.skipped_count} 项，失败 ${job.failed_count} 项` +
          (job.uncertain_count > 0 ? `，待对账 ${job.uncertain_count} 项` : '') +
          `，释放 ${formatStorageBytes(job.freed_bytes)}。`,
        );
        void loadAccountData(selectedAccountId, { refresh: true }).then((applied) => {
          if (!applied) return;
          void listDriveStorageAccounts().then(setAccountsData).catch(() => {});
        });
      }
    } catch (cause) {
      setModalError(apiMessage(cause));
    } finally {
      executeBusyRef.current = false;
      setExecuteBusy(false);
    }
  };

  const requestWsCleanup = (kind: 'env_cache' | 'orphan_plugins') => {
    if (!canEdit || wsCleanupBusyRef.current || !miscData) return;
    const targetAccountId = (selectedAccountId || overview?.account_id || '').trim();
    if (!targetAccountId) {
      setError('未解析到明确的 Google Drive 账号，已拒绝执行清理以防误操作其他账号。');
      return;
    }
    const targetAccountAlias =
      accountsData?.accounts.find((a) => a.account_id === targetAccountId)?.alias
      || overview?.account_alias
      || targetAccountId;
    const targetStats = kind === 'env_cache' ? miscData.env_cache : miscData.plugins;
    setWsCleanupError('');
    setPendingWsCleanup({
      kind,
      accountId: targetAccountId,
      accountLabel: targetAccountAlias,
      count: targetStats.count,
      bytes: targetStats.bytes,
    });
  };

  const handleConfirmWsCleanup = async () => {
    if (!pendingWsCleanup || wsCleanupBusyRef.current) return;
    if (!pendingWsCleanup.accountId) {
      setWsCleanupError('未解析到明确的 Google Drive 账号，无法执行清理。');
      return;
    }
    wsCleanupBusyRef.current = true;
    setWsCleanupBusy(true);
    setWsCleanupError('');
    setError('');
    try {
      const target = pendingWsCleanup;
      if (target.kind === 'env_cache') {
        const res = await deleteAllNativeEnvCaches(target.accountId);
        setPendingWsCleanup(null);
        setNotice(`已清空账号「${target.accountLabel}」的原生环境缓存（删除 ${res.deleted_files} 个文件，释放 ${formatStorageBytes(res.freed_bytes)}）。`);
      } else {
        const res = await cleanupNativeOrphanPluginArchives(3, target.accountId);
        setPendingWsCleanup(null);
        setNotice(`已清理账号「${target.accountLabel}」的 ${res.deleted_count} 个孤立插件归档，释放 ${formatStorageBytes(res.freed_bytes)}。`);
      }
      void loadAccountData(target.accountId, { refresh: true }).then((applied) => {
        if (!applied) return;
        void listDriveStorageAccounts().then(setAccountsData).catch(() => {});
      });
    } catch (cause) {
      setWsCleanupError(apiMessage(cause));
    } finally {
      wsCleanupBusyRef.current = false;
      setWsCleanupBusy(false);
    }
  };

  const handleReconcileJob = async (jobId: string) => {
    if (!canEdit || reconcilingJob) return;
    setReconcilingJob(true);
    setError('');
    try {
      const next = await reconcileDriveCleanupJob(jobId);
      setActiveJob(next);
      setNotice(
        `对账完成：成功 ${next.succeeded_count} 项，失败 ${next.failed_count} 项，仍待对账 ${next.uncertain_count} 项。`,
      );
      void loadAccountData(selectedAccountId, { refresh: true });
    } catch (cause) {
      setError(`对账失败：${apiMessage(cause)}`);
    } finally {
      setReconcilingJob(false);
    }
  };

  const quotaModel = useMemo(() => buildQuotaBarModel(overview), [overview]);
  const categories = overview?.categories || [];
  const trashSummary = trashData?.summary || overview?.trash_summary;
  const diag = overview?.diagnostics;

  const cleanableItems = trashData?.cleanable || [];
  const restrictedItems = trashData?.restricted || [];

  const filteredModels = useMemo(() => {
    const all = (modelsData?.models || []).filter((m) => Boolean(m.drive_file_id));
    if (modelFilter === 'unreferenced') return all.filter((m) => m.reference_state === 'unreferenced');
    if (modelFilter === 'unknown') return all.filter((m) => m.reference_state === 'unknown');
    if (modelFilter === 'offloadable') return all.filter((m) => m.can_offload_remote);
    if (modelFilter === 'no_source') return all.filter((m) => !m.has_external_source);
    return all;
  }, [modelsData, modelFilter]);

  const toggleId = (setter: React.Dispatch<React.SetStateAction<Set<string>>>, id: string) => {
    setter((prev) => {
      const next = new Set(prev);
      if (next.has(id)) next.delete(id);
      else next.add(id);
      return next;
    });
  };

  const wildFiles = modelsData?.models_other || [];
  const modelSummary = modelsData?.summary;

  return (
    <div className={driveStyles.wrap} aria-label="Google Drive 存储空间治理中心">
      {/* Top Overview & Quota Card */}
      <section className={`${styles.card} ${driveStyles.sectionFocus}`} ref={overviewSectionRef}>
        <div className={styles.cardHead}>
          <h2>
            <Cloud size={17} strokeWidth={1.6} aria-hidden />
            Google Drive 存储空间治理
          </h2>
          <div className={styles.cardAside}>
            {(overview?.scanned_at || overview?.cached_at) && (
              <span className="muted small">
                {overview.from_cache ? '快照于 ' : '扫描于 '}
                {formatDateTime(((overview.scanned_at || overview.cached_at) as number) * 1000)}
              </span>
            )}
            <button
              type="button"
              className="button secondary small"
              disabled={loading || refreshing}
              onClick={handleRefreshScan}
            >
              <RefreshCw size={14} className={refreshing ? styles.spin : undefined} aria-hidden />
              {refreshing ? '扫描中…' : '刷新扫描'}
            </button>
          </div>
        </div>

        {/* Multi-account strict selector */}
        {accountsData && accountsData.accounts.length > 0 && (
          <div className={driveStyles.accountBar}>
            <div className={driveStyles.accountChips} role="tablist" aria-label="选择 Google Drive 存储账号">
              {accountsData.accounts.map((acct) => {
                const active = selectedAccountId === acct.account_id;
                return (
                  <button
                    key={acct.account_id}
                    type="button"
                    role="tab"
                    aria-selected={active}
                    className={driveStyles.accountChip}
                    data-active={active}
                    data-unusable={!acct.usable}
                    onClick={() => handleSelectAccount(acct.account_id)}
                  >
                    <HardDrive size={13} aria-hidden />
                    <span>{acct.alias}</span>
                    {acct.is_default_model_library && <span className="pill">默认盘</span>}
                    {!acct.usable && (
                      <span className="pill danger">
                        {acct.archived ? '已归档' : !acct.enabled ? '已停用' : '需授权'}
                      </span>
                    )}
                    {acct.usable && acct.snapshot?.usage_percent != null && (
                      <span
                        className={`pill ${acct.snapshot.usage_percent >= 95 ? 'danger' : acct.snapshot.usage_percent >= 85 ? 'warn' : ''}`}
                      >
                        {acct.snapshot.usage_percent.toFixed(0)}%
                      </span>
                    )}
                  </button>
                );
              })}
            </div>
          </div>
        )}

        {notice && (
          <div className={driveStyles.noticeBanner} data-tone="info" role="status">
            <Info size={16} aria-hidden style={{ flex: 'none', marginTop: 2 }} />
            <span>{notice}</span>
          </div>
        )}

        {/* Active job / uncertain_reconcile banner */}
        {activeJob && (
          <div
            className={driveStyles.noticeBanner}
            data-tone={activeJob.uncertain_count > 0 || activeJob.state === 'needs_reconcile' ? 'danger' : 'info'}
            role="status"
          >
            <AlertTriangle size={16} aria-hidden style={{ flex: 'none', marginTop: 2 }} />
            <div style={{ flex: 1 }}>
              <strong>
                治理作业 <code>{activeJob.job_id.slice(0, 12)}</code> · 状态：{activeJob.state}
              </strong>
              <p className="small" style={{ margin: '4px 0 0' }}>
                进度 {activeJob.processed_count}/{activeJob.total_count} · 成功 {activeJob.succeeded_count} · 跳过 {activeJob.skipped_count} · 失败 {activeJob.failed_count}
                {activeJob.uncertain_count > 0 ? ` · 待对账 ${activeJob.uncertain_count}` : ''}
                {' · '}释放 {formatStorageBytes(activeJob.freed_bytes)}
              </p>
              {activeJob.uncertain_count > 0 && canEdit && (
                <button
                  type="button"
                  className="button small"
                  style={{ marginTop: 8 }}
                  disabled={reconcilingJob}
                  onClick={() => void handleReconcileJob(activeJob.job_id)}
                >
                  <RefreshCw size={13} className={reconcilingJob ? styles.spin : undefined} aria-hidden />
                  {reconcilingJob ? '正在对账…' : '立即对账'}
                </button>
              )}
            </div>
          </div>
        )}

        {error && (
          <div className={driveStyles.noticeBanner} data-tone="danger" role="alert">
            <ShieldAlert size={16} aria-hidden style={{ flex: 'none', marginTop: 2 }} />
            <div style={{ flex: 1 }}>
              <strong>无法读取所选 Google Drive 账号</strong>
              <p className="small" style={{ margin: '4px 0 0' }}>{error}</p>
              <p className="muted small" style={{ margin: '4px 0 0' }}>
                为防止误操作其他网盘，系统不会自动静默回退到其他账号。请重新授权、启用该账号，或手动切换其他账号。
              </p>
              {onOpenAccounts && (
                <button
                  type="button"
                  className="button secondary small"
                  style={{ marginTop: 8 }}
                  onClick={onOpenAccounts}
                >
                  前往账号与授权
                </button>
              )}
            </div>
          </div>
        )}

        {loading && !overview && !error && (
          <p className="muted small" role="status">正在读取 Google Drive 空间快照…</p>
        )}

        {overview && !overview.connected && !error && (
          <div className={driveStyles.noticeBanner} data-tone="info" role="status">
            <Info size={16} aria-hidden style={{ flex: 'none', marginTop: 2 }} />
            <div>
              <strong>尚未连接 Google Drive</strong>
              <p className="small muted" style={{ margin: '4px 0 0' }}>
                {overview.message || '请先在「设置 → 账号与授权」中完成 Google Drive 授权。'}
              </p>
            </div>
          </div>
        )}

        {overview && overview.connected && !error && (
          <div className={driveStyles.quotaCard}>
            {quotaModel.hasLimit && (
              <>
                <div className={driveStyles.quotaHead}>
                  <strong>
                    账号总配额：{formatStorageBytes(quotaModel.totalUsage)} / {formatStorageBytes(quotaModel.limit)}
                    {quotaModel.usagePercent != null ? ` (${quotaModel.usagePercent.toFixed(1)}%)` : ''}
                  </strong>
                  <span
                    className={`pill ${quotaModel.tone === 'danger' ? 'danger' : quotaModel.tone === 'warn' ? 'warn' : ''}`}
                  >
                    {quotaModel.tone === 'danger'
                      ? '配额紧张（≥95%）'
                      : quotaModel.tone === 'warn'
                        ? '配额预警（≥85%）'
                        : `剩余 ${formatStorageBytes(quotaModel.freeBytes)}`}
                  </span>
                </div>

                <div className={driveStyles.quotaSubRow}>
                  <span>Google Drive 总占用（含回收站）：<strong>{formatStorageBytes(quotaModel.driveUsage)}</strong></span>
                  {quotaModel.otherServicesBytes != null && quotaModel.otherServicesBytes > 0 && (
                    <span>其他 Google 服务（Gmail / 相册等）：<strong>{formatStorageBytes(quotaModel.otherServicesBytes)}</strong></span>
                  )}
                  <span>Drive 回收站总计：<strong>{formatStorageBytes(overview.quota?.usage_in_drive_trash)}</strong></span>
                </div>

                <div className={driveStyles.quotaTrack} role="img" aria-label="Google Drive 配额分段占用条">
                  {quotaModel.segments.map((seg) => (
                    seg.percent > 0 ? (
                      <span
                        key={seg.key}
                        className={driveStyles.quotaSeg}
                        data-key={seg.key}
                        style={{ width: `${Math.max(seg.percent, seg.key === 'free' ? 0 : 0.8)}%` }}
                        title={`${seg.label}：${formatStorageBytes(seg.bytes)}（${seg.percent.toFixed(1)}%）`}
                      />
                    ) : null
                  ))}
                </div>

                <div className={driveStyles.legendRow}>
                  {quotaModel.segments.map((seg) => (
                    <span key={seg.key} className={driveStyles.legendItem}>
                      <i className={driveStyles.legendDot} data-key={seg.key} aria-hidden />
                      <span>{seg.label}：{formatStorageBytes(seg.bytes)}</span>
                    </span>
                  ))}
                </div>
              </>
            )}

            {overview.truncated && (
              <div className={driveStyles.noticeBanner} data-tone="warning" role="status">
                <AlertTriangle size={16} aria-hidden style={{ flex: 'none', marginTop: 2 }} />
                <div>
                  <strong>扫描已达分页上限（未完整扫描）</strong>
                  <p className="small" style={{ margin: '2px 0 0' }}>
                    部分 Studio 文件可能尚未被本次遍历计入，因此配额差额统一归入「其他 Google 服务或未归类占用」，不作为非 Studio 文件断言。
                  </p>
                </div>
              </div>
            )}

            {diag && (
              <div className={driveStyles.diagGrid} aria-label="空间快捷诊断">
                <button
                  type="button"
                  className={driveStyles.diagCard}
                  onClick={() => trashSectionRef.current?.scrollIntoView({ behavior: 'smooth', block: 'start' })}
                >
                  <span className={driveStyles.diagLabel}>Studio 回收站（可清空）</span>
                  <span className={driveStyles.diagValue}>{formatStorageBytes(diag.cleanable_trash_quota_bytes)}</span>
                  <span className={driveStyles.diagSub}>{diag.cleanable_trash_count} 个已核验普通文件</span>
                </button>
                <button
                  type="button"
                  className={driveStyles.diagCard}
                  onClick={() => modelsSectionRef.current?.scrollIntoView({ behavior: 'smooth', block: 'start' })}
                >
                  <span className={driveStyles.diagLabel}>确认无引用闲置模型</span>
                  <span className={driveStyles.diagValue}>{formatStorageBytes(modelSummary?.unreferenced_bytes ?? 0)}</span>
                  <span className={driveStyles.diagSub}>
                    {modelSummary?.unreferenced_count ?? 0} 个 · 可转云端 {modelSummary?.offloadable_count ?? 0} 个
                  </span>
                </button>
                <button
                  type="button"
                  className={driveStyles.diagCard}
                  onClick={() => outputsSectionRef.current?.scrollIntoView({ behavior: 'smooth', block: 'start' })}
                >
                  <span className={driveStyles.diagLabel}>原生 ComfyUI 作品</span>
                  <span className={driveStyles.diagValue}>{formatStorageBytes(diag.native_outputs_bytes)}</span>
                  <span className={driveStyles.diagSub}>
                    {diag.native_outputs_count} 个
                    {outputsSummary?.totals.imgbed_original_count
                      ? ` · 图床可释放 ${outputsSummary.totals.imgbed_original_count} 张`
                      : ''}
                  </span>
                </button>
                <button
                  type="button"
                  className={driveStyles.diagCard}
                  onClick={() => miscSectionRef.current?.scrollIntoView({ behavior: 'smooth', block: 'start' })}
                >
                  <span className={driveStyles.diagLabel}>环境缓存 + 插件归档</span>
                  <span className={driveStyles.diagValue}>{formatStorageBytes(diag.env_and_plugins_bytes)}</span>
                  <span className={driveStyles.diagSub}>{diag.env_and_plugins_count} 个文件</span>
                </button>
              </div>
            )}

            <details
              className="foldable"
              open={bucketsOpen}
              onToggle={(e) => setBucketsOpen(e.currentTarget.open)}
            >
              <summary>
                AI-Studio 9 桶空间拆解（活跃合计 {formatStorageBytes(overview.studio_total_bytes)} · {overview.studio_file_count} 个文件）
              </summary>
              <div className="foldContent">
                <ul className={driveStyles.bucketList}>
                  {categories.map((cat) => {
                    const isTrash = cat.key === 'studio_trash';
                    const denom = overview.studio_total_bytes > 0 ? overview.studio_total_bytes : 1;
                    const pct = isTrash ? null : (cat.bytes / denom) * 100;
                    const quotaDiff = cat.quota_bytes !== cat.bytes;
                    return (
                      <li key={cat.key} className={driveStyles.bucketRow}>
                        <div className={driveStyles.bucketName}>
                          <strong>{cat.label}</strong>
                          <span className="muted small">{cat.description}</span>
                        </div>
                        <div className={driveStyles.bucketMetric}>
                          <strong>{formatStorageBytes(cat.bytes)}</strong>
                          <span className="muted small">
                            {cat.count} 文件
                            {pct != null ? ` · 占活跃 ${pct.toFixed(1)}%` : ' · 独立于活跃合计'}
                            {quotaDiff ? ` · 计费 ${formatStorageBytes(cat.quota_bytes)}` : ''}
                          </span>
                        </div>
                      </li>
                    );
                  })}
                </ul>
              </div>
            </details>
          </div>
        )}
      </section>

      {/* Module A: Model Weights Governance */}
      {overview && overview.connected && !error && modelsData && (
        <section
          className={`${styles.card} ${driveStyles.sectionFocus}`}
          ref={modelsSectionRef}
          aria-label="模型权重空间治理"
        >
          <div className={styles.cardHead}>
            <h2>
              <Boxes size={17} strokeWidth={1.6} aria-hidden />
              模型权重治理（models/）
            </h2>
            <div className={styles.cardAside}>
              <span className="muted small">
                Drive 已落盘 {modelSummary?.on_drive_count ?? 0} 个 · {formatStorageBytes(modelSummary?.on_drive_bytes ?? 0)}
              </span>
            </div>
          </div>

          {!modelsData.reference_scan.scan_complete && modelsData.reference_scan.unknown_reason && (
            <div className={driveStyles.noticeBanner} data-tone="warning" role="status">
              <AlertTriangle size={15} aria-hidden style={{ flex: 'none', marginTop: 2 }} />
              <span>
                引用状态未完全确认（{modelsData.reference_scan.unknown_reason}）。未命中引用的模型已标为「引用未知」，绝不归入「确认无引用」快捷筛选。
              </span>
            </div>
          )}

          <div className={driveStyles.trashTabs}>
            <div className={styles.chipRow}>
              <button type="button" className={styles.chip} data-active={modelFilter === 'all_on_drive'} onClick={() => setModelFilter('all_on_drive')}>
                全部已落盘 ({modelSummary?.on_drive_count ?? 0})
              </button>
              <button type="button" className={styles.chip} data-active={modelFilter === 'unreferenced'} onClick={() => setModelFilter('unreferenced')}>
                确认无引用 ({modelSummary?.unreferenced_count ?? 0})
              </button>
              <button type="button" className={styles.chip} data-active={modelFilter === 'unknown'} onClick={() => setModelFilter('unknown')}>
                引用未知 ({modelSummary?.unknown_ref_count ?? 0})
              </button>
              <button type="button" className={styles.chip} data-active={modelFilter === 'offloadable'} onClick={() => setModelFilter('offloadable')}>
                可转云端引用 ({modelSummary?.offloadable_count ?? 0})
              </button>
              <button type="button" className={styles.chip} data-active={modelFilter === 'no_source'} onClick={() => setModelFilter('no_source')}>
                无外部来源
              </button>
            </div>
            {canEdit && selectedModelIds.size > 0 && (
              <div className="actions">
                <button
                  type="button"
                  className="button secondary small"
                  disabled={previewBusy}
                  onClick={() => void openPreview('models_offload_remote', { model_ids: [...selectedModelIds] })}
                >
                  <CloudOff size={13} aria-hidden />
                  批量转为云端引用 ({selectedModelIds.size})
                </button>
                <button
                  type="button"
                  className="button danger small"
                  disabled={previewBusy}
                  onClick={() => void openPreview('models_delete', { model_ids: [...selectedModelIds], confirm_references: true })}
                >
                  <Trash2 size={13} aria-hidden />
                  删除所选模型 ({selectedModelIds.size})
                </button>
              </div>
            )}
          </div>

          {filteredModels.length === 0 ? (
            <p className="muted small">当前筛选条件下没有模型权重文件。</p>
          ) : (
            <div className={driveStyles.tableWrap}>
              <table className={driveStyles.itemTable}>
                <thead>
                  <tr>
                    {canEdit && <th style={{ width: 32 }}>选</th>}
                    <th>模型名称 / 类型</th>
                    <th>大小</th>
                    <th>引用状态（三态）</th>
                    <th>外部来源</th>
                    {canEdit && <th>操作</th>}
                  </tr>
                </thead>
                <tbody>
                  {filteredModels.slice(0, 80).map((m) => {
                    const checked = selectedModelIds.has(m.id);
                    return (
                      <tr key={m.id}>
                        {canEdit && (
                          <td>
                            <input
                              type="checkbox"
                              aria-label={`选择模型 ${m.display_name}`}
                              checked={checked}
                              onChange={() => toggleId(setSelectedModelIds, m.id)}
                            />
                          </td>
                        )}
                        <td>
                          <strong>{m.display_name}</strong>
                          <div className="muted small">
                            {m.model_type} · <code>{m.filename}</code>
                          </div>
                        </td>
                        <td><strong>{formatStorageBytes(m.size)}</strong></td>
                        <td>
                          {m.reference_state === 'referenced' ? (
                            <span className="pill">活跃引用 {m.reference_count}</span>
                          ) : m.reference_state === 'unreferenced' ? (
                            <span className="pill">确认无引用</span>
                          ) : (
                            <span className="pill warn" title={m.reference_unknown_reason || undefined}>引用未知</span>
                          )}
                        </td>
                        <td>
                          {m.has_external_source ? (
                            <span className="small">可用外链</span>
                          ) : (
                            <span className="muted small">无外链</span>
                          )}
                        </td>
                        {canEdit && (
                          <td>
                            <button
                              type="button"
                              className="button ghost small"
                              disabled={previewBusy || !m.can_offload_remote}
                              title={m.offload_blocked_reason || '释放 Drive 文件并保留模型库条目转为 remote_only'}
                              onClick={() => void openPreview('models_offload_remote', { model_ids: [m.id] })}
                            >
                              转云端引用
                            </button>
                          </td>
                        )}
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          )}

          {/* models_other unindexed wild files */}
          {wildFiles.length > 0 && (
            <details className="foldable" style={{ marginTop: 10 }}>
              <summary>
                models/ 未索引野文件（{wildFiles.length} 个 · {formatStorageBytes(modelSummary?.models_other_bytes ?? 0)}）
              </summary>
              <div className="foldContent" style={{ display: 'grid', gap: 8 }}>
                {canEdit && (
                  <div className="actions">
                    <button
                      type="button"
                      className="button danger small"
                      disabled={previewBusy || selectedWildIds.size === 0}
                      onClick={() => void openPreview('models_other_cleanup', { file_ids: [...selectedWildIds] })}
                    >
                      <Trash2 size={13} aria-hidden />
                      清理所选野文件 ({selectedWildIds.size})
                    </button>
                  </div>
                )}
                <div className={driveStyles.tableWrap}>
                  <table className={driveStyles.itemTable}>
                    <thead>
                      <tr>
                        {canEdit && <th style={{ width: 32 }}>选</th>}
                        <th>路径</th>
                        <th>大小</th>
                        <th>修改时间</th>
                      </tr>
                    </thead>
                    <tbody>
                      {wildFiles.slice(0, 60).map((f) => (
                        <tr key={f.id}>
                          {canEdit && (
                            <td>
                              <input
                                type="checkbox"
                                aria-label={`选择野文件 ${f.path}`}
                                checked={selectedWildIds.has(f.id)}
                                onChange={() => toggleId(setSelectedWildIds, f.id)}
                              />
                            </td>
                          )}
                          <td className={driveStyles.pathCell}>{f.path}</td>
                          <td>{formatStorageBytes(f.size)}</td>
                          <td className="small muted">{f.modified_at ? formatDateTime(f.modified_at) : '—'}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            </details>
          )}
        </section>
      )}

      {/* Module B: Outputs Images & Videos Governance */}
      {overview && overview.connected && !error && outputsSummary && outputsSummary.connected && (
        <section
          className={`${styles.card} ${driveStyles.sectionFocus}`}
          ref={outputsSectionRef}
          aria-label="作品图片与视频空间治理"
        >
          <div className={styles.cardHead}>
            <h2>
              <ImageIcon size={17} strokeWidth={1.6} aria-hidden />
              作品图片与视频治理（native-comfy/output/）
            </h2>
            <div className={styles.cardAside}>
              <span className="muted small">
                Drive 活跃 {outputsSummary.totals.drive_count} 件 · {formatStorageBytes(outputsSummary.totals.drive_bytes)}
                {outputsSummary.totals.offloaded_count > 0
                  ? ` · 图床托管 ${outputsSummary.totals.offloaded_count} 件`
                  : ''}
              </span>
            </div>
          </div>

          <div className={driveStyles.diagGrid}>
            <div className={driveStyles.diagCard} style={{ cursor: 'default' }}>
              <span className={driveStyles.diagLabel}>图片 vs 视频</span>
              <span className={driveStyles.diagValue}>
                {formatStorageBytes(outputsSummary.totals.image_bytes)} / {formatStorageBytes(outputsSummary.totals.video_bytes)}
              </span>
              <span className={driveStyles.diagSub}>
                图片 {outputsSummary.totals.image_count} · 视频 {outputsSummary.totals.video_count}
              </span>
            </div>
            <div className={driveStyles.diagCard} style={{ cursor: 'default' }}>
              <span className={driveStyles.diagLabel}>已收藏 vs 未收藏</span>
              <span className={driveStyles.diagValue}>
                {formatStorageBytes(outputsSummary.totals.favorited_bytes)} / {formatStorageBytes(outputsSummary.totals.unfavorited_bytes)}
              </span>
              <span className={driveStyles.diagSub}>
                收藏 {outputsSummary.totals.favorited_count} · 未收藏 {outputsSummary.totals.unfavorited_count}
              </span>
            </div>
            <div className={driveStyles.diagCard} style={{ cursor: 'default' }}>
              <span className={driveStyles.diagLabel}>已上图床仍在 Drive（原图 / 去元数据）</span>
              <span className={driveStyles.diagValue}>
                {formatStorageBytes(outputsSummary.totals.imgbed_original_bytes)} / {formatStorageBytes(outputsSummary.totals.imgbed_stripped_bytes)}
              </span>
              <span className={driveStyles.diagSub}>
                原图 {outputsSummary.totals.imgbed_original_count} 张 · stripped {outputsSummary.totals.imgbed_stripped_count} 张
              </span>
            </div>
            <div className={driveStyles.diagCard} style={{ cursor: 'default' }}>
              <span className={driveStyles.diagLabel}>仅图床托管态（drive_offloaded）</span>
              <span className={driveStyles.diagValue}>{outputsSummary.totals.offloaded_count} 张</span>
              <span className={driveStyles.diagSub}>
                原体积约 {formatStorageBytes(outputsSummary.totals.offloaded_original_bytes)}（可随时拉回）
              </span>
            </div>
          </div>

          {/* Strategy actions */}
          {canEdit && (
            <div style={{ display: 'grid', gap: 10 }}>
              <div className={driveStyles.bucketRow}>
                <div className={driveStyles.bucketName}>
                  <strong>按保留天数清理未收藏作品</strong>
                  <span className="muted small">自动跳过全部已收藏作品；默认移入回收站，可在确认弹窗切换永久删除。</span>
                </div>
                <div className="actions">
                  <select
                    aria-label="选择未收藏作品保留天数"
                    className={styles.miniSelect}
                    value={outputAgeDays}
                    onChange={(e) => setOutputAgeDays(Number(e.target.value))}
                  >
                    <option value={7}>7 天前</option>
                    <option value={14}>14 天前</option>
                    <option value={30}>30 天前（推荐）</option>
                    <option value={60}>60 天前</option>
                    <option value={90}>90 天前</option>
                    <option value={0}>全部未收藏</option>
                  </select>
                  <select
                    aria-label="选择清理媒体类型"
                    className={styles.miniSelect}
                    value={outputMediaType}
                    onChange={(e) => setOutputMediaType(e.target.value as 'all' | 'image' | 'video')}
                  >
                    <option value="all">图片与视频</option>
                    <option value="image">仅图片</option>
                    <option value="video">仅视频</option>
                  </select>
                  <button
                    type="button"
                    className="button secondary small"
                    disabled={previewBusy}
                    onClick={() => void openPreview('outputs_unfavorited_by_age', {
                      older_than_days: outputAgeDays,
                      media_type: outputMediaType,
                    })}
                  >
                    预演清理
                  </button>
                </div>
              </div>

              <div className={driveStyles.bucketRow}>
                <div className={driveStyles.bucketName}>
                  <strong>释放已上传外部图床的 Drive 原图（转为图床托管态）</strong>
                  <span className="muted small">
                    释放前逐项实际下载并核验图床图片解码与一致性；作品页继续保留缩略图、收藏与拉回能力。
                  </span>
                  <div style={{ display: 'flex', flexWrap: 'wrap', gap: 12, marginTop: 6, fontSize: 12 }}>
                    <label style={{ display: 'inline-flex', alignItems: 'center', gap: 6, cursor: 'pointer' }}>
                      <input
                        type="checkbox"
                        checked={offloadIncludeFav}
                        onChange={(e) => setOffloadIncludeFav(e.target.checked)}
                      />
                      <span>包含已收藏图片</span>
                    </label>
                    <label style={{ display: 'inline-flex', alignItems: 'center', gap: 6, cursor: 'pointer' }}>
                      <input
                        type="checkbox"
                        checked={offloadAllowStripped}
                        onChange={(e) => setOffloadAllowStripped(e.target.checked)}
                      />
                      <span>
                        单独确认：包含去元数据（stripped）副本（拉回 Drive 时仅能恢复无工作流副本）
                      </span>
                    </label>
                  </div>
                </div>
                <div className="actions">
                  <button
                    type="button"
                    className="button secondary small"
                    disabled={previewBusy}
                    onClick={() => void openPreview('outputs_offload_imgbed', {
                      include_favorited: offloadIncludeFav,
                      allow_stripped: offloadAllowStripped,
                      older_than_days: 0,
                    })}
                  >
                    <CloudOff size={13} aria-hidden />
                    预演图床托管释放
                  </button>
                </div>
              </div>
            </div>
          )}

          {/* Dimension tabs */}
          <div className={driveStyles.trashTabs}>
            <div className={styles.chipRow}>
              <button type="button" className={styles.chip} data-active={outputsTab === 'month'} onClick={() => setOutputsTab('month')}>
                按月份 ({outputsSummary.by_month.length})
              </button>
              <button type="button" className={styles.chip} data-active={outputsTab === 'workflow'} onClick={() => setOutputsTab('workflow')}>
                按工作流 ({outputsSummary.by_workflow.length})
              </button>
              <button type="button" className={styles.chip} data-active={outputsTab === 'subfolder'} onClick={() => setOutputsTab('subfolder')}>
                按子目录 ({outputsSummary.by_subfolder.length})
              </button>
              <button type="button" className={styles.chip} data-active={outputsTab === 'top50'} onClick={() => setOutputsTab('top50')}>
                Top 50 大文件 ({outputsSummary.top_largest.length})
              </button>
            </div>
            {canEdit && outputsTab === 'top50' && selectedOutputIds.size > 0 && (
              <button
                type="button"
                className="button danger small"
                disabled={previewBusy}
                onClick={() => void openPreview('outputs_by_selection', { file_ids: [...selectedOutputIds] })}
              >
                <Trash2 size={13} aria-hidden />
                预演清理所选 ({selectedOutputIds.size})
              </button>
            )}
          </div>

          {outputsTab === 'month' && (
            <div className={driveStyles.tableWrap}>
              <table className={driveStyles.itemTable}>
                <thead>
                  <tr>
                    <th>月份</th>
                    <th>文件数（图 / 视）</th>
                    <th>占用体积</th>
                  </tr>
                </thead>
                <tbody>
                  {outputsSummary.by_month.map((m) => (
                    <tr key={m.month}>
                      <td><strong>{m.month}</strong></td>
                      <td>{m.count}（图 {m.image_count} / 视 {m.video_count}）</td>
                      <td><strong>{formatStorageBytes(m.bytes)}</strong></td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}

          {outputsTab === 'workflow' && (
            <div className={driveStyles.tableWrap}>
              <table className={driveStyles.itemTable}>
                <thead>
                  <tr>
                    <th>来源工作流</th>
                    <th>作品数</th>
                    <th>占用体积</th>
                  </tr>
                </thead>
                <tbody>
                  {outputsSummary.by_workflow.map((w) => (
                    <tr key={w.workflow_key}>
                      <td><strong>{w.workflow_title}</strong></td>
                      <td>{w.count}</td>
                      <td><strong>{formatStorageBytes(w.bytes)}</strong></td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}

          {outputsTab === 'subfolder' && (
            <div className={driveStyles.tableWrap}>
              <table className={driveStyles.itemTable}>
                <thead>
                  <tr>
                    <th>子目录</th>
                    <th>作品数</th>
                    <th>占用体积</th>
                  </tr>
                </thead>
                <tbody>
                  {outputsSummary.by_subfolder.map((s) => (
                    <tr key={s.subfolder}>
                      <td className={driveStyles.pathCell}>{s.subfolder}</td>
                      <td>{s.count}</td>
                      <td><strong>{formatStorageBytes(s.bytes)}</strong></td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}

          {outputsTab === 'top50' && (
            <div className={driveStyles.tableWrap}>
              <table className={driveStyles.itemTable}>
                <thead>
                  <tr>
                    {canEdit && <th style={{ width: 32 }}>选</th>}
                    <th>文件</th>
                    <th>体积</th>
                    <th>属性</th>
                    <th>工作流</th>
                  </tr>
                </thead>
                <tbody>
                  {outputsSummary.top_largest.map((item) => (
                    <tr key={item.id}>
                      {canEdit && (
                        <td>
                          <input
                            type="checkbox"
                            aria-label={`选择大文件 ${item.filename}`}
                            checked={selectedOutputIds.has(item.id)}
                            onChange={() => toggleId(setSelectedOutputIds, item.id)}
                          />
                        </td>
                      )}
                      <td className={driveStyles.pathCell}>{item.path}</td>
                      <td><strong>{formatStorageBytes(item.size)}</strong></td>
                      <td>
                        {item.favorite && <span className="pill">已收藏</span>}{' '}
                        {item.imgbed_mode === 'original' && <span className="pill">图床原图</span>}
                        {item.imgbed_mode === 'stripped' && <span className="pill warn">图床 stripped</span>}
                      </td>
                      <td className="small muted">{item.workflow_title || '未归属'}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </section>
      )}

      {/* Module C: Studio Trash Management */}
      {overview && overview.connected && !error && (
        <section
          className={`${styles.card} ${driveStyles.sectionFocus}`}
          ref={trashSectionRef}
          aria-label="Studio 回收站"
        >
          <div className={styles.cardHead}>
            <h2>
              <Trash2 size={17} strokeWidth={1.6} aria-hidden />
              Studio 回收站（已验证归属）
            </h2>
            <div className={styles.cardAside}>
              {canEdit && cleanableItems.length > 0 && (
                <button
                  type="button"
                  className="button danger small"
                  disabled={previewBusy}
                  onClick={() => void openPreview('trash_empty', {}, 'permanent')}
                >
                  <Trash2 size={13} aria-hidden />
                  一键清空可清理文件 ({cleanableItems.length})
                </button>
              )}
              <a
                href="https://drive.google.com/drive/trash"
                target="_blank"
                rel="noreferrer"
                className="button ghost small"
              >
                <ExternalLink size={13} aria-hidden />
                Google Drive 网页回收站
              </a>
            </div>
          </div>

          <div className={driveStyles.trashTabs}>
            <div className={styles.chipRow}>
              <button
                type="button"
                className={styles.chip}
                data-active={trashTab === 'cleanable'}
                onClick={() => setTrashTab('cleanable')}
              >
                已核验可清空普通文件 ({trashSummary?.verified_cleanable_count ?? cleanableItems.length} · {formatStorageBytes(trashSummary?.verified_cleanable_quota_bytes ?? 0)})
              </button>
              <button
                type="button"
                className={styles.chip}
                data-active={trashTab === 'restricted'}
                onClick={() => setTrashTab('restricted')}
              >
                受限 / 不可自动清空 ({trashSummary?.restricted_count ?? restrictedItems.length})
              </button>
            </div>
            {canEdit && trashTab === 'cleanable' && selectedTrashIds.size > 0 && (
              <div className="actions">
                <button
                  type="button"
                  className="button secondary small"
                  disabled={previewBusy}
                  onClick={() => void openPreview('trash_restore', { file_ids: [...selectedTrashIds] }, 'trash')}
                >
                  <RotateCcw size={13} aria-hidden />
                  恢复所选 ({selectedTrashIds.size})
                </button>
                <button
                  type="button"
                  className="button danger small"
                  disabled={previewBusy}
                  onClick={() => void openPreview('trash_delete', { file_ids: [...selectedTrashIds] }, 'permanent')}
                >
                  <Trash2 size={13} aria-hidden />
                  永久删除所选 ({selectedTrashIds.size})
                </button>
              </div>
            )}
          </div>

          {trashSummary && ((trashSummary.unattributed_trash_bytes ?? 0) > 0 || trashSummary.truncated) && (
            <div className={driveStyles.noticeBanner} data-tone="info" role="status">
              <Info size={15} aria-hidden style={{ flex: 'none', marginTop: 2 }} />
              <span>
                {trashSummary.truncated
                  ? '回收站扫描达到分页上限，仅展示已拉取部分。'
                  : `另有约 ${formatStorageBytes(trashSummary.unattributed_trash_bytes)} 属于其他或未归类回收站占用。`}
                受 Google Drive 最小权限（drive.file）限制，非本应用创建或无法证明归属的回收站文件请前往 Google Drive 网页版回收站处理。
              </span>
            </div>
          )}

          {trashTab === 'cleanable' ? (
            cleanableItems.length === 0 ? (
              <p className="muted small">当前账号下没有已验证归属的可清空 Studio 回收站文件。</p>
            ) : (
              <div className={driveStyles.tableWrap}>
                <table className={driveStyles.itemTable}>
                  <thead>
                    <tr>
                      {canEdit && <th style={{ width: 32 }}>选</th>}
                      <th>文件路径 / 名称</th>
                      <th>体积 / 配额</th>
                      <th>时间</th>
                      <th>归属依据</th>
                      {canEdit && <th>操作</th>}
                    </tr>
                  </thead>
                  <tbody>
                    {cleanableItems.map((item) => {
                      const timeInfo = resolveTrashDisplayTime(item);
                      return (
                        <tr key={item.id}>
                          {canEdit && (
                            <td>
                              <input
                                type="checkbox"
                                aria-label={`选择回收站文件 ${item.name}`}
                                checked={selectedTrashIds.has(item.id)}
                                onChange={() => toggleId(setSelectedTrashIds, item.id)}
                              />
                            </td>
                          )}
                          <td className={driveStyles.pathCell}>{item.path || item.name}</td>
                          <td>
                            <strong>{formatStorageBytes(item.size)}</strong>
                            {item.quota_bytes !== item.size && (
                              <div className="muted small">计费 {formatStorageBytes(item.quota_bytes)}</div>
                            )}
                          </td>
                          <td>
                            <div className="small">{timeInfo.iso ? formatDateTime(timeInfo.iso) : '—'}</div>
                            <div className="muted small">{timeInfo.label}</div>
                          </td>
                          <td>
                            <span className="pill">
                              {item.proven_via === 'parent_chain' ? '目录归属' : 'Studio 索引'}
                            </span>
                          </td>
                          {canEdit && (
                            <td>
                              <div className="actions">
                                <button
                                  type="button"
                                  className="button ghost small"
                                  disabled={previewBusy}
                                  onClick={() => void openPreview('trash_restore', { file_ids: [item.id] }, 'trash')}
                                >
                                  恢复
                                </button>
                                <button
                                  type="button"
                                  className="button ghost small"
                                  disabled={previewBusy}
                                  onClick={() => void openPreview('trash_delete', { file_ids: [item.id] }, 'permanent')}
                                >
                                  删除
                                </button>
                              </div>
                            </td>
                          )}
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            )
          ) : restrictedItems.length === 0 ? (
            <p className="muted small">没有受限回收站项。</p>
          ) : (
            <div className={driveStyles.tableWrap}>
              <table className={driveStyles.itemTable}>
                <thead>
                  <tr>
                    <th>文件 / 文件夹</th>
                    <th>体积</th>
                    <th>时间</th>
                    <th>受限原因（只读）</th>
                  </tr>
                </thead>
                <tbody>
                  {restrictedItems.map((item) => {
                    const timeInfo = resolveTrashDisplayTime(item);
                    return (
                      <tr key={item.id}>
                        <td className={driveStyles.pathCell}>{item.path || item.name}</td>
                        <td>{formatStorageBytes(item.size)}</td>
                        <td>
                          <div className="small">{timeInfo.iso ? formatDateTime(timeInfo.iso) : '—'}</div>
                          <div className="muted small">{timeInfo.label}</div>
                        </td>
                        <td>
                          <span className={driveStyles.reasonBadge}>
                            {item.restricted_reason || '受限项，请前往 Google Drive 网页处理'}
                          </span>
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          )}
        </section>
      )}

      {/* Module D: Env Cache, Plugin Archives, Input Assets & Studio Other */}
      {overview && overview.connected && !error && miscData && miscData.connected && (
        <section
          className={`${styles.card} ${driveStyles.sectionFocus}`}
          ref={miscSectionRef}
          aria-label="原生缓存、输入素材与残留治理"
        >
          <div className={styles.cardHead}>
            <h2>
              <FolderArchive size={17} strokeWidth={1.6} aria-hidden />
              缓存、输入素材与残留（env-cache / plugins / input / studio_other）
            </h2>
            <div className={styles.cardAside}>
              {onOpenNativeWorkspace && (
                <button
                  type="button"
                  className="button ghost small"
                  onClick={onOpenNativeWorkspace}
                >
                  <ExternalLink size={13} aria-hidden />
                  打开原生工作区管理
                </button>
              )}
            </div>
          </div>

          {miscData.runtime_active && (
            <div className={driveStyles.noticeBanner} data-tone="warning" role="status">
              <AlertTriangle size={15} aria-hidden style={{ flex: 'none', marginTop: 2 }} />
              <span>
                在线运行保护：{miscData.runtime_protection_reason || '当前存在运行中的原生 ComfyUI 实例'}。为防影响正在使用的环境缓存、插件与参考素材，相关写操作需等待实例离线后执行。
              </span>
            </div>
          )}

          {/* env-cache & plugins/objects in-place offline cleanup */}
          <div style={{ display: 'grid', gap: 10 }}>
            <div className={driveStyles.bucketRow}>
              <div className={driveStyles.bucketName}>
                <strong>原生环境缓存（native-comfy/env-cache/）</strong>
                <span className="muted small">
                  {miscData.env_cache.count} 个文件 · {formatStorageBytes(miscData.env_cache.bytes)} · 复用工作区离线写锁，清空后下次启动执行冷构建。
                </span>
              </div>
              {canEdit && (
                <button
                  type="button"
                  className="button secondary small"
                  disabled={wsCleanupBusy || miscData.runtime_active || miscData.env_cache.count === 0}
                  onClick={() => requestWsCleanup('env_cache')}
                >
                  清空环境缓存
                </button>
              )}
            </div>

            <div className={driveStyles.bucketRow}>
              <div className={driveStyles.bucketName}>
                <strong>自定义节点归档（native-comfy/plugins/objects/）</strong>
                <span className="muted small">
                  {miscData.plugins.count} 个文件 · {formatStorageBytes(miscData.plugins.bytes)} · 仅清理未被引用的孤立归档（保留最近 3 版历史快照）。
                </span>
              </div>
              {canEdit && (
                <button
                  type="button"
                  className="button secondary small"
                  disabled={wsCleanupBusy || miscData.runtime_active || miscData.plugins.count === 0}
                  onClick={() => requestWsCleanup('orphan_plugins')}
                >
                  清理孤立插件归档
                </button>
              )}
            </div>
          </div>

          {/* native-comfy/input/ */}
          <details className="foldable" open={miscData.native_input.total_count > 0 && !compact}>
            <summary>
              原生上传参考素材 native-comfy/input/（{miscData.native_input.total_count} 个 · {formatStorageBytes(miscData.native_input.total_bytes)}）
            </summary>
            <div className="foldContent" style={{ display: 'grid', gap: 8 }}>
              {miscData.native_input.total_count === 0 ? (
                <p className="muted small">native-comfy/input/ 目录当前为空。</p>
              ) : (
                <>
                  {canEdit && (
                    <div className="actions">
                      <button
                        type="button"
                        className="button danger small"
                        disabled={previewBusy || miscData.runtime_active || selectedInputIds.size === 0}
                        title={miscData.runtime_active ? '请先停止原生 ComfyUI 实例再清理参考素材' : undefined}
                        onClick={() => void openPreview('native_input_cleanup', { file_ids: [...selectedInputIds] })}
                      >
                        <Trash2 size={13} aria-hidden />
                        预演清理所选素材 ({selectedInputIds.size})
                      </button>
                    </div>
                  )}
                  <div className={driveStyles.tableWrap}>
                    <table className={driveStyles.itemTable}>
                      <thead>
                        <tr>
                          {canEdit && <th style={{ width: 32 }}>选</th>}
                          <th>路径</th>
                          <th>大小</th>
                          <th>修改时间</th>
                        </tr>
                      </thead>
                      <tbody>
                        {miscData.native_input.items.slice(0, 60).map((f) => (
                          <tr key={f.id}>
                            {canEdit && (
                              <td>
                                <input
                                  type="checkbox"
                                  aria-label={`选择参考素材 ${f.path}`}
                                  disabled={miscData.runtime_active}
                                  checked={selectedInputIds.has(f.id)}
                                  onChange={() => toggleId(setSelectedInputIds, f.id)}
                                />
                              </td>
                            )}
                            <td className={driveStyles.pathCell}>{f.path}</td>
                            <td>{formatStorageBytes(f.size)}</td>
                            <td className="small muted">{f.modified_at ? formatDateTime(f.modified_at) : '—'}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </>
              )}
            </div>
          </details>

          {/* studio_other */}
          <details className="foldable" open={miscData.studio_other.total_count > 0 && !compact}>
            <summary>
              其他 Studio 残留目录 studio_other（{miscData.studio_other.total_count} 个 · {formatStorageBytes(miscData.studio_other.total_bytes)}）
            </summary>
            <div className="foldContent" style={{ display: 'grid', gap: 8 }}>
              {miscData.studio_other.total_count === 0 ? (
                <p className="muted small">没有检测到其他 Studio 残留文件。</p>
              ) : (
                <>
                  {miscData.studio_other.by_subdir.length > 0 && (
                    <div className={styles.chipRow}>
                      {miscData.studio_other.by_subdir.map((s) => (
                        <span key={s.sub_dir} className="pill">
                          {s.sub_dir}/ · {s.count} 文件 · {formatStorageBytes(s.bytes)}
                        </span>
                      ))}
                    </div>
                  )}
                  {canEdit && (
                    <div className="actions">
                      <button
                        type="button"
                        className="button danger small"
                        disabled={previewBusy || selectedOtherIds.size === 0}
                        onClick={() => void openPreview('studio_other_cleanup', { file_ids: [...selectedOtherIds] })}
                      >
                        <Trash2 size={13} aria-hidden />
                        预演清理所选残留 ({selectedOtherIds.size})
                      </button>
                    </div>
                  )}
                  <div className={driveStyles.tableWrap}>
                    <table className={driveStyles.itemTable}>
                      <thead>
                        <tr>
                          {canEdit && <th style={{ width: 32 }}>选</th>}
                          <th>路径</th>
                          <th>大小</th>
                          <th>修改时间</th>
                        </tr>
                      </thead>
                      <tbody>
                        {miscData.studio_other.items.slice(0, 60).map((f) => (
                          <tr key={f.id}>
                            {canEdit && (
                              <td>
                                <input
                                  type="checkbox"
                                  aria-label={`选择残留文件 ${f.path}`}
                                  checked={selectedOtherIds.has(f.id)}
                                  onChange={() => toggleId(setSelectedOtherIds, f.id)}
                                />
                              </td>
                            )}
                            <td className={driveStyles.pathCell}>{f.path}</td>
                            <td>{formatStorageBytes(f.size)}</td>
                            <td className="small muted">{f.modified_at ? formatDateTime(f.modified_at) : '—'}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </>
              )}
            </div>
          </details>
        </section>
      )}

      <DriveCleanupConfirmModal
        preview={pendingPreview}
        busy={executeBusy}
        repreviewBusy={repreviewBusy}
        error={modalError}
        onChangeDeleteMode={(nextMode) => void handleRepreview(nextMode)}
        onRepreview={() => void handleRepreview()}
        onConfirm={() => void handleConfirmExecute()}
        onCancel={() => {
          if (!executeBusy && !executeBusyRef.current) {
            setPendingPreview(null);
            setPendingRequest(null);
            setPendingIdempotencyKey('');
            setModalError('');
          }
        }}
      />

      <ConfirmDialog
        open={Boolean(pendingWsCleanup)}
        title={pendingWsCleanup?.kind === 'env_cache' ? '清空原生环境缓存？' : '清理孤立插件归档？'}
        description={
          pendingWsCleanup
            ? pendingWsCleanup.kind === 'env_cache'
              ? `目标账号「${pendingWsCleanup.accountLabel}」(${pendingWsCleanup.accountId}) · 当前 ${pendingWsCleanup.count} 个文件（${formatStorageBytes(pendingWsCleanup.bytes)}）。清空后下次启动原生 ComfyUI 将执行冷构建，确认继续？`
              : `目标账号「${pendingWsCleanup.accountLabel}」(${pendingWsCleanup.accountId}) · 当前插件目录共 ${pendingWsCleanup.count} 个文件（${formatStorageBytes(pendingWsCleanup.bytes)}）。将清理未被引用的孤立插件归档（保留最近 3 版历史快照），确认继续？`
            : ''
        }
        confirmLabel={pendingWsCleanup?.kind === 'env_cache' ? '确认清空环境缓存' : '确认清理孤立归档'}
        danger
        busy={wsCleanupBusy}
        error={wsCleanupError}
        onCancel={() => {
          if (!wsCleanupBusy && !wsCleanupBusyRef.current) {
            setPendingWsCleanup(null);
            setWsCleanupError('');
          }
        }}
        onConfirm={() => void handleConfirmWsCleanup()}
      />
    </div>
  );
}
