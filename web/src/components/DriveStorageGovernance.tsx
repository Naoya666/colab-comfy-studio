import { useCallback, useEffect, useMemo, useRef, useState, type ReactNode } from 'react';
import {
  AlertTriangle,
  ArrowLeftRight,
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
  X,
} from 'lucide-react';
import { isReferenceAnalysisIncomplete } from '../lib/drive-encryption-api';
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
  type QuotaBarSegment,
} from '../lib/drive-storage';
import type { StorageFocus } from '../lib/route-state';
import { formatDateTime } from '../lib/ui-helpers';
import type { DriveMigrationPreset, MigrationValidation } from '../lib/drive-account-migration-api';
import { DriveAccountMigrationWizard } from './DriveAccountMigrationWizard';
import { DriveCleanupConfirmModal } from './DriveCleanupConfirmModal';
import { ConfirmDialog } from './Feedback';
import { formatStorageBytes } from './LocalStorageGovernance';
import { Pager } from './ui';
import styles from '../gpu.module.css';
import driveStyles from './DriveStorageGovernance.module.css';

type GovernanceModuleTab = 'models' | 'outputs' | 'trash' | 'misc';
type ModelFilterChip = 'all_on_drive' | 'unreferenced' | 'unknown' | 'offloadable' | 'no_source';
type SelectionGroup = 'models' | 'wild' | 'outputs' | 'trash' | 'input' | 'other';

interface PendingCleanupRequest {
  action: DriveCleanupAction;
  delete_mode: DriveDeleteMode;
  params: Record<string, unknown>;
}

const QUOTA_SLOT_MAP: Record<QuotaBarSegment['key'], number | null> = {
  studio_active: 0,
  studio_trash: 3, // 斜纹填充，与本地存储/模型库堆叠条风格一致
  unclassified: 2,
  free: null,
};

function splitDisplayPath(raw: string): { title: string; dir: string } {
  const normalized = (raw || '').replace(/\\/g, '/').replace(/^\/+/, '');
  const idx = normalized.lastIndexOf('/');
  if (idx < 0) return { title: normalized || raw, dir: '' };
  return {
    title: normalized.slice(idx + 1) || normalized,
    dir: normalized.slice(0, idx + 1),
  };
}

function paginateItems<T>(items: T[], page: number, pageSize: number) {
  const total = items.length;
  const pages = Math.max(1, Math.ceil(total / pageSize));
  const safePage = Math.max(0, Math.min(page, pages - 1));
  const start = safePage * pageSize;
  const slice = items.slice(start, start + pageSize);
  return {
    items: slice,
    total,
    pages,
    page: safePage,
    from: total === 0 ? 0 : start + 1,
    to: Math.min(total, start + slice.length),
  };
}

function PaginationFooter({
  page,
  pages,
  from,
  to,
  total,
  onChange,
}: {
  page: number;
  pages: number;
  from: number;
  to: number;
  total: number;
  onChange: (nextPage: number) => void;
}) {
  if (total === 0) return null;
  if (pages <= 1) {
    return (
      <div className={driveStyles.paginationBar}>
        <span>共 {total} 项</span>
      </div>
    );
  }
  return (
    <div className={driveStyles.paginationBar}>
      <span>
        显示第 {from}–{to} 项 · 共 {total} 项
      </span>
      <Pager page={page} pages={pages} onChange={onChange} />
    </div>
  );
}

function SelectionToolbar({
  canEdit,
  pageIds,
  selectedIds,
  disabled = false,
  compact,
  onTogglePageAll,
  onClearSelection,
  desktopActions,
  totalCount,
}: {
  canEdit: boolean;
  pageIds: string[];
  selectedIds: Set<string>;
  disabled?: boolean;
  compact: boolean;
  onTogglePageAll: () => void;
  onClearSelection: () => void;
  desktopActions?: ReactNode;
  totalCount: number;
}) {
  const allPageSelected = pageIds.length > 0 && pageIds.every((id) => selectedIds.has(id));
  if (!canEdit && totalCount === 0) return null;
  return (
    <div className={driveStyles.listToolbar}>
      {canEdit ? (
        <label className={driveStyles.selectAllLabel}>
          <input
            type="checkbox"
            disabled={disabled || pageIds.length === 0}
            checked={allPageSelected}
            onChange={onTogglePageAll}
          />
          <span>
            {allPageSelected ? '取消本页全选' : '全选本页'}
            {selectedIds.size > 0 ? `（已选 ${selectedIds.size}）` : ''}
          </span>
        </label>
      ) : (
        <span className="muted small">共 {totalCount} 项</span>
      )}
      <div className={driveStyles.toolbarRight}>
        {canEdit && selectedIds.size > 0 && (
          <>
            {!compact && desktopActions}
            <button
              type="button"
              className="button ghost small"
              onClick={onClearSelection}
            >
              清空选择
            </button>
          </>
        )}
        {(!canEdit || selectedIds.size === 0) && (
          <span className="muted small">共 {totalCount} 项</span>
        )}
      </div>
    </div>
  );
}

export function DriveStorageGovernance({
  canEdit,
  compact = false,
  focus,
  onOpenAccounts,
  onOpenNativeWorkspace,
  onOpenGallery,
  onOpenModels,
  onOpenDatasets,
  onOpenAccountMigration,
}: {
  canEdit: boolean;
  compact?: boolean;
  focus?: StorageFocus;
  onOpenAccounts?: () => void;
  onOpenNativeWorkspace?: (validation?: MigrationValidation) => void;
  onOpenGallery?: () => void;
  onOpenModels?: () => void;
  onOpenDatasets?: () => void;
  onOpenAccountMigration?: (opts?: { sourceAccountId?: string; preset?: DriveMigrationPreset }) => void;
}) {
  const [localWizardOpen, setLocalWizardOpen] = useState(false);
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

  const [activeModule, setActiveModule] = useState<GovernanceModuleTab>(focus ?? 'models');
  const [trashTab, setTrashTab] = useState<'cleanable' | 'restricted'>('cleanable');
  const [bucketsOpen, setBucketsOpen] = useState(!compact);
  const [modelFilter, setModelFilter] = useState<ModelFilterChip>('all_on_drive');
  const [outputsTab, setOutputsTab] = useState<'month' | 'workflow' | 'subfolder' | 'top50'>('month');
  const [outputAgeDays, setOutputAgeDays] = useState<number>(30);
  const [outputMediaType, setOutputMediaType] = useState<'all' | 'image' | 'video'>('all');
  const [offloadIncludeFav, setOffloadIncludeFav] = useState(false);
  const [offloadAllowStripped, setOffloadAllowStripped] = useState(false);

  // Pagination state per list
  const [modelPage, setModelPage] = useState(0);
  const [wildPage, setWildPage] = useState(0);
  const [outputsPage, setOutputsPage] = useState(0);
  const [trashPage, setTrashPage] = useState(0);
  const [inputPage, setInputPage] = useState(0);
  const [otherPage, setOtherPage] = useState(0);

  // Selection sets
  const [selectedModelIds, setSelectedModelIds] = useState<Set<string>>(() => new Set());
  const [selectedWildIds, setSelectedWildIds] = useState<Set<string>>(() => new Set());
  const [selectedOutputIds, setSelectedOutputIds] = useState<Set<string>>(() => new Set());
  const [selectedInputIds, setSelectedInputIds] = useState<Set<string>>(() => new Set());
  const [selectedOtherIds, setSelectedOtherIds] = useState<Set<string>>(() => new Set());
  const [selectedTrashIds, setSelectedTrashIds] = useState<Set<string>>(() => new Set());
  const [lastBatchGroup, setLastBatchGroup] = useState<SelectionGroup>('models');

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
  const moduleAnchorRef = useRef<HTMLDivElement | null>(null);

  const pageSize = compact ? 10 : 15;

  useEffect(() => () => {
    loadSeqRef.current += 1;
    loadAbortRef.current?.abort();
    loadAbortRef.current = null;
  }, []);

  const resetPages = useCallback(() => {
    setModelPage(0);
    setWildPage(0);
    setOutputsPage(0);
    setTrashPage(0);
    setInputPage(0);
    setOtherPage(0);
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
        resetPages();
        if (!accountId && ov.account_id) {
          setSelectedAccountId(ov.account_id);
        }
        return true;
      } catch (cause) {
        if (signal.aborted || seq !== loadSeqRef.current) return false;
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
    [resetPages],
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
        const visibleAccounts = acctRes.accounts.filter((a) => !a.archived);
        setAccountsData({ ...acctRes, accounts: visibleAccounts });
        const recommendedVisible = visibleAccounts.some((a) => a.account_id === acctRes.recommended_account_id)
          ? acctRes.recommended_account_id
          : null;
        const initialId = recommendedVisible || visibleAccounts[0]?.account_id || '';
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
    if (!focus) return;
    setActiveModule(focus);
    if (!loading && moduleAnchorRef.current) {
      moduleAnchorRef.current.scrollIntoView({ behavior: 'smooth', block: 'start' });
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

  const jumpToModule = (mod: GovernanceModuleTab, opts?: { modelFilter?: ModelFilterChip }) => {
    setActiveModule(mod);
    if (opts?.modelFilter) {
      setModelFilter(opts.modelFilter);
      setModelPage(0);
    }
    requestAnimationFrame(() => {
      moduleAnchorRef.current?.scrollIntoView({ behavior: 'smooth', block: 'start' });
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
  const activeNonZeroCategories = useMemo(
    () => categories.filter((c) => c.key !== 'studio_trash' && c.bytes > 0),
    [categories],
  );
  const trashSummary = trashData?.summary || overview?.trash_summary;
  const diag = overview?.diagnostics;

  const cleanableItems = trashData?.cleanable || [];
  const restrictedItems = trashData?.restricted || [];
  const wildFiles = modelsData?.models_other || [];
  const modelSummary = modelsData?.summary;
  const refAnalysisIncomplete = isReferenceAnalysisIncomplete(modelsData?.reference_scan);
  const missingKeyIds = modelsData?.reference_scan?.missing_key_ids || [];

  const filteredModels = useMemo(() => {
    const all = (modelsData?.models || []).filter((m) => Boolean(m.drive_file_id));
    if (modelFilter === 'unreferenced') return all.filter((m) => m.reference_state === 'unreferenced');
    if (modelFilter === 'unknown') return all.filter((m) => m.reference_state === 'unknown');
    if (modelFilter === 'offloadable') return all.filter((m) => m.can_offload_remote);
    if (modelFilter === 'no_source') return all.filter((m) => !m.has_external_source);
    return all;
  }, [modelsData, modelFilter]);

  const toggleId = (
    setter: React.Dispatch<React.SetStateAction<Set<string>>>,
    id: string,
    group: SelectionGroup,
  ) => {
    setLastBatchGroup(group);
    setter((prev) => {
      const next = new Set(prev);
      if (next.has(id)) next.delete(id);
      else next.add(id);
      return next;
    });
  };

  const togglePageAll = (
    setter: React.Dispatch<React.SetStateAction<Set<string>>>,
    pageIds: string[],
    group: SelectionGroup,
  ) => {
    setLastBatchGroup(group);
    setter((prev) => {
      const next = new Set(prev);
      const allSelected = pageIds.length > 0 && pageIds.every((id) => next.has(id));
      if (allSelected) {
        for (const id of pageIds) next.delete(id);
      } else {
        for (const id of pageIds) next.add(id);
      }
      return next;
    });
  };

  // Paginated views
  const pagedModels = useMemo(
    () => paginateItems(filteredModels, modelPage, pageSize),
    [filteredModels, modelPage, pageSize],
  );
  const pagedWild = useMemo(
    () => paginateItems(wildFiles, wildPage, pageSize),
    [wildFiles, wildPage, pageSize],
  );
  const pagedMonths = useMemo(
    () => paginateItems(outputsSummary?.by_month || [], outputsPage, pageSize),
    [outputsSummary, outputsPage, pageSize],
  );
  const pagedWorkflows = useMemo(
    () => paginateItems(outputsSummary?.by_workflow || [], outputsPage, pageSize),
    [outputsSummary, outputsPage, pageSize],
  );
  const pagedSubfolders = useMemo(
    () => paginateItems(outputsSummary?.by_subfolder || [], outputsPage, pageSize),
    [outputsSummary, outputsPage, pageSize],
  );
  const pagedTopOutputs = useMemo(
    () => paginateItems(outputsSummary?.top_largest || [], outputsPage, pageSize),
    [outputsSummary, outputsPage, pageSize],
  );
  const pagedCleanableTrash = useMemo(
    () => paginateItems(cleanableItems, trashPage, pageSize),
    [cleanableItems, trashPage, pageSize],
  );
  const pagedRestrictedTrash = useMemo(
    () => paginateItems(restrictedItems, trashPage, pageSize),
    [restrictedItems, trashPage, pageSize],
  );
  const pagedInputs = useMemo(
    () => paginateItems(miscData?.native_input.items || [], inputPage, pageSize),
    [miscData, inputPage, pageSize],
  );
  const pagedOthers = useMemo(
    () => paginateItems(miscData?.studio_other.items || [], otherPage, pageSize),
    [miscData, otherPage, pageSize],
  );

  // Module tab badges
  const modelsBadge = modelSummary?.on_drive_count ?? 0;
  const outputsBadge = outputsSummary?.totals.drive_count ?? diag?.native_outputs_count ?? 0;
  const trashBadge =
    (trashSummary?.verified_cleanable_count ?? cleanableItems.length) +
    (trashSummary?.restricted_count ?? restrictedItems.length);
  const miscBadge =
    (miscData?.env_cache.count ?? 0) +
    (miscData?.plugins.count ?? 0) +
    (miscData?.native_input.total_count ?? 0) +
    (miscData?.studio_other.total_count ?? 0);

  // Mobile sticky batch bar resolution (only for active module)
  const activeMobileBatch = useMemo(() => {
    if (!compact || !canEdit || !overview?.connected || Boolean(error)) return null;
    const candidates: Array<{
      group: SelectionGroup;
      module: GovernanceModuleTab;
      count: number;
      label: string;
      onClear: () => void;
      actions: ReactNode;
    }> = [
      {
        group: 'models',
        module: 'models',
        count: selectedModelIds.size,
        label: `已选 ${selectedModelIds.size} 个模型`,
        onClear: () => setSelectedModelIds(new Set()),
        actions: (
          <>
            <button
              type="button"
              className="button secondary small"
              disabled={previewBusy}
              onClick={() => void openPreview('models_offload_remote', { model_ids: [...selectedModelIds] })}
            >
              <CloudOff size={13} aria-hidden />
              转云端
            </button>
            <button
              type="button"
              className="button danger small"
              disabled={previewBusy}
              onClick={() => void openPreview('models_delete', { model_ids: [...selectedModelIds], confirm_references: true })}
            >
              <Trash2 size={13} aria-hidden />
              删除
            </button>
          </>
        ),
      },
      {
        group: 'wild',
        module: 'models',
        count: selectedWildIds.size,
        label: `已选 ${selectedWildIds.size} 个野文件`,
        onClear: () => setSelectedWildIds(new Set()),
        actions: (
          <button
            type="button"
            className="button danger small"
            disabled={previewBusy}
            onClick={() => void openPreview('models_other_cleanup', { file_ids: [...selectedWildIds] })}
          >
            <Trash2 size={13} aria-hidden />
            清理野文件
          </button>
        ),
      },
      {
        group: 'outputs',
        module: 'outputs',
        count: outputsTab === 'top50' ? selectedOutputIds.size : 0,
        label: `已选 ${selectedOutputIds.size} 个大文件`,
        onClear: () => setSelectedOutputIds(new Set()),
        actions: (
          <button
            type="button"
            className="button danger small"
            disabled={previewBusy}
            onClick={() => void openPreview('outputs_by_selection', { file_ids: [...selectedOutputIds] })}
          >
            <Trash2 size={13} aria-hidden />
            预演清理
          </button>
        ),
      },
      {
        group: 'trash',
        module: 'trash',
        count: trashTab === 'cleanable' ? selectedTrashIds.size : 0,
        label: `已选 ${selectedTrashIds.size} 项回收站`,
        onClear: () => setSelectedTrashIds(new Set()),
        actions: (
          <>
            <button
              type="button"
              className="button secondary small"
              disabled={previewBusy}
              onClick={() => void openPreview('trash_restore', { file_ids: [...selectedTrashIds] }, 'trash')}
            >
              <RotateCcw size={13} aria-hidden />
              恢复
            </button>
            <button
              type="button"
              className="button danger small"
              disabled={previewBusy}
              onClick={() => void openPreview('trash_delete', { file_ids: [...selectedTrashIds] }, 'permanent')}
            >
              <Trash2 size={13} aria-hidden />
              永久删除
            </button>
          </>
        ),
      },
      {
        group: 'input',
        module: 'misc',
        count: selectedInputIds.size,
        label: `已选 ${selectedInputIds.size} 个素材`,
        onClear: () => setSelectedInputIds(new Set()),
        actions: (
          <button
            type="button"
            className="button danger small"
            disabled={previewBusy || Boolean(miscData?.runtime_active)}
            onClick={() => void openPreview('native_input_cleanup', { file_ids: [...selectedInputIds] })}
          >
            <Trash2 size={13} aria-hidden />
            预演清理
          </button>
        ),
      },
      {
        group: 'other',
        module: 'misc',
        count: selectedOtherIds.size,
        label: `已选 ${selectedOtherIds.size} 个残留`,
        onClear: () => setSelectedOtherIds(new Set()),
        actions: (
          <button
            type="button"
            className="button danger small"
            disabled={previewBusy}
            onClick={() => void openPreview('studio_other_cleanup', { file_ids: [...selectedOtherIds] })}
          >
            <Trash2 size={13} aria-hidden />
            预演清理
          </button>
        ),
      },
    ];
    const inModule = candidates.filter((c) => c.module === activeModule && c.count > 0);
    if (inModule.length === 0) return null;
    return inModule.find((c) => c.group === lastBatchGroup) || inModule[0];
  }, [
    compact,
    canEdit,
    overview?.connected,
    error,
    activeModule,
    lastBatchGroup,
    selectedModelIds,
    selectedWildIds,
    selectedOutputIds,
    selectedTrashIds,
    selectedInputIds,
    selectedOtherIds,
    outputsTab,
    trashTab,
    previewBusy,
    miscData?.runtime_active,
  ]);

  const outputsTotalDriveBytes = outputsSummary?.totals.drive_bytes || 0;

  return (
    <div
      className={`${driveStyles.wrap} ${activeMobileBatch ? driveStyles.wrapHasBatchBar : ''}`}
      aria-label="Google Drive 存储空间治理中心"
    >
      {/* Top Overview & Quota Card */}
      <section className={`${styles.card} ${driveStyles.sectionFocus}`} ref={overviewSectionRef}>
        <div className={styles.cardHead}>
          <h2>
            <Cloud size={17} strokeWidth={1.6} aria-hidden />
            Google Drive 存储治理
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
            {canEdit && (
              <button
                type="button"
                className="button secondary small"
                style={{ flex: 'none' }}
                onClick={() => {
                  if (onOpenAccountMigration) {
                    onOpenAccountMigration({ sourceAccountId: selectedAccountId || undefined });
                  } else {
                    setLocalWizardOpen(true);
                  }
                }}
              >
                <ArrowLeftRight size={13} aria-hidden />
                跨账号搬家
              </button>
            )}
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
            {/* Block 1: Monochrome Quota Stacked Bar (aligned with LocalStorage & ModelStorageBreakdown) */}
            {quotaModel.hasLimit && (
              <div className={styles.storageBlock}>
                <div className={styles.storageRowHead}>
                  <span className="small">账号总配额</span>
                  <span className={`small ${driveStyles.quotaHeaderRight}`}>
                    <span>
                      已用 <strong>{formatStorageBytes(quotaModel.totalUsage)}</strong> / {formatStorageBytes(quotaModel.limit)}
                      {quotaModel.usagePercent != null ? ` (${quotaModel.usagePercent.toFixed(1)}%)` : ''}
                      {' · '}剩余 <strong>{formatStorageBytes(quotaModel.freeBytes)}</strong>
                    </span>
                    {quotaModel.tone !== 'normal' && (
                      <span className={`pill ${quotaModel.tone === 'danger' ? 'danger' : 'warn'}`}>
                        {quotaModel.tone === 'danger' ? '配额紧张' : '配额预警'}
                      </span>
                    )}
                  </span>
                </div>

                <div className={styles.stackedBar} role="img" aria-label="Google Drive 配额分段占用条">
                  {quotaModel.segments.map((seg) => {
                    const slot = QUOTA_SLOT_MAP[seg.key];
                    if (slot == null || seg.percent <= 0) return null;
                    return (
                      <span
                        key={seg.key}
                        className={styles.stackedSeg}
                        data-slot={slot}
                        style={{ width: `${Math.max(seg.percent, 1.2)}%` }}
                        title={`${seg.label}：${formatStorageBytes(seg.bytes)}（${seg.percent.toFixed(1)}%）`}
                      />
                    );
                  })}
                </div>

                <div className={styles.legendGrid}>
                  {quotaModel.segments.map((seg) => {
                    const slot = QUOTA_SLOT_MAP[seg.key];
                    return (
                      <span key={seg.key} className={styles.legendChip}>
                        {slot != null ? (
                          <i className={styles.legendDot} data-slot={slot} aria-hidden />
                        ) : (
                          <i className={driveStyles.legendDotFree} aria-hidden />
                        )}
                        <span>{seg.label}</span>
                        <small>{formatStorageBytes(seg.bytes)} · {seg.percent.toFixed(0)}%</small>
                      </span>
                    );
                  })}
                </div>

                <div className={driveStyles.quotaSubRow}>
                  <span>Drive 占用（含回收站）<strong>{formatStorageBytes(quotaModel.driveUsage)}</strong></span>
                  {quotaModel.otherServicesBytes != null && quotaModel.otherServicesBytes > 0 && (
                    <span>其他 Google 服务 <strong>{formatStorageBytes(quotaModel.otherServicesBytes)}</strong></span>
                  )}
                  <span>Drive 回收站总计 <strong>{formatStorageBytes(overview.quota?.usage_in_drive_trash)}</strong></span>
                </div>
              </div>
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

            {/* 2×2 (mobile) / 4-col (desktop) Quick Diagnostic Cards */}
            {diag && (
              <div className={driveStyles.diagGrid} aria-label="空间快捷诊断">
                <button
                  type="button"
                  className={driveStyles.diagCard}
                  data-active={activeModule === 'trash'}
                  onClick={() => jumpToModule('trash')}
                >
                  <span className={driveStyles.diagLabel}>Studio 回收站（可清空）</span>
                  <span className={driveStyles.diagValue}>{formatStorageBytes(diag.cleanable_trash_quota_bytes)}</span>
                  <span className={driveStyles.diagSub}>{diag.cleanable_trash_count} 个已核验普通文件</span>
                </button>
                <button
                  type="button"
                  className={driveStyles.diagCard}
                  data-active={activeModule === 'models'}
                  onClick={() => jumpToModule('models', { modelFilter: refAnalysisIncomplete ? 'unknown' : 'unreferenced' })}
                >
                  <span className={driveStyles.diagLabel}>确认无引用闲置模型</span>
                  <span className={driveStyles.diagValue}>
                    {refAnalysisIncomplete ? '引用分析不完整' : formatStorageBytes(modelSummary?.unreferenced_bytes ?? 0)}
                  </span>
                  <span className={driveStyles.diagSub}>
                    {refAnalysisIncomplete
                      ? `未知引用 ${modelSummary?.unknown_ref_count ?? 0} 个 · 已暂停按未引用清理`
                      : `${modelSummary?.unreferenced_count ?? 0} 个 · 可转云端 ${modelSummary?.offloadable_count ?? 0} 个`}
                  </span>
                </button>
                <button
                  type="button"
                  className={driveStyles.diagCard}
                  data-active={activeModule === 'outputs'}
                  onClick={() => jumpToModule('outputs')}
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
                  data-active={activeModule === 'misc'}
                  onClick={() => jumpToModule('misc')}
                >
                  <span className={driveStyles.diagLabel}>环境缓存 + 插件归档</span>
                  <span className={driveStyles.diagValue}>{formatStorageBytes(diag.env_and_plugins_bytes)}</span>
                  <span className={driveStyles.diagSub}>{diag.env_and_plugins_count} 个文件</span>
                </button>
              </div>
            )}

            {/* Block 2: AI-Studio 9-bucket monochrome bar + foldable list (matching LocalStorageGovernance) */}
            <div className={styles.storageBlock}>
              <div className={styles.storageRowHead}>
                <span className="small">AI-Studio 活跃目录合计</span>
                <span className="small">
                  <strong>{formatStorageBytes(overview.studio_total_bytes)}</strong> · {overview.studio_file_count} 个文件
                </span>
              </div>

              {overview.studio_total_bytes > 0 && activeNonZeroCategories.length > 0 && (
                <div className={styles.stackedBar} role="img" aria-label="AI-Studio 目录按类别空间分布条">
                  {activeNonZeroCategories.map((cat, idx) => {
                    const pct = (cat.bytes / overview.studio_total_bytes) * 100;
                    return (
                      <span
                        key={cat.key}
                        className={styles.stackedSeg}
                        data-slot={idx % 6}
                        style={{ width: `${Math.max(pct, 1.5)}%` }}
                        title={`${cat.label}：${formatStorageBytes(cat.bytes)}（${cat.count} 文件，${pct.toFixed(1)}%）`}
                      />
                    );
                  })}
                </div>
              )}

              <details
                className="foldable"
                open={bucketsOpen}
                onToggle={(e) => setBucketsOpen(e.currentTarget.open)}
              >
                <summary>
                  空间分类明细（{categories.length} 项）
                </summary>
                <div className="foldContent">
                  <ul className={styles.driveBreakdownList}>
                    {categories.map((cat, idx) => {
                      const isTrash = cat.key === 'studio_trash';
                      const denom = overview.studio_total_bytes > 0 ? overview.studio_total_bytes : 1;
                      const pct = isTrash ? null : (cat.bytes / denom) * 100;
                      const quotaDiff = cat.quota_bytes !== cat.bytes;
                      const activeIdx = activeNonZeroCategories.findIndex((c) => c.key === cat.key);
                      const slot = isTrash ? 3 : (activeIdx >= 0 ? activeIdx % 6 : idx % 6);
                      return (
                        <li key={cat.key} className={styles.driveBreakdownRow}>
                          <div className={styles.driveBreakdownName}>
                            <i className={styles.legendDot} data-slot={slot} aria-hidden />
                            <div>
                              <strong>{cat.label}</strong>
                              <small className="muted">{cat.description}</small>
                            </div>
                          </div>
                          <div className={styles.driveBreakdownMetric}>
                            <strong>{formatStorageBytes(cat.bytes)}</strong>
                            <small className="muted">
                              {cat.count} 文件
                              {pct != null ? ` · ${pct.toFixed(1)}%` : ' · 独立计费'}
                              {quotaDiff ? ` · 计费 ${formatStorageBytes(cat.quota_bytes)}` : ''}
                            </small>
                          </div>
                        </li>
                      );
                    })}
                  </ul>
                </div>
              </details>
            </div>
          </div>
        )}
      </section>

      {/* Unified 4-Module Tabs (both Desktop & Mobile) */}
      {overview && overview.connected && !error && (
        <div ref={moduleAnchorRef} className={driveStyles.sectionFocus}>
          <div className={driveStyles.moduleTabBar} role="tablist" aria-label="Drive 空间治理模块切换">
            <button
              type="button"
              role="tab"
              aria-selected={activeModule === 'models'}
              className={driveStyles.moduleTab}
              data-active={activeModule === 'models'}
              onClick={() => setActiveModule('models')}
            >
              <span className={driveStyles.moduleTabLabelRow}>
                <Boxes size={15} strokeWidth={1.6} aria-hidden />
                <span>模型</span>
              </span>
              <span className={driveStyles.moduleTabBadge}>{modelsBadge}</span>
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={activeModule === 'outputs'}
              className={driveStyles.moduleTab}
              data-active={activeModule === 'outputs'}
              onClick={() => setActiveModule('outputs')}
            >
              <span className={driveStyles.moduleTabLabelRow}>
                <ImageIcon size={15} strokeWidth={1.6} aria-hidden />
                <span>作品</span>
              </span>
              <span className={driveStyles.moduleTabBadge}>{outputsBadge}</span>
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={activeModule === 'trash'}
              className={driveStyles.moduleTab}
              data-active={activeModule === 'trash'}
              onClick={() => setActiveModule('trash')}
            >
              <span className={driveStyles.moduleTabLabelRow}>
                <Trash2 size={15} strokeWidth={1.6} aria-hidden />
                <span>回收站</span>
              </span>
              <span className={driveStyles.moduleTabBadge}>{trashBadge}</span>
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={activeModule === 'misc'}
              className={driveStyles.moduleTab}
              data-active={activeModule === 'misc'}
              onClick={() => setActiveModule('misc')}
            >
              <span className={driveStyles.moduleTabLabelRow}>
                <FolderArchive size={15} strokeWidth={1.6} aria-hidden />
                <span>{compact ? '缓存残留' : '缓存与残留'}</span>
              </span>
              <span className={driveStyles.moduleTabBadge}>{miscBadge}</span>
            </button>
          </div>
        </div>
      )}

      {/* Module A: Model Weights Governance */}
      {overview && overview.connected && !error && activeModule === 'models' && (
        <section className={styles.card} aria-label="模型权重空间治理">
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

          {!modelsData ? (
            <p className="muted small">暂未获取到模型治理数据，请点击上方「刷新扫描」重试。</p>
          ) : (
            <>
              {refAnalysisIncomplete && (
                <div className={driveStyles.noticeBanner} data-tone="warning" role="status">
                  <AlertTriangle size={15} aria-hidden style={{ flex: 'none', marginTop: 2 }} />
                  <div>
                    <strong>引用分析不完整，已禁用按「未引用」批量清理模型</strong>
                    <p className="small" style={{ margin: '2px 0 0' }}>
                      引用状态未完全确认（{modelsData.reference_scan.unknown_reason || '存在缺钥、损坏、冲突或未完成索引的工作流'}）。未命中引用的模型已标为「引用未知」，绝不归入「确认无引用」快捷筛选。
                    </p>
                    {missingKeyIds.length > 0 && (
                      <p className="small" style={{ margin: '4px 0 0' }}>
                        缺失密钥指纹：{missingKeyIds.map((kid) => kid.slice(0, 12)).join(', ')}（请先在「设置 → Google Drive 客户端加密」导入对应备份密钥后重新扫描）
                      </p>
                    )}
                  </div>
                </div>
              )}

              <div className={driveStyles.filterRow}>
                <div className={driveStyles.chipScroll}>
                  <button
                    type="button"
                    className={styles.chip}
                    data-active={modelFilter === 'all_on_drive'}
                    onClick={() => { setModelFilter('all_on_drive'); setModelPage(0); }}
                  >
                    全部已落盘 ({modelSummary?.on_drive_count ?? 0})
                  </button>
                  <button
                    type="button"
                    className={styles.chip}
                    data-active={modelFilter === 'unreferenced'}
                    disabled={refAnalysisIncomplete}
                    title={refAnalysisIncomplete ? '工作流引用分析不完整，已禁用按「确认无引用」筛选与批量清理' : undefined}
                    onClick={() => { setModelFilter('unreferenced'); setModelPage(0); }}
                  >
                    确认无引用 ({modelSummary?.unreferenced_count ?? 0})
                  </button>
                  <button
                    type="button"
                    className={styles.chip}
                    data-active={modelFilter === 'unknown'}
                    onClick={() => { setModelFilter('unknown'); setModelPage(0); }}
                  >
                    引用未知 ({modelSummary?.unknown_ref_count ?? 0})
                  </button>
                  <button
                    type="button"
                    className={styles.chip}
                    data-active={modelFilter === 'offloadable'}
                    onClick={() => { setModelFilter('offloadable'); setModelPage(0); }}
                  >
                    可转云端引用 ({modelSummary?.offloadable_count ?? 0})
                  </button>
                  <button
                    type="button"
                    className={styles.chip}
                    data-active={modelFilter === 'no_source'}
                    onClick={() => { setModelFilter('no_source'); setModelPage(0); }}
                  >
                    无外部来源
                  </button>
                </div>
                {canEdit && (
                  <button
                    type="button"
                    className="button secondary small"
                    disabled={previewBusy || refAnalysisIncomplete || (modelSummary?.unreferenced_count ?? 0) === 0}
                    title={
                      refAnalysisIncomplete
                        ? `引用分析不完整（${modelsData.reference_scan.unknown_reason || '存在不可读工作流'}），已禁用按「未引用」批量清理`
                        : '预演清理所有确认无引用的模型权重'
                    }
                    onClick={() => void openPreview('models_delete', { only_unreferenced: true })}
                  >
                    <Trash2 size={13} aria-hidden />
                    批量清理未引用模型 ({refAnalysisIncomplete ? '已禁用' : (modelSummary?.unreferenced_count ?? 0)})
                  </button>
                )}
              </div>

              {filteredModels.length === 0 ? (
                <p className="muted small">当前筛选条件下没有模型权重文件。</p>
              ) : (
                <>
                  <SelectionToolbar
                    canEdit={canEdit}
                    compact={compact}
                    pageIds={pagedModels.items.map((m) => m.id)}
                    selectedIds={selectedModelIds}
                    totalCount={pagedModels.total}
                    onTogglePageAll={() => togglePageAll(setSelectedModelIds, pagedModels.items.map((m) => m.id), 'models')}
                    onClearSelection={() => setSelectedModelIds(new Set())}
                    desktopActions={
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
                    }
                  />

                  {compact ? (
                    <div className={driveStyles.cardList}>
                      {pagedModels.items.map((m) => {
                        const checked = selectedModelIds.has(m.id);
                        return (
                          <article key={m.id} className={driveStyles.itemCard} data-selected={checked}>
                            <div className={driveStyles.itemCardTop}>
                              {canEdit && (
                                <label className={driveStyles.itemCardCheck}>
                                  <input
                                    type="checkbox"
                                    aria-label={`选择模型 ${m.display_name}`}
                                    checked={checked}
                                    onChange={() => toggleId(setSelectedModelIds, m.id, 'models')}
                                  />
                                </label>
                              )}
                              <div className={driveStyles.itemCardMain}>
                                <div className={driveStyles.itemCardTitle} title={m.display_name}>
                                  {m.display_name}
                                </div>
                                <div className={driveStyles.itemCardPath} title={m.filename}>
                                  {m.model_type} · {m.filename}
                                </div>
                              </div>
                              <div className={driveStyles.itemCardSize}>
                                <strong>{formatStorageBytes(m.size)}</strong>
                              </div>
                            </div>
                            <div className={driveStyles.itemCardMeta}>
                              {m.reference_state === 'referenced' ? (
                                <span className="pill">活跃引用 {m.reference_count}</span>
                              ) : m.reference_state === 'unreferenced' ? (
                                <span className="pill">确认无引用</span>
                              ) : (
                                <span className="pill warn" title={m.reference_unknown_reason || undefined}>引用未知</span>
                              )}
                              <span className="pill">
                                {m.has_external_source ? '可用外链' : '无外链'}
                              </span>
                            </div>
                            {canEdit && (
                              <div className={driveStyles.itemCardFoot}>
                                <span className={driveStyles.itemCardFootInfo}>
                                  {m.can_offload_remote
                                    ? '可释放 Drive 文件并保留远端引用'
                                    : m.offload_blocked_reason || '暂不可转为云端引用'}
                                </span>
                                <div className={driveStyles.itemCardActions}>
                                  <button
                                    type="button"
                                    className="button secondary small"
                                    disabled={previewBusy || !m.can_offload_remote}
                                    title={m.offload_blocked_reason || '释放 Drive 文件并保留模型库条目转为 remote_only'}
                                    onClick={() => void openPreview('models_offload_remote', { model_ids: [m.id] })}
                                  >
                                    <CloudOff size={12} aria-hidden />
                                    转云端引用
                                  </button>
                                </div>
                              </div>
                            )}
                          </article>
                        );
                      })}
                    </div>
                  ) : (
                    <div className={driveStyles.tableWrap}>
                      <table className={driveStyles.itemTable}>
                        <thead>
                          <tr>
                            {canEdit && <th className={driveStyles.colCheck}>选</th>}
                            <th className={driveStyles.colName}>模型名称 / 类型</th>
                            <th className={driveStyles.colNum}>大小</th>
                            <th className={driveStyles.colCompact}>引用状态</th>
                            <th className={driveStyles.colCompact}>外部来源</th>
                            {canEdit && <th className={driveStyles.colActions}>操作</th>}
                          </tr>
                        </thead>
                        <tbody>
                          {pagedModels.items.map((m) => {
                            const checked = selectedModelIds.has(m.id);
                            return (
                              <tr key={m.id}>
                                {canEdit && (
                                  <td className={driveStyles.colCheck}>
                                    <input
                                      type="checkbox"
                                      aria-label={`选择模型 ${m.display_name}`}
                                      checked={checked}
                                      onChange={() => toggleId(setSelectedModelIds, m.id, 'models')}
                                    />
                                  </td>
                                )}
                                <td className={driveStyles.colName}>
                                  <strong>{m.display_name}</strong>
                                  <div className={driveStyles.monoSub}>
                                    {m.model_type} · {m.filename}
                                  </div>
                                </td>
                                <td className={driveStyles.colNum}>
                                  <strong>{formatStorageBytes(m.size)}</strong>
                                </td>
                                <td className={driveStyles.colCompact}>
                                  {m.reference_state === 'referenced' ? (
                                    <span className="pill">活跃引用 {m.reference_count}</span>
                                  ) : m.reference_state === 'unreferenced' ? (
                                    <span className="pill">确认无引用</span>
                                  ) : (
                                    <span className="pill warn" title={m.reference_unknown_reason || undefined}>引用未知</span>
                                  )}
                                </td>
                                <td className={driveStyles.colCompact}>
                                  {m.has_external_source ? (
                                    <span className="small">可用外链</span>
                                  ) : (
                                    <span className="muted small">无外链</span>
                                  )}
                                </td>
                                {canEdit && (
                                  <td className={driveStyles.colActions}>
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

                  <PaginationFooter
                    page={pagedModels.page}
                    pages={pagedModels.pages}
                    from={pagedModels.from}
                    to={pagedModels.to}
                    total={pagedModels.total}
                    onChange={setModelPage}
                  />
                </>
              )}

              {/* models_other unindexed wild files */}
              {wildFiles.length > 0 && (
                <details className="foldable">
                  <summary>
                    models/ 未索引野文件（{wildFiles.length} 个 · {formatStorageBytes(modelSummary?.models_other_bytes ?? 0)}）
                  </summary>
                  <div className="foldContent" style={{ display: 'grid', gap: 10 }}>
                    <SelectionToolbar
                      canEdit={canEdit}
                      compact={compact}
                      pageIds={pagedWild.items.map((f) => f.id)}
                      selectedIds={selectedWildIds}
                      totalCount={pagedWild.total}
                      onTogglePageAll={() => togglePageAll(setSelectedWildIds, pagedWild.items.map((f) => f.id), 'wild')}
                      onClearSelection={() => setSelectedWildIds(new Set())}
                      desktopActions={
                        <button
                          type="button"
                          className="button danger small"
                          disabled={previewBusy || selectedWildIds.size === 0}
                          onClick={() => void openPreview('models_other_cleanup', { file_ids: [...selectedWildIds] })}
                        >
                          <Trash2 size={13} aria-hidden />
                          清理所选野文件 ({selectedWildIds.size})
                        </button>
                      }
                    />
                    {compact ? (
                      <div className={driveStyles.cardList}>
                        {pagedWild.items.map((f) => {
                          const { title, dir } = splitDisplayPath(f.path);
                          const checked = selectedWildIds.has(f.id);
                          return (
                            <article key={f.id} className={driveStyles.itemCard} data-selected={checked}>
                              <div className={driveStyles.itemCardTop}>
                                {canEdit && (
                                  <label className={driveStyles.itemCardCheck}>
                                    <input
                                      type="checkbox"
                                      aria-label={`选择野文件 ${f.path}`}
                                      checked={checked}
                                      onChange={() => toggleId(setSelectedWildIds, f.id, 'wild')}
                                    />
                                  </label>
                                )}
                                <div className={driveStyles.itemCardMain}>
                                  <div className={driveStyles.itemCardTitle} title={f.path}>{title}</div>
                                  {dir && <div className={driveStyles.itemCardPath} title={f.path}>{dir}</div>}
                                </div>
                                <div className={driveStyles.itemCardSize}>
                                  <strong>{formatStorageBytes(f.size)}</strong>
                                </div>
                              </div>
                              <div className={driveStyles.itemCardMeta}>
                                <span>修改时间：{f.modified_at ? formatDateTime(f.modified_at) : '—'}</span>
                              </div>
                            </article>
                          );
                        })}
                      </div>
                    ) : (
                      <div className={driveStyles.tableWrap}>
                        <table className={driveStyles.itemTable}>
                          <thead>
                            <tr>
                              {canEdit && <th className={driveStyles.colCheck}>选</th>}
                              <th className={driveStyles.colPath}>路径</th>
                              <th className={driveStyles.colNum}>大小</th>
                              <th className={driveStyles.colCompact}>修改时间</th>
                            </tr>
                          </thead>
                          <tbody>
                            {pagedWild.items.map((f) => (
                              <tr key={f.id}>
                                {canEdit && (
                                  <td className={driveStyles.colCheck}>
                                    <input
                                      type="checkbox"
                                      aria-label={`选择野文件 ${f.path}`}
                                      checked={selectedWildIds.has(f.id)}
                                      onChange={() => toggleId(setSelectedWildIds, f.id, 'wild')}
                                    />
                                  </td>
                                )}
                                <td className={`${driveStyles.colPath} ${driveStyles.pathCell}`}>{f.path}</td>
                                <td className={driveStyles.colNum}>{formatStorageBytes(f.size)}</td>
                                <td className={`${driveStyles.colCompact} small muted`}>
                                  {f.modified_at ? formatDateTime(f.modified_at) : '—'}
                                </td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                    )}
                    <PaginationFooter
                      page={pagedWild.page}
                      pages={pagedWild.pages}
                      from={pagedWild.from}
                      to={pagedWild.to}
                      total={pagedWild.total}
                      onChange={setWildPage}
                    />
                  </div>
                </details>
              )}
            </>
          )}
        </section>
      )}

      {/* Module B: Outputs Images & Videos Governance */}
      {overview && overview.connected && !error && activeModule === 'outputs' && (
        <section className={styles.card} aria-label="作品图片与视频空间治理">
          <div className={styles.cardHead}>
            <h2>
              <ImageIcon size={17} strokeWidth={1.6} aria-hidden />
              作品图片与视频治理（output/）
            </h2>
            {outputsSummary && outputsSummary.connected && (
              <div className={styles.cardAside}>
                <span className="muted small">
                  Drive 活跃 {outputsSummary.totals.drive_count} 件 · {formatStorageBytes(outputsSummary.totals.drive_bytes)}
                  {outputsSummary.totals.offloaded_count > 0
                    ? ` · 图床托管 ${outputsSummary.totals.offloaded_count} 件`
                    : ''}
                </span>
              </div>
            )}
          </div>

          {!outputsSummary || !outputsSummary.connected ? (
            <p className="muted small">暂未获取到作品目录统计，请点击上方「刷新扫描」重试。</p>
          ) : (
            <>
              <div className={driveStyles.diagGrid}>
                <div className={`${driveStyles.diagCard} ${driveStyles.diagCardStatic}`}>
                  <span className={driveStyles.diagLabel}>图片 vs 视频</span>
                  <span className={driveStyles.diagValue}>
                    {formatStorageBytes(outputsSummary.totals.image_bytes)} / {formatStorageBytes(outputsSummary.totals.video_bytes)}
                  </span>
                  <span className={driveStyles.diagSub}>
                    图片 {outputsSummary.totals.image_count} · 视频 {outputsSummary.totals.video_count}
                  </span>
                </div>
                <div className={`${driveStyles.diagCard} ${driveStyles.diagCardStatic}`}>
                  <span className={driveStyles.diagLabel}>已收藏 vs 未收藏</span>
                  <span className={driveStyles.diagValue}>
                    {formatStorageBytes(outputsSummary.totals.favorited_bytes)} / {formatStorageBytes(outputsSummary.totals.unfavorited_bytes)}
                  </span>
                  <span className={driveStyles.diagSub}>
                    收藏 {outputsSummary.totals.favorited_count} · 未收藏 {outputsSummary.totals.unfavorited_count}
                  </span>
                </div>
                <div className={`${driveStyles.diagCard} ${driveStyles.diagCardStatic}`}>
                  <span className={driveStyles.diagLabel}>已上图床仍在 Drive</span>
                  <span className={driveStyles.diagValue}>
                    {formatStorageBytes(outputsSummary.totals.imgbed_original_bytes)} / {formatStorageBytes(outputsSummary.totals.imgbed_stripped_bytes)}
                  </span>
                  <span className={driveStyles.diagSub}>
                    原图 {outputsSummary.totals.imgbed_original_count} · stripped {outputsSummary.totals.imgbed_stripped_count}
                  </span>
                </div>
                <div className={`${driveStyles.diagCard} ${driveStyles.diagCardStatic}`}>
                  <span className={driveStyles.diagLabel}>仅图床托管态</span>
                  <span className={driveStyles.diagValue}>{outputsSummary.totals.offloaded_count} 张</span>
                  <span className={driveStyles.diagSub}>
                    原体积约 {formatStorageBytes(outputsSummary.totals.offloaded_original_bytes)}（可拉回）
                  </span>
                </div>
              </div>

              {/* Strategy actions */}
              {canEdit && (
                <div className={driveStyles.strategyStack}>
                  <div className={driveStyles.strategyRow}>
                    <div className={driveStyles.strategyInfo}>
                      <strong>按保留天数清理未收藏作品</strong>
                      <span className="muted small">自动跳过全部已收藏作品；默认移入回收站，可在确认弹窗切换永久删除。</span>
                    </div>
                    <div className={driveStyles.strategyControls}>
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

                  <div className={driveStyles.strategyRow}>
                    <div className={driveStyles.strategyInfo}>
                      <strong>释放已上传外部图床的 Drive 原图（转为图床托管态）</strong>
                      <span className="muted small">
                        释放前逐项下载并核验图床图片解码与一致性；作品页继续保留缩略图、收藏与拉回能力（客户端加密作品禁止自动 offload 到外部图床）。
                      </span>
                      <div className={driveStyles.strategyChecks}>
                        <label className={driveStyles.strategyCheckLabel}>
                          <input
                            type="checkbox"
                            checked={offloadIncludeFav}
                            onChange={(e) => setOffloadIncludeFav(e.target.checked)}
                          />
                          <span>包含已收藏图片</span>
                        </label>
                        <label className={driveStyles.strategyCheckLabel}>
                          <input
                            type="checkbox"
                            checked={offloadAllowStripped}
                            onChange={(e) => setOffloadAllowStripped(e.target.checked)}
                          />
                          <span>单独确认：包含去元数据（stripped）副本（拉回时仅恢复无工作流副本）</span>
                        </label>
                      </div>
                    </div>
                    <div className={driveStyles.strategyControlsSingle}>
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
              <div className={driveStyles.filterRow}>
                <div className={driveStyles.chipScroll}>
                  <button
                    type="button"
                    className={styles.chip}
                    data-active={outputsTab === 'month'}
                    onClick={() => { setOutputsTab('month'); setOutputsPage(0); }}
                  >
                    按月份 ({outputsSummary.by_month.length})
                  </button>
                  <button
                    type="button"
                    className={styles.chip}
                    data-active={outputsTab === 'workflow'}
                    onClick={() => { setOutputsTab('workflow'); setOutputsPage(0); }}
                  >
                    按工作流 ({outputsSummary.by_workflow.length})
                  </button>
                  <button
                    type="button"
                    className={styles.chip}
                    data-active={outputsTab === 'subfolder'}
                    onClick={() => { setOutputsTab('subfolder'); setOutputsPage(0); }}
                  >
                    按子目录 ({outputsSummary.by_subfolder.length})
                  </button>
                  <button
                    type="button"
                    className={styles.chip}
                    data-active={outputsTab === 'top50'}
                    onClick={() => { setOutputsTab('top50'); setOutputsPage(0); }}
                  >
                    Top 50 大文件 ({outputsSummary.top_largest.length})
                  </button>
                </div>
              </div>

              {outputsTab === 'month' && (
                pagedMonths.total === 0 ? (
                  <p className="muted small">暂无按月作品统计。</p>
                ) : (
                  <>
                    {compact ? (
                      <div className={driveStyles.statList}>
                        {pagedMonths.items.map((m) => {
                          const pct = outputsTotalDriveBytes > 0 ? Math.min(100, (m.bytes / outputsTotalDriveBytes) * 100) : 0;
                          return (
                            <div key={m.month} className={driveStyles.statRow}>
                              <div className={driveStyles.statRowHead}>
                                <span className={driveStyles.statRowTitle}>{m.month}</span>
                                <span className={driveStyles.statRowMetric}>{formatStorageBytes(m.bytes)}</span>
                              </div>
                              <div className={driveStyles.statRowSub}>
                                <span>{m.count} 件（图 {m.image_count} / 视 {m.video_count}）</span>
                                <span>{pct.toFixed(1)}%</span>
                              </div>
                              <div className={styles.meterTrack} aria-hidden="true">
                                <span className={styles.meterFill} style={{ width: `${Math.max(pct, 1)}%` }} />
                              </div>
                            </div>
                          );
                        })}
                      </div>
                    ) : (
                      <div className={driveStyles.tableWrap}>
                        <table className={driveStyles.itemTable}>
                          <thead>
                            <tr>
                              <th>月份</th>
                              <th className={driveStyles.colCompact}>文件数（图 / 视）</th>
                              <th className={driveStyles.colNum}>占用体积</th>
                            </tr>
                          </thead>
                          <tbody>
                            {pagedMonths.items.map((m) => (
                              <tr key={m.month}>
                                <td><strong>{m.month}</strong></td>
                                <td className={driveStyles.colCompact}>{m.count}（图 {m.image_count} / 视 {m.video_count}）</td>
                                <td className={driveStyles.colNum}><strong>{formatStorageBytes(m.bytes)}</strong></td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                    )}
                    <PaginationFooter
                      page={pagedMonths.page}
                      pages={pagedMonths.pages}
                      from={pagedMonths.from}
                      to={pagedMonths.to}
                      total={pagedMonths.total}
                      onChange={setOutputsPage}
                    />
                  </>
                )
              )}

              {outputsTab === 'workflow' && (
                pagedWorkflows.total === 0 ? (
                  <p className="muted small">暂无按工作流作品统计。</p>
                ) : (
                  <>
                    {compact ? (
                      <div className={driveStyles.statList}>
                        {pagedWorkflows.items.map((w) => {
                          const pct = outputsTotalDriveBytes > 0 ? Math.min(100, (w.bytes / outputsTotalDriveBytes) * 100) : 0;
                          return (
                            <div key={w.workflow_key} className={driveStyles.statRow}>
                              <div className={driveStyles.statRowHead}>
                                <span className={driveStyles.statRowTitle}>{w.workflow_title}</span>
                                <span className={driveStyles.statRowMetric}>{formatStorageBytes(w.bytes)}</span>
                              </div>
                              <div className={driveStyles.statRowSub}>
                                <span>{w.count} 件作品</span>
                                <span>{pct.toFixed(1)}%</span>
                              </div>
                              <div className={styles.meterTrack} aria-hidden="true">
                                <span className={styles.meterFill} style={{ width: `${Math.max(pct, 1)}%` }} />
                              </div>
                            </div>
                          );
                        })}
                      </div>
                    ) : (
                      <div className={driveStyles.tableWrap}>
                        <table className={driveStyles.itemTable}>
                          <thead>
                            <tr>
                              <th className={driveStyles.colName}>来源工作流</th>
                              <th className={driveStyles.colNum}>作品数</th>
                              <th className={driveStyles.colNum}>占用体积</th>
                            </tr>
                          </thead>
                          <tbody>
                            {pagedWorkflows.items.map((w) => (
                              <tr key={w.workflow_key}>
                                <td className={driveStyles.colName}><strong>{w.workflow_title}</strong></td>
                                <td className={driveStyles.colNum}>{w.count}</td>
                                <td className={driveStyles.colNum}><strong>{formatStorageBytes(w.bytes)}</strong></td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                    )}
                    <PaginationFooter
                      page={pagedWorkflows.page}
                      pages={pagedWorkflows.pages}
                      from={pagedWorkflows.from}
                      to={pagedWorkflows.to}
                      total={pagedWorkflows.total}
                      onChange={setOutputsPage}
                    />
                  </>
                )
              )}

              {outputsTab === 'subfolder' && (
                pagedSubfolders.total === 0 ? (
                  <p className="muted small">暂无按子目录作品统计。</p>
                ) : (
                  <>
                    {compact ? (
                      <div className={driveStyles.statList}>
                        {pagedSubfolders.items.map((s) => {
                          const pct = outputsTotalDriveBytes > 0 ? Math.min(100, (s.bytes / outputsTotalDriveBytes) * 100) : 0;
                          return (
                            <div key={s.subfolder} className={driveStyles.statRow}>
                              <div className={driveStyles.statRowHead}>
                                <span className={`${driveStyles.statRowTitle} ${driveStyles.pathCell}`}>{s.subfolder}</span>
                                <span className={driveStyles.statRowMetric}>{formatStorageBytes(s.bytes)}</span>
                              </div>
                              <div className={driveStyles.statRowSub}>
                                <span>{s.count} 件作品</span>
                                <span>{pct.toFixed(1)}%</span>
                              </div>
                              <div className={styles.meterTrack} aria-hidden="true">
                                <span className={styles.meterFill} style={{ width: `${Math.max(pct, 1)}%` }} />
                              </div>
                            </div>
                          );
                        })}
                      </div>
                    ) : (
                      <div className={driveStyles.tableWrap}>
                        <table className={driveStyles.itemTable}>
                          <thead>
                            <tr>
                              <th className={driveStyles.colPath}>子目录</th>
                              <th className={driveStyles.colNum}>作品数</th>
                              <th className={driveStyles.colNum}>占用体积</th>
                            </tr>
                          </thead>
                          <tbody>
                            {pagedSubfolders.items.map((s) => (
                              <tr key={s.subfolder}>
                                <td className={`${driveStyles.colPath} ${driveStyles.pathCell}`}>{s.subfolder}</td>
                                <td className={driveStyles.colNum}>{s.count}</td>
                                <td className={driveStyles.colNum}><strong>{formatStorageBytes(s.bytes)}</strong></td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                    )}
                    <PaginationFooter
                      page={pagedSubfolders.page}
                      pages={pagedSubfolders.pages}
                      from={pagedSubfolders.from}
                      to={pagedSubfolders.to}
                      total={pagedSubfolders.total}
                      onChange={setOutputsPage}
                    />
                  </>
                )
              )}

              {outputsTab === 'top50' && (
                pagedTopOutputs.total === 0 ? (
                  <p className="muted small">暂无大文件记录。</p>
                ) : (
                  <>
                    <SelectionToolbar
                      canEdit={canEdit}
                      compact={compact}
                      pageIds={pagedTopOutputs.items.map((item) => item.id)}
                      selectedIds={selectedOutputIds}
                      totalCount={pagedTopOutputs.total}
                      onTogglePageAll={() => togglePageAll(setSelectedOutputIds, pagedTopOutputs.items.map((i) => i.id), 'outputs')}
                      onClearSelection={() => setSelectedOutputIds(new Set())}
                      desktopActions={
                        <button
                          type="button"
                          className="button danger small"
                          disabled={previewBusy}
                          onClick={() => void openPreview('outputs_by_selection', { file_ids: [...selectedOutputIds] })}
                        >
                          <Trash2 size={13} aria-hidden />
                          预演清理所选 ({selectedOutputIds.size})
                        </button>
                      }
                    />
                    {compact ? (
                      <div className={driveStyles.cardList}>
                        {pagedTopOutputs.items.map((item) => {
                          const { title, dir } = splitDisplayPath(item.path || item.filename);
                          const checked = selectedOutputIds.has(item.id);
                          return (
                            <article key={item.id} className={driveStyles.itemCard} data-selected={checked}>
                              <div className={driveStyles.itemCardTop}>
                                {canEdit && (
                                  <label className={driveStyles.itemCardCheck}>
                                    <input
                                      type="checkbox"
                                      aria-label={`选择大文件 ${item.filename}`}
                                      checked={checked}
                                      onChange={() => toggleId(setSelectedOutputIds, item.id, 'outputs')}
                                    />
                                  </label>
                                )}
                                <div className={driveStyles.itemCardMain}>
                                  <div className={driveStyles.itemCardTitle} title={item.path}>{title}</div>
                                  {dir && <div className={driveStyles.itemCardPath} title={item.path}>{dir}</div>}
                                </div>
                                <div className={driveStyles.itemCardSize}>
                                  <strong>{formatStorageBytes(item.size)}</strong>
                                </div>
                              </div>
                              <div className={driveStyles.itemCardMeta}>
                                {item.favorite && <span className="pill">已收藏</span>}
                                {item.imgbed_mode === 'original' && <span className="pill">图床原图</span>}
                                {item.imgbed_mode === 'stripped' && <span className="pill warn">图床 stripped</span>}
                                <span>工作流：{item.workflow_title || '未归属'}</span>
                              </div>
                            </article>
                          );
                        })}
                      </div>
                    ) : (
                      <div className={driveStyles.tableWrap}>
                        <table className={driveStyles.itemTable}>
                          <thead>
                            <tr>
                              {canEdit && <th className={driveStyles.colCheck}>选</th>}
                              <th className={driveStyles.colPath}>文件</th>
                              <th className={driveStyles.colNum}>体积</th>
                              <th className={driveStyles.colCompact}>属性</th>
                              <th className={driveStyles.colName}>工作流</th>
                            </tr>
                          </thead>
                          <tbody>
                            {pagedTopOutputs.items.map((item) => (
                              <tr key={item.id}>
                                {canEdit && (
                                  <td className={driveStyles.colCheck}>
                                    <input
                                      type="checkbox"
                                      aria-label={`选择大文件 ${item.filename}`}
                                      checked={selectedOutputIds.has(item.id)}
                                      onChange={() => toggleId(setSelectedOutputIds, item.id, 'outputs')}
                                    />
                                  </td>
                                )}
                                <td className={`${driveStyles.colPath} ${driveStyles.pathCell}`}>{item.path}</td>
                                <td className={driveStyles.colNum}><strong>{formatStorageBytes(item.size)}</strong></td>
                                <td className={driveStyles.colCompact}>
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
                    <PaginationFooter
                      page={pagedTopOutputs.page}
                      pages={pagedTopOutputs.pages}
                      from={pagedTopOutputs.from}
                      to={pagedTopOutputs.to}
                      total={pagedTopOutputs.total}
                      onChange={setOutputsPage}
                    />
                  </>
                )
              )}
            </>
          )}
        </section>
      )}

      {/* Module C: Studio Trash Management */}
      {overview && overview.connected && !error && activeModule === 'trash' && (
        <section className={styles.card} aria-label="Studio 回收站">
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
                  一键清空 ({cleanableItems.length})
                </button>
              )}
              <a
                href="https://drive.google.com/drive/trash"
                target="_blank"
                rel="noreferrer"
                className="button ghost small"
              >
                <ExternalLink size={13} aria-hidden />
                {compact ? '网页回收站' : 'Google Drive 网页回收站'}
              </a>
            </div>
          </div>

          <div className={driveStyles.filterRow}>
            <div className={driveStyles.chipScroll}>
              <button
                type="button"
                className={styles.chip}
                data-active={trashTab === 'cleanable'}
                onClick={() => { setTrashTab('cleanable'); setTrashPage(0); }}
              >
                可清空普通文件 ({trashSummary?.verified_cleanable_count ?? cleanableItems.length} · {formatStorageBytes(trashSummary?.verified_cleanable_quota_bytes ?? 0)})
              </button>
              <button
                type="button"
                className={styles.chip}
                data-active={trashTab === 'restricted'}
                onClick={() => { setTrashTab('restricted'); setTrashPage(0); }}
              >
                受限 / 不可自动清空 ({trashSummary?.restricted_count ?? restrictedItems.length})
              </button>
            </div>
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
              <>
                <SelectionToolbar
                  canEdit={canEdit}
                  compact={compact}
                  pageIds={pagedCleanableTrash.items.map((item) => item.id)}
                  selectedIds={selectedTrashIds}
                  totalCount={pagedCleanableTrash.total}
                  onTogglePageAll={() => togglePageAll(setSelectedTrashIds, pagedCleanableTrash.items.map((i) => i.id), 'trash')}
                  onClearSelection={() => setSelectedTrashIds(new Set())}
                  desktopActions={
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
                  }
                />

                {compact ? (
                  <div className={driveStyles.cardList}>
                    {pagedCleanableTrash.items.map((item) => {
                      const timeInfo = resolveTrashDisplayTime(item);
                      const fullPath = item.path || item.name;
                      const { title, dir } = splitDisplayPath(fullPath);
                      const checked = selectedTrashIds.has(item.id);
                      return (
                        <article key={item.id} className={driveStyles.itemCard} data-selected={checked}>
                          <div className={driveStyles.itemCardTop}>
                            {canEdit && (
                              <label className={driveStyles.itemCardCheck}>
                                <input
                                  type="checkbox"
                                  aria-label={`选择回收站文件 ${item.name}`}
                                  checked={checked}
                                  onChange={() => toggleId(setSelectedTrashIds, item.id, 'trash')}
                                />
                              </label>
                            )}
                            <div className={driveStyles.itemCardMain}>
                              <div className={driveStyles.itemCardTitle} title={fullPath}>{title}</div>
                              {dir && <div className={driveStyles.itemCardPath} title={fullPath}>{dir}</div>}
                            </div>
                            <div className={driveStyles.itemCardSize}>
                              <strong>{formatStorageBytes(item.size)}</strong>
                              {item.quota_bytes !== item.size && (
                                <small>计费 {formatStorageBytes(item.quota_bytes)}</small>
                              )}
                            </div>
                          </div>
                          <div className={driveStyles.itemCardMeta}>
                            <span className="pill">
                              {item.proven_via === 'parent_chain' ? '目录归属' : 'Studio 索引'}
                            </span>
                            <span>
                              {timeInfo.iso ? formatDateTime(timeInfo.iso) : '—'} · {timeInfo.label}
                            </span>
                          </div>
                          {canEdit && (
                            <div className={driveStyles.itemCardFoot}>
                              <div className={driveStyles.itemCardActions}>
                                <button
                                  type="button"
                                  className="button secondary small"
                                  disabled={previewBusy}
                                  onClick={() => void openPreview('trash_restore', { file_ids: [item.id] }, 'trash')}
                                >
                                  <RotateCcw size={12} aria-hidden />
                                  恢复
                                </button>
                                <button
                                  type="button"
                                  className="button danger small"
                                  disabled={previewBusy}
                                  onClick={() => void openPreview('trash_delete', { file_ids: [item.id] }, 'permanent')}
                                >
                                  <Trash2 size={12} aria-hidden />
                                  永久删除
                                </button>
                              </div>
                            </div>
                          )}
                        </article>
                      );
                    })}
                  </div>
                ) : (
                  <div className={driveStyles.tableWrap}>
                    <table className={driveStyles.itemTable}>
                      <thead>
                        <tr>
                          {canEdit && <th className={driveStyles.colCheck}>选</th>}
                          <th className={driveStyles.colPath}>文件路径 / 名称</th>
                          <th className={driveStyles.colNum}>体积 / 配额</th>
                          <th className={driveStyles.colCompact}>时间</th>
                          <th className={driveStyles.colCompact}>归属依据</th>
                          {canEdit && <th className={driveStyles.colActions}>操作</th>}
                        </tr>
                      </thead>
                      <tbody>
                        {pagedCleanableTrash.items.map((item) => {
                          const timeInfo = resolveTrashDisplayTime(item);
                          return (
                            <tr key={item.id}>
                              {canEdit && (
                                <td className={driveStyles.colCheck}>
                                  <input
                                    type="checkbox"
                                    aria-label={`选择回收站文件 ${item.name}`}
                                    checked={selectedTrashIds.has(item.id)}
                                    onChange={() => toggleId(setSelectedTrashIds, item.id, 'trash')}
                                  />
                                </td>
                              )}
                              <td className={`${driveStyles.colPath} ${driveStyles.pathCell}`}>{item.path || item.name}</td>
                              <td className={driveStyles.colNum}>
                                <strong>{formatStorageBytes(item.size)}</strong>
                                {item.quota_bytes !== item.size && (
                                  <div className="muted small">计费 {formatStorageBytes(item.quota_bytes)}</div>
                                )}
                              </td>
                              <td className={driveStyles.colCompact}>
                                <div className="small">{timeInfo.iso ? formatDateTime(timeInfo.iso) : '—'}</div>
                                <div className="muted small">{timeInfo.label}</div>
                              </td>
                              <td className={driveStyles.colCompact}>
                                <span className="pill">
                                  {item.proven_via === 'parent_chain' ? '目录归属' : 'Studio 索引'}
                                </span>
                              </td>
                              {canEdit && (
                                <td className={driveStyles.colActions}>
                                  <div className="actions" style={{ justifyContent: 'flex-end' }}>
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
                )}

                <PaginationFooter
                  page={pagedCleanableTrash.page}
                  pages={pagedCleanableTrash.pages}
                  from={pagedCleanableTrash.from}
                  to={pagedCleanableTrash.to}
                  total={pagedCleanableTrash.total}
                  onChange={setTrashPage}
                />
              </>
            )
          ) : restrictedItems.length === 0 ? (
            <p className="muted small">没有受限回收站项。</p>
          ) : (
            <>
              {compact ? (
                <div className={driveStyles.cardList}>
                  {pagedRestrictedTrash.items.map((item) => {
                    const timeInfo = resolveTrashDisplayTime(item);
                    const fullPath = item.path || item.name;
                    const { title, dir } = splitDisplayPath(fullPath);
                    return (
                      <article key={item.id} className={driveStyles.itemCard}>
                        <div className={driveStyles.itemCardTop}>
                          <div className={driveStyles.itemCardMain}>
                            <div className={driveStyles.itemCardTitle} title={fullPath}>{title}</div>
                            {dir && <div className={driveStyles.itemCardPath} title={fullPath}>{dir}</div>}
                          </div>
                          <div className={driveStyles.itemCardSize}>
                            <strong>{formatStorageBytes(item.size)}</strong>
                          </div>
                        </div>
                        <div className={driveStyles.itemCardMeta}>
                          <span>{timeInfo.iso ? formatDateTime(timeInfo.iso) : '—'} · {timeInfo.label}</span>
                        </div>
                        <div>
                          <span className={driveStyles.reasonBadge}>
                            {item.restricted_reason || '受限项，请前往 Google Drive 网页处理'}
                          </span>
                        </div>
                      </article>
                    );
                  })}
                </div>
              ) : (
                <div className={driveStyles.tableWrap}>
                  <table className={driveStyles.itemTable}>
                    <thead>
                      <tr>
                        <th className={driveStyles.colPath}>文件 / 文件夹</th>
                        <th className={driveStyles.colNum}>体积</th>
                        <th className={driveStyles.colCompact}>时间</th>
                        <th>受限原因（只读）</th>
                      </tr>
                    </thead>
                    <tbody>
                      {pagedRestrictedTrash.items.map((item) => {
                        const timeInfo = resolveTrashDisplayTime(item);
                        return (
                          <tr key={item.id}>
                            <td className={`${driveStyles.colPath} ${driveStyles.pathCell}`}>{item.path || item.name}</td>
                            <td className={driveStyles.colNum}>{formatStorageBytes(item.size)}</td>
                            <td className={driveStyles.colCompact}>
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

              <PaginationFooter
                page={pagedRestrictedTrash.page}
                pages={pagedRestrictedTrash.pages}
                from={pagedRestrictedTrash.from}
                to={pagedRestrictedTrash.to}
                total={pagedRestrictedTrash.total}
                onChange={setTrashPage}
              />
            </>
          )}
        </section>
      )}

      {/* Module D: Env Cache, Plugin Archives, Input Assets & Studio Other */}
      {overview && overview.connected && !error && activeModule === 'misc' && (
        <section className={styles.card} aria-label="原生缓存、输入素材与残留治理">
          <div className={styles.cardHead}>
            <h2>
              <FolderArchive size={17} strokeWidth={1.6} aria-hidden />
              缓存、输入素材与残留
            </h2>
            <div className={styles.cardAside}>
              {onOpenNativeWorkspace && (
                <button
                  type="button"
                  className="button ghost small"
                  onClick={() => onOpenNativeWorkspace()}
                >
                  <ExternalLink size={13} aria-hidden />
                  {compact ? '原生工作区' : '打开原生工作区管理'}
                </button>
              )}
            </div>
          </div>

          {!miscData || !miscData.connected ? (
            <p className="muted small">暂未获取到缓存与残留统计，请点击上方「刷新扫描」重试。</p>
          ) : (
            <>
              {miscData.runtime_active && (
                <div className={driveStyles.noticeBanner} data-tone="warning" role="status">
                  <AlertTriangle size={15} aria-hidden style={{ flex: 'none', marginTop: 2 }} />
                  <span>
                    在线运行保护：{miscData.runtime_protection_reason || '当前存在运行中的原生 ComfyUI 实例'}。为防影响正在使用的环境缓存、插件与参考素材，相关写操作需等待实例离线后执行。
                  </span>
                </div>
              )}

              {/* env-cache & plugins/objects in-place offline cleanup */}
              <div className={driveStyles.strategyStack}>
                <div className={driveStyles.strategyRow}>
                  <div className={driveStyles.strategyInfo}>
                    <strong>原生环境缓存（native-comfy/env-cache/）</strong>
                    <span className="muted small">
                      {miscData.env_cache.count} 个文件 · {formatStorageBytes(miscData.env_cache.bytes)} · 复用工作区离线写锁，清空后下次启动执行冷构建。
                    </span>
                  </div>
                  {canEdit && (
                    <div className={driveStyles.strategyControlsSingle}>
                      <button
                        type="button"
                        className="button secondary small"
                        disabled={wsCleanupBusy || miscData.runtime_active || miscData.env_cache.count === 0}
                        onClick={() => requestWsCleanup('env_cache')}
                      >
                        清空环境缓存
                      </button>
                    </div>
                  )}
                </div>

                <div className={driveStyles.strategyRow}>
                  <div className={driveStyles.strategyInfo}>
                    <strong>自定义节点归档（native-comfy/plugins/objects/）</strong>
                    <span className="muted small">
                      {miscData.plugins.count} 个文件 · {formatStorageBytes(miscData.plugins.bytes)} · 仅清理未被引用的孤立归档（保留最近 3 版历史快照）。
                    </span>
                  </div>
                  {canEdit && (
                    <div className={driveStyles.strategyControlsSingle}>
                      <button
                        type="button"
                        className="button secondary small"
                        disabled={wsCleanupBusy || miscData.runtime_active || miscData.plugins.count === 0}
                        onClick={() => requestWsCleanup('orphan_plugins')}
                      >
                        清理孤立插件归档
                      </button>
                    </div>
                  )}
                </div>
              </div>

              {/* native-comfy/input/ */}
              <details className="foldable" open={miscData.native_input.total_count > 0}>
                <summary>
                  原生上传参考素材 native-comfy/input/（{miscData.native_input.total_count} 个 · {formatStorageBytes(miscData.native_input.total_bytes)}）
                </summary>
                <div className="foldContent" style={{ display: 'grid', gap: 10 }}>
                  {miscData.native_input.total_count === 0 ? (
                    <p className="muted small">native-comfy/input/ 目录当前为空。</p>
                  ) : (
                    <>
                      <SelectionToolbar
                        canEdit={canEdit}
                        compact={compact}
                        disabled={miscData.runtime_active}
                        pageIds={pagedInputs.items.map((f) => f.id)}
                        selectedIds={selectedInputIds}
                        totalCount={pagedInputs.total}
                        onTogglePageAll={() => togglePageAll(setSelectedInputIds, pagedInputs.items.map((f) => f.id), 'input')}
                        onClearSelection={() => setSelectedInputIds(new Set())}
                        desktopActions={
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
                        }
                      />

                      {compact ? (
                        <div className={driveStyles.cardList}>
                          {pagedInputs.items.map((f) => {
                            const { title, dir } = splitDisplayPath(f.path);
                            const checked = selectedInputIds.has(f.id);
                            return (
                              <article key={f.id} className={driveStyles.itemCard} data-selected={checked}>
                                <div className={driveStyles.itemCardTop}>
                                  {canEdit && (
                                    <label className={driveStyles.itemCardCheck}>
                                      <input
                                        type="checkbox"
                                        aria-label={`选择参考素材 ${f.path}`}
                                        disabled={miscData.runtime_active}
                                        checked={checked}
                                        onChange={() => toggleId(setSelectedInputIds, f.id, 'input')}
                                      />
                                    </label>
                                  )}
                                  <div className={driveStyles.itemCardMain}>
                                    <div className={driveStyles.itemCardTitle} title={f.path}>{title}</div>
                                    {dir && <div className={driveStyles.itemCardPath} title={f.path}>{dir}</div>}
                                  </div>
                                  <div className={driveStyles.itemCardSize}>
                                    <strong>{formatStorageBytes(f.size)}</strong>
                                  </div>
                                </div>
                                <div className={driveStyles.itemCardMeta}>
                                  <span>修改时间：{f.modified_at ? formatDateTime(f.modified_at) : '—'}</span>
                                </div>
                              </article>
                            );
                          })}
                        </div>
                      ) : (
                        <div className={driveStyles.tableWrap}>
                          <table className={driveStyles.itemTable}>
                            <thead>
                              <tr>
                                {canEdit && <th className={driveStyles.colCheck}>选</th>}
                                <th className={driveStyles.colPath}>路径</th>
                                <th className={driveStyles.colNum}>大小</th>
                                <th className={driveStyles.colCompact}>修改时间</th>
                              </tr>
                            </thead>
                            <tbody>
                              {pagedInputs.items.map((f) => (
                                <tr key={f.id}>
                                  {canEdit && (
                                    <td className={driveStyles.colCheck}>
                                      <input
                                        type="checkbox"
                                        aria-label={`选择参考素材 ${f.path}`}
                                        disabled={miscData.runtime_active}
                                        checked={selectedInputIds.has(f.id)}
                                        onChange={() => toggleId(setSelectedInputIds, f.id, 'input')}
                                      />
                                    </td>
                                  )}
                                  <td className={`${driveStyles.colPath} ${driveStyles.pathCell}`}>{f.path}</td>
                                  <td className={driveStyles.colNum}>{formatStorageBytes(f.size)}</td>
                                  <td className={`${driveStyles.colCompact} small muted`}>
                                    {f.modified_at ? formatDateTime(f.modified_at) : '—'}
                                  </td>
                                </tr>
                              ))}
                            </tbody>
                          </table>
                        </div>
                      )}

                      <PaginationFooter
                        page={pagedInputs.page}
                        pages={pagedInputs.pages}
                        from={pagedInputs.from}
                        to={pagedInputs.to}
                        total={pagedInputs.total}
                        onChange={setInputPage}
                      />
                    </>
                  )}
                </div>
              </details>

              {/* studio_other */}
              <details className="foldable" open={miscData.studio_other.total_count > 0}>
                <summary>
                  其他 Studio 残留目录 studio_other（{miscData.studio_other.total_count} 个 · {formatStorageBytes(miscData.studio_other.total_bytes)}）
                </summary>
                <div className="foldContent" style={{ display: 'grid', gap: 10 }}>
                  {miscData.studio_other.total_count === 0 ? (
                    <p className="muted small">没有检测到其他 Studio 残留文件。</p>
                  ) : (
                    <>
                      {miscData.studio_other.by_subdir.length > 0 && (
                        <div className={driveStyles.chipScroll}>
                          {miscData.studio_other.by_subdir.map((s) => (
                            <span key={s.sub_dir} className="pill">
                              {s.sub_dir}/ · {s.count} 文件 · {formatStorageBytes(s.bytes)}
                            </span>
                          ))}
                        </div>
                      )}

                      <SelectionToolbar
                        canEdit={canEdit}
                        compact={compact}
                        pageIds={pagedOthers.items.map((f) => f.id)}
                        selectedIds={selectedOtherIds}
                        totalCount={pagedOthers.total}
                        onTogglePageAll={() => togglePageAll(setSelectedOtherIds, pagedOthers.items.map((f) => f.id), 'other')}
                        onClearSelection={() => setSelectedOtherIds(new Set())}
                        desktopActions={
                          <button
                            type="button"
                            className="button danger small"
                            disabled={previewBusy || selectedOtherIds.size === 0}
                            onClick={() => void openPreview('studio_other_cleanup', { file_ids: [...selectedOtherIds] })}
                          >
                            <Trash2 size={13} aria-hidden />
                            预演清理所选残留 ({selectedOtherIds.size})
                          </button>
                        }
                      />

                      {compact ? (
                        <div className={driveStyles.cardList}>
                          {pagedOthers.items.map((f) => {
                            const { title, dir } = splitDisplayPath(f.path);
                            const checked = selectedOtherIds.has(f.id);
                            return (
                              <article key={f.id} className={driveStyles.itemCard} data-selected={checked}>
                                <div className={driveStyles.itemCardTop}>
                                  {canEdit && (
                                    <label className={driveStyles.itemCardCheck}>
                                      <input
                                        type="checkbox"
                                        aria-label={`选择残留文件 ${f.path}`}
                                        checked={checked}
                                        onChange={() => toggleId(setSelectedOtherIds, f.id, 'other')}
                                      />
                                    </label>
                                  )}
                                  <div className={driveStyles.itemCardMain}>
                                    <div className={driveStyles.itemCardTitle} title={f.path}>{title}</div>
                                    {dir && <div className={driveStyles.itemCardPath} title={f.path}>{dir}</div>}
                                  </div>
                                  <div className={driveStyles.itemCardSize}>
                                    <strong>{formatStorageBytes(f.size)}</strong>
                                  </div>
                                </div>
                                <div className={driveStyles.itemCardMeta}>
                                  <span>修改时间：{f.modified_at ? formatDateTime(f.modified_at) : '—'}</span>
                                </div>
                              </article>
                            );
                          })}
                        </div>
                      ) : (
                        <div className={driveStyles.tableWrap}>
                          <table className={driveStyles.itemTable}>
                            <thead>
                              <tr>
                                {canEdit && <th className={driveStyles.colCheck}>选</th>}
                                <th className={driveStyles.colPath}>路径</th>
                                <th className={driveStyles.colNum}>大小</th>
                                <th className={driveStyles.colCompact}>修改时间</th>
                              </tr>
                            </thead>
                            <tbody>
                              {pagedOthers.items.map((f) => (
                                <tr key={f.id}>
                                  {canEdit && (
                                    <td className={driveStyles.colCheck}>
                                      <input
                                        type="checkbox"
                                        aria-label={`选择残留文件 ${f.path}`}
                                        checked={selectedOtherIds.has(f.id)}
                                        onChange={() => toggleId(setSelectedOtherIds, f.id, 'other')}
                                      />
                                    </td>
                                  )}
                                  <td className={`${driveStyles.colPath} ${driveStyles.pathCell}`}>{f.path}</td>
                                  <td className={driveStyles.colNum}>{formatStorageBytes(f.size)}</td>
                                  <td className={`${driveStyles.colCompact} small muted`}>
                                    {f.modified_at ? formatDateTime(f.modified_at) : '—'}
                                  </td>
                                </tr>
                              ))}
                            </tbody>
                          </table>
                        </div>
                      )}

                      <PaginationFooter
                        page={pagedOthers.page}
                        pages={pagedOthers.pages}
                        from={pagedOthers.from}
                        to={pagedOthers.to}
                        total={pagedOthers.total}
                        onChange={setOtherPage}
                      />
                    </>
                  )}
                </div>
              </details>
            </>
          )}
        </section>
      )}

      {/* Mobile Sticky Batch Action Bar */}
      {activeMobileBatch && (
        <div className={driveStyles.stickyBatchBar} role="region" aria-label="批量操作栏">
          <span className={driveStyles.stickyBatchInfo}>{activeMobileBatch.label}</span>
          <div className={driveStyles.stickyBatchActions}>
            {activeMobileBatch.actions}
            <button
              type="button"
              className="button ghost small"
              aria-label="清空所选"
              onClick={activeMobileBatch.onClear}
            >
              <X size={14} aria-hidden />
            </button>
          </div>
        </div>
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

      {!onOpenAccountMigration && localWizardOpen && (
        <DriveAccountMigrationWizard
          open={localWizardOpen}
          canEdit={canEdit}
          initialSourceAccountId={selectedAccountId || undefined}
          onClose={() => setLocalWizardOpen(false)}
          onMutated={() => {
            if (selectedAccountId) {
              void loadAccountData(selectedAccountId, { refresh: true });
            }
          }}
          onOpenGallery={onOpenGallery}
          onOpenNativeWorkspace={onOpenNativeWorkspace}
          onOpenModels={onOpenModels}
          onOpenDatasets={onOpenDatasets}
        />
      )}
    </div>
  );
}
