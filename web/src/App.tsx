import { Suspense, lazy, useCallback, useEffect, useMemo, useRef, useState, type CSSProperties } from 'react';
import { LoginScreen } from './components/LoginScreen';
import { GpuStatusPopover } from './components/GpuStatusPopover';
import type { MigrationValidation } from './lib/drive-account-migration-api';
import type { GpuStatusActionTarget } from './lib/gpu-status-summary';
import type { JobClearRequest } from './pages/JobsPage';
import type { LlmGeneration } from './lib/llm-api';
import { useGalleryState, type NativePageMeta, type PendingNativePageTurn } from './hooks/useGalleryState';
import {
  Activity, Flame, Sparkles, Image as ImageIcon, Settings as SettingsIcon,
  Triangle, Boxes, Workflow, Layers,
} from 'lucide-react';
import {
  apiFetch, apiMessage, cancelGpuJob, clearGpuJobHistory,
  getGpuComputeSpecs, getGpuJob, getGpuOverview, getGpuSettings, getGpuUsageOverview,
  getRecoveryStatus, isLoggedIn, listAllActiveGpuInstances, listAllActiveGpuJobs,
  logout, logoutSession, restoreSession, stopGpuCompute,
  type ComputeSpec, type GpuInstanceSummary, type GpuJob, type GpuJobSummary,
  type GpuOverview, type GpuSettings, type GpuUsageOverview,
  type NativeOutputAsset, type Provider, type RecoveryPlan,
} from './lib/gpu-api';
import type { GpuAccount, GpuInstance } from './components/AccountDirectory';
import type { ReverseLaunchSource } from './components/ImageReverseModal';
import type { LlmApplyToCreateRequest } from './pages/NativeCreatePage';
import type { MossLayoutLaunchRequest } from './lib/moss-layout';
import { Segmented } from './components/ui';
import { ConfirmDialog, ToastStack, type ToastItem } from './components/Feedback';
import { resolveGpuCheckRequest } from './lib/colab-check';
import { isSystemJob } from './lib/project-label';
import { OIDC_REDIRECT_AT_KEY, OIDC_RETURN_HASH_KEY, STUDIO_LOGOUT_KEY, hasStudioLogout, setStudioLogout } from './lib/oidc-auth';
import {
  readStoredWorkflowInspect,
  writeStoredWorkflowInspect,
  type PendingWorkflowDependencyInspect,
} from './lib/model-library';
import {
  clearCachedWorkspaceOverview,
  getNativeWorkspaceOverview,
  nativeCoverAssetId,
  patchNativeWorkflowPrefs,
  type PendingNativeWorkflowImport,
} from './lib/native-workflows-api';
import type { WorkspaceWorkflowItem } from './lib/native-workspace';
import { useDesktopLayout } from './lib/desktop-layout';
import { useBodyScrollLock } from './lib/modal-scroll-lock';
import { useSmartPoll } from './lib/smart-poll';
import {
  formatHashRoute,
  parseHashRoute,
  type AssetsSubTab,
  type ComputeSubTab,
  type MainTab,
  type SettingsSection,
  type StorageFocus,
  type StorageTab,
  type TrainSubTab,
} from './lib/route-state';
import {
  loadShowTrainTab,
  TRAIN_TAB_PREF_EVENT,
} from './lib/train-prefs';
import type { FizgigMountedLoraRef } from './lib/train-api';
import { inferTrainArchFromModel } from './lib/train-studio-helpers';
import { listDriveStorageAccounts, type DriveQuotaAlert } from './lib/drive-storage';
import {
  instanceIdOf, keyId, record, uniqueBy,
} from './lib/create-runtime-prefs';
import {
  isActiveInstanceSummary,
  isActiveJobSummary,
  mergeActiveWithRecent,
} from './lib/history-pagination';
import styles from './gpu.module.css';

const NativeCreatePage = lazy(() => import('./pages/NativeCreatePage').then((m) => ({ default: m.NativeCreatePage })));
const NativeComfyPage = lazy(() => import('./pages/NativeComfyPage').then((m) => ({ default: m.NativeComfyPage })));
const NativeWorkflowManagerPage = lazy(() => import('./pages/NativeWorkflowManagerPage').then((m) => ({ default: m.NativeWorkflowManagerPage })));
const ModelLibraryPage = lazy(() => import('./pages/ModelLibraryPage').then((m) => ({ default: m.ModelLibraryPage })));
const SetNativeWorkflowCoverModal = lazy(() => import('./components/NativeWorkflowModals').then((m) => ({ default: m.SetNativeWorkflowCoverModal })));
const BindNativeOutputToWorkflowModal = lazy(() => import('./components/NativeWorkflowModals').then((m) => ({ default: m.BindNativeOutputToWorkflowModal })));
const SettingsPanel = lazy(() => import('./pages/SettingsPage').then((m) => ({ default: m.SettingsPanel })));
const TasksPanel = lazy(() => import('./pages/JobsPage').then((m) => ({ default: m.TasksPanel })));
const ComputePage = lazy(() => import('./pages/ComputePage').then((m) => ({ default: m.ComputePage })));
const JobDetailInspector = lazy(() => import('./components/JobDetailInspector').then((m) => ({ default: m.JobDetailInspector })));
const LlmGenerationInspector = lazy(() => import('./components/LlmGenerationInspector').then((m) => ({ default: m.LlmGenerationInspector })));
const GalleryViewer = lazy(() => import('./components/GalleryViewer').then((m) => ({ default: m.GalleryViewer })));
const NativeGalleryPanel = lazy(() => import('./components/NativeGalleryPanel').then((m) => ({ default: m.NativeGalleryPanel })));
const TrainStudioPage = lazy(() => import('./pages/TrainStudioPage').then((m) => ({ default: m.TrainStudioPage })));

const mobileTabs: MainTab[] = ['创作', '原生 ComfyUI', '资产', '作品', '监控'];
const desktopTabs: MainTab[] = ['创作', '原生 ComfyUI', '资产', '作品', '监控', '设置'];
const tabIcons: Record<MainTab, typeof Sparkles> = {
  创作: Sparkles,
  '原生 ComfyUI': Workflow,
  资产: Layers,
  作品: ImageIcon,
  炼丹: Flame,
  监控: Activity,
  设置: SettingsIcon,
};
const mobileLabels: Partial<Record<MainTab, string>> = { '原生 ComfyUI': '原生' };
const terminalStates = new Set(['completed', 'succeeded', 'failed', 'failed_final', 'cancelled', 'cancelled_local', 'blocked']);

export default function App() {
  const desktop = useDesktopLayout();
  const initialRoute = useMemo(
    () => parseHashRoute(typeof window !== 'undefined' ? window.location.hash : ''),
    [],
  );
  const lastRouteHash = useRef(formatHashRoute(initialRoute));
  const [loggedIn, setLoggedIn] = useState(isLoggedIn());
  const [authChecking, setAuthChecking] = useState(() => !isLoggedIn());
  const [manualLogout, setManualLogout] = useState(hasStudioLogout);
  const [tab, setTab] = useState<MainTab>(initialRoute.tab);
  const [migrationValidation, setMigrationValidation] = useState<MigrationValidation>();
  useEffect(() => {
    if (!loggedIn || tab !== '原生 ComfyUI') setMigrationValidation(undefined);
  }, [loggedIn, tab]);
  const [assetsSubTab, setAssetsSubTab] = useState<AssetsSubTab>(initialRoute.assetsSubTab);
  const [trainSubTab, setTrainSubTab] = useState<TrainSubTab>(initialRoute.trainSubTab || 'datasets');
  const [trainDatasetId, setTrainDatasetId] = useState<string>(initialRoute.trainDatasetId || '');
  const [trainRunId, setTrainRunId] = useState<string>(initialRoute.trainRunId || '');
  const [pendingRepairLora, setPendingRepairLora] = useState<FizgigMountedLoraRef | null>(null);
  const [showTrainTab, setShowTrainTab] = useState<boolean>(() => loadShowTrainTab());
  const [computeSubTab, setComputeSubTab] = useState<ComputeSubTab>(initialRoute.computeSubTab);
  const [settingsSection, setSettingsSection] = useState<SettingsSection>(initialRoute.settingsSection);
  const [storageTab, setStorageTab] = useState<StorageTab>(initialRoute.storageTab || 'drive');
  const [storageFocus, setStorageFocus] = useState<StorageFocus | undefined>(initialRoute.storageFocus);
  const [driveQuotaAlerts, setDriveQuotaAlerts] = useState<DriveQuotaAlert[]>([]);
  const [pendingModelInspect, setPendingModelInspect] = useState<PendingWorkflowDependencyInspect | null>(null);
  const [pendingNativeImport, setPendingNativeImport] = useState<PendingNativeWorkflowImport | null>(null);
  const [initialCreateWorkflow, setInitialCreateWorkflow] = useState<{ source: 'comfy' | 'warmup'; path: string } | null>(null);
  const [coverPickerAsset, setCoverPickerAsset] = useState<NativeOutputAsset | null>(null);
  const [apiBindTarget, setApiBindTarget] = useState<{
    asset: NativeOutputAsset;
    apiGraph: Record<string, unknown>;
    label: string;
    workflows: WorkspaceWorkflowItem[];
  } | null>(null);
  const [coverPickerWorkflows, setCoverPickerWorkflows] = useState<WorkspaceWorkflowItem[]>([]);
  const [nativeGalleryWorkflowFilter, setNativeGalleryWorkflowFilter] = useState('');
  const [adminRole, setAdminRole] = useState(false);
  const [toasts, setToasts] = useState<ToastItem[]>([]);

  const pushToast = useCallback((message: string, tone: ToastItem['tone'] = 'info') => {
    const id = keyId();
    setToasts((curr) => [...curr.slice(-3), { id, tone, message }]);
    window.setTimeout(() => {
      setToasts((curr) => curr.filter((item) => item.id !== id));
    }, tone === 'error' || tone === 'warning' ? 5500 : 3500);
  }, []);

  useEffect(() => {
    let current = true;
    setAdminRole(false);
    if (loggedIn) {
      apiFetch<{ role: string }>('/api/me').then((user) => {
        if (current) setAdminRole(user.role === 'admin');
      }).catch(() => {});
    }
    return () => { current = false; };
  }, [loggedIn]);

  const [showSystemJobs, setShowSystemJobs] = useState(false);
  const [showGpuStatus, setShowGpuStatus] = useState(false);
  const closeGpuStatus = useCallback(() => setShowGpuStatus(false), []);
  const lastStatusRefreshRef = useRef(0);

  const [overview, setOverview] = useState<GpuOverview | null>(null);
  const [jobs, setJobs] = useState<GpuJobSummary[]>([]);
  const [reverseReview, setReverseReview] = useState<GpuJob | null>(null);
  const [reverseLaunch, setReverseLaunch] = useState<ReverseLaunchSource | null>(null);
  const [mossLayoutLaunch, setMossLayoutLaunch] = useState<MossLayoutLaunchRequest | null>(null);
  const [llmApplyLaunch, setLlmApplyLaunch] = useState<LlmApplyToCreateRequest | null>(null);

  const [accounts, setAccounts] = useState<GpuAccount[]>([]);
  const [accountsLoaded, setAccountsLoaded] = useState(false);
  const [instances, setInstances] = useState<GpuInstanceSummary[]>([]);
  const [recoveryPlans, setRecoveryPlans] = useState<RecoveryPlan[]>([]);
  const resourceRefresh = useRef<(() => void) | null>(null);
  const [settings, setSettings] = useState<GpuSettings | null>(null);
  const [usage, setUsage] = useState<GpuUsageOverview | null>(null);
  const usageSequence = useRef(0);
  const appliedUsageSequenceRef = useRef(0);
  const refreshUsage = useCallback(async (signal?: AbortSignal) => {
    const sequence = ++usageSequence.current;
    const value = await getGpuUsageOverview(signal);
    if (!signal?.aborted && sequence >= appliedUsageSequenceRef.current) {
      appliedUsageSequenceRef.current = sequence;
      setUsage(value);
    }
  }, []);
  const [specs, setSpecs] = useState<ComputeSpec[]>([]);
  const [specsNote, setSpecsNote] = useState('');
  const [error, setError] = useState('');
  const [jobError, setJobError] = useState('');
  const [loading, setLoading] = useState('');
  const [confirm, setConfirm] = useState<'stop' | null>(null);
  const [detail, setDetail] = useState<GpuJob | null>(null);
  const [detailId, setDetailId] = useState(initialRoute.jobId);
  const [inspectedInstanceId, setInspectedInstanceId] = useState(initialRoute.instanceId || '');
  const [llmDetail, setLlmDetail] = useState<LlmGeneration | null>(null);
  const [removedLlmEvent, setRemovedLlmEvent] = useState<{ id: string; seq: number } | null>(null);
  const [pendingGalleryAssetId, setPendingGalleryAssetId] = useState(initialRoute.assetId);
  const [galleryPage, setGalleryPage] = useState(initialRoute.galleryPage);
  const [pendingNativePageTurn, setPendingNativePageTurn] = useState<PendingNativePageTurn | null>(null);
  const [detailError, setDetailError] = useState('');
  const [detailRefresh, setDetailRefresh] = useState(0);
  const [historyRefreshSeq, setHistoryRefreshSeq] = useState(0);
  const [loginRefresh, setLoginRefresh] = useState(0);
  const [refreshingJobs, setRefreshingJobs] = useState(false);
  const instanceRetentionKeys = useRef<Record<string, string>>({});
  const overviewSequenceRef = useRef(0);
  const appliedOverviewSequenceRef = useRef(0);
  const detailSequenceRef = useRef(0);
  const resourceSequenceRef = useRef(0);
  const appliedResourceSequenceRef = useRef(0);

  const realEnabled = Boolean(settings?.real_enabled) && settings?.offline_mode !== true;
  const activeProvider: Provider = realEnabled ? 'colab' : 'mock';

  // Server-aggregated counts & readiness flags drive polling cadence and badges (never infer from 20-item summaries).
  const activeJobsCount = overview ? overview.active_jobs_count : 0;
  const hasAnyActiveJob = overview ? overview.has_active_jobs : false;
  const activeInstancesCount = overview ? overview.active_instances_count : 0;
  const hasActiveInstances = overview ? overview.has_active_instances : false;
  const onlineNativeReady = overview ? overview.native_ready : false;
  const hasActiveRecoveryPlans = recoveryPlans.length > 0;

  const openReverseWithFile = useCallback((file: File, label?: string) => {
    setReverseReview(null);
    setReverseLaunch({ kind: 'file', file, label, token: keyId() });
    setTab('创作');
  }, []);

  const requestNativePageTurn = useCallback((targetPage: number, edge: 'first' | 'last') => {
    setPendingNativePageTurn({ targetPage, edge });
    setGalleryPage(targetPage);
  }, []);

  const gs = useGalleryState({
    tab,
    desktop,
    pushToast,
    onUseReverseFile: openReverseWithFile,
    onRequestPageTurn: requestNativePageTurn,
    navBusy: Boolean(pendingNativePageTurn),
  });

  const favoriteNativeRef = useRef(gs.favoriteNative);
  favoriteNativeRef.current = gs.favoriteNative;

  const handleInitialAssetConsumed = useCallback(() => {
    setPendingGalleryAssetId('');
  }, []);

  const handleGalleryPageChange = useCallback((nextPage: number) => {
    setPendingNativePageTurn(null);
    setGalleryPage(nextPage);
  }, []);

  const handlePendingViewerTurnConsumed = useCallback(() => {
    setPendingNativePageTurn(null);
  }, []);

  const handleOpenNativeAsset = useCallback(
    (asset: NativeOutputAsset, ordered: NativeOutputAsset[], meta: NativePageMeta) => {
      gs.syncNativePageData(ordered, meta);
      gs.setNativeViewer(asset);
    },
    [gs.syncNativePageData, gs.setNativeViewer],
  );

  const handleFavoriteNativeAsset = useCallback((asset: NativeOutputAsset) => {
    void favoriteNativeRef.current(asset);
  }, []);

  useEffect(() => {
    if (typeof window === 'undefined') return;
    const onPrefChange = () => setShowTrainTab(loadShowTrainTab());
    window.addEventListener(TRAIN_TAB_PREF_EVENT, onPrefChange);
    window.addEventListener('storage', onPrefChange);
    return () => {
      window.removeEventListener(TRAIN_TAB_PREF_EVENT, onPrefChange);
      window.removeEventListener('storage', onPrefChange);
    };
  }, []);

  const visibleTabs = useMemo<MainTab[]>(() => {
    const base = desktop ? desktopTabs : mobileTabs;
    if (!showTrainTab) return base;
    const idx = base.indexOf('作品');
    if (idx === -1) return [...base, '炼丹'];
    return [...base.slice(0, idx + 1), '炼丹', ...base.slice(idx + 1)];
  }, [desktop, showTrainTab]);

  // Sync route state to URL hash & listen to browser back/forward
  const activeGalleryAssetId = tab === '作品' ? (gs.nativeViewer?.id || pendingGalleryAssetId) : '';
  const isTurningGalleryPage = Boolean(pendingNativePageTurn);
  useEffect(() => {
    if (typeof window === 'undefined') return;
    // Avoid pushing a mismatched intermediate #/gallery?page=N+1&asset=<pageN_id> hash while a cross-page viewer turn is loading.
    if (tab === '作品' && isTurningGalleryPage) return;
    const nextHash = formatHashRoute({
      tab,
      assetsSubTab,
      ...(tab === '炼丹' ? { trainSubTab, trainDatasetId, trainRunId } : {}),
      computeSubTab,
      settingsSection,
      ...(tab === '设置' && settingsSection === 'storage' ? { storageTab, storageFocus } : {}),
      jobId: tab === '监控' && computeSubTab === 'tasks' ? detailId : '',
      instanceId: tab === '监控' && computeSubTab === 'instances' ? inspectedInstanceId : '',
      assetId: activeGalleryAssetId,
      galleryPage: tab === '作品' ? galleryPage : 1,
    });
    if (lastRouteHash.current === nextHash) return;
    lastRouteHash.current = nextHash;
    if (window.location.hash !== nextHash) {
      window.history.pushState(null, '', nextHash);
    }
  }, [tab, assetsSubTab, trainSubTab, trainDatasetId, trainRunId, computeSubTab, settingsSection, storageTab, storageFocus, detailId, inspectedInstanceId, activeGalleryAssetId, galleryPage, isTurningGalleryPage]);

  useEffect(() => {
    if (typeof window === 'undefined') return;
    const onHashChange = () => {
      const parsed = parseHashRoute(window.location.hash);
      lastRouteHash.current = formatHashRoute(parsed);
      setTab(parsed.tab);
      setAssetsSubTab(parsed.assetsSubTab);
      if (parsed.trainSubTab) setTrainSubTab(parsed.trainSubTab);
      setTrainDatasetId(parsed.trainDatasetId || '');
      setTrainRunId(parsed.trainRunId || '');
      setComputeSubTab(parsed.computeSubTab);
      setSettingsSection(parsed.settingsSection);
      setStorageTab(parsed.storageTab || 'drive');
      setStorageFocus(parsed.storageFocus);
      setDetailId(parsed.jobId);
      setInspectedInstanceId(parsed.instanceId || '');
      setPendingGalleryAssetId(parsed.assetId);
      setGalleryPage(parsed.galleryPage);
      setPendingNativePageTurn(null);
      if (!parsed.assetId) gs.closeViewers();
    };
    window.addEventListener('hashchange', onHashChange);
    return () => window.removeEventListener('hashchange', onHashChange);
  }, [gs.closeViewers]);

  useEffect(() => {
    if (loggedIn || !authChecking) return;
    let alive = true;
    restoreSession().then((token) => {
      if (!alive) return;
      if (token) {
        setStudioLogout(false);
        try {
          const returnHash = sessionStorage.getItem(OIDC_RETURN_HASH_KEY);
          sessionStorage.removeItem(OIDC_RETURN_HASH_KEY);
          sessionStorage.removeItem(OIDC_REDIRECT_AT_KEY);
          if (returnHash && !window.location.hash) {
            window.location.hash = returnHash;
          }
        } catch {
          /* storage can be unavailable in private mode */
        }
        setManualLogout(false);
        setLoggedIn(true);
        setLoginRefresh((c) => c + 1);
      }
      setAuthChecking(false);
    });
    return () => { alive = false; };
  }, [loggedIn, authChecking]);

  useEffect(() => {
    const expire = () => setLoggedIn(false);
    const syncLogout = (event: StorageEvent) => {
      if (event.key === STUDIO_LOGOUT_KEY && event.newValue !== null) {
        setManualLogout(true);
        setAuthChecking(false);
        logout();
      }
    };
    window.addEventListener('gpu-auth-expired', expire);
    window.addEventListener('storage', syncLogout);
    return () => {
      window.removeEventListener('gpu-auth-expired', expire);
      window.removeEventListener('storage', syncLogout);
    };
  }, []);

  useEffect(() => {
    if (!loggedIn) {
      setDriveQuotaAlerts([]);
      return;
    }
    const controller = new AbortController();
    listDriveStorageAccounts(controller.signal)
      .then((res) => {
        if (!controller.signal.aborted) setDriveQuotaAlerts(res.quota_alerts || []);
      })
      .catch(() => {});
    return () => controller.abort();
  }, [loggedIn, loginRefresh]);

  const openDriveStorage = useCallback((focus?: StorageFocus) => {
    setSettingsSection('storage');
    setStorageTab('drive');
    setStorageFocus(focus);
    setTab('设置');
  }, []);

  useEffect(() => {
    if (!loggedIn) return;
    let alive = true;
    getGpuSettings()
      .then((value) => {
        if (alive) setSettings(value);
      })
      .catch((cause) => alive && setError(apiMessage(cause)));
    return () => { alive = false; };
  }, [loggedIn, loginRefresh]);

  const refreshOverview = useCallback(async (signal?: AbortSignal, options?: { bumpHistory?: boolean }) => {
    const seq = ++overviewSequenceRef.current;
    if (!signal) setRefreshingJobs(true);
    try {
      const nextOverview = await getGpuOverview(20, signal);
      if (signal?.aborted || seq < appliedOverviewSequenceRef.current) return;

      const recentJobs = nextOverview.recent_jobs || [];
      const recentInstances = nextOverview.recent_instances || [];
      const recentActiveJobsCount = recentJobs.filter(isActiveJobSummary).length;
      const recentActiveInstancesCount = recentInstances.filter(isActiveInstanceSummary).length;

      const [overflowActiveJobs, overflowActiveInstances] = await Promise.all([
        nextOverview.active_jobs_total > recentActiveJobsCount
          ? listAllActiveGpuJobs(signal).catch(() => null)
          : Promise.resolve(null),
        nextOverview.active_instances_count > recentActiveInstancesCount
          ? listAllActiveGpuInstances(signal).catch(() => null)
          : Promise.resolve(null),
      ]);
      if (signal?.aborted || seq < appliedOverviewSequenceRef.current) return;

      appliedOverviewSequenceRef.current = seq;
      setOverview(nextOverview);
      setJobs(
        overflowActiveJobs
          ? mergeActiveWithRecent(overflowActiveJobs, recentJobs, (item) => item.id)
          : uniqueBy(recentJobs, (item) => item.id),
      );
      setInstances(
        overflowActiveInstances
          ? mergeActiveWithRecent(overflowActiveInstances, recentInstances, (item) => instanceIdOf(item))
          : uniqueBy(recentInstances, (item) => instanceIdOf(item)),
      );
      setJobError('');
      if (options?.bumpHistory) {
        setHistoryRefreshSeq((value) => value + 1);
      }
    } catch (cause) {
      if (!signal?.aborted && seq >= appliedOverviewSequenceRef.current) {
        setJobError(apiMessage(cause));
      }
    } finally {
      if (!signal) setRefreshingJobs(false);
    }
  }, []);

  const refreshResources = useCallback(async (signal?: AbortSignal) => {
    const seq = ++resourceSequenceRef.current;
    try {
      const [accountResult, recoveryResult] = await Promise.all([
        apiFetch<unknown>('/api/gpu/accounts', { signal }),
        getRecoveryStatus(signal).catch(() => null),
      ]);
      if (signal?.aborted || seq < appliedResourceSequenceRef.current) return;
      appliedResourceSequenceRef.current = seq;
      const nextAccounts = (Array.isArray(accountResult) ? accountResult : record(accountResult) && Array.isArray(accountResult.data) ? accountResult.data : []) as GpuAccount[];
      setAccounts(uniqueBy(nextAccounts, (account) => account.account_id));
      setAccountsLoaded(true);
      if (recoveryResult && Array.isArray(recoveryResult.active_plans)) {
        setRecoveryPlans(recoveryResult.active_plans);
      }
    } catch {
      /* retry on next poll */
    }
  }, []);

  const refreshAllMonitorState = useCallback((options?: { bumpHistory?: boolean }) => {
    void refreshResources();
    void refreshOverview(undefined, options);
  }, [refreshOverview, refreshResources]);

  useEffect(() => {
    resourceRefresh.current = () => refreshAllMonitorState({ bumpHistory: true });
    return () => { resourceRefresh.current = null; };
  }, [refreshAllMonitorState]);

  useSmartPoll(async (signal) => {
    try { await refreshUsage(signal); } catch { /* Retry on the next refresh. */ }
  }, {
    enabled: loggedIn,
    active: tab === '监控' || tab === '设置' || tab === '原生 ComfyUI' || hasActiveInstances,
    activeMs: 10000,
    idleMs: 25000,
  });

  useSmartPoll(refreshResources, {
    enabled: loggedIn,
    active: hasActiveInstances || hasAnyActiveJob || hasActiveRecoveryPlans || tab === '监控',
    activeMs: 5000,
    idleMs: 25000,
  });

  const refreshJobs = useCallback(async (signal?: AbortSignal) => {
    await refreshOverview(signal, signal ? undefined : { bumpHistory: true });
  }, [refreshOverview]);

  useSmartPoll(refreshOverview, {
    enabled: loggedIn,
    active: hasAnyActiveJob || hasActiveInstances || hasActiveRecoveryPlans || (tab === '监控' && (computeSubTab === 'tasks' || computeSubTab === 'instances')),
    activeMs: 4000,
    idleMs: 20000,
  });

  useEffect(() => {
    if (tab !== '监控' || computeSubTab !== 'tasks') {
      setDetailId('');
      setLlmDetail(null);
    }
    if (tab !== '监控' || computeSubTab !== 'instances') {
      setInspectedInstanceId('');
    }
  }, [tab, computeSubTab]);

  const fetchDetailJob = useCallback(async (targetId: string, signal?: AbortSignal) => {
    const seq = ++detailSequenceRef.current;
    try {
      const job = await getGpuJob(targetId, signal);
      if (!signal?.aborted && seq === detailSequenceRef.current && job.id === targetId) {
        setDetail(job);
        setDetailError('');
      }
    } catch (cause) {
      if (!signal?.aborted && seq === detailSequenceRef.current) {
        setDetailError(apiMessage(cause));
      }
    }
  }, []);

  useEffect(() => {
    if (!detailId || !loggedIn) {
      detailSequenceRef.current += 1;
      setDetail(null);
      setDetailError('');
      return;
    }
    const controller = new AbortController();
    setDetailError('');
    void fetchDetailJob(detailId, controller.signal);
    return () => {
      controller.abort();
    };
  }, [detailId, detailRefresh, loggedIn, fetchDetailJob]);

  const detailIsNonTerminal = Boolean(
    detailId
    && loggedIn
    && tab === '监控'
    && computeSubTab === 'tasks'
    && detail?.id === detailId
    && !terminalStates.has(String(detail.state || '').toLowerCase()),
  );

  useSmartPoll(
    useCallback(async (signal) => {
      if (!detailId) return;
      await fetchDetailJob(detailId, signal);
    }, [detailId, fetchDetailJob]),
    {
      enabled: detailIsNonTerminal,
      active: detailIsNonTerminal,
      activeMs: 4000,
      idleMs: 12000,
      immediate: false,
    },
  );

  async function action(name: string, fn: () => Promise<void>) {
    setError('');
    setLoading(name);
    try {
      await fn();
    } catch (cause) {
      const msg = apiMessage(cause);
      setError(msg);
      pushToast(msg, 'error');
    } finally {
      setLoading('');
    }
  }

  async function clearJobs(request: JobClearRequest) {
    await action('clear-jobs', async () => {
      const res = await clearGpuJobHistory({
        scope: request.scope,
        job_ids: request.jobIds,
        include_system: request.includeSystem,
      });
      if (detailId && res.cleared > 0) setDetailId('');
      await refreshJobs();
      pushToast(res.cleared ? `已清理 ${res.cleared} 条历史任务` : '没有可清理的任务记录', 'info');
    });
  }

  async function checkGpu() {
    setSpecs([]);
    setSpecsNote('');
    await action('check', async () => {
      const [currentAccounts, currentSettings] = await Promise.all([
        apiFetch<GpuAccount[]>('/api/gpu/accounts'),
        getGpuSettings(),
      ]);
      setAccounts(uniqueBy(currentAccounts, (account) => account.account_id));
      setSettings(currentSettings);
      const checkRequest = resolveGpuCheckRequest(currentSettings, currentAccounts, null);
      if (checkRequest.provider === 'mock') {
        setSpecs(await getGpuComputeSpecs('mock'));
        setSpecsNote(checkRequest.reason === 'offline'
          ? '站点处于离线测试模式，下面是「模拟」GPU，不是真实 Colab 机器。'
          : checkRequest.reason === 'real_disabled'
            ? '真实 GPU 未启用，下面是「模拟」GPU，不是真实 Colab 机器。'
            : '账号池没有已连接且启用的 Google 账号，下面是「模拟」GPU。请先到「设置」完成授权。');
        return;
      }
      setSpecs(await getGpuComputeSpecs('colab', checkRequest.accountId));
      setSpecsNote('已按账号池选择 Google 账号并查询 Colab：有申请资格不等于现在一定有空闲 GPU。');
    });
  }

  async function stopCompute() {
    await action('stop', async () => {
      const result = await stopGpuCompute();
      const cancelled = typeof result?.cancelled === 'number' ? result.cancelled : null;
      setConfirm(null);
      if (cancelled === 0) {
        pushToast('当前没有运行中的任务；保留中的空闲实例不会被自动关闭，如需关机请在实例列表中手动停止。', 'info');
      } else if (cancelled !== null && cancelled > 0) {
        pushToast(`已发出 ${cancelled} 个任务的取消请求；不会自动释放保留中的空闲实例。`, 'info');
      } else {
        pushToast('已发出取消任务请求；不会自动释放保留中的空闲实例。', 'info');
      }
      await refreshOverview(undefined, { bumpHistory: true });
    });
  }

  function openInstanceWorkbench(instance: GpuInstanceSummary) {
    const id = instanceIdOf(instance);
    if (!id) return;
    setInspectedInstanceId(id);
    setComputeSubTab('instances');
    setTab('监控');
  }

  async function retainJob(job: GpuJobSummary) {
    const instanceId = String(job.instance_id || '');
    if (!instanceId) { setJobError('该任务尚未分配实例，暂不能保留。'); return; }
    await action('retain', async () => {
      const operation = `retain:${instanceId}`;
      const writeKey = instanceRetentionKeys.current[operation] ||= `retain:${instanceId}:${keyId()}`;
      const updatedInstance = await apiFetch<GpuInstance>(`/api/gpu/instances/${encodeURIComponent(instanceId)}/retention`, {
        method: 'PATCH',
        headers: { 'Idempotency-Key': writeKey },
        body: JSON.stringify({ retention_mode: 'retain', idle_minutes: 30 }),
      });
      delete instanceRetentionKeys.current[operation];
      setInstances((current) => {
        const index = current.findIndex((item) => item.instance_id === updatedInstance.instance_id);
        const resolvedIndex = index >= 0 ? index : current.findIndex((item) => instanceIdOf(item) === instanceIdOf(updatedInstance));
        if (resolvedIndex < 0) return uniqueBy([updatedInstance, ...current], (instance) => instanceIdOf(instance));
        if ((current[resolvedIndex].version ?? 0) > (updatedInstance.version ?? 0)) return current;
        const next = [...current];
        next[resolvedIndex] = { ...next[resolvedIndex], ...updatedInstance, id: instanceIdOf(updatedInstance), instance_id: instanceIdOf(updatedInstance) };
        return next;
      });
      pushToast('已确认保留当前 GPU 机器', 'success');
      await refreshOverview(undefined, { bumpHistory: true });
    });
  }

  const keyStateRef = useRef({
    gs, detailId, llmDetail, tab, computeSubTab, confirm, showGpuStatus,
  });
  keyStateRef.current = {
    gs, detailId, llmDetail, tab, computeSubTab, confirm, showGpuStatus,
  };

  useEffect(() => {
    function onKeyDown(e: KeyboardEvent) {
      const state = keyStateRef.current;
      const target = e.target as HTMLElement | null;
      const typing = target && (target.tagName === 'INPUT' || target.tagName === 'TEXTAREA' || target.tagName === 'SELECT' || target.isContentEditable);
      const hasOverlayDialog = Boolean(
        document.querySelector('[role="dialog"][aria-modal="true"]:not([data-gallery-viewer-dialog="true"]):not([data-detail-drawer="true"])'),
      );
      if (e.key === 'Escape') {
        if (document.fullscreenElement) return;
        if (document.querySelector('[data-lightbox="true"]')) return;
        if (state.gs.confirmDeleteNative) state.gs.setConfirmDeleteNative(null);
        else if (state.confirm) setConfirm(null);
        else if (state.showGpuStatus) setShowGpuStatus(false);
        else if (hasOverlayDialog) return;
        else if (state.gs.activeViewerItem) state.gs.closeViewers();
        else if (state.tab === '监控' && state.computeSubTab === 'tasks' && (state.detailId || state.llmDetail)) {
          setDetailId('');
          setLlmDetail(null);
        }
      } else if (!typing && !hasOverlayDialog && state.gs.activeViewerItem && !state.confirm && !state.gs.confirmDeleteNative && !state.showGpuStatus) {
        if (e.key === 'ArrowLeft') { e.preventDefault(); state.gs.stepActiveViewer(-1); }
        else if (e.key === 'ArrowRight') { e.preventDefault(); state.gs.stepActiveViewer(1); }
      }
    }
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, []);

  useBodyScrollLock(Boolean(
    loggedIn && (
      confirm
      || ((detailId || llmDetail) && tab === '监控' && computeSubTab === 'tasks')
      || (gs.activeViewerItem && !gs.inlineViewer)
    ),
  ));

  if (authChecking) {
    return (
      <main className="login">
        <section className="loginCard">
          <div className="brand">
            <span className="brandMark"><Triangle size={16} strokeWidth={1.6} aria-hidden /></span>
            <h1>Colab GPU Studio</h1>
          </div>
          <p className="muted">正在恢复登录会话…</p>
        </section>
      </main>
    );
  }

  if (!loggedIn) {
    return (
      <LoginScreen
        manualLogout={manualLogout}
        onLoggedIn={() => {
          setStudioLogout(false);
          setManualLogout(false);
          setLoggedIn(true);
          setLoginRefresh((c) => c + 1);
        }}
      />
    );
  }

  const inspectedJob = detail?.id === detailId ? detail : null;

  function inspectJob(id: string) {
    setLlmDetail(null);
    setDetailError('');
    if (id === detailId && tab === '监控' && computeSubTab === 'tasks') setDetailRefresh((value) => value + 1);
    setDetailId(id);
  }

  function inspectLlm(item: LlmGeneration) {
    setDetailId('');
    setDetailError('');
    setLlmDetail(item);
  }

  function navigate(next: MainTab) {
    setShowGpuStatus(false);
    if (next === tab) return;
    gs.closeViewers();
    setDetailId('');
    setLlmDetail(null);
    setTab(next);
    window.scrollTo(0, 0);
  }

  function toggleGpuStatus() {
    setShowGpuStatus((curr) => {
      const next = !curr;
      if (next) {
        const now = Date.now();
        if (now - lastStatusRefreshRef.current >= 3000) {
          lastStatusRefreshRef.current = now;
          void refreshResources();
          void refreshOverview();
          void refreshUsage().catch(() => {});
        }
      }
      return next;
    });
  }

  function handleGpuStatusAction(actionTarget: GpuStatusActionTarget) {
    if (actionTarget.kind === 'job') {
      openJobFromViewer(actionTarget.jobId);
      return;
    }
    if (actionTarget.kind === 'compute') {
      setComputeSubTab(actionTarget.label === '前往保护检查' || actionTarget.label === '前往算力检查' ? 'guard' : 'instances');
      navigate('监控');
    } else if (actionTarget.kind === 'native') {
      navigate('原生 ComfyUI');
    } else if (actionTarget.kind === 'train') {
      if (actionTarget.subTab) setTrainSubTab(actionTarget.subTab);
      navigate('炼丹');
    } else if (actionTarget.kind === 'jobs') {
      setComputeSubTab('tasks');
      navigate('监控');
    } else if (actionTarget.kind === 'gallery') {
      navigate('作品');
    } else if (actionTarget.kind === 'models') {
      setAssetsSubTab('models');
      navigate('资产');
    }
  }

  function openJobFromViewer(jobId: string) {
    gs.closeViewers();
    const target = jobs.find((j) => j.id === jobId);
    if (target && isSystemJob(target)) {
      setShowSystemJobs(true);
    }
    setComputeSubTab('tasks');
    setTab('监控');
    inspectJob(jobId);
    window.scrollTo(0, 0);
  }

  const viewerNode = gs.activeViewerItem && (
    <Suspense fallback={<p className="muted small" role="status">正在加载预览…</p>}>
      <GalleryViewer
        item={gs.activeViewerItem}
        navCount={gs.activeNavCount}
        navIndex={gs.activeNavIndex}
        nextPreviewUrl={gs.nextPreviewUrl}
        navBusy={Boolean(pendingNativePageTurn)}
        inlineViewer={gs.inlineViewer}
        viewerJob={null}
        viewerJobError=""
        error={gs.galleryError}
        importingRef={gs.importingNativeRef}
        nativeActionBusyMode={gs.nativeImageAction}
        onStep={gs.stepActiveViewer}
        onClose={() => {
          setPendingNativePageTurn(null);
          gs.closeViewers();
        }}
        onError={gs.setGalleryError}
        onToast={pushToast}
        onOpenJob={openJobFromViewer}
        onQuickSetNativeWorkflowCover={async (asset, workflowKey, workflowTitle) => {
          const sep = workflowKey.indexOf(':');
          if (sep <= 0) return;
          const src = workflowKey.slice(0, sep);
          const path = workflowKey.slice(sep + 1);
          if ((src !== 'comfy' && src !== 'warmup') || !path) return;
          try {
            await patchNativeWorkflowPrefs({
              items: [{ source: src, path, cover_asset_id: nativeCoverAssetId(asset.id) }],
            });
            clearCachedWorkspaceOverview();
            pushToast(`已将此图设为「${workflowTitle || path}」的封面`, 'success');
          } catch (cause) {
            pushToast(`设置封面失败：${apiMessage(cause)}`, 'error');
          }
        }}
        onFilterNativeByWorkflow={(workflowKey) => {
          setNativeGalleryWorkflowFilter(workflowKey);
          setGalleryPage(1);
          setPendingNativePageTurn(null);
          setTab('作品');
          if (!desktop) gs.closeViewers();
        }}
        onPickNativeWorkflowCover={async (asset) => {
          try {
            const overview = await getNativeWorkspaceOverview(false);
            const list = [
              ...(overview.workflows?.active || []),
              ...(overview.workflows?.warmup || []).filter((w) => !w.bound_to_canvas_path),
              ...(overview.workflows?.archived || []),
            ];
            if (!list.length) {
              pushToast('暂无可用的原生工作流，请先到「资产 → 工作流」导入或同步工作流', 'warning');
              return;
            }
            setCoverPickerWorkflows(list);
            setCoverPickerAsset(asset);
          } catch (cause) {
            pushToast(`读取原生工作流失败：${apiMessage(cause)}`, 'error');
          }
        }}
        onFavoriteNative={(asset) => void gs.favoriteNative(asset)}
        onNativeAssetUpdated={(updated, opts) =>
          gs.patchNativeOutputs([updated], {
            previousId: opts?.previousId,
            refresh: opts?.refreshGallery,
          })
        }
        onReverseNativeOutput={gs.reverseNativeOutput}
        onImportNativeWorkflow={(payload) => {
          setPendingNativeImport(payload);
          gs.closeViewers();
          setAssetsSubTab('workflows');
          setTab('资产');
        }}
        onBindNativeWorkflowApi={adminRole ? async ({ asset, apiGraph, label }) => {
          try {
            const overview = await getNativeWorkspaceOverview(false);
            const canvasList = overview.workflows?.active || [];
            if (!canvasList.length) {
              pushToast('暂无可绑定的原生画布工作流，请先到「资产 → 工作流」导入画布工作流', 'warning');
              return;
            }
            setApiBindTarget({ asset, apiGraph, label, workflows: canvasList });
          } catch (cause) {
            pushToast(`读取原生工作流失败：${apiMessage(cause)}`, 'error');
          }
        } : undefined}
        onInspectWorkflowModels={(handoff) => {
          setPendingModelInspect(handoff);
          writeStoredWorkflowInspect({ ...readStoredWorkflowInspect(), open: true });
          gs.closeViewers();
          setAssetsSubTab('models');
          setTab('资产');
        }}
        onEditMossLayout={(payload) => {
          setMossLayoutLaunch(payload);
          gs.closeViewers();
          setTab('创作');
          window.scrollTo(0, 0);
        }}
        onDeleteNative={gs.setConfirmDeleteNative}
      />
    </Suspense>
  );

  return (
    <div className="app">
      <header className="topbar">
        <div className="brand">
          <span className="brandMark"><Triangle size={16} strokeWidth={1.6} aria-hidden /></span>
          <span className="brandText">
            <strong>Colab GPU Studio</strong>
            <small>{settings?.offline_mode ? '离线演示' : '原生 ComfyUI 工作台'}</small>
          </span>
        </div>
        <div className="topbarActions">
          <GpuStatusPopover
            open={showGpuStatus}
            desktop={desktop}
            settings={settings}
            instances={instances}
            jobs={jobs}
            usage={usage}
            workflows={[]}
            recoveryPlans={recoveryPlans}
            accounts={accounts}
            driveQuotaAlerts={driveQuotaAlerts}
            onOpenAccounts={() => { setSettingsSection('accounts'); navigate('设置'); }}
            onOpenDriveStorage={() => openDriveStorage()}
            onToggle={toggleGpuStatus}
            onClose={closeGpuStatus}
            onAction={handleGpuStatusAction}
          />
          <button
            className="iconButton mobileSettings"
            type="button"
            aria-label="打开设置"
            aria-current={tab === '设置' ? 'page' : undefined}
            onClick={() => navigate('设置')}
          >
            <SettingsIcon size={18} strokeWidth={1.6} aria-hidden />
          </button>
        </div>
      </header>

      <nav
        className="bottomNav"
        aria-label="工作区导航"
        data-tab-count={visibleTabs.length}
        style={{ '--nav-cols': visibleTabs.length } as CSSProperties}
      >
        {visibleTabs.map((item) => {
          const Icon = tabIcons[item];
          return (
            <button
              key={item}
              type="button"
              data-tab={item}
              title={item}
              aria-label={item === '设置' ? '打开设置' : undefined}
              aria-current={tab === item ? 'page' : undefined}
              onClick={() => navigate(item)}
            >
              <Icon size={20} strokeWidth={1.6} aria-hidden />
              <span>{desktop ? item : (mobileLabels[item] || item)}</span>
              {item === '监控' && activeJobsCount > 0 && <span className="tabBadge">{activeJobsCount}</span>}
            </button>
          );
        })}
      </nav>

      <main className={styles.page}>
        <Suspense fallback={<p className="muted small" role="status">正在加载页面…</p>}>
          {tab === '创作' && (
            <NativeCreatePage
              desktop={desktop}
              adminRole={adminRole}
              realEnabled={realEnabled}
              provider={activeProvider}
              accounts={accounts}
              balances={usage?.accounts}
              instances={instances}
              initialWorkflow={initialCreateWorkflow}
              onConsumeInitialWorkflow={() => setInitialCreateWorkflow(null)}
              mossLayoutLaunch={mossLayoutLaunch}
              onConsumeMossLayoutLaunch={() => setMossLayoutLaunch(null)}
              llmApplyLaunch={llmApplyLaunch}
              onConsumeLlmApplyLaunch={() => setLlmApplyLaunch(null)}
              reverseLaunch={reverseLaunch}
              onConsumeReverseLaunch={() => setReverseLaunch(null)}
              reverseReview={reverseReview}
              onConsumeReverseReview={() => setReverseReview(null)}
              onJob={(job) => {
                setJobs((current) => [job, ...current.filter((item) => item.id !== job.id)]);
                void refreshOverview(undefined, { bumpHistory: true });
              }}
              onOpenNative={() => navigate('原生 ComfyUI')}
              onOpenWorkflows={() => { setAssetsSubTab('workflows'); navigate('资产'); }}
              onOpenNativeGallery={() => navigate('作品')}
              onOpenSettings={() => { setSettingsSection('integrations'); navigate('设置'); }}
              onRefreshUsage={refreshUsage}
              onToast={pushToast}
            />
          )}

          {tab === '原生 ComfyUI' && (
            <NativeComfyPage
              migrationValidation={migrationValidation}
              usage={usage}
              accounts={accounts}
              accountsLoaded={accountsLoaded}
              instances={instances}
              desktop={desktop}
              onOpenSettings={() => { setSettingsSection('accounts'); navigate('设置'); }}
              onOpenCompute={() => { setComputeSubTab('instances'); navigate('监控'); }}
            />
          )}

          {tab === '资产' && (
            <div className={styles.stack}>
              <div className={styles.gallerySourceBar}>
                <Segmented<AssetsSubTab>
                  ariaLabel="资产分类"
                  value={assetsSubTab}
                  onChange={setAssetsSubTab}
                  options={[
                    { value: 'workflows', label: '工作流', icon: <Workflow size={15} strokeWidth={1.6} aria-hidden /> },
                    { value: 'models', label: '模型库', icon: <Boxes size={15} strokeWidth={1.6} aria-hidden /> },
                  ]}
                />
              </div>

              {assetsSubTab === 'workflows' ? (
                <NativeWorkflowManagerPage
                  adminRole={adminRole}
                  onlineNativeReady={onlineNativeReady}
                  pendingImport={pendingNativeImport}
                  onConsumePendingImport={() => setPendingNativeImport(null)}
                  onInspectWorkflowModels={(handoff) => {
                    setPendingModelInspect(handoff);
                    writeStoredWorkflowInspect({ ...readStoredWorkflowInspect(), open: true });
                    setAssetsSubTab('models');
                  }}
                  onOpenNative={() => navigate('原生 ComfyUI')}
                  onOpenInCreate={(ref) => {
                    setInitialCreateWorkflow(ref);
                    navigate('创作');
                  }}
                  onToast={pushToast}
                />
              ) : (
                <ModelLibraryPage
                  accounts={accountsLoaded ? accounts : undefined}
                  balances={usage?.accounts}
                  pendingInspect={pendingModelInspect}
                  onConsumePendingInspect={() => setPendingModelInspect(null)}
                  onSendLoraToRepairStudio={showTrainTab ? (model) => {
                    const inferredArch = inferTrainArchFromModel(model) || undefined;
                    setPendingRepairLora({
                      source_kind: 'model_library',
                      id: model.id,
                      arch: inferredArch,
                      filename: model.filename,
                      size_bytes: model.size ?? model.expected_size ?? undefined,
                    });
                    setTrainSubTab('fizgig');
                    navigate('炼丹');
                    pushToast(
                      `已将模型库 LoRA「${model.display_name || model.filename}」挂载到原生 Fizgig Repair Studio${inferredArch ? `（已自动匹配 ${inferredArch.toUpperCase()} 底模预设）` : ''}`,
                      'success',
                    );
                  } : undefined}
                />
              )}
            </div>
          )}

          {tab === '作品' && (
            <div className={styles.detailWorkspace} data-gallery>
              <NativeGalleryPanel
                inspectedId={desktop ? gs.nativeViewer?.id || '' : undefined}
                initialAssetId={pendingGalleryAssetId}
                onInitialAssetConsumed={handleInitialAssetConsumed}
                currentPage={galleryPage}
                onPageChange={handleGalleryPageChange}
                pendingViewerTurn={pendingNativePageTurn}
                onPendingViewerTurnConsumed={handlePendingViewerTurnConsumed}
                onPageDataChange={gs.syncNativePageData}
                fallbackToday={usage?.local_date}
                refreshToken={gs.nativeRefreshToken}
                workflowFilter={nativeGalleryWorkflowFilter}
                onWorkflowFilterChange={setNativeGalleryWorkflowFilter}
                favoriteOverrides={gs.nativeFavOverrides}
                imgbedOverrides={gs.nativeImgBedOverrides}
                deletedIds={gs.nativeDeletedIds}
                onOpen={handleOpenNativeAsset}
                onFavorite={handleFavoriteNativeAsset}
                onAssetsUpdated={gs.patchNativeOutputs}
                onToast={pushToast}
                onBatchDelete={gs.batchRemoveNative}
                onBatchDownload={gs.batchDownloadNative}
                onOpenStorageGovernance={() => openDriveStorage('outputs')}
                showTrainTab={showTrainTab}
              />

              {desktop && (
                <section className={`${styles.card} ${styles.inspector} ${styles.assetInspector}`} aria-label="作品详情">
                  {viewerNode || (
                    <>
                      <h2>作品详情</h2>
                      <p className="muted small">
                        选择原生作品查看原图、视频，支持收藏、上传图床、设为工作流封面、反推提示词与提取 PNG 工作流（键盘 ← / → 切换）。
                      </p>
                    </>
                  )}
                </section>
              )}
            </div>
          )}

          {tab === '炼丹' && (
            <TrainStudioPage
              subTab={trainSubTab}
              onSubTabChange={setTrainSubTab}
              datasetId={trainDatasetId}
              onDatasetIdChange={setTrainDatasetId}
              runId={trainRunId}
              onRunIdChange={setTrainRunId}
              accounts={accounts}
              balances={usage?.accounts}
              adminRole={adminRole}
              onOpenSettings={() => { setSettingsSection('accounts'); navigate('设置'); }}
              externalRepairLora={pendingRepairLora}
              onConsumeExternalRepairLora={() => setPendingRepairLora(null)}
              onOpenGallery={() => navigate('作品')}
              onOpenInstanceCenter={() => { setComputeSubTab('instances'); navigate('监控'); }}
              onTryLoraInCreate={(modelName) => {
                navigate('创作');
                pushToast(`已跳转创作页，可在 LoRA 参数中选用已入库的「${modelName}」`, 'success');
              }}
              onRefreshInstances={() => resourceRefresh.current?.()}
              onToast={pushToast}
            />
          )}

          {tab === '监控' && (
            <ComputePage
              settings={settings}
              usage={usage}
              canEditGuard={adminRole}
              subTab={computeSubTab}
              onSubTabChange={setComputeSubTab}
              onRefreshUsage={refreshUsage}
              instances={instances}
              activeInstancesCount={activeInstancesCount}
              nativeReady={onlineNativeReady}
              historyRefreshSeq={historyRefreshSeq}
              selectedInstanceId={inspectedInstanceId}
              onSelectInstanceId={setInspectedInstanceId}
              recoveryPlans={recoveryPlans}
              onOpenWorkbench={openInstanceWorkbench}
              onOpenNative={() => navigate('原生 ComfyUI')}
              onRefreshInstances={() => resourceRefresh.current?.()}
              onStop={() => setConfirm('stop')}
              onCheck={() => void checkGpu()}
              onClearSpecs={() => {
                setSpecs([]);
                setSpecsNote('');
              }}
              loadingStop={loading === 'stop'}
              loadingCheck={loading === 'check'}
              specs={specs}
              specsNote={specsNote}
              error={error}
              activeJobsCount={activeJobsCount}
              tasksSlot={(
                <TasksPanel
                  embedded
                  active={computeSubTab === 'tasks'}
                  jobs={jobs}
                  activeJobsCount={activeJobsCount}
                  historyRefreshSeq={historyRefreshSeq}
                  showSystemJobs={showSystemJobs}
                  onShowSystemJobsChange={setShowSystemJobs}
                  workflows={[]}
                  error={jobError}
                  refreshing={refreshingJobs}
                  clearingHistory={loading === 'clear-jobs'}
                  onRefresh={() => void refreshJobs()}
                  onCancel={(id) => void action('cancel', async () => { await cancelGpuJob(id); await refreshOverview(undefined, { bumpHistory: true }); })}
                  onDetail={(job) => inspectJob(job.id)}
                  selectedId={detailId}
                  onLlmDetail={(item) => inspectLlm(item)}
                  selectedLlmId={llmDetail?.id}
                  onLlmDeleted={(id) => {
                    if (llmDetail?.id === id) setLlmDetail(null);
                  }}
                  onLlmCleared={() => setLlmDetail(null)}
                  removedLlmEvent={removedLlmEvent}
                  onRetain={(job) => void retainJob(job)}
                  onClearHistory={clearJobs}
                  onInstance={(job) => {
                    const targetInstanceId = String(job.instance_id || '');
                    if (targetInstanceId) {
                      setInspectedInstanceId(targetInstanceId);
                      setComputeSubTab('instances');
                      setTab('监控');
                    }
                  }}
                />
              )}
            />
          )}

          {tab === '设置' && (
            <SettingsPanel
              accounts={accounts}
              accountsLoaded={accountsLoaded}
              section={settingsSection}
              onSectionChange={setSettingsSection}
              storageTab={storageTab}
              onStorageTabChange={(next) => {
                setStorageTab(next);
                if (next !== 'drive') setStorageFocus(undefined);
              }}
              storageFocus={storageFocus}
              onOpenNativeWorkspace={validation => {
                setMigrationValidation(validation);
                if (validation) void refreshResources();
                navigate('原生 ComfyUI');
              }}
              onOpenGallery={() => navigate('作品')}
              onOpenModels={() => {
                setAssetsSubTab('models');
                navigate('资产');
              }}
              onOpenDatasets={() => {
                setShowTrainTab(true);
                setTrainSubTab('datasets');
                navigate('炼丹');
              }}
              onLocalStorageMutated={() => {
                void refreshJobs();
                if (detailId) setDetailRefresh((value) => value + 1);
              }}
              onAccountsChange={(nextAccounts) => {
                setAccounts(nextAccounts);
                void refreshOverview(undefined, { bumpHistory: true });
                void refreshUsage().catch(() => {});
              }}
              showTrainTab={showTrainTab}
              onShowTrainTabChange={setShowTrainTab}
              settings={settings}
              usage={usage}
              canEditGuard={adminRole}
              desktop={desktop}
              error={error}
              onLogout={async () => {
                setError('');
                setManualLogout(true);
                try {
                  await logoutSession();
                  clearCachedWorkspaceOverview();
                  setStudioLogout(true);
                  setLoggedIn(false);
                } catch (err) {
                  setManualLogout(false);
                  const message = err instanceof Error ? err.message : '退出登录未确认，服务端会话可能仍有效，请重试';
                  setError(message);
                  pushToast(message, 'error');
                  throw err;
                }
              }}
              onBack={() => setTab('创作')}
            />
          )}
        </Suspense>
      </main>

      {confirm === 'stop' && (
        <div className={styles.dialogBackdrop} role="presentation" onClick={() => setConfirm(null)}>
          <section
            className={styles.dialog}
            role="dialog"
            aria-modal="true"
            aria-label="确认停止"
            onClick={(e) => e.stopPropagation()}
          >
            <h2>停止全部任务？</h2>
            <p className="muted">会取消所有正在运行或排队中的任务，不会自动关闭保留中的空闲实例（如需关机，请在下方「实例」列表中手动停止）。已经花掉的 CU 不会退回。</p>
            <div className="actions">
              <button className="button secondary" type="button" onClick={() => setConfirm(null)}>取消</button>
              <button className="button danger" type="button" onClick={() => void stopCompute()}>确认停止</button>
            </div>
          </section>
        </div>
      )}

      <ConfirmDialog
        open={Boolean(gs.confirmDeleteNative)}
        title="移入 Google Drive 回收站？"
        description={gs.confirmDeleteNative ? `将把原生作品「${gs.confirmDeleteNative.filename}」移入 Google Drive 回收站。` : ''}
        confirmLabel="移至回收站"
        danger
        onCancel={() => gs.setConfirmDeleteNative(null)}
        onConfirm={() => {
          if (gs.confirmDeleteNative) void gs.removeNative(gs.confirmDeleteNative);
          gs.setConfirmDeleteNative(null);
        }}
      />

      {detailId && tab === '监控' && computeSubTab === 'tasks' && (
        <div className={styles.drawerBackdrop} role="presentation" onClick={() => setDetailId('')}>
          <aside
            className={`${styles.drawer} ${styles.jobDetailDrawer}`}
            role="dialog"
            aria-modal="true"
            aria-label="任务详情"
            data-detail-drawer="true"
            onClick={(event) => event.stopPropagation()}
          >
            <Suspense fallback={<div className={styles.drawerBody}><p className="muted small" role="status">正在加载详情…</p></div>}>
              <JobDetailInspector
                inDrawer
                detailId={detailId}
                detailError={detailError}
                inspectedJob={inspectedJob}
                workflows={[]}
                onApplyReverse={(job) => { setReverseLaunch(null); setReverseReview(job); navigate('创作'); }}
                onClose={() => setDetailId('')}
              />
            </Suspense>
          </aside>
        </div>
      )}

      {llmDetail && tab === '监控' && computeSubTab === 'tasks' && (
        <div className={styles.drawerBackdrop} role="presentation" onClick={() => setLlmDetail(null)}>
          <aside
            className={`${styles.drawer} ${styles.jobDetailDrawer}`}
            role="dialog"
            aria-modal="true"
            aria-label="提示词详情"
            data-detail-drawer="true"
            onClick={(event) => event.stopPropagation()}
          >
            <Suspense fallback={<div className={styles.drawerBody}><p className="muted small" role="status">正在加载提示词详情…</p></div>}>
              <LlmGenerationInspector
                inDrawer
                generationId={llmDetail.id}
                initialItem={llmDetail}
                onClose={() => setLlmDetail(null)}
                onApplyToCreate={(item) => {
                  const jsonText =
                    item.parsed?.json_output != null
                      ? JSON.stringify(item.parsed.json_output, null, 2)
                      : null;
                  setLlmApplyLaunch({
                    token: keyId(),
                    workflowKey: item.workflow_key || null,
                    workflowTitle: item.workflow_title || null,
                    positive: item.parsed?.positive || '',
                    negative: item.parsed?.negative || '',
                    jsonText,
                  });
                  setLlmDetail(null);
                  navigate('创作');
                }}
                onDeleted={(deletedId) => {
                  setLlmDetail(null);
                  setRemovedLlmEvent((prev) => ({ id: deletedId, seq: (prev?.seq || 0) + 1 }));
                }}
              />
            </Suspense>
          </aside>
        </div>
      )}

      {gs.activeViewerItem && !gs.inlineViewer && (
        <div className={styles.dialogBackdrop} role="presentation" onClick={gs.closeViewers}>
          <section
            className={styles.dialog}
            role="dialog"
            aria-modal="true"
            aria-label="查看作品"
            data-gallery-viewer-dialog="true"
            onClick={(event) => event.stopPropagation()}
          >
            {viewerNode}
          </section>
        </div>
      )}

      {coverPickerAsset && (
        <Suspense fallback={null}>
          <SetNativeWorkflowCoverModal
            asset={coverPickerAsset}
            workflows={coverPickerWorkflows}
            onClose={() => setCoverPickerAsset(null)}
            onSaved={(msg) => {
              setCoverPickerAsset(null);
              pushToast(msg, 'success');
            }}
          />
        </Suspense>
      )}

      {apiBindTarget && (
        <Suspense fallback={null}>
          <BindNativeOutputToWorkflowModal
            asset={apiBindTarget.asset}
            apiGraph={apiBindTarget.apiGraph}
            label={apiBindTarget.label}
            workflows={apiBindTarget.workflows}
            onClose={() => setApiBindTarget(null)}
            onBound={(msg) => {
              setApiBindTarget(null);
              pushToast(msg, 'success');
            }}
          />
        </Suspense>
      )}

      <ToastStack items={toasts} onDismiss={(id) => setToasts((curr) => curr.filter((item) => item.id !== id))} />
    </div>
  );
}
