import { Suspense, lazy, useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { LoginScreen } from './components/LoginScreen';
import { MoveProjectDialog, NewProjectDialog, ProjectSheet } from './components/ProjectDialogs';
import { GpuStatusPopover } from './components/GpuStatusPopover';
import type { GpuStatusActionTarget } from './lib/gpu-status-summary';
import type { JobClearRequest } from './pages/JobsPage';
import { useGalleryState, type GallerySource } from './hooks/useGalleryState';
import {
  Sparkles, Zap, Image as ImageIcon, Cpu, Settings as SettingsIcon, Folder, ChevronDown, Plus,
  Triangle, Boxes, Workflow, HardDrive, Layers,
} from 'lucide-react';
import {
  apiFetch, apiMessage, cancelGpuJob, clearGpuJobHistory,
  createProject, deleteProject,
  getGpuComputeSpecs, getGpuJob, getGpuJobs, listGpuInstances,
  getRecoveryStatus, getGpuSettings, getGpuUsage, getProjects,
  isLoggedIn, logout, logoutSession, renameProject, restoreSession,
  setDefaultProject, stopGpuCompute,
  type ComputeSpec, type GalleryAsset, type GpuJob, type GpuSettings,
  type GpuUsage, type Project, type Provider, type RecoveryPlan,
} from './lib/gpu-api';
import type { GpuAccount, GpuInstance } from './components/AccountDirectory';
import type { ReverseLaunchSource } from './components/ImageReverseModal';
import { isReversibleImageMime } from './lib/reference-action-prefs';
import { Segmented } from './components/ui';
import { ConfirmDialog, ToastStack, type ToastItem } from './components/Feedback';
import { resolveGpuCheckRequest } from './lib/colab-check';
import { isSystemJob, pickInitialProjectId, projectOptionLabel, projectTitleById } from './lib/project-label';
import { OIDC_REDIRECT_AT_KEY, OIDC_RETURN_HASH_KEY, STUDIO_LOGOUT_KEY, hasStudioLogout, setStudioLogout } from './lib/oidc-auth';
import {
  readStoredWorkflowInspect,
  writeStoredWorkflowInspect,
  type PendingWorkflowDependencyInspect,
} from './lib/model-library';
import {
  getNativeWorkspaceOverview,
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
} from './lib/route-state';
import {
  instanceIdOf, keyId, record, savedProjectId, saveProjectId, uniqueBy,
} from './lib/create-runtime-prefs';
import styles from './gpu.module.css';

const NativeCreatePage = lazy(() => import('./pages/NativeCreatePage').then((m) => ({ default: m.NativeCreatePage })));
const NativeComfyPage = lazy(() => import('./pages/NativeComfyPage').then((m) => ({ default: m.NativeComfyPage })));
const NativeWorkflowManagerPage = lazy(() => import('./pages/NativeWorkflowManagerPage').then((m) => ({ default: m.NativeWorkflowManagerPage })));
const ModelLibraryPage = lazy(() => import('./pages/ModelLibraryPage').then((m) => ({ default: m.ModelLibraryPage })));
const SetNativeWorkflowCoverModal = lazy(() => import('./components/NativeWorkflowModals').then((m) => ({ default: m.SetNativeWorkflowCoverModal })));
const SettingsPanel = lazy(() => import('./pages/SettingsPage').then((m) => ({ default: m.SettingsPanel })));
const GalleryPanel = lazy(() => import('./pages/GalleryPage').then((m) => ({ default: m.GalleryPanel })));
const TasksPanel = lazy(() => import('./pages/JobsPage').then((m) => ({ default: m.TasksPanel })));
const ComputePage = lazy(() => import('./pages/ComputePage').then((m) => ({ default: m.ComputePage })));
const JobDetailInspector = lazy(() => import('./components/JobDetailInspector').then((m) => ({ default: m.JobDetailInspector })));
const GalleryViewer = lazy(() => import('./components/GalleryViewer').then((m) => ({ default: m.GalleryViewer })));
const NativeGalleryPanel = lazy(() => import('./components/NativeGalleryPanel').then((m) => ({ default: m.NativeGalleryPanel })));

const mobileTabs: MainTab[] = ['创作', '原生 ComfyUI', '资产', '作品', '任务', '算力'];
const desktopTabs: MainTab[] = ['创作', '原生 ComfyUI', '资产', '作品', '任务', '算力', '设置'];
const tabIcons: Record<MainTab, typeof Sparkles> = {
  创作: Sparkles,
  '原生 ComfyUI': Workflow,
  资产: Layers,
  作品: ImageIcon,
  任务: Zap,
  算力: Cpu,
  设置: SettingsIcon,
};
const mobileLabels: Partial<Record<MainTab, string>> = { '原生 ComfyUI': '原生' };
const terminalStates = new Set(['completed', 'succeeded', 'failed', 'failed_final', 'cancelled', 'cancelled_local', 'blocked']);
const activeInstanceStates = new Set([
  'requested',
  'allocating',
  'preparing',
  'ready',
  'busy',
  'retained_idle',
  'releasing',
  'quarantined',
  'cleanup_pending',
  'unknown',
]);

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
  const [assetsSubTab, setAssetsSubTab] = useState<AssetsSubTab>(initialRoute.assetsSubTab);
  const [computeSubTab, setComputeSubTab] = useState<ComputeSubTab>(initialRoute.computeSubTab);
  const [settingsSection, setSettingsSection] = useState<SettingsSection>(initialRoute.settingsSection);
  const [pendingModelInspect, setPendingModelInspect] = useState<PendingWorkflowDependencyInspect | null>(null);
  const [pendingNativeImport, setPendingNativeImport] = useState<PendingNativeWorkflowImport | null>(null);
  const [initialCreateWorkflow, setInitialCreateWorkflow] = useState<{ source: 'comfy' | 'warmup'; path: string } | null>(null);
  const [coverPickerAsset, setCoverPickerAsset] = useState<GalleryAsset | null>(null);
  const [coverPickerWorkflows, setCoverPickerWorkflows] = useState<WorkspaceWorkflowItem[]>([]);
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

  const [projects, setProjects] = useState<Project[]>([]);
  const [projectId, setProjectId] = useState('');
  const [jobsProjectFilter, setJobsProjectFilter] = useState('');
  const [showSystemJobs, setShowSystemJobs] = useState(false);
  const [moveDialog, setMoveDialog] = useState<{
    ids: string[];
    currentProjectId?: string;
    onMoved?: (movedIds: string[]) => void;
  } | null>(null);
  const [showProjectSheet, setShowProjectSheet] = useState(false);
  const [showNewProject, setShowNewProject] = useState(false);
  const [showGpuStatus, setShowGpuStatus] = useState(false);
  const closeGpuStatus = useCallback(() => setShowGpuStatus(false), []);
  const lastStatusRefreshRef = useRef(0);

  const [jobs, setJobs] = useState<GpuJob[]>([]);
  const [reverseReview, setReverseReview] = useState<GpuJob | null>(null);
  const [reverseLaunch, setReverseLaunch] = useState<ReverseLaunchSource | null>(null);
  const [llmLaunchAsset, setLlmLaunchAsset] = useState<GalleryAsset | null>(null);

  const [accounts, setAccounts] = useState<GpuAccount[]>([]);
  const [accountsLoaded, setAccountsLoaded] = useState(false);
  const [instances, setInstances] = useState<GpuInstance[]>([]);
  const [recoveryPlans, setRecoveryPlans] = useState<RecoveryPlan[]>([]);
  const resourceRefresh = useRef<(() => void) | null>(null);
  const [settings, setSettings] = useState<GpuSettings | null>(null);
  const [usage, setUsage] = useState<GpuUsage | null>(null);
  const usageSequence = useRef(0);
  const refreshUsage = useCallback(async (signal?: AbortSignal) => {
    const sequence = ++usageSequence.current;
    const value = await getGpuUsage(signal);
    if (!signal?.aborted && sequence === usageSequence.current) setUsage(value);
  }, []);
  const [specs, setSpecs] = useState<ComputeSpec[]>([]);
  const [specsNote, setSpecsNote] = useState('');
  const [error, setError] = useState('');
  const [jobError, setJobError] = useState('');
  const [loading, setLoading] = useState('');
  const [confirm, setConfirm] = useState<'stop' | null>(null);
  const [detail, setDetail] = useState<GpuJob | null>(null);
  const [detailId, setDetailId] = useState(initialRoute.jobId);
  const [detailError, setDetailError] = useState('');
  const [detailRefresh, setDetailRefresh] = useState(0);
  const [loginRefresh, setLoginRefresh] = useState(0);
  const [refreshingJobs, setRefreshingJobs] = useState(false);
  const instanceRetentionKeys = useRef<Record<string, string>>({});
  const jobSequence = useRef(0);
  const resourceSequenceRef = useRef(0);
  const appliedResourceSequenceRef = useRef(0);

  const activeProject = projects.find((p) => p.id === projectId);
  const realEnabled = Boolean(settings?.real_enabled) && settings?.offline_mode !== true;
  const activeProvider: Provider = realEnabled ? 'colab' : 'mock';
  const galleryOutputs = tab === '作品' || tab === '创作'
    ? jobs.flatMap((job) => job.output_asset_ids || []).join(',')
    : '';
  const detailRevision = jobs.find((job) => job.id === detailId)?.updated_at;

  const activeJobsCount = useMemo(
    () => jobs.filter((j) => !isSystemJob(j) && !terminalStates.has(String(j.state || '').toLowerCase())).length,
    [jobs],
  );
  const hasAnyActiveJob = useMemo(
    () => jobs.some((j) => !terminalStates.has(String(j.state || '').toLowerCase())),
    [jobs],
  );
  const hasActiveInstances = useMemo(
    () => instances.some((i) => !i.runtime_deleted && activeInstanceStates.has(String(i.state || '').toLowerCase())),
    [instances],
  );
  const onlineNativeReady = useMemo(
    () => instances.some(
      (i) =>
        !i.runtime_deleted
        && i.instance_pool === 'native'
        && ['ready', 'busy', 'retained_idle'].includes(String(i.state || '').toLowerCase()),
    ),
    [instances],
  );
  const hasActiveRecoveryPlans = recoveryPlans.length > 0;

  const openReverseWithFile = useCallback((file: File, label?: string) => {
    setReverseReview(null);
    setReverseLaunch({ kind: 'file', file, label, token: keyId() });
    setTab('创作');
  }, []);

  const gs = useGalleryState({
    projectId,
    projects,
    loggedIn,
    tab,
    desktop,
    galleryOutputs,
    initialRouteAssetId: initialRoute.assetId,
    pushToast,
    onUseReverseFile: openReverseWithFile,
  });

  function useAssetForReverse(asset: GalleryAsset) {
    if (!isReversibleImageMime(asset.mime)) {
      pushToast('当前作品不是可反推的图片格式', 'warning');
      return;
    }
    if (asset.local_offloaded === true) {
      pushToast('本地原图已清理，请先从图床拉回本地后再用作反推图', 'warning');
      return;
    }
    gs.closeViewers();
    setReverseReview(null);
    setReverseLaunch({
      kind: 'asset',
      assetId: asset.id,
      label: asset.filename ? `作品库 · ${asset.filename}` : '作品库',
      token: keyId(),
    });
    setTab('创作');
  }

  function sendAssetToLlmAssistant(asset: GalleryAsset) {
    if (!asset.mime.startsWith('image/')) {
      pushToast('提示词助手当前仅支持附带图片文件', 'warning');
      return;
    }
    if (asset.local_offloaded === true) {
      pushToast('本地原图已清理，请先从图床拉回本地', 'warning');
      return;
    }
    gs.closeViewers();
    setLlmLaunchAsset(asset);
    setTab('创作');
  }

  // Sync route state to URL hash & listen to browser back/forward
  useEffect(() => {
    if (typeof window === 'undefined') return;
    const nextHash = formatHashRoute({
      tab,
      assetsSubTab,
      computeSubTab,
      settingsSection,
      jobId: tab === '任务' ? detailId : '',
      assetId: gs.routeAssetId,
    });
    if (lastRouteHash.current === nextHash) return;
    lastRouteHash.current = nextHash;
    if (window.location.hash !== nextHash) {
      window.history.pushState(null, '', nextHash);
    }
  }, [tab, assetsSubTab, computeSubTab, settingsSection, detailId, gs.routeAssetId]);

  useEffect(() => {
    if (typeof window === 'undefined') return;
    const onHashChange = () => {
      const parsed = parseHashRoute(window.location.hash);
      lastRouteHash.current = formatHashRoute(parsed);
      setTab(parsed.tab);
      setAssetsSubTab(parsed.assetsSubTab);
      setComputeSubTab(parsed.computeSubTab);
      setSettingsSection(parsed.settingsSection);
      setDetailId(parsed.jobId);
      gs.setPendingRouteAssetId(parsed.assetId);
      gs.closeViewers();
      gs.setViewerList([]);
    };
    window.addEventListener('hashchange', onHashChange);
    return () => window.removeEventListener('hashchange', onHashChange);
  }, [gs.closeViewers, gs.setPendingRouteAssetId, gs.setViewerList]);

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
    if (!loggedIn) return;
    let alive = true;
    Promise.allSettled([getProjects(), getGpuSettings()]).then(([projR, setR]) => {
      if (!alive) return;
      if (projR.status === 'fulfilled') {
        setProjects(projR.value);
        const list = projR.value;
        setProjectId((curr) => {
          if (curr && list.some((p) => p.id === curr)) return curr;
          return pickInitialProjectId(list, savedProjectId());
        });
      } else {
        setError(apiMessage(projR.reason));
      }
      if (setR.status === 'fulfilled') setSettings(setR.value);
    }).catch((cause) => alive && setError(apiMessage(cause)));
    return () => { alive = false; };
  }, [loggedIn, loginRefresh]);

  const refreshResources = useCallback(async (signal?: AbortSignal) => {
    const seq = ++resourceSequenceRef.current;
    try {
      const [accountResult, instanceResult, recoveryResult] = await Promise.all([
        apiFetch<unknown>('/api/gpu/accounts', { signal }),
        listGpuInstances({}, signal),
        getRecoveryStatus(signal).catch(() => null),
      ]);
      if (signal?.aborted || seq < appliedResourceSequenceRef.current) return;
      appliedResourceSequenceRef.current = seq;
      const nextAccounts = (Array.isArray(accountResult) ? accountResult : record(accountResult) && Array.isArray(accountResult.data) ? accountResult.data : []) as GpuAccount[];
      const nextInstances = instanceResult as unknown as GpuInstance[];
      setAccounts(uniqueBy(nextAccounts, (account) => account.account_id));
      setAccountsLoaded(true);
      setInstances(uniqueBy(nextInstances, (instance) => instanceIdOf(instance)));
      if (recoveryResult && Array.isArray(recoveryResult.active_plans)) {
        setRecoveryPlans(recoveryResult.active_plans);
      }
    } catch {
      /* retry on next poll */
    }
  }, []);

  useEffect(() => {
    resourceRefresh.current = () => void refreshResources();
    return () => { resourceRefresh.current = null; };
  }, [refreshResources]);

  useSmartPoll(async (signal) => {
    try { await refreshUsage(signal); } catch { /* Retry on the next refresh. */ }
  }, {
    enabled: loggedIn,
    active: tab === '算力' || tab === '设置' || tab === '原生 ComfyUI' || hasActiveInstances,
    activeMs: 10000,
    idleMs: 25000,
  });

  useSmartPoll(refreshResources, {
    enabled: loggedIn,
    active: hasActiveInstances || hasAnyActiveJob || hasActiveRecoveryPlans || tab === '算力',
    activeMs: 5000,
    idleMs: 25000,
  });

  const refreshJobs = useCallback(async (signal?: AbortSignal) => {
    const seq = ++jobSequence.current;
    if (!signal) setRefreshingJobs(true);
    try {
      const next = await getGpuJobs(undefined, signal);
      if (!signal?.aborted && seq === jobSequence.current) {
        setJobs(next);
        setJobError('');
      }
    } catch (cause) {
      if (!signal?.aborted && seq === jobSequence.current) {
        setJobError(apiMessage(cause));
      }
    } finally {
      if (!signal) setRefreshingJobs(false);
    }
  }, []);

  useSmartPoll(refreshJobs, {
    enabled: loggedIn,
    active: hasAnyActiveJob || tab === '任务',
    activeMs: 4000,
    idleMs: 20000,
  });

  useEffect(() => {
    if (!detailId || !loggedIn) {
      setDetail(null);
      setDetailError('');
      return;
    }
    let alive = true;
    setDetailError('');
    getGpuJob(detailId).then((job) => {
      if (alive && job.id === detailId) setDetail(job);
    }).catch((cause) => {
      if (alive) setDetailError(apiMessage(cause));
    });
    return () => { alive = false; };
  }, [detailId, detailRevision, detailRefresh, loggedIn]);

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

  function chooseProject(id: string, opts?: { syncView?: boolean }) {
    setProjectId(id);
    saveProjectId(id);
    if (opts?.syncView) {
      if (tab === '作品') gs.setGalleryProjectFilter(id);
      if (tab === '任务') setJobsProjectFilter(id);
    }
  }

  async function createLocalProject(title: string): Promise<boolean> {
    try {
      const created = await createProject(title);
      setProjects((curr) => [created, ...curr.filter((item) => item.id !== created.id)]);
      chooseProject(created.id, { syncView: true });
      pushToast(`已创建项目「${created.title}」`, 'success');
      return true;
    } catch (cause) {
      pushToast(apiMessage(cause), 'error');
      return false;
    }
  }

  async function renameLocalProject(id: string, title: string): Promise<boolean> {
    try {
      const updated = await renameProject(id, title);
      setProjects((curr) => curr.map((item) => (item.id === id ? updated : item)));
      pushToast(`已重命名为「${updated.title}」`, 'success');
      return true;
    } catch (cause) {
      pushToast(apiMessage(cause), 'error');
      return false;
    }
  }

  async function setDefaultLocalProject(id: string): Promise<boolean> {
    try {
      const updated = await setDefaultProject(id);
      setProjects((curr) => curr.map((item) => ({ ...item, is_default: item.id === updated.id })));
      pushToast(`已将「${updated.title}」设为默认项目`, 'success');
      return true;
    } catch (cause) {
      pushToast(apiMessage(cause), 'error');
      return false;
    }
  }

  async function removeLocalProject(project: Project): Promise<boolean> {
    try {
      const id = project.id;
      await deleteProject(id);
      const nextList = projects.filter((item) => item.id !== id);
      setProjects(nextList);
      if (projectId === id) {
        const nextId = pickInitialProjectId(nextList, '');
        setProjectId(nextId);
        saveProjectId(nextId);
      }
      if (jobsProjectFilter === id) setJobsProjectFilter('');
      if (gs.galleryProjectFilter === id) gs.setGalleryProjectFilter('');
      pushToast('已删除项目', 'info');
      return true;
    } catch (cause) {
      pushToast(apiMessage(cause), 'error');
      return false;
    }
  }

  async function clearJobs(request: JobClearRequest) {
    await action('clear-jobs', async () => {
      const res = await clearGpuJobHistory({
        scope: request.scope,
        job_ids: request.jobIds,
        include_system: request.includeSystem,
        project_id: jobsProjectFilter || undefined,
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
    });
  }

  function openInstanceWorkbench(instance: GpuInstance) {
    const id = instanceIdOf(instance);
    if (!id) return;
    setComputeSubTab('instances');
    setTab('算力');
  }

  async function retainJob(job: GpuJob) {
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
      await refreshJobs();
    });
  }

  const keyStateRef = useRef({
    gs, detailId, tab, moveDialog, confirm, showProjectSheet, showNewProject, showGpuStatus,
  });
  keyStateRef.current = {
    gs, detailId, tab, moveDialog, confirm, showProjectSheet, showNewProject, showGpuStatus,
  };

  useEffect(() => {
    function onKeyDown(e: KeyboardEvent) {
      const state = keyStateRef.current;
      const target = e.target as HTMLElement | null;
      const typing = target && (target.tagName === 'INPUT' || target.tagName === 'TEXTAREA' || target.tagName === 'SELECT' || target.isContentEditable);
      if (e.key === 'Escape') {
        if (document.fullscreenElement) return;
        if (document.querySelector('[data-lightbox="true"]')) return;
        if (state.gs.confirmDeleteViewer) state.gs.setConfirmDeleteViewer(null);
        else if (state.gs.confirmDeleteNative) state.gs.setConfirmDeleteNative(null);
        else if (state.moveDialog) setMoveDialog(null);
        else if (state.confirm) setConfirm(null);
        else if (state.showNewProject) setShowNewProject(false);
        else if (state.showProjectSheet) setShowProjectSheet(false);
        else if (state.showGpuStatus) setShowGpuStatus(false);
        else if (state.gs.activeViewerItem) state.gs.closeViewers();
        else if (state.detailId && state.tab === '任务') setDetailId('');
      } else if (!typing && state.gs.activeViewerItem && !state.moveDialog && !state.confirm && !state.gs.confirmDeleteViewer && !state.gs.confirmDeleteNative && !state.showNewProject && !state.showProjectSheet && !state.showGpuStatus) {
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
      || (detailId && tab === '任务' && !desktop)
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
    setDetailError('');
    if (id === detailId && tab === '任务') setDetailRefresh((value) => value + 1);
    setDetailId(id);
  }

  function navigate(next: MainTab) {
    setShowGpuStatus(false);
    if (next === tab) return;
    gs.closeViewers();
    gs.setPendingRouteAssetId('');
    setDetailId('');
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
          void refreshJobs();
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
      setComputeSubTab(actionTarget.label === '前往算力检查' ? 'guard' : 'instances');
      navigate('算力');
    } else if (actionTarget.kind === 'native') {
      navigate('原生 ComfyUI');
    } else if (actionTarget.kind === 'jobs') {
      navigate('任务');
    } else if (actionTarget.kind === 'gallery') {
      navigate('作品');
    } else if (actionTarget.kind === 'models') {
      setAssetsSubTab('models');
      navigate('资产');
    }
  }

  function openJobFromViewer(jobId: string) {
    gs.closeViewers();
    gs.setPendingRouteAssetId('');
    const target = jobs.find((j) => j.id === jobId);
    if (jobsProjectFilter && target && target.project_id !== jobsProjectFilter) {
      setJobsProjectFilter('');
    }
    if (target && isSystemJob(target)) {
      setShowSystemJobs(true);
    }
    setTab('任务');
    inspectJob(jobId);
    window.scrollTo(0, 0);
  }

  function openOutputAsset(assetId: string) {
    gs.setGallerySource('studio');
    const existing = gs.allGallery.find((asset) => asset.id === assetId);
    if (existing) {
      if (gs.galleryProjectFilter && existing.project_id !== gs.galleryProjectFilter) {
        gs.setGalleryProjectFilter('');
      }
      gs.setViewerList(gs.galleryProjectFilter && existing.project_id === gs.galleryProjectFilter ? gs.projectGallery : gs.allGallery);
      gs.setViewer(existing);
    } else {
      gs.setPendingRouteAssetId(assetId);
    }
    setDetailId('');
    setTab('作品');
    window.scrollTo(0, 0);
  }

  const studioViewerAsset = gs.activeViewerItem?.kind === 'studio' ? gs.activeViewerItem.asset : null;
  const viewerNode = gs.activeViewerItem && (
    <Suspense fallback={<p className="muted small" role="status">正在加载预览…</p>}>
      <GalleryViewer
        item={gs.activeViewerItem}
        projectName={studioViewerAsset ? projectTitleById(studioViewerAsset.project_id, projects) : undefined}
        navCount={gs.activeNavCount}
        navIndex={gs.activeNavIndex}
        inlineViewer={gs.inlineViewer}
        viewerJob={gs.viewerJob}
        viewerJobError={gs.viewerJobError}
        error={gs.galleryError}
        importingRef={gs.importingNativeRef}
        nativeActionBusyMode={gs.nativeImageAction}
        onStep={gs.stepActiveViewer}
        onClose={gs.closeViewers}
        onError={gs.setGalleryError}
        onToast={pushToast}
        onOpenJob={openJobFromViewer}
        onFavoriteStudio={(asset) => void gs.favorite(asset)}
        onUseStudioForReverse={useAssetForReverse}
        onSendStudioToLlmAssistant={sendAssetToLlmAssistant}
        onPickNativeWorkflowCover={async (asset) => {
          try {
            const overview = await getNativeWorkspaceOverview(false);
            const list = [
              ...(overview.workflows?.active || []),
              ...(overview.workflows?.warmup || []),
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
        onMoveStudio={studioViewerAsset && projects.some((p) => p.id !== studioViewerAsset.project_id)
          ? (asset) => setMoveDialog({ ids: [asset.id], currentProjectId: asset.project_id })
          : undefined}
        onDeleteStudio={gs.setConfirmDeleteViewer}
        onStudioAssetUpdated={(updated) => gs.patchGalleryAssets([updated])}
        onFavoriteNative={(asset) => void gs.favoriteNative(asset)}
        onNativeAssetUpdated={(updated) => gs.patchNativeOutputs([updated])}
        onReverseNativeOutput={gs.reverseNativeOutput}
        onImportNativeWorkflow={(payload) => {
          setPendingNativeImport(payload);
          gs.closeViewers();
          setAssetsSubTab('workflows');
          setTab('资产');
        }}
        onInspectWorkflowModels={(handoff) => {
          setPendingModelInspect(handoff);
          writeStoredWorkflowInspect({ ...readStoredWorkflowInspect(), open: true });
          gs.closeViewers();
          setAssetsSubTab('models');
          setTab('资产');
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
          <button
            className="projectChip"
            type="button"
            aria-label="切换项目"
            title={activeProject ? `当前项目：${projectOptionLabel(activeProject, projects)}（点击切换与管理）` : '选择与管理项目'}
            onClick={() => { setShowGpuStatus(false); setShowProjectSheet(true); }}
          >
            <Folder size={15} strokeWidth={1.6} aria-hidden />
            <span>{activeProject ? projectOptionLabel(activeProject, projects) : '选择项目'}</span>
            <ChevronDown size={14} strokeWidth={1.6} aria-hidden />
          </button>
          <button className="iconButton" type="button" aria-label="新建项目" title="新建项目" onClick={() => { setShowGpuStatus(false); setShowNewProject(true); }}>
            <Plus size={18} strokeWidth={1.6} aria-hidden />
          </button>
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
            onOpenAccounts={() => { setSettingsSection('accounts'); navigate('设置'); }}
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

      <nav className="bottomNav" aria-label="工作区导航">
        {(desktop ? desktopTabs : mobileTabs).map((item) => {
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
              {item === '任务' && activeJobsCount > 0 && <span className="tabBadge">{activeJobsCount}</span>}
            </button>
          );
        })}
      </nav>

      <ProjectSheet
        open={showProjectSheet}
        projects={projects}
        projectId={projectId}
        onClose={() => setShowProjectSheet(false)}
        onSelect={(id) => chooseProject(id, { syncView: true })}
        onRename={renameLocalProject}
        onSetDefault={setDefaultLocalProject}
        onDelete={removeLocalProject}
      />
      <NewProjectDialog open={showNewProject} onClose={() => setShowNewProject(false)} onCreate={createLocalProject} />
      <MoveProjectDialog
        open={Boolean(moveDialog)}
        assetIds={moveDialog?.ids || []}
        currentProjectId={moveDialog?.currentProjectId}
        projects={projects}
        onClose={() => setMoveDialog(null)}
        onConfirm={async (ids, targetProjectId) => {
          const res = await gs.moveAssets(ids, targetProjectId);
          if (res.movedIds.length > 0) {
            moveDialog?.onMoved?.(res.movedIds);
          }
          return res;
        }}
      />

      <main className={styles.page}>
        <Suspense fallback={<p className="muted small" role="status">正在加载页面…</p>}>
          {tab === '创作' && (
            <NativeCreatePage
              projectId={projectId || null}
              projectTitle={projectId ? projectTitleById(projectId, projects) : undefined}
              desktop={desktop}
              realEnabled={realEnabled}
              provider={activeProvider}
              accounts={accounts}
              balances={usage?.accounts}
              instances={instances}
              gallery={gs.allGallery}
              initialWorkflow={initialCreateWorkflow}
              onConsumeInitialWorkflow={() => setInitialCreateWorkflow(null)}
              reverseLaunch={reverseLaunch}
              onConsumeReverseLaunch={() => setReverseLaunch(null)}
              reverseReview={reverseReview}
              onConsumeReverseReview={() => setReverseReview(null)}
              llmLaunchAsset={llmLaunchAsset}
              onConsumeLlmLaunchAsset={() => setLlmLaunchAsset(null)}
              onJob={(job) => {
                setJobs((current) => [job, ...current.filter((item) => item.id !== job.id)]);
                void refreshJobs();
              }}
              onOpenNative={() => navigate('原生 ComfyUI')}
              onOpenWorkflows={() => { setAssetsSubTab('workflows'); navigate('资产'); }}
              onOpenNativeGallery={() => { gs.setGallerySource('native'); navigate('作品'); }}
              onOpenSettings={() => { setSettingsSection('integrations'); navigate('设置'); }}
              onToast={pushToast}
            />
          )}

          {tab === '原生 ComfyUI' && (
            <NativeComfyPage
              usage={usage}
              accounts={accounts}
              accountsLoaded={accountsLoaded}
              instances={instances}
              desktop={desktop}
              onOpenSettings={() => { setSettingsSection('accounts'); navigate('设置'); }}
              onOpenCompute={() => { setComputeSubTab('instances'); navigate('算力'); }}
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
                  gallery={gs.allGallery}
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
                />
              )}
            </div>
          )}

          {tab === '作品' && (
            <div className={styles.stack}>
              <div className={styles.gallerySourceBar}>
                <Segmented<GallerySource>
                  ariaLabel="作品来源"
                  value={gs.gallerySource}
                  onChange={(next) => {
                    gs.setGallerySource(next);
                    gs.setGalleryError('');
                    gs.closeViewers();
                  }}
                  options={[
                    { value: 'native', label: '原生作品（Drive）', icon: <HardDrive size={15} strokeWidth={1.6} aria-hidden /> },
                    { value: 'studio', label: 'Studio 作品', icon: <ImageIcon size={15} strokeWidth={1.6} aria-hidden /> },
                  ]}
                />
              </div>

              <div className={styles.detailWorkspace} data-gallery>
                {gs.gallerySource === 'studio' ? (
                  <GalleryPanel
                    key={gs.galleryProjectFilter || '__all__'}
                    gallery={gs.projectGallery}
                    allGallery={gs.allGallery}
                    projects={projects}
                    projectFilter={gs.galleryProjectFilter}
                    onProjectFilterChange={gs.setGalleryProjectFilter}
                    workflows={[]}
                    error={gs.viewer ? '' : gs.galleryError}
                    refreshing={gs.refreshingGallery}
                    onRefresh={gs.refreshGallery}
                    inspectedId={desktop ? gs.viewer?.id || '' : undefined}
                    onFavorite={(asset) => void gs.favorite(asset)}
                    onBatchDelete={gs.batchRemove}
                    onBatchDownload={gs.batchDownloadStudio}
                    onRequestMove={(ids, opts) => setMoveDialog({ ids, currentProjectId: opts?.currentProjectId, onMoved: opts?.onMoved })}
                    onAssetsUpdated={gs.patchGalleryAssets}
                    onToast={pushToast}
                    onOpen={(asset, ordered) => {
                      gs.setViewerList(ordered || gs.projectGallery);
                      gs.setViewer(asset);
                      gs.setPendingRouteAssetId('');
                    }}
                    onGoCreate={() => navigate('创作')}
                  />
                ) : (
                  <NativeGalleryPanel
                    inspectedId={desktop ? gs.nativeViewer?.id || '' : undefined}
                    refreshToken={gs.nativeRefreshToken}
                    favoriteOverrides={gs.nativeFavOverrides}
                    imgbedOverrides={gs.nativeImgBedOverrides}
                    deletedIds={gs.nativeDeletedIds}
                    onOpen={(asset, ordered) => {
                      gs.setNativeViewerList(ordered);
                      gs.setNativeViewer(asset);
                    }}
                    onFavorite={(asset) => void gs.favoriteNative(asset)}
                    onAssetsUpdated={gs.patchNativeOutputs}
                    onToast={pushToast}
                    onBatchDelete={gs.batchRemoveNative}
                    onBatchDownload={gs.batchDownloadNative}
                  />
                )}

                {desktop && (
                  <section className={`${styles.card} ${styles.inspector} ${styles.assetInspector}`} aria-label="作品详情">
                    {viewerNode || (
                      <>
                        <h2>作品详情</h2>
                        <p className="muted small">
                          {gs.gallerySource === 'native'
                            ? '选择原生作品查看原图、视频，支持收藏、上传图床、反推提示词与提取 PNG 工作流（键盘 ← / → 切换）。'
                            : '选择作品查看原图、视频，支持反推提示词、发送给 LLM 助手与图床管理（键盘 ← / → 切换）。'}
                        </p>
                      </>
                    )}
                  </section>
                )}
              </div>
            </div>
          )}

          {tab === '任务' && (
            <div className={styles.detailWorkspace}>
              <TasksPanel
                jobs={jobs}
                projects={projects}
                projectFilter={jobsProjectFilter}
                onProjectFilterChange={setJobsProjectFilter}
                showSystemJobs={showSystemJobs}
                onShowSystemJobsChange={setShowSystemJobs}
                workflows={[]}
                error={jobError}
                refreshing={refreshingJobs}
                clearingHistory={loading === 'clear-jobs'}
                onRefresh={() => void refreshJobs()}
                onCancel={(id) => void action('cancel', async () => { await cancelGpuJob(id); await refreshJobs(); })}
                onRetry={() => pushToast('原生任务请在对应工作区重新发起', 'info')}
                onDetail={(job) => inspectJob(job.id)}
                selectedId={detailId}
                onRetain={(job) => void retainJob(job)}
                onClearHistory={clearJobs}
                onInstance={(job) => {
                  const instance = instances.find((item) => instanceIdOf(item) === String(job.instance_id || ''));
                  if (instance) {
                    setComputeSubTab('instances');
                    setTab('算力');
                  }
                }}
              />
              {desktop && (
                <section className={`${styles.card} ${styles.inspector}`} aria-label="任务详情">
                  <JobDetailInspector
                    detailId={detailId}
                    detailError={detailError}
                    inspectedJob={inspectedJob}
                    workflows={[]}
                    onOpenOutput={openOutputAsset}
                    onApplyReverse={(job) => { setReverseLaunch(null); setReverseReview(job); navigate('创作'); }}
                    onClose={() => setDetailId('')}
                  />
                </section>
              )}
            </div>
          )}

          {tab === '算力' && (
            <ComputePage
              settings={settings}
              usage={usage}
              canEditGuard={adminRole}
              subTab={computeSubTab}
              onSubTabChange={setComputeSubTab}
              onRefreshUsage={refreshUsage}
              instances={instances}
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
            />
          )}

          {tab === '设置' && (
            <SettingsPanel
              accounts={accounts}
              accountsLoaded={accountsLoaded}
              projects={projects}
              section={settingsSection}
              onSectionChange={setSettingsSection}
              onLocalStorageMutated={() => {
                void gs.refreshGallery();
                void refreshJobs();
                if (detailId) setDetailRefresh((value) => value + 1);
              }}
              onAccountsChange={setAccounts}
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
        open={Boolean(gs.confirmDeleteViewer)}
        title="删除此作品？"
        description={gs.confirmDeleteViewer ? `将永久删除「${gs.confirmDeleteViewer.filename || gs.confirmDeleteViewer.id}」，删除后无法恢复。` : ''}
        confirmLabel="确认删除"
        danger
        onCancel={() => gs.setConfirmDeleteViewer(null)}
        onConfirm={() => {
          if (gs.confirmDeleteViewer) void gs.remove(gs.confirmDeleteViewer);
          gs.setConfirmDeleteViewer(null);
        }}
      />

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

      {detailId && tab === '任务' && !desktop && (
        <div className={styles.dialogBackdrop} role="presentation" onClick={() => setDetailId('')}>
          <section className={styles.dialog} role="dialog" aria-modal="true" aria-label="任务详情" onClick={(event) => event.stopPropagation()}>
            <Suspense fallback={<p className="muted small" role="status">正在加载详情…</p>}>
              <JobDetailInspector
                detailId={detailId}
                detailError={detailError}
                inspectedJob={inspectedJob}
                workflows={[]}
                onOpenOutput={openOutputAsset}
                onApplyReverse={(job) => { setReverseLaunch(null); setReverseReview(job); navigate('创作'); }}
                onClose={() => setDetailId('')}
              />
            </Suspense>
          </section>
        </div>
      )}

      {gs.activeViewerItem && !gs.inlineViewer && (
        <div className={styles.dialogBackdrop} role="presentation" onClick={gs.closeViewers}>
          <section className={styles.dialog} role="dialog" aria-modal="true" aria-label="查看作品" onClick={(event) => event.stopPropagation()}>
            {viewerNode}
          </section>
        </div>
      )}

      {coverPickerAsset && (
        <Suspense fallback={null}>
          <SetNativeWorkflowCoverModal
            asset={coverPickerAsset}
            workflows={coverPickerWorkflows}
            gallery={gs.allGallery}
            onClose={() => setCoverPickerAsset(null)}
            onSaved={(msg) => {
              setCoverPickerAsset(null);
              pushToast(msg, 'success');
            }}
          />
        </Suspense>
      )}

      <ToastStack items={toasts} onDismiss={(id) => setToasts((curr) => curr.filter((item) => item.id !== id))} />
    </div>
  );
}
