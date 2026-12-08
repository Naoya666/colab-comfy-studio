import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  Activity,
  ArrowLeft,
  ArrowLeftRight,
  Check,
  Coins,
  Copy,
  Cpu,
  ExternalLink,
  HardDrive,
  Layers,
  Play,
  RefreshCw,
  RotateCcw,
  ScrollText,
  Search,
  Sparkles,
  Square,
  Timer,
  Trash2,
} from 'lucide-react';
import {
  apiMessage,
  cleanupNativeLocalStorage,
  freeNativeMemory,
  getInstanceInspector,
  getNativeLocalStorage,
  getWorkbench,
  restartNativeComfy,
  workbenchAction,
  type GpuParameter,
  type InstanceBillingSummary,
  type InstanceInspectorEvent,
  type InstanceInspectorResponse,
  type NativeLocalStorageOverview,
  type NativeTelemetry,
  type Workbench,
} from '../lib/gpu-api';
import { getInstanceHistory, type InstanceHistory, type InstanceHistoryJob } from '../lib/instance-history';
import { jobErrorRows } from '../lib/job-error-copy';
import { formatDuration, formatTiming, timingRows, type TimingDetail } from '../lib/job-history';
import { jobStageLabel, jobStateLabel } from '../lib/job-stage-rows';
import { formatInstanceTime as formatTime } from '../lib/instance-time';
import { gpuLabel } from '../lib/gpu-label';
import {
  canShowTransferButton,
  domainBadgeLabel,
  domainBadgeTone,
  formatVmElapsed,
  transferDisabledReason,
} from '../lib/domain-transfer';
import { isCreationPoolInstance } from '../lib/instance-submission';
import { useSmartPoll } from '../lib/smart-poll';
import type { GpuInstance } from './AccountDirectory';
import { ConfirmDialog } from './Feedback';
import { WorkflowGraphPreview, type WorkflowGraphPreviewData } from './WorkflowGraphPreview';
import styles from './v020.module.css';

export interface ReviewedWorkflow {
  workflow_key: string;
  workflow_version: string | number;
  model_id?: string;
  description?: string;
  mock?: boolean;
  parameters?: GpuParameter[];
  draft?: { values?: Record<string, unknown> };
  [key: string]: unknown;
}
export interface WorkbenchArtifact {
  id?: string;
  name?: string;
  filename?: string;
  mime?: string;
  thumbnail_url?: string;
  download_url?: string;
  status?: string;
  [key: string]: unknown;
}
export interface WorkbenchLog { id?: string; message?: string; created_at?: string; [key: string]: unknown; }
export interface InstanceWorkbenchState extends Workbench {
  allowed_workflows?: ReviewedWorkflow[];
  read_only?: boolean;
  comfy?: { available?: boolean; verified?: boolean };
  artifacts?: WorkbenchArtifact[];
  logs?: Array<WorkbenchLog | string>;
  parameters?: GpuParameter[];
  values?: Record<string, unknown>;
  graph?: unknown;
  [key: string]: unknown;
}
export interface WorkbenchApi {
  getInstanceWorkbench: (instanceId: string) => Promise<InstanceWorkbenchState>;
  getInstanceHistory: (instanceId: string) => Promise<InstanceHistory>;
  getInstanceInspector: (instanceId: string, refreshTelemetry?: boolean) => Promise<InstanceInspectorResponse>;
  workbenchAction: (instanceId: string, action: string, params: Record<string, unknown>, idempotencyKey: string) => Promise<unknown>;
}
export interface InstanceWorkbenchProps {
  instance: GpuInstance;
  api?: Partial<WorkbenchApi>;
  onBack?: () => void;
  onQueued?: (result: unknown) => void;
  onContinue?: (instance: GpuInstance) => void;
  onOpenNative?: () => void;
  onTransfer?: (instance: GpuInstance) => void;
  onRetain?: (instance: GpuInstance) => void;
  onStop?: (instance: GpuInstance) => void;
  onRefresh?: () => void;
}

type InspectorTab = 'overview' | 'jobs' | 'logs' | 'cache';
type JobFilter = 'all' | 'completed' | 'failed' | 'running' | 'artifacts';
type LogFilter = 'all' | 'instance' | 'job' | 'error';

interface UnifiedLogRow {
  key: string;
  timestamp: string;
  source: 'instance' | 'job';
  badge: string;
  state: string;
  isError: boolean;
  message: string;
  jobId?: string | null;
}

let keySequence = 0;
function newKey(prefix: string) { keySequence += 1; return `${prefix}-${Date.now().toString(36)}-${keySequence.toString(36)}`; }
function instanceId(instance: GpuInstance) { return instance.id || instance.instance_id || ''; }
function record(value: unknown): Record<string, unknown> { return value && typeof value === 'object' ? value as Record<string, unknown> : {}; }
function recordPayload(value: unknown): InstanceWorkbenchState {
  const body = record(value);
  return (body.data && typeof body.data === 'object' ? body.data : value || {}) as InstanceWorkbenchState;
}
function inspectorPayload(value: unknown): InstanceInspectorResponse {
  const body = record(value);
  return (body.data && typeof body.data === 'object' ? body.data : value || {}) as InstanceInspectorResponse;
}
function historyPayload(value: unknown): InstanceHistory {
  const body = record(value);
  const payload = body.data && typeof body.data === 'object' ? body.data : value;
  const result = record(payload);
  return {
    instance_id: String(result.instance_id || ''),
    offline: result.offline === true,
    source: String(result.source || 'persisted_job_history'),
    jobs: Array.isArray(result.jobs) ? result.jobs as InstanceHistoryJob[] : [],
  };
}
function safeAssetUrl(url?: string): string | null {
  if (!url) return null;
  if (url.startsWith('/') && !url.startsWith('//')) return url;
  if (typeof window === 'undefined') return null;
  try {
    const parsed = new URL(url, window.location.origin);
    return parsed.origin === window.location.origin ? parsed.pathname + parsed.search : null;
  } catch {
    return null;
  }
}
function shortId(value?: string | null): string {
  const raw = String(value || '').trim();
  if (!raw) return '—';
  return raw.length > 14 ? `#${raw.slice(0, 8)}` : raw;
}
function instanceStateLabel(value?: string): string {
  return ({
    requested: '请求中',
    allocating: '分配中',
    ready: '就绪',
    busy: '运行中',
    retained_idle: '保留空闲',
    transferring: '域转移中',
    releasing: '释放中',
    deleted: '已删除',
    unknown: '未知',
    cleanup_pending: '待清理',
    quarantined: '保护隔离',
  } as Record<string, string>)[String(value || '')] || value || '状态未知';
}
function poolName(pool?: string | null): string {
  return ({
    native: '原生 ComfyUI',
    creation: '创作池',
    ephemeral: '冒烟域',
  } as Record<string, string>)[String(pool || 'creation')] || String(pool || '—');
}
function sessionKindLabel(kind?: string | null): string {
  return ({
    native_comfy: '原生 ComfyUI 会话',
    smart_reuse: '创作池复用会话',
    single_job: '单任务会话',
    multi_domain: '跨域转移会话',
    smoke: '工作流冒烟',
    prep: '环境准备',
    model_transfer: '模型传输',
  } as Record<string, string>)[String(kind || '')] || String(kind || '—');
}
function billingStateLabel(state?: string | null): string {
  return ({
    open: '计费中',
    reconciling: '对账中',
    closed: '已结算',
  } as Record<string, string>)[String(state || '')] || String(state || '—');
}
function formatBytes(bytes?: number | null, digits = 2): string {
  if (typeof bytes !== 'number' || !Number.isFinite(bytes) || bytes < 0) return '—';
  const gib = bytes / (1024 ** 3);
  if (gib >= 1) return `${gib.toFixed(digits)} GiB`;
  const mib = bytes / (1024 ** 2);
  if (mib >= 1) return `${mib.toFixed(digits > 1 ? 1 : 0)} MiB`;
  const kib = bytes / 1024;
  return `${kib.toFixed(0)} KiB`;
}
function formatCu(value?: number | null, digits = 3): string {
  if (typeof value !== 'number' || !Number.isFinite(value)) return '—';
  return `${value.toFixed(digits)} CU`;
}
function formatMinutes(minutes?: number | null): string {
  if (typeof minutes !== 'number' || !Number.isFinite(minutes) || minutes < 0) return '—';
  return formatDuration(Math.round(minutes * 60));
}
function formatCountdown(deadline: string | number | null | undefined, nowSec: number): string {
  if (deadline == null || deadline === '') return '—';
  const epoch = typeof deadline === 'number'
    ? deadline
    : (Number.isFinite(Number(deadline)) ? Number(deadline) : Date.parse(deadline) / 1000);
  if (!Number.isFinite(epoch)) return '—';
  const rem = Math.ceil(epoch - nowSec);
  if (rem <= 0) return '已到期';
  const hrs = Math.floor(rem / 3600);
  const mins = Math.floor((rem % 3600) / 60);
  const secs = rem % 60;
  if (hrs > 0) return `剩余 ${hrs} 小时 ${mins} 分`;
  if (mins > 0) return `剩余 ${mins} 分 ${secs} 秒`;
  return `剩余 ${secs} 秒`;
}
function isInstanceActive(instance: GpuInstance): boolean {
  return ['requested', 'allocating', 'ready', 'busy', 'retained_idle', 'transferring', 'releasing']
    .includes(String(instance.state || '').toLowerCase()) && !instance.runtime_deleted;
}
function percentOf(used?: number | null, total?: number | null): number | null {
  if (typeof used !== 'number' || typeof total !== 'number' || !Number.isFinite(used) || !Number.isFinite(total) || total <= 0) {
    return null;
  }
  return Math.max(0, Math.min(100, (used / total) * 100));
}
function isErrorEvent(state?: string | null, reason?: string | null, message?: string | null): boolean {
  const combined = `${state || ''} ${reason || ''} ${message || ''}`.toLowerCase();
  return /fail|error|quarantine|abort|timeout|timed_out|oom|denied|missing|auth_lost|unhealthy/.test(combined);
}
function jobLabel(job: InstanceHistoryJob): string { return String(job.workflow_key || job.job_id || job.id || '历史任务'); }
function jobTiming(job: InstanceHistoryJob): Array<[string, string, string]> {
  const details = job.timing_details || {};
  const rows = new Map<string, [string, string, string]>(
    Object.entries(job.timings || {}).map(([name, seconds]) => [name, [name, jobStageLabel(name), formatDuration(seconds)]]),
  );
  for (const [name, detail] of Object.entries(details)) {
    if (!detail || typeof detail !== 'object') continue;
    const timing = detail as TimingDetail;
    if (timing.status === 'in_progress' || (typeof timing.seconds === 'number' && Number.isFinite(timing.seconds) && timing.seconds >= 0)) {
      rows.set(name, [name, jobStageLabel(name), formatTiming(timing)]);
    }
  }
  return [...rows.values()].map(([name, label, value]) => [name, label, timingRows(job).find((row) => row.key === name)?.value || value]);
}

const defaultWorkbenchApi: WorkbenchApi = {
  getInstanceWorkbench: async (id) => getWorkbench(id) as Promise<InstanceWorkbenchState>,
  getInstanceHistory: async (id) => historyPayload(await getInstanceHistory(id)),
  getInstanceInspector: async (id, refreshTelemetry = false) => inspectorPayload(await getInstanceInspector(id, refreshTelemetry)),
  workbenchAction: (id, action, params, key) => workbenchAction(id, action as Parameters<typeof workbenchAction>[1], params, key),
};

const DOMAIN_TONE_CLASS: Record<ReturnType<typeof domainBadgeTone>, string> = {
  creation: styles.domainCreation,
  native: styles.domainNative,
  ephemeral: styles.domainEphemeral,
  cpu: styles.domainCpu,
};

const HISTORY_COLLAPSED_LIMIT = 8;

export function InstanceWorkbench({
  instance,
  api,
  onBack,
  onContinue,
  onOpenNative,
  onTransfer,
  onRetain,
  onStop,
  onRefresh,
}: InstanceWorkbenchProps) {
  const workbenchApi = useMemo(() => ({ ...defaultWorkbenchApi, ...api }), [api]);
  const id = instanceId(instance);
  const [tab, setTab] = useState<InspectorTab>('overview');
  const [inspector, setInspector] = useState<InstanceInspectorResponse | null>(null);
  const [history, setHistory] = useState<InstanceHistory | null>(null);
  const [workbenchMeta, setWorkbenchMeta] = useState<InstanceWorkbenchState | null>(null);
  const [nativeStorage, setNativeStorage] = useState<NativeLocalStorageOverview | null>(null);
  const [storageLoading, setStorageLoading] = useState(false);
  const [storageError, setStorageError] = useState('');
  const [loading, setLoading] = useState(false);
  const [historyLoading, setHistoryLoading] = useState(false);
  const [historyError, setHistoryError] = useState('');
  const [status, setStatus] = useState('');
  const [error, setError] = useState('');
  const [busyAction, setBusyAction] = useState<string | null>(null);
  const [confirmRestart, setConfirmRestart] = useState(false);
  const [previewWorkflow, setPreviewWorkflow] = useState<ReviewedWorkflow | null>(null);
  const [copiedId, setCopiedId] = useState(false);
  const [copiedLogs, setCopiedLogs] = useState(false);

  // Filters
  const [jobFilter, setJobFilter] = useState<JobFilter>('all');
  const [showAllJobs, setShowAllJobs] = useState(false);
  const [logFilter, setLogFilter] = useState<LogFilter>('all');
  const [logQuery, setLogQuery] = useState('');

  const keyRef = useRef<Record<string, string>>({});
  const requestGeneration = useRef(0);
  const storageAttemptedRef = useRef<string>('');
  const workbenchAttemptedRef = useRef<string>('');

  const liveInstance: GpuInstance = useMemo(() => {
    const fromInspector = inspector?.instance;
    if (!fromInspector) return instance;
    return {
      ...instance,
      ...(fromInspector as unknown as Partial<GpuInstance>),
      id: id || fromInspector.instance_id,
      instance_id: id || fromInspector.instance_id,
    };
  }, [instance, inspector?.instance, id]);

  const active = isInstanceActive(liveInstance);
  const [clockSec, setClockSec] = useState(() => Math.floor(Date.now() / 1000));

  useEffect(() => {
    if (!active) return;
    setClockSec(Math.floor(Date.now() / 1000));
    const timer = window.setInterval(() => setClockSec(Math.floor(Date.now() / 1000)), 1000);
    return () => window.clearInterval(timer);
  }, [active]);

  const loadData = useCallback(async (targetId: string, generation: number, silent: boolean, refreshTelemetry = false) => {
    const current = () => generation === requestGeneration.current;
    if (!silent) {
      setLoading(true);
      setError('');
    }
    await Promise.all([
      workbenchApi.getInstanceInspector(targetId, refreshTelemetry).then((raw) => {
        if (!current()) return;
        setInspector(inspectorPayload(raw));
        if (!silent) setStatus('实例诊断数据已刷新。');
      }).catch((cause) => {
        if (current() && !silent) setError(apiMessage(cause));
      }).finally(() => {
        if (current() && !silent) setLoading(false);
      }),
      workbenchApi.getInstanceHistory(targetId).then((raw) => {
        if (!current()) return;
        setHistory(historyPayload(raw));
        setHistoryError('');
      }).catch((cause) => {
        if (current()) setHistoryError(apiMessage(cause));
      }).finally(() => {
        if (current()) setHistoryLoading(false);
      }),
    ]);
  }, [workbenchApi]);

  const loadNativeStorage = useCallback(async (generation = requestGeneration.current) => {
    setStorageLoading(true);
    setStorageError('');
    try {
      const overview = await getNativeLocalStorage();
      if (generation !== requestGeneration.current) return;
      setNativeStorage(overview);
    } catch (cause) {
      if (generation !== requestGeneration.current) return;
      setStorageError(apiMessage(cause));
    } finally {
      if (generation === requestGeneration.current) setStorageLoading(false);
    }
  }, []);

  const loadWorkbenchCatalog = useCallback(async (targetId: string, generation = requestGeneration.current) => {
    try {
      const raw = await workbenchApi.getInstanceWorkbench(targetId);
      if (generation !== requestGeneration.current) return;
      setWorkbenchMeta(recordPayload(raw));
    } catch {
      // Optional catalog for graph preview; ignore if unavailable.
    }
  }, [workbenchApi]);

  useEffect(() => {
    const generation = ++requestGeneration.current;
    storageAttemptedRef.current = '';
    workbenchAttemptedRef.current = '';
    setInspector(null);
    setHistory(null);
    setWorkbenchMeta(null);
    setNativeStorage(null);
    setStorageError('');
    setPreviewWorkflow(null);
    setBusyAction(null);
    setStatus('');
    setError('');
    setHistoryError('');
    setHistoryLoading(Boolean(id));
    setShowAllJobs(false);
    setJobFilter('all');
    setLogFilter('all');
    setLogQuery('');
    if (!id) {
      setHistoryLoading(false);
      return;
    }
    void loadData(id, generation, false, false);
  }, [id, loadData]);

  useEffect(() => {
    if (!id || tab !== 'cache') return;
    const generation = requestGeneration.current;
    const rt = inspector?.runtime;
    if (
      rt?.is_native_live
      && rt.native_ready
      && !rt.native_restarting
      && rt.native_storage_mode === 'local'
      && !nativeStorage
      && !storageLoading
      && !storageError
      && storageAttemptedRef.current !== id
    ) {
      storageAttemptedRef.current = id;
      void loadNativeStorage(generation);
    }
    if (!workbenchMeta && workbenchAttemptedRef.current !== id) {
      workbenchAttemptedRef.current = id;
      void loadWorkbenchCatalog(id, generation);
    }
  }, [id, tab, inspector?.runtime, nativeStorage, storageLoading, storageError, workbenchMeta, loadNativeStorage, loadWorkbenchCatalog]);

  useSmartPoll(
    useCallback(async () => {
      if (!id) return;
      await loadData(id, requestGeneration.current, true, false);
    }, [id, loadData]),
    {
      enabled: Boolean(id) && active,
      active: true,
      activeMs: 10000,
      idleMs: 25000,
      immediate: false,
    },
  );

  function keyFor(action: string) { return keyRef.current[action] ||= newKey(`inspector-${action}`); }
  function clearKey(action: string) { delete keyRef.current[action]; }

  const handleManualRefresh = () => {
    if (!id) return;
    void loadData(id, requestGeneration.current, false, true);
    if (tab === 'cache' && inspector?.runtime?.is_native_live && inspector.runtime.native_storage_mode === 'local') {
      void loadNativeStorage();
    }
    onRefresh?.();
  };

  const handleCopyId = async () => {
    if (!id || typeof navigator === 'undefined' || !navigator.clipboard) return;
    try {
      await navigator.clipboard.writeText(id);
      setCopiedId(true);
      window.setTimeout(() => setCopiedId(false), 1800);
    } catch {
      // Clipboard unavailable
    }
  };

  const handleFreeMemory = async () => {
    if (busyAction) return;
    setBusyAction('free_memory');
    setError('');
    setStatus('正在向原生 ComfyUI 发送显存与节点缓存清理指令…');
    try {
      const result = await freeNativeMemory({ unload_models: true, free_memory: true });
      if (result.after) {
        setInspector((prev) => prev ? { ...prev, runtime: { ...prev.runtime, telemetry: result.after } } : prev);
      }
      if (result.deferred_by_queue) {
        setStatus('已发送清理指令；当前有任务执行中，将在任务完成后自动释放显存与节点缓存。');
      } else {
        const parts: string[] = [];
        if (result.vram_freed_bytes != null && result.vram_freed_bytes >= 32 * 1024 * 1024) {
          parts.push(`显存释放 ${formatBytes(result.vram_freed_bytes)}`);
        }
        if (result.ram_freed_bytes != null && result.ram_freed_bytes >= 32 * 1024 * 1024) {
          parts.push(`内存释放 ${formatBytes(result.ram_freed_bytes)}`);
        }
        setStatus(
          parts.length
            ? `已释放显存与节点缓存（${parts.join('，')}；不删除磁盘模型文件）。`
            : '已执行显存与节点缓存清理（不删除磁盘模型文件）。',
        );
      }
    } catch (cause) {
      setError(apiMessage(cause));
      setStatus('');
    } finally {
      setBusyAction(null);
    }
  };

  const handleRestartNative = async () => {
    if (!id || busyAction) return;
    setConfirmRestart(false);
    setBusyAction('restart_native');
    setError('');
    setStatus('正在提交原生 ComfyUI 软重启请求…');
    try {
      const result = await restartNativeComfy(id, keyFor('restart_native'));
      clearKey('restart_native');
      setStatus(`已触发原生 ComfyUI 重启（任务 ${shortId(result.restart_id)}），物理 GPU 将保持在线。`);
      void loadData(id, requestGeneration.current, true, true);
      onRefresh?.();
    } catch (cause) {
      setError(apiMessage(cause));
      setStatus('');
    } finally {
      setBusyAction(null);
    }
  };

  const handleQuickCleanup = async (kind: 'temp' | 'partials' | 'hf') => {
    if (busyAction) return;
    setBusyAction(`cleanup_${kind}`);
    setStorageError('');
    setStatus('正在清理容器临时缓存…');
    try {
      const payload = kind === 'temp'
        ? { clean_comfy_temp: true }
        : kind === 'partials'
          ? { clean_partials: true }
          : { clean_hf_cache: true };
      const res = await cleanupNativeLocalStorage(payload);
      setNativeStorage(res.storage);
      setStatus(`清理完成，预计释放 ${formatBytes(res.freed_bytes_estimated)}（当前可用空间 ${formatBytes(res.disk_free_after)}）。`);
      void loadData(id, requestGeneration.current, true, true);
    } catch (cause) {
      setStorageError(apiMessage(cause));
      setStatus('');
    } finally {
      setBusyAction(null);
    }
  };

  const loadGraphPreview = useCallback(async (): Promise<WorkflowGraphPreviewData> => {
    if (!previewWorkflow) throw new Error('未选择工作流');
    const result = recordPayload(
      await workbenchApi.workbenchAction(
        id,
        'get_reviewed_graph',
        { workflow_key: previewWorkflow.workflow_key, workflow_version: previewWorkflow.workflow_version },
        keyFor('get_reviewed_graph'),
      ),
    );
    const graph = record(result);
    clearKey('get_reviewed_graph');
    return {
      workflow_key: previewWorkflow.workflow_key,
      workflow_version: previewWorkflow.workflow_version,
      model_id: previewWorkflow.model_id,
      description: previewWorkflow.description,
      reviewed: true,
      published: true,
      ui_graph: graph.ui_graph,
      api_graph: graph.api_graph || graph.graph,
      parameters: (previewWorkflow.parameters || []) as unknown as Array<Record<string, unknown>>,
    };
  }, [id, previewWorkflow, workbenchApi]);

  const billing: InstanceBillingSummary | null = inspector?.billing || null;
  const runtime = inspector?.runtime || null;
  const telemetry: NativeTelemetry | null = runtime?.telemetry || null;
  const instanceEvents: InstanceInspectorEvent[] = inspector?.events || [];
  const historyJobs = history?.jobs || [];

  const jobCuMap = useMemo(() => {
    const map = new Map<string, number>();
    for (const item of billing?.jobs || []) {
      if (item.job_id && typeof item.actual_cu === 'number' && Number.isFinite(item.actual_cu)) {
        map.set(item.job_id, item.actual_cu);
      }
    }
    return map;
  }, [billing?.jobs]);

  const allArtifacts = useMemo(() => {
    const items: Array<WorkbenchArtifact & { jobId: string; workflowKey: string }> = [];
    const seen = new Set<string>();
    for (const job of historyJobs) {
      for (const art of job.artifacts || []) {
        const key = `${job.id}:${art.id || art.filename || art.name}`;
        if (seen.has(key)) continue;
        seen.add(key);
        items.push({ ...art, jobId: job.job_id || job.id, workflowKey: jobLabel(job) });
      }
    }
    return items;
  }, [historyJobs]);

  const filteredJobs = useMemo(() => {
    if (jobFilter === 'all' || jobFilter === 'artifacts') return historyJobs;
    return historyJobs.filter((job) => {
      const s = String(job.state || '').toLowerCase();
      if (jobFilter === 'completed') return s === 'completed';
      if (jobFilter === 'failed') return ['failed', 'cancelled', 'timed_out'].includes(s) || Boolean(job.error);
      if (jobFilter === 'running') return ['queued', 'submitted', 'allocating', 'preparing', 'running', 'uploading', 'cleaning_up'].includes(s);
      return true;
    });
  }, [historyJobs, jobFilter]);

  const unifiedLogs = useMemo<UnifiedLogRow[]>(() => {
    const rows: UnifiedLogRow[] = [];
    for (let i = 0; i < instanceEvents.length; i += 1) {
      const ev = instanceEvents[i];
      const message = ev.message || ev.reason || ev.event_type || (ev.state ? instanceStateLabel(ev.state) : '实例事件');
      rows.push({
        key: `inst-${ev.id || i}`,
        timestamp: ev.created_at || '',
        source: 'instance',
        badge: ev.source || ev.event_type || '实例事件',
        state: ev.state ? instanceStateLabel(ev.state) : '',
        isError: isErrorEvent(ev.state, ev.reason, message),
        message,
        jobId: ev.job_id || null,
      });
    }
    for (const job of historyJobs) {
      const jid = job.job_id || job.id;
      const wlabel = jobLabel(job);
      for (let i = 0; i < (job.logs || []).length; i += 1) {
        const log = job.logs![i];
        const message = log.message || (log.state ? jobStateLabel(log.state) : '任务日志');
        rows.push({
          key: `job-${jid}-${log.id || i}`,
          timestamp: String(log.created_at || job.updated_at || job.created_at || ''),
          source: 'job',
          badge: `${wlabel} · ${shortId(jid)}`,
          state: log.state ? jobStateLabel(log.state) : '',
          isError: isErrorEvent(log.state, undefined, message),
          message,
          jobId: jid,
        });
      }
    }
    rows.sort((a, b) => String(b.timestamp || '').localeCompare(String(a.timestamp || '')));
    return rows;
  }, [instanceEvents, historyJobs]);

  const filteredLogs = useMemo(() => {
    const q = logQuery.trim().toLowerCase();
    return unifiedLogs.filter((row) => {
      if (logFilter === 'instance' && row.source !== 'instance') return false;
      if (logFilter === 'job' && row.source !== 'job') return false;
      if (logFilter === 'error' && !row.isError) return false;
      if (q) {
        const hay = `${row.timestamp} ${row.badge} ${row.state} ${row.message} ${row.jobId || ''}`.toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    });
  }, [unifiedLogs, logFilter, logQuery]);

  const handleCopyLogs = async () => {
    if (typeof navigator === 'undefined' || !navigator.clipboard) return;
    const text = filteredLogs
      .map((row) => `[${row.timestamp || '—'}] [${row.source === 'instance' ? 'INSTANCE' : 'JOB'} ${row.badge}]${row.state ? ` (${row.state})` : ''} ${row.message}`)
      .join('\n');
    try {
      await navigator.clipboard.writeText(text || '（无匹配日志）');
      setCopiedLogs(true);
      window.setTimeout(() => setCopiedLogs(false), 1800);
    } catch {
      // Clipboard unavailable
    }
  };

  const domainText = domainBadgeLabel(liveInstance);
  const domainTone = domainBadgeTone(liveInstance);
  const canContinue = active && isCreationPoolInstance(liveInstance) && !['releasing', 'transferring'].includes(String(liveInstance.state || ''));
  const showTransfer = canShowTransferButton(liveInstance);
  const transferBlock = transferDisabledReason(liveInstance);
  const canRetain = (
    active
    && !liveInstance.manual_stop_requested
    && !['transferring', 'releasing'].includes(String(liveInstance.state || ''))
    && liveInstance.instance_pool !== 'ephemeral'
    && !liveInstance.native_bootstrap_failed
    && !runtime?.native_draining
  );
  const isQuarantined = String(liveInstance.state || '').toLowerCase() === 'quarantined';
  const authLost = liveInstance.quarantine_reason === 'credential_revoked' || liveInstance.quarantine_reason === 'auth_lost';
  const canStop = (active && !liveInstance.manual_stop_requested && String(liveInstance.state || '') !== 'releasing') || (isQuarantined && !authLost);

  const vramPct = percentOf(telemetry?.vram_used_bytes, telemetry?.vram_total_bytes);
  const ramPct = percentOf(telemetry?.ram_used_bytes, telemetry?.ram_total_bytes);
  const diskPct = percentOf(telemetry?.disk_used_bytes, telemetry?.disk_total_bytes);

  const transferTimeline = useMemo(() => {
    const fromInst = Array.isArray(liveInstance.transfer_history) ? liveInstance.transfer_history : [];
    if (fromInst.length > 0) {
      return fromInst.map((item, idx) => ({
        key: item.transfer_id || String(idx),
        from: poolName(item.from_pool),
        to: poolName(item.to_pool),
        at: item.completed_at || item.started_at || null,
        generation: item.domain_generation,
      }));
    }
    const fromBilling = Array.isArray(billing?.domain_transfers) ? billing.domain_transfers : [];
    return fromBilling.map((item, idx) => ({
      key: `bill-${idx}`,
      from: poolName(item.from_pool),
      to: poolName(item.to_pool),
      at: item.at || null,
      generation: undefined,
    }));
  }, [liveInstance.transfer_history, billing?.domain_transfers]);

  const creationRuntime = (runtime?.creation_runtime || liveInstance.creation_runtime) as Record<string, unknown> | null | undefined;
  const completedCount = inspector?.summary?.completed_jobs ?? historyJobs.filter((j) => String(j.state).toLowerCase() === 'completed').length;
  const failedCount = inspector?.summary?.failed_jobs ?? historyJobs.filter((j) => ['failed', 'cancelled', 'timed_out'].includes(String(j.state).toLowerCase())).length;
  const visibleJobs = showAllJobs ? filteredJobs : filteredJobs.slice(0, HISTORY_COLLAPSED_LIMIT);

  return (
    <section className={styles.workbench} aria-label="实例运维与诊断台">
      <header className={styles.workbenchHeader}>
        <div className={styles.inspectorTitleBlock}>
          <p className={styles.eyebrow}>实例运维与诊断台</p>
          <div className={styles.inspectorHeadingRow}>
            <h2>{liveInstance.instance_label || liveInstance.label || `实例 ${shortId(id)}`}</h2>
            <span className={`${styles.domainBadge} ${DOMAIN_TONE_CLASS[domainTone]}`}>{domainText}</span>
            <span className={`${styles.stateBadge} ${active ? styles.good : ''} ${isQuarantined ? styles.bad : ''}`}>
              {instanceStateLabel(liveInstance.state)}
            </span>
          </div>
          <p className={styles.muted}>
            {gpuLabel(liveInstance)}
            {liveInstance.account_alias_snapshot ? ` · ${liveInstance.account_alias_snapshot}` : ''}
            {' · '}
            <button type="button" className={styles.inlineCopyBtn} onClick={() => void handleCopyId()} title={`复制完整 ID：${id}`}>
              <span>{shortId(id)}</span>
              {copiedId ? <Check size={12} aria-hidden /> : <Copy size={12} aria-hidden />}
            </button>
          </p>
        </div>
        <div className={styles.inspectorHeaderActions}>
          <button type="button" className={styles.buttonSecondary} onClick={handleManualRefresh} disabled={loading || Boolean(busyAction)}>
            <RefreshCw size={14} aria-hidden className={loading ? styles.spin : undefined} />
            <span>{loading ? '刷新中…' : '刷新'}</span>
          </button>
          {onBack && (
            <button type="button" className={styles.buttonSecondary} onClick={onBack}>
              <ArrowLeft size={14} aria-hidden />
              <span>返回实例</span>
            </button>
          )}
        </div>
      </header>

      {/* Domain-aware Quick Actions */}
      <div className={styles.inspectorActionBar} aria-label="快捷运维操作">
        {canContinue && onContinue && (
          <button type="button" className={styles.button} onClick={() => onContinue(liveInstance)}>
            <Play size={14} aria-hidden />
            <span>用此实例创作</span>
          </button>
        )}
        {runtime?.is_native_live && onOpenNative && (
          <button type="button" className={styles.button} onClick={onOpenNative}>
            <ExternalLink size={14} aria-hidden />
            <span>进入原生 ComfyUI</span>
          </button>
        )}
        {runtime?.is_native_live && runtime.native_ready && !runtime.native_restarting && (
          <button
            type="button"
            className={styles.buttonSecondary}
            disabled={Boolean(busyAction)}
            onClick={() => void handleFreeMemory()}
          >
            <Sparkles size={14} aria-hidden />
            <span>{busyAction === 'free_memory' ? '释放中…' : '释放显存/缓存'}</span>
          </button>
        )}
        {runtime?.can_restart_native && (
          <button
            type="button"
            className={styles.buttonSecondary}
            disabled={Boolean(busyAction)}
            onClick={() => setConfirmRestart(true)}
          >
            <RotateCcw size={14} aria-hidden />
            <span>{busyAction === 'restart_native' ? '重启中…' : '重启 ComfyUI'}</span>
          </button>
        )}
        {showTransfer && onTransfer && (
          <button
            type="button"
            className={styles.buttonSecondary}
            disabled={Boolean(transferBlock) || Boolean(busyAction)}
            title={transferBlock || '保留物理 GPU 并洁净重建目标域环境'}
            onClick={() => onTransfer(liveInstance)}
          >
            <ArrowLeftRight size={14} aria-hidden />
            <span>转移域</span>
          </button>
        )}
        {canRetain && onRetain && (
          <button type="button" className={styles.buttonSecondary} disabled={Boolean(busyAction)} onClick={() => onRetain(liveInstance)}>
            <Timer size={14} aria-hidden />
            <span>续期</span>
          </button>
        )}
        {canStop && onStop && (
          <button type="button" className={styles.buttonDanger} disabled={Boolean(busyAction)} onClick={() => onStop(liveInstance)}>
            <Square size={14} aria-hidden />
            <span>{isQuarantined ? '强制停止' : '停止实例'}</span>
          </button>
        )}
      </div>

      {status && <p className={styles.status} role="status">{status}</p>}
      {error && <p className={styles.error} role="alert">{error}</p>}

      {liveInstance.native_bootstrap_failed && active && (
        <div className={styles.standbyAlert} role="status">
          <strong>原生 ComfyUI 启动失败，物理 GPU 正在洁净待命</strong>
          <span>{liveInstance.native_bootstrap_error || '已清理失败残留，未销毁物理 GPU。可前往原生页重试或转移至创作池。'}</span>
        </div>
      )}
      {isQuarantined && (
        <div className={styles.quarantineAlert} role="alert">
          <strong>{authLost ? '账号凭证已失效 · 无法确认远端释放' : '数据保护隔离告警'}</strong>
          <span>
            {authLost
              ? '请前往账号管理重新授权，或在实例列表中确认本地核销。'
              : (liveInstance.quarantine_reason === 'aborted_unsynced'
                ? '检测到原生 ComfyUI 存在未上传的 Drive 缓存，已保护性中止自动销毁（仍在产生计费）。'
                : '域转移或清理状态未确认，请核对数据后手动处理。')}
          </span>
        </div>
      )}
      {inspector?.recovery && (
        <div className={styles.warning} role="status">
          <strong>关联自动恢复计划</strong> · 状态：{String(inspector.recovery.state || '处理中')}
          {inspector.recovery.last_error_message ? ` · ${inspector.recovery.last_error_message}` : ''}
        </div>
      )}

      {/* Primary Tabs */}
      <div className={styles.tabRow} role="tablist" aria-label="实例诊断导航">
        {([
          ['overview', '概览与监控', Activity],
          ['jobs', `任务与产物 (${historyJobs.length})`, Layers],
          ['logs', `日志与事件 (${unifiedLogs.length})`, ScrollText],
          ['cache', '缓存与环境', HardDrive],
        ] as const).map(([key, label, Icon]) => (
          <button
            type="button"
            role="tab"
            aria-selected={tab === key}
            className={styles.tabButton}
            key={key}
            onClick={() => setTab(key)}
          >
            <Icon size={14} aria-hidden />
            <span>{label}</span>
          </button>
        ))}
      </div>

      {/* TAB 1: Overview & Telemetry */}
      {tab === 'overview' && (
        <div className={styles.stack}>
          {/* Live Telemetry or Runtime Status */}
          <div className={styles.workbenchPanel}>
            <div className={styles.cardTop}>
              <div>
                <h3><Cpu size={15} aria-hidden className={styles.inlineIcon} />硬件与运行状态</h3>
                <p className={styles.muted}>
                  {telemetry
                    ? `原生 ComfyUI 实时采样 · ${telemetry.gpu_name || gpuLabel(liveInstance)}${telemetry.comfyui_version ? ` · ComfyUI ${telemetry.comfyui_version}` : ''}`
                    : active
                      ? (runtime?.is_native_live
                        ? (runtime.native_restarting ? '原生 ComfyUI 正在软重启中…' : '正在等待原生 ComfyUI 遥测就绪…')
                        : '创作池 / 临时运行实例状态（按任务驱动，无需常驻隧道）')
                      : '此实例已结束运行，当前展示本地持久化归档快照（不会发起远端请求）。'}
                </p>
              </div>
              {telemetry && (
                <div className={styles.healthLine}>
                  <span className={`${styles.stateBadge} ${telemetry.busy ? styles.bad : styles.good}`}>
                    {telemetry.busy ? `忙碌 (${telemetry.busy_reason || 'queue'})` : '空闲待命'}
                  </span>
                  <span className={styles.stateBadge}>
                    队列：{telemetry.queue_running ?? 0} 运行 / {telemetry.queue_pending ?? 0} 排队
                  </span>
                </div>
              )}
            </div>

            {telemetry ? (
              <div className={styles.telemetryGrid}>
                <MeterCard
                  label="GPU 显存 (VRAM)"
                  used={formatBytes(telemetry.vram_used_bytes)}
                  total={formatBytes(telemetry.vram_total_bytes)}
                  pct={vramPct}
                  sub={telemetry.torch_vram_used_bytes != null ? `Torch 分配 ${formatBytes(telemetry.torch_vram_used_bytes)}` : undefined}
                />
                <MeterCard
                  label="系统内存 (RAM)"
                  used={formatBytes(telemetry.ram_used_bytes)}
                  total={formatBytes(telemetry.ram_total_bytes)}
                  pct={ramPct}
                  sub={telemetry.ram_free_bytes != null ? `可用 ${formatBytes(telemetry.ram_free_bytes)}` : undefined}
                />
                <MeterCard
                  label="容器磁盘"
                  used={formatBytes(telemetry.disk_used_bytes)}
                  total={formatBytes(telemetry.disk_total_bytes)}
                  pct={diskPct}
                  sub={telemetry.disk_free_bytes != null ? `剩余 ${formatBytes(telemetry.disk_free_bytes)}` : undefined}
                />
                {telemetry.model_storage_mode === 'drive_mount' && (
                  <MeterCard
                    label="Drive VFS 缓存"
                    used={formatBytes(telemetry.vfs_cache_bytes)}
                    total={telemetry.cache_gb ? `${telemetry.cache_gb} GiB 上限` : '—'}
                    pct={telemetry.cache_gb ? percentOf(telemetry.vfs_cache_bytes, telemetry.cache_gb * (1024 ** 3)) : null}
                    sub={`存储模式：Google Drive 挂载`}
                  />
                )}
              </div>
            ) : (
              <div className={styles.detailGrid}>
                <div className={styles.metaCell}><span>GPU 硬件</span><b>{gpuLabel(liveInstance)}</b></div>
                <div className={styles.metaCell}><span>所属域</span><b>{domainText}（第 {liveInstance.domain_generation ?? 0} 代）</b></div>
                <div className={styles.metaCell}><span>当前任务</span><b>{liveInstance.current_job_id ? shortId(liveInstance.current_job_id) : '空闲'}</b></div>
                <div className={styles.metaCell}><span>环境隔离</span><b>{liveInstance.venv_isolated ? '已支持域转移' : '旧版 / 非隔离'}</b></div>
                {Boolean(creationRuntime && (creationRuntime.workflow_key || creationRuntime.process)) && (
                  <div className={styles.metaCell}>
                    <span>常驻工作流</span>
                    <b>
                      {creationRuntime?.workflow_key
                        ? `${String(creationRuntime.workflow_key)}${creationRuntime.workflow_version != null ? ` v${String(creationRuntime.workflow_version)}` : ''}`
                        : `进程 ${String(creationRuntime?.process || '')}`}
                    </b>
                  </div>
                )}
                {liveInstance.last_error_code && (
                  <div className={styles.metaCell}><span>最近错误码</span><b>{liveInstance.last_error_code}</b></div>
                )}
              </div>
            )}
          </div>

          {/* Lifecycle & CU Billing */}
          <div className={styles.workbenchPanel}>
            <div className={styles.cardTop}>
              <div>
                <h3><Coins size={15} aria-hidden className={styles.inlineIcon} />生命周期与 CU 成本</h3>
                <p className={styles.muted}>
                  {billing?.found
                    ? `${sessionKindLabel(billing.session_kind)} · 账单状态：${billingStateLabel(billing.state)}${billing.local_date ? ` · 归属日 ${billing.local_date}` : ''}`
                    : '该实例暂无关联 CU 计费流水（可能为离线 Mock、CPU 或未完成分配的实例）。'}
                </p>
              </div>
              {billing?.found && (
                <span className={`${styles.stateBadge} ${billing.state === 'open' ? styles.good : ''}`}>
                  {billingStateLabel(billing.state)}
                </span>
              )}
            </div>

            <div className={styles.kpiGrid}>
              <div className={styles.kpiCard}>
                <span>实际消耗 CU</span>
                <strong>{billing?.found ? formatCu(billing.actual_cu) : formatCu(liveInstance.actual_units)}</strong>
                <small>{billing?.rate_hourly != null ? `动态费率 ${billing.rate_hourly.toFixed(2)} CU/小时` : '等待余额流水对账'}</small>
              </div>
              <div className={styles.kpiCard}>
                <span>预估 CU / 空闲损耗</span>
                <strong>{billing?.found ? formatCu(billing.estimated_cu) : formatCu(liveInstance.estimated_units)}</strong>
                <small>{billing?.found && billing.idle_cu != null ? `其中空闲待机 ${formatCu(billing.idle_cu)}` : '按运行时长估算'}</small>
              </div>
              <div className={styles.kpiCard}>
                <span>物理卡运行时长</span>
                <strong>
                  {active && liveInstance.vm_allocated_at
                    ? formatVmElapsed(liveInstance.vm_allocated_at, clockSec)
                    : (billing?.found && billing.elapsed_minutes != null ? formatMinutes(billing.elapsed_minutes) : '—')}
                </strong>
                <small>创建于 {formatTime(liveInstance.created_at)}</small>
              </div>
              <div className={styles.kpiCard}>
                <span>{active ? '空闲回收截止' : '任务汇总'}</span>
                <strong>
                  {active
                    ? formatCountdown(liveInstance.retained_until || liveInstance.idle_deadline_at, clockSec)
                    : `${historyJobs.length} 次任务`}
                </strong>
                <small>
                  {active
                    ? `截止 ${formatTime(liveInstance.retained_until || liveInstance.idle_deadline_at)}`
                    : `成功 ${completedCount} · 失败 ${failedCount} · 产物 ${allArtifacts.length} 件`}
                </small>
              </div>
            </div>

            {transferTimeline.length > 0 && (
              <div className={styles.transferTimelineBox}>
                <span className={styles.muted}>域转移轨迹（同一物理 GPU 复用的域历史）</span>
                <div className={styles.transferChain}>
                  {transferTimeline.map((step) => (
                    <span key={step.key} className={styles.transferChip}>
                      {step.from} → {step.to}
                      {step.at ? ` · ${formatTime(typeof step.at === 'number' ? new Date(step.at * 1000).toISOString() : step.at)}` : ''}
                    </span>
                  ))}
                </div>
              </div>
            )}
          </div>

          {/* Instance Metadata */}
          <div className={styles.workbenchPanel}>
            <h3>实例元信息</h3>
            <div className={styles.detailGrid}>
              <div className={styles.metaCell}><span>完整实例 ID</span><b title={id}>{id || '—'}</b></div>
              <div className={styles.metaCell}><span>归属账号</span><b>{liveInstance.account_alias_snapshot || shortId(liveInstance.account_id)}</b></div>
              <div className={styles.metaCell}><span>Provider</span><b>{liveInstance.provider || 'colab'}</b></div>
              <div className={styles.metaCell}><span>保留模式</span><b>{String(liveInstance.retention_mode || liveInstance.retention || '—')}</b></div>
              <div className={styles.metaCell}><span>硬上限截止</span><b>{formatTime(liveInstance.hard_deadline_at)}</b></div>
              <div className={styles.metaCell}><span>最近活跃</span><b>{formatTime(liveInstance.last_seen_at)}</b></div>
              {billing?.close_reason && (
                <div className={styles.metaCell}><span>结束原因</span><b>{billing.close_reason}</b></div>
              )}
              {liveInstance.parent_instance_id && (
                <div className={styles.metaCell}><span>接续自实例</span><b title={liveInstance.parent_instance_id}>{shortId(liveInstance.parent_instance_id)}</b></div>
              )}
              {liveInstance.replaced_by_instance_id && (
                <div className={styles.metaCell}><span>已被替换为</span><b title={liveInstance.replaced_by_instance_id}>{shortId(liveInstance.replaced_by_instance_id)}</b></div>
              )}
            </div>
          </div>
        </div>
      )}

      {/* TAB 2: Jobs, Artifacts & Offline History */}
      {tab === 'jobs' && (
        <div className={styles.workbenchPanel} aria-label="历史日志">
          <div className={styles.cardTop}>
            <div>
              <h3>任务与产物 · 历史日志</h3>
              <p className={styles.muted}>
                {history?.offline === true
                  ? '本地持久化记录 · 不连接运行时，实例释放后仍可完整复盘耗时、失败诊断与产物。'
                  : '按单任务聚合展示耗时拆解、CU 归因、错误诊断、日志与产物。'}
              </p>
            </div>
            <span className={styles.stateBadge}>
              {historyJobs.length} 任务 · {allArtifacts.length} 产物
            </span>
          </div>

          <div className={styles.filterRow} role="group" aria-label="任务筛选">
            {([
              ['all', `全部 (${historyJobs.length})`],
              ['completed', `成功 (${completedCount})`],
              ['failed', `失败 (${failedCount})`],
              ['running', '进行中'],
              ['artifacts', `产物图库 (${allArtifacts.length})`],
            ] as const).map(([key, label]) => (
              <button
                key={key}
                type="button"
                className={jobFilter === key ? styles.filterActive : styles.filterBtn}
                onClick={() => setJobFilter(key)}
              >
                {label}
              </button>
            ))}
          </div>

          {historyLoading && <p className={styles.status} role="status">正在读取本地历史…</p>}
          {historyError && <p className={styles.error} role="alert">历史读取失败：{historyError}</p>}

          {jobFilter === 'artifacts' ? (
            allArtifacts.length ? (
              <div className={styles.artifactGallery}>
                {allArtifacts.map((artifact, index) => {
                  const thumb = safeAssetUrl(artifact.thumbnail_url);
                  const download = safeAssetUrl(artifact.download_url) || thumb;
                  return (
                    <article className={styles.artifactCard} key={artifact.id || `${artifact.jobId}-${index}`}>
                      {thumb ? (
                        <a href={download || thumb} target="_blank" rel="noreferrer" className={styles.artifactThumbLink}>
                          <img className={styles.artifactCardImg} src={thumb} alt={artifact.name || artifact.filename || ''} loading="lazy" />
                        </a>
                      ) : (
                        <div className={styles.artifactCardPlaceholder} aria-hidden="true" />
                      )}
                      <div className={styles.artifactCardMeta}>
                        <b title={artifact.name || artifact.filename || ''}>{artifact.name || artifact.filename || artifact.id || '未命名产物'}</b>
                        <small className={styles.muted}>{artifact.workflowKey} · {artifact.mime || '未知类型'}</small>
                      </div>
                    </article>
                  );
                })}
              </div>
            ) : (
              <div className={styles.empty}>
                <strong>暂无关联产物</strong>
                <span>该实例尚未产出已入库的图片或视频产物。</span>
              </div>
            )
          ) : (
            <>
              {!historyLoading && !historyError && !filteredJobs.length && (
                <div className={styles.empty}>
                  <strong>{historyJobs.length ? '当前筛选条件下无匹配任务' : '暂无历史任务'}</strong>
                  <span>{runtime?.pool === 'native' ? '原生 ComfyUI 会话的出图会直接同步至「作品库 › 原生作品」。' : '实时连接失败不会影响此处的本地历史查询。'}</span>
                </div>
              )}
              <div className={styles.jobList}>
                {visibleJobs.map((job) => {
                  const jid = job.job_id || job.id;
                  const jobCu = jobCuMap.get(jid) ?? (typeof job.actual_units === 'number' ? job.actual_units : null);
                  const canPreviewGraph = Boolean(job.workflow_key && job.workflow_version != null);
                  return (
                    <article className={styles.jobItem} key={job.id}>
                      <div className={styles.cardTop}>
                        <div className={styles.minWidth}>
                          <b>{jobLabel(job)}{job.workflow_version != null ? ` · v${String(job.workflow_version)}` : ''}</b>
                          <p className={styles.muted}>
                            {shortId(jid)}
                            {job.provider ? ` · ${job.provider}` : ''}
                            {typeof job.created_at === 'string' ? ` · ${formatTime(job.created_at)}` : ''}
                          </p>
                        </div>
                        <div className={styles.jobHeaderRight}>
                          {jobCu != null && <span className={styles.stateBadge}>{formatCu(jobCu)}</span>}
                          <span className={`${styles.stateBadge} ${String(job.state).toLowerCase() === 'failed' ? styles.bad : String(job.state).toLowerCase() === 'completed' ? styles.good : ''}`}>
                            {jobStateLabel(job.state)}
                          </span>
                          {canPreviewGraph && (
                            <button
                              type="button"
                              className={styles.buttonSecondary}
                              onClick={() => setPreviewWorkflow({
                                workflow_key: String(job.workflow_key),
                                workflow_version: job.workflow_version as string | number,
                                model_id: typeof job.model_id === 'string' ? job.model_id : undefined,
                              })}
                            >
                              Graph
                            </button>
                          )}
                        </div>
                      </div>
                      {job.error && (
                        <p className={styles.error} role="alert">
                          {job.error.code ? `[${job.error.code}] ` : ''}{job.error.message || '任务失败'}
                        </p>
                      )}
                      {!!jobErrorRows(job).length && (
                        <div className={styles.detailGrid}>
                          <strong>失败诊断</strong>
                          {jobErrorRows(job).map((row) => <span key={row.key}>{row.label}：{row.value}</span>)}
                        </div>
                      )}
                      {!!jobTiming(job).length && (
                        <div className={styles.timingPillRow}>
                          {jobTiming(job).map(([name, label, value]) => (
                            <span key={name} className={styles.timingPill}>
                              <small>{label}</small>
                              <b>{value}</b>
                            </span>
                          ))}
                        </div>
                      )}
                      {!!job.logs?.length && (
                        <details className="foldable">
                          <summary>日志（{job.logs.length} 条）</summary>
                          <div className="foldContent">
                            <div className={styles.logList}>
                              {job.logs.map((log, index) => (
                                <article className={styles.logItem} key={log.id || index}>
                                  <time>{log.created_at ? formatTime(log.created_at) : ''}</time>
                                  <pre>{log.message || (log.state ? jobStateLabel(log.state) : '')}</pre>
                                </article>
                              ))}
                            </div>
                          </div>
                        </details>
                      )}
                      {!!job.artifacts?.length && (
                        <details className="foldable" open={job.artifacts.length <= 4}>
                          <summary>产物（{job.artifacts.length} 件）</summary>
                          <div className="foldContent">
                            <div className={styles.artifactList}>
                              {job.artifacts.map((artifact, index) => {
                                const src = safeAssetUrl(artifact.thumbnail_url);
                                return (
                                  <article className={styles.artifactItem} key={artifact.id || index}>
                                    {src ? <img className={styles.artifactThumb} src={src} alt="" /> : <div className={styles.artifactThumb} aria-hidden="true" />}
                                    <div>
                                      <b>{artifact.name || artifact.filename || artifact.id || '未命名产物'}</b>
                                      <small className={styles.muted}>{artifact.mime || '类型未确认'} · {artifact.status || '已记录'}</small>
                                    </div>
                                  </article>
                                );
                              })}
                            </div>
                          </div>
                        </details>
                      )}
                    </article>
                  );
                })}
              </div>
              {filteredJobs.length > HISTORY_COLLAPSED_LIMIT && (
                <button type="button" className={styles.buttonSecondary} onClick={() => setShowAllJobs((v) => !v)}>
                  {showAllJobs ? `收起，仅显示最新 ${HISTORY_COLLAPSED_LIMIT} 条` : `展开其余 ${filteredJobs.length - HISTORY_COLLAPSED_LIMIT} 条历史任务`}
                </button>
              )}
            </>
          )}
        </div>
      )}

      {/* TAB 3: Unified Logs & Events */}
      {tab === 'logs' && (
        <div className={styles.workbenchPanel} aria-label="日志与事件流">
          <div className={styles.cardTop}>
            <div>
              <h3>实例事件与任务日志</h3>
              <p className={styles.muted}>合并展示实例生命周期事件（分配、域转移、回收）与任务执行日志，所有敏感凭据与 URL 均由服务端自动脱敏。</p>
            </div>
            <button type="button" className={styles.buttonSecondary} onClick={() => void handleCopyLogs()} disabled={!filteredLogs.length}>
              {copiedLogs ? <Check size={14} aria-hidden /> : <Copy size={14} aria-hidden />}
              <span>{copiedLogs ? '已复制' : '复制日志'}</span>
            </button>
          </div>

          <div className={styles.logToolbar}>
            <div className={styles.filterRow} role="group" aria-label="日志筛选">
              {([
                ['all', `全部 (${unifiedLogs.length})`],
                ['instance', `实例事件 (${instanceEvents.length})`],
                ['job', `任务日志 (${unifiedLogs.length - instanceEvents.length})`],
                ['error', '仅错误/告警'],
              ] as const).map(([key, label]) => (
                <button
                  key={key}
                  type="button"
                  className={logFilter === key ? styles.filterActive : styles.filterBtn}
                  onClick={() => setLogFilter(key)}
                >
                  {label}
                </button>
              ))}
            </div>
            <label className={styles.logSearchBox}>
              <Search size={14} aria-hidden />
              <input
                type="search"
                value={logQuery}
                onChange={(e) => setLogQuery(e.target.value)}
                placeholder="搜索错误码、任务 ID 或日志关键词…"
              />
            </label>
          </div>

          {filteredLogs.length ? (
            <div className={styles.logList}>
              {filteredLogs.map((row) => (
                <article className={`${styles.logItem} ${row.isError ? styles.logItemError : ''}`} key={row.key}>
                  <div className={styles.logItemHead}>
                    <time>{row.timestamp ? formatTime(row.timestamp) : '—'}</time>
                    <span className={styles.stateBadge}>{row.source === 'instance' ? '实例' : '任务'} · {row.badge}</span>
                    {row.state && <span className={`${styles.stateBadge} ${row.isError ? styles.bad : ''}`}>{row.state}</span>}
                  </div>
                  <pre>{row.message}</pre>
                </article>
              ))}
            </div>
          ) : (
            <div className={styles.empty}>
              <strong>暂无匹配日志</strong>
              <span>{logQuery || logFilter !== 'all' ? '可尝试清空搜索词或切换筛选条件。' : '当前实例尚未记录可展示的脱敏日志。'}</span>
            </div>
          )}
        </div>
      )}

      {/* TAB 4: Cache & Environment */}
      {tab === 'cache' && (
        <div className={styles.stack}>
          {runtime?.is_native_live && runtime.native_storage_mode === 'local' && (
            <div className={styles.workbenchPanel}>
              <div className={styles.cardTop}>
                <div>
                  <h3>原生容器本地模型缓存</h3>
                  <p className={styles.muted}>查看这台物理 GPU 本地磁盘上已就绪的模型与临时缓存，辅助评估续用价值或释放磁盘空间。</p>
                </div>
                <button type="button" className={styles.buttonSecondary} onClick={() => void loadNativeStorage()} disabled={storageLoading}>
                  <RefreshCw size={14} aria-hidden className={storageLoading ? styles.spin : undefined} />
                  <span>{storageLoading ? '扫描中…' : '重新扫描'}</span>
                </button>
              </div>
              {storageError && <p className={styles.error} role="alert">{storageError}</p>}
              {nativeStorage ? (
                <>
                  <div className={styles.kpiGrid}>
                    <div className={styles.kpiCard}>
                      <span>磁盘可用 / 总量</span>
                      <strong>{formatBytes(nativeStorage.disk.free_bytes)}</strong>
                      <small>总量 {formatBytes(nativeStorage.disk.total_bytes)}</small>
                    </div>
                    <div className={styles.kpiCard}>
                      <span>已缓存模型</span>
                      <strong>{nativeStorage.summary.recoverable_models_count + nativeStorage.summary.wild_models_count} 个</strong>
                      <small>
                        可恢复 {formatBytes(nativeStorage.summary.recoverable_models_bytes)} · 手动 {formatBytes(nativeStorage.summary.wild_models_bytes)}
                      </small>
                    </div>
                    <div className={styles.kpiCard}>
                      <span>可安全清理缓存</span>
                      <strong>
                        {formatBytes(
                          (nativeStorage.summary.comfy_temp_bytes || 0)
                          + (nativeStorage.summary.partial_transfers_bytes || 0)
                          + (nativeStorage.summary.hf_cache_bytes || 0),
                        )}
                      </strong>
                      <small>临时文件 / 下载残片 / HF 缓存</small>
                    </div>
                  </div>
                  <div className={styles.inspectorActionBar}>
                    <button
                      type="button"
                      className={styles.buttonSecondary}
                      disabled={Boolean(busyAction) || !nativeStorage.summary.comfy_temp_count}
                      onClick={() => void handleQuickCleanup('temp')}
                    >
                      <Trash2 size={14} aria-hidden />
                      <span>清理 ComfyUI 临时文件 ({formatBytes(nativeStorage.summary.comfy_temp_bytes)})</span>
                    </button>
                    <button
                      type="button"
                      className={styles.buttonSecondary}
                      disabled={Boolean(busyAction) || !nativeStorage.summary.partial_transfers_count}
                      onClick={() => void handleQuickCleanup('partials')}
                    >
                      <Trash2 size={14} aria-hidden />
                      <span>清理下载残片 ({formatBytes(nativeStorage.summary.partial_transfers_bytes)})</span>
                    </button>
                    <button
                      type="button"
                      className={styles.buttonSecondary}
                      disabled={Boolean(busyAction) || !nativeStorage.summary.hf_cache_count}
                      onClick={() => void handleQuickCleanup('hf')}
                    >
                      <Trash2 size={14} aria-hidden />
                      <span>清理 HF 缓存 ({formatBytes(nativeStorage.summary.hf_cache_bytes)})</span>
                    </button>
                  </div>
                  {(nativeStorage.recoverable_models.length > 0 || nativeStorage.wild_models.length > 0) ? (
                    <div className={styles.modelCacheList}>
                      {[
                        ...nativeStorage.recoverable_models.map((item) => ({ ...item, isWild: false })),
                        ...nativeStorage.wild_models.map((item) => ({ ...item, isWild: true })),
                      ].map((item) => (
                        <div className={styles.modelCacheRow} key={`${item.category}/${item.rel_path || item.name}`}>
                          <div className={styles.minWidth}>
                            <b>{item.name}</b>
                            <small className={styles.muted}>{item.category}{item.isWild ? ' · 手动模型' : ' · 模型库可恢复'}</small>
                          </div>
                          <div className={styles.jobHeaderRight}>
                            {item.active && <span className={`${styles.stateBadge} ${styles.good}`}>使用中</span>}
                            <span className={styles.stateBadge}>{formatBytes(item.size)}</span>
                          </div>
                        </div>
                      ))}
                    </div>
                  ) : (
                    <p className={styles.muted}>本地模型目录当前为空。</p>
                  )}
                </>
              ) : !storageLoading && !storageError ? (
                <p className={styles.muted}>点击「重新扫描」读取容器本地模型占用。</p>
              ) : null}
            </div>
          )}

          {runtime?.is_native_live && runtime.native_storage_mode === 'drive_mount' && (
            <div className={styles.workbenchPanel}>
              <h3>Google Drive 挂载缓存配置</h3>
              <div className={styles.detailGrid}>
                <div className={styles.metaCell}><span>存储模式</span><b>Google Drive 挂载 (drive_mount)</b></div>
                <div className={styles.metaCell}><span>VFS 缓存上限</span><b>{runtime.native_cache_gb ? `${runtime.native_cache_gb} GiB` : '默认'}</b></div>
                <div className={styles.metaCell}><span>缓存保留时长</span><b>{runtime.native_cache_max_age_minutes ? `${runtime.native_cache_max_age_minutes} 分钟` : '默认'}</b></div>
                <div className={styles.metaCell}><span>实时 VFS 占用</span><b>{formatBytes(telemetry?.vfs_cache_bytes)}</b></div>
              </div>
            </div>
          )}

          <div className={styles.workbenchPanel}>
            <h3>规格与运行时环境</h3>
            <div className={styles.detailGrid}>
              <div className={styles.metaCell}>
                <span>请求规格</span>
                <b>{liveInstance.runtime_spec_requested ? JSON.stringify(liveInstance.runtime_spec_requested) : '—'}</b>
              </div>
              <div className={styles.metaCell}>
                <span>实报规格</span>
                <b>{liveInstance.runtime_spec_reported ? JSON.stringify(liveInstance.runtime_spec_reported) : (liveInstance.gpu_reported || '—')}</b>
              </div>
              {telemetry?.pytorch_version && (
                <div className={styles.metaCell}><span>PyTorch</span><b>{telemetry.pytorch_version}</b></div>
              )}
              {telemetry?.comfyui_version && (
                <div className={styles.metaCell}><span>ComfyUI</span><b>{telemetry.comfyui_version}</b></div>
              )}
              {creationRuntime && Object.entries(creationRuntime).slice(0, 6).map(([k, v]) => (
                <div className={styles.metaCell} key={k}>
                  <span>运行态 · {k}</span>
                  <b>{typeof v === 'object' ? JSON.stringify(v) : String(v ?? '—')}</b>
                </div>
              ))}
            </div>
          </div>

          {!!workbenchMeta?.allowed_workflows?.length && (
            <div className={styles.workbenchPanel}>
              <div className={styles.cardTop}>
                <div>
                  <h3>已发布受审查工作流参考</h3>
                  <p className={styles.muted}>离线安全查看工作流节点结构（Graph），运行任务请使用左侧「创作」页或顶部「用此实例创作」。</p>
                </div>
                <span className={styles.stateBadge}>{workbenchMeta.allowed_workflows.length} 个工作流</span>
              </div>
              <div className={styles.modelCacheList}>
                {workbenchMeta.allowed_workflows.map((wf) => (
                  <div className={styles.modelCacheRow} key={`${wf.workflow_key}@${wf.workflow_version}`}>
                    <div className={styles.minWidth}>
                      <b>{wf.workflow_key} · v{String(wf.workflow_version)}</b>
                      {wf.description && <small className={styles.muted}>{wf.description}</small>}
                    </div>
                    <button
                      type="button"
                      className={styles.buttonSecondary}
                      onClick={() => setPreviewWorkflow(wf)}
                    >
                      查看 Graph
                    </button>
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>
      )}

      {previewWorkflow && (
        <WorkflowGraphPreview
          workflow={previewWorkflow}
          loadPreview={loadGraphPreview}
          onClose={() => setPreviewWorkflow(null)}
        />
      )}

      <ConfirmDialog
        open={confirmRestart}
        title="软重启原生 ComfyUI？"
        description="仅重启容器内的 ComfyUI 进程以加载新插件或恢复卡死状态，不会销毁当前物理 GPU 与本地已下载模型。"
        confirmLabel="确认重启"
        onCancel={() => setConfirmRestart(false)}
        onConfirm={() => void handleRestartNative()}
      />
    </section>
  );
}

function MeterCard({
  label,
  used,
  total,
  pct,
  sub,
}: {
  label: string;
  used: string;
  total: string;
  pct: number | null;
  sub?: string;
}) {
  const high = pct != null && pct >= 85;
  return (
    <div className={styles.meterCard}>
      <div className={styles.meterTop}>
        <span>{label}</span>
        <b>{pct != null ? `${pct.toFixed(0)}%` : '—'}</b>
      </div>
      <div className={styles.meterTrack} role="progressbar" aria-valuenow={pct != null ? Math.round(pct) : undefined} aria-valuemin={0} aria-valuemax={100} aria-label={label}>
        <div
          className={`${styles.meterFill} ${high ? styles.meterFillWarn : ''}`}
          style={{ width: `${pct != null ? Math.max(2, pct) : 0}%` }}
        />
      </div>
      <div className={styles.meterFoot}>
        <span>{used} / {total}</span>
        {sub && <small>{sub}</small>}
      </div>
    </div>
  );
}

export { defaultWorkbenchApi };
