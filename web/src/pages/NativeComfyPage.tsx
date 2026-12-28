import type { MigrationValidation } from '../lib/drive-account-migration-api';
import { memo, useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  Activity,
  ArrowUpRight,
  Clock,
  Cpu,
  FolderKanban,
  HardDrive,
  Loader2,
  MemoryStick,
  RefreshCw,
  Timer,
  Trash2,
  Zap,
} from 'lucide-react';
import {
  apiFetch,
  apiMessage,
  cancelGpuJob,
  cancelRecoveryPlan,
  freeNativeMemory,
  getComputeRestQuota,
  getInstanceInspector,
  getNativeTelemetry,
  type AllocationChannel,
  type AllocationRetryState,
  type GpuInstanceSummary,
  type GpuUsageOverview,
  type InstanceInspectorResponse,
  type NativeDriveSyncStatus,
  type NativeTelemetry,
  type RecoveryPlan,
  type RestQuotaOverview,
  type RestQuotaSummary,
} from '../lib/gpu-api';
import {
  countDistinctDriveAccounts,
  formatAllocationRetryHeadline,
  formatRetrySpec,
} from '../lib/allocation-retry-copy';
import { formatRateSourceTag } from '../lib/rate-format';
import { normalizeGpuSpecKey } from '../lib/gpu-spec-order';
import { WorkflowGpuSelection } from '../components/WorkflowGpuSelection';
import { AllocationRetrySettings } from '../components/AllocationRetrySettings';
import { Segmented } from '../components/ui';
import { NativeModelSettings, type ModelStorage } from '../components/NativeModelSettings';
import { NativeExternalAdoptionPanel } from '../components/NativeExternalAdoptionPanel';
import { DriveSyncStatusCard } from '../components/DriveSyncStatusCard';
import { NativeModelPreparation } from '../components/NativeModelPreparation';
import { NativeLocalStorageDialog } from '../components/NativeLocalStorageDialog';
import {
  computeDiskMetric,
  diskFreeTone,
  formatDiskFreeGiB,
  formatGiB,
  ratioTone,
} from '../lib/native-resource-metrics';
import { NativeApiSettings } from '../components/NativeApiSettings';
import { NativeSetupWizard } from '../components/NativeSetupWizard';
import { nativeAccountReason, nativeConnectionLabel, type NativeAccountEligibility, type NativeConnectionMode } from '../lib/native-setup';
import { NativeWorkspaceManager } from '../components/NativeWorkspaceManager';
import { StageTimelineBar } from '../components/StageTimelineBar';
import type { GpuAccount } from '../components/AccountDirectory';
import { formatInstanceTime } from '../lib/instance-time';
import type { TimingDetail } from '../lib/job-history';
import { submitNativeHandoff } from '../lib/native-handoff';
import { deriveNativeSessionViewState } from '../lib/native-session-state';
import {
  buildNativeRestartStages,
  buildNativeStartupStages,
  type NativeRestartInfo,
} from '../lib/stage-timeline';
import { cuNumber, terminalStates } from '../lib/ui-helpers';
import {
  ACCOUNT_STRATEGY_OPTIONS,
  DEFAULT_GPU_ACCOUNT_STRATEGY,
  decodeAccountSelectValue,
  encodeAccountSelectValue,
  normalizeAccountStrategy,
  shouldShowAutoStrategies,
  type AccountSelectionStrategy,
} from '../lib/account-selection';
import { AccountSelectOptions } from '../components/AccountSelectOptions';
import { accountAllocationDisabledReason, accountAllowsAllocationSpec } from '../lib/account-allocations';
import { useSmartPoll } from '../lib/smart-poll';
import styles from '../gpu.module.css';

const NATIVE_PREFS_KEY = 'studio-native-comfy-prefs';
const AUTO_ACCOUNT_PREF = '__auto__';

type Timeouts = { retain_idle_minutes: number; max_runtime_minutes: number };
type NativePrefs = {
  account?: string;
  accountStrategy?: AccountSelectionStrategy;
  allocationChannel?: AllocationChannel;
  spec?: Record<string, unknown> | null;
  storage?: ModelStorage;
  idleMinutes?: string;
  runtimeMinutes?: string;
};

function normalizeAllocationChannel(value: unknown): AllocationChannel {
  return value === 'colab_rest' ? 'colab_rest' : 'colab_cli';
}

function allocationChannelLabel(channel?: AllocationChannel | string | null): string {
  return channel === 'colab_rest' ? '官方 REST API' : 'Colab CLI 隧道';
}

function formatRestEpochWait(untilEpoch?: number | null, nowSec = Math.floor(Date.now() / 1000)): string | null {
  if (!untilEpoch) return null;
  const rem = Math.ceil(untilEpoch - nowSec);
  if (rem <= 0) return null;
  if (rem < 60) return `${rem}s`;
  const mins = Math.ceil(rem / 60);
  if (mins < 60) return `${mins}m`;
  const hrs = Math.floor(mins / 60);
  const remMins = mins % 60;
  return remMins > 0 ? `${hrs}h${remMins}m` : `${hrs}h`;
}

function restReasonText(code?: string | null): string {
  if (!code) return '不可用';
  const map: Record<string, string> = {
    ACCOUNT_COLAB_REST_NOT_CONNECTED: '未绑定官方 REST API',
    ACCOUNT_COLAB_REST_REAUTH_REQUIRED: '官方 REST API 需重新授权',
    OAUTH_CLIENT_MISCONFIGURED: 'Web OAuth 配置异常',
    NATIVE_SSH_CLI_REQUIRED: '需先完成 Colab CLI 授权底座',
    rate_limited_user: '429 账号冷却中',
    rate_limited_project: '429 项目冷却中',
    quota_4h_exhausted: '4h 本地硬配额已满',
    quota_24h_exhausted: '24h 本地硬配额已满',
    rate_1m_user: '1m 节流等待中',
    rate_1m_project: '项目 1m 节流等待中',
    min_post_interval: '发包间隔冷却中',
    retry_cooldown: '重试喘息冷却中',
  };
  return map[code] || code;
}

function normalizeStoredStorage(value: unknown): ModelStorage | undefined {
  if (!value || typeof value !== 'object' || Array.isArray(value)) return undefined;
  const item = value as Record<string, unknown>;
  if (item.model_storage_mode !== 'local' && item.model_storage_mode !== 'drive_mount') return undefined;
  if (typeof item.cache_gb !== 'number' || !Number.isInteger(item.cache_gb) || item.cache_gb < 1 || item.cache_gb > 2147483647) {
    return undefined;
  }
  if (
    typeof item.cache_max_age_minutes !== 'number'
    || !Number.isInteger(item.cache_max_age_minutes)
    || item.cache_max_age_minutes < 1
    || item.cache_max_age_minutes > 153722867
  ) {
    return undefined;
  }
  return {
    model_storage_mode: 'local',
    cache_gb: item.cache_gb,
    cache_max_age_minutes: item.cache_max_age_minutes,
  };
}

function isPositiveIntText(value: unknown): value is string {
  return typeof value === 'string' && value.trim() !== '' && Number.isInteger(Number(value)) && Number(value) >= 1;
}

function loadNativePrefs(): NativePrefs {
  try {
    const raw = localStorage.getItem(NATIVE_PREFS_KEY);
    if (!raw) return {};
    const parsed = JSON.parse(raw) as Record<string, unknown>;
    if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) return {};
    const rawSpec = parsed.spec && typeof parsed.spec === 'object' && !Array.isArray(parsed.spec)
      ? parsed.spec as Record<string, unknown>
      : null;
    const normalizedSpec = rawSpec ? normalizeGpuSpecKey(rawSpec) : null;
    const spec = normalizedSpec ? ({ ...normalizedSpec } as Record<string, unknown>) : rawSpec;
    return {
      account: typeof parsed.account === 'string' ? parsed.account : undefined,
      accountStrategy: normalizeAccountStrategy(parsed.accountStrategy, DEFAULT_GPU_ACCOUNT_STRATEGY),
      allocationChannel: normalizeAllocationChannel(parsed.allocationChannel),
      spec,
      storage: normalizeStoredStorage(parsed.storage),
      idleMinutes: isPositiveIntText(parsed.idleMinutes) ? parsed.idleMinutes : undefined,
      runtimeMinutes: isPositiveIntText(parsed.runtimeMinutes) ? parsed.runtimeMinutes : undefined,
    };
  } catch {
    return {};
  }
}

function saveNativePrefs(prefs: NativePrefs) {
  try { localStorage.setItem(NATIVE_PREFS_KEY, JSON.stringify(prefs)); } catch { /* browser storage unavailable */ }
}
function formatEventClock(value?: string): string {
  if (!value) return '';
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return '';
  return date.toLocaleTimeString('zh-CN', { hour12: false, hour: '2-digit', minute: '2-digit', second: '2-digit' });
}

type RestartPhase = 'checking' | 'syncing' | 'rebooting' | 'recovering' | 'succeeded' | 'failed';
type NativeRestart = NativeRestartInfo & { created_at?: number; completed_at?: number };
type NativeEvent = { state?: string; message?: string; created_at?: string };
type NativeStatus = {
  external_adoption_enabled?: boolean;
  allocation_channel?: AllocationChannel | null;
  rest_quota_summary?: RestQuotaSummary | null;
  runtime_origin?: string | null;
  adopted_at?: string | null;
  adopted_endpoint_hint?: string | null;
  release_unverified?: boolean;
  connection_mode?: NativeConnectionMode;
  active_connection_mode?: NativeConnectionMode | null;
  native_ssh_account_eligibility?: NativeAccountEligibility | null;
  error_code?: string;
  configured: boolean;
  tunnel_configured?: boolean;
  web_ui_configured?: boolean;
  url?: string;
  ready: boolean;
  can_restart: boolean;
  has_pending_offline_plugins?: boolean;
  restart?: NativeRestart;
  state: string;
  stage?: string | null;
  gpu_reported?: string | null;
  timings?: Record<string, number>;
  timing_details?: Record<string, TimingDetail>;
  instance_id?: string;
  job_id?: string | null;
  error?: string;
  tunnel_error?: string | null;
  tunnel_error_code?: string | null;
  timeouts: { defaults: Timeouts };
  model_storage_defaults: ModelStorage;
  model_storage?: ModelStorage;
  model_storage_known?: boolean;
  local_storage_policy?: { auto_cleanup_enabled: boolean; min_free_gb: number };
  disk?: { disk_free_bytes?: number; disk_total_bytes?: number; disk_used_bytes?: number };
  drive_sync?: NativeDriveSyncStatus | null;
  recovery?: RecoveryPlan | null;
  allocation_retry?: AllocationRetryState | null;
  auto_select_account?: boolean;
  self_heal?: Record<string, unknown> | null;
  transferred_out?: { instance_id: string; to_pool: string; state?: string } | null;
  standby_instance?: {
    instance_id: string;
    account_id?: string | null;
    account_alias?: string | null;
    spec?: Record<string, unknown> | null;
    gpu_reported?: string | null;
    idle_deadline_at?: number | null;
    remaining_seconds?: number | null;
    error?: string | null;
    runtime_origin?: string | null;
    adopted_at?: string | null;
    adopted_endpoint_hint?: string | null;
  } | null;
  transferring_in?: {
    instance_id: string;
    from_pool?: string | null;
    phase?: string | null;
    transfer_job_id?: string | null;
    started_at?: number | null;
  } | null;
  events: NativeEvent[];
};
const restartMessages: Record<RestartPhase, string> = {
  checking: '检查生成、安装和 Drive 同步状态',
  syncing: '确认云端同步状态',
  rebooting: '重启 ComfyUI',
  recovering: '等待服务恢复',
  succeeded: 'ComfyUI 已重启，模型列表已刷新',
  failed: 'ComfyUI 重启失败',
};

const NativeStageTimelines = memo(function NativeStageTimelines({
  status,
  restart,
  statusFetchedAtMs,
  startupPending,
  restartInProgress,
  submittingRestart,
  pendingRestart,
  pendingStart,
  restartMatchesCurrent,
}: {
  status: NativeStatus | null;
  restart: NativeRestart | undefined;
  statusFetchedAtMs: number;
  startupPending: boolean;
  restartInProgress: boolean;
  submittingRestart: boolean;
  pendingRestart: { id: string; previous?: string } | undefined;
  pendingStart: boolean;
  restartMatchesCurrent: boolean;
}) {
  const [clockMs, setClockMs] = useState(() => statusFetchedAtMs);
  useEffect(() => {
    setClockMs(statusFetchedAtMs);
  }, [statusFetchedAtMs]);

  const hasLiveTiming = useMemo(() => {
    const startupLive = Object.values(status?.timing_details || {}).some((item) => item?.status === 'in_progress');
    const restartLive = Object.values(restart?.timing_details || {}).some((item) => item?.status === 'in_progress');
    return startupLive || restartLive || startupPending || restartInProgress;
  }, [status?.timing_details, restart?.timing_details, startupPending, restartInProgress]);

  useEffect(() => {
    if (!hasLiveTiming) return;
    const timer = window.setInterval(() => setClockMs(Date.now()), 1000);
    return () => window.clearInterval(timer);
  }, [hasLiveTiming]);

  const fallbackActiveRef = useRef<{ key: string; sinceMs: number } | null>(null);
  const activeStageIdentity = useMemo(() => {
    const restartActiveKey = Object.entries(restart?.timing_details || {}).find(([, item]) => item?.status === 'in_progress')?.[0];
    if (restartActiveKey) return `restart:${restart?.restart_id || ''}:${restartActiveKey}`;
    const startupActiveKey = Object.entries(status?.timing_details || {}).find(([, item]) => item?.status === 'in_progress')?.[0];
    if (startupActiveKey) return `startup:${status?.job_id || ''}:${startupActiveKey}`;
    if (restartInProgress) return `restart:${pendingRestart?.id || restart?.restart_id || 'pending'}:checking`;
    if (pendingStart) return 'startup:pending:queue';
    return '';
  }, [restart?.restart_id, restart?.timing_details, status?.job_id, status?.timing_details, restartInProgress, pendingRestart?.id, pendingStart]);

  if (activeStageIdentity) {
    if (fallbackActiveRef.current?.key !== activeStageIdentity) {
      fallbackActiveRef.current = { key: activeStageIdentity, sinceMs: statusFetchedAtMs };
    }
  } else {
    fallbackActiveRef.current = null;
  }

  const elapsedDeltaSeconds = hasLiveTiming ? Math.max(0, (clockMs - statusFetchedAtMs) / 1000) : 0;
  const fallbackActiveSeconds = fallbackActiveRef.current
    ? Math.max(0, (clockMs - fallbackActiveRef.current.sinceMs) / 1000)
    : undefined;

  const startupStages = useMemo(() => buildNativeStartupStages({
    state: status?.state,
    stage: status?.stage,
    timings: status?.timings,
    timingDetails: status?.timing_details,
    elapsedDeltaSeconds,
    fallbackActiveSeconds,
  }), [status?.state, status?.stage, status?.timings, status?.timing_details, elapsedDeltaSeconds, fallbackActiveSeconds]);

  const restartStages = useMemo(() => buildNativeRestartStages({
    restart: submittingRestart || pendingRestart ? undefined : restart,
    pending: submittingRestart || Boolean(pendingRestart),
    elapsedDeltaSeconds,
    fallbackActiveSeconds,
  }), [restart, submittingRestart, pendingRestart, elapsedDeltaSeconds, fallbackActiveSeconds]);

  const showRestartPrimary = Boolean(restartMatchesCurrent && restartStages.length);
  const collapseReadyStartup = Boolean(status?.ready && !startupPending && !restartInProgress);
  const collapseReadyRestart = Boolean(status?.ready && !restartInProgress && restart?.phase === 'succeeded');

  if (showRestartPrimary) {
    return (
      <>
        <StageTimelineBar
          title="重启阶段耗时"
          items={restartStages}
          ariaLabel="重启阶段耗时"
          defaultDetailsCollapsed={collapseReadyRestart}
        />
        {startupStages.length > 0 && (
          <details className={styles.activityFold}>
            <summary>查看本次启动阶段耗时（{startupStages.length} 个阶段）</summary>
            <div className={styles.activityFoldBody}>
              <StageTimelineBar title="启动阶段耗时" items={startupStages} ariaLabel="启动阶段耗时" />
            </div>
          </details>
        )}
      </>
    );
  }
  return startupStages.length > 0
    ? (
      <StageTimelineBar
        title="启动阶段耗时"
        items={startupStages}
        ariaLabel="启动阶段耗时"
        defaultDetailsCollapsed={collapseReadyStartup}
      />
    )
    : null;
});

export function NativeComfyPage({ usage, accounts: allAccounts, migrationValidation, accountsLoaded, instances = [], desktop, onOpenSettings, onOpenCompute }: {
  usage: GpuUsageOverview | null;
  accounts: GpuAccount[];
  migrationValidation?: MigrationValidation;
  accountsLoaded: boolean;
  instances?: GpuInstanceSummary[];
  desktop: boolean;
  onOpenSettings?: () => void;
  onOpenCompute?: () => void;
}) {
  const accounts = useMemo(() => migrationValidation
    ? allAccounts.filter(a => (a.drive_account_id || a.account_id) === migrationValidation.targetAccountId)
    : allAccounts, [allAccounts, migrationValidation]);
  const initialPrefs = useMemo(() => loadNativePrefs(), []);
  const eligibleAccounts = useMemo(
    () => accounts.filter(a => {
      if (a.archived || a.enabled === false || a.allow_allocation === false) return false;
      const colabOk = a.authorization?.colab ? a.authorization.colab.connected === true : true;
      const driveOk = a.authorization?.drive ? a.authorization.drive.connected === true : true;
      return colabOk && driveOk;
    }),
    [accounts],
  );
  const [account, setAccount] = useState(() => {
    if (migrationValidation) return '';
    if (initialPrefs.account === AUTO_ACCOUNT_PREF) return '';
    if (initialPrefs.account) {
      if (!accountsLoaded || eligibleAccounts.some(a => a.account_id === initialPrefs.account)) return initialPrefs.account;
    }
    return eligibleAccounts.length >= 2 ? '' : (eligibleAccounts[0]?.account_id || '');
  });
  const [accountStrategy, setAccountStrategy] = useState<AccountSelectionStrategy>(
    () => normalizeAccountStrategy(initialPrefs.accountStrategy, DEFAULT_GPU_ACCOUNT_STRATEGY),
  );
  const [allocationChannel, setAllocationChannel] = useState<AllocationChannel>(
    () => (migrationValidation ? 'colab_cli' : normalizeAllocationChannel(initialPrefs.allocationChannel)),
  );
  const [restQuotaOverview, setRestQuotaOverview] = useState<RestQuotaOverview | null>(null);
  const [restQuotaLoading, setRestQuotaLoading] = useState(false);
  const [restRetryOpen, setRestRetryOpen] = useState(false);
  const [spec, setSpec] = useState<Record<string, unknown> | null>(() => initialPrefs.spec ?? null);
  const [status, setStatus] = useState<NativeStatus | null>(null);
  const [error, setError] = useState('');
  const [starting, setStarting] = useState(false);
  const [pendingStart, setPendingStart] = useState(false);
  const [entering, setEntering] = useState(false);
  const [stopConfirm, setStopConfirm] = useState(false);
  const [submittingRestart, setSubmittingRestart] = useState(false);
  const [pendingRestart, setPendingRestart] = useState<{ id: string; previous?: string }>();
  const [telemetry, setTelemetry] = useState<NativeTelemetry | null>(null);
  const [refreshingTelemetry, setRefreshingTelemetry] = useState(false);
  const [freeingMemory, setFreeingMemory] = useState(false);
  const [freeNotice, setFreeNotice] = useState('');
  const [localStorageOpen, setLocalStorageOpen] = useState(false);
  const [cancellingRecovery, setCancellingRecovery] = useState(false);
  const [cancellingRetry, setCancellingRetry] = useState(false);
  const [recoveryClockSec, setRecoveryClockSec] = useState(() => Math.floor(Date.now() / 1000));
  const [autoOpen, setAutoOpen] = useState(false);
  const [statusFetchedAtMs, setStatusFetchedAtMs] = useState(() => Date.now());
  const [storage, setStorage] = useState<ModelStorage | undefined>(() => initialPrefs.storage);
  const [idleMinutes, setIdleMinutes] = useState(() => initialPrefs.idleMinutes ?? '');
  const [runtimeMinutes, setRuntimeMinutes] = useState(() => initialPrefs.runtimeMinutes ?? '');
  const [startMode, setStartMode] = useState<'normal' | 'adopt'>('normal');
  const [stoppingStandby, setStoppingStandby] = useState(false);
  const [wizardRequest, setWizardRequest] = useState<{ seq: number; step?: 1 | 2 | 3 | 4 | 5 } | null>(null);
  const timeoutsInitialized = useRef(Boolean(initialPrefs.storage && initialPrefs.idleMinutes && initialPrefs.runtimeMinutes));
  const isSsh = status?.connection_mode === 'native_ssh';
  const sshEligibility = status?.native_ssh_account_eligibility;
  const standbyChannel = status?.standby_instance ? status.allocation_channel : null;
  const selectedChannel = standbyChannel ?? allocationChannel;
  const isRestChannel = selectedChannel === 'colab_rest' && !migrationValidation;
  const restAccountMap = useMemo(() => {
    const map = new Map<string, NonNullable<RestQuotaOverview['accounts']>[number]>();
    for (const item of restQuotaOverview?.accounts || []) {
      map.set(item.account_id, item);
    }
    return map;
  }, [restQuotaOverview]);
  const accountHasRestChannel = useCallback((item: GpuAccount) => {
    const overviewRow = restAccountMap.get(item.account_id);
    if (overviewRow) {
      return overviewRow.colab_cli_connected && overviewRow.colab_rest_connected;
    }
    const cliOk = item.authorization?.colab
      ? item.authorization.colab.connected === true && item.authorization.colab.auth_channel === 'colab_cli'
      : false;
    const restOk = item.authorization?.colab_rest
      ? item.authorization.colab_rest.connected === true && item.authorization.colab_rest.auth_state !== 'reauth_required' && item.authorization.colab_rest.auth_state !== 'client_misconfigured'
      : Boolean(item.colab_rest_connected);
    return cliOk && restOk;
  }, [restAccountMap]);
  const standbyAccountId = status?.standby_instance?.account_id || null;
  const accountAllowsNativeSpec = (item: GpuAccount) =>
    (standbyAccountId != null && item.account_id === standbyAccountId) || accountAllowsAllocationSpec(item, spec);
  const selectableAccounts = eligibleAccounts.filter(
    item => (!isSsh || sshEligibility?.[item.account_id]?.eligible)
      && (!isRestChannel || accountHasRestChannel(item))
      && accountAllowsNativeSpec(item),
  );
  const activeMode = status?.active_connection_mode || status?.connection_mode;
  const showAutoStrategies = !migrationValidation && shouldShowAutoStrategies(selectableAccounts.length);
  const effectiveAccount = account || (!showAutoStrategies && selectableAccounts.length === 1 ? selectableAccounts[0].account_id : '');
  const isAutoAccount = effectiveAccount === '';
  const accountEligible = isAutoAccount
    ? !migrationValidation && selectableAccounts.length > 0
    : selectableAccounts.some(a => a.account_id === effectiveAccount);
  const autoAccountMixedDrives = isAutoAccount && countDistinctDriveAccounts(selectableAccounts) > 1;
  const nativeSpecBlockedReason = (() => {
    if (accountEligible) return '';
    if (isRestChannel) {
      if (!isAutoAccount) {
        const targetAcct = eligibleAccounts.find(a => a.account_id === effectiveAccount);
        if (targetAcct && !accountHasRestChannel(targetAcct)) {
          const row = restAccountMap.get(targetAcct.account_id);
          return `所选账号尚未就绪官方 REST API 通道（${restReasonText(row?.reason_code || 'ACCOUNT_COLAB_REST_NOT_CONNECTED')}），请先在「设置 → 账号与授权」绑定。`;
        }
      } else if (eligibleAccounts.every(item => !accountHasRestChannel(item))) {
        return '当前没有已绑定「官方 REST API」的可用算力账号，请先在「设置 → 账号与授权」为已连 CLI 底座的账号绑定官方 REST API。';
      }
    }
    if (!isAutoAccount) {
      const targetAcct = eligibleAccounts.find(a => a.account_id === effectiveAccount);
      if (targetAcct && (!isSsh || sshEligibility?.[targetAcct.account_id]?.eligible) && !accountAllowsNativeSpec(targetAcct)) {
        return accountAllocationDisabledReason(targetAcct, spec) || '当前账号不允许分配所选 GPU 规格，请切换账号或在账号目录中开启。';
      }
      return '';
    }
    const baseCandidates = eligibleAccounts.filter(item => !isSsh || sshEligibility?.[item.account_id]?.eligible);
    if (baseCandidates.length > 0 && baseCandidates.every(item => !accountAllowsNativeSpec(item))) {
      return `当前没有允许分配 ${String(spec?.accelerator || '所选 GPU')} 的可用账号，请在账号目录中开启。`;
    }
    return '';
  })();

  const refreshRestQuota = useCallback(async (signal?: AbortSignal) => {
    setRestQuotaLoading(true);
    try {
      const data = await getComputeRestQuota(signal);
      if (!signal?.aborted) setRestQuotaOverview(data);
    } catch {
      /* keep previous snapshot on transient failure */
    } finally {
      if (!signal?.aborted) setRestQuotaLoading(false);
    }
  }, []);

  useEffect(() => {
    if (!isRestChannel) return;
    const controller = new AbortController();
    void refreshRestQuota(controller.signal);
    return () => controller.abort();
  }, [isRestChannel, refreshRestQuota, accounts]);

  useEffect(() => {
    if (!accountsLoaded) return;
    if (account && !eligibleAccounts.some(a => a.account_id === account)) {
      const fallback = eligibleAccounts.length >= 2 ? '' : (eligibleAccounts[0]?.account_id || '');
      if (fallback !== account) setAccount(fallback);
    }
  }, [accountsLoaded, eligibleAccounts, account]);

  useEffect(() => {
    if (migrationValidation) return;
    const next: NativePrefs = {};
    next.account = account || AUTO_ACCOUNT_PREF;
    next.accountStrategy = accountStrategy;
    next.allocationChannel = allocationChannel;
    if (spec) next.spec = spec;
    const normalizedStorage = normalizeStoredStorage(storage);
    if (normalizedStorage) next.storage = normalizedStorage;
    if (isPositiveIntText(idleMinutes)) next.idleMinutes = idleMinutes;
    if (isPositiveIntText(runtimeMinutes)) next.runtimeMinutes = runtimeMinutes;
    saveNativePrefs(next);
  }, [account, accountStrategy, allocationChannel, spec, storage, idleMinutes, runtimeMinutes, migrationValidation]);
  const key = useRef(crypto.randomUUID());
  const opening = useRef(false);
  const restartDialog = useRef<HTMLDialogElement>(null);
  const sendingRestart = useRef(false);
  const sendingStart = useRef(false);
  const [sessionInspector, setSessionInspector] = useState<InstanceInspectorResponse | null>(null);
  const selectedBalance = isAutoAccount ? undefined : usage?.accounts?.find(row => row.account_id === effectiveAccount);
  const allEligibleBelowFloor = isAutoAccount && selectableAccounts.length > 0 && selectableAccounts.every(
    a => Boolean(usage?.accounts?.find(row => row.account_id === a.account_id)?.below_floor),
  );
  const currentGuard = usage?.guard;
  const blocked = currentGuard?.soft_tripped || (isAutoAccount ? allEligibleBelowFloor : selectedBalance?.below_floor);

  async function enter(newTab: boolean, signal?: AbortSignal) {
    if (opening.current || signal?.aborted) return;
    const popup = newTab ? window.open('', '_blank') : null;
    if (newTab && !popup) {
      setError('无法打开新标签页，请允许此站点打开弹出窗口后重试。');
      return;
    }
    opening.current = true;
    setEntering(true);
    setError('');
    try {
      if (popup) {
        popup.opener = null;
        popup.document.title = '原生 ComfyUI';
        popup.document.body.textContent = '正在连接原生 ComfyUI…';
      }
      const data = await apiFetch<{ url: string; ticket: string }>('/api/gpu/native/ticket', { method: 'POST', signal });
      if (signal?.aborted) return;
      if (popup?.closed) throw new Error('新标签页已关闭，请重新打开。');
      submitNativeHandoff(popup?.document ?? document, data);
    } catch (cause) {
      popup?.close();
      if (!signal?.aborted) setError(apiMessage(cause));
    } finally {
      opening.current = false;
      setEntering(false);
    }
  }
  const pollStatus = useCallback(async (signal: AbortSignal) => {
    try {
      const data = await apiFetch<NativeStatus>('/api/gpu/native/status', { signal });
      if (signal.aborted) return;
      const nowMs = Date.now();
      setStatus(data);
      setStatusFetchedAtMs(nowMs);
      setPendingStart(false);
      setPendingRestart(pending => {
        const observed = data.restart?.restart_id;
        return pending && data.instance_id && observed !== pending.id && observed === pending.previous ? pending : undefined;
      });
      if (!timeoutsInitialized.current) {
        setStorage(current => current ?? data.model_storage_defaults);
        setIdleMinutes(current => current || String(data.timeouts.defaults.retain_idle_minutes));
        setRuntimeMinutes(current => current || String(data.timeouts.defaults.max_runtime_minutes));
        timeoutsInitialized.current = true;
      }
      if (data.ready && autoOpen) {
        setAutoOpen(false);
        if (!desktop && data.web_ui_configured !== false) await enter(false, signal);
      }
    } catch (cause) { if (!signal.aborted) setError(apiMessage(cause)); }
  }, [autoOpen, desktop]);

  const recoveryPlan = status?.recovery ?? null;
  const recoveryState = recoveryPlan?.state || '';
  const recoveryInProgress = recoveryState === 'scheduled' || recoveryState === 'dispatching' || recoveryState === 'cancelling';
  const recoveryRestoringModels = recoveryState === 'restoring_env';
  const recoveryWildModels = recoveryPlan?.wild_models || [];
  const recoveryCountdownSec = recoveryPlan?.next_retry_at
    ? Math.max(0, Math.ceil(recoveryPlan.next_retry_at - recoveryClockSec))
    : 0;
  const allocationRetry = status?.allocation_retry ?? null;
  const allocationRetryActive = Boolean(
    allocationRetry?.active && status && !status.ready && !terminalStates.has(status.state),
  );
  const allocationRetryWaiting = Boolean(allocationRetryActive && allocationRetry?.phase === 'waiting' && allocationRetry?.next_retry_at);
  const standbyInstance = status?.standby_instance ?? null;
  const alignedStandbyRef = useRef<string>('');

  useEffect(() => {
    if (!standbyInstance?.instance_id) {
      alignedStandbyRef.current = '';
      return;
    }
    if (alignedStandbyRef.current === standbyInstance.instance_id) return;
    alignedStandbyRef.current = standbyInstance.instance_id;
    if (standbyInstance.account_id && eligibleAccounts.some(a => a.account_id === standbyInstance.account_id)) {
      setAccount(standbyInstance.account_id);
    }
    if (standbyInstance.spec && typeof standbyInstance.spec === 'object') {
      setSpec(standbyInstance.spec);
    }
  }, [standbyInstance, eligibleAccounts]);

  useEffect(() => {
    if (!status?.ready) {
      setLocalStorageOpen(false);
    }
  }, [status?.ready, status?.instance_id]);

  const standbyRemainingSec = standbyInstance?.idle_deadline_at != null
    ? Math.max(0, Math.ceil(standbyInstance.idle_deadline_at - recoveryClockSec))
    : (standbyInstance?.remaining_seconds ?? 0);

  useEffect(() => {
    if ((!recoveryInProgress || !recoveryPlan?.next_retry_at) && !allocationRetryWaiting && !standbyInstance?.idle_deadline_at) return;
    setRecoveryClockSec(Math.floor(Date.now() / 1000));
    const timer = window.setInterval(() => setRecoveryClockSec(Math.floor(Date.now() / 1000)), 1000);
    return () => window.clearInterval(timer);
  }, [recoveryInProgress, recoveryPlan?.next_retry_at, allocationRetryWaiting, standbyInstance?.idle_deadline_at]);

  const nativeTransitioning = Boolean(
    pendingStart || pendingRestart || recoveryInProgress || recoveryRestoringModels || allocationRetryActive
    || (status && status.state !== 'stopped' && !terminalStates.has(status.state))
    || status?.restart?.phase === 'checking' || status?.restart?.phase === 'syncing'
    || status?.restart?.phase === 'rebooting' || status?.restart?.phase === 'recovering',
  );
  useSmartPoll(pollStatus, {
    enabled: true,
    active: nativeTransitioning,
    activeMs: 3000,
    idleMs: status?.ready ? 15000 : 20000,
  });
  const startupPending = Boolean(pendingStart || (status?.job_id && !status.ready && status.state !== 'stopped' && !terminalStates.has(status.state)));
  const validTimeouts = [idleMinutes, runtimeMinutes].every(value => Number.isInteger(Number(value)) && Number(value) >= 1);
  const validStorage = storage && Number.isInteger(storage.cache_gb) && storage.cache_gb >= 1
    && storage.cache_gb <= 2147483647 && Number.isInteger(storage.cache_max_age_minutes)
    && storage.cache_max_age_minutes >= 1 && storage.cache_max_age_minutes <= 153722867;
  const effective = status?.model_storage;
  const summaryInstance = status?.instance_id
    ? instances.find(item => (item.id || item.instance_id) === status.instance_id)
    : undefined;
  const inspectorMatchesCurrent = Boolean(
    status?.instance_id
    && sessionInspector?.instance
    && (sessionInspector.instance.instance_id === status.instance_id || (sessionInspector.instance as unknown as { id?: string }).id === status.instance_id),
  );
  const instance: GpuInstanceSummary | undefined = inspectorMatchesCurrent && sessionInspector?.instance
    ? { ...(summaryInstance || {}), ...(sessionInspector.instance as unknown as GpuInstanceSummary) }
    : summaryInstance;
  const scheduledSession = inspectorMatchesCurrent && sessionInspector?.billing?.found
    ? sessionInspector.billing
    : null;
  const shouldPollInspector = Boolean(
    status?.instance_id
    && (status.ready || Boolean(summaryInstance) || (status.state !== 'stopped' && !terminalStates.has(status.state))),
  );
  const pollInspector = useCallback(async (signal?: AbortSignal) => {
    const targetId = status?.instance_id;
    if (!targetId) return;
    try {
      const res = await getInstanceInspector(targetId, false, signal);
      if (!signal?.aborted) setSessionInspector(res);
    } catch {
      /* retain previous billing/inspector snapshot on transient read failure */
    }
  }, [status?.instance_id]);
  useEffect(() => {
    if (!shouldPollInspector) setSessionInspector(null);
  }, [shouldPollInspector, status?.instance_id]);
  useSmartPoll(pollInspector, {
    enabled: shouldPollInspector,
    active: shouldPollInspector,
    activeMs: 15000,
    idleMs: 25000,
  });
  const restart = status?.restart;
  const restartInProgress = submittingRestart || Boolean(pendingRestart)
    || restart?.phase === 'checking' || restart?.phase === 'syncing'
    || restart?.phase === 'rebooting' || restart?.phase === 'recovering';
  const restartError = restart?.phase === 'failed'
    ? `${restartMessages[restart.failed_phase || 'failed']}：${restart.error || 'ComfyUI 重启失败'}`
    : '';
  const restartMatchesCurrent = Boolean(
    restartInProgress
    || (restart && status?.instance_id && restart.instance_id === status.instance_id),
  );
  const hasTimeline = Boolean(
    restartMatchesCurrent
    || startupPending
    || status?.stage
    || Object.keys(status?.timings || {}).length
    || Object.keys(status?.timing_details || {}).length,
  );

  const refreshStatusNow = useCallback(() => {
    const controller = new AbortController();
    void pollStatus(controller.signal);
  }, [pollStatus]);

  const shouldPollMemory = Boolean(status?.ready && !restartInProgress);
  const pollMemory = useCallback(async (signal?: AbortSignal, force = false) => {
    try {
      const res = await getNativeTelemetry(force, signal);
      if (!signal?.aborted) {
        setTelemetry(res.ready ? res.telemetry : null);
      }
    } catch {
      // Keep last sampled memory snapshot on transient network error.
    }
  }, []);

  useEffect(() => {
    if (!shouldPollMemory) {
      setTelemetry(null);
      setFreeNotice('');
    }
  }, [shouldPollMemory]);

  useSmartPoll(
    useCallback((signal) => pollMemory(signal, false), [pollMemory]),
    {
      enabled: shouldPollMemory,
      active: shouldPollMemory,
      activeMs: 5000,
      idleMs: 15000,
    },
  );

  async function refreshMemoryNow() {
    if (refreshingTelemetry || !shouldPollMemory) return;
    setRefreshingTelemetry(true);
    try {
      await pollMemory(undefined, true);
    } finally {
      setRefreshingTelemetry(false);
    }
  }

  async function handleFreeMemory() {
    if (freeingMemory || !status?.ready || restartInProgress) return;
    setFreeingMemory(true);
    setError('');
    setFreeNotice('');
    try {
      const result = await freeNativeMemory({ unload_models: true, free_memory: true });
      if (result.after) setTelemetry(result.after);
      if (result.deferred_by_queue) {
        setFreeNotice('已发送清理指令；当前有任务执行中，将在当前任务完成后自动释放显存与节点缓存。');
      } else {
        const parts: string[] = [];
        if (result.vram_freed_bytes != null && result.vram_freed_bytes >= 32 * 1024 * 1024) {
          parts.push(`显存释放 ${formatGiB(result.vram_freed_bytes, 2)}`);
        }
        if (result.ram_freed_bytes != null && result.ram_freed_bytes >= 32 * 1024 * 1024) {
          parts.push(`内存释放 ${formatGiB(result.ram_freed_bytes, 2)}`);
        }
        if (parts.length > 0) {
          setFreeNotice(`已释放显存与节点缓存（${parts.join('，')}；不删除磁盘模型文件）。`);
        } else if (result.after) {
          setFreeNotice(
            `已执行显存与节点缓存清理（当前显存 ${formatGiB(result.after.vram_used_bytes)}，内存 ${formatGiB(result.after.ram_used_bytes)}；不删除磁盘模型文件）。`,
          );
        } else {
          setFreeNotice('已发送显存与节点缓存清理指令（不删除磁盘模型文件）。');
        }
      }
    } catch (cause) {
      setError(apiMessage(cause));
    } finally {
      setFreeingMemory(false);
    }
  }

  const vramPct = telemetry?.vram_total_bytes && telemetry.vram_used_bytes != null
    ? Math.max(0, Math.min(100, (telemetry.vram_used_bytes / telemetry.vram_total_bytes) * 100))
    : null;
  const ramPct = telemetry?.ram_total_bytes && telemetry.ram_used_bytes != null
    ? Math.max(0, Math.min(100, (telemetry.ram_used_bytes / telemetry.ram_total_bytes) * 100))
    : null;
  const diskFreeBytes = telemetry?.disk_free_bytes ?? status?.disk?.disk_free_bytes ?? null;
  const diskTotalBytes = telemetry?.disk_total_bytes ?? status?.disk?.disk_total_bytes ?? null;
  const diskUsedBytes = telemetry?.disk_used_bytes ?? status?.disk?.disk_used_bytes ?? null;
  const diskMinFreeGb = status?.local_storage_policy?.min_free_gb ?? telemetry?.disk_min_free_gb ?? null;
  const driveSync = telemetry?.drive_sync ?? status?.drive_sync ?? (inspectorMatchesCurrent ? sessionInspector?.runtime?.native_drive_sync : null) ?? null;
  const diskMetric = computeDiskMetric({
    freeBytes: diskFreeBytes,
    totalBytes: diskTotalBytes,
    usedBytes: diskUsedBytes,
    minFreeGb: diskMinFreeGb,
  });
  const diskTone = diskFreeTone(diskMetric.freeBytes, diskMetric.minFreeGb);
  const diskSubText = (() => {
    const freeLabel = diskMetric.freeBytes !== null ? `剩余 ${formatDiskFreeGiB(diskMetric.freeBytes)}` : null;
    if (diskMetric.hasCapacity) {
      if (diskTone === 'danger') return `${freeLabel} · 低于 5 GiB 保护线`;
      if (diskTone === 'warn') return `${freeLabel} · 低于 ${diskMetric.minFreeGb} GiB 保留水位`;
      return freeLabel || '本地 SSD 可用空间';
    }
    if (diskTone === 'danger') return '低于 5 GiB 保护线，请清理或减少模型';
    if (diskTone === 'warn') return `剩余不足 ${diskMetric.minFreeGb} GiB，下载大模型前请留意`;
    return '本地 SSD 可用空间';
  })();
  const queueRunning = telemetry?.queue_running ?? 0;
  const queuePending = telemetry?.queue_pending ?? 0;
  const sessionDraining = Boolean(
    (inspectorMatchesCurrent && sessionInspector?.runtime?.native_draining)
    || driveSync?.draining
    || instance?.state === 'releasing',
  );
  const hasActiveSession = Boolean(scheduledSession || instance);
  const showResourceCard = Boolean(status?.ready && !restartInProgress);
  const {
    sessionDegraded,
    showSessionPanel,
    sessionStatusLabel,
    sessionStatusTone,
    activityStatusLabel,
    degradedDetail,
  } = deriveNativeSessionViewState({
    status,
    restartInProgress,
    hasRestartRecord: Boolean(restart),
    startupPending,
    pendingStart,
    draining: sessionDraining,
    restartPhaseLabel: restart && !['failed', 'succeeded'].includes(restart.phase)
      ? restartMessages[restart.phase]
      : restartMessages.checking,
    restartSucceededLabel: restart?.phase === 'succeeded' ? restartMessages.succeeded : null,
  });

  async function handleCancelRecovery() {
    if (!recoveryPlan?.plan_id || cancellingRecovery) return;
    setCancellingRecovery(true);
    setError('');
    try {
      await cancelRecoveryPlan(recoveryPlan.plan_id, `native-recovery-cancel:${recoveryPlan.plan_id}`);
      refreshStatusNow();
    } catch (cause) {
      setError(apiMessage(cause));
    } finally {
      setCancellingRecovery(false);
    }
  }

  async function handleCancelRetry() {
    if (!status?.job_id || cancellingRetry) return;
    setCancellingRetry(true);
    setError('');
    try {
      await cancelGpuJob(status.job_id);
      setAutoOpen(false);
      refreshStatusNow();
    } catch (cause) {
      setError(apiMessage(cause));
    } finally {
      setCancellingRetry(false);
    }
  }

  async function restartNative() {
    const instance = status?.instance_id;
    if (!instance || !status?.can_restart || sendingRestart.current) return;
    sendingRestart.current = true;
    restartDialog.current?.close();
    setSubmittingRestart(true);
    setError('');
    try {
      const result = await apiFetch<{ restart_id: string }>('/api/gpu/native/restart', {
        method: 'POST',
        headers: { 'Idempotency-Key': `native-restart:${instance}:${restart?.restart_id || 'first'}` },
        body: JSON.stringify({ instance_id: instance }),
      }, 40_000);
      setPendingRestart({ id: result.restart_id, previous: restart?.restart_id });
      refreshStatusNow();
    } catch (cause) { setError(apiMessage(cause)); }
    finally { sendingRestart.current = false; setSubmittingRestart(false); }
  }
  async function start() {
    if (sendingStart.current || startupPending || !accountsLoaded || !accountEligible) return;
    if (!validTimeouts) { setError('请填写正整数分钟数。'); return; }
    sendingStart.current = true;
    setStarting(true); setError('');
    try {
      await apiFetch('/api/gpu/native/start', {
        method: 'POST',
        headers: { 'Idempotency-Key': key.current },
        body: JSON.stringify({
          account_id: effectiveAccount || null,
          allocation_channel: isRestChannel ? 'colab_rest' : 'colab_cli',
          ...(migrationValidation ? { migration_validation_job_id: migrationValidation.jobId } : {}),
          ...(standbyInstance ? { instance_id: standbyInstance.instance_id } : {}),
          ...(!effectiveAccount ? { account_selection_strategy: accountStrategy } : {}),
          spec: { key: spec },
          retain_idle_minutes: Number(idleMinutes),
          max_runtime_minutes: Number(runtimeMinutes),
          ...storage,
        }),
      });
      key.current = crypto.randomUUID();
      setPendingStart(true);
      setAutoOpen(!desktop);
      refreshStatusNow();
    } catch (cause) { setError(apiMessage(cause)); }
    finally { sendingStart.current = false; setStarting(false); }
  }
  const openSetupWizard = useCallback((step?: 1 | 2 | 3 | 4 | 5) => {
    setWizardRequest(current => ({ seq: (current?.seq || 0) + 1, step }));
  }, []);
  const handleStopStandby = useCallback(async (instanceId: string) => {
    if (!instanceId || stoppingStandby) return;
    setStoppingStandby(true);
    setError('');
    try {
      await apiFetch(`/api/gpu/instances/${encodeURIComponent(instanceId)}/stop`, {
        method: 'POST',
        headers: { 'Idempotency-Key': `native-standby-stop:${instanceId}` },
        body: JSON.stringify({ confirmed: true }),
      });
      refreshStatusNow();
    } catch (cause) {
      setError(apiMessage(cause));
    } finally {
      setStoppingStandby(false);
    }
  }, [stoppingStandby, refreshStatusNow]);

  const isExternalAdopted = Boolean(
    status?.runtime_origin === 'external_adopted' || instance?.runtime_origin === 'external_adopted',
  );
  const adoptedEndpointHint = status?.adopted_endpoint_hint || instance?.adopted_endpoint_hint || null;
  const externalSlotConflict = useMemo(() => {
    if (recoveryPlan && recoveryInProgress) {
      return {
        code: 'NATIVE_ACTIVE',
        message: '原生 ComfyUI 自动恢复计划正在推进中，请先取消自动恢复后再接管外部实例。',
        action: 'cancel_recovery' as const,
        plan_id: recoveryPlan.plan_id,
      };
    }
    if (standbyInstance) {
      return {
        code: 'NATIVE_ACTIVE',
        message: '原生域已有启动失败待命实例，请先原地重试或停止释放该待命卡后再接管外部实例。',
        action: 'stop_standby' as const,
        instance_id: standbyInstance.instance_id,
      };
    }
    if (status?.release_unverified) {
      return {
        code: 'NATIVE_ACTIVE',
        message: '上一原生实例的释放尚未完成远端核对，请等待释放确认后再接管外部实例。',
        action: 'instances' as const,
        instance_id: status.instance_id || null,
      };
    }
    return null;
  }, [recoveryPlan, recoveryInProgress, standbyInstance, status?.release_unverified, status?.instance_id]);

  const [workspaceOpen, setWorkspaceOpen] = useState(false);
  const webUiReady = status?.web_ui_configured !== false;
  if (workspaceOpen) {
    return (
      <NativeWorkspaceManager
        onBack={() => {
          setWorkspaceOpen(false);
          refreshStatusNow();
        }}
        onMutated={refreshStatusNow}
      />
    );
  }
  return <section className={styles.nativeWorkspace}>
    <div className={styles.nativeHeader}>
      <div className="actions nativeApiHeading">
        <div className={styles.nativeTitleGroup}>
          <h1>原生 ComfyUI</h1>
          {activeMode && (
            <button
              type="button"
              className={styles.nativeModeBadge}
              aria-label={`当前连接方式：${nativeConnectionLabel[activeMode]}，点击查看连接配置`}
              title="点击打开连接配置"
              onClick={() => openSetupWizard(1)}
            >
              <span
                className={styles.nativeModeDot}
                data-ready={status?.configured && status?.tunnel_configured !== false ? 'true' : undefined}
                aria-hidden
              />
              {nativeConnectionLabel[activeMode]}
            </button>
          )}
        </div>
        <div className="actions">
          <button
            type="button"
            className="button secondary"
            onClick={() => setWorkspaceOpen(true)}
            title="免开 GPU 管理原生工作流、自定义节点插件与构建缓存"
          >
            <FolderKanban size={15} aria-hidden />
            工作流与插件管理
            {status?.has_pending_offline_plugins && (
              <span className={styles.wsPendingDot} title="已有离线插件变更待下次启动生效" aria-label="有待生效变更" />
            )}
          </button>
          <NativeSetupWizard
            configured={status?.configured}
            webUiConfigured={status?.web_ui_configured}
            openRequest={wizardRequest}
            onSaved={refreshStatusNow}
            onOpenSettings={onOpenSettings}
          />
          <NativeApiSettings accounts={accounts} balances={usage?.accounts} sshEligibility={isSsh ? sshEligibility ?? {} : undefined} />
        </div>
      </div>
      <p className={styles.nativeSubtitle}>打开官方节点编辑器。可以直接导入工作流 JSON 或拖入带工作流的原图，使用原生保存、扩展和 Manager。</p>
    </div>
    {migrationValidation && (
      <div className={styles.wizardBanner} role="status">
        <div>
          <strong>跨账号迁移验收 · {migrationValidation.jobId}</strong>
          <p className="muted small">仅使用写入目标盘 {migrationValidation.targetAccountId} 的算力账号。启动 GPU 可能产生 CU 费用。</p>
          {accountsLoaded && !eligibleAccounts.length && <p>当前没有可用的目标盘算力账号，请检查授权和委托。</p>}
        </div>
      </div>
    )}
    {status && (!status.configured || status.tunnel_configured === false) && (
      <div className={styles.wizardBanner} role="region" aria-label="原生 ComfyUI 初始配置引导">
        <div>
          <strong>{isSsh ? "配置 Native SSH 连接" : "配置 Cloudflare Tunnel 连接"}</strong>
          <p className="muted small">
            {isSsh ? "检查 Colab CLI 授权、Drive 和 CU 余额，或选择 Cloudflare Tunnel。" : "填写 Named Tunnel 与 Access 凭据并运行预检。"}
          </p>
        </div>
        <button type="button" className="button" onClick={() => openSetupWizard(1)}>连接配置</button>
      </div>
    )}
    {status?.release_unverified && !status?.ready && (
      <div className={styles.recoveryBanner} data-tone="warn" role="alert" aria-label="释放待确认提示">
        <div className={styles.recoveryBannerBody}>
          <div className={styles.recoveryBannerTitle}>
            <strong>释放待确认，Colab 可能仍在计费</strong>
          </div>
          <p className="muted small">
            Studio 正在核对远端释放或处于隔离保护状态，确认前请勿重复创建或假定已停止计费。
          </p>
        </div>
        {onOpenCompute && (
          <button type="button" className="button secondary" onClick={() => onOpenCompute()}>
            查看清理进度
          </button>
        )}
      </div>
    )}
    {standbyInstance && !status?.ready && (
      <div className={styles.recoveryBanner} data-tone="warn" role="alert" aria-label="原生启动失败待命提示">
        <div className={styles.recoveryBannerBody}>
          <div className={styles.recoveryBannerTitle}>
            <strong>上次原生 ComfyUI 启动失败，底层 GPU 处于 10 分钟安全待命（剩余约 {Math.floor(standbyRemainingSec / 60)} 分 {standbyRemainingSec % 60} 秒）</strong>
            {standbyInstance.runtime_origin === 'external_adopted' && (
              <span className={styles.adoptedOriginBadge}>
                外部接管 · 完全管理{standbyInstance.adopted_endpoint_hint ? `（${standbyInstance.adopted_endpoint_hint}）` : ''}
              </span>
            )}
          </div>
          <p className="muted small">
            {standbyInstance.gpu_reported ? `当前待命显卡：${standbyInstance.gpu_reported} · ` : ''}
            失败原因：{standbyInstance.error || '原生 ComfyUI 启动失败'}
          </p>
          <p className="muted small">
            你可以直接调整下方存储或超时参数后点击「原地重试启动（复用原卡）」，或立即停止释放该实例。超时未操作将自动释放。
          </p>
        </div>
        <div className="actions">
          <button
            type="button"
            className="button secondary"
            disabled={stoppingStandby}
            onClick={() => void handleStopStandby(standbyInstance.instance_id)}
          >
            {stoppingStandby ? '正在停止…' : '立即停止'}
          </button>
        </div>
      </div>
    )}
    {hasActiveSession && (
      <div className={styles.nativeOverviewWrap} role="region" aria-label="当前会话概览">
        <div className={styles.nativeOverviewStrip}>
          <div className={styles.nativeOverviewCard}>
            <div className={styles.nativeOverviewHead}>
              <span className={styles.nativeOverviewLabel}>
                <Cpu size={13} strokeWidth={1.7} aria-hidden />
                当前实例
              </span>
              <span className={styles.nativeOverviewBadge} data-tone={sessionStatusTone}>
                <span
                  className={styles.liveDot}
                  data-busy={Boolean(telemetry?.busy || startupPending || restartInProgress || sessionDraining)}
                  aria-hidden
                />
                {sessionStatusLabel}
              </span>
            </div>
            <strong className={styles.nativeOverviewValue}>
              {instance?.gpu_reported || status?.gpu_reported || scheduledSession?.gpu_label || '型号待确认'}
            </strong>
            {status?.allocation_channel && (
              <span className={styles.nativeChannelBadge} data-channel={status.allocation_channel}>
                {allocationChannelLabel(status.allocation_channel)}
              </span>
            )}
            {isExternalAdopted && (
              <span className={styles.adoptedOriginBadge}>
                外部接管 · 完全管理{adoptedEndpointHint ? ` · ${adoptedEndpointHint}` : ''}
              </span>
            )}
            <span className={styles.nativeOverviewSub}>
              {effective ? '本地模型模式 · Drive API 同步' : '与 Studio 共用 GPU'}
            </span>
          </div>

          <div className={styles.nativeOverviewCard} data-emphasis="true">
            <div className={styles.nativeOverviewHead}>
              <span className={styles.nativeOverviewLabel}>
                <Clock size={13} strokeWidth={1.7} aria-hidden />
                已运行时长
              </span>
            </div>
            <strong className={styles.nativeOverviewMetric}>
              {scheduledSession && scheduledSession.elapsed_minutes != null ? (
                <>
                  {scheduledSession.elapsed_minutes.toFixed(1)}
                  <em> 分钟</em>
                </>
              ) : '—'}
            </strong>
            <span className={styles.nativeOverviewSub}>
              {scheduledSession?.started_at
                ? `开始于 ${formatInstanceTime(scheduledSession.started_at)}`
                : '会话实时计时'}
            </span>
          </div>

          <div className={styles.nativeOverviewCard} data-emphasis="true">
            <div className={styles.nativeOverviewHead}>
              <span className={styles.nativeOverviewLabel}>
                <Zap size={13} strokeWidth={1.7} aria-hidden />
                实扣 CU
              </span>
              {scheduledSession?.state === 'reconciling' && (
                <span className={styles.nativeOverviewBadge} data-tone="warn">对账中</span>
              )}
            </div>
            <strong className={styles.nativeOverviewMetric}>
              {scheduledSession ? (
                <>
                  {cuNumber(scheduledSession.actual_cu)}
                  <em> CU</em>
                </>
              ) : '—'}
            </strong>
            <span className={styles.nativeOverviewSub}>
              {scheduledSession?.estimated_cu != null
                ? `估算 ${cuNumber(scheduledSession.estimated_cu)} CU`
                : '当前会话累计实扣'}
            </span>
          </div>

          <div className={styles.nativeOverviewCard}>
            <div className={styles.nativeOverviewHead}>
              <span className={styles.nativeOverviewLabel}>
                <Timer size={13} strokeWidth={1.7} aria-hidden />
                回收与到期
              </span>
            </div>
            <dl className={styles.nativeOverviewMetaList}>
              <div>
                <dt>空闲回收</dt>
                <dd>{instance?.idle_deadline_at ? formatInstanceTime(instance.idle_deadline_at) : '—'}</dd>
              </div>
              <div>
                <dt>会话到期</dt>
                <dd>{instance?.hard_deadline_at ? formatInstanceTime(instance.hard_deadline_at) : '—'}</dd>
              </div>
            </dl>
          </div>
        </div>
        {sessionDraining && (
          <p className={styles.cuWarning} role="status">
            正在排空会话，队列与 Drive 同步空闲后释放。
          </p>
        )}
      </div>
    )}
    {recoveryPlan && recoveryInProgress && (
      <div className={styles.recoveryBanner} data-tone="warn" role="status" aria-label="自动恢复状态">
        <div className={styles.recoveryBannerBody}>
          <div className={styles.recoveryBannerTitle}>
            <Loader2 size={15} className={styles.spin} aria-hidden />
            <strong>
              {recoveryState === 'cancelling'
                ? '正在安全取消原生自动恢复（等待远端租约确认释放）'
                : recoveryState === 'dispatching'
                  ? `原生实例自动恢复中（第 ${Math.min(recoveryPlan.rounds_used + 1, recoveryPlan.max_rounds)}/${recoveryPlan.max_rounds} 轮 · 正在拉起继任实例）`
                  : `原生实例已触发自动恢复（第 ${Math.min(recoveryPlan.rounds_used + 1, recoveryPlan.max_rounds)}/${recoveryPlan.max_rounds} 轮）`}
            </strong>
          </div>
          <p className="muted small">
            触发原因：{recoveryPlan.last_trigger_reason === 'provider_runtime_missing' ? 'Colab 上游回收运行中实例' : (recoveryPlan.last_trigger_reason || '运行时异常中断')}
            {recoveryState === 'scheduled' && recoveryCountdownSec > 0 && ` · 将在 ${recoveryCountdownSec} 秒后重试分配`}
            {recoveryPlan.last_error_message && ` · ${recoveryPlan.last_error_message}`}
          </p>
        </div>
        {recoveryState !== 'cancelling' && (
          <button
            type="button"
            className="button secondary"
            disabled={cancellingRecovery}
            onClick={() => void handleCancelRecovery()}
          >
            {cancellingRecovery ? '正在取消…' : '取消自动恢复'}
          </button>
        )}
      </div>
    )}
    {recoveryPlan && !status?.ready && !recoveryInProgress && !recoveryRestoringModels && ['aborted_vps_outage', 'aborted_fatal', 'exhausted'].includes(recoveryState) && (
      <div className={styles.recoveryBannerMuted} role="status">
        <div className={styles.recoveryBannerBody}>
          <strong>
            {recoveryState === 'aborted_vps_outage'
              ? '自动恢复已放弃（VPS 长时间失联保护）'
              : recoveryState === 'exhausted'
                ? '自动恢复已停止（达到退避或轮次上限）'
                : '自动恢复已中止'}
          </strong>
          {recoveryPlan.last_error_message && <p className="muted small">{recoveryPlan.last_error_message}</p>}
        </div>
      </div>
    )}
    <div className={styles.nativeColumns}>
      <div className={styles.nativeControls}>
        {desktop && <h2>{showSessionPanel ? '当前会话' : '会话配置'}</h2>}
        {effective && !showResourceCard && <div className="status">
          <p>{status?.ready || sessionDegraded ? '当前模型存储' : '本次启动配置'} · 本地 SSD 模式（Drive API 增量同步）</p>
          {diskMetric.hasCapacity ? (
            <p>
              本地磁盘已用 {formatGiB(diskMetric.usedBytes)} / {formatGiB(diskMetric.totalBytes)}
              {diskMetric.freeBytes !== null && `（剩余 ${formatDiskFreeGiB(diskMetric.freeBytes)}）`}
            </p>
          ) : diskMetric.freeBytes !== null ? (
            <p>本地磁盘剩余 {formatDiskFreeGiB(diskMetric.freeBytes)}</p>
          ) : null}
        </div>}
        {!showResourceCard && driveSync && (
          <DriveSyncStatusCard sync={driveSync} />
        )}
        {showResourceCard && (
          <div className={styles.nativeMemoryCard} aria-label="实例资源实时占用">
            <div className={styles.nativeMemoryHead}>
              <span className={styles.nativeMemoryTitle}>
                <span className={styles.liveDot} data-busy={Boolean(telemetry?.busy)} aria-hidden />
                实例资源占用
              </span>
              <div className={styles.telemetryMeta}>
                <span className="pill" data-busy={queueRunning > 0 || queuePending > 0}>
                  {queueRunning > 0 || queuePending > 0 ? `运行 ${queueRunning} · 排队 ${queuePending}` : '队列空闲'}
                </span>
                <button
                  type="button"
                  className={styles.iconGhost}
                  aria-label="刷新显存、内存与磁盘状态"
                  title="刷新显存、内存与磁盘状态"
                  disabled={refreshingTelemetry}
                  onClick={() => void refreshMemoryNow()}
                >
                  <RefreshCw size={13} className={refreshingTelemetry ? styles.spin : undefined} aria-hidden />
                </button>
              </div>
            </div>
            <div className={styles.nativeMemoryGrid}>
              <div className={styles.nativeMemoryItem}>
                <div className={styles.telemetryTileHead}>
                  <span className={styles.telemetryLabel}><Activity size={13} strokeWidth={1.7} aria-hidden />显存 VRAM</span>
                  {vramPct !== null && (
                    <span className={styles.telemetryPct} data-tone={ratioTone(vramPct)}>{Math.round(vramPct)}%</span>
                  )}
                </div>
                <strong className={styles.nativeMemoryValue}>
                  {telemetry?.vram_used_bytes != null && telemetry?.vram_total_bytes != null
                    ? `${formatGiB(telemetry.vram_used_bytes)} / ${formatGiB(telemetry.vram_total_bytes)}`
                    : '读取中…'}
                </strong>
                {vramPct !== null && (
                  <div className={styles.meterTrack} aria-hidden="true">
                    <span className={styles.meterFill} data-tone={ratioTone(vramPct)} style={{ width: `${vramPct}%` }} />
                  </div>
                )}
                {telemetry?.vram_free_bytes != null && (
                  <span className={styles.nativeMemorySub}>剩余 {formatGiB(telemetry.vram_free_bytes)}</span>
                )}
              </div>
              <div className={styles.nativeMemoryItem}>
                <div className={styles.telemetryTileHead}>
                  <span className={styles.telemetryLabel}><MemoryStick size={13} strokeWidth={1.7} aria-hidden />系统内存 RAM</span>
                  {ramPct !== null && (
                    <span className={styles.telemetryPct} data-tone={ratioTone(ramPct)}>{Math.round(ramPct)}%</span>
                  )}
                </div>
                <strong className={styles.nativeMemoryValue}>
                  {telemetry?.ram_used_bytes != null && telemetry?.ram_total_bytes != null
                    ? `${formatGiB(telemetry.ram_used_bytes)} / ${formatGiB(telemetry.ram_total_bytes)}`
                    : '读取中…'}
                </strong>
                {ramPct !== null && (
                  <div className={styles.meterTrack} aria-hidden="true">
                    <span className={styles.meterFill} data-tone={ratioTone(ramPct)} style={{ width: `${ramPct}%` }} />
                  </div>
                )}
                {telemetry?.ram_free_bytes != null && (
                  <span className={styles.nativeMemorySub}>剩余 {formatGiB(telemetry.ram_free_bytes)}</span>
                )}
              </div>
              <div className={styles.nativeMemoryItem} data-tone={diskTone}>
                <div className={styles.telemetryTileHead}>
                  <span className={styles.telemetryLabel}>
                    <HardDrive size={13} strokeWidth={1.7} aria-hidden />
                    本地磁盘
                  </span>
                  {diskTone === 'danger' ? (
                    <span className={styles.telemetryPct} data-tone="danger">空间告急</span>
                  ) : diskTone === 'warn' ? (
                    <span className={styles.telemetryPct} data-tone="warn">空间偏低</span>
                  ) : diskMetric.usedPct !== null ? (
                    <span className={styles.telemetryPct} data-tone="normal">{Math.round(diskMetric.usedPct)}%</span>
                  ) : null}
                </div>
                <strong className={styles.nativeMemoryValue} data-tone={diskTone}>
                  {diskMetric.hasCapacity
                    ? `${formatGiB(diskMetric.usedBytes)} / ${formatGiB(diskMetric.totalBytes)}`
                    : diskMetric.freeBytes !== null
                      ? `剩余 ${formatDiskFreeGiB(diskMetric.freeBytes)}`
                      : '读取中…'}
                </strong>
                {diskMetric.usedPct !== null && (
                  <div className={styles.meterTrack} aria-hidden="true">
                    <span className={styles.meterFill} data-tone={diskTone} style={{ width: `${diskMetric.usedPct}%` }} />
                  </div>
                )}
                <span className={styles.nativeMemorySub} data-tone={diskTone !== 'normal' ? diskTone : undefined}>
                  {diskSubText}
                </span>
              </div>
            </div>
            {driveSync && (
              <DriveSyncStatusCard sync={driveSync} compact />
            )}
            {effective && (
              <p className={styles.nativeResourceFoot}>
                当前存储：本地 SSD 模式{status?.local_storage_policy
                  ? (status.local_storage_policy.auto_cleanup_enabled
                    ? `（下载前自动 LRU 清理 · 保留 ${status.local_storage_policy.min_free_gb} GiB）`
                    : '（自动清理已关闭）')
                  : ''} · 工作流、参考图与作品经 Google Drive API v3 自动同步。
              </p>
            )}
          </div>
        )}
        {showSessionPanel ? <>
          {sessionDegraded && (
            <div className={styles.recoveryBanner} data-tone="warn" role="alert" aria-label="原生连接通道异常提示">
              <div className={styles.recoveryBannerBody}>
                <div className={styles.recoveryBannerTitle}>
                  <strong>
                    {status?.tunnel_error_code === 'NATIVE_COMFY_TIMEOUT'
                      ? '原生实例仍在运行，但 ComfyUI 暂时响应超时'
                      : '原生实例仍在运行，但连接通道异常'}
                  </strong>
                </div>
                <p className="muted small">{degradedDetail}</p>
                <p className="muted small">
                  系统会保留实例并按冷却间隔自动重试连接；若不再继续使用或需立即止损，可在下方停止当前原生实例，或前往运行监控处理。
                </p>
              </div>
              <div className="actions">
                <button
                  type="button"
                  className="button secondary"
                  onClick={() => refreshStatusNow()}
                >
                  <RefreshCw size={14} aria-hidden />
                  重新检测连接
                </button>
                {onOpenCompute && (
                  <button
                    type="button"
                    className="button secondary"
                    onClick={() => onOpenCompute()}
                  >
                    前往运行监控
                  </button>
                )}
              </div>
            </div>
          )}
          <div className="actions">
            {webUiReady ? (
              <button className="button" disabled={!status?.ready || restartInProgress || entering}
                title={desktop ? '在新标签页打开' : undefined} onClick={() => void enter(desktop)}>
                {entering ? '正在连接…' : '进入原生 ComfyUI'}{desktop && <ArrowUpRight size={16} aria-hidden />}
              </button>
            ) : (
              <button className="button secondary" type="button" onClick={() => openSetupWizard(4)}>
                补充网页域名以打开官方 UI
              </button>
            )}
            <button
              type="button"
              className="button secondary"
              disabled={!status?.ready || restartInProgress || freeingMemory}
              title="卸载 ComfyUI 显存/内存中驻留的模型和节点缓存（不删除磁盘或 Drive 中的模型文件）"
              onClick={() => void handleFreeMemory()}
            >
              {freeingMemory ? <Loader2 size={15} className={styles.spin} aria-hidden /> : <Trash2 size={15} aria-hidden />}
              {freeingMemory ? '正在释放缓存…' : '释放显存与节点缓存'}
            </button>
            <button
              type="button"
              className="button secondary"
              disabled={!status?.ready || restartInProgress}
              title="查看并手动清理 Colab 本地 SSD 上的模型缓存、下载残留、ComfyUI temp 与 HuggingFace 缓存"
              onClick={() => setLocalStorageOpen(true)}
            >
              <HardDrive size={15} aria-hidden />
              管理本地磁盘
            </button>
            <button className="button secondary" disabled={!status?.can_restart || restartInProgress}
              onClick={() => restartDialog.current?.showModal()}>{restartInProgress ? '正在重启…' : '重启原生 ComfyUI'}</button>
          </div>
          {freeNotice && <p className="status" role="status">{freeNotice}</p>}
          {!webUiReady && (
            <p className="muted small">当前为「仅 API 模式」（未配置独立原生网页域名），可直接点右上角「API 设置」复制路径短码或独立端口地址供酒馆使用。</p>
          )}
          {recoveryPlan && recoveryRestoringModels && recoveryPlan.model_restore && (
            <div className={styles.recoveryRestoreBar} role="status" aria-label="后台恢复本地模型进度">
              <div className={styles.recoveryRestoreHead}>
                <span>
                  <Loader2 size={13} className={styles.spin} aria-hidden /> 后台恢复上次本地模型：已完成{' '}
                  <b>{recoveryPlan.model_restore.completed}</b> / {recoveryPlan.model_restore.total}
                  {recoveryPlan.model_restore.skipped > 0 ? `（跳过 ${recoveryPlan.model_restore.skipped}）` : ''}
                </span>
                <button
                  type="button"
                  className="button secondary"
                  disabled={cancellingRecovery}
                  onClick={() => void handleCancelRecovery()}
                >
                  停止回拉
                </button>
              </div>
              <progress
                className={styles.recoveryProgress}
                max={Math.max(1, recoveryPlan.model_restore.total)}
                value={recoveryPlan.model_restore.completed}
              />
              <p className="muted small">当前实例已就绪，可直接进入 ComfyUI 操作；模型按最近使用顺序在后台回拉。</p>
            </div>
          )}
          {recoveryPlan?.model_restore?.partial_disk_limit && (
            <p className="status" role="status">
              本地模型回拉已触及 Colab 5 GiB 空间保护线：已完成 {recoveryPlan.model_restore.completed}/{recoveryPlan.model_restore.total} 个较新模型，已跳过较早模型。
            </p>
          )}
          {recoveryWildModels.length > 0 && (
            <details className={styles.activityFold}>
              <summary>以下 {recoveryWildModels.length} 个文件上次未登记在 Studio 模型库，无法自动回拉</summary>
              <ul className={styles.activityLogList}>
                {recoveryWildModels.map(item => (
                  <li key={item} className={styles.activityLogItem}>
                    <span className={styles.activityLogText}><code>{item}</code></span>
                  </li>
                ))}
              </ul>
            </details>
          )}
          {status?.ready && <NativeModelPreparation />}
          <NativeLocalStorageDialog
            open={localStorageOpen && Boolean(status?.ready)}
            onClose={() => setLocalStorageOpen(false)}
            onCleaned={() => {
              void pollMemory(undefined, true);
              refreshStatusNow();
            }}
          />
        </> : <>
          {!migrationValidation && status?.external_adoption_enabled && (
            <div className={styles.startModeBar} role="tablist" aria-label="启动方式切换">
              <button
                type="button"
                role="tab"
                aria-selected={startMode === 'normal'}
                className={startMode === 'normal' ? 'button' : 'button secondary'}
                onClick={() => setStartMode('normal')}
              >
                启动 / 复用 GPU
              </button>
              <button
                type="button"
                role="tab"
                aria-selected={startMode === 'adopt'}
                className={startMode === 'adopt' ? 'button' : 'button secondary'}
                onClick={() => setStartMode('adopt')}
              >
                接管外部实例
              </button>
            </div>
          )}
          {startMode === 'adopt' && status?.external_adoption_enabled ? (
            <>
              <NativeExternalAdoptionPanel
                accounts={accounts}
                balances={usage?.accounts}
                initialAccountId={effectiveAccount}
                storage={storage ?? null}
                idleMinutes={idleMinutes}
                runtimeMinutes={runtimeMinutes}
                validTimeouts={Boolean(validTimeouts)}
                validStorage={Boolean(validStorage)}
                configured={Boolean(status?.configured)}
                externalConflict={externalSlotConflict}
                onAdopted={() => {
                  setStartMode('normal');
                  setPendingStart(true);
                  setAutoOpen(!desktop);
                  refreshStatusNow();
                }}
                onCancelMode={() => setStartMode('normal')}
                onOpenCompute={onOpenCompute}
                onCancelRecovery={() => void handleCancelRecovery()}
                onStopStandby={id => void handleStopStandby(id)}
                onOpenSettings={onOpenSettings}
              />
              {storage && <NativeModelSettings value={storage} onChange={value => { setStorage(value); key.current = crypto.randomUUID(); }} />}
              <div className={styles.nativeFieldPair}>
                <label className="field">空闲回收时间（分钟）
                  <input type="number" min={1} step={1} required value={idleMinutes} onChange={e => { setIdleMinutes(e.target.value); key.current = crypto.randomUUID(); }} />
                  <span className="muted small">填写正整数分钟数，无最大值限制；生成、安装和同步等活动结束后开始计时。</span>
                </label>
                <label className="field">会话上限时间（分钟）
                  <input type="number" min={1} step={1} required value={runtimeMinutes} onChange={e => { setRuntimeMinutes(e.target.value); key.current = crypto.randomUUID(); }} />
                  <span className="muted small">填写正整数分钟数，无最大值限制，从接管生效时计时；不重置 Colab 自身运行时限。</span>
                </label>
              </div>
              {status && !status.configured && <p className="status">请先完成{activeMode ? nativeConnectionLabel[activeMode] : '原生 ComfyUI'}连接配置。</p>}
            </>
          ) : (
            <>
              {!migrationValidation && (
                <div className={styles.nativeChannelBox}>
                  <span className="muted small">抢卡通道</span>
                  <Segmented<AllocationChannel>
                    ariaLabel="选择抢卡通道"
                    value={selectedChannel}
                    onChange={(nextChannel) => {
                      setAllocationChannel(nextChannel);
                      key.current = crypto.randomUUID();
                    }}
                    options={[
                      { value: 'colab_cli', label: 'Colab CLI 隧道（默认）', disabled: standbyChannel === 'colab_rest' },
                      {
                        value: 'colab_rest',
                        label: '官方 REST API',
                        disabled: standbyChannel === 'colab_cli',
                        sub: status?.rest_quota_summary
                          ? `可用 ${status.rest_quota_summary.ready_accounts}/${status.rest_quota_summary.bound_accounts}`
                          : undefined,
                        icon: <Zap size={13} strokeWidth={1.8} aria-hidden />,
                      },
                    ]}
                  />
                  {isRestChannel && (
                    <div className={styles.nativeRestPanel} aria-label="官方 REST API 通道状态与配额">
                      <div className={styles.nativeRestPanelHead}>
                        <strong>
                          官方 REST API 通道
                          {restQuotaOverview?.settings?.enabled ? ' · 自动排队抢卡已启用' : ' · 单次即时尝试'}
                        </strong>
                        <div className="actions">
                          <button
                            type="button"
                            className="button ghost small"
                            disabled={restQuotaLoading}
                            onClick={() => void refreshRestQuota()}
                          >
                            <RefreshCw size={12} className={restQuotaLoading ? styles.spin : undefined} aria-hidden />
                            刷新配额
                          </button>
                          <button
                            type="button"
                            className="button secondary small"
                            onClick={() => setRestRetryOpen((v) => !v)}
                          >
                            {restRetryOpen ? '收起 REST 抢卡配置' : 'REST 抢卡配置'}
                          </button>
                          {onOpenSettings && (
                            <button type="button" className="button ghost small" onClick={() => onOpenSettings()}>
                              去绑定账号
                            </button>
                          )}
                        </div>
                      </div>
                      <p className="muted small">
                        官方 REST API 通道<strong>锁定所选规格，不做升/降配</strong>；CLI 与 REST 显式二选一，不会自动混切。
                        {restQuotaOverview?.summary && (
                          <>
                            {' '}已绑定 {restQuotaOverview.summary.bound_accounts} 个账号（立即可用 {restQuotaOverview.summary.ready_accounts} 个）· 4h 成功 {restQuotaOverview.summary.window_4h_succeeded} / 尝试 {restQuotaOverview.summary.window_4h_attempts} · 24h 成功 {restQuotaOverview.summary.window_24h_succeeded} / 尝试 {restQuotaOverview.summary.window_24h_attempts}。
                          </>
                        )}
                      </p>
                      {restQuotaOverview && restQuotaOverview.accounts.some(a => a.colab_rest_connected) && (
                        <div className={styles.nativeRestAccountList}>
                          {restQuotaOverview.accounts.filter(a => a.colab_rest_connected).map((item) => {
                            const q = item.rest_quota;
                            const waitText = formatRestEpochWait(q?.next_ready_at, recoveryClockSec);
                            return (
                              <div key={item.account_id} className={styles.nativeRestAccountRow}>
                                <span>
                                  <strong>{item.alias}</strong>
                                  {q && (
                                    <span className="muted">
                                      {' '}· 4h 成功 {q.window_4h_succeeded}/尝试 {q.window_4h_attempts} · 24h 成功 {q.window_24h_succeeded}/尝试 {q.window_24h_attempts}
                                    </span>
                                  )}
                                </span>
                                <span className={item.rest_ready ? 'pill solid' : 'pill'}>
                                  {item.rest_ready
                                    ? '可立即发包'
                                    : `${restReasonText(item.reason_code)}${waitText ? `（约 ${waitText}）` : ''}`}
                                </span>
                              </div>
                            );
                          })}
                        </div>
                      )}
                      {restRetryOpen && (
                        <AllocationRetrySettings
                          canEdit
                          initialTab="rest"
                          hideCardChrome
                          onRestSaved={() => void refreshRestQuota()}
                        />
                      )}
                    </div>
                  )}
                </div>
              )}
              <label className="field">Google 账号<select
                value={effectiveAccount || (migrationValidation ? '' : encodeAccountSelectValue(null, accountStrategy, DEFAULT_GPU_ACCOUNT_STRATEGY))}
                onChange={e => {
                  const decoded = decodeAccountSelectValue(e.target.value, accountStrategy);
                  setAccount(decoded.accountId || '');
                  if (!decoded.accountId) setAccountStrategy(decoded.strategy);
                  key.current = crypto.randomUUID();
                }}
              >
                <AccountSelectOptions
                  accounts={(isSsh || isRestChannel ? accounts.filter(a => !a.archived) : eligibleAccounts).map(a => {
                    const sshDisabled = isSsh && !sshEligibility?.[a.account_id]?.eligible;
                    const restRow = restAccountMap.get(a.account_id);
                    const restDisabled = isRestChannel && !accountHasRestChannel(a);
                    const specReason = accountAllowsNativeSpec(a) ? undefined : accountAllocationDisabledReason(a, spec);
                    const restStatusNote = isRestChannel && !restDisabled && restRow && !restRow.rest_ready && restRow.reason_code
                      ? restReasonText(restRow.reason_code)
                      : undefined;
                    return {
                      ...a,
                      keyId: a.account_id,
                      disabled: sshDisabled || restDisabled || Boolean(specReason),
                      statusSuffix: sshDisabled
                        ? nativeAccountReason(sshEligibility?.[a.account_id]?.reason_code)
                        : restDisabled
                          ? restReasonText(restRow?.reason_code || 'ACCOUNT_COLAB_REST_NOT_CONNECTED')
                          : specReason || restStatusNote,
                    };
                  })}
                  eligibleCount={selectableAccounts.length}
                  explicitOnly={Boolean(migrationValidation)}
                  selectedAccountId={effectiveAccount || null}
                  selectedStrategy={accountStrategy}
                  defaultStrategy={DEFAULT_GPU_ACCOUNT_STRATEGY}
                  balances={usage?.accounts}
                  forceShowAutoOption={!effectiveAccount && selectableAccounts.length === 0}
                />
              </select></label>
              {isAutoAccount && showAutoStrategies && (
                <p className="muted small">
                  {ACCOUNT_STRATEGY_OPTIONS.find(item => item.value === accountStrategy)?.shortHint}
                </p>
              )}
              {autoAccountMixedDrives && (
                <p className="status" role="status">
                  提示：当前多个可用账号的 Google Drive 存储盘未统一。切换到不同账号时将同步至该账号各自的 Drive 工作区；建议在「设置 → Google 账号」将小号存储盘绑定到主号，实现工作流与插件完全互通。
                </p>
              )}
              <WorkflowGpuSelection manifest={null} accountId={effectiveAccount || null} value={spec} onChange={value => { setSpec(value); key.current = crypto.randomUUID(); }}
                rateHint={(rate, selectedSpec) => {
                  const sourceTag = formatRateSourceTag(selectedSpec);
                  return <p className="muted small">{rate == null || rate <= 0 ? '估算费率未知' : <>
                    {String(spec?.accelerator || 'GPU')} 约 {cuNumber(rate)} CU/小时{sourceTag ? `（${sourceTag}）` : ''}
                    {selectedBalance?.balance != null && !selectedBalance.error && ` · 当前余额约可运行 ${(selectedBalance.balance / rate).toFixed(1)} 小时`}
                  </>}</p>;
                }} />
              {blocked && <p className="status error" role="alert">{(isAutoAccount ? allEligibleBelowFloor : selectedBalance?.below_floor) ? currentGuard?.message : currentGuard?.daily_message}</p>}
              {storage && <NativeModelSettings value={storage} onChange={value => { setStorage(value); key.current = crypto.randomUUID(); }} />}
              <div className={styles.nativeFieldPair}>
                <label className="field">空闲回收时间（分钟）
                  <input type="number" min={1} step={1} required value={idleMinutes} onChange={e => { setIdleMinutes(e.target.value); key.current = crypto.randomUUID(); }} />
                  <span className="muted small">填写正整数分钟数，无最大值限制；生成、安装和同步等活动结束后开始计时。</span>
                </label>
                <label className="field">会话上限时间（分钟）
                  <input type="number" min={1} step={1} required value={runtimeMinutes} onChange={e => { setRuntimeMinutes(e.target.value); key.current = crypto.randomUUID(); }} />
                  <span className="muted small">填写正整数分钟数，无最大值限制，从提交启动时计时；复用 GPU 时仍受原实例截止时间限制。</span>
                </label>
              </div>
              <p className="muted small">参数在本次启动时生效。到期后停止接收新任务，等待生成和同步完成后释放 GPU。调整已有原生会话的参数需先停止旧实例。</p>
              <button className="button" disabled={!!blocked || starting || startupPending || !accountsLoaded || !accountEligible || !spec || !status?.configured || !validTimeouts || !validStorage} onClick={() => void start()}>
                {starting ? '正在提交…' : startupPending ? '正在启动…' : standbyInstance ? '原地重试启动（复用原卡）' : desktop || !webUiReady ? '启动 / 复用 GPU' : '启动 / 复用 GPU 并进入'}
              </button>
              {status && !status.configured && <p className="status">请先完成{activeMode ? nativeConnectionLabel[activeMode] : '原生 ComfyUI'}连接配置。</p>}
              {!accountEligible && (nativeSpecBlockedReason || isSsh) && <p className="status" role="status">
                {nativeSpecBlockedReason || nativeAccountReason(sshEligibility?.[effectiveAccount]?.reason_code) || '当前没有可用的 Native SSH 账号。请检查 CLI 授权、Drive 和 CU 余额。'}
              </p>}
            </>
          )}
        </>}
        <dialog className="nativeRestartDialog" ref={restartDialog} aria-labelledby="native-restart-title" aria-describedby="native-restart-description">
          <h2 id="native-restart-title">重启原生 ComfyUI</h2>
          <p id="native-restart-description">将重启当前 GPU 实例上的 ComfyUI，本地模型文件与 Drive 同步队列继续保留。页面会短暂断开，请先保存工作流。</p>
          <div className="actions">
            <button type="button" className="button secondary" autoFocus onClick={() => restartDialog.current?.close()}>取消</button>
            <button type="button" className="button" onClick={() => void restartNative()}>重启</button>
          </div>
        </dialog>
      </div>
      <section className={styles.nativeActivity} aria-label="会话活动">
        {desktop && <h2>会话活动</h2>}
        <div className={styles.activityStatusRow}>
          <p className={styles.activityStatusText} role="status">
            {(startupPending || restartInProgress) && <Loader2 size={14} className={styles.spin} aria-hidden />}
            <span>{activityStatusLabel}</span>
          </p>
          {status?.allocation_channel && (
            <span className={styles.nativeChannelBadge} data-channel={status.allocation_channel}>
              {allocationChannelLabel(status.allocation_channel)}
            </span>
          )}
          {status?.gpu_reported && (!desktop || !instance) && (
            <span className={styles.activityGpuTag} title="实测 GPU 型号">{status.gpu_reported}</span>
          )}
        </div>
        {(error || restartError || (!sessionDegraded && status?.error)) &&
          <p className="status error" role="alert">{error || restartError || status?.error}</p>}
        {allocationRetryActive && allocationRetry && (() => {
          const isRestRetry = allocationRetry.allocation_channel === 'colab_rest' || status?.allocation_channel === 'colab_rest';
          const phase = allocationRetry.phase || '';
          const retriesUsed = allocationRetry.retries_used ?? 0;
          const maxRetries = allocationRetry.max_retries ?? 20;
          const attempt = allocationRetry.attempt ?? 1;
          const restUsed = allocationRetry.total_attempts_used ?? attempt;
          const restMax = allocationRetry.max_total_attempts ?? allocationRetry.max_allocation_attempts ?? maxRetries;
          const isRetrying = retriesUsed > 0 || (isRestRetry && restUsed > 0) || phase === 'waiting' || phase === 'reconciling';
          const countdown = phase === 'waiting' && allocationRetry.next_retry_at
            ? Math.max(0, Math.ceil(allocationRetry.next_retry_at - recoveryClockSec))
            : 0;
          const activeSpec = phase === 'waiting' ? allocationRetry.next_spec : allocationRetry.current_spec;
          const activeAlias = phase === 'waiting' ? allocationRetry.next_account_alias : allocationRetry.current_account_alias;
          const targetSpecText = formatRetrySpec(activeSpec);
          const targetLabel = `${activeAlias ? `${activeAlias} · ` : ''}${targetSpecText}`;
          const isCuUnverifiedWait = phase === 'waiting'
            && allocationRetry.last_error_code === 'NATIVE_SSH_CU_UNVERIFIED'
            && (allocationRetry.cu_unverified_retries ?? 0) > 0;
          const badgeLabel = phase === 'reconciling'
            ? '核验旧租约'
            : isCuUnverifiedWait
              ? '余额核验等待'
              : phase === 'waiting'
                ? (isRestRetry ? (restUsed === 0 ? 'REST 等待首次申请' : 'REST 等待重试') : '等待重试')
                : (isRestRetry ? 'REST 自动抢卡' : '自动抢卡');
          const counterText = phase === 'reconciling'
            ? `已尝试 ${isRestRetry ? restUsed : attempt} 次 · 防双开`
            : isCuUnverifiedWait
              ? `核验 ${allocationRetry.cu_unverified_retries}/${allocationRetry.cu_unverified_max_retries ?? 10}${countdown > 0 ? ` · ${countdown}s 后` : ''}`
              : isRestRetry
                ? `尝试 ${restUsed}/${restMax}${countdown > 0 ? ` · ${countdown}s 后` : ''}`
                : phase === 'waiting'
                  ? `重试 ${retriesUsed}/${maxRetries}${countdown > 0 ? ` · ${countdown}s 后` : ''}`
                  : retriesUsed > 0
                    ? `重试 ${retriesUsed}/${maxRetries}`
                    : `第 ${attempt} 次尝试 · 上限 ${maxRetries} 次`;
          const primaryText = phase === 'reconciling'
            ? '等待旧租约安全释放后再继续申请'
            : isCuUnverifiedWait
              ? formatAllocationRetryHeadline(allocationRetry, recoveryClockSec)
              : phase === 'waiting'
                ? `${countdown > 0 ? `${countdown} 秒后尝试` : '即将尝试'} ${targetLabel}`
                : phase === 'allocating'
                  ? `正在申请 ${targetLabel}`
                  : formatAllocationRetryHeadline(allocationRetry, recoveryClockSec);
          const candidateSpecs = (allocationRetry.candidate_specs || [])
            .map(s => formatRetrySpec(s))
            .filter(Boolean);
          const showCandidates = candidateSpecs.length > 1
            || (candidateSpecs.length === 1 && candidateSpecs[0] !== targetSpecText);
          const excludedAccounts = allocationRetry.excluded_accounts
            ? Object.values(allocationRetry.excluded_accounts)
            : [];
          return (
            <div
              className={styles.activityRetryCard}
              data-tone={isRetrying ? 'warn' : 'active'}
              role="status"
              aria-label="自动排队抢卡状态"
            >
              <div className={styles.activityRetryHead}>
                <div className={styles.activityRetryMeta}>
                  <span className={styles.activityRetryBadge} data-tone={isRetrying ? 'warn' : undefined}>
                    {badgeLabel}
                  </span>
                  <span className={styles.activityRetryCounter}>{counterText}</span>
                </div>
                {status?.job_id && (
                  <button
                    type="button"
                    className={`button secondary ${styles.activityRetryStopBtn}`}
                    disabled={cancellingRetry}
                    onClick={() => void handleCancelRetry()}
                  >
                    {cancellingRetry ? '正在停止…' : '停止排队'}
                  </button>
                )}
              </div>
              <p className={styles.activityRetryTarget}>{primaryText}</p>
              {isRestRetry && (
                <p className={styles.activityRetryDetail}>通道：官方 REST API（锁定目标规格，不做升/降配）</p>
              )}
              {showCandidates && !isRestRetry && (
                <p className={styles.activityRetryDetail}>候选顺位：{candidateSpecs.join(' → ')}</p>
              )}
              {allocationRetry.last_error_message && (
                <p className={styles.activityRetryDetail}>上次：{allocationRetry.last_error_message}</p>
              )}
              {excludedAccounts.length > 0 && (
                <p className={styles.activityRetryDetail}>
                  已移出异常账号：{excludedAccounts.map(a => `${a.alias || '账号'}（${a.code || '异常'}）`).join('、')}
                </p>
              )}
            </div>
          );
        })()}
        {allocationRetry && !status?.ready && !allocationRetryActive && !startupPending && ['exhausted', 'aborted'].includes(allocationRetry.phase || '') && (
          <div className={styles.activityRetryNote} role="status">
            <strong>{allocationRetry.phase === 'exhausted' ? '自动排队抢卡已达重试上限' : '自动排队抢卡已停止'}</strong>
            {allocationRetry.stop_reason && <p className="muted small">{allocationRetry.stop_reason}</p>}
          </div>
        )}
        <NativeStageTimelines
          status={status}
          restart={restart}
          statusFetchedAtMs={statusFetchedAtMs}
          startupPending={startupPending}
          restartInProgress={restartInProgress}
          submittingRestart={submittingRestart}
          pendingRestart={pendingRestart}
          pendingStart={pendingStart}
          restartMatchesCurrent={restartMatchesCurrent}
        />
        {Boolean(status?.events.length) && (() => {
          const chronologicalEvents = [...(status?.events || [])].reverse();
          return (
            <details className={styles.activityFold} open={!hasTimeline}>
              <summary>查看原始事件日志（{chronologicalEvents.length} 条）</summary>
              <ul className={styles.activityLogList} aria-label="启动进度">
                {chronologicalEvents.map((event, i) => {
                  const isActiveLog = startupPending && i === chronologicalEvents.length - 1;
                  const clockText = formatEventClock(event.created_at);
                  return (
                    <li key={`${event.created_at || ''}-${i}`} className={styles.activityLogItem}>
                      <span className={styles.activityLogMarker} data-active={isActiveLog ? 'true' : undefined} aria-hidden="true">
                        {isActiveLog ? <Loader2 size={12} className={styles.spin} /> : '●'}
                      </span>
                      <span className={styles.activityLogText}>{event.message}</span>
                      {clockText && <span className={styles.activityLogTime}>{clockText}</span>}
                    </li>
                  );
                })}
              </ul>
            </details>
          );
        })()}
        {status?.instance_id && !(allocationRetryActive && status?.job_id) && <div className="actions">
          <button className="button secondary" onClick={() => { setAutoOpen(false); setStopConfirm(true); }}>停止当前原生实例</button>
          {stopConfirm && <>
            <p>确认停止？正在生成或同步的任务完成后才会释放。切换 GPU 前请等待旧实例停止。</p>
            <button className="button danger" onClick={async () => {
              try {
                await apiFetch(`/api/gpu/instances/${encodeURIComponent(status.instance_id!)}/stop`, { method: 'POST', headers: { 'Idempotency-Key': `native-stop:${status.instance_id}` }, body: JSON.stringify({ confirmed: true }) });
                setStopConfirm(false);
              } catch (cause) { setError(apiMessage(cause)); }
            }}>确认停止</button>
          </>}
        </div>}
        <p className="muted small">与 Studio 共用 GPU。工作流、素材、结果和节点沿用 Google Drive 持久化。空闲回收按实际任务活动计时。</p>
      </section>
    </div>
  </section>;
}
