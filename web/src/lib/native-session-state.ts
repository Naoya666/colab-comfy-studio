import { jobStateLabel } from './job-stage-rows';

export interface NativeSessionStatusInput {
  ready?: boolean;
  instance_id?: string | null;
  state?: string | null;
  error?: string | null;
  tunnel_error?: string | null;
  tunnel_error_code?: string | null;
  transferred_out?: unknown;
  standby_instance?: unknown;
  transferring_in?: unknown;
}

export interface NativeSessionViewInput {
  status: NativeSessionStatusInput | null;
  restartInProgress: boolean;
  hasRestartRecord: boolean;
  startupPending: boolean;
  pendingStart: boolean;
  draining: boolean;
  restartPhaseLabel?: string | null;
  restartSucceededLabel?: string | null;
}

export interface NativeSessionViewState {
  sessionDegraded: boolean;
  showSessionPanel: boolean;
  sessionStatusLabel: string;
  sessionStatusTone: 'normal' | 'live' | 'warn';
  activityStatusLabel: string;
  degradedDetail: string | null;
}

const DEFAULT_DEGRADED_DETAIL = '原生实例仍在运行，但连接通道暂时不可达，系统将按冷却间隔自动重试，你也可以在下方停止当前实例。';

export function deriveNativeSessionViewState(input: NativeSessionViewInput): NativeSessionViewState {
  const {
    status,
    restartInProgress,
    hasRestartRecord,
    startupPending,
    pendingStart,
    draining,
    restartPhaseLabel,
    restartSucceededLabel,
  } = input;

  const sessionDegraded = Boolean(
    status?.instance_id
    && !status.ready
    && !restartInProgress
    && !startupPending
    && !status.standby_instance
    && !status.transferring_in
    && !status.transferred_out,
  );

  const showSessionPanel = Boolean(
    status?.ready
    || restartInProgress
    || (status?.instance_id && hasRestartRecord)
    || sessionDegraded,
  );

  const isComfyTimeout = sessionDegraded && status?.tunnel_error_code === 'NATIVE_COMFY_TIMEOUT';

  const sessionStatusLabel = draining
    ? '排空中'
    : restartInProgress
      ? '重启中'
      : status?.ready
        ? '服务就绪'
        : isComfyTimeout
          ? '响应超时'
          : sessionDegraded
            ? '通道异常'
            : startupPending
              ? '启动中'
              : jobStateLabel(status?.state || '');

  const sessionStatusTone: 'normal' | 'live' | 'warn' = draining || sessionDegraded
    ? 'warn'
    : status?.ready && !restartInProgress
      ? 'live'
      : 'normal';

  const activityStatusLabel = restartInProgress
    ? (restartPhaseLabel || '正在重启原生 ComfyUI…')
    : status?.ready && restartSucceededLabel
      ? restartSucceededLabel
      : status?.ready
        ? '服务就绪'
        : isComfyTimeout
          ? '实例运行中，ComfyUI 暂时响应超时'
          : sessionDegraded
            ? '实例运行中，连接通道异常'
            : pendingStart
              ? '启动请求已提交'
              : !status
                ? '正在读取会话状态…'
                : status.state === 'stopped'
                  ? '当前没有原生会话'
                  : `当前状态：${jobStateLabel(status.state || '')}`;

  const degradedDetail = sessionDegraded
    ? (status?.tunnel_error || status?.error || DEFAULT_DEGRADED_DETAIL)
    : null;

  return {
    sessionDegraded,
    showSessionPanel,
    sessionStatusLabel,
    sessionStatusTone,
    activityStatusLabel,
    degradedDetail,
  };
}
