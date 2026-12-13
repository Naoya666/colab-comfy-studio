import { Cloud, CloudOff, CloudUpload } from 'lucide-react';
import type { NativeDriveSyncStatus } from '../lib/gpu-api';
import { formatDateTime } from '../lib/ui-helpers';
import type { MetricTone } from '../lib/native-resource-metrics';
import styles from '../gpu.module.css';

export interface DriveSyncSummary {
  pendingCount: number;
  queuedCount: number;
  inProgressCount: number;
  openWrites: number;
  failedCount: number;
  completedCount: number;
  conflictCopies: number;
  lastSyncText: string;
  badgeLabel: string;
  tone: MetricTone;
  draining: boolean;
  unreachable: boolean;
  lastError: string | null;
  inputHydratePaused: boolean;
}

export function summarizeDriveSync(sync: NativeDriveSyncStatus): DriveSyncSummary {
  const queuedCount = Math.max(0, Number(sync.uploads_queued) || 0);
  const inProgressCount = Math.max(0, Number(sync.uploads_in_progress) || 0);
  const openWrites = Math.max(0, Number(sync.open_writes) || 0);
  const pendingCount = queuedCount + inProgressCount;
  const failedCount = Math.max(0, Number(sync.errored_files) || 0);
  const completedCount = Math.max(0, Number(sync.completed_count) || 0);
  const conflictCopies = Math.max(0, Number(sync.conflict_copies) || 0);
  const draining = Boolean(sync.draining);
  const lastError = typeof sync.last_error === 'string' && sync.last_error.trim() ? sync.last_error.trim() : null;
  const unreachable = sync.ok === false && lastError === 'sync_daemon_unreachable';

  const lastSyncText = typeof sync.last_sync_at === 'number' && Number.isFinite(sync.last_sync_at) && sync.last_sync_at > 0
    ? formatDateTime(sync.last_sync_at * 1000)
    : '暂无上传';

  let tone: MetricTone = 'normal';
  let badgeLabel = '已同步';
  if (unreachable) {
    tone = 'danger';
    badgeLabel = '同步进程离线';
  } else if (failedCount > 0 || sync.ok === false) {
    tone = 'danger';
    badgeLabel = '同步异常';
  } else if (draining) {
    tone = 'warn';
    badgeLabel = '停机排空中';
  } else if (pendingCount > 0) {
    tone = 'warn';
    badgeLabel = '同步中';
  } else if (openWrites > 0) {
    tone = 'warn';
    badgeLabel = '写入中';
  }

  const inputHydratePaused = sync.input_hydrate?.paused_reason === 'disk_budget';

  return {
    pendingCount,
    queuedCount,
    inProgressCount,
    openWrites,
    failedCount,
    completedCount,
    conflictCopies,
    lastSyncText,
    badgeLabel,
    tone,
    draining,
    unreachable,
    lastError,
    inputHydratePaused,
  };
}

export function DriveSyncStatusCard({
  sync,
  title = 'Drive 同步状态',
  compact = false,
}: {
  sync: NativeDriveSyncStatus;
  title?: string;
  compact?: boolean;
}) {
  const summary = summarizeDriveSync(sync);
  const Icon = summary.tone === 'danger' ? CloudOff : summary.pendingCount > 0 || summary.draining ? CloudUpload : Cloud;

  const pendingSubParts: string[] = [];
  if (summary.inProgressCount > 0) pendingSubParts.push(`上传中 ${summary.inProgressCount}`);
  if (summary.queuedCount > 0) pendingSubParts.push(`排队 ${summary.queuedCount}`);
  if (summary.openWrites > 0) pendingSubParts.push(`写入中 ${summary.openWrites}`);
  const pendingSub = pendingSubParts.length > 0 ? pendingSubParts.join(' · ') : '本地与云端已对齐';

  return (
    <div
      className={compact ? styles.driveSyncCardCompact : styles.driveSyncCard}
      data-tone={summary.tone !== 'normal' ? summary.tone : undefined}
      aria-label="Google Drive 同步状态"
    >
      <div className={styles.driveSyncHead}>
        <span className={styles.nativeMemoryTitle}>
          <Icon size={14} strokeWidth={1.7} aria-hidden />
          {title}
        </span>
        <span className={styles.telemetryPct} data-tone={summary.tone}>
          {summary.badgeLabel}
        </span>
      </div>
      <div className={styles.driveSyncMetrics}>
        <div className={styles.driveSyncMetric}>
          <span className={styles.telemetryLabel}>待同步</span>
          <strong className={styles.nativeMemoryValue} data-tone={summary.pendingCount > 0 ? 'warn' : undefined}>
            {summary.pendingCount} 个
          </strong>
          <span className={styles.nativeMemorySub}>{pendingSub}</span>
        </div>
        <div className={styles.driveSyncMetric}>
          <span className={styles.telemetryLabel}>同步失败</span>
          <strong className={styles.nativeMemoryValue} data-tone={summary.failedCount > 0 ? 'danger' : undefined}>
            {summary.failedCount} 个
          </strong>
          <span className={styles.nativeMemorySub} data-tone={summary.failedCount > 0 ? 'danger' : undefined}>
            {summary.failedCount > 0 ? '停止实例前将拦截保护' : '零失败记录'}
          </span>
        </div>
        <div className={styles.driveSyncMetric}>
          <span className={styles.telemetryLabel}>最近同步成功</span>
          <strong className={styles.nativeMemoryValue}>{summary.lastSyncText}</strong>
          <span className={styles.nativeMemorySub}>
            累计已同步 {summary.completedCount} 个
            {summary.conflictCopies > 0 ? ` · 冲突副本 ${summary.conflictCopies}` : ''}
          </span>
        </div>
      </div>
      {summary.lastError && (
        <p className={styles.driveSyncNotice} data-tone="danger" role="alert">
          最近同步异常：{summary.unreachable ? 'VM 同步守护进程暂不可达，看门狗将尝试自愈' : summary.lastError}
        </p>
      )}
      {summary.inputHydratePaused && (
        <p className={styles.driveSyncNotice} data-tone="warn">
          历史 input 素材后台补齐已触及磁盘保护阈值并自动暂停，优先保障模型与出图空间。
        </p>
      )}
    </div>
  );
}
