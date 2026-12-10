import type { GpuInstance } from '../components/AccountDirectory';
import { formatAllocationRetryHeadline, formatRetrySpec } from './allocation-retry-copy';
import { domainBadgeLabel, formatVmElapsed, instanceIdOfCard, isCpuInstance } from './instance-display';
import type { GpuJob, GpuSettings, GpuUsage, GpuWorkflow, RecentNativeWorkflow, RecoveryPlan } from './gpu-api';
import { jobStageLabel, jobStateLabel } from './job-stage-rows';
import { isSystemJob } from './project-label';
import { cuNumber, formatDateTime, progressPercent, readableState, terminalStates } from './ui-helpers';
import { workflowTitle } from './workflow-copy';

const ACTIVE_INSTANCE_STATES = new Set([
  'requested',
  'allocating',
  'preparing',
  'ready',
  'busy',
  'retained_idle',
  'transferring',
  'releasing',
  'quarantined',
  'cleanup_pending',
  'unknown',
]);

const ANOMALY_INSTANCE_STATES = new Set(['quarantined', 'cleanup_pending', 'unknown']);

const ACTIVE_RECOVERY_STATES = new Set([
  'scheduled',
  'dispatching',
  'cancelling',
  'restoring_env',
]);

const DONE_JOB_STATES = new Set(['completed', 'succeeded']);
const FAILED_JOB_STATES = new Set(['failed', 'failed_final', 'cancelled', 'cancelled_local', 'blocked']);

export type GpuStatusTone = 'idle' | 'live' | 'retrying' | 'retained' | 'warning' | 'danger' | 'offline';

export type GpuStatusPhase =
  | 'offline'
  | 'guard_tripped'
  | 'retrying'
  | 'running'
  | 'transferring'
  | 'native_starting'
  | 'retained'
  | 'native_online'
  | 'online_idle'
  | 'idle';

export type GpuStatusActionTarget =
  | { kind: 'compute'; label: string }
  | { kind: 'job'; jobId: string; label: string }
  | { kind: 'jobs'; label: string }
  | { kind: 'native'; label: string }
  | { kind: 'train'; subTab?: 'datasets' | 'runs' | 'fizgig'; label: string }
  | { kind: 'gallery'; label: string }
  | { kind: 'models'; label: string };

export interface GpuStatusRow {
  key: string;
  label: string;
  value: string;
  tone?: 'default' | 'accent' | 'warning' | 'danger' | 'muted';
  title?: string;
}

export interface GpuOnlineInstanceItem {
  id: string;
  gpu: string;
  pool: string;
  stateText: string;
  countdown?: string;
  account?: string;
  resourceType?: 'gpu' | 'cpu';
}

export type GpuStatusTrackKind = 'instance' | 'pending_job' | 'recovery_plan';
export type GpuStatusResourceType = 'gpu' | 'cpu';

export interface GpuStatusTrack {
  id: string;
  kind: GpuStatusTrackKind;
  resourceType: GpuStatusResourceType;
  tone: GpuStatusTone;
  pulsing: boolean;
  priority: number;
  domainLabel: string;
  specShort: string;
  account?: string;
  statusText: string;
  countdownLabel?: string;
  countdownTone?: 'default' | 'accent' | 'warning' | 'danger' | 'muted';
  headline: string;
  detailBanner: string;
  detailSub?: string;
  progress: {
    percent: number | null;
    indeterminate: boolean;
    active: boolean;
  };
  rows: GpuStatusRow[];
  primaryAction: GpuStatusActionTarget;
  secondaryAction?: GpuStatusActionTarget;
  needsCountdownTick: boolean;
  sortDeadline?: number;
}

export interface GpuStatusSummary {
  phase: GpuStatusPhase;
  tone: GpuStatusTone;
  pulsing: boolean;
  pillLabel: string;
  pillTitle: string;
  mobileBadge?: string;
  panelTitle: string;
  bannerText: string;
  bannerSub?: string;
  progress: {
    percent: number | null;
    indeterminate: boolean;
    active: boolean;
  };
  rows: GpuStatusRow[];
  globalRows: GpuStatusRow[];
  tracks: GpuStatusTrack[];
  onlineInstances: GpuOnlineInstanceItem[];
  primaryAction: GpuStatusActionTarget;
  secondaryAction: GpuStatusActionTarget;
  footerNote: string;
  needsCountdownTick: boolean;
}

export interface GpuStatusInput {
  settings: GpuSettings | null;
  instances: GpuInstance[];
  jobs: GpuJob[];
  usage: GpuUsage | null;
  workflows: GpuWorkflow[];
  recoveryPlans?: RecoveryPlan[];
  nowSec?: number;
}

function toEpochSeconds(value: string | number | null | undefined): number | null {
  if (value == null || value === '') return null;
  if (typeof value === 'number') {
    if (!Number.isFinite(value)) return null;
    return value > 1e12 ? value / 1000 : value;
  }
  const numeric = Number(value);
  if (Number.isFinite(numeric) && String(value).trim() !== '') {
    return numeric > 1e12 ? numeric / 1000 : numeric;
  }
  const parsed = Date.parse(value);
  return Number.isFinite(parsed) ? parsed / 1000 : null;
}

export function shortGpuName(raw?: string | null): string {
  const text = String(raw || '').trim();
  if (!text) return 'GPU';
  const upper = text.toUpperCase();
  if (upper === 'CPU' || upper === 'NONE' || upper === 'COLAB CPU') return 'CPU';
  const match = upper.match(/\b(H100|A100|L4|T4|V100|G4|P100|K80|V5E1|V6E1)\b/);
  if (match) return match[1];
  const cleaned = text.replace(/^(NVIDIA|Tesla|Google)\s+/i, '').trim();
  if (cleaned.length <= 12) return cleaned || 'GPU';
  return cleaned.split(/\s+/)[0] || 'GPU';
}

export function formatCountdownLong(deadline: string | number | null | undefined, nowSec: number): string | null {
  const epoch = toEpochSeconds(deadline);
  if (epoch == null) return null;
  const rem = Math.max(0, Math.ceil(epoch - nowSec));
  if (rem <= 0) return '即将到期';
  const mins = Math.floor(rem / 60);
  const secs = rem % 60;
  if (mins >= 60) {
    const hours = Math.floor(mins / 60);
    const remMins = mins % 60;
    return remMins > 0 ? `${hours} 小时 ${remMins} 分` : `${hours} 小时`;
  }
  return mins > 0 ? `${mins} 分 ${secs} 秒` : `${secs} 秒`;
}

export function formatCountdownCompact(deadline: string | number | null | undefined, nowSec: number): string | null {
  const epoch = toEpochSeconds(deadline);
  if (epoch == null) return null;
  const rem = Math.max(0, Math.ceil(epoch - nowSec));
  if (rem <= 0) return '<1m';
  if (rem < 60) return `${rem}s`;
  const mins = Math.ceil(rem / 60);
  return `${mins}m`;
}

function formatVmElapsedCompact(vmAllocatedAt: number | null | undefined, nowSec: number): string | null {
  if (typeof vmAllocatedAt !== 'number' || !Number.isFinite(vmAllocatedAt) || vmAllocatedAt <= 0) return null;
  const totalSec = Math.max(0, Math.floor(nowSec - vmAllocatedAt));
  const totalMin = Math.floor(totalSec / 60);
  if (totalMin < 1) return '<1m';
  if (totalMin < 60) return `${totalMin}m`;
  const hours = Math.floor(totalMin / 60);
  const mins = totalMin % 60;
  return mins > 0 ? `${hours}h${mins}m` : `${hours}h`;
}

function isNativeJob(job: GpuJob): boolean {
  const wf = String(job.workflow_key || '').toLowerCase();
  const pid = String(job.project_id || '').toLowerCase();
  return wf === 'system/native-comfy' || wf.startsWith('system/native') || pid.startsWith('native-comfy-');
}

function isSmokeJob(job: GpuJob): boolean {
  return Boolean(
    job.workflow_smoke === true
      || job.workflow_key === 'system/cuda-smoke'
      || String(job.instance_pool || '').toLowerCase() === 'ephemeral',
  );
}

function isReverseJob(job: GpuJob): boolean {
  return job.job_kind === 'image_reverse';
}

function isCaptionJob(job: GpuJob): boolean {
  return job.job_kind === 'dataset_caption';
}

function isLoraTrainJob(job: GpuJob): boolean {
  return job.job_kind === 'lora_train' || job.lora_train === true || job.workflow_key === 'tool/lora-train';
}

function isFizgigNativeJob(job: GpuJob): boolean {
  return job.job_kind === 'fizgig_native' || job.fizgig_native === true || job.workflow_key === 'tool/fizgig-native';
}

function isTrainingInstance(instance: GpuInstance): boolean {
  return String(instance.instance_pool || '').toLowerCase() === 'training';
}

function isNativeInstance(instance: GpuInstance): boolean {
  return String(instance.instance_pool || '').toLowerCase() === 'native' || instance.native_comfy === true;
}

function isModelTransferCpuInstance(instance: GpuInstance): boolean {
  return instance.model_transfer === true || isCpuInstance(instance);
}

function isTransferringInstance(instance: GpuInstance): boolean {
  const state = String(instance.state || '').toLowerCase();
  if (state === 'transferring') return true;
  return Boolean(instance.transfer_state && !instance.transfer_state.completed_at && !instance.transfer_state.error_code);
}

function jobTimestamp(job: GpuJob): number {
  return toEpochSeconds(job.created_at) ?? toEpochSeconds(job.updated_at) ?? 0;
}

function jobGpuFullName(job: GpuJob, instancesById: Map<string, GpuInstance>): string {
  if (job.gpu_reported) return job.gpu_reported;
  const inst = job.instance_id ? instancesById.get(job.instance_id) : undefined;
  if (inst?.gpu_reported) return inst.gpu_reported;
  const spec = job.runtime_spec_requested;
  if (spec?.accelerator && spec.accelerator !== 'NONE') return spec.accelerator;
  if (inst?.runtime_spec_requested?.accelerator && inst.runtime_spec_requested.accelerator !== 'NONE') {
    return inst.runtime_spec_requested.accelerator;
  }
  return '';
}

function instanceGpuFullName(instance: GpuInstance): string {
  if (isModelTransferCpuInstance(instance)) return 'Colab CPU';
  if (instance.gpu_reported) return instance.gpu_reported;
  const req = instance.runtime_spec_requested;
  if (req?.accelerator && req.accelerator !== 'NONE') return req.accelerator;
  return 'Colab GPU';
}

function resolveWorkflowLabel(job: GpuJob | undefined, workflows: GpuWorkflow[]): string {
  if (!job) return '';
  if (isNativeJob(job)) return '原生 ComfyUI';
  if (job.workflow_key === 'system/cuda-smoke') return 'GPU 可行性冒烟检查';
  if (isReverseJob(job)) {
    const modelLabel = job.reverse_request?.model_label || '图片反推';
    return `图片反推 · ${modelLabel}`;
  }
  if (isCaptionJob(job)) {
    return `批量打标 · ${job.caption_request?.dataset_name || job.caption_request?.engine_label || '数据集'}`;
  }
  if (isLoraTrainJob(job)) {
    return `轻炼丹 · ${job.train_summary?.run_name || 'LoRA 训练'}`;
  }
  if (isFizgigNativeJob(job)) {
    return `原生 Fizgig · ${job.train_summary?.run_name || '交互工作台'}`;
  }
  if (job.prep) return '环境 / 模型预热';
  const key = job.workflow_key || '';
  if (!key) return '';
  const match = workflows.find((w) => w.workflow_key === key && String(w.workflow_version) === String(job.workflow_version))
    || workflows.find((w) => w.workflow_key === key && w.active)
    || workflows.find((w) => w.workflow_key === key);
  const title = workflowTitle(match || { workflow_key: key });
  return job.workflow_version != null && !title.includes(`v${job.workflow_version}`)
    ? `${title} v${job.workflow_version}`
    : title;
}

function workflowKeyDisplayName(key?: string | null): string {
  const raw = String(key || '').trim();
  if (!raw) return '';
  const withoutPrefix = raw.replace(/^(?:comfy|warmup):/, '');
  const base = withoutPrefix.split('/').pop() || withoutPrefix;
  return base.replace(/\.api\.json$/i, '').replace(/\.json$/i, '').trim() || base;
}

export function formatRecentNativeWorkflowRow(recent?: RecentNativeWorkflow | null): GpuStatusRow | null {
  if (!recent) return null;
  const origin = String(recent.origin || '').trim().toLowerCase();
  const title = String(recent.workflow_title || '').trim() || workflowKeyDisplayName(recent.workflow_key);
  const apiKeyName = String(recent.api_key_name || '').trim();
  const originLabel = origin === 'create'
    ? '快捷创作'
    : origin === 'external'
      ? 'Relay'
      : origin === 'canvas'
        ? '原生画布'
        : '';

  let value = '';
  if (title) {
    value = originLabel ? `${title} · ${originLabel}` : title;
  } else if (origin === 'external') {
    value = apiKeyName ? `${apiKeyName} · Relay` : '外部工作流 · Relay';
  } else if (origin === 'canvas') {
    value = '未命名工作流 · 原生画布';
  } else if (origin === 'create') {
    value = '快捷创作';
  } else {
    return null;
  }

  const recordedSec = toEpochSeconds(recent.recorded_at);
  const timeText = recordedSec != null ? formatDateTime(recordedSec * 1000) : '';
  const titleParts = [
    title || (origin === 'external' ? (apiKeyName || '外部工作流') : '未命名工作流'),
    origin === 'external' && apiKeyName && title ? `Relay (${apiKeyName})` : originLabel,
    timeText && timeText !== '未知时间' ? timeText : '',
  ].filter(Boolean);

  return {
    key: 'workflow',
    label: '最近工作流',
    value,
    title: titleParts.join(' · ') || value,
  };
}

function jobDomainLabel(job: GpuJob): string {
  if (isNativeJob(job)) return '原生 ComfyUI';
  if (isLoraTrainJob(job)) return '轻炼丹';
  if (isFizgigNativeJob(job)) return '原生 Fizgig';
  if (isCaptionJob(job)) return '批量打标';
  if (job.workflow_key === 'system/cuda-smoke') return 'CUDA 冒烟';
  if (job.workflow_smoke === true) return '工作流冒烟';
  if (isReverseJob(job)) return '图片反推';
  if (job.prep) return '环境预热';
  if (String(job.instance_pool || '').toLowerCase() === 'training') return '炼丹池';
  if (String(job.instance_pool || '').toLowerCase() === 'ephemeral') return '冒烟域';
  return '创作池';
}

function recoveryPoolLabel(pool?: string | null): string {
  if (pool === 'native') return '原生 ComfyUI';
  if (pool === 'training') return '炼丹池';
  if (pool === 'creation') return '创作池';
  return pool || 'GPU 实例';
}

function recoveryStateLabel(state?: string | null): string {
  return ({
    scheduled: '等待重试',
    dispatching: '拉起继任中',
    cancelling: '取消中',
    restoring_env: '恢复本地模型',
  } as Record<string, string>)[String(state || '')] || '自动恢复中';
}

function recoverySpecShort(spec?: Record<string, unknown> | null): string {
  if (!spec) return 'GPU';
  const formatted = formatRetrySpec(spec);
  return shortGpuName(formatted);
}

interface BatchSnapshot {
  isBatch: boolean;
  total: number;
  active: number;
  done: number;
  failed: number;
  jobs: GpuJob[];
  leadJob: GpuJob;
}

function buildBatchSnapshot(leadJob: GpuJob, allJobs: GpuJob[]): BatchSnapshot {
  const grouped = leadJob.batch_id
    ? allJobs.filter((item) => item.batch_id === leadJob.batch_id && !isSystemJob(item) && !item.prep)
    : [leadJob];
  const list = grouped.length >= 2 ? grouped : [leadJob];
  let active = 0;
  let done = 0;
  let failed = 0;
  for (const item of list) {
    const state = String(item.state || 'queued').toLowerCase();
    if (!terminalStates.has(state)) active += 1;
    else if (DONE_JOB_STATES.has(state)) done += 1;
    else if (FAILED_JOB_STATES.has(state)) failed += 1;
  }
  return {
    isBatch: list.length >= 2,
    total: list.length,
    active,
    done,
    failed,
    jobs: list,
    leadJob,
  };
}

function formatColabGpuRow(colabInstances: GpuInstance[], usage: GpuUsage | null, nowSec: number, offline: boolean): GpuStatusRow {
  if (offline) {
    return { key: 'gpu', label: '运行环境', value: '离线演示（0 消耗）', tone: 'muted' };
  }
  if (colabInstances.length === 0) {
    const activeRuntimes = Number(usage?.active_runtimes ?? 0);
    if (activeRuntimes > 0) {
      return { key: 'gpu', label: 'Colab 显卡', value: `${activeRuntimes} 台运行中`, tone: 'accent' };
    }
    return { key: 'gpu', label: 'Colab 显卡', value: '已释放（0 消耗）', tone: 'muted' };
  }
  const gpuInstances = colabInstances.filter((i) => !isModelTransferCpuInstance(i));
  const cpuInstances = colabInstances.filter(isModelTransferCpuInstance);

  if (gpuInstances.length === 0 && cpuInstances.length === 1) {
    const inst = cpuInstances[0];
    const state = String(inst.state || '').toLowerCase();
    const compact = formatCountdownCompact(inst.idle_deadline_at || inst.retained_until, nowSec);
    if (state === 'retained_idle') {
      return {
        key: 'gpu',
        label: 'Colab 实例',
        value: `1 台 CPU 保留中${compact ? `（剩 ${compact}）` : ''}`,
        tone: 'warning',
        title: `${domainBadgeLabel(inst)} · CPU`,
      };
    }
    if (state === 'releasing') {
      return { key: 'gpu', label: 'Colab 实例', value: '正在释放（CPU）', tone: 'muted' };
    }
    return {
      key: 'gpu',
      label: 'Colab 实例',
      value: `1 台 CPU 运行中（${inst.model_transfer ? '模型库下载' : '一次性'}）`,
      tone: 'accent',
    };
  }

  if (gpuInstances.length > 0 && cpuInstances.length > 0) {
    return {
      key: 'gpu',
      label: 'Colab 实例',
      value: `${gpuInstances.length} 台 GPU · ${cpuInstances.length} 台 CPU`,
      tone: 'accent',
    };
  }

  if (colabInstances.length === 1) {
    const inst = colabInstances[0];
    const state = String(inst.state || '').toLowerCase();
    const gpuShort = shortGpuName(instanceGpuFullName(inst));
    const pool = domainBadgeLabel(inst);
    if (state === 'retained_idle') {
      const compact = formatCountdownCompact(inst.idle_deadline_at || inst.retained_until, nowSec);
      return {
        key: 'gpu',
        label: 'Colab 显卡',
        value: `1 台保留中（${gpuShort}${compact ? ` · 剩 ${compact}` : ''}）`,
        tone: 'warning',
        title: `${instanceGpuFullName(inst)} · ${pool}`,
      };
    }
    if (state === 'releasing') {
      return {
        key: 'gpu',
        label: 'Colab 显卡',
        value: `正在释放（${gpuShort}）`,
        tone: 'muted',
      };
    }
    if (isTransferringInstance(inst)) {
      return {
        key: 'gpu',
        label: 'Colab 显卡',
        value: `1 台域转移中（${gpuShort}）`,
        tone: 'accent',
      };
    }
    return {
      key: 'gpu',
      label: 'Colab 显卡',
      value: `1 台运行中（${gpuShort} · ${pool}）`,
      tone: 'accent',
      title: `${instanceGpuFullName(inst)} · ${pool}`,
    };
  }
  const retainedCount = colabInstances.filter((i) => String(i.state || '').toLowerCase() === 'retained_idle').length;
  const activeCount = colabInstances.length - retainedCount;
  const unitLabel = gpuInstances.length === 0 ? '台 CPU ' : '';
  const detail = retainedCount > 0 && activeCount > 0
    ? `${colabInstances.length} ${unitLabel || '台'}在线（${activeCount} 运行 / ${retainedCount} 保留）`
    : retainedCount === colabInstances.length
      ? `${retainedCount} ${unitLabel || '台'}保留中`
      : `${colabInstances.length} ${unitLabel || '台'}运行中`;
  return {
    key: 'gpu',
    label: gpuInstances.length === 0 ? 'Colab 实例' : 'Colab 显卡',
    value: detail,
    tone: retainedCount === colabInstances.length ? 'warning' : 'accent',
  };
}

function formatRecentBatchRow(snapshot: BatchSnapshot | null, isActive: boolean): GpuStatusRow | null {
  if (!snapshot) return null;
  const label = isActive
    ? (snapshot.isBatch ? '当前批次' : '当前任务')
    : (snapshot.isBatch ? '最近一批' : '最近任务');
  if (snapshot.isBatch) {
    if (snapshot.active > 0) {
      return {
        key: 'batch',
        label,
        value: `进行中 ${snapshot.done}/${snapshot.total}${snapshot.failed > 0 ? `（失败 ${snapshot.failed}）` : ''}`,
        tone: 'accent',
      };
    }
    if (snapshot.failed === 0) {
      return {
        key: 'batch',
        label,
        value: `已完成 ${snapshot.done}/${snapshot.total}`,
        tone: 'default',
      };
    }
    if (snapshot.done === 0) {
      return {
        key: 'batch',
        label,
        value: `失败 ${snapshot.failed}/${snapshot.total}`,
        tone: 'danger',
      };
    }
    return {
      key: 'batch',
      label,
      value: `完成 ${snapshot.done}/${snapshot.total} · 失败 ${snapshot.failed}`,
      tone: 'warning',
    };
  }
  const job = snapshot.leadJob;
  const state = String(job.state || '').toLowerCase();
  const stageText = job.stage ? jobStageLabel(job.stage) : jobStateLabel(job.state);
  if (!terminalStates.has(state)) {
    const pct = progressPercent(job.progress);
    return {
      key: 'batch',
      label,
      value: pct != null && pct > 0 ? `${stageText} · ${pct}%` : stageText,
      tone: 'accent',
    };
  }
  const timeText = job.created_at ? formatDateTime(job.created_at) : '';
  return {
    key: 'batch',
    label,
    value: `${jobStateLabel(job.state)}${timeText && timeText !== '未知时间' ? ` · ${timeText}` : ''}`,
    tone: FAILED_JOB_STATES.has(state) ? 'danger' : 'default',
  };
}

function formatCuRow(usage: GpuUsage | null, offline: boolean): GpuStatusRow | null {
  if (offline || !usage) return null;
  const today = usage.today_actual_cu != null ? `${cuNumber(usage.today_actual_cu)} CU` : null;
  const balance = usage.ccu?.total_balance != null ? `余 ${cuNumber(usage.ccu.total_balance)} CU` : null;
  const guardStatus = usage.guard?.status || 'ok';
  const guardTag = guardStatus === 'hard_balance_floor'
    ? ' · 余额熔断'
    : guardStatus === 'soft_daily_limit'
      ? ' · 达日限'
      : '';
  const parts = [today, balance].filter(Boolean);
  if (parts.length === 0 && !guardTag) return null;
  return {
    key: 'cu',
    label: '今日算力',
    value: `${parts.join(' · ') || '已开启守卫'}${guardTag}`,
    tone: guardStatus === 'hard_balance_floor'
      ? 'danger'
      : guardStatus === 'soft_daily_limit'
        ? 'warning'
        : 'default',
  };
}

function buildOnlineInstanceItems(colabInstances: GpuInstance[], nowSec: number): GpuOnlineInstanceItem[] {
  if (colabInstances.length < 2) return [];
  return colabInstances.map((inst) => {
    const deadline = inst.idle_deadline_at || inst.retained_until;
    const countdown = deadline
      ? (formatCountdownCompact(deadline, nowSec) || undefined)
      : undefined;
    const isCpu = isModelTransferCpuInstance(inst);
    return {
      id: instanceIdOfCard(inst) || `${inst.gpu_reported || 'gpu'}-${inst.instance_pool || 'pool'}`,
      gpu: isCpu ? 'CPU' : shortGpuName(instanceGpuFullName(inst)),
      pool: domainBadgeLabel(inst),
      stateText: readableState(inst.state),
      countdown,
      account: inst.account_alias_snapshot || undefined,
      resourceType: isCpu ? 'cpu' : 'gpu',
    };
  });
}

function retentionProgressPercent(inst: GpuInstance, nowSec: number): number | null {
  const deadline = toEpochSeconds(inst.idle_deadline_at || inst.retained_until);
  const retainMins = inst.retain_idle_minutes;
  if (deadline == null || !retainMins || retainMins <= 0) return null;
  const totalSec = retainMins * 60;
  const rem = Math.max(0, deadline - nowSec);
  return Math.max(0, Math.min(100, Math.round((rem / totalSec) * 100)));
}

function deadlineUrgencyTone(deadline: string | number | null | undefined, nowSec: number, isRetained: boolean): 'default' | 'warning' | 'danger' {
  const epoch = toEpochSeconds(deadline);
  if (epoch == null) return isRetained ? 'warning' : 'default';
  const rem = epoch - nowSec;
  if (rem <= 60) return 'danger';
  if (isRetained || rem <= 300) return 'warning';
  return 'default';
}

function buildInstanceTimingRows(inst: GpuInstance, nowSec: number): GpuStatusRow[] {
  const rows: GpuStatusRow[] = [];
  const idleDeadline = inst.idle_deadline_at || inst.retained_until;
  const idleLong = formatCountdownLong(idleDeadline, nowSec);
  if (idleLong) {
    const isRetained = String(inst.state || '').toLowerCase() === 'retained_idle';
    rows.push({
      key: 'idle_deadline',
      label: isRetained ? '保留回收' : '空闲回收',
      value: idleLong === '即将到期' ? idleLong : `${idleLong}后`,
      tone: deadlineUrgencyTone(idleDeadline, nowSec, isRetained),
    });
  }
  const hardEpoch = toEpochSeconds(inst.hard_deadline_at);
  const idleEpoch = toEpochSeconds(idleDeadline);
  if (hardEpoch != null && (idleEpoch == null || Math.abs(hardEpoch - idleEpoch) > 120)) {
    const hardLong = formatCountdownLong(hardEpoch, nowSec);
    if (hardLong) {
      rows.push({
        key: 'hard_deadline',
        label: '最长租期',
        value: hardLong === '即将到期' ? hardLong : `剩 ${hardLong}`,
        tone: hardEpoch - nowSec <= 300 ? 'warning' : 'muted',
      });
    }
  }
  if (typeof inst.vm_allocated_at === 'number' && Number.isFinite(inst.vm_allocated_at) && inst.vm_allocated_at > 0) {
    rows.push({
      key: 'vm_elapsed',
      label: '物理卡已运行',
      value: formatVmElapsed(inst.vm_allocated_at, nowSec),
      tone: 'muted',
    });
  }
  return rows;
}

function buildRetryTrack(
  job: GpuJob,
  sortedJobs: GpuJob[],
  workflows: GpuWorkflow[],
  nowSec: number,
): GpuStatusTrack {
  const retry = job.allocation_retry!;
  const isNative = isNativeJob(job);
  const used = retry.retries_used ?? 0;
  const max = retry.max_retries ?? 20;
  const targetSpecRaw = retry.phase === 'waiting'
    ? (retry.next_spec || retry.current_spec)
    : (retry.current_spec || retry.next_spec);
  const targetSpecFull = formatRetrySpec(targetSpecRaw);
  const specShort = shortGpuName(targetSpecFull);
  const account = retry.phase === 'waiting'
    ? (retry.next_account_alias || retry.current_account_alias || job.account_alias_snapshot || undefined)
    : (retry.current_account_alias || retry.next_account_alias || job.account_alias_snapshot || undefined);

  const statusText = retry.phase === 'reconciling'
    ? '核验旧租约'
    : used > 0
      ? `抢卡 ${used}/${max}`
      : '申请中';

  let countdownLabel: string | undefined;
  let progressPercentValue: number | null = null;
  let indeterminate = true;
  if (retry.phase === 'waiting' && retry.next_retry_at) {
    const rem = Math.max(0, Math.ceil(retry.next_retry_at - nowSec));
    countdownLabel = rem > 0 ? `重试 ${rem}s` : '即将重试';
    if (retry.interval_seconds && retry.interval_seconds > 0) {
      const elapsedRatio = 1 - Math.min(1, Math.max(0, retry.next_retry_at - nowSec) / retry.interval_seconds);
      progressPercentValue = Math.round(elapsedRatio * 100);
      indeterminate = false;
    }
  }

  const wfLabel = resolveWorkflowLabel(job, workflows);
  const batch = !isNative && !isSystemJob(job) && !job.prep ? buildBatchSnapshot(job, sortedJobs) : null;
  const detailBanner = formatAllocationRetryHeadline(retry, nowSec) || `正在自动排队抢 ${specShort} 显卡…`;
  const headline = isNative
    ? (retry.phase === 'waiting' ? `原生 ComfyUI 排队申请 ${targetSpecFull}` : `正在为原生 ComfyUI 申请 ${targetSpecFull}`)
    : `${wfLabel || jobDomainLabel(job)}${batch?.isBatch ? `（共 ${batch.total} 个）` : ''}`;

  const rows: GpuStatusRow[] = [
    {
      key: 'spec',
      label: '目标规格',
      value: account ? `${targetSpecFull} · ${account}` : targetSpecFull,
      tone: 'accent',
    },
    {
      key: 'retry_count',
      label: '抢卡进度',
      value: retry.phase === 'reconciling'
        ? `核验旧租约中（已尝试 ${retry.attempt ?? 1} 次）`
        : `第 ${used}/${max} 次重试`,
      tone: 'accent',
    },
  ];
  if (wfLabel && !isNative) {
    rows.push({ key: 'workflow', label: '目标工作流', value: wfLabel, title: wfLabel });
  }
  if (batch?.isBatch) {
    rows.push({ key: 'batch', label: '批次进度', value: `等待分配 ${batch.done}/${batch.total}` });
  }

  return {
    id: `retry:${(!isSystemJob(job) && !job.prep && job.batch_id) ? job.batch_id : job.id}`,
    kind: 'pending_job',
    resourceType: 'gpu',
    tone: 'retrying',
    pulsing: true,
    priority: 10,
    domainLabel: jobDomainLabel(job),
    specShort,
    account,
    statusText,
    countdownLabel,
    countdownTone: 'accent',
    headline,
    detailBanner,
    detailSub: retry.last_error_message ? `上次反馈：${retry.last_error_message}` : undefined,
    progress: {
      percent: progressPercentValue,
      indeterminate,
      active: true,
    },
    rows,
    primaryAction: isNative
      ? { kind: 'native', label: '查看原生状态' }
      : { kind: 'job', jobId: job.id, label: '查看抢卡日志' },
    secondaryAction: isNative
      ? { kind: 'job', jobId: job.id, label: '查看抢卡日志' }
      : { kind: 'compute', label: '运行监控' },
    needsCountdownTick: retry.phase === 'waiting' && Boolean(retry.next_retry_at),
    sortDeadline: retry.next_retry_at ?? undefined,
  };
}

function buildRecoveryPlanTrack(plan: RecoveryPlan, nowSec: number): GpuStatusTrack {
  const displayRound = plan.state === 'restoring_env'
    ? Math.max(1, plan.rounds_used)
    : Math.min(plan.rounds_used + 1, plan.max_rounds);
  const specFull = plan.requested_spec ? formatRetrySpec(plan.requested_spec) : '原规格';
  const specShort = recoverySpecShort(plan.requested_spec);
  const poolText = recoveryPoolLabel(plan.pool);
  const stateText = recoveryStateLabel(plan.state);
  const account = plan.account_alias_snapshot || undefined;

  let countdownLabel: string | undefined;
  if (plan.state === 'scheduled' && plan.next_retry_at) {
    const rem = Math.max(0, Math.ceil(plan.next_retry_at - nowSec));
    countdownLabel = rem > 0 ? `重试 ${rem}s` : '即将重试';
  } else if (plan.state === 'restoring_env' && plan.model_restore) {
    countdownLabel = `${plan.model_restore.completed}/${plan.model_restore.total}`;
  }

  let progressPercentValue: number | null = null;
  let indeterminate = true;
  if (plan.state === 'restoring_env' && plan.model_restore && plan.model_restore.total > 0) {
    progressPercentValue = Math.min(100, Math.round((plan.model_restore.completed / plan.model_restore.total) * 100));
    indeterminate = false;
  }

  const headline = plan.state === 'restoring_env' && plan.model_restore
    ? `后台恢复本地模型 ${plan.model_restore.completed}/${plan.model_restore.total}`
    : `${poolText} 被回收后自动接替（第 ${displayRound}/${plan.max_rounds} 轮）`;

  const detailBanner = plan.state === 'scheduled' && countdownLabel
    ? `自动恢复 · ${poolText}（第 ${displayRound}/${plan.max_rounds} 轮），${countdownLabel}尝试重新分配 ${specFull}。`
    : `自动恢复 · ${poolText}（第 ${displayRound}/${plan.max_rounds} 轮）：${stateText}（${specFull}）。`;

  const rows: GpuStatusRow[] = [
    {
      key: 'recovery_spec',
      label: '恢复目标',
      value: `${poolText} · ${specFull}${account ? ` · ${account}` : ''}`,
      tone: 'accent',
    },
    {
      key: 'recovery_round',
      label: '恢复轮次',
      value: `第 ${displayRound}/${plan.max_rounds} 轮 · ${stateText}`,
      tone: 'accent',
    },
  ];
  if (plan.model_restore && plan.state === 'restoring_env') {
    rows.push({
      key: 'model_restore',
      label: '模型恢复',
      value: `${plan.model_restore.completed}/${plan.model_restore.total}${plan.model_restore.skipped > 0 ? `（跳过 ${plan.model_restore.skipped}）` : ''}`,
    });
  }
  if (plan.orig_idle_deadline_at) {
    const origRemain = formatCountdownLong(plan.orig_idle_deadline_at, nowSec);
    if (origRemain) {
      rows.push({
        key: 'orig_deadline',
        label: '原保留剩余',
        value: origRemain,
        tone: 'muted',
      });
    }
  }

  return {
    id: `recovery:${plan.plan_id}`,
    kind: 'recovery_plan',
    resourceType: 'gpu',
    tone: 'retrying',
    pulsing: true,
    priority: 15,
    domainLabel: `自动恢复 · ${poolText}`,
    specShort,
    account,
    statusText: `${stateText} ${displayRound}/${plan.max_rounds}`,
    countdownLabel,
    countdownTone: 'accent',
    headline,
    detailBanner,
    detailSub: plan.last_error_message ? `上次反馈：${plan.last_error_message}` : undefined,
    progress: {
      percent: progressPercentValue,
      indeterminate,
      active: true,
    },
    rows,
    primaryAction: plan.pool === 'native'
      ? { kind: 'native', label: '查看原生状态' }
      : { kind: 'compute', label: '查看恢复计划' },
    secondaryAction: plan.active_job_id
      ? { kind: 'job', jobId: plan.active_job_id, label: '查看任务日志' }
      : (plan.pool === 'native' ? { kind: 'compute', label: '运行监控' } : { kind: 'jobs', label: '查看任务记录' }),
    needsCountdownTick: (plan.state === 'scheduled' && Boolean(plan.next_retry_at)) || Boolean(plan.orig_idle_deadline_at),
    sortDeadline: toEpochSeconds(plan.next_retry_at) ?? undefined,
  };
}

function buildPendingJobTrack(
  job: GpuJob,
  sortedJobs: GpuJob[],
  workflows: GpuWorkflow[],
  instancesById: Map<string, GpuInstance>,
  nowSec: number,
): GpuStatusTrack {
  if (job.allocation_retry?.active) {
    return buildRetryTrack(job, sortedJobs, workflows, nowSec);
  }
  const isNative = isNativeJob(job);
  const stageText = job.stage ? jobStageLabel(job.stage) : jobStateLabel(job.state);
  const wfLabel = resolveWorkflowLabel(job, workflows);
  const gpuFull = jobGpuFullName(job, instancesById);
  const specShort = gpuFull ? shortGpuName(gpuFull) : 'GPU';
  const pct = progressPercent(job.progress);
  const batch = !isNative && !isSystemJob(job) && !job.prep ? buildBatchSnapshot(job, sortedJobs) : null;
  const finishedCount = batch ? batch.done + batch.failed : 0;
  const currentIndex = batch ? Math.min(batch.total, finishedCount + 1) : 1;

  let barPercent: number | null = pct != null && pct > 0 ? pct : null;
  let barIndeterminate = pct == null || pct <= 0;
  if (batch?.isBatch) {
    const combined = ((finishedCount + (typeof job.progress === 'number' ? Math.max(0, Math.min(1, job.progress)) : 0)) / batch.total) * 100;
    if (combined > 0) {
      barPercent = Math.min(100, Math.round(combined));
      barIndeterminate = false;
    } else {
      barPercent = null;
      barIndeterminate = true;
    }
  }

  const statusText = batch?.isBatch
    ? `${stageText} ${batch.done}/${batch.total}`
    : pct != null && pct > 0
      ? `${stageText} ${pct}%`
      : stageText;

  const headline = isNative
    ? `正在启动原生 ComfyUI：${stageText}`
    : `${wfLabel || jobDomainLabel(job)}${batch?.isBatch ? `（第 ${currentIndex}/${batch.total} 个）` : ''}`;

  const detailBanner = isNative
    ? `原生 ComfyUI 正在启动：${stageText}${gpuFull ? `（${gpuFull}）` : ''}${pct != null && pct > 0 ? ` · ${pct}%` : ''}`
    : `正在【${stageText}】${wfLabel ? ` · ${wfLabel}` : ''}${batch?.isBatch ? `（第 ${currentIndex}/${batch.total} 个）` : ''}${pct != null && pct > 0 ? ` · ${pct}%` : ''}`;

  const rows: GpuStatusRow[] = [];
  if (gpuFull) {
    rows.push({
      key: 'spec',
      label: '目标显卡',
      value: job.account_alias_snapshot ? `${gpuFull} · ${job.account_alias_snapshot}` : gpuFull,
      tone: 'accent',
    });
  }
  if (batch) {
    const batchRow = formatRecentBatchRow(batch, true);
    if (batchRow) rows.push(batchRow);
  }
  if (wfLabel && !isNative) {
    rows.push({ key: 'workflow', label: '当前工作流', value: wfLabel, title: wfLabel });
  }

  return {
    id: `job:${batch?.isBatch && job.batch_id ? job.batch_id : job.id}`,
    kind: 'pending_job',
    resourceType: 'gpu',
    tone: 'live',
    pulsing: true,
    priority: isNative ? 30 : 20,
    domainLabel: jobDomainLabel(job),
    specShort,
    account: job.account_alias_snapshot || undefined,
    statusText,
    headline,
    detailBanner,
    detailSub: job.account_alias_snapshot ? `执行账号：${job.account_alias_snapshot}` : undefined,
    progress: {
      percent: barPercent,
      indeterminate: barIndeterminate,
      active: true,
    },
    rows,
    primaryAction: isNative
      ? { kind: 'native', label: '打开原生 ComfyUI' }
      : { kind: 'job', jobId: job.id, label: '查看任务日志' },
    secondaryAction: isNative
      ? { kind: 'job', jobId: job.id, label: '查看启动日志' }
      : { kind: 'compute', label: '运行监控' },
    needsCountdownTick: false,
  };
}

function buildInstanceTrack(
  inst: GpuInstance,
  boundJob: GpuJob | undefined,
  restoringPlan: RecoveryPlan | undefined,
  sortedJobs: GpuJob[],
  workflows: GpuWorkflow[],
  instancesById: Map<string, GpuInstance>,
  nowSec: number,
  recentNativeWorkflowRow: GpuStatusRow | null,
): GpuStatusTrack {
  const id = instanceIdOfCard(inst) || `${inst.gpu_reported || 'gpu'}-${inst.instance_pool || 'pool'}`;
  const state = String(inst.state || '').toLowerCase();
  const isCpu = isModelTransferCpuInstance(inst);
  const isNative = isNativeInstance(inst);
  const isTransferring = isTransferringInstance(inst);
  const gpuFull = instanceGpuFullName(inst);
  const specShort = isCpu ? 'CPU' : shortGpuName(gpuFull);
  const account = inst.account_alias_snapshot || boundJob?.account_alias_snapshot || undefined;
  const idleDeadline = inst.idle_deadline_at || inst.retained_until;
  const idleCompact = formatCountdownCompact(idleDeadline, nowSec);
  const idleLong = formatCountdownLong(idleDeadline, nowSec);
  const vmCompact = formatVmElapsedCompact(inst.vm_allocated_at, nowSec);
  const hasIdleDeadline = Boolean(idleDeadline);
  const hasTimedClock = hasIdleDeadline || Boolean(inst.hard_deadline_at) || Boolean(inst.vm_allocated_at);
  const timingRows = buildInstanceTimingRows(inst, nowSec);

  const countdownLabel = idleCompact
    ? `回收 ${idleCompact}`
    : vmCompact
      ? `已运行 ${vmCompact}`
      : undefined;
  const countdownTone = idleCompact
    ? deadlineUrgencyTone(idleDeadline, nowSec, state === 'retained_idle')
    : 'muted';

  // 0. Quarantined / cleanup_pending / unknown instances (may still burn CU!)
  if (ANOMALY_INSTANCE_STATES.has(state)) {
    const isQuarantined = state === 'quarantined';
    const isCleanupPending = state === 'cleanup_pending';
    const resourceType: GpuStatusResourceType = isCpu ? 'cpu' : 'gpu';
    const displaySpec = isCpu ? 'Colab CPU' : gpuFull;
    const statusText = isQuarantined ? '隔离待处理' : isCleanupPending ? '清理挂起' : '状态未知';
    const detailBanner = isQuarantined
      ? `${displaySpec} 已进入隔离状态，物理运行时可能仍在消耗 Colab CU，请前往运行监控检查并手动释放或重新授权。`
      : isCleanupPending
        ? `${displaySpec} 正在等待清理确认，释放完成前仍可能消耗 Colab CU。`
        : `${displaySpec} 远程状态暂未确认，请前往运行监控核对是否仍在计费。`;
    return {
      id: `inst:${id}`,
      kind: 'instance',
      resourceType,
      tone: isQuarantined ? 'danger' : 'warning',
      pulsing: isCleanupPending,
      priority: isQuarantined ? 8 : 22,
      domainLabel: domainBadgeLabel(inst),
      specShort: isCpu ? 'CPU' : specShort,
      account,
      statusText,
      countdownLabel,
      countdownTone: isQuarantined ? 'danger' : 'warning',
      headline: `${displaySpec} · ${statusText}`,
      detailBanner,
      progress: { percent: null, indeterminate: isCleanupPending, active: isCleanupPending },
      rows: [
        { key: 'env', label: '运行环境', value: account ? `${displaySpec} · ${account}` : displaySpec, tone: isQuarantined ? 'danger' : 'warning' },
        ...timingRows,
      ],
      primaryAction: { kind: 'compute', label: '前往运行监控处理' },
      secondaryAction: { kind: 'jobs', label: '查看任务记录' },
      needsCountdownTick: hasTimedClock,
      sortDeadline: toEpochSeconds(idleDeadline) ?? undefined,
    };
  }

  // 1. CPU model-transfer instance
  if (isCpu) {
    const filename = inst.current_model_filename || undefined;
    const isBusy = state === 'busy' || state === 'allocating' || state === 'requested' || state === 'preparing';
    const isRetained = state === 'retained_idle';
    const isReleasing = state === 'releasing';
    const statusText = isReleasing
      ? '释放中'
      : isRetained
        ? '保留待机'
        : state === 'allocating' || state === 'requested'
          ? '申请 CPU 中'
          : filename
            ? '下载中'
            : readableState(inst.state);
    const headline = isReleasing
      ? '正在释放 CPU 运行时'
      : isRetained
        ? (idleLong ? `CPU 下载实例保留中 · 约 ${idleLong} 后释放` : 'CPU 下载实例保留待机，可直接复用下载')
        : filename
          ? `正在下载：${filename}`
          : 'Colab CPU 模型传输实例运行中';
    const detailBanner = isReleasing
      ? '正在释放 Colab CPU 模型下载运行时。'
      : isRetained
        ? `模型库 CPU 实例正在保留待机${idleLong ? `（约 ${idleLong} 后自动释放）` : ''}，期间不占用 GPU 显卡。`
        : filename
          ? `模型库 CPU 实例正在云端下载【${filename}】，不占用 GPU 显卡。`
          : '模型库 CPU 实例运行中，用于高速拉取模型到云端存储。';

    const rows: GpuStatusRow[] = [
      {
        key: 'env',
        label: '运行环境',
        value: account ? `Colab CPU · ${account}` : 'Colab CPU',
        tone: isRetained ? 'warning' : 'accent',
      },
    ];
    if (filename) {
      rows.push({ key: 'model_file', label: '当前文件', value: filename, title: filename });
    }
    rows.push(...timingRows);

    const retainedPct = isRetained ? retentionProgressPercent(inst, nowSec) : null;
    const cpuIndeterminate = !isRetained && (isBusy || isReleasing);
    return {
      id: `inst:${id}`,
      kind: 'instance',
      resourceType: 'cpu',
      tone: isRetained ? 'retained' : 'live',
      pulsing: isBusy || isReleasing,
      priority: isBusy ? 40 : 80,
      domainLabel: inst.model_transfer ? '模型库下载' : '一次性 CPU',
      specShort: 'CPU',
      account,
      statusText,
      countdownLabel,
      countdownTone,
      headline,
      detailBanner,
      progress: isRetained
        ? { percent: retainedPct, indeterminate: false, active: retainedPct !== null }
        : { percent: null, indeterminate: cpuIndeterminate, active: cpuIndeterminate },
      rows,
      primaryAction: inst.model_transfer
        ? { kind: 'models', label: '查看模型库' }
        : { kind: 'compute', label: '运行监控' },
      secondaryAction: inst.model_transfer
        ? { kind: 'compute', label: '运行监控' }
        : undefined,
      needsCountdownTick: hasTimedClock,
      sortDeadline: toEpochSeconds(idleDeadline) ?? undefined,
    };
  }

  // 2. Domain transferring GPU instance
  if (isTransferring) {
    const toPool = inst.transfer_state?.to_pool;
    const toLabel = toPool === 'native' ? '原生 ComfyUI' : toPool === 'creation' ? '创作池' : '目标工作域';
    const detailBanner = `${gpuFull} 正在执行域转移（切往${toLabel}），期间保持物理 GPU 在线。`;
    const rows: GpuStatusRow[] = [
      { key: 'env', label: '运行环境', value: account ? `${gpuFull} · ${account}` : gpuFull, tone: 'accent' },
      { key: 'transfer', label: '目标工作域', value: toLabel, tone: 'accent' },
      ...timingRows,
    ];
    return {
      id: `inst:${id}`,
      kind: 'instance',
      resourceType: 'gpu',
      tone: 'live',
      pulsing: true,
      priority: 25,
      domainLabel: domainBadgeLabel(inst),
      specShort,
      account,
      statusText: `切往${toLabel}`,
      countdownLabel,
      countdownTone,
      headline: `域转移中 → ${toLabel}`,
      detailBanner,
      progress: { percent: null, indeterminate: true, active: true },
      rows,
      primaryAction: toPool === 'native'
        ? { kind: 'native', label: '打开原生 ComfyUI' }
        : { kind: 'compute', label: '查看转移进度' },
      secondaryAction: toPool === 'native'
        ? { kind: 'compute', label: '运行监控' }
        : { kind: 'jobs', label: '查看任务记录' },
      needsCountdownTick: hasIdleDeadline,
      sortDeadline: toEpochSeconds(idleDeadline) ?? undefined,
    };
  }

  // 3. Instance bound to an active job (with or without allocation retry)
  if (boundJob) {
    if (boundJob.allocation_retry?.active) {
      const retryTrack = buildRetryTrack(boundJob, sortedJobs, workflows, nowSec);
      return { ...retryTrack, id: `inst:${id}` };
    }
    if (isNative || isNativeJob(boundJob)) {
      const stageText = boundJob.stage ? jobStageLabel(boundJob.stage) : jobStateLabel(boundJob.state);
      const pct = progressPercent(boundJob.progress);
      const detailBanner = `原生 ComfyUI 正在启动：${stageText}（${gpuFull}）${pct != null && pct > 0 ? ` · ${pct}%` : ''}`;
      const rows: GpuStatusRow[] = [
        { key: 'env', label: '运行环境', value: account ? `${gpuFull} · ${account}` : gpuFull, tone: 'accent' },
        { key: 'native_stage', label: '原生状态', value: stageText, tone: 'accent' },
        ...timingRows,
      ];
      return {
        id: `inst:${id}`,
        kind: 'instance',
        resourceType: 'gpu',
        tone: 'live',
        pulsing: true,
        priority: 30,
        domainLabel: '原生 ComfyUI',
        specShort,
        account,
        statusText: pct != null && pct > 0 ? `启动 ${pct}%` : `启动中 · ${stageText}`,
        countdownLabel,
        countdownTone,
        headline: `原生启动：${stageText}`,
        detailBanner,
        progress: {
          percent: pct != null && pct > 0 ? pct : null,
          indeterminate: pct == null || pct <= 0,
          active: true,
        },
        rows,
        primaryAction: { kind: 'native', label: '打开原生 ComfyUI' },
        secondaryAction: { kind: 'job', jobId: boundJob.id, label: '查看启动日志' },
        needsCountdownTick: hasIdleDeadline,
        sortDeadline: toEpochSeconds(idleDeadline) ?? undefined,
      };
    }

    const isCreationLike = !isSystemJob(boundJob) && !boundJob.prep;
    const batch = isCreationLike ? buildBatchSnapshot(boundJob, sortedJobs) : null;
    const stageText = boundJob.stage ? jobStageLabel(boundJob.stage) : jobStateLabel(boundJob.state);
    const wfLabel = resolveWorkflowLabel(boundJob, workflows);
    const pct = progressPercent(boundJob.progress);
    const finishedCount = batch ? batch.done + batch.failed : 0;
    const currentIndex = batch ? Math.min(batch.total, finishedCount + 1) : 1;

    let barPercent: number | null = pct != null && pct > 0 ? pct : null;
    let barIndeterminate = pct == null || pct <= 0;
    if (batch?.isBatch) {
      const combined = ((finishedCount + (typeof boundJob.progress === 'number' ? Math.max(0, Math.min(1, boundJob.progress)) : 0)) / batch.total) * 100;
      if (combined > 0) {
        barPercent = Math.min(100, Math.round(combined));
        barIndeterminate = false;
      } else {
        barPercent = null;
        barIndeterminate = true;
      }
    }

    const statusText = batch?.isBatch
      ? `${stageText} ${batch.done}/${batch.total}`
      : pct != null && pct > 0
        ? `${stageText} ${pct}%`
        : stageText;
    const domainLabel = isSmokeJob(boundJob) || isReverseJob(boundJob)
      ? jobDomainLabel(boundJob)
      : domainBadgeLabel(inst);
    const headline = `${wfLabel || domainLabel}${batch?.isBatch ? `（第 ${currentIndex}/${batch.total} 个）` : ''}`;
    const detailBanner = `已分配 ${jobGpuFullName(boundJob, instancesById) || gpuFull}，正在【${stageText}】${batch?.isBatch ? `（第 ${currentIndex}/${batch.total} 个）` : ''}${pct != null && pct > 0 ? ` · ${pct}%` : ''}`;

    const rows: GpuStatusRow[] = [
      { key: 'env', label: '运行环境', value: account ? `${gpuFull} · ${account}` : gpuFull, tone: 'accent' },
    ];
    if (batch) {
      const batchRow = formatRecentBatchRow(batch, true);
      if (batchRow) rows.push(batchRow);
    }
    if (wfLabel) {
      rows.push({ key: 'workflow', label: '当前工作流', value: wfLabel, title: wfLabel });
    }
    rows.push(...timingRows);

    return {
      id: `inst:${id}`,
      kind: 'instance',
      resourceType: 'gpu',
      tone: 'live',
      pulsing: true,
      priority: 20,
      domainLabel,
      specShort,
      account,
      statusText,
      countdownLabel,
      countdownTone,
      headline,
      detailBanner,
      detailSub: account ? `执行账号：${account}` : undefined,
      progress: {
        percent: barPercent,
        indeterminate: barIndeterminate,
        active: true,
      },
      rows,
      primaryAction: isTrainingInstance(inst) || isLoraTrainJob(boundJob) || isFizgigNativeJob(boundJob)
        ? { kind: 'train', subTab: isFizgigNativeJob(boundJob) ? 'fizgig' : 'runs', label: isFizgigNativeJob(boundJob) ? '打开原生 Fizgig' : '查看炼丹进度' }
        : { kind: 'job', jobId: boundJob.id, label: '查看任务日志' },
      secondaryAction: { kind: 'compute', label: '运行监控' },
      needsCountdownTick: hasIdleDeadline,
      sortDeadline: toEpochSeconds(idleDeadline) ?? undefined,
    };
  }

  // 4b. Training pool instance (retained_idle / ready / busy / releasing without bound job)
  if (isTrainingInstance(inst) && !boundJob) {
    const isRetained = state === 'retained_idle';
    const isReleasing = state === 'releasing';
    const isNativeWebui = inst.active_mode === 'native_webui';
    const domainLabel = isNativeWebui ? '原生 Fizgig' : '炼丹池';
    const statusText = isReleasing
      ? '释放中'
      : isRetained
        ? '热保留待命'
        : isNativeWebui
          ? (inst.training_active ? '原生训练中' : '工作台在线')
          : readableState(inst.state);
    const headline = isReleasing
      ? `正在释放炼丹实例（${gpuFull}）`
      : isRetained
        ? `热保留待命${idleLong ? ` · 剩 ${idleLong}` : ''} · 可 5 秒热切原生 Fizgig`
        : isNativeWebui
          ? `原生 Fizgig 在线${idleLong ? ` · 空闲回收剩 ${idleLong}` : ''}`
          : `炼丹实例 ${statusText}`;
    const detailBanner = isRetained
      ? `炼丹池 ${gpuFull} 正在热保留待命${idleLong ? `（约 ${idleLong} 后释放）` : ''}，可 5 秒热切原生 Fizgig 或 0 等待复用续训。`
      : `炼丹池 ${gpuFull}（${domainLabel}）${statusText}，期间持续消耗 Colab CU。`;
    const rows: GpuStatusRow[] = [
      { key: 'env', label: '运行环境', value: account ? `${gpuFull} · ${account}` : gpuFull, tone: isRetained ? 'warning' : 'accent' },
      ...timingRows,
    ];
    const retPct = isRetained ? retentionProgressPercent(inst, nowSec) : null;
    return {
      id: `inst:${id}`,
      kind: 'instance',
      resourceType: 'gpu',
      tone: isRetained ? 'retained' : 'live',
      pulsing: isReleasing || Boolean(inst.training_active),
      priority: isRetained ? 60 : 35,
      domainLabel,
      specShort,
      account,
      statusText,
      countdownLabel,
      countdownTone,
      headline,
      detailBanner,
      progress: isRetained
        ? { percent: retPct, indeterminate: false, active: retPct !== null }
        : { percent: null, indeterminate: isReleasing || Boolean(inst.training_active), active: isReleasing || Boolean(inst.training_active) },
      rows,
      primaryAction: { kind: 'train', subTab: isNativeWebui || isRetained ? 'fizgig' : 'runs', label: isNativeWebui ? '打开原生 Fizgig' : '打开炼丹工作台' },
      secondaryAction: { kind: 'compute', label: '实例续期' },
      needsCountdownTick: hasTimedClock,
      sortDeadline: toEpochSeconds(idleDeadline) ?? undefined,
    };
  }

  // 4. Native ComfyUI starting without bound job
  if (isNative && ['requested', 'allocating', 'preparing'].includes(state)) {
    const stateText = readableState(inst.state);
    const detailBanner = `原生 ComfyUI 正在启动：${stateText}（${gpuFull}）`;
    const rows: GpuStatusRow[] = [
      { key: 'env', label: '运行环境', value: account ? `${gpuFull} · ${account}` : gpuFull, tone: 'accent' },
      { key: 'native_stage', label: '原生状态', value: stateText, tone: 'accent' },
      ...timingRows,
    ];
    return {
      id: `inst:${id}`,
      kind: 'instance',
      resourceType: 'gpu',
      tone: 'live',
      pulsing: true,
      priority: 30,
      domainLabel: '原生 ComfyUI',
      specShort,
      account,
      statusText: `启动中 · ${stateText}`,
      countdownLabel,
      countdownTone,
      headline: `原生启动：${stateText}`,
      detailBanner,
      progress: { percent: null, indeterminate: true, active: true },
      rows,
      primaryAction: { kind: 'native', label: '打开原生 ComfyUI' },
      secondaryAction: { kind: 'compute', label: '运行监控' },
      needsCountdownTick: hasIdleDeadline,
      sortDeadline: toEpochSeconds(idleDeadline) ?? undefined,
    };
  }

  // 5. Native ComfyUI online (ready / busy / retained_idle)
  if (isNative && ['ready', 'busy', 'retained_idle'].includes(state)) {
    const mr = restoringPlan?.model_restore;
    const restoreSummary = mr
      ? `后台恢复本地模型 ${mr.completed}/${mr.total}`
      : undefined;
    const restorePct = mr && mr.total > 0 ? Math.min(100, Math.round((mr.completed / mr.total) * 100)) : null;
    const isFailedStandby = Boolean(inst.native_bootstrap_failed && state === 'retained_idle');
    const detailBanner = isFailedStandby
      ? `原生 ComfyUI 启动失败，${gpuFull} 正在干净待命${idleLong ? `（约 ${idleLong} 后释放）` : ''}，可前往原生页重试或转域复用。`
      : `原生 ComfyUI（${gpuFull}）运行中，期间持续消耗 Colab CU${idleLong ? `（空闲到期剩 ${idleLong}）` : ''}。`;

    const rows: GpuStatusRow[] = [
      { key: 'env', label: '运行环境', value: account ? `${gpuFull} · ${account}` : gpuFull, tone: isFailedStandby ? 'warning' : 'accent' },
      ...timingRows,
    ];
    if (recentNativeWorkflowRow) {
      rows.push(recentNativeWorkflowRow);
    }
    if (restoreSummary) {
      rows.push({ key: 'model_restore', label: '模型恢复', value: restoreSummary, tone: 'accent' });
    }

    const retPct = retentionProgressPercent(inst, nowSec);
    const barPercent = restoreSummary ? restorePct : retPct;
    const barIndeterminate = Boolean(restoreSummary && restorePct === null);

    return {
      id: `inst:${id}`,
      kind: 'instance',
      resourceType: 'gpu',
      tone: isFailedStandby ? 'warning' : 'live',
      pulsing: Boolean(restoreSummary),
      priority: 50,
      domainLabel: '原生 ComfyUI',
      specShort,
      account,
      statusText: isFailedStandby ? '待命重试' : restoreSummary ? '恢复模型中' : '在线',
      countdownLabel,
      countdownTone,
      headline: restoreSummary
        ? restoreSummary
        : isFailedStandby
          ? '原生启动失败 · GPU 待命中'
          : `原生运行中${idleLong ? ` · 空闲到期剩 ${idleLong}` : ' · 持续计费'}`,
      detailBanner,
      detailSub: isFailedStandby && inst.native_bootstrap_error ? inst.native_bootstrap_error : undefined,
      progress: {
        percent: barPercent,
        indeterminate: barIndeterminate,
        active: barPercent !== null || barIndeterminate,
      },
      rows,
      primaryAction: { kind: 'native', label: '打开原生 ComfyUI' },
      secondaryAction: { kind: 'compute', label: '运行监控' },
      needsCountdownTick: hasTimedClock,
      sortDeadline: toEpochSeconds(idleDeadline) ?? undefined,
    };
  }

  // 6. Retained idle GPU instance
  if (state === 'retained_idle') {
    const mr = restoringPlan?.model_restore;
    const restoreSummary = mr ? `后台恢复本地模型 ${mr.completed}/${mr.total}` : undefined;
    const restorePct = mr && mr.total > 0 ? Math.min(100, Math.round((mr.completed / mr.total) * 100)) : null;
    const detailBanner = restoreSummary
      ? `${gpuFull} 正在自动恢复环境（${restoreSummary}），恢复期间仍消耗 Colab CU。`
      : `${gpuFull} 正在热保留待机${idleLong ? `（约 ${idleLong} 后自动释放）` : ''}，期间仍会消耗 Colab CU，可直接复用出图。`;
    const runtime = inst.creation_runtime as { workflow_key?: string; workflow_version?: string | number } | null | undefined;
    const rows: GpuStatusRow[] = [
      { key: 'env', label: '运行环境', value: account ? `${gpuFull} · ${account}` : gpuFull, tone: restoreSummary ? 'accent' : 'warning' },
      ...timingRows,
    ];
    if (restoreSummary) {
      rows.push({ key: 'model_restore', label: '模型恢复', value: restoreSummary, tone: 'accent' });
    }
    if (runtime?.workflow_key) {
      const wfText = `${runtime.workflow_key}${runtime.workflow_version != null ? ` v${runtime.workflow_version}` : ''}`;
      rows.push({ key: 'resident_wf', label: '常驻工作流', value: wfText, title: wfText });
    }
    const retPct = retentionProgressPercent(inst, nowSec);
    const barPercent = restoreSummary ? restorePct : retPct;
    const barIndeterminate = Boolean(restoreSummary && restorePct === null);
    return {
      id: `inst:${id}`,
      kind: 'instance',
      resourceType: 'gpu',
      tone: restoreSummary ? 'retrying' : 'retained',
      pulsing: Boolean(restoreSummary),
      priority: restoreSummary ? 35 : 60,
      domainLabel: domainBadgeLabel(inst),
      specShort,
      account,
      statusText: restoreSummary ? '恢复模型中' : '保留待机',
      countdownLabel,
      countdownTone: countdownTone === 'danger' ? 'danger' : 'warning',
      headline: restoreSummary || (idleLong ? `热保留待机 · 约 ${idleLong} 后释放` : '热保留待机 · 可直接复用'),
      detailBanner,
      progress: {
        percent: barPercent,
        indeterminate: barIndeterminate,
        active: barPercent !== null || barIndeterminate,
      },
      rows,
      primaryAction: { kind: 'compute', label: '管理算力与释放' },
      secondaryAction: { kind: 'jobs', label: '查看任务记录' },
      needsCountdownTick: hasTimedClock,
      sortDeadline: toEpochSeconds(idleDeadline) ?? undefined,
    };
  }

  // 7. Releasing GPU instance
  if (state === 'releasing') {
    const detailBanner = `正在释放 ${gpuFull} 运行时，释放完成后将停止消耗 Colab CU。`;
    return {
      id: `inst:${id}`,
      kind: 'instance',
      resourceType: 'gpu',
      tone: 'live',
      pulsing: true,
      priority: 70,
      domainLabel: domainBadgeLabel(inst),
      specShort,
      account,
      statusText: '释放中',
      countdownLabel,
      countdownTone: 'muted',
      headline: `正在释放 ${gpuFull}`,
      detailBanner,
      progress: { percent: null, indeterminate: true, active: true },
      rows: [
        { key: 'env', label: '运行环境', value: account ? `${gpuFull} · ${account}` : gpuFull, tone: 'muted' },
        ...timingRows,
      ],
      primaryAction: { kind: 'compute', label: '查看算力状态' },
      secondaryAction: { kind: 'jobs', label: '查看任务记录' },
      needsCountdownTick: hasTimedClock,
      sortDeadline: toEpochSeconds(idleDeadline) ?? undefined,
    };
  }

  // 8. Generic online GPU instance (ready / busy / allocating / requested / preparing)
  const mr = restoringPlan?.model_restore;
  const restoreSummary = mr ? `后台恢复本地模型 ${mr.completed}/${mr.total}` : undefined;
  const restorePct = mr && mr.total > 0 ? Math.min(100, Math.round((mr.completed / mr.total) * 100)) : null;
  const stateText = restoreSummary ? '恢复模型中' : readableState(inst.state);
  const busyLike = Boolean(restoreSummary) || ['requested', 'allocating', 'preparing', 'busy'].includes(state);
  const detailBanner = restoreSummary
    ? `${gpuFull} 正在自动恢复环境（${restoreSummary}），期间会按 Colab 规则计费。`
    : `${gpuFull} 当前处于【${stateText}】状态，期间会按 Colab 规则计费。`;
  const genericRows: GpuStatusRow[] = [
    { key: 'env', label: '运行环境', value: account ? `${gpuFull} · ${account}` : gpuFull, tone: 'accent' },
    ...timingRows,
  ];
  if (restoreSummary) {
    genericRows.push({ key: 'model_restore', label: '模型恢复', value: restoreSummary, tone: 'accent' });
  }
  const barPercent = restoreSummary ? restorePct : null;
  const barIndeterminate = restoreSummary ? restorePct === null : busyLike;
  return {
    id: `inst:${id}`,
    kind: 'instance',
    resourceType: 'gpu',
    tone: restoreSummary ? 'retrying' : 'live',
    pulsing: busyLike,
    priority: busyLike ? 35 : 70,
    domainLabel: domainBadgeLabel(inst),
    specShort,
    account,
    statusText: stateText,
    countdownLabel,
    countdownTone,
    headline: restoreSummary || `${gpuFull} · ${stateText}`,
    detailBanner,
    progress: { percent: barPercent, indeterminate: barIndeterminate, active: barPercent !== null || barIndeterminate },
    rows: genericRows,
    primaryAction: { kind: 'compute', label: '运行监控' },
    secondaryAction: { kind: 'jobs', label: '查看任务记录' },
    needsCountdownTick: hasTimedClock,
    sortDeadline: toEpochSeconds(idleDeadline) ?? undefined,
  };
}

function buildRuntimeTracks(
  colabInstances: GpuInstance[],
  activeJobs: GpuJob[],
  sortedJobs: GpuJob[],
  activeRecoveryPlans: RecoveryPlan[],
  workflows: GpuWorkflow[],
  instancesById: Map<string, GpuInstance>,
  nowSec: number,
  offline: boolean,
  recentNativeWorkflowRow: GpuStatusRow | null,
): GpuStatusTrack[] {
  if (offline) return [];

  const tracks: GpuStatusTrack[] = [];
  const consumedJobIds = new Set<string>();
  const consumedBatchIds = new Set<string>();
  const consumedRecoveryIds = new Set<string>();
  const runningStates = new Set(['running', 'uploading', 'loading', 'preparing', 'allocating']);

  // Index active recovery plans that are restoring models on a live, non-anomaly successor instance
  const colabInstancesById = new Map<string, GpuInstance>();
  for (const inst of colabInstances) {
    const id = instanceIdOfCard(inst);
    if (id) colabInstancesById.set(id, inst);
  }
  const restoringPlanByInstanceId = new Map<string, RecoveryPlan>();
  for (const plan of activeRecoveryPlans) {
    const successor = plan.successor_instance_id ? colabInstancesById.get(plan.successor_instance_id) : undefined;
    const succState = String(successor?.state || '').toLowerCase();
    if (
      plan.state === 'restoring_env'
      && plan.successor_instance_id
      && successor
      && !ANOMALY_INSTANCE_STATES.has(succState)
      && succState !== 'releasing'
      && !isModelTransferCpuInstance(successor)
    ) {
      restoringPlanByInstanceId.set(plan.successor_instance_id, plan);
    }
  }

  // 1. Build tracks for every active Colab instance (GPU + CPU equally)
  for (const inst of colabInstances) {
    const instId = instanceIdOfCard(inst);
    const instState = String(inst.state || '').toLowerCase();
    const canAcceptUnboundNative = isNativeInstance(inst)
      && !ANOMALY_INSTANCE_STATES.has(instState)
      && instState !== 'releasing';
    const matchingJobs = activeJobs.filter((job) => {
      if (job.provider === 'mock') return false;
      if (consumedJobIds.has(job.id)) return false;
      if (instId && job.instance_id === instId) return true;
      if (inst.current_job_id && job.id === inst.current_job_id) return true;
      if (canAcceptUnboundNative && isNativeJob(job) && !job.instance_id && !job.allocation_retry?.active) return true;
      return false;
    });
    const boundJob = matchingJobs.find((j) => j.allocation_retry?.active)
      || matchingJobs.find((j) => runningStates.has(String(j.state || '').toLowerCase()))
      || matchingJobs[0];

    if (boundJob) {
      consumedJobIds.add(boundJob.id);
      if (boundJob.batch_id) consumedBatchIds.add(boundJob.batch_id);
      for (const sibling of matchingJobs) {
        consumedJobIds.add(sibling.id);
        if (sibling.batch_id) consumedBatchIds.add(sibling.batch_id);
      }
    }

    // Only consume restoringPlan if this instance branch will actually display it (no boundJob & not transferring)
    const candidatePlan = instId ? restoringPlanByInstanceId.get(instId) : undefined;
    const canDisplayRestore = Boolean(
      candidatePlan
      && !boundJob
      && !(instState === 'transferring' || Boolean(inst.transfer_state)),
    );
    const restoringPlan = canDisplayRestore ? candidatePlan : undefined;
    if (restoringPlan) {
      consumedRecoveryIds.add(restoringPlan.plan_id);
      if (restoringPlan.active_job_id) consumedJobIds.add(restoringPlan.active_job_id);
    }
    tracks.push(buildInstanceTrack(inst, boundJob, restoringPlan, sortedJobs, workflows, instancesById, nowSec, recentNativeWorkflowRow));
  }

  // 2. Build tracks for active auto-recovery plans that don't have a live successor yet
  for (const plan of activeRecoveryPlans) {
    if (consumedRecoveryIds.has(plan.plan_id)) continue;
    consumedRecoveryIds.add(plan.plan_id);
    if (plan.active_job_id) consumedJobIds.add(plan.active_job_id);
    tracks.push(buildRecoveryPlanTrack(plan, nowSec));
  }

  // 3. Build tracks for unbound active jobs (retrying / waiting / queued without an instance yet)
  const remainingJobs = activeJobs.filter((job) => {
    if (job.provider === 'mock') return false;
    if (consumedJobIds.has(job.id)) return false;
    if (job.batch_id && consumedBatchIds.has(job.batch_id) && !job.allocation_retry?.active) return false;
    return true;
  });

  // Group remaining jobs by batch_id (for non-system non-prep) or individual job id
  const seenGroupKeys = new Set<string>();
  const orderedRemaining = [
    ...remainingJobs.filter((j) => j.allocation_retry?.active),
    ...remainingJobs.filter((j) => !j.allocation_retry?.active && runningStates.has(String(j.state || '').toLowerCase())),
    ...remainingJobs.filter((j) => !j.allocation_retry?.active && !runningStates.has(String(j.state || '').toLowerCase())),
  ];

  for (const job of orderedRemaining) {
    const groupKey = (!isSystemJob(job) && !job.prep && job.batch_id)
      ? `batch:${job.batch_id}`
      : isNativeJob(job)
        ? 'native-pending'
        : `job:${job.id}`;
    if (seenGroupKeys.has(groupKey)) continue;
    seenGroupKeys.add(groupKey);
    tracks.push(buildPendingJobTrack(job, sortedJobs, workflows, instancesById, nowSec));
  }

  tracks.sort((a, b) => {
    if (a.priority !== b.priority) return a.priority - b.priority;
    const ad = a.sortDeadline ?? Number.POSITIVE_INFINITY;
    const bd = b.sortDeadline ?? Number.POSITIVE_INFINITY;
    if (ad !== bd) return ad - bd;
    return a.id.localeCompare(b.id);
  });

  return tracks;
}

function decorateMultiTrackPill(basePill: string, tracks: GpuStatusTrack[], gpuCount: number, cpuCount: number): string {
  if (tracks.length <= 1) return basePill;
  const extra = tracks.length - 1;
  if (basePill.startsWith('排队抢 ')) {
    return `${basePill.replace(/^排队抢 /, '抢 ')} · +${extra}`;
  }
  if (basePill.startsWith('自动恢复 ')) {
    return `${basePill.replace(/^自动恢复 /, '恢复 ')} · +${extra}`;
  }
  if (gpuCount > 0 && cpuCount > 0 && !basePill.includes('CPU') && !basePill.includes('+')) {
    return `${basePill} · +${extra}`;
  }
  if (basePill.includes('台 GPU') || basePill.includes('台在线') || basePill.includes('+')) {
    return basePill;
  }
  return `${basePill} · +${extra}`;
}

function buildMultiTrackTooltip(tracks: GpuStatusTrack[], fallback: string): string {
  if (tracks.length < 2) return fallback;
  return tracks
    .map((t) => `${t.domainLabel} (${t.specShort})：${t.statusText}${t.countdownLabel ? ` · ${t.countdownLabel}` : ''}`)
    .join('\n');
}

export function buildGpuStatusSummary(input: GpuStatusInput): GpuStatusSummary {
  const { settings, instances, jobs, usage, workflows, recoveryPlans = [] } = input;
  const nowSec = input.nowSec ?? Math.floor(Date.now() / 1000);
  const offline = settings?.offline_mode === true;
  const footerNote = '状态自动同步，切换页面不影响后台任务运行。';

  const instancesById = new Map<string, GpuInstance>();
  for (const inst of instances) {
    const id = instanceIdOfCard(inst);
    if (id) instancesById.set(id, inst);
  }

  const colabInstances = instances.filter(
    (inst) => inst.provider === 'colab'
      && !inst.runtime_deleted
      && ACTIVE_INSTANCE_STATES.has(String(inst.state || '').toLowerCase()),
  );
  const gpuInstances = colabInstances.filter((inst) => !isModelTransferCpuInstance(inst));
  const cpuInstances = colabInstances.filter(isModelTransferCpuInstance);
  const onlineInstances = buildOnlineInstanceItems(colabInstances, nowSec);

  const activeRecoveryPlans = !offline
    ? recoveryPlans.filter((plan) => ACTIVE_RECOVERY_STATES.has(String(plan.state || '').toLowerCase()))
    : [];

  const sortedJobs = [...jobs].sort((a, b) => jobTimestamp(b) - jobTimestamp(a));
  const activeJobs = sortedJobs.filter((job) => !terminalStates.has(String(job.state || '').toLowerCase()));
  const activeCreationJobs = activeJobs.filter((job) => !isSystemJob(job) && !job.prep);
  const activeSystemJobs = activeJobs.filter((job) => isSystemJob(job) || Boolean(job.prep));
  const latestCreationJob = sortedJobs.find((job) => !isSystemJob(job) && !job.prep);
  const recentCreationBatch = latestCreationJob ? buildBatchSnapshot(latestCreationJob, sortedJobs) : null;

  const recentNativeWorkflowRow = formatRecentNativeWorkflowRow(usage?.recent_native_workflow);

  const tracks = buildRuntimeTracks(
    colabInstances,
    activeJobs,
    sortedJobs,
    activeRecoveryPlans,
    workflows,
    instancesById,
    nowSec,
    offline,
    recentNativeWorkflowRow,
  );
  const anyTrackNeedsTick = tracks.some((t) => t.needsCountdownTick);

  const gpuRow = formatColabGpuRow(colabInstances, usage, nowSec, offline);
  const cuRow = formatCuRow(usage, offline);
  const globalRows: GpuStatusRow[] = cuRow ? [cuRow] : [];

  const buildRows = (
    batchSnapshot: BatchSnapshot | null,
    batchActive: boolean,
    activeWorkflowJob: GpuJob | undefined,
    extraRow?: GpuStatusRow | null,
  ): GpuStatusRow[] => {
    const list: GpuStatusRow[] = [gpuRow];
    if (extraRow) list.push(extraRow);
    const batchRow = formatRecentBatchRow(batchSnapshot, batchActive);
    if (batchRow) list.push(batchRow);
    if (activeWorkflowJob) {
      const wfName = resolveWorkflowLabel(activeWorkflowJob, workflows);
      if (wfName) {
        list.push({
          key: 'workflow',
          label: '当前工作流',
          value: wfName,
          title: wfName,
        });
      }
    } else if (recentNativeWorkflowRow) {
      list.push(recentNativeWorkflowRow);
    }
    if (cuRow) list.push(cuRow);
    return list;
  };

  // 1. Active allocation retry (creation preferred over native/system)
  const retryingCreation = activeCreationJobs.find((job) => job.allocation_retry?.active);
  const retryingAny = retryingCreation || activeJobs.find((job) => job.allocation_retry?.active);
  if (!offline && retryingAny && retryingAny.allocation_retry) {
    const retry = retryingAny.allocation_retry;
    const isNative = isNativeJob(retryingAny);
    const used = retry.retries_used ?? 0;
    const max = retry.max_retries ?? 20;
    const targetSpecRaw = retry.phase === 'waiting' ? (retry.next_spec || retry.current_spec) : (retry.current_spec || retry.next_spec);
    const shortSpec = shortGpuName(formatRetrySpec(targetSpecRaw));
    const basePill = retry.phase === 'reconciling'
      ? '核验旧租约中…'
      : used > 0
        ? `排队抢 ${shortSpec} (${used}/${max})`
        : `申请 ${shortSpec} 中…`;
    const pillLabel = decorateMultiTrackPill(basePill, tracks, gpuInstances.length, cpuInstances.length);
    const bannerText = formatAllocationRetryHeadline(retry, nowSec) || `正在自动排队抢 ${shortSpec} 显卡…`;

    let progressPercentValue: number | null = null;
    let indeterminate = true;
    if (retry.phase === 'waiting' && retry.next_retry_at && retry.interval_seconds && retry.interval_seconds > 0) {
      const rem = Math.max(0, retry.next_retry_at - nowSec);
      const elapsedRatio = 1 - Math.min(1, rem / retry.interval_seconds);
      progressPercentValue = Math.round(elapsedRatio * 100);
      indeterminate = false;
    }

    const activeBatch = !isNative ? buildBatchSnapshot(retryingAny, sortedJobs) : recentCreationBatch;
    const rows = isNative
      ? buildRows(recentCreationBatch, false, undefined, {
          key: 'target',
          label: '目标环境',
          value: '原生 ComfyUI',
          tone: 'accent',
        })
      : buildRows(activeBatch, true, retryingAny);

    return {
      phase: 'retrying',
      tone: 'retrying',
      pulsing: true,
      pillLabel,
      pillTitle: buildMultiTrackTooltip(tracks, bannerText),
      mobileBadge: tracks.length > 1 ? String(tracks.length) : (used > 0 ? `${used}` : undefined),
      panelTitle: '算力与任务实时状态',
      bannerText,
      bannerSub: retry.last_error_message ? `上次反馈：${retry.last_error_message}` : undefined,
      progress: {
        percent: progressPercentValue,
        indeterminate,
        active: true,
      },
      rows,
      globalRows,
      tracks,
      onlineInstances,
      primaryAction: isNative
        ? { kind: 'native', label: '查看原生状态' }
        : { kind: 'job', jobId: retryingAny.id, label: '查看抢卡日志' },
      secondaryAction: { kind: 'compute', label: '运行监控' },
      footerNote,
      needsCountdownTick: anyTrackNeedsTick || (retry.phase === 'waiting' && Boolean(retry.next_retry_at)),
    };
  }

  // 1b. Active auto-recovery plan when no active allocation_retry job is already primary
  const leadRecoveryPlan = activeRecoveryPlans.find((p) => p.state !== 'restoring_env') || activeRecoveryPlans[0];
  if (!offline && leadRecoveryPlan && activeCreationJobs.length === 0) {
    const recoveryTrack = buildRecoveryPlanTrack(leadRecoveryPlan, nowSec);
    const displayRound = leadRecoveryPlan.state === 'restoring_env'
      ? Math.max(1, leadRecoveryPlan.rounds_used)
      : Math.min(leadRecoveryPlan.rounds_used + 1, leadRecoveryPlan.max_rounds);
    const basePill = `自动恢复 ${recoveryTrack.specShort} (${displayRound}/${leadRecoveryPlan.max_rounds})`;
    const pillLabel = decorateMultiTrackPill(basePill, tracks, gpuInstances.length, cpuInstances.length);
    return {
      phase: 'retrying',
      tone: 'retrying',
      pulsing: true,
      pillLabel,
      pillTitle: buildMultiTrackTooltip(tracks, recoveryTrack.detailBanner),
      mobileBadge: tracks.length > 1 ? String(tracks.length) : `${displayRound}`,
      panelTitle: '算力与任务实时状态',
      bannerText: recoveryTrack.detailBanner,
      bannerSub: recoveryTrack.detailSub,
      progress: recoveryTrack.progress,
      rows: [gpuRow, ...recoveryTrack.rows, ...(cuRow ? [cuRow] : [])],
      globalRows,
      tracks,
      onlineInstances,
      primaryAction: recoveryTrack.primaryAction,
      secondaryAction: recoveryTrack.secondaryAction || { kind: 'compute', label: '运行监控' },
      footerNote,
      needsCountdownTick: anyTrackNeedsTick || recoveryTrack.needsCountdownTick,
    };
  }

  // 2. Active creation job(s) (Colab or mock)
  if (activeCreationJobs.length > 0) {
    const runningStates = new Set(['running', 'uploading', 'loading', 'preparing', 'allocating']);
    const leadJob = activeCreationJobs.find((job) => runningStates.has(String(job.state || '').toLowerCase()))
      || activeCreationJobs[0];
    const batch = buildBatchSnapshot(leadJob, sortedJobs);
    const isMock = leadJob.provider === 'mock' || offline;
    const gpuFull = isMock ? '本地模拟' : jobGpuFullName(leadJob, instancesById);
    const gpuShort = isMock ? '模拟' : (gpuFull ? shortGpuName(gpuFull) : '');
    const stageText = leadJob.stage ? jobStageLabel(leadJob.stage) : jobStateLabel(leadJob.state);
    const pct = progressPercent(leadJob.progress);
    const finishedCount = batch.done + batch.failed;
    const currentIndex = Math.min(batch.total, finishedCount + 1);

    const basePill = isMock
      ? (batch.isBatch ? `模拟中 ${batch.done}/${batch.total}` : (pct != null && pct > 0 ? `模拟中 ${pct}%` : '模拟生成中'))
      : batch.isBatch
        ? `生成中 ${batch.done}/${batch.total}`
        : pct != null && pct > 0
          ? `${stageText} ${pct}%`
          : gpuShort
            ? `${gpuShort} · ${stageText}`
            : stageText;
    const pillLabel = isMock ? basePill : decorateMultiTrackPill(basePill, tracks, gpuInstances.length, cpuInstances.length);

    const bannerText = isMock
      ? `正在离线模拟【${stageText}】${batch.isBatch ? `（第 ${currentIndex}/${batch.total} 个）` : ''}${pct != null && pct > 0 ? ` · ${pct}%` : ''}`
      : gpuFull
        ? `已分配 ${gpuFull}，正在【${stageText}】${batch.isBatch ? `（第 ${currentIndex}/${batch.total} 个）` : ''}${pct != null && pct > 0 ? ` · ${pct}%` : ''}`
        : `正在【${stageText}】${batch.isBatch ? `（第 ${currentIndex}/${batch.total} 个）` : ''}${pct != null && pct > 0 ? ` · ${pct}%` : ''}`;

    let barPercent: number | null = pct;
    let barIndeterminate = pct == null || pct <= 0;
    if (batch.isBatch) {
      const combined = ((finishedCount + (typeof leadJob.progress === 'number' ? Math.max(0, Math.min(1, leadJob.progress)) : 0)) / batch.total) * 100;
      if (combined > 0) {
        barPercent = Math.min(100, Math.round(combined));
        barIndeterminate = false;
      } else {
        barPercent = null;
        barIndeterminate = true;
      }
    }

    const hasRetainedElsewhere = colabInstances.some((i) => String(i.state || '').toLowerCase() === 'retained_idle');

    return {
      phase: 'running',
      tone: isMock ? 'offline' : 'live',
      pulsing: true,
      pillLabel,
      pillTitle: buildMultiTrackTooltip(tracks, bannerText),
      mobileBadge: tracks.length > 1
        ? String(tracks.length)
        : batch.isBatch ? `${batch.done}/${batch.total}` : (activeCreationJobs.length > 1 ? String(activeCreationJobs.length) : undefined),
      panelTitle: '算力与任务实时状态',
      bannerText,
      bannerSub: leadJob.account_alias_snapshot ? `执行账号：${leadJob.account_alias_snapshot}` : undefined,
      progress: {
        percent: barPercent,
        indeterminate: barIndeterminate,
        active: true,
      },
      rows: buildRows(batch, true, leadJob),
      globalRows,
      tracks,
      onlineInstances,
      primaryAction: { kind: 'job', jobId: leadJob.id, label: '查看任务日志' },
      secondaryAction: { kind: 'compute', label: '运行监控' },
      footerNote,
      needsCountdownTick: anyTrackNeedsTick || hasRetainedElsewhere,
    };
  }

  // 3. Domain transferring instance
  const transferringInstance = !offline ? colabInstances.find(isTransferringInstance) : undefined;
  if (transferringInstance) {
    const gpuFull = instanceGpuFullName(transferringInstance);
    const gpuShort = shortGpuName(gpuFull);
    const toPool = transferringInstance.transfer_state?.to_pool;
    const toLabel = toPool === 'native' ? '原生 ComfyUI' : toPool === 'creation' ? '创作池' : '目标工作域';
    const bannerText = `${gpuFull} 正在执行域转移（切往${toLabel}），期间保持实例在线。`;
    const pillLabel = decorateMultiTrackPill(`域转移 · ${gpuShort}`, tracks, gpuInstances.length, cpuInstances.length);
    return {
      phase: 'transferring',
      tone: 'live',
      pulsing: true,
      pillLabel,
      pillTitle: buildMultiTrackTooltip(tracks, bannerText),
      mobileBadge: tracks.length > 1 ? String(tracks.length) : undefined,
      panelTitle: '算力与任务实时状态',
      bannerText,
      progress: { percent: null, indeterminate: true, active: true },
      rows: buildRows(recentCreationBatch, false, undefined),
      globalRows,
      tracks,
      onlineInstances,
      primaryAction: toPool === 'native'
        ? { kind: 'native', label: '打开原生 ComfyUI' }
        : { kind: 'compute', label: '查看转移进度' },
      secondaryAction: toPool === 'native'
        ? { kind: 'compute', label: '运行监控' }
        : { kind: 'jobs', label: '查看任务记录' },
      footerNote,
      needsCountdownTick: anyTrackNeedsTick,
    };
  }

  // 4. Native ComfyUI starting or other active system/prep job
  const activeNativeJob = !offline ? activeSystemJobs.find(isNativeJob) : undefined;
  const startingNativeInstance = !offline
    ? colabInstances.find((i) => isNativeInstance(i) && ['requested', 'allocating', 'preparing'].includes(String(i.state || '').toLowerCase()))
    : undefined;
  if (!offline && (activeNativeJob || startingNativeInstance)) {
    const stageText = activeNativeJob?.stage
      ? jobStageLabel(activeNativeJob.stage)
      : activeNativeJob
        ? jobStateLabel(activeNativeJob.state)
        : readableState(startingNativeInstance?.state);
    const gpuFull = activeNativeJob
      ? jobGpuFullName(activeNativeJob, instancesById)
      : (startingNativeInstance ? instanceGpuFullName(startingNativeInstance) : '');
    const pct = progressPercent(activeNativeJob?.progress);
    const bannerText = `原生 ComfyUI 正在启动：${stageText}${gpuFull ? `（${gpuFull}）` : ''}${pct != null && pct > 0 ? ` · ${pct}%` : ''}`;
    const basePill = gpuFull ? `原生启动 · ${shortGpuName(gpuFull)}` : '原生启动中…';
    const pillLabel = decorateMultiTrackPill(basePill, tracks, gpuInstances.length, cpuInstances.length);
    return {
      phase: 'native_starting',
      tone: 'live',
      pulsing: true,
      pillLabel,
      pillTitle: buildMultiTrackTooltip(tracks, bannerText),
      mobileBadge: tracks.length > 1 ? String(tracks.length) : undefined,
      panelTitle: '算力与任务实时状态',
      bannerText,
      progress: {
        percent: pct != null && pct > 0 ? pct : null,
        indeterminate: pct == null || pct <= 0,
        active: true,
      },
      rows: buildRows(recentCreationBatch, false, undefined, {
        key: 'native_stage',
        label: '原生状态',
        value: stageText,
        tone: 'accent',
      }),
      globalRows,
      tracks,
      onlineInstances,
      primaryAction: { kind: 'native', label: '打开原生 ComfyUI' },
      secondaryAction: activeNativeJob
        ? { kind: 'job', jobId: activeNativeJob.id, label: '查看启动日志' }
        : { kind: 'compute', label: '运行监控' },
      footerNote,
      needsCountdownTick: anyTrackNeedsTick,
    };
  }

  const otherSystemJob = !offline ? activeSystemJobs[0] : undefined;
  if (otherSystemJob) {
    const stageText = otherSystemJob.stage ? jobStageLabel(otherSystemJob.stage) : jobStateLabel(otherSystemJob.state);
    const label = resolveWorkflowLabel(otherSystemJob, workflows) || '系统任务';
    const pct = progressPercent(otherSystemJob.progress);
    const bannerText = `正在执行${label}：${stageText}${pct != null && pct > 0 ? ` · ${pct}%` : ''}`;
    const pillLabel = decorateMultiTrackPill(`${stageText}…`, tracks, gpuInstances.length, cpuInstances.length);
    return {
      phase: 'running',
      tone: 'live',
      pulsing: true,
      pillLabel,
      pillTitle: buildMultiTrackTooltip(tracks, bannerText),
      mobileBadge: tracks.length > 1 ? String(tracks.length) : undefined,
      panelTitle: '算力与任务实时状态',
      bannerText,
      progress: {
        percent: pct != null && pct > 0 ? pct : null,
        indeterminate: pct == null || pct <= 0,
        active: true,
      },
      rows: buildRows(recentCreationBatch, false, otherSystemJob),
      globalRows,
      tracks,
      onlineInstances,
      primaryAction: { kind: 'job', jobId: otherSystemJob.id, label: '查看任务日志' },
      secondaryAction: { kind: 'compute', label: '运行监控' },
      footerNote,
      needsCountdownTick: anyTrackNeedsTick,
    };
  }

  // 5. Offline demo mode (idle)
  if (offline) {
    return {
      phase: 'offline',
      tone: 'offline',
      pulsing: false,
      pillLabel: '离线演示',
      pillTitle: '当前为离线演示模式，不连接 Colab 也不消耗 CU',
      panelTitle: '算力与任务实时状态',
      bannerText: '当前处于离线演示模式，所有任务在本地模拟运行，不消耗 Colab CU。',
      progress: { percent: null, indeterminate: false, active: false },
      rows: buildRows(recentCreationBatch, false, undefined),
      globalRows: [],
      tracks: [],
      onlineInstances: [],
      primaryAction: { kind: 'jobs', label: '查看任务记录' },
      secondaryAction: { kind: 'compute', label: '运行监控' },
      footerNote,
      needsCountdownTick: false,
    };
  }

  // 6. Online Colab instance(s) without active studio jobs
  if (colabInstances.length > 0) {
    const anomalyInst = colabInstances.find((i) => ANOMALY_INSTANCE_STATES.has(String(i.state || '').toLowerCase()));
    const nativeOnline = gpuInstances.find((i) => isNativeInstance(i) && ['ready', 'busy', 'retained_idle'].includes(String(i.state || '').toLowerCase()));
    const retainedGpu = gpuInstances.find((i) => String(i.state || '').toLowerCase() === 'retained_idle');
    const releasingInst = colabInstances.find((i) => String(i.state || '').toLowerCase() === 'releasing');

    if (anomalyInst && tracks[0] && ANOMALY_INSTANCE_STATES.has(String(anomalyInst.state || '').toLowerCase())) {
      const aState = String(anomalyInst.state || '').toLowerCase();
      const isQuarantined = aState === 'quarantined';
      const isCleanupPending = aState === 'cleanup_pending';
      const isCpu = isModelTransferCpuInstance(anomalyInst);
      const specLabel = isCpu ? 'CPU' : shortGpuName(instanceGpuFullName(anomalyInst));
      const basePill = isQuarantined
        ? `${specLabel} 隔离待处理`
        : isCleanupPending
          ? `${specLabel} 清理挂起`
          : `${specLabel} 状态未知`;
      const pillLabel = decorateMultiTrackPill(basePill, tracks, gpuInstances.length, cpuInstances.length);
      const bannerText = tracks[0].detailBanner;
      return {
        phase: 'online_idle',
        tone: isQuarantined ? 'danger' : 'warning',
        pulsing: isCleanupPending,
        pillLabel,
        pillTitle: buildMultiTrackTooltip(tracks, bannerText),
        mobileBadge: tracks.length > 1 ? String(tracks.length) : undefined,
        panelTitle: '算力与任务实时状态',
        bannerText,
        progress: tracks[0].progress,
        rows: buildRows(recentCreationBatch, false, undefined),
        globalRows,
        tracks,
        onlineInstances,
        primaryAction: { kind: 'compute', label: '前往运行监控处理' },
        secondaryAction: { kind: 'jobs', label: '查看任务记录' },
        footerNote,
        needsCountdownTick: anyTrackNeedsTick,
      };
    }

    if (nativeOnline) {
      const gpuFull = instanceGpuFullName(nativeOnline);
      const gpuShort = shortGpuName(gpuFull);
      const countdownLong = formatCountdownLong(nativeOnline.idle_deadline_at || nativeOnline.retained_until, nowSec);
      const isFailedStandby = Boolean(nativeOnline.native_bootstrap_failed && String(nativeOnline.state || '').toLowerCase() === 'retained_idle');
      const pillLabel = gpuInstances.length > 1 && cpuInstances.length === 0
        ? `${gpuInstances.length} 台 GPU 在线`
        : cpuInstances.length > 0
          ? `原生 ${gpuShort} · +${colabInstances.length - 1} ${gpuInstances.length === 1 ? 'CPU' : '在线'}`
          : isFailedStandby
            ? `原生待命 · ${gpuShort}`
            : `原生在线 · ${gpuShort}`;
      const bannerText = isFailedStandby
        ? `原生 ComfyUI 启动失败，${gpuFull} 正在干净待命${countdownLong ? `（约 ${countdownLong} 后释放）` : ''}，可前往原生页重试或转域复用。`
        : `原生 ComfyUI（${gpuFull}）运行中，期间持续消耗 Colab CU${countdownLong ? `（空闲到期剩 ${countdownLong}）` : ''}。`;
      const nativePct = retentionProgressPercent(nativeOnline, nowSec);
      return {
        phase: 'native_online',
        tone: isFailedStandby ? 'warning' : 'live',
        pulsing: cpuInstances.some((i) => ['busy', 'allocating', 'requested'].includes(String(i.state || '').toLowerCase())),
        pillLabel,
        pillTitle: buildMultiTrackTooltip(tracks, bannerText),
        mobileBadge: tracks.length > 1 ? String(tracks.length) : undefined,
        panelTitle: '算力与任务实时状态',
        bannerText,
        bannerSub: isFailedStandby && nativeOnline.native_bootstrap_error ? nativeOnline.native_bootstrap_error : undefined,
        progress: {
          percent: nativePct,
          indeterminate: false,
          active: nativePct !== null,
        },
        rows: buildRows(recentCreationBatch, false, undefined),
        globalRows,
        tracks,
        onlineInstances,
        primaryAction: { kind: 'native', label: '打开原生 ComfyUI' },
        secondaryAction: { kind: 'compute', label: '运行监控' },
        footerNote,
        needsCountdownTick: anyTrackNeedsTick || Boolean(nativeOnline.idle_deadline_at || nativeOnline.retained_until || nativeOnline.hard_deadline_at || nativeOnline.vm_allocated_at),
      };
    }

    if (retainedGpu) {
      const gpuFull = instanceGpuFullName(retainedGpu);
      const gpuShort = shortGpuName(gpuFull);
      const countdownLong = formatCountdownLong(retainedGpu.idle_deadline_at || retainedGpu.retained_until, nowSec);
      const countdownShort = formatCountdownCompact(retainedGpu.idle_deadline_at || retainedGpu.retained_until, nowSec);
      const allGpusRetained = gpuInstances.every((i) => String(i.state || '').toLowerCase() === 'retained_idle');
      const pillLabel = cpuInstances.length > 0
        ? `${gpuShort} 保留 · +${colabInstances.length - 1} ${gpuInstances.length === 1 ? 'CPU' : '在线'}`
        : gpuInstances.length > 1
          ? (allGpusRetained ? `${gpuInstances.length} 台 GPU 保留中` : `${gpuInstances.length} 台 GPU 在线`)
          : `${gpuShort} 保留中${countdownShort ? ` · ${countdownShort}` : ''}`;
      const bannerText = `${gpuFull} 正在热保留待机${countdownLong ? `（约 ${countdownLong} 后自动释放）` : ''}，期间仍会消耗 Colab CU，可直接复用出图。`;
      const retPct = retentionProgressPercent(retainedGpu, nowSec);
      return {
        phase: 'retained',
        tone: 'retained',
        pulsing: false,
        pillLabel,
        pillTitle: buildMultiTrackTooltip(tracks, bannerText),
        mobileBadge: tracks.length > 1 ? String(tracks.length) : undefined,
        panelTitle: '算力与任务实时状态',
        bannerText,
        progress: {
          percent: retPct,
          indeterminate: false,
          active: retPct !== null,
        },
        rows: buildRows(recentCreationBatch, false, undefined),
        globalRows,
        tracks,
        onlineInstances,
        primaryAction: { kind: 'compute', label: '管理算力与释放' },
        secondaryAction: latestCreationJob
          ? { kind: 'jobs', label: '查看任务记录' }
          : { kind: 'gallery', label: '查看作品' },
        footerNote,
        needsCountdownTick: anyTrackNeedsTick || Boolean(retainedGpu.idle_deadline_at || retainedGpu.retained_until || retainedGpu.hard_deadline_at || retainedGpu.vm_allocated_at),
      };
    }

    // Only CPU instance(s) online (e.g. model library download)
    if (gpuInstances.length === 0 && cpuInstances.length > 0) {
      const leadCpu = cpuInstances.find((i) => ['busy', 'allocating', 'requested'].includes(String(i.state || '').toLowerCase()))
        || cpuInstances[0];
      const leadTrack = tracks[0];
      const state = String(leadCpu.state || '').toLowerCase();
      const isRetained = state === 'retained_idle';
      const isReleasing = state === 'releasing';
      const isActiveTransfer = ['busy', 'allocating', 'requested', 'preparing'].includes(state);
      const compact = formatCountdownCompact(leadCpu.idle_deadline_at || leadCpu.retained_until, nowSec);
      const pillLabel = cpuInstances.length > 1
        ? `${cpuInstances.length} 台 CPU 在线`
        : isReleasing
          ? '释放 CPU 中…'
          : isRetained
            ? `CPU 保留中${compact ? ` · ${compact}` : ''}`
            : isActiveTransfer && leadCpu.model_transfer
              ? 'CPU 下载中'
              : 'CPU 在线';
      const bannerText = leadTrack?.detailBanner || '模型库 CPU 实例运行中，不占用 GPU 显卡。';
      return {
        phase: isRetained ? 'retained' : 'online_idle',
        tone: isRetained ? 'retained' : 'live',
        pulsing: isActiveTransfer || isReleasing,
        pillLabel,
        pillTitle: buildMultiTrackTooltip(tracks, bannerText),
        mobileBadge: tracks.length > 1 ? String(tracks.length) : undefined,
        panelTitle: '算力与任务实时状态',
        bannerText,
        progress: leadTrack?.progress || { percent: null, indeterminate: isActiveTransfer || isReleasing, active: isActiveTransfer || isReleasing },
        rows: buildRows(
          recentCreationBatch,
          false,
          undefined,
          leadCpu.current_model_filename
            ? { key: 'model_file', label: '当前文件', value: leadCpu.current_model_filename, title: leadCpu.current_model_filename }
            : null,
        ),
        globalRows,
        tracks,
        onlineInstances,
        primaryAction: leadCpu.model_transfer
          ? { kind: 'models', label: '查看模型库' }
          : { kind: 'compute', label: '运行监控' },
        secondaryAction: leadCpu.model_transfer
          ? { kind: 'compute', label: '运行监控' }
          : { kind: 'jobs', label: '查看任务记录' },
        footerNote,
        needsCountdownTick: anyTrackNeedsTick,
      };
    }

    if (releasingInst && colabInstances.length === 1) {
      const gpuFull = instanceGpuFullName(releasingInst);
      const gpuShort = shortGpuName(gpuFull);
      const bannerText = `正在释放 ${gpuFull} 运行时，释放完成后将停止消耗 Colab CU。`;
      return {
        phase: 'online_idle',
        tone: 'live',
        pulsing: true,
        pillLabel: `释放 ${gpuShort} 中…`,
        pillTitle: bannerText,
        panelTitle: '算力与任务实时状态',
        bannerText,
        progress: { percent: null, indeterminate: true, active: true },
        rows: buildRows(recentCreationBatch, false, undefined),
        globalRows,
        tracks,
        onlineInstances,
        primaryAction: { kind: 'compute', label: '查看算力状态' },
        secondaryAction: { kind: 'jobs', label: '查看任务记录' },
        footerNote,
        needsCountdownTick: anyTrackNeedsTick,
      };
    }

    const firstInst = gpuInstances[0] || colabInstances[0];
    const gpuFull = instanceGpuFullName(firstInst);
    const gpuShort = shortGpuName(gpuFull);
    const stateText = readableState(firstInst.state);
    const pillLabel = cpuInstances.length > 0
      ? `${gpuInstances.length} GPU · ${cpuInstances.length} CPU`
      : colabInstances.length > 1
        ? `${colabInstances.length} 台 GPU 在线`
        : `${gpuShort} · ${stateText}`;
    const bannerText = `${gpuFull} 当前处于【${stateText}】状态，期间会按 Colab 规则计费。`;
    return {
      phase: 'online_idle',
      tone: 'live',
      pulsing: ['requested', 'allocating', 'preparing', 'busy'].includes(String(firstInst.state || '').toLowerCase()),
      pillLabel,
      pillTitle: buildMultiTrackTooltip(tracks, bannerText),
      mobileBadge: tracks.length > 1 ? String(tracks.length) : undefined,
      panelTitle: '算力与任务实时状态',
      bannerText,
      progress: {
        percent: null,
        indeterminate: ['requested', 'allocating', 'preparing', 'busy'].includes(String(firstInst.state || '').toLowerCase()),
        active: true,
      },
      rows: buildRows(recentCreationBatch, false, undefined),
      globalRows,
      tracks,
      onlineInstances,
      primaryAction: { kind: 'compute', label: '运行监控' },
      secondaryAction: { kind: 'jobs', label: '查看任务记录' },
      footerNote,
      needsCountdownTick: anyTrackNeedsTick,
    };
  }

  // 7. CU Guard tripped while idle
  const guardStatus = usage?.guard?.status;
  if (guardStatus === 'hard_balance_floor' || guardStatus === 'soft_daily_limit') {
    const isHard = guardStatus === 'hard_balance_floor';
    const bannerText = (isHard ? usage?.guard?.message : (usage?.guard?.daily_message || usage?.guard?.message))
      || (isHard ? '账号 CU 余额已低于下限熔断阈值，已阻止新分配。' : '今日 CU 消耗已达到上限，请前往监控页检查或调整预算。');
    return {
      phase: 'guard_tripped',
      tone: isHard ? 'danger' : 'warning',
      pulsing: false,
      pillLabel: isHard ? 'CU 余额熔断' : '今日 CU 达上限',
      pillTitle: bannerText,
      panelTitle: '算力与任务实时状态',
      bannerText,
      progress: { percent: 100, indeterminate: false, active: true },
      rows: buildRows(recentCreationBatch, false, undefined),
      globalRows,
      tracks: [],
      onlineInstances: [],
      primaryAction: { kind: 'compute', label: '前往保护检查' },
      secondaryAction: { kind: 'jobs', label: '查看任务记录' },
      footerNote,
      needsCountdownTick: false,
    };
  }

  // 8. Fully idle & released (0 CU burn)
  const latestHasOutput = Boolean(latestCreationJob?.output_asset_ids?.length);
  return {
    phase: 'idle',
    tone: 'idle',
    pulsing: false,
    pillLabel: '无活动 GPU',
    pillTitle: '当前无活动 Colab GPU（0 消耗），点击查看实时状态',
    panelTitle: '算力与任务实时状态',
    bannerText: '当前无在线 Colab GPU 实例，所有算力已释放（0 消耗）。',
    progress: { percent: null, indeterminate: false, active: false },
    rows: buildRows(recentCreationBatch, false, undefined),
    globalRows,
    tracks: [],
    onlineInstances: [],
    primaryAction: latestHasOutput
      ? { kind: 'gallery', label: '查看最近作品' }
      : { kind: 'jobs', label: '查看任务记录' },
    secondaryAction: { kind: 'compute', label: '运行监控' },
    footerNote,
    needsCountdownTick: false,
  };
}
