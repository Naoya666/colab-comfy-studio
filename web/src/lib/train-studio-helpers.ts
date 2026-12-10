import type { StageTimelineItem } from './stage-timeline';
import type {
  TrainCheckpointRecord,
  TrainLossPoint,
  TrainRunRecord,
} from './train-api';

export const TRAIN_LIGHT_STAGES: ReadonlyArray<{ key: string; label: string }> = [
  { key: 'allocate_gpu', label: '分配显卡' },
  { key: 'prepare_env', label: '安装环境' },
  { key: 'fetch_models', label: '预热底模' },
  { key: 'fetch_dataset', label: '同步数据集' },
  { key: 'cache_features', label: '预缓存特征' },
  { key: 'train_loop', label: '训练循环' },
  { key: 'graceful_stopping', label: '优雅收尾' },
  { key: 'finalize', label: '核验产物' },
];

export const TRAIN_GPU_SPECS: ReadonlyArray<{
  accelerator: string;
  label: string;
  vramGb: number;
  spec: { variant: string; accelerator: string; shape: string };
}> = [
  { accelerator: 'T4', label: 'NVIDIA T4 (15 GB)', vramGb: 15, spec: { variant: 'VARIANT_GPU', accelerator: 'T4', shape: 'SHAPE_STANDARD' } },
  { accelerator: 'L4', label: 'NVIDIA L4 (24 GB · 推荐)', vramGb: 24, spec: { variant: 'VARIANT_GPU', accelerator: 'L4', shape: 'SHAPE_STANDARD' } },
  { accelerator: 'A100', label: 'NVIDIA A100 (40/80 GB)', vramGb: 40, spec: { variant: 'VARIANT_GPU', accelerator: 'A100', shape: 'SHAPE_STANDARD' } },
  { accelerator: 'H100', label: 'NVIDIA H100 (80 GB)', vramGb: 80, spec: { variant: 'VARIANT_GPU', accelerator: 'H100', shape: 'SHAPE_STANDARD' } },
];

export const ACTIVE_RUN_STATES = new Set(['queued', 'running', 'stopping']);
export const TERMINAL_RUN_STATES = new Set(['completed', 'stopped_early', 'interrupted_resumable', 'failed', 'cancelled']);

export function trainRunStateLabel(state?: string | null): string {
  return ({
    queued: '排队中',
    running: '训练中',
    stopping: '优雅早停中',
    completed: '已完成',
    stopped_early: '已早停',
    interrupted_resumable: '可续训中断',
    failed: '失败',
    cancelled: '已取消',
  } as Record<string, string>)[String(state || '').toLowerCase()] || String(state || '未知');
}

export function fizgigSessionStateLabel(state?: string | null): string {
  return ({
    starting: '启动中',
    ready: '已就绪',
    training: '原生训练中',
    suspended_for_headless: '已挂起（轻炼丹占用）',
    closing: '优雅关闭中',
    closed: '已关闭',
    failed: '启动失败',
  } as Record<string, string>)[String(state || '').toLowerCase()] || String(state || '未知');
}

export function checkpointOriginLabel(origin?: string | null): string {
  const norm = String(origin || '').toLowerCase();
  if (norm === 'repair_studio') return 'Repair Studio';
  if (norm === 'native_train' || norm === 'fizgig_native') return '原生训练';
  return '轻炼丹';
}

export function extractSpecAccelerator(
  spec: { key?: { accelerator?: string }; accelerator?: string } | string | null | undefined,
): string {
  if (!spec) return 'GPU';
  if (typeof spec === 'string') return spec;
  const inner = spec.key && typeof spec.key === 'object' ? spec.key : spec;
  return String(inner.accelerator || 'GPU').toUpperCase();
}

export function buildTrainStageTimeline(
  run: Pick<TrainRunRecord, 'state' | 'progress' | 'stop_control'>,
  jobTimings?: Record<string, number> | null,
): StageTimelineItem[] {
  const state = String(run.state || 'queued').toLowerCase();
  const currentStage = String(run.progress?.stage || (state === 'queued' ? 'allocate_gpu' : 'train_loop'));
  const currentIdx = TRAIN_LIGHT_STAGES.findIndex((s) => s.key === currentStage);
  const effectiveIdx = currentIdx >= 0 ? currentIdx : (state === 'completed' || state === 'stopped_early' ? TRAIN_LIGHT_STAGES.length - 1 : 0);
  const timings = jobTimings && typeof jobTimings === 'object' ? jobTimings : {};

  const items: StageTimelineItem[] = [];
  for (let i = 0; i < TRAIN_LIGHT_STAGES.length; i++) {
    const stage = TRAIN_LIGHT_STAGES[i];
    // Skip graceful_stopping row if completed cleanly without early stop
    if (
      stage.key === 'graceful_stopping'
      && state === 'completed'
      && !run.stop_control?.requested_mode
      && !(stage.key in timings)
    ) {
      continue;
    }
    const rawSec = timings[stage.key];
    const seconds = typeof rawSec === 'number' && Number.isFinite(rawSec) && rawSec >= 0 ? rawSec : null;

    let status: StageTimelineItem['status'];
    if (state === 'completed' || state === 'stopped_early') {
      status = 'completed';
    } else if (state === 'failed' || state === 'cancelled' || state === 'interrupted_resumable') {
      if (i < effectiveIdx) status = 'completed';
      else if (i === effectiveIdx) status = 'failed';
      else continue;
    } else {
      if (i < effectiveIdx) status = 'completed';
      else if (i === effectiveIdx) status = 'in_progress';
      else continue;
    }

    items.push({
      key: stage.key,
      label: stage.label,
      seconds,
      status,
    });
  }
  return items;
}

export interface LossChartGeometry {
  width: number;
  height: number;
  points: Array<{ x: number; y: number; step: number; loss: number }>;
  polyline: string;
  areaPath: string;
  minLoss: number;
  maxLoss: number;
  latestLoss: number;
  minStep: number;
  maxStep: number;
}

export function computeLossChartGeometry(
  history: TrainLossPoint[],
  width = 560,
  height = 170,
): LossChartGeometry | null {
  const valid = (history || [])
    .filter((pt) => Number.isFinite(pt.step) && Number.isFinite(pt.loss))
    .sort((a, b) => a.step - b.step);
  if (!valid.length) return null;

  const padLeft = 44;
  const padRight = 14;
  const padTop = 14;
  const padBottom = 24;
  const plotW = Math.max(10, width - padLeft - padRight);
  const plotH = Math.max(10, height - padTop - padBottom);

  let minLoss = valid[0].loss;
  let maxLoss = valid[0].loss;
  for (const pt of valid) {
    if (pt.loss < minLoss) minLoss = pt.loss;
    if (pt.loss > maxLoss) maxLoss = pt.loss;
  }
  const lossSpan = maxLoss - minLoss;
  const yMin = lossSpan > 1e-6 ? Math.max(0, minLoss - lossSpan * 0.08) : Math.max(0, minLoss * 0.8);
  const yMax = lossSpan > 1e-6 ? maxLoss + lossSpan * 0.08 : (maxLoss > 0 ? maxLoss * 1.2 : 1);
  const yDenom = Math.max(1e-6, yMax - yMin);

  const minStep = valid[0].step;
  const maxStep = valid[valid.length - 1].step;
  const xDenom = Math.max(1, maxStep - minStep);

  const points = valid.map((pt, idx) => {
    const xRatio = valid.length === 1 ? 0.5 : (pt.step - minStep) / xDenom;
    const x = padLeft + xRatio * plotW;
    const yRatio = (pt.loss - yMin) / yDenom;
    const y = padTop + (1 - yRatio) * plotH;
    return {
      x: Number(x.toFixed(2)),
      y: Number(y.toFixed(2)),
      step: pt.step || idx + 1,
      loss: pt.loss,
    };
  });

  const polyline = points.map((p) => `${p.x},${p.y}`).join(' ');
  const baselineY = Number((padTop + plotH).toFixed(2));
  const areaPath = points.length >= 2
    ? `M ${points[0].x},${baselineY} L ${points.map((p) => `${p.x},${p.y}`).join(' L ')} L ${points[points.length - 1].x},${baselineY} Z`
    : '';

  return {
    width,
    height,
    points,
    polyline,
    areaPath,
    minLoss,
    maxLoss,
    latestLoss: valid[valid.length - 1].loss,
    minStep,
    maxStep,
  };
}

export interface CheckpointGroup {
  loraName: string;
  checkpoints: TrainCheckpointRecord[];
  promptIndices: number[];
}

export function groupCheckpointsForMatrix(checkpoints: TrainCheckpointRecord[]): CheckpointGroup[] {
  const byName = new Map<string, TrainCheckpointRecord[]>();
  for (const ckpt of checkpoints || []) {
    const groupKey = String(ckpt.lora_name || ckpt.filename?.replace(/-\d{3,8}\.safetensors$/i, '').replace(/\.safetensors$/i, '') || 'default');
    const list = byName.get(groupKey) || [];
    list.push(ckpt);
    byName.set(groupKey, list);
  }

  const groups: CheckpointGroup[] = [];
  for (const [loraName, list] of byName.entries()) {
    const sorted = [...list].sort((a, b) => {
      const epA = a.epoch ?? 999999;
      const epB = b.epoch ?? 999999;
      if (epA !== epB) return epA - epB;
      return String(a.created_at || '').localeCompare(String(b.created_at || ''));
    });
    const promptSet = new Set<number>();
    for (const ckpt of sorted) {
      for (const s of ckpt.samples || []) {
        if (typeof s.prompt_index === 'number') promptSet.add(s.prompt_index);
      }
    }
    groups.push({
      loraName,
      checkpoints: sorted,
      promptIndices: Array.from(promptSet).sort((a, b) => a - b),
    });
  }
  return groups;
}

export function formatCountdownShort(deadline: number | string | null | undefined, nowSec: number): string | null {
  if (deadline == null || deadline === '') return null;
  const epoch = typeof deadline === 'number'
    ? (deadline > 1e12 ? deadline / 1000 : deadline)
    : (Number.isFinite(Number(deadline)) ? Number(deadline) : Date.parse(deadline) / 1000);
  if (!Number.isFinite(epoch)) return null;
  const rem = Math.max(0, Math.ceil(epoch - nowSec));
  if (rem <= 0) return '即将到期';
  const mins = Math.floor(rem / 60);
  const secs = rem % 60;
  if (mins >= 60) {
    const h = Math.floor(mins / 60);
    const rm = mins % 60;
    return rm > 0 ? `${h}h ${rm}m` : `${h}h`;
  }
  return mins > 0 ? `${mins}m ${secs}s` : `${secs}s`;
}

export function formatBytesCompact(bytes: number | null | undefined): string {
  if (bytes == null || !Number.isFinite(bytes) || bytes <= 0) return '—';
  if (bytes >= 1024 ** 3) return `${(bytes / (1024 ** 3)).toFixed(2)} GiB`;
  if (bytes >= 1024 ** 2) return `${(bytes / (1024 ** 2)).toFixed(1)} MiB`;
  if (bytes >= 1024) return `${(bytes / 1024).toFixed(1)} KiB`;
  return `${bytes} B`;
}

export function normalizeTrainArch(raw: string | null | undefined): 'anima' | 'krea2' | 'moss' | null {
  const s = String(raw || '').trim().toLowerCase();
  if (!s) return null;
  if (s === 'anima' || s.includes('anima')) return 'anima';
  if (s === 'krea2' || s === 'krea-2' || s.includes('krea')) return 'krea2';
  if (s === 'moss' || s === 'moss_image' || s === 'moss-image' || s.includes('moss')) return 'moss';
  return null;
}

export function inferTrainArchFromModel(model: {
  architecture?: string | null;
  filename?: string | null;
  display_name?: string | null;
  tags?: string[] | null;
}): 'anima' | 'krea2' | 'moss' | null {
  const fromArch = normalizeTrainArch(model.architecture);
  if (fromArch) return fromArch;
  const hay = [
    model.filename || '',
    model.display_name || '',
    ...(model.tags || []),
  ].join(' ');
  return normalizeTrainArch(hay);
}

export function minVramForArch(arch: string | null | undefined): number {
  const norm = normalizeTrainArch(arch);
  if (norm === 'krea2' || norm === 'moss') return 24;
  return 15;
}

export function defaultGpuForArch(arch: string | null | undefined, currentAccel?: string | null): string {
  const minVram = minVramForArch(arch);
  const current = TRAIN_GPU_SPECS.find((g) => g.accelerator === String(currentAccel || '').toUpperCase());
  if (current && current.vramGb >= minVram) return current.accelerator;
  const fallback = TRAIN_GPU_SPECS.find((g) => g.vramGb >= minVram);
  return fallback ? fallback.accelerator : 'L4';
}

export function resolveArchCapabilities(
  recipesData: {
    selected_capabilities?: Record<string, unknown>;
    capabilities?: Record<string, unknown>;
  } | null | undefined,
  arch: string,
  accel: string,
): Record<string, unknown> | null {
  if (!recipesData) return null;
  const sel = recipesData.selected_capabilities?.[arch];
  if (sel && typeof sel === 'object') return sel as Record<string, unknown>;
  const raw = recipesData.capabilities?.[arch];
  if (!raw || typeof raw !== 'object') return null;
  const rec = raw as Record<string, unknown>;
  if ('gpu_accelerator' in rec || 'precision_modes' in rec || 'allowed_precisions' in rec) {
    return rec;
  }
  const nested = rec[String(accel || 'L4').toUpperCase()];
  return nested && typeof nested === 'object' ? (nested as Record<string, unknown>) : null;
}
