// Pure helpers for MiniMax H3 video constraints, multi-keyframe anchoring, and SeedVR2 video profiles.

export type H3Mode = 'keyframes' | 'continue' | 'ref';

export interface H3ResolutionPreset {
  id: string;
  label: string;
  shortLabel: string;
  longSide: number;
  shortSide: number;
}

export const H3_RESOLUTIONS: H3ResolutionPreset[] = [
  { id: '480p', label: '480p', shortLabel: '480p', longSide: 864, shortSide: 480 },
  { id: '720p', label: '约 720p', shortLabel: '720p', longSide: 1280, shortSide: 736 },
  { id: '768p', label: '768p', shortLabel: '768p', longSide: 1344, shortSide: 768 },
];

export const H3_DURATIONS = [5, 8, 10, 12, 15] as const;

export const H3_CONTINUE_FRAME_OPTIONS: Array<{ value: string; label: string; shortLabel: string }> = [
  { value: '5', label: '5 帧（约 0.21s · 推荐）', shortLabel: '5 帧 · 推荐' },
  { value: '22', label: '22 帧（约 0.92s · 强惯性）', shortLabel: '22 帧 · 强惯性' },
];

export const VIDEO_CRF_OPTIONS: Array<{ value: string; label: string; shortLabel: string }> = [
  { value: '12', label: 'CRF 12 · 近无损母版（文件较大）', shortLabel: 'CRF 12' },
  { value: '15', label: 'CRF 15 · 极高画质（推荐）', shortLabel: 'CRF 15 推荐' },
  { value: '18', label: 'CRF 18 · 高画质均衡', shortLabel: 'CRF 18' },
  { value: '22', label: 'CRF 22 · 轻量压缩', shortLabel: 'CRF 22' },
];

export const H3_MAX_FRAMES = 3609;

export function alignH3Length(frames: number): number {
  const raw = Math.max(5, Math.round(Number(frames) || 124));
  const aligned = 5 + 17 * Math.max(0, Math.ceil((raw - 5) / 17 - 1e-9));
  return Math.min(H3_MAX_FRAMES, Math.max(5, aligned));
}

export function h3TimingForSeconds(seconds = 5, fps = 24): {
  fps: number;
  length: number;
  actualSeconds: number;
} {
  const sec = Number.isFinite(Number(seconds)) ? Math.max(0.25, Number(seconds)) : 5;
  const length = alignH3Length(Math.ceil(sec * fps - 1e-9));
  return {
    fps,
    length,
    actualSeconds: length / fps,
  };
}

export function alignMultipleOf(value: number, step = 32, min = 256, max = 1920): number {
  const safeStep = Math.max(1, Math.round(step));
  let rounded = Math.round((Number(value) || min) / safeStep) * safeStep;
  if (rounded < min) rounded = Math.ceil(min / safeStep) * safeStep;
  if (rounded > max) rounded = Math.floor(max / safeStep) * safeStep;
  return Math.max(min, Math.min(max, rounded));
}

export function h3ResolutionForOrientation(
  preset: H3ResolutionPreset,
  portrait: boolean,
): { width: number; height: number } {
  return portrait
    ? { width: preset.shortSide, height: preset.longSide }
    : { width: preset.longSide, height: preset.shortSide };
}

export function computeH3KeyframeIndices(
  count: number,
  length: number,
  options: {
    continueMode?: boolean;
    continueFrames?: number;
    customFrames?: Array<number | string | null | undefined> | null;
  } = {},
): number[] {
  if (count <= 0) return [];
  const safeLen = Math.max(2, Math.round(length));
  const continueMode = Boolean(options.continueMode);
  const continueFrames = Math.max(1, Math.round(Number(options.continueFrames) || 5));

  let auto: number[];
  if (continueMode) {
    if (count === 1) {
      auto = [safeLen - 1];
    } else {
      auto = Array.from({ length: count }, (_, i) => Math.round(((i + 1) * (safeLen - 1)) / count));
      const minIdx = Math.min(safeLen - 1, continueFrames);
      for (let i = 0; i < count; i += 1) {
        const floor = i === 0 ? minIdx : Math.min(safeLen - 1, auto[i - 1] + 1);
        if (auto[i] < floor) auto[i] = floor;
      }
      auto[count - 1] = safeLen - 1;
    }
  } else if (count === 1) {
    auto = [0];
  } else {
    auto = Array.from({ length: count }, (_, i) => Math.round((i * (safeLen - 1)) / (count - 1)));
  }

  const custom = options.customFrames;
  if (!Array.isArray(custom) || custom.length !== count) return auto;

  const minAllowed = continueMode ? Math.min(safeLen - 1, continueFrames) : 0;
  return custom.map((raw, i) => {
    if (raw == null || raw === '') return auto[i];
    const num = Number(raw);
    if (!Number.isFinite(num)) return auto[i];
    let idx = Math.round(num);
    if (idx < 0) idx = safeLen + idx;
    return Math.max(minAllowed, Math.min(safeLen - 1, idx));
  });
}

export function h3KeyframeRole(frameIdx: number, length: number, continueMode = false): string {
  if (!continueMode && frameIdx === 0) return '首帧';
  if (frameIdx === length - 1) return '尾帧';
  return '关键帧';
}

export function moveListItem<T>(items: T[], index: number, delta: number): T[] {
  const target = index + delta;
  if (index < 0 || index >= items.length || target < 0 || target >= items.length) {
    return items;
  }
  const next = [...items];
  [next[index], next[target]] = [next[target], next[index]];
  return next;
}

export interface H3KeyframeDraft {
  image: string;
  frame_idx?: number | null;
}

export interface SeedVR2VideoProfilePreset {
  id: 'low_vram' | 'balanced' | 'high_quality';
  title: string;
  subtitle: string;
  badge: string;
  values: {
    upscale_mode: 'max_dim';
    upscale_max_dimension: number;
    seedvr2_model: string;
    color_correction_method: string;
    seedvr2_temporal_size: number;
    seedvr2_tile_size: number;
    video_crf: string;
  };
}

export const SEEDVR2_VIDEO_PROFILES: SeedVR2VideoProfilePreset[] = [
  {
    id: 'low_vram',
    title: '低显存省心',
    subtitle: '720p · 3B INT8 · 时序 16 · 分块 384',
    badge: 'T4 / L4 保稳',
    values: {
      upscale_mode: 'max_dim',
      upscale_max_dimension: 1280,
      seedvr2_model: 'seedvr2_3b_int8_convrot.safetensors',
      color_correction_method: 'lab',
      seedvr2_temporal_size: 16,
      seedvr2_tile_size: 384,
      video_crf: '15',
    },
  },
  {
    id: 'balanced',
    title: '均衡高清（推荐）',
    subtitle: '1080p · 3B INT8 · 时序 32 · 分块 512',
    badge: 'L4 24GB 推荐',
    values: {
      upscale_mode: 'max_dim',
      upscale_max_dimension: 1920,
      seedvr2_model: 'seedvr2_3b_int8_convrot.safetensors',
      color_correction_method: 'lab',
      seedvr2_temporal_size: 32,
      seedvr2_tile_size: 512,
      video_crf: '15',
    },
  },
  {
    id: 'high_quality',
    title: '高画质锐化',
    subtitle: '2K · 7B Sharp INT8 · 时序 64 · CRF 12',
    badge: 'A100 / H100',
    values: {
      upscale_mode: 'max_dim',
      upscale_max_dimension: 2560,
      seedvr2_model: 'seedvr2_7b_sharp_int8_convrot.safetensors',
      color_correction_method: 'wavelet',
      seedvr2_temporal_size: 64,
      seedvr2_tile_size: 768,
      video_crf: '12',
    },
  },
];
