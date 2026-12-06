import type { GpuManifest, GpuWorkflow } from './gpu-api';
import { workflowTitle } from './workflow-copy';

export type ImageActionMode = 'reference' | 'upscale' | 'reverse';

export const IMAGE_ACTION_MODE_KEY = 'studio-gallery-image-action-mode';

const REVERSIBLE_IMAGE_MIMES = new Set([
  'image/png',
  'image/jpeg',
  'image/webp',
  'image/gif',
  'image/bmp',
]);

export function isReversibleImageMime(mime?: string | null): boolean {
  if (!mime) return false;
  return REVERSIBLE_IMAGE_MIMES.has(mime.trim().toLowerCase());
}

export function loadImageActionMode(storage?: Pick<Storage, 'getItem'> | null): ImageActionMode {
  try {
    const store = storage === undefined
      ? (typeof localStorage !== 'undefined' ? localStorage : null)
      : storage;
    const saved = store?.getItem(IMAGE_ACTION_MODE_KEY);
    if (saved === 'reverse' || saved === 'upscale') return saved;
    return 'reference';
  } catch {
    return 'reference';
  }
}

export function saveImageActionMode(
  mode: ImageActionMode,
  storage?: Pick<Storage, 'setItem'> | null,
): void {
  try {
    const store = storage === undefined
      ? (typeof localStorage !== 'undefined' ? localStorage : null)
      : storage;
    store?.setItem(IMAGE_ACTION_MODE_KEY, mode);
  } catch {
    // Ignore restricted storage environments.
  }
}

export function imageActionButtonLabel(
  mode: ImageActionMode,
  options?: { busy?: boolean },
): string {
  if (mode === 'reverse') {
    return options?.busy ? '准备反推…' : '用作反推图';
  }
  if (mode === 'upscale') {
    return options?.busy ? '准备超分…' : '送去超分/精修';
  }
  return options?.busy ? '导入中…' : '用作参考图';
}

export function manifestSupportsReferenceInput(manifest?: GpuManifest | null): boolean {
  if (!manifest) return false;
  const declaration = manifest.assets as { required?: unknown[]; optional?: unknown[] } | undefined;
  if (declaration?.required?.length || declaration?.optional?.length) return true;
  const params = Array.isArray(manifest.parameters)
    ? manifest.parameters
    : Object.values(manifest.parameters || {});
  return params.some((p) => ['image', 'video', 'file', 'audio'].includes(String(p.type)) || p.widget === 'file');
}

export type ReferenceWorkflowSupport =
  | { supported: true }
  | { supported: false; reason: 'no_workflow' | 'manifest_loading' | 'unsupported_workflow'; message: string };

export function evaluateReferenceWorkflowSupport(
  activeWorkflow: Pick<GpuWorkflow, 'workflow_key' | 'workflow_version' | 'manifest'> | null | undefined,
  manifest: GpuManifest | null | undefined,
): ReferenceWorkflowSupport {
  if (!activeWorkflow) {
    return {
      supported: false,
      reason: 'no_workflow',
      message: '当前未选择创作工作流，无法用作参考图；请先在「创作」页选择支持图片输入的工作流，或切换为「用作反推图」。',
    };
  }
  const effectiveManifest = manifest ?? activeWorkflow.manifest ?? null;
  if (!effectiveManifest) {
    return {
      supported: false,
      reason: 'manifest_loading',
      message: '当前工作流参数仍在加载中，请稍后再试；或切换为「用作反推图」。',
    };
  }
  if (!manifestSupportsReferenceInput(effectiveManifest)) {
    const label = workflowTitle(activeWorkflow as GpuWorkflow) || activeWorkflow.workflow_key;
    return {
      supported: false,
      reason: 'unsupported_workflow',
      message: `当前工作流「${label}」不支持图片输入，无法用作参考图；请先在「创作」页切换至支持参考图的工作流，或改用「用作反推图」。`,
    };
  }
  return { supported: true };
}
