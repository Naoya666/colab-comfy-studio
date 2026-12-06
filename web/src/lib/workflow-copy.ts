/** Display names for stable workflow keys. Keys themselves are never renamed. */

type WorkflowLike = {
  id?: string;
  workflow_key?: string;
  model_id?: string;
  state?: string;
  active?: boolean;
  title?: string;
  description?: string;
  manifest?: {
    title?: string;
    description?: string;
    parameters?: unknown;
  } | null;
};

export const UPSCALE_WORKFLOW_KEYS = [
  'upscale-fast',
  'moss-image-refine',
  'seedvr2-upscale',
] as const;

const UPSCALE_KEY_SET = new Set<string>(UPSCALE_WORKFLOW_KEYS);

const FAMILY: Record<string, { title: string; usage: string }> = {
  'demo-mock': {
    title: '离线演示',
    usage: '不连接 Google、不扣费，只用来熟悉界面。生成的是示例图，不是真实作品。',
  },
  'krea2-moss-dual-t2i': {
    title: 'Krea-2 + MOSS 文生图',
    usage: '先用 Krea-2 快速构图，再用 MOSS 精修。适合要胶片或写实质感的图片，不用上传参考图。',
  },
  'moss-image-sft-t2i': {
    title: 'MOSS 文生图',
    usage: '只用文字生成一张图，不需要参考图。',
  },
  'minimax-h3-i2v': {
    title: '图生视频（首帧）',
    usage: '上传一张首帧图，生成带声音的短视频。尾帧可以不传。',
  },
  'minimax-h3-ref2v': {
    title: '多参考图生视频',
    usage: '上传参考图锁定人物和画风，生成带声音的短视频。至少需要第一张参考图。',
  },
  'upscale-fast': {
    title: '极速像素超分',
    usage: '纯超分模型快速放大（含写实与二次元专用模型），100% 忠实原图不改脸，T4 即可稳出 4K。',
  },
  'moss-image-refine': {
    title: 'MOSS AI 超分精修',
    usage: '可选写实/二次元超分前置 + MOSS-Image SFT 分块精修与 LAB 锁色，适合补高频质感与皮肤细节。',
  },
  'seedvr2-upscale': {
    title: 'SeedVR2 扩散超分修复',
    usage: '免提示词单步扩散重建，专攻模糊图、压缩伪影与细节修复，支持 3B / 7B 档位按需下载切换。',
  },
};

function readable(value: unknown): string {
  const text = typeof value === 'string' ? value.trim() : '';
  if (!text || /^[a-z0-9_.-]+$/i.test(text)) return '';
  return text;
}

export function workflowTitle(workflow: WorkflowLike): string {
  return readable(workflow.manifest?.title) || readable(workflow.title) || FAMILY[workflow.workflow_key || '']?.title || workflow.workflow_key || '未命名工作流';
}

export function workflowUsage(workflow: WorkflowLike): string {
  return readable(workflow.manifest?.description) || readable(workflow.description) || FAMILY[workflow.workflow_key || '']?.usage || '';
}

export function workflowSearchText(workflow: WorkflowLike & { model_id?: string }): string {
  return [workflowTitle(workflow), workflowUsage(workflow), workflow.workflow_key, workflow.model_id].filter(Boolean).join(' ');
}

export function isUpscaleRefineWorkflow(workflow?: WorkflowLike | null): boolean {
  if (!workflow) return false;
  const key = (workflow.workflow_key || '').trim().toLowerCase();
  if (UPSCALE_KEY_SET.has(key)) return true;
  const combined = `${key} ${workflow.manifest?.title || ''} ${workflow.title || ''}`.toLowerCase();
  return /(upscale|refine|seedvr2|超分|精修)/.test(combined);
}

export function pickPreferredUpscaleWorkflow<T extends WorkflowLike>(
  workflows: T[],
  activeWorkflow?: T | null,
): T | null {
  const published = workflows.filter((wf) => wf.state === 'published' && isUpscaleRefineWorkflow(wf));
  if (!published.length) return null;
  if (activeWorkflow && published.some((wf) => wf.id && wf.id === activeWorkflow.id)) {
    return published.find((wf) => wf.id === activeWorkflow.id) || null;
  }
  for (const preferredKey of UPSCALE_WORKFLOW_KEYS) {
    const activeMatch = published.find((wf) => wf.workflow_key === preferredKey && wf.active);
    if (activeMatch) return activeMatch;
    const anyMatch = published.find((wf) => wf.workflow_key === preferredKey);
    if (anyMatch) return anyMatch;
  }
  return published.find((wf) => wf.active) || published[0] || null;
}

export function manifestImageParams(manifest?: { parameters?: unknown } | null): Array<Record<string, unknown>> {
  if (!manifest || !manifest.parameters) return [];
  const raw = Array.isArray(manifest.parameters)
    ? manifest.parameters
    : Object.values(manifest.parameters as Record<string, unknown>);
  return raw.filter((item): item is Record<string, unknown> => (
    Boolean(item) && typeof item === 'object' && String((item as { type?: unknown }).type) === 'image'
  ));
}

export function defaultPreserveOriginalImages(manifest?: { parameters?: unknown } | null): boolean {
  const imageParams = manifestImageParams(manifest);
  if (!imageParams.length) return false;
  if (imageParams.some((param) => param.preserve_original === true)) return true;
  if (imageParams.every((param) => param.preserve_original === false)) return false;
  // Standard i2i / upscale workflows without an explicit downscale max_edge default to lossless original upload.
  return imageParams.some((param) => typeof param.max_edge !== 'number');
}
