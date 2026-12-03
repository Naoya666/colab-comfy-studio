/** Pure semantic summary extractor for ComfyUI workflows (API prompt + visual graph) and A1111/Forge parameters. */
import type { ExtractedWorkflow } from './png-workflow';

export type ModelChipRole = 'checkpoint' | 'unet' | 'lora' | 'vae' | 'clip' | 'controlnet' | 'upscale' | 'other';

export interface WorkflowModelChip {
  role: ModelChipRole;
  roleLabel: string;
  name: string;
  strength?: number;
  strengthClip?: number;
  inactive?: boolean;
}

export interface WorkflowParamChip {
  key: 'size' | 'steps' | 'cfg' | 'guidance' | 'sampler' | 'scheduler' | 'seed' | 'denoise' | 'hires';
  label: string;
  value: string;
  note?: string;
}

export interface WorkflowPromptBlock {
  label?: string;
  text: string;
}

export interface WorkflowInspectionSummary {
  kind: 'comfyui' | 'a1111';
  kindLabel: string;
  nodeCount: number;
  visualNodeCount?: number;
  promptNodeCount?: number;
  imageWidth?: number;
  imageHeight?: number;
  fileSize?: number;
  models: WorkflowModelChip[];
  params: WorkflowParamChip[];
  positivePrompts: WorkflowPromptBlock[];
  negativePrompts: WorkflowPromptBlock[];
  nodeTypes: string[];
  hasWorkflowJson: boolean;
  hasPromptJson: boolean;
  hasParametersText: boolean;
}

type JsonObj = Record<string, unknown>;
type ApiNode = { class_type: string; inputs: JsonObj; _meta?: JsonObj };
type ApiGraph = Record<string, ApiNode>;
type VisualNode = {
  id: number | string;
  type: string;
  title?: string;
  mode?: number;
  inputs?: Array<{ name?: string; link?: number | string | null }>;
  outputs?: Array<{ name?: string; links?: Array<number | string> | null }>;
  widgets_values?: unknown;
  properties?: JsonObj;
};

const IGNORED_REFS = new Set(['', 'none', 'none.safetensors', 'disabled', 'null', 'undefined']);
const WEIGHT_FILE_RE = /\.(?:safetensors|ckpt|pt|pth|bin|gguf|onnx)$/i;

const ROLE_LABELS: Record<ModelChipRole, string> = {
  checkpoint: '底模',
  unet: '底模',
  lora: 'LoRA',
  vae: 'VAE',
  clip: 'CLIP',
  controlnet: 'ControlNet',
  upscale: '放大模型',
  other: '模型',
};

const ROLE_ORDER: Record<ModelChipRole, number> = {
  checkpoint: 0,
  unet: 1,
  lora: 2,
  vae: 3,
  clip: 4,
  controlnet: 5,
  upscale: 6,
  other: 7,
};

const MODEL_FIELD_RULES: Record<string, Array<{ field: string; role: ModelChipRole }>> = {
  CheckpointLoaderSimple: [{ field: 'ckpt_name', role: 'checkpoint' }],
  CheckpointLoader: [{ field: 'ckpt_name', role: 'checkpoint' }],
  'Checkpoint Loader with Name (Image Saver)': [{ field: 'ckpt_name', role: 'checkpoint' }],
  ImageOnlyCheckpointLoader: [{ field: 'ckpt_name', role: 'checkpoint' }],
  UNETLoader: [{ field: 'unet_name', role: 'unet' }],
  'UNet loader with Name (Image Saver)': [{ field: 'unet_name', role: 'unet' }],
  DiffusionModelLoader: [{ field: 'unet_name', role: 'unet' }],
  UnetLoaderGGUF: [{ field: 'unet_name', role: 'unet' }],
  SeedVR2LoadDiTModel: [{ field: 'model', role: 'unet' }],
  VAELoader: [{ field: 'vae_name', role: 'vae' }],
  SeedVR2LoadVAEModel: [{ field: 'model', role: 'vae' }],
  CLIPLoader: [{ field: 'clip_name', role: 'clip' }],
  DualCLIPLoader: [
    { field: 'clip_name1', role: 'clip' },
    { field: 'clip_name2', role: 'clip' },
  ],
  TripleCLIPLoader: [
    { field: 'clip_name1', role: 'clip' },
    { field: 'clip_name2', role: 'clip' },
    { field: 'clip_name3', role: 'clip' },
  ],
  QuadrupleCLIPLoader: [
    { field: 'clip_name1', role: 'clip' },
    { field: 'clip_name2', role: 'clip' },
    { field: 'clip_name3', role: 'clip' },
    { field: 'clip_name4', role: 'clip' },
  ],
  CLIPVisionLoader: [{ field: 'clip_name', role: 'clip' }],
  ControlNetLoader: [{ field: 'control_net_name', role: 'controlnet' }],
  DiffControlNetLoader: [{ field: 'control_net_name', role: 'controlnet' }],
  UpscaleModelLoader: [{ field: 'model_name', role: 'upscale' }],
  'CR Upscale Image': [{ field: 'upscale_model', role: 'upscale' }],
};

const VISUAL_WIDGET_ORDER: Record<string, string[]> = {
  CheckpointLoaderSimple: ['ckpt_name'],
  CheckpointLoader: ['config_name', 'ckpt_name'],
  'Checkpoint Loader with Name (Image Saver)': ['ckpt_name'],
  ImageOnlyCheckpointLoader: ['ckpt_name'],
  LoraLoader: ['lora_name', 'strength_model', 'strength_clip'],
  LoraLoaderModelOnly: ['lora_name', 'strength_model'],
  'Lora Loader Stack (rgthree)': [
    'lora_01', 'strength_01', 'lora_02', 'strength_02',
    'lora_03', 'strength_03', 'lora_04', 'strength_04',
  ],
  'CR LoRA Stack': [
    'switch_1', 'lora_name_1', 'model_weight_1', 'clip_weight_1',
    'switch_2', 'lora_name_2', 'model_weight_2', 'clip_weight_2',
    'switch_3', 'lora_name_3', 'model_weight_3', 'clip_weight_3',
  ],
  VAELoader: ['vae_name'],
  UNETLoader: ['unet_name', 'weight_dtype'],
  'UNet loader with Name (Image Saver)': ['unet_name', 'weight_dtype'],
  DiffusionModelLoader: ['unet_name', 'weight_dtype'],
  UnetLoaderGGUF: ['unet_name'],
  CLIPLoader: ['clip_name', 'type', 'device'],
  DualCLIPLoader: ['clip_name1', 'clip_name2', 'type', 'device'],
  TripleCLIPLoader: ['clip_name1', 'clip_name2', 'clip_name3'],
  QuadrupleCLIPLoader: ['clip_name1', 'clip_name2', 'clip_name3', 'clip_name4'],
  CLIPVisionLoader: ['clip_name'],
  ControlNetLoader: ['control_net_name'],
  DiffControlNetLoader: ['control_net_name'],
  UpscaleModelLoader: ['model_name'],
  SeedVR2LoadDiTModel: ['model'],
  SeedVR2LoadVAEModel: ['model'],
};

const SAMPLER_CLASSES = new Set([
  'KSampler',
  'KSamplerAdvanced',
  'SamplerCustom',
  'SamplerCustomAdvanced',
  'KSampler (Efficient)',
  'KSampler (Inspire)',
  'KSamplerSelect',
]);

const LATENT_SIZE_CLASSES = new Set([
  'EmptyLatentImage',
  'EmptySD3LatentImage',
  'EmptyFlux2LatentImage',
  'EmptyHunyuanLatentVideo',
  'EmptyLTXVLatentVideo',
  'EmptyMochiLatentVideo',
  'EmptyWanLatentVideo',
  'EmptyCogVideoLatentVideo',
  'EmptyCosmosLatentVideo',
]);

const CONDITIONING_PASSTHROUGH_INPUTS = [
  'conditioning',
  'conditioning_1',
  'conditioning_2',
  'conditioning_to',
  'conditioning_from',
  'positive',
  'negative',
  'cond',
  'cond1',
  'cond2',
  'input',
  'anything',
  'on_true',
  'on_false',
];

const TEXT_FIELD_CANDIDATES = [
  'text',
  'prompt',
  'text_g',
  'text_l',
  'clip_l',
  't5xxl',
  'positive',
  'negative',
  'string',
  'value',
];

const PRIMITIVE_SCALAR_CLASSES = new Set([
  'PrimitiveNode',
  'PrimitiveInt',
  'PrimitiveFloat',
  'PrimitiveString',
  'PrimitiveStringMultiline',
  'PrimitiveBoolean',
  'INTConstant',
  'FloatConstant',
  'StringConstant',
  'Text Multiline',
  'CR Text',
  'BasicText',
  'String',
  'Reroute',
  'Reroute (rgthree)',
]);

const SWITCH_CLASSES = new Set([
  'ComfySwitchNode',
  'Switch',
  'ImpactSwitch',
  'Switch any [Crystools]',
  'Any Switch (rgthree)',
]);

function isObj(value: unknown): value is JsonObj {
  return Boolean(value && typeof value === 'object' && !Array.isArray(value));
}

function isLinkRef(value: unknown): value is [string | number, number] {
  return (
    Array.isArray(value)
    && value.length === 2
    && (typeof value[0] === 'string' || typeof value[0] === 'number')
    && typeof value[1] === 'number'
  );
}

function cleanRef(value: unknown): string {
  if (typeof value !== 'string') return '';
  const trimmed = value.trim();
  if (IGNORED_REFS.has(trimmed.toLowerCase())) return '';
  return trimmed;
}

function finiteNumber(value: unknown): number | undefined {
  if (typeof value === 'number' && Number.isFinite(value)) return value;
  if (typeof value === 'string' && value.trim() !== '') {
    const n = Number(value);
    if (Number.isFinite(n)) return n;
  }
  return undefined;
}

function formatNumber(n: number): string {
  if (Number.isInteger(n)) return String(n);
  return String(Number(n.toFixed(4)));
}

function normalizeApiGraph(raw: unknown): ApiGraph | null {
  if (!isObj(raw)) return null;
  const out: ApiGraph = {};
  let count = 0;
  for (const [id, node] of Object.entries(raw)) {
    if (isObj(node) && typeof node.class_type === 'string' && isObj(node.inputs)) {
      out[id] = {
        class_type: node.class_type,
        inputs: node.inputs,
        _meta: isObj(node._meta) ? node._meta : undefined,
      };
      count += 1;
    }
  }
  return count > 0 ? out : null;
}

function getVisualNodes(raw: unknown): VisualNode[] {
  if (!isObj(raw) || !Array.isArray(raw.nodes)) return [];
  return raw.nodes.filter(
    (node): node is VisualNode =>
      isObj(node) && (typeof node.id === 'number' || typeof node.id === 'string') && typeof node.type === 'string',
  );
}

function isVisualInactive(node?: VisualNode): boolean {
  return Boolean(node && (node.mode === 2 || node.mode === 4));
}

function resolveSwitchInput(graph: ApiGraph, node: ApiNode, visited: Set<string>): unknown {
  const inputs = node.inputs;
  const switchRaw = inputs.switch ?? inputs.boolean ?? inputs.condition;
  const switchVal = resolveScalar(graph, switchRaw, visited);
  if (typeof switchVal === 'boolean') {
    return switchVal ? inputs.on_true : inputs.on_false;
  }
  const selectRaw = inputs.select ?? inputs.index;
  const selectVal = finiteNumber(resolveScalar(graph, selectRaw, visited));
  if (selectVal !== undefined) {
    const candidates = [
      inputs[`input${selectVal}`],
      inputs[`input_${selectVal}`],
      inputs[`in${selectVal}`],
      inputs[`any_${selectVal}`],
    ];
    for (const candidate of candidates) {
      if (candidate !== undefined) return candidate;
    }
  }
  return undefined;
}

function resolveScalar(graph: ApiGraph, value: unknown, visited = new Set<string>()): string | number | boolean | undefined {
  if (typeof value === 'string' || typeof value === 'boolean') return value;
  if (typeof value === 'number') return Number.isFinite(value) ? value : undefined;
  if (!isLinkRef(value)) return undefined;

  const targetId = String(value[0]);
  if (visited.has(targetId)) return undefined;
  const target = graph[targetId];
  if (!target) return undefined;

  const nextVisited = new Set(visited);
  nextVisited.add(targetId);

  if (SWITCH_CLASSES.has(target.class_type)) {
    const selected = resolveSwitchInput(graph, target, nextVisited);
    if (selected !== undefined) {
      return resolveScalar(graph, selected, nextVisited);
    }
    return undefined;
  }

  if (
    PRIMITIVE_SCALAR_CLASSES.has(target.class_type)
    || /primitive|constant|reroute|multiline|string/i.test(target.class_type)
  ) {
    const inputs = target.inputs;
    for (const key of ['value', 'text', 'string', 'int', 'float', 'boolean', 'seed', 'noise_seed', 'steps', 'cfg', 'sampler_name', 'scheduler']) {
      if (key in inputs) {
        const resolved = resolveScalar(graph, inputs[key], nextVisited);
        if (resolved !== undefined) return resolved;
      }
    }
    const keys = Object.keys(inputs);
    if (keys.length === 1) {
      return resolveScalar(graph, inputs[keys[0]], nextVisited);
    }
  }

  // Dedicated sampler/scheduler/seed provider nodes
  if (target.class_type === 'KSamplerSelect' && 'sampler_name' in target.inputs) {
    return resolveScalar(graph, target.inputs.sampler_name, nextVisited);
  }
  if (target.class_type === 'RandomNoise' && 'noise_seed' in target.inputs) {
    return resolveScalar(graph, target.inputs.noise_seed, nextVisited);
  }
  if (target.class_type === 'Seed (rgthree)' && 'seed' in target.inputs) {
    return resolveScalar(graph, target.inputs.seed, nextVisited);
  }
  if (target.class_type === 'BasicScheduler') {
    if ('steps' in target.inputs) return resolveScalar(graph, target.inputs.steps, nextVisited);
  }

  return undefined;
}

function guessModelRole(nodeType: string, field = '', ref = ''): ModelChipRole {
  const haystack = `${nodeType} ${field}`.toLowerCase();
  const refLower = ref.replace(/\\/g, '/').toLowerCase();
  if (haystack.includes('lora') || refLower.includes('/loras/') || refLower.includes('lora')) return 'lora';
  if (haystack.includes('controlnet') || haystack.includes('control_net') || refLower.includes('controlnet')) return 'controlnet';
  if (haystack.includes('vae') || refLower.includes('/vae/') || refLower.includes('vae')) return 'vae';
  if (haystack.includes('clip') || haystack.includes('text_encoder') || haystack.includes('t5') || haystack.includes('qwen')) return 'clip';
  if (haystack.includes('upscale') || refLower.includes('upscale')) return 'upscale';
  if (haystack.includes('checkpoint') || haystack.includes('ckpt')) return 'checkpoint';
  if (haystack.includes('unet') || haystack.includes('diffusion') || haystack.includes('dit')) return 'unet';
  return 'other';
}

function addModelChip(list: WorkflowModelChip[], seen: Set<string>, chip: WorkflowModelChip) {
  const cleanName = chip.name.trim();
  if (!cleanName || IGNORED_REFS.has(cleanName.toLowerCase())) return;
  const sig = `${chip.role}::${cleanName}::${chip.strength ?? ''}::${chip.strengthClip ?? ''}::${chip.inactive ? '1' : '0'}`;
  if (seen.has(sig)) return;
  seen.add(sig);
  list.push({ ...chip, name: cleanName });
}

function extractModelsFromApiNode(
  node: ApiNode,
  graph: ApiGraph,
  inactive: boolean,
  list: WorkflowModelChip[],
  seen: Set<string>,
) {
  const cls = node.class_type;
  const inputs = node.inputs;

  // Explicit single/multi-field rules
  const rules = MODEL_FIELD_RULES[cls];
  if (rules) {
    for (const rule of rules) {
      const name = cleanRef(resolveScalar(graph, inputs[rule.field]));
      if (name) {
        addModelChip(list, seen, {
          role: rule.role,
          roleLabel: ROLE_LABELS[rule.role],
          name,
          inactive,
        });
      }
    }
    return;
  }

  // Standard LoRA loaders
  if (cls === 'LoraLoader' || cls === 'LoraLoaderModelOnly') {
    const name = cleanRef(resolveScalar(graph, inputs.lora_name));
    if (!name) return;
    const sm = finiteNumber(resolveScalar(graph, inputs.strength_model));
    const sc = cls === 'LoraLoader' ? finiteNumber(resolveScalar(graph, inputs.strength_clip)) : undefined;
    const zeroStrength = sm === 0 && (sc === undefined || sc === 0);
    addModelChip(list, seen, {
      role: 'lora',
      roleLabel: 'LoRA',
      name,
      strength: sm,
      strengthClip: sc !== undefined && sc !== sm ? sc : undefined,
      inactive: inactive || zeroStrength,
    });
    return;
  }

  // rgthree Power Lora Loader
  if (cls === 'Power Lora Loader (rgthree)' || cls === 'Power Lora Loader') {
    for (const [k, v] of Object.entries(inputs)) {
      if (!/^lora_/i.test(k) || !isObj(v)) continue;
      const name = cleanRef(v.lora);
      if (!name) continue;
      const on = v.on !== false;
      const strength = finiteNumber(v.strength);
      const strengthTwo = finiteNumber(v.strengthTwo);
      addModelChip(list, seen, {
        role: 'lora',
        roleLabel: 'LoRA',
        name,
        strength,
        strengthClip: strengthTwo !== undefined && strengthTwo !== strength ? strengthTwo : undefined,
        inactive: inactive || !on || (strength === 0 && (strengthTwo === undefined || strengthTwo === 0)),
      });
    }
    return;
  }

  // rgthree Lora Loader Stack
  if (cls === 'Lora Loader Stack (rgthree)') {
    for (let i = 1; i <= 4; i++) {
      const suffix = String(i).padStart(2, '0');
      const name = cleanRef(resolveScalar(graph, inputs[`lora_${suffix}`]));
      if (!name) continue;
      const strength = finiteNumber(resolveScalar(graph, inputs[`strength_${suffix}`]));
      addModelChip(list, seen, {
        role: 'lora',
        roleLabel: 'LoRA',
        name,
        strength,
        inactive: inactive || strength === 0,
      });
    }
    return;
  }

  // CR LoRA Stack
  if (cls === 'CR LoRA Stack') {
    for (let i = 1; i <= 3; i++) {
      const sw = String(resolveScalar(graph, inputs[`switch_${i}`]) ?? 'On').toLowerCase();
      const name = cleanRef(resolveScalar(graph, inputs[`lora_name_${i}`]));
      if (!name) continue;
      const sm = finiteNumber(resolveScalar(graph, inputs[`model_weight_${i}`]));
      const sc = finiteNumber(resolveScalar(graph, inputs[`clip_weight_${i}`]));
      addModelChip(list, seen, {
        role: 'lora',
        roleLabel: 'LoRA',
        name,
        strength: sm,
        strengthClip: sc !== undefined && sc !== sm ? sc : undefined,
        inactive: inactive || sw === 'off' || (sm === 0 && (sc === undefined || sc === 0)),
      });
    }
    return;
  }

  // LoraManager nodes
  if (cls === 'Lora Loader (LoraManager)' || cls === 'Lora Stacker (LoraManager)') {
    const loras = inputs.loras;
    const arr = Array.isArray(loras) ? loras : isObj(loras) && Array.isArray(loras.__value__) ? loras.__value__ : [];
    for (const entry of arr) {
      if (!isObj(entry)) continue;
      const name = cleanRef(entry.name);
      if (!name) continue;
      const active = entry.active !== false;
      const sm = finiteNumber(entry.strength);
      const sc = finiteNumber(entry.clipStrength);
      addModelChip(list, seen, {
        role: 'lora',
        roleLabel: 'LoRA',
        name,
        strength: sm,
        strengthClip: sc !== undefined && sc !== sm ? sc : undefined,
        inactive: inactive || !active || (sm === 0 && (sc === undefined || sc === 0)),
      });
    }
    return;
  }

  // Generic fallback for custom loader nodes containing weight filenames in scalar inputs
  if (/load|lora|ckpt|checkpoint|unet|diffusion|vae|clip|controlnet|upscale|gguf|model/i.test(cls)) {
    for (const [field, rawVal] of Object.entries(inputs)) {
      const resolved = resolveScalar(graph, rawVal);
      if (typeof resolved !== 'string') continue;
      const name = cleanRef(resolved);
      if (!name || /^https?:\/\//i.test(name) || !WEIGHT_FILE_RE.test(name)) continue;
      const role = guessModelRole(cls, field, name);
      const strength = role === 'lora' ? finiteNumber(resolveScalar(graph, inputs.strength_model ?? inputs.strength)) : undefined;
      addModelChip(list, seen, {
        role,
        roleLabel: ROLE_LABELS[role],
        name,
        strength,
        inactive: inactive || (role === 'lora' && strength === 0),
      });
    }
  }
}

function extractModelsFromVisualNode(
  node: VisualNode,
  list: WorkflowModelChip[],
  seen: Set<string>,
) {
  const widgets = Array.isArray(node.widgets_values) ? node.widgets_values : [];
  const inactive = isVisualInactive(node);
  const cls = node.type;

  // Power Lora Loader (rgthree) stores { on, lora, strength, strengthTwo } objects inside widgets_values
  if (cls === 'Power Lora Loader (rgthree)' || cls === 'Power Lora Loader') {
    for (const item of widgets) {
      if (!isObj(item)) continue;
      const name = cleanRef(item.lora);
      if (!name) continue;
      const on = item.on !== false;
      const strength = finiteNumber(item.strength);
      const strengthTwo = finiteNumber(item.strengthTwo);
      addModelChip(list, seen, {
        role: 'lora',
        roleLabel: 'LoRA',
        name,
        strength,
        strengthClip: strengthTwo !== undefined && strengthTwo !== strength ? strengthTwo : undefined,
        inactive: inactive || !on || (strength === 0 && (strengthTwo === undefined || strengthTwo === 0)),
      });
    }
    return;
  }

  const order = VISUAL_WIDGET_ORDER[cls];
  if (order) {
    const map: JsonObj = {};
    order.forEach((field, idx) => {
      if (idx < widgets.length) map[field] = widgets[idx];
    });
    const fakeNode: ApiNode = { class_type: cls, inputs: map };
    extractModelsFromApiNode(fakeNode, {}, inactive, list, seen);
    return;
  }

  if (/load|lora|ckpt|checkpoint|unet|diffusion|vae|clip|controlnet|upscale|gguf|model/i.test(cls)) {
    for (const item of widgets) {
      if (typeof item !== 'string') continue;
      const name = cleanRef(item);
      if (!name || /^https?:\/\//i.test(name) || !WEIGHT_FILE_RE.test(name)) continue;
      const role = guessModelRole(cls, '', name);
      addModelChip(list, seen, {
        role,
        roleLabel: ROLE_LABELS[role],
        name,
        inactive,
      });
    }
  }
}

function extractLatentSizeFromChain(
  graph: ApiGraph,
  startValue: unknown,
  visited = new Set<string>(),
): { width: number; height: number } | null {
  if (!isLinkRef(startValue)) return null;
  const targetId = String(startValue[0]);
  if (visited.has(targetId)) return null;
  const node = graph[targetId];
  if (!node) return null;
  const nextVisited = new Set(visited);
  nextVisited.add(targetId);

  if (SWITCH_CLASSES.has(node.class_type)) {
    const selected = resolveSwitchInput(graph, node, nextVisited);
    if (selected !== undefined) return extractLatentSizeFromChain(graph, selected, nextVisited);
    return null;
  }

  if (LATENT_SIZE_CLASSES.has(node.class_type) || ('width' in node.inputs && 'height' in node.inputs)) {
    const w = finiteNumber(resolveScalar(graph, node.inputs.width, nextVisited));
    const h = finiteNumber(resolveScalar(graph, node.inputs.height, nextVisited));
    if (w && h && w > 0 && h > 0) {
      return { width: Math.round(w), height: Math.round(h) };
    }
  }

  for (const key of ['latent_image', 'samples', 'latent', 'input', 'anything']) {
    if (key in node.inputs && isLinkRef(node.inputs[key])) {
      const found = extractLatentSizeFromChain(graph, node.inputs[key], nextVisited);
      if (found) return found;
    }
  }
  return null;
}

function findUpstreamNode(
  graph: ApiGraph,
  startValue: unknown,
  predicate: (node: ApiNode) => boolean,
  visited = new Set<string>(),
): ApiNode | null {
  if (!isLinkRef(startValue)) return null;
  const targetId = String(startValue[0]);
  if (visited.has(targetId)) return null;
  const node = graph[targetId];
  if (!node) return null;
  const nextVisited = new Set(visited);
  nextVisited.add(targetId);

  if (predicate(node)) return node;

  if (SWITCH_CLASSES.has(node.class_type)) {
    const selected = resolveSwitchInput(graph, node, nextVisited);
    if (selected !== undefined) return findUpstreamNode(graph, selected, predicate, nextVisited);
  }

  for (const val of Object.values(node.inputs)) {
    if (isLinkRef(val)) {
      const found = findUpstreamNode(graph, val, predicate, nextVisited);
      if (found) return found;
    }
  }
  return null;
}

function collectPromptsFromConditioning(
  graph: ApiGraph,
  startValue: unknown,
  out: string[],
  seenTexts: Set<string>,
  visited = new Set<string>(),
): void {
  if (!isLinkRef(startValue)) return;
  const nodeId = String(startValue[0]);
  if (visited.has(nodeId)) return;
  const node = graph[nodeId];
  if (!node) return;
  const nextVisited = new Set(visited);
  nextVisited.add(nodeId);

  const cls = node.class_type;
  if (cls === 'ConditioningZeroOut') {
    return;
  }

  if (SWITCH_CLASSES.has(cls)) {
    const selected = resolveSwitchInput(graph, node, nextVisited);
    if (selected !== undefined) {
      collectPromptsFromConditioning(graph, selected, out, seenTexts, nextVisited);
      return;
    }
  }

  // Extract text from text-encoding nodes
  const isTextEncoder =
    /textencode|clip.*encode|prompt|text_encode/i.test(cls)
    || ('text' in node.inputs && 'clip' in node.inputs)
    || ('prompt' in node.inputs && 'clip' in node.inputs);

  if (isTextEncoder) {
    const parts: string[] = [];
    for (const field of ['prompt', 'text', 'text_g', 'text_l', 'clip_l', 't5xxl']) {
      if (!(field in node.inputs)) continue;
      const resolved = resolveScalar(graph, node.inputs[field], nextVisited);
      if (typeof resolved === 'string') {
        const trimmed = resolved.trim();
        if (trimmed && !parts.includes(trimmed)) {
          parts.push(trimmed);
        }
      }
    }
    const combined = parts.join('\n').trim();
    if (combined && !seenTexts.has(combined)) {
      seenTexts.add(combined);
      out.push(combined);
    }
    return;
  }

  // Traverse upstream conditioning passthroughs
  for (const field of CONDITIONING_PASSTHROUGH_INPUTS) {
    if (field in node.inputs && isLinkRef(node.inputs[field])) {
      collectPromptsFromConditioning(graph, node.inputs[field], out, seenTexts, nextVisited);
    }
  }
}

function extractVisualPrompts(visualNodes: VisualNode[], linksRaw: unknown): {
  positive: string[];
  negative: string[];
} {
  const byId = new Map<string, VisualNode>();
  for (const node of visualNodes) {
    if (!isVisualInactive(node)) byId.set(String(node.id), node);
  }

  // linkId -> originNodeId
  const linkOrigin = new Map<string, string>();
  if (Array.isArray(linksRaw)) {
    for (const link of linksRaw) {
      if (Array.isArray(link) && link.length >= 4) {
        linkOrigin.set(String(link[0]), String(link[1]));
      }
    }
  }

  const positive: string[] = [];
  const negative: string[] = [];
  const seenPos = new Set<string>();
  const seenNeg = new Set<string>();

  const extractNodeText = (node: VisualNode): string => {
    const widgets = Array.isArray(node.widgets_values) ? node.widgets_values : [];
    const strs = widgets
      .filter((v): v is string => typeof v === 'string' && v.trim().length > 0)
      .map((v) => v.trim());
    return strs.join('\n');
  };

  const traceVisual = (nodeId: string, target: string[], seen: Set<string>, visited = new Set<string>()) => {
    if (visited.has(nodeId)) return;
    const node = byId.get(nodeId);
    if (!node) return;
    visited.add(nodeId);

    if (node.type === 'ConditioningZeroOut') return;
    if (/textencode|clip.*encode|text_encode/i.test(node.type)) {
      const text = extractNodeText(node);
      if (text && !seen.has(text)) {
        seen.add(text);
        target.push(text);
      }
      return;
    }

    for (const slot of node.inputs || []) {
      if (slot.link !== null && slot.link !== undefined) {
        const origin = linkOrigin.get(String(slot.link));
        if (origin) traceVisual(origin, target, seen, visited);
      }
    }
  };

  // First try tracing from sampler/guider nodes
  for (const node of visualNodes) {
    if (isVisualInactive(node)) continue;
    if (!SAMPLER_CLASSES.has(node.type) && !/sampler|guider/i.test(node.type)) continue;
    for (const slot of node.inputs || []) {
      if (slot.link === null || slot.link === undefined) continue;
      const origin = linkOrigin.get(String(slot.link));
      if (!origin) continue;
      const name = String(slot.name || '').toLowerCase();
      if (name === 'positive' || name === 'conditioning' || name === 'cond1') {
        traceVisual(origin, positive, seenPos);
      } else if (name === 'negative' || name === 'cond2') {
        traceVisual(origin, negative, seenNeg);
      }
    }
  }

  // Fallback: inspect text-encode nodes by title/order
  if (!positive.length && !negative.length) {
    const unlabeled: string[] = [];
    for (const node of visualNodes) {
      if (isVisualInactive(node)) continue;
      if (!/textencode|clip.*encode|text_encode/i.test(node.type)) continue;
      const text = extractNodeText(node);
      if (!text) continue;
      const title = String(node.title || '').toLowerCase();
      if (/negative|\bneg\b|反向|负向/.test(title)) {
        if (!seenNeg.has(text)) {
          seenNeg.add(text);
          negative.push(text);
        }
      } else if (/positive|\bpos\b|正向/.test(title)) {
        if (!seenPos.has(text)) {
          seenPos.add(text);
          positive.push(text);
        }
      } else {
        unlabeled.push(text);
      }
    }
    if (!positive.length && unlabeled.length > 0) {
      positive.push(unlabeled[0]);
      if (!negative.length && unlabeled.length > 1) {
        negative.push(unlabeled[1]);
      }
    }
  }

  return { positive, negative };
}

function extractVisualParams(visualNodes: VisualNode[]): {
  size?: { width: number; height: number };
  steps?: number;
  cfg?: number;
  guidance?: number;
  sampler?: string;
  scheduler?: string;
  seed?: number;
  denoise?: number;
} {
  const out: ReturnType<typeof extractVisualParams> = {};
  for (const node of visualNodes) {
    if (isVisualInactive(node)) continue;
    const widgets = Array.isArray(node.widgets_values) ? node.widgets_values : [];
    if (node.type === 'KSampler' && widgets.length >= 6) {
      // Standard ComfyUI KSampler widget order: [seed, control_after_generate, steps, cfg, sampler_name, scheduler, denoise]
      const hasControl = typeof widgets[1] === 'string' && ['fixed', 'increment', 'decrement', 'randomize'].includes(widgets[1]);
      const offset = hasControl ? 1 : 0;
      const seed = finiteNumber(widgets[0]);
      const steps = finiteNumber(widgets[1 + offset]);
      const cfg = finiteNumber(widgets[2 + offset]);
      const sampler = typeof widgets[3 + offset] === 'string' ? widgets[3 + offset] : undefined;
      const scheduler = typeof widgets[4 + offset] === 'string' ? widgets[4 + offset] : undefined;
      const denoise = finiteNumber(widgets[5 + offset]);
      if (out.seed === undefined && seed !== undefined) out.seed = seed;
      if (out.steps === undefined && steps !== undefined) out.steps = steps;
      if (out.cfg === undefined && cfg !== undefined) out.cfg = cfg;
      if (!out.sampler && sampler) out.sampler = sampler;
      if (!out.scheduler && scheduler) out.scheduler = scheduler;
      if (out.denoise === undefined && denoise !== undefined && denoise < 1) out.denoise = denoise;
    } else if (LATENT_SIZE_CLASSES.has(node.type) && widgets.length >= 2) {
      const w = finiteNumber(widgets[0]);
      const h = finiteNumber(widgets[1]);
      if (!out.size && w && h && w > 0 && h > 0) {
        out.size = { width: Math.round(w), height: Math.round(h) };
      }
    } else if (node.type === 'FluxGuidance' && widgets.length >= 1) {
      const g = finiteNumber(widgets[0]);
      if (out.guidance === undefined && g !== undefined) out.guidance = g;
    }
  }
  return out;
}

function parseA1111KeyValues(line: string): Map<string, string> {
  const map = new Map<string, string>();
  let i = 0;
  const len = line.length;
  while (i < len) {
    while (i < len && (line[i] === ',' || line[i] === ' ')) i += 1;
    if (i >= len) break;
    const colon = line.indexOf(':', i);
    if (colon < 0) break;
    const key = line.slice(i, colon).trim();
    i = colon + 1;
    while (i < len && line[i] === ' ') i += 1;
    let value = '';
    if (line[i] === '"') {
      i += 1;
      const start = i;
      while (i < len && line[i] !== '"') i += 1;
      value = line.slice(start, i);
      if (line[i] === '"') i += 1;
      while (i < len && line[i] !== ',') i += 1;
    } else {
      const start = i;
      while (i < len && line[i] !== ',') i += 1;
      value = line.slice(start, i).trim();
    }
    if (key) map.set(key.toLowerCase(), value);
  }
  return map;
}

function summarizeA1111Parameters(
  raw: string,
  meta: { imageWidth?: number; imageHeight?: number; fileSize?: number },
): WorkflowInspectionSummary {
  const normalized = raw.replace(/\r\n/g, '\n').trim();
  const stepsIdx = normalized.search(/\nSteps:\s*/);
  const metaLine = stepsIdx >= 0 ? normalized.slice(stepsIdx + 1).trim() : (normalized.startsWith('Steps:') ? normalized : '');
  const promptPart = stepsIdx >= 0 ? normalized.slice(0, stepsIdx) : (normalized.startsWith('Steps:') ? '' : normalized);

  let positive = '';
  let negative = '';
  const negMatch = promptPart.match(/(?:^|\n)Negative prompt:\s*/);
  if (negMatch && negMatch.index !== undefined) {
    positive = promptPart.slice(0, negMatch.index).trim();
    negative = promptPart.slice(negMatch.index + negMatch[0].length).trim();
  } else {
    positive = promptPart.trim();
  }

  const kv = parseA1111KeyValues(metaLine.replace(/\n+/g, ', '));
  const models: WorkflowModelChip[] = [];
  const seenModels = new Set<string>();

  const modelName = kv.get('model');
  if (modelName) {
    addModelChip(models, seenModels, { role: 'checkpoint', roleLabel: '底模', name: modelName });
  }
  const vaeName = kv.get('vae');
  if (vaeName) {
    addModelChip(models, seenModels, { role: 'vae', roleLabel: 'VAE', name: vaeName });
  }
  const hiresUpscaler = kv.get('hires upscaler');
  if (hiresUpscaler && hiresUpscaler.toLowerCase() !== 'none') {
    addModelChip(models, seenModels, { role: 'upscale', roleLabel: '放大模型', name: hiresUpscaler });
  }

  // Extract inline <lora:name:weight> tags from positive prompt
  const loraTagRe = /<lora:([^:<>]+):([^:<>]+)(?::([^<>]+))?>/gi;
  let match: RegExpExecArray | null;
  while ((match = loraTagRe.exec(positive)) !== null) {
    const name = match[1].trim();
    const sm = finiteNumber(match[2]);
    const sc = finiteNumber(match[3]);
    addModelChip(models, seenModels, {
      role: 'lora',
      roleLabel: 'LoRA',
      name,
      strength: sm,
      strengthClip: sc !== undefined && sc !== sm ? sc : undefined,
      inactive: sm === 0 && (sc === undefined || sc === 0),
    });
  }

  const params: WorkflowParamChip[] = [];
  const sizeVal = kv.get('size');
  if (sizeVal) {
    params.push({ key: 'size', label: 'size', value: sizeVal.replace(/x/i, '×') });
  } else if (meta.imageWidth && meta.imageHeight) {
    params.push({ key: 'size', label: 'size', value: `${meta.imageWidth}×${meta.imageHeight}`, note: '图片尺寸' });
  }
  if (kv.get('steps')) params.push({ key: 'steps', label: 'steps', value: kv.get('steps')! });
  if (kv.get('cfg scale')) params.push({ key: 'cfg', label: 'cfg', value: kv.get('cfg scale')! });
  if (kv.get('sampler')) params.push({ key: 'sampler', label: 'sampler', value: kv.get('sampler')! });
  if (kv.get('schedule type')) params.push({ key: 'scheduler', label: 'scheduler', value: kv.get('schedule type')! });
  if (kv.get('seed')) params.push({ key: 'seed', label: 'seed', value: kv.get('seed')! });
  if (kv.get('denoising strength')) params.push({ key: 'denoise', label: 'denoise', value: kv.get('denoising strength')! });

  return {
    kind: 'a1111',
    kindLabel: 'A1111 / Forge 参数',
    nodeCount: 0,
    imageWidth: meta.imageWidth,
    imageHeight: meta.imageHeight,
    fileSize: meta.fileSize,
    models,
    params,
    positivePrompts: positive ? [{ text: positive }] : [],
    negativePrompts: negative ? [{ text: negative }] : [],
    nodeTypes: [],
    hasWorkflowJson: false,
    hasPromptJson: false,
    hasParametersText: true,
  };
}

/** Build a human-readable inspection summary from an ExtractedWorkflow (ComfyUI PNG/JSON or A1111 PNG). */
export function summarizeExtractedWorkflow(extracted: ExtractedWorkflow): WorkflowInspectionSummary {
  if (!extracted.workflow && !extracted.prompt && extracted.parameters) {
    return summarizeA1111Parameters(extracted.parameters, {
      imageWidth: extracted.image_width,
      imageHeight: extracted.image_height,
      fileSize: extracted.file_size,
    });
  }

  const apiGraph = normalizeApiGraph(extracted.prompt);
  const visualNodes = getVisualNodes(extracted.workflow);
  const visualById = new Map<string, VisualNode>();
  for (const node of visualNodes) {
    visualById.set(String(node.id), node);
  }

  const visualNodeCount = visualNodes.length || undefined;
  const promptNodeCount = apiGraph ? Object.keys(apiGraph).length : undefined;
  const nodeCount = visualNodeCount ?? promptNodeCount ?? extracted.node_count;

  const models: WorkflowModelChip[] = [];
  const seenModels = new Set<string>();

  if (apiGraph) {
    for (const [id, node] of Object.entries(apiGraph)) {
      const inactive = isVisualInactive(visualById.get(id));
      extractModelsFromApiNode(node, apiGraph, inactive, models, seenModels);
    }
  } else {
    for (const node of visualNodes) {
      extractModelsFromVisualNode(node, models, seenModels);
    }
  }

  // Ensure any file hint from model_files that wasn't classified is still surfaced
  const knownNames = new Set(models.map((m) => m.name.toLowerCase()));
  for (const fileHint of extracted.model_files || []) {
    const trimmed = fileHint.trim();
    if (!trimmed || knownNames.has(trimmed.toLowerCase())) continue;
    const role = guessModelRole('', '', trimmed);
    addModelChip(models, seenModels, {
      role,
      roleLabel: ROLE_LABELS[role],
      name: trimmed,
    });
  }

  models.sort((a, b) => {
    const roleDiff = ROLE_ORDER[a.role] - ROLE_ORDER[b.role];
    if (roleDiff !== 0) return roleDiff;
    if (Boolean(a.inactive) !== Boolean(b.inactive)) return a.inactive ? 1 : -1;
    return 0;
  });

  // Extract generation parameters & prompts
  let size: { width: number; height: number } | null = null;
  let steps: number | undefined;
  let cfg: number | undefined;
  let guidance: number | undefined;
  let sampler: string | undefined;
  let scheduler: string | undefined;
  let seed: number | undefined;
  let denoise: number | undefined;

  const positiveTexts: string[] = [];
  const negativeTexts: string[] = [];
  const seenPos = new Set<string>();
  const seenNeg = new Set<string>();

  if (apiGraph) {
    const entries = Object.entries(apiGraph);

    // Prioritize primary sampling nodes (KSampler / SamplerCustom* / CFGGuider) over Detailer passes
    const samplers = entries
      .filter(([, node]) => SAMPLER_CLASSES.has(node.class_type) || /ksampler|samplercustom/i.test(node.class_type))
      .sort((a, b) => {
        const score = (cls: string) =>
          cls === 'KSampler' || cls === 'KSamplerAdvanced' || cls === 'SamplerCustomAdvanced' || cls === 'SamplerCustom'
            ? 0
            : /detailer/i.test(cls)
              ? 2
              : 1;
        return score(a[1].class_type) - score(b[1].class_type);
      });

    for (const [, node] of samplers) {
      const inputs = node.inputs;
      if (steps === undefined) {
        const s = finiteNumber(resolveScalar(apiGraph, inputs.steps));
        if (s !== undefined) steps = s;
        else if (isLinkRef(inputs.sigmas)) {
          const schedNode = findUpstreamNode(apiGraph, inputs.sigmas, (n) => 'steps' in n.inputs);
          if (schedNode) steps = finiteNumber(resolveScalar(apiGraph, schedNode.inputs.steps));
        }
      }
      if (cfg === undefined) {
        const c = finiteNumber(resolveScalar(apiGraph, inputs.cfg));
        if (c !== undefined) cfg = c;
        else if (isLinkRef(inputs.guider)) {
          const guiderNode = findUpstreamNode(apiGraph, inputs.guider, (n) => 'cfg' in n.inputs);
          if (guiderNode) cfg = finiteNumber(resolveScalar(apiGraph, guiderNode.inputs.cfg));
        }
      }
      if (!sampler) {
        const s = resolveScalar(apiGraph, inputs.sampler_name ?? inputs.sampler);
        if (typeof s === 'string' && s.trim()) sampler = s.trim();
        else if (isLinkRef(inputs.sampler)) {
          const sel = findUpstreamNode(apiGraph, inputs.sampler, (n) => 'sampler_name' in n.inputs);
          const resolved = sel ? resolveScalar(apiGraph, sel.inputs.sampler_name) : undefined;
          if (typeof resolved === 'string' && resolved.trim()) sampler = resolved.trim();
        }
      }
      if (!scheduler) {
        const sch = resolveScalar(apiGraph, inputs.scheduler);
        if (typeof sch === 'string' && sch.trim()) scheduler = sch.trim();
        else if (isLinkRef(inputs.sigmas)) {
          const schedNode = findUpstreamNode(apiGraph, inputs.sigmas, (n) => 'scheduler' in n.inputs);
          const resolved = schedNode ? resolveScalar(apiGraph, schedNode.inputs.scheduler) : undefined;
          if (typeof resolved === 'string' && resolved.trim()) scheduler = resolved.trim();
        }
      }
      if (seed === undefined) {
        const sd = finiteNumber(resolveScalar(apiGraph, inputs.seed ?? inputs.noise_seed ?? inputs.noise));
        if (sd !== undefined) seed = sd;
      }
      if (denoise === undefined) {
        const dn = finiteNumber(resolveScalar(apiGraph, inputs.denoise));
        if (dn !== undefined && dn < 1) denoise = dn;
      }
      if (!size && isLinkRef(inputs.latent_image)) {
        size = extractLatentSizeFromChain(apiGraph, inputs.latent_image);
      }

      // Trace positive / negative conditioning
      if (isLinkRef(inputs.positive)) {
        collectPromptsFromConditioning(apiGraph, inputs.positive, positiveTexts, seenPos);
      }
      if (isLinkRef(inputs.negative)) {
        collectPromptsFromConditioning(apiGraph, inputs.negative, negativeTexts, seenNeg);
      }
      if (isLinkRef(inputs.guider)) {
        const guider = findUpstreamNode(
          apiGraph,
          inputs.guider,
          (n) => 'positive' in n.inputs || 'conditioning' in n.inputs || 'cond1' in n.inputs,
        );
        if (guider) {
          if (isLinkRef(guider.inputs.positive)) collectPromptsFromConditioning(apiGraph, guider.inputs.positive, positiveTexts, seenPos);
          if (isLinkRef(guider.inputs.conditioning)) collectPromptsFromConditioning(apiGraph, guider.inputs.conditioning, positiveTexts, seenPos);
          if (isLinkRef(guider.inputs.cond1)) collectPromptsFromConditioning(apiGraph, guider.inputs.cond1, positiveTexts, seenPos);
          if (isLinkRef(guider.inputs.negative)) collectPromptsFromConditioning(apiGraph, guider.inputs.negative, negativeTexts, seenNeg);
          if (isLinkRef(guider.inputs.cond2)) collectPromptsFromConditioning(apiGraph, guider.inputs.cond2, negativeTexts, seenNeg);
        }
      }
    }

    // Secondary scan for FluxGuidance, standalone schedulers, or latent nodes not reached from sampler
    for (const [, node] of entries) {
      if (node.class_type === 'FluxGuidance' && guidance === undefined) {
        guidance = finiteNumber(resolveScalar(apiGraph, node.inputs.guidance));
      }
      if (!size && LATENT_SIZE_CLASSES.has(node.class_type)) {
        const w = finiteNumber(resolveScalar(apiGraph, node.inputs.width));
        const h = finiteNumber(resolveScalar(apiGraph, node.inputs.height));
        if (w && h && w > 0 && h > 0) size = { width: Math.round(w), height: Math.round(h) };
      }
    }

    // Fallback for prompts if graph had no sampler links (e.g. partial prompt)
    if (!positiveTexts.length && !negativeTexts.length) {
      const unlabeled: string[] = [];
      for (const [, node] of entries) {
        if (!/textencode|clip.*encode|text_encode/i.test(node.class_type)) continue;
        const title = String(node._meta?.title || '').toLowerCase();
        for (const field of TEXT_FIELD_CANDIDATES) {
          const val = resolveScalar(apiGraph, node.inputs[field]);
          if (typeof val !== 'string' || !val.trim()) continue;
          const trimmed = val.trim();
          if (/negative|\bneg\b|反向|负向/.test(title)) {
            if (!seenNeg.has(trimmed)) {
              seenNeg.add(trimmed);
              negativeTexts.push(trimmed);
            }
          } else if (/positive|\bpos\b|正向/.test(title)) {
            if (!seenPos.has(trimmed)) {
              seenPos.add(trimmed);
              positiveTexts.push(trimmed);
            }
          } else if (!unlabeled.includes(trimmed)) {
            unlabeled.push(trimmed);
          }
          break;
        }
      }
      if (!positiveTexts.length && unlabeled.length > 0) {
        positiveTexts.push(unlabeled[0]);
        if (!negativeTexts.length && unlabeled.length > 1) negativeTexts.push(unlabeled[1]);
      }
    }
  } else if (visualNodes.length > 0) {
    const vp = extractVisualParams(visualNodes);
    size = vp.size ?? null;
    steps = vp.steps;
    cfg = vp.cfg;
    guidance = vp.guidance;
    sampler = vp.sampler;
    scheduler = vp.scheduler;
    seed = vp.seed;
    denoise = vp.denoise;
    const links = isObj(extracted.workflow) ? extracted.workflow.links : undefined;
    const visualPrompts = extractVisualPrompts(visualNodes, links);
    positiveTexts.push(...visualPrompts.positive);
    negativeTexts.push(...visualPrompts.negative);
  }

  // Assemble param chips
  const params: WorkflowParamChip[] = [];
  if (size) {
    params.push({ key: 'size', label: 'size', value: `${size.width}×${size.height}` });
  } else if (extracted.image_width && extracted.image_height) {
    params.push({
      key: 'size',
      label: 'size',
      value: `${extracted.image_width}×${extracted.image_height}`,
      note: '原图尺寸',
    });
  }
  if (steps !== undefined) params.push({ key: 'steps', label: 'steps', value: formatNumber(steps) });
  if (cfg !== undefined) params.push({ key: 'cfg', label: 'cfg', value: formatNumber(cfg) });
  if (guidance !== undefined && guidance !== cfg) {
    params.push({ key: 'guidance', label: 'guidance', value: formatNumber(guidance) });
  }
  if (sampler) params.push({ key: 'sampler', label: 'sampler', value: sampler });
  if (scheduler) params.push({ key: 'scheduler', label: 'scheduler', value: scheduler });
  if (seed !== undefined) params.push({ key: 'seed', label: 'seed', value: formatNumber(seed) });
  if (denoise !== undefined) params.push({ key: 'denoise', label: 'denoise', value: formatNumber(denoise) });

  const kindLabel = extracted.workflow && extracted.prompt
    ? 'ComfyUI 工作流'
    : extracted.prompt
      ? 'ComfyUI API Prompt'
      : 'ComfyUI 可视化工作流';

  return {
    kind: 'comfyui',
    kindLabel,
    nodeCount,
    visualNodeCount,
    promptNodeCount,
    imageWidth: extracted.image_width,
    imageHeight: extracted.image_height,
    fileSize: extracted.file_size,
    models,
    params,
    positivePrompts: positiveTexts.map((text, idx) => ({
      label: positiveTexts.length > 1 ? `正向提示词 #${idx + 1}` : undefined,
      text,
    })),
    negativePrompts: negativeTexts.map((text, idx) => ({
      label: negativeTexts.length > 1 ? `负向提示词 #${idx + 1}` : undefined,
      text,
    })),
    nodeTypes: extracted.node_types || [],
    hasWorkflowJson: Boolean(extracted.workflow),
    hasPromptJson: Boolean(extracted.prompt),
    hasParametersText: Boolean(extracted.parameters),
  };
}

/** Format byte size compactly (e.g. 1506.1 KB / 2.4 MB). */
export function formatCompactBytes(bytes?: number): string {
  if (!bytes || !Number.isFinite(bytes) || bytes <= 0) return '';
  if (bytes < 1024) return `${bytes} B`;
  const kb = bytes / 1024;
  if (kb < 10240) return `${kb.toFixed(1)} KB`;
  return `${(kb / 1024).toFixed(2)} MB`;
}
