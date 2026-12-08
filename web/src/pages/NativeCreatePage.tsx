import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  ArrowLeftRight,
  BookOpen,
  Bot,
  Check,
  ChevronDown,
  Copy,
  Dices,
  Download,
  ExternalLink,
  HardDrive,
  Image as ImageIcon,
  ImagePlus,
  Layers,
  Loader2,
  Palette,
  Play,
  RefreshCw,
  RotateCcw,
  ScanText,
  SlidersHorizontal,
  Sparkles,
  Square,
  Trash2,
  Wifi,
  WifiOff,
  X,
} from 'lucide-react';
import {
  apiMessage,
  assetUrl,
  type CuAccount,
  type GalleryAsset,
  type GpuJob,
  type GpuWorkflow,
  type Provider,
} from '../lib/gpu-api';
import type { GpuAccount, GpuInstance } from '../components/AccountDirectory';
import {
  ImageReverseModal,
  type ReverseApplyMode,
  type ReverseLaunchSource,
} from '../components/ImageReverseModal';
import {
  LlmPromptAssistantDrawer,
  type LlmBackfillPayload,
} from '../components/LlmPromptAssistantDrawer';
import { PromptLibraryModal } from '../components/PromptLibraryModal';
import { DanbooruModal } from '../components/DanbooruModal';
import { PoseWearModal } from '../components/PoseWearModal';
import { addPromptFavorite } from '../lib/prompt-library-api';
import type { PromptDialect } from '../lib/prompt-dialect';
import type { WorkspaceOverview, WorkspaceWorkflowItem } from '../lib/native-workspace';
import {
  getNativeWorkspaceOverview,
  nativeCoverInitial,
  nativeCoverTone,
  nativeWorkflowTitle,
} from '../lib/native-workflows-api';
import {
  getNativeCreateSchema,
  getNativeCreateStatus,
  interruptNativeCreate,
  submitNativeCreate,
  uploadNativeCreateImageFile,
  uploadNativeCreateStudioAsset,
  type NativeCreateOutputItem,
  type NativeCreateSchemaResponse,
  type NativeFormField,
} from '../lib/native-create-api';
import {
  NativeCreateFieldCustomizerModal,
  NativeCreateWorkflowPickerModal,
} from '../components/NativeCreateModals';
import { Card, Segmented } from '../components/ui';
import type { ToastItem } from '../components/Feedback';
import orgStyles from '../components/WorkflowOrganizer.module.css';
import createStyles from './NativeCreatePage.module.css';
import styles from '../gpu.module.css';

const LAST_WF_STORAGE_KEY = 'studio-native-create-last-wf-v1';
const SCRATCH_STORAGE_KEY = 'studio-prompt-tools-scratch-v1';

const ASPECT_PRESETS: Array<{ label: string; w: number; h: number }> = [
  { label: '1:1', w: 1024, h: 1024 },
  { label: '3:4', w: 832, h: 1216 },
  { label: '4:3', w: 1216, h: 832 },
  { label: '9:16', w: 768, h: 1344 },
  { label: '16:9', w: 1344, h: 768 },
];

type SelectedWorkflowRef = { source: 'comfy' | 'warmup'; path: string };

type SessionRun = {
  id: string;
  promptId: string;
  workflowTitle: string;
  workflowSource: 'comfy' | 'warmup';
  workflowPath: string;
  createdAt: number;
  usedSeed: number | null;
  resolvedValues: Record<string, unknown>;
  state: 'queued' | 'running' | 'completed' | 'failed' | 'offline' | 'unknown';
  queuePosition: number | null;
  error: string | null;
  outputs: NativeCreateOutputItem[];
};

function appendTags(current: string, incoming: string[]): string {
  const clean = incoming.map((s) => s.trim()).filter(Boolean);
  if (!clean.length) return current;
  const base = current.trim();
  const joined = clean.join(', ');
  if (!base) return joined;
  return base.endsWith(',') ? `${base} ${joined}` : `${base}, ${joined}`;
}

function loadSavedWorkflowRef(): SelectedWorkflowRef | null {
  try {
    const raw = localStorage.getItem(LAST_WF_STORAGE_KEY);
    if (!raw) return null;
    const parsed = JSON.parse(raw) as Partial<SelectedWorkflowRef>;
    if ((parsed.source === 'comfy' || parsed.source === 'warmup') && typeof parsed.path === 'string' && parsed.path.trim()) {
      return { source: parsed.source, path: parsed.path };
    }
    return null;
  } catch {
    return null;
  }
}

function loadPromptScratch(): { positive: string; negative: string; dialect: PromptDialect } {
  try {
    const raw = localStorage.getItem(SCRATCH_STORAGE_KEY);
    if (!raw) return { positive: '', negative: '', dialect: 'anima' };
    const parsed = JSON.parse(raw) as Record<string, unknown>;
    return {
      positive: typeof parsed.positive === 'string' ? parsed.positive : '',
      negative: typeof parsed.negative === 'string' ? parsed.negative : '',
      dialect: parsed.dialect === 'natural' ? 'natural' : 'anima',
    };
  } catch {
    return { positive: '', negative: '', dialect: 'anima' };
  }
}

export interface NativeCreatePageProps {
  projectId: string | null;
  realEnabled: boolean;
  provider: Provider;
  accounts: GpuAccount[];
  balances?: CuAccount[];
  instances: GpuInstance[];
  gallery: GalleryAsset[];
  initialWorkflow?: SelectedWorkflowRef | null;
  onConsumeInitialWorkflow?: () => void;
  reverseLaunch?: ReverseLaunchSource | null;
  onConsumeReverseLaunch?: () => void;
  reverseReview?: GpuJob | null;
  onConsumeReverseReview?: () => void;
  llmLaunchAsset?: GalleryAsset | null;
  onConsumeLlmLaunchAsset?: () => void;
  onJob?: (job: GpuJob) => void;
  onOpenNative: () => void;
  onOpenWorkflows: () => void;
  onOpenNativeGallery: () => void;
  onOpenSettings?: () => void;
  onToast: (message: string, tone?: ToastItem['tone']) => void;
}

export function NativeCreatePage({
  projectId,
  realEnabled,
  provider,
  accounts,
  balances,
  instances,
  gallery,
  initialWorkflow = null,
  onConsumeInitialWorkflow,
  reverseLaunch = null,
  onConsumeReverseLaunch,
  reverseReview = null,
  onConsumeReverseReview,
  llmLaunchAsset = null,
  onConsumeLlmLaunchAsset,
  onJob,
  onOpenNative,
  onOpenWorkflows,
  onOpenNativeGallery,
  onOpenSettings,
  onToast,
}: NativeCreatePageProps) {
  const [overview, setOverview] = useState<WorkspaceOverview | null>(null);
  const [loadingOverview, setLoadingOverview] = useState(true);
  const [selectedRef, setSelectedRef] = useState<SelectedWorkflowRef | null>(() => loadSavedWorkflowRef());

  const [schema, setSchema] = useState<NativeCreateSchemaResponse | null>(null);
  const [loadingSchema, setLoadingSchema] = useState(false);
  const [schemaError, setSchemaError] = useState('');

  const [formValues, setFormValues] = useState<Record<string, unknown>>({});
  const [scratch, setScratch] = useState(() => loadPromptScratch());
  const [targetField, setTargetField] = useState<'positive' | 'negative'>('positive');
  const [copiedField, setCopiedField] = useState<'positive' | 'negative' | null>(null);

  const [batchCount, setBatchCount] = useState(1);
  const [randomizeSeed, setRandomizeSeed] = useState(true);
  const [lastUsedSeed, setLastUsedSeed] = useState<number | null>(null);
  const [submitting, setSubmitting] = useState(false);
  const [interrupting, setInterrupting] = useState(false);
  const [submitError, setSubmitError] = useState('');

  const [uploadingFieldKey, setUploadingFieldKey] = useState('');
  const [uploadedThumbs, setUploadedThumbs] = useState<Record<string, string>>({});
  const [studioPickFieldKey, setStudioPickFieldKey] = useState<string | null>(null);

  const [runs, setRuns] = useState<SessionRun[]>([]);
  const [lightboxOutput, setLightboxOutput] = useState<{ run: SessionRun; output: NativeCreateOutputItem } | null>(null);

  // Modals & drawers
  const [wfPickerOpen, setWfPickerOpen] = useState(false);
  const [customizerOpen, setCustomizerOpen] = useState(false);
  const [reverseOpen, setReverseOpen] = useState(false);
  const [activeReverseSource, setActiveReverseSource] = useState<ReverseLaunchSource | null>(null);
  const [activeReverseJob, setActiveReverseJob] = useState<GpuJob | null>(null);
  const [llmOpen, setLlmOpen] = useState(false);
  const [activeLlmAsset, setActiveLlmAsset] = useState<GalleryAsset | null>(null);
  const [promptLibTab, setPromptLibTab] = useState<'prompts' | 'wildcards' | null>(null);
  const [danbooruOpen, setDanbooruOpen] = useState(false);
  const [poseWearOpen, setPoseWearOpen] = useState(false);

  // Native instance status
  const activeNativeInstance = useMemo(
    () =>
      instances.find(
        (i) =>
          !i.runtime_deleted
          && i.instance_pool === 'native'
          && ['requested', 'allocating', 'preparing', 'ready', 'busy', 'retained_idle'].includes(String(i.state || '').toLowerCase()),
      ) || null,
    [instances],
  );
  const nativeOnlineReady = Boolean(
    activeNativeInstance
    && ['ready', 'busy', 'retained_idle'].includes(String(activeNativeInstance.state || '').toLowerCase()),
  );
  const nativeStarting = Boolean(activeNativeInstance && !nativeOnlineReady);

  const galleryById = useMemo(() => new Map(gallery.map((g) => [g.id, g])), [gallery]);

  // Persist scratch prompts
  useEffect(() => {
    try {
      localStorage.setItem(SCRATCH_STORAGE_KEY, JSON.stringify(scratch));
    } catch {
      /* ignore */
    }
  }, [scratch]);

  // Persist selected workflow ref
  useEffect(() => {
    if (!selectedRef) return;
    try {
      localStorage.setItem(LAST_WF_STORAGE_KEY, JSON.stringify(selectedRef));
    } catch {
      /* ignore */
    }
  }, [selectedRef]);

  // Handle external handoffs
  useEffect(() => {
    if (!initialWorkflow) return;
    setSelectedRef(initialWorkflow);
    onConsumeInitialWorkflow?.();
  }, [initialWorkflow, onConsumeInitialWorkflow]);

  useEffect(() => {
    if (!reverseLaunch) return;
    setActiveReverseJob(null);
    setActiveReverseSource(reverseLaunch);
    setReverseOpen(true);
    onConsumeReverseLaunch?.();
  }, [reverseLaunch, onConsumeReverseLaunch]);

  useEffect(() => {
    if (!reverseReview) return;
    setActiveReverseSource(null);
    setActiveReverseJob(reverseReview);
    setReverseOpen(true);
    onConsumeReverseReview?.();
  }, [reverseReview, onConsumeReverseReview]);

  useEffect(() => {
    if (!llmLaunchAsset) return;
    setActiveLlmAsset(llmLaunchAsset);
    setLlmOpen(true);
    onConsumeLlmLaunchAsset?.();
  }, [llmLaunchAsset, onConsumeLlmLaunchAsset]);

  // Load overview workflows
  const loadOverview = useCallback(async (forceRefresh = false) => {
    setLoadingOverview(true);
    try {
      const data = await getNativeWorkspaceOverview(forceRefresh);
      setOverview(data);
    } catch {
      /* handled softly */
    } finally {
      setLoadingOverview(false);
    }
  }, []);

  useEffect(() => {
    void loadOverview(false);
  }, [loadOverview]);

  const allSelectableWorkflows = useMemo<WorkspaceWorkflowItem[]>(() => {
    if (!overview?.workflows) return [];
    return [
      ...(overview.workflows.warmup || []),
      ...(overview.workflows.active || []),
    ].filter((w) => !w.hidden);
  }, [overview]);

  // Auto-pick first warmup workflow if nothing selected yet
  useEffect(() => {
    if (selectedRef || !allSelectableWorkflows.length) return;
    const firstWarmup = allSelectableWorkflows.find((w) => w.source === 'warmup');
    const chosen = firstWarmup || allSelectableWorkflows[0];
    if (chosen && (chosen.source === 'warmup' || chosen.source === 'comfy')) {
      setSelectedRef({ source: chosen.source, path: chosen.path });
    }
  }, [selectedRef, allSelectableWorkflows]);

  const selectedWorkflowItem = useMemo(
    () =>
      selectedRef
        ? allSelectableWorkflows.find((w) => w.source === selectedRef.source && w.path === selectedRef.path) || null
        : null,
    [allSelectableWorkflows, selectedRef],
  );

  // Load schema whenever selectedRef changes
  const fetchSchema = useCallback(async (ref: SelectedWorkflowRef) => {
    setLoadingSchema(true);
    setSchemaError('');
    setSubmitError('');
    try {
      const data = await getNativeCreateSchema(ref.source, ref.path);
      setSchema(data);
      const defaults: Record<string, unknown> = {};
      for (const f of data.fields) {
        defaults[f.key] = f.default;
      }
      setFormValues(defaults);
      if (typeof defaults.positive_prompt === 'string') {
        setScratch((prev) => ({ ...prev, positive: prev.positive || String(defaults.positive_prompt) }));
      }
      if (typeof defaults.negative_prompt === 'string') {
        setScratch((prev) => ({ ...prev, negative: prev.negative || String(defaults.negative_prompt) }));
      }
    } catch (cause) {
      setSchema(null);
      setSchemaError(apiMessage(cause));
    } finally {
      setLoadingSchema(false);
    }
  }, []);

  useEffect(() => {
    if (!selectedRef) {
      setSchema(null);
      return;
    }
    void fetchSchema(selectedRef);
  }, [selectedRef, fetchSchema]);

  // Sync positive/negative fields smoothly between formValues & scratch
  const positiveField = useMemo(
    () => schema?.fields.find((f) => f.kind === 'prompt_positive') || null,
    [schema],
  );
  const negativeField = useMemo(
    () => schema?.fields.find((f) => f.kind === 'prompt_negative') || null,
    [schema],
  );

  const currentPositive = positiveField
    ? String(formValues[positiveField.key] ?? '')
    : scratch.positive;
  const currentNegative = negativeField
    ? String(formValues[negativeField.key] ?? '')
    : scratch.negative;

  const setPositiveText = useCallback(
    (text: string) => {
      setScratch((prev) => ({ ...prev, positive: text }));
      if (positiveField) {
        setFormValues((prev) => ({ ...prev, [positiveField.key]: text }));
      }
    },
    [positiveField],
  );

  const setNegativeText = useCallback(
    (text: string) => {
      setScratch((prev) => ({ ...prev, negative: text }));
      if (negativeField) {
        setFormValues((prev) => ({ ...prev, [negativeField.key]: text }));
      }
    },
    [negativeField],
  );

  // Prompt toolbox callbacks
  const targetLabel = targetField === 'positive' ? '正向提示词' : '负向提示词';

  const handleAppendTags = useCallback(
    (tags: string[]) => {
      if (targetField === 'positive') {
        setPositiveText(appendTags(currentPositive, tags));
      } else {
        setNegativeText(appendTags(currentNegative, tags));
      }
      onToast(`已追加 ${tags.length} 条到${targetLabel}`, 'success');
    },
    [targetField, targetLabel, currentPositive, currentNegative, setPositiveText, setNegativeText, onToast],
  );

  const handleReplaceTags = useCallback(
    (tags: string[]) => {
      const nextText = tags.map((s) => s.trim()).filter(Boolean).join(', ');
      if (targetField === 'positive') setPositiveText(nextText);
      else setNegativeText(nextText);
      onToast(`已替换${targetLabel}`, 'success');
    },
    [targetField, targetLabel, setPositiveText, setNegativeText, onToast],
  );

  const handleReverseApply = useCallback(
    (text: string, mode: ReverseApplyMode): string | undefined => {
      const clean = text.trim();
      if (!clean) return '反推结果为空';
      if (targetField === 'positive') {
        setPositiveText(mode === 'replace' ? clean : appendTags(currentPositive, [clean]));
      } else {
        setNegativeText(mode === 'replace' ? clean : appendTags(currentNegative, [clean]));
      }
      onToast(mode === 'replace' ? `已将反推结果填入${targetLabel}` : `已将反推结果追加到${targetLabel}`, 'success');
      return undefined;
    },
    [targetField, targetLabel, currentPositive, currentNegative, setPositiveText, setNegativeText, onToast],
  );

  const handleLlmBackfill = useCallback(
    (payload: LlmBackfillPayload): boolean => {
      if (payload.jsonText && payload.applyPositive) {
        setPositiveText(payload.jsonText);
        onToast('已回填结构化提示词', 'success');
        return true;
      }
      if (payload.applyPositive && typeof payload.positive === 'string') {
        setPositiveText(payload.mode === 'append' ? appendTags(currentPositive, [payload.positive]) : payload.positive);
      }
      if (payload.applyNegative && typeof payload.negative === 'string') {
        setNegativeText(payload.mode === 'append' ? appendTags(currentNegative, [payload.negative]) : payload.negative);
      }
      onToast('已回填到创作表单', 'success');
      return true;
    },
    [currentPositive, currentNegative, setPositiveText, setNegativeText, onToast],
  );

  const handleSaveFavorite = useCallback(
    async (positive: string, negative: string) => {
      const text = positive.trim() || negative.trim();
      if (!text) return;
      try {
        await addPromptFavorite(text, '创作页收藏', text.slice(0, 32));
        onToast('已保存到提示词收藏', 'success');
      } catch (err) {
        onToast(err instanceof Error ? err.message : '收藏失败', 'error');
      }
    },
    [onToast],
  );

  async function copyPrompt(field: 'positive' | 'negative') {
    const text = (field === 'positive' ? currentPositive : currentNegative).trim();
    if (!text) return;
    try {
      await navigator.clipboard.writeText(text);
      setCopiedField(field);
      window.setTimeout(() => setCopiedField(null), 1500);
      onToast(`已复制${field === 'positive' ? '正向' : '负向'}提示词`, 'success');
    } catch {
      onToast('无法访问剪贴板', 'error');
    }
  }

  // Upload reference image for LoadImage fields
  async function handleUploadImageFile(fieldKey: string, file: File) {
    if (!nativeOnlineReady) {
      onToast('请先启动原生 ComfyUI 实例后再上传参考图', 'warning');
      return;
    }
    setUploadingFieldKey(fieldKey);
    try {
      const res = await uploadNativeCreateImageFile(file);
      const val = res.subfolder ? `${res.subfolder}/${res.name}` : res.name;
      setFormValues((prev) => ({ ...prev, [fieldKey]: val }));
      setUploadedThumbs((prev) => ({ ...prev, [fieldKey]: URL.createObjectURL(file) }));
      onToast(`已上传参考图：${res.name}`, 'success');
    } catch (cause) {
      onToast(apiMessage(cause), 'error');
    } finally {
      setUploadingFieldKey('');
    }
  }

  async function handlePickStudioAsset(fieldKey: string, asset: GalleryAsset) {
    if (!nativeOnlineReady) {
      onToast('请先启动原生 ComfyUI 实例后再使用参考图', 'warning');
      return;
    }
    setStudioPickFieldKey(null);
    setUploadingFieldKey(fieldKey);
    try {
      const res = await uploadNativeCreateStudioAsset(asset.id);
      const val = res.subfolder ? `${res.subfolder}/${res.name}` : res.name;
      setFormValues((prev) => ({ ...prev, [fieldKey]: val }));
      setUploadedThumbs((prev) => ({ ...prev, [fieldKey]: assetUrl(asset, true) }));
      onToast(`已载入参考图：${res.name}`, 'success');
    } catch (cause) {
      onToast(apiMessage(cause), 'error');
    } finally {
      setUploadingFieldKey('');
    }
  }

  // Submit generation
  async function handleSubmit() {
    if (!selectedRef || !schema?.runnable || submitting) return;
    if (!nativeOnlineReady) {
      setSubmitError('原生 ComfyUI 尚未就绪，请先前往「原生 ComfyUI」启动实例。');
      return;
    }
    setSubmitting(true);
    setSubmitError('');
    try {
      const res = await submitNativeCreate({
        source: selectedRef.source,
        path: selectedRef.path,
        values: formValues,
        batch_count: batchCount,
        randomize_seed: randomizeSeed,
      });
      const title = schema.display_name || nativeWorkflowTitle({ path: selectedRef.path, display_name: null });
      const now = Date.now();
      const createdRuns: SessionRun[] = res.items.map((item, idx) => ({
        id: `${item.prompt_id}-${idx}`,
        promptId: item.prompt_id,
        workflowTitle: title,
        workflowSource: selectedRef.source,
        workflowPath: selectedRef.path,
        createdAt: now,
        usedSeed: item.used_seed ?? null,
        resolvedValues: item.resolved_values,
        state: 'queued',
        queuePosition: null,
        error: null,
        outputs: [],
      }));
      if (res.items[0]?.used_seed != null) {
        setLastUsedSeed(res.items[0].used_seed);
      }
      setRuns((prev) => [...createdRuns, ...prev].slice(0, 30));
      onToast(
        res.items.length > 1
          ? `已提交 ${res.items.length} 张出图任务至原生 ComfyUI`
          : '已提交生成任务至原生 ComfyUI',
        'success',
      );
    } catch (cause) {
      const msg = apiMessage(cause);
      setSubmitError(msg);
      onToast(msg, 'error');
    } finally {
      setSubmitting(false);
    }
  }

  async function handleInterrupt() {
    if (interrupting) return;
    setInterrupting(true);
    try {
      await interruptNativeCreate();
      onToast('已向原生 ComfyUI 发送中断请求', 'info');
    } catch (cause) {
      onToast(apiMessage(cause), 'error');
    } finally {
      setInterrupting(false);
    }
  }

  // Poll active runs
  const activePromptIds = useMemo(
    () => runs.filter((r) => r.state === 'queued' || r.state === 'running' || r.state === 'unknown').map((r) => r.promptId),
    [runs],
  );
  const activePromptIdsKey = activePromptIds.join(',');
  const activePromptIdsRef = useRef<string[]>(activePromptIds);
  activePromptIdsRef.current = activePromptIds;

  useEffect(() => {
    if (!activePromptIdsKey) return;
    let alive = true;
    const poll = async () => {
      const ids = activePromptIdsRef.current;
      if (!ids.length) return;
      try {
        const res = await getNativeCreateStatus(ids);
        if (!alive) return;
        setRuns((prev) =>
          prev.map((run) => {
            const next = res.items[run.promptId];
            if (!next) return run;
            return {
              ...run,
              state: next.state,
              queuePosition: next.queue_position,
              error: next.error,
              outputs: next.outputs.length ? next.outputs : run.outputs,
            };
          }),
        );
      } catch {
        /* retry next tick */
      }
    };
    void poll();
    const timer = window.setInterval(() => void poll(), 1800);
    return () => {
      alive = false;
      window.clearInterval(timer);
    };
  }, [activePromptIdsKey]);

  // Reverse an output directly
  async function reverseOutput(output: NativeCreateOutputItem) {
    try {
      const resp = await fetch(output.view_url, { credentials: 'include' });
      if (!resp.ok) throw new Error(`读取输出失败（HTTP ${resp.status}）`);
      const blob = await resp.blob();
      const file = new File([blob], output.filename, { type: blob.type || 'image/png' });
      setActiveReverseJob(null);
      setActiveReverseSource({ kind: 'file', file, label: `快捷出图 · ${output.filename}`, token: `${Date.now()}` });
      setReverseOpen(true);
    } catch (cause) {
      onToast(apiMessage(cause), 'error');
    }
  }

  // Reuse run parameters
  function reuseRun(run: SessionRun) {
    if (selectedRef?.source !== run.workflowSource || selectedRef?.path !== run.workflowPath) {
      setSelectedRef({ source: run.workflowSource, path: run.workflowPath });
    }
    setFormValues((prev) => ({ ...prev, ...run.resolvedValues }));
    if (typeof run.resolvedValues.positive_prompt === 'string') {
      setScratch((prev) => ({ ...prev, positive: String(run.resolvedValues.positive_prompt) }));
    }
    if (typeof run.resolvedValues.negative_prompt === 'string') {
      setScratch((prev) => ({ ...prev, negative: String(run.resolvedValues.negative_prompt) }));
    }
    if (run.usedSeed != null) {
      setRandomizeSeed(false);
      setLastUsedSeed(run.usedSeed);
    }
    onToast('已回填本次生成的参数与随机种子', 'success');
  }

  // Group non-prompt fields cleanly
  const imageFields = useMemo(() => (schema?.fields || []).filter((f) => f.section === 'image'), [schema]);
  const widthField = useMemo(() => (schema?.fields || []).find((f) => f.key === 'width') || null, [schema]);
  const heightField = useMemo(() => (schema?.fields || []).find((f) => f.key === 'height') || null, [schema]);
  const seedField = useMemo(() => (schema?.fields || []).find((f) => f.kind === 'seed') || null, [schema]);
  const samplerFields = useMemo(
    () => (schema?.fields || []).filter((f) => f.section === 'sampler' && f.kind !== 'seed'),
    [schema],
  );
  const loraFields = useMemo(() => (schema?.fields || []).filter((f) => f.section === 'lora'), [schema]);
  const customFields = useMemo(() => (schema?.fields || []).filter((f) => f.section === 'custom'), [schema]);

  // Synthesize GpuWorkflow context for LLM Prompt Assistant so llm_prompt_notes is passed automatically
  const llmWorkflowContext = useMemo<GpuWorkflow | null>(() => {
    if (!schema || !selectedRef) return null;
    return {
      id: `${selectedRef.source}:${selectedRef.path}`,
      workflow_key: selectedRef.path,
      workflow_version: selectedRef.source,
      model_id: '',
      state: 'active',
      display_name: schema.display_name || nativeWorkflowTitle({ path: selectedRef.path, display_name: null }),
      description: schema.description || undefined,
      llm_prompt_notes: schema.llm_prompt_notes || undefined,
      active: true,
    };
  }, [schema, selectedRef]);

  const selectedTitle = selectedWorkflowItem
    ? nativeWorkflowTitle(selectedWorkflowItem)
    : selectedRef
      ? nativeWorkflowTitle({ path: selectedRef.path, display_name: schema?.display_name })
      : '请选择原生工作流';
  const selectedCover = (selectedWorkflowItem?.cover_asset_id || schema?.cover_asset_id)
    ? galleryById.get((selectedWorkflowItem?.cover_asset_id || schema?.cover_asset_id)!)
    : undefined;
  const selectedCategory = selectedWorkflowItem?.category || schema?.category || null;

  function renderGenericField(f: NativeFormField) {
    const val = formValues[f.key] ?? f.default ?? '';
    if (f.kind === 'bool') {
      return (
        <label key={f.key} style={{ display: 'inline-flex', alignItems: 'center', gap: 6, fontSize: '0.84rem', cursor: 'pointer' }}>
          <input
            type="checkbox"
            checked={Boolean(val)}
            onChange={(e) => setFormValues((prev) => ({ ...prev, [f.key]: e.target.checked }))}
          />
          {f.label}
        </label>
      );
    }
    if (f.kind === 'select' && f.options?.length) {
      return (
        <label key={f.key} className="field">
          <span>{f.label}</span>
          <select
            value={String(val)}
            onChange={(e) => setFormValues((prev) => ({ ...prev, [f.key]: e.target.value }))}
          >
            {f.options.map((opt) => (
              <option key={opt} value={opt}>{opt}</option>
            ))}
          </select>
        </label>
      );
    }
    if (f.kind === 'textarea') {
      return (
        <label key={f.key} className="field" style={{ gridColumn: '1 / -1' }}>
          <span>{f.label}</span>
          <textarea
            rows={2}
            value={String(val)}
            onChange={(e) => setFormValues((prev) => ({ ...prev, [f.key]: e.target.value }))}
          />
        </label>
      );
    }
    if (f.kind === 'int' || f.kind === 'float') {
      return (
        <label key={f.key} className="field">
          <span>{f.label}</span>
          <input
            type="number"
            min={f.min}
            max={f.max}
            step={f.step ?? (f.kind === 'float' ? 0.1 : 1)}
            value={val === '' ? '' : Number(val)}
            onChange={(e) =>
              setFormValues((prev) => ({
                ...prev,
                [f.key]: e.target.value === '' ? '' : Number(e.target.value),
              }))
            }
          />
        </label>
      );
    }
    return (
      <label key={f.key} className="field">
        <span>{f.label}</span>
        <input
          type="text"
          value={String(val)}
          onChange={(e) => setFormValues((prev) => ({ ...prev, [f.key]: e.target.value }))}
        />
      </label>
    );
  }

  return (
    <div className={createStyles.layout}>
      {/* ─────────────── LEFT COLUMN: WORKFLOW + PROMPT + FORM ─────────────── */}
      <div className={createStyles.leftCol}>
        {/* Workflow Selector & Live Runtime Bar */}
        <section className={styles.card}>
          <div className={createStyles.wfBar}>
            <button
              type="button"
              className={createStyles.wfPickTrigger}
              onClick={() => setWfPickerOpen(true)}
            >
              <div className={`${orgStyles.coverBox} ${orgStyles.coverBoxLg}`}>
                {selectedCover ? (
                  <img src={assetUrl(selectedCover, true)} alt="" />
                ) : (
                  <div
                    className={orgStyles.coverFallback}
                    data-tone={nativeCoverTone(selectedCategory, selectedRef?.path)}
                  >
                    {nativeCoverInitial(selectedTitle, selectedCategory)}
                  </div>
                )}
              </div>
              <div className={createStyles.wfPickText}>
                <span className={createStyles.wfPickTitle}>{selectedTitle}</span>
                <span className={createStyles.wfPickMeta}>
                  {selectedRef
                    ? `${selectedRef.source === 'warmup' ? '预热 API' : '画布目录'} · ${selectedRef.path}`
                    : loadingOverview
                      ? '正在加载工作流…'
                      : '点击选择原生工作流'}
                </span>
              </div>
              <ChevronDown size={16} className="muted" aria-hidden />
            </button>

            <div className="actions" style={{ gap: 6, flexWrap: 'wrap' }}>
              {nativeOnlineReady ? (
                <span className="pill" title="当前原生 ComfyUI 实例在线就绪">
                  <Wifi size={12} aria-hidden />
                  {activeNativeInstance?.gpu_reported || '原生就绪'}
                </span>
              ) : nativeStarting ? (
                <button type="button" className="button secondary small" onClick={onOpenNative}>
                  <Loader2 size={13} className={styles.spin} aria-hidden />原生启动中…
                </button>
              ) : (
                <button type="button" className="button secondary small" onClick={onOpenNative}>
                  <WifiOff size={13} aria-hidden />去启动原生 ComfyUI
                </button>
              )}

              {schema?.runnable && selectedRef && (
                <button
                  type="button"
                  className="button secondary small"
                  title="自定义此工作流暴露到表单中的节点参数"
                  onClick={() => setCustomizerOpen(true)}
                >
                  <SlidersHorizontal size={13} aria-hidden />字段
                </button>
              )}

              <button
                type="button"
                className="button ghost small"
                title="刷新工作流列表与参数结构"
                onClick={() => {
                  void loadOverview(true);
                  if (selectedRef) void fetchSchema(selectedRef);
                }}
              >
                <RefreshCw size={13} className={loadingSchema ? styles.spin : undefined} aria-hidden />
              </button>
            </div>
          </div>

          {schema && !schema.runnable && (
            <div className="status" style={{ marginTop: 10, display: 'grid', gap: 8 }}>
              <span className="small">{schema.reason}</span>
              <div className="actions" style={{ gap: 6 }}>
                <button type="button" className="button small" onClick={onOpenNative}>
                  <ExternalLink size={13} aria-hidden />打开原生画布导出 API
                </button>
                <button type="button" className="button secondary small" onClick={onOpenWorkflows}>
                  前往「资产 → 工作流」导入 API JSON / PNG
                </button>
              </div>
            </div>
          )}

          {schemaError && <p className="status error" style={{ marginTop: 10 }}>{schemaError}</p>}
        </section>

        {/* Prompt Composer + Integrated 5-Tool Bar */}
        <Card
          icon={<Sparkles size={16} strokeWidth={1.6} aria-hidden />}
          title="提示词与创作助手"
          aside={
            <div className="actions" style={{ gap: 6, flexWrap: 'wrap' }}>
              <Segmented<'positive' | 'negative'>
                ariaLabel="默认写入槽位"
                value={targetField}
                onChange={setTargetField}
                options={[
                  { value: 'positive', label: '正向' },
                  { value: 'negative', label: '负向' },
                ]}
              />
              <Segmented<PromptDialect>
                ariaLabel="提示词风格"
                value={scratch.dialect}
                onChange={(dialect) => setScratch((prev) => ({ ...prev, dialect }))}
                options={[
                  { value: 'anima', label: 'Booru' },
                  { value: 'natural', label: '自然语言' },
                ]}
              />
            </div>
          }
        >
          <div className={styles.stack} style={{ gap: 10 }}>
            <div className={createStyles.promptToolRow}>
              <button
                type="button"
                className={createStyles.toolChip}
                onClick={() => { setActiveReverseJob(null); setActiveReverseSource(null); setReverseOpen(true); }}
              >
                <ScanText size={13} aria-hidden />图像反推
              </button>
              <button
                type="button"
                className={createStyles.toolChip}
                onClick={() => { setActiveLlmAsset(null); setLlmOpen(true); }}
              >
                <Bot size={13} aria-hidden />AI 提示词助手
              </button>
              <button type="button" className={createStyles.toolChip} onClick={() => setPromptLibTab('prompts')}>
                <BookOpen size={13} aria-hidden />词库 / Wildcard
              </button>
              <button type="button" className={createStyles.toolChip} onClick={() => setDanbooruOpen(true)}>
                <Palette size={13} aria-hidden />Danbooru 灵感
              </button>
              <button type="button" className={createStyles.toolChip} onClick={() => setPoseWearOpen(true)}>
                <Layers size={13} aria-hidden />姿势与服装
              </button>
            </div>

            <div className="field">
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 4 }}>
                <label htmlFor="native-create-pos">
                  <strong>{positiveField ? positiveField.label : '正向提示词（草稿）'}</strong>
                  {targetField === 'positive' && <span className="pill" style={{ marginLeft: 6 }}>写入目标</span>}
                </label>
                <div className="actions" style={{ gap: 4 }}>
                  <button
                    type="button"
                    className="button ghost small"
                    disabled={!currentPositive.trim()}
                    onClick={() => void copyPrompt('positive')}
                  >
                    {copiedField === 'positive' ? <Check size={12} aria-hidden /> : <Copy size={12} aria-hidden />}
                    {copiedField === 'positive' ? '已复制' : '复制'}
                  </button>
                  <button
                    type="button"
                    className="button ghost small"
                    disabled={!currentPositive.trim()}
                    onClick={() => void handleSaveFavorite(currentPositive, '')}
                  >
                    收藏
                  </button>
                  <button
                    type="button"
                    className="button ghost small"
                    disabled={!currentPositive}
                    onClick={() => setPositiveText('')}
                  >
                    <Trash2 size={12} aria-hidden />
                  </button>
                </div>
              </div>
              <textarea
                id="native-create-pos"
                rows={5}
                value={currentPositive}
                onChange={(e) => setPositiveText(e.target.value)}
                placeholder="输入正向提示词，或使用上方图像反推、AI 助手、词库、Danbooru、姿势服装图鉴一键写入…"
              />
            </div>

            {(negativeField || !schema?.runnable) && (
              <div className="field">
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 4 }}>
                  <label htmlFor="native-create-neg">
                    <strong>{negativeField ? negativeField.label : '负向提示词（草稿）'}</strong>
                    {targetField === 'negative' && <span className="pill" style={{ marginLeft: 6 }}>写入目标</span>}
                  </label>
                  <div className="actions" style={{ gap: 4 }}>
                    <button
                      type="button"
                      className="button ghost small"
                      disabled={!currentNegative.trim()}
                      onClick={() => void copyPrompt('negative')}
                    >
                      {copiedField === 'negative' ? <Check size={12} aria-hidden /> : <Copy size={12} aria-hidden />}
                      {copiedField === 'negative' ? '已复制' : '复制'}
                    </button>
                    <button
                      type="button"
                      className="button ghost small"
                      disabled={!currentNegative}
                      onClick={() => setNegativeText('')}
                    >
                      <Trash2 size={12} aria-hidden />
                    </button>
                  </div>
                </div>
                <textarea
                  id="native-create-neg"
                  rows={2}
                  value={currentNegative}
                  onChange={(e) => setNegativeText(e.target.value)}
                  placeholder="可选：负向提示词（lowres, bad anatomy, ...）"
                />
              </div>
            )}
          </div>
        </Card>

        {/* Dynamic Parameter Form (when runnable API workflow is loaded) */}
        {schema?.runnable && (
          <section className={styles.card}>
            <div className={styles.stack} style={{ gap: 12 }}>
              {/* Reference Images */}
              {imageFields.length > 0 && (
                <div className={styles.stack} style={{ gap: 8 }}>
                  <strong style={{ fontSize: '0.84rem' }}>参考图片</strong>
                  {imageFields.map((f) => {
                    const currentVal = String(formValues[f.key] ?? f.default ?? '');
                    const thumb = uploadedThumbs[f.key];
                    const busy = uploadingFieldKey === f.key;
                    return (
                      <div key={f.key} className={createStyles.imageInputCard}>
                        <div className={createStyles.imageThumb}>
                          {thumb ? <img src={thumb} alt="" /> : <ImageIcon size={20} className="muted" aria-hidden />}
                        </div>
                        <div style={{ flex: '1 1 160px', minWidth: 0 }}>
                          <strong style={{ fontSize: '0.84rem', display: 'block' }}>{f.label}</strong>
                          <span className="muted small" style={{ wordBreak: 'break-all' }}>
                            {currentVal || '未选择参考图'}
                          </span>
                        </div>
                        <div className="actions" style={{ gap: 6 }}>
                          <label className="button secondary small" style={{ cursor: busy ? 'wait' : 'pointer' }}>
                            {busy ? <Loader2 size={13} className={styles.spin} aria-hidden /> : <ImagePlus size={13} aria-hidden />}
                            上传图片
                            <input
                              type="file"
                              hidden
                              accept="image/png,image/jpeg,image/webp"
                              disabled={busy}
                              onChange={(e) => {
                                const file = e.target.files?.[0];
                                e.target.value = '';
                                if (file) void handleUploadImageFile(f.key, file);
                              }}
                            />
                          </label>
                          {gallery.length > 0 && (
                            <button
                              type="button"
                              className="button secondary small"
                              disabled={busy}
                              onClick={() => setStudioPickFieldKey(studioPickFieldKey === f.key ? null : f.key)}
                            >
                              从作品库选
                            </button>
                          )}
                        </div>
                        {studioPickFieldKey === f.key && (
                          <div className={orgStyles.coverPickerGrid} style={{ width: '100%' }}>
                            {gallery.filter((g) => (g.mime || '').startsWith('image/')).slice(0, 30).map((asset) => (
                              <button
                                key={asset.id}
                                type="button"
                                className={orgStyles.coverPickThumb}
                                title={asset.filename || asset.id}
                                onClick={() => void handlePickStudioAsset(f.key, asset)}
                              >
                                <img src={assetUrl(asset, true)} alt="" loading="lazy" />
                              </button>
                            ))}
                          </div>
                        )}
                      </div>
                    );
                  })}
                </div>
              )}

              {/* Resolution */}
              {(widthField || heightField) && (
                <div className={styles.stack} style={{ gap: 6 }}>
                  <div className={createStyles.ratioPills}>
                    {ASPECT_PRESETS.map((p) => {
                      const active = Number(formValues.width) === p.w && Number(formValues.height) === p.h;
                      return (
                        <button
                          key={p.label}
                          type="button"
                          className={createStyles.ratioPill}
                          data-active={active}
                          onClick={() => setFormValues((prev) => ({ ...prev, width: p.w, height: p.h }))}
                        >
                          {p.label} ({p.w}×{p.h})
                        </button>
                      );
                    })}
                  </div>
                  <div className={createStyles.sizeRow}>
                    {widthField && (
                      <label className="field">
                        <span>宽度</span>
                        <input
                          type="number"
                          min={widthField.min ?? 64}
                          max={widthField.max ?? 4096}
                          step={widthField.step ?? 8}
                          value={Number(formValues.width ?? widthField.default ?? 1024)}
                          onChange={(e) => setFormValues((prev) => ({ ...prev, width: Number(e.target.value) }))}
                        />
                      </label>
                    )}
                    {widthField && heightField && (
                      <button
                        type="button"
                        className="button secondary small"
                        title="交换宽高"
                        style={{ marginBottom: 2 }}
                        onClick={() =>
                          setFormValues((prev) => ({
                            ...prev,
                            width: prev.height ?? heightField.default,
                            height: prev.width ?? widthField.default,
                          }))
                        }
                      >
                        <ArrowLeftRight size={14} aria-hidden />
                      </button>
                    )}
                    {heightField && (
                      <label className="field">
                        <span>高度</span>
                        <input
                          type="number"
                          min={heightField.min ?? 64}
                          max={heightField.max ?? 4096}
                          step={heightField.step ?? 8}
                          value={Number(formValues.height ?? heightField.default ?? 1024)}
                          onChange={(e) => setFormValues((prev) => ({ ...prev, height: Number(e.target.value) }))}
                        />
                      </label>
                    )}
                  </div>
                </div>
              )}

              {/* Sampler / Seed / LoRA / Custom fields */}
              {(samplerFields.length > 0 || seedField || loraFields.length > 0 || customFields.length > 0) && (
                <div className={createStyles.paramGrid}>
                  {samplerFields.map(renderGenericField)}
                  {seedField && (
                    <div className="field" style={{ gridColumn: '1 / -1' }}>
                      <span>{seedField.label}</span>
                      <div className={createStyles.seedRow}>
                        <input
                          type="number"
                          disabled={randomizeSeed}
                          value={randomizeSeed ? -1 : Number(formValues[seedField.key] ?? seedField.default ?? 0)}
                          onChange={(e) => setFormValues((prev) => ({ ...prev, [seedField.key]: Number(e.target.value) }))}
                        />
                        <button
                          type="button"
                          className={orgStyles.toggleChip}
                          data-active={randomizeSeed}
                          onClick={() => setRandomizeSeed((v) => !v)}
                        >
                          <Dices size={13} aria-hidden />
                          {randomizeSeed ? '每次随机' : '固定种子'}
                        </button>
                        {lastUsedSeed != null && (
                          <button
                            type="button"
                            className="button secondary small"
                            title={`使用上次生成的种子：${lastUsedSeed}`}
                            onClick={() => {
                              setRandomizeSeed(false);
                              setFormValues((prev) => ({ ...prev, [seedField.key]: lastUsedSeed }));
                            }}
                          >
                            上次种子
                          </button>
                        )}
                      </div>
                    </div>
                  )}
                  {loraFields.map(renderGenericField)}
                  {customFields.map(renderGenericField)}
                </div>
              )}

              {submitError && <p className="status error" role="alert">{submitError}</p>}

              {/* Submit bar */}
              <div className={createStyles.submitBar}>
                <div className={createStyles.batchGroup}>
                  <span className="muted small">张数</span>
                  <Segmented<'1' | '2' | '3' | '4'>
                    ariaLabel="单次生成张数"
                    value={String(batchCount) as '1' | '2' | '3' | '4'}
                    onChange={(v) => setBatchCount(Number(v))}
                    options={[
                      { value: '1', label: '1' },
                      { value: '2', label: '2' },
                      { value: '3', label: '3' },
                      { value: '4', label: '4' },
                    ]}
                  />
                </div>
                <div className="actions" style={{ gap: 8 }}>
                  {activePromptIds.length > 0 && (
                    <button
                      type="button"
                      className="button danger small"
                      disabled={interrupting}
                      onClick={() => void handleInterrupt()}
                    >
                      <Square size={13} aria-hidden />
                      {interrupting ? '中断中…' : '中断当前'}
                    </button>
                  )}
                  <button
                    type="button"
                    className="button"
                    disabled={submitting || !nativeOnlineReady}
                    onClick={() => void handleSubmit()}
                  >
                    {submitting ? (
                      <><Loader2 size={15} className={styles.spin} aria-hidden />提交中…</>
                    ) : (
                      <><Play size={15} aria-hidden />{batchCount > 1 ? `生成 ${batchCount} 张` : '立即生成'}</>
                    )}
                  </button>
                </div>
              </div>
            </div>
          </section>
        )}
      </div>

      {/* ─────────────── RIGHT COLUMN: LIVE SESSION OUTPUT FEED ─────────────── */}
      <div className={createStyles.rightCol}>
        <section className={styles.card}>
          <div className={styles.cardHead}>
            <div>
              <h2>本次出图流</h2>
              <p className="muted small" style={{ margin: '2px 0 0' }}>
                直连原生 ComfyUI 输出，自动同步至 Google Drive「原生作品」（不额外占用 VPS 空间）。
              </p>
            </div>
            <div className="actions" style={{ gap: 6 }}>
              <button type="button" className="button secondary small" onClick={onOpenNativeGallery}>
                <HardDrive size={13} aria-hidden />原生作品库
              </button>
              {runs.length > 0 && (
                <button
                  type="button"
                  className="button ghost small"
                  onClick={() => setRuns([])}
                >
                  清空列表
                </button>
              )}
            </div>
          </div>

          {runs.length === 0 ? (
            <div style={{ padding: '36px 12px', textAlign: 'center', display: 'grid', gap: 8, justifyItems: 'center' }}>
              <Sparkles size={26} strokeWidth={1.4} className="muted" aria-hidden />
              <p className="muted small" style={{ margin: 0 }}>
                在左侧选择 API 工作流、编辑提示词并点击「立即生成」，出图会实时展示在这里。
              </p>
            </div>
          ) : (
            <div className={createStyles.outputFeed} style={{ marginTop: 10 }}>
              {runs.map((run) => (
                <div key={run.id} className={createStyles.runCard}>
                  <div className={createStyles.runHead}>
                    <div style={{ display: 'flex', alignItems: 'center', gap: 6, flexWrap: 'wrap' }}>
                      <strong style={{ fontSize: '0.84rem' }}>{run.workflowTitle}</strong>
                      <span className={orgStyles.miniBadge} data-tone={run.state === 'completed' ? 'active' : undefined}>
                        {run.state === 'running'
                          ? '生成中…'
                          : run.state === 'queued'
                            ? (run.queuePosition ? `排队第 ${run.queuePosition}` : '排队中…')
                            : run.state === 'completed'
                              ? '已完成'
                              : run.state === 'failed'
                                ? '失败'
                                : run.state === 'offline'
                                  ? '实例已断开'
                                  : '查询中…'}
                      </span>
                      {run.usedSeed != null && (
                        <span className={orgStyles.miniBadge}>Seed {run.usedSeed}</span>
                      )}
                    </div>
                    <button
                      type="button"
                      className="button ghost small"
                      title="将本次生成的提示词、种子与参数回填到左侧表单"
                      onClick={() => reuseRun(run)}
                    >
                      <RotateCcw size={12} aria-hidden />复用参数
                    </button>
                  </div>

                  {(run.state === 'running' || run.state === 'queued') && (
                    <p className="muted small" style={{ margin: 0, display: 'flex', alignItems: 'center', gap: 6 }}>
                      <Loader2 size={13} className={styles.spin} aria-hidden />
                      原生 ComfyUI 正在执行，完成后自动展示结果…
                    </p>
                  )}

                  {run.error && <p className="status error" style={{ margin: 0 }}>{run.error}</p>}

                  {run.outputs.length > 0 && (
                    <div className={createStyles.outputGrid}>
                      {run.outputs.map((out) => (
                        <div key={`${out.node_id}:${out.filename}`} className={createStyles.outputTile}>
                          <button
                            type="button"
                            className={createStyles.outputMediaBtn}
                            onClick={() => setLightboxOutput({ run, output: out })}
                          >
                            {out.media_kind === 'video' ? (
                              <video src={out.view_url} muted playsInline loop />
                            ) : (
                              <img src={out.view_url} alt={out.filename} loading="lazy" />
                            )}
                          </button>
                          <div className={createStyles.outputFoot}>
                            <span className="muted small" style={{ overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
                              {out.filename}
                            </span>
                            <div style={{ display: 'inline-flex', gap: 2 }}>
                              {out.media_kind === 'image' && (
                                <button
                                  type="button"
                                  className={orgStyles.iconBtn}
                                  title="反推此图提示词"
                                  onClick={() => void reverseOutput(out)}
                                >
                                  <ScanText size={13} aria-hidden />
                                </button>
                              )}
                              <a
                                className={orgStyles.iconBtn}
                                href={`${out.view_url}&download=true`}
                                download={out.filename}
                                title="下载原图"
                              >
                                <Download size={13} aria-hidden />
                              </a>
                            </div>
                          </div>
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              ))}
            </div>
          )}
        </section>
      </div>

      {/* ─────────────── MODALS & DRAWERS ─────────────── */}

      {wfPickerOpen && (
        <NativeCreateWorkflowPickerModal
          workflows={allSelectableWorkflows}
          categories={overview?.workflow_categories || []}
          gallery={gallery}
          selectedKey={selectedRef ? `${selectedRef.source}:${selectedRef.path}` : ''}
          onSelect={(wf) => {
            if (wf.source === 'warmup' || wf.source === 'comfy') {
              setSelectedRef({ source: wf.source, path: wf.path });
            }
            setWfPickerOpen(false);
          }}
          onClose={() => setWfPickerOpen(false)}
        />
      )}

      {customizerOpen && schema?.runnable && selectedRef && (
        <NativeCreateFieldCustomizerModal
          source={selectedRef.source}
          path={selectedRef.path}
          availableInputs={schema.available_inputs}
          customFields={schema.custom_fields}
          onClose={() => setCustomizerOpen(false)}
          onSaved={() => {
            setCustomizerOpen(false);
            onToast('已更新表单自定义字段', 'success');
            void fetchSchema(selectedRef);
          }}
        />
      )}

      {lightboxOutput && (
        <div className={styles.dialogBackdrop} role="presentation" onClick={() => setLightboxOutput(null)}>
          <section
            className={orgStyles.pickerDialog}
            style={{ maxWidth: 880 }}
            role="dialog"
            aria-modal="true"
            aria-label="预览输出"
            onClick={(e) => e.stopPropagation()}
          >
            <div className={orgStyles.pickerHead}>
              <div className={orgStyles.pickerHeadTitle}>
                <h2>{lightboxOutput.output.filename}</h2>
                {lightboxOutput.run.usedSeed != null && (
                  <span className={orgStyles.miniBadge}>Seed {lightboxOutput.run.usedSeed}</span>
                )}
              </div>
              <button type="button" className="iconButton" aria-label="关闭" onClick={() => setLightboxOutput(null)}>
                <X size={16} aria-hidden />
              </button>
            </div>
            {lightboxOutput.output.media_kind === 'video' ? (
              <video className={createStyles.lightboxImg} src={lightboxOutput.output.view_url} controls autoPlay playsInline />
            ) : (
              <img className={createStyles.lightboxImg} src={lightboxOutput.output.view_url} alt="" />
            )}
            <div className="actions" style={{ justifyContent: 'flex-end' }}>
              <button
                type="button"
                className="button secondary small"
                onClick={() => {
                  reuseRun(lightboxOutput.run);
                  setLightboxOutput(null);
                }}
              >
                <RotateCcw size={13} aria-hidden />复用本次参数
              </button>
              {lightboxOutput.output.media_kind === 'image' && (
                <button
                  type="button"
                  className="button secondary small"
                  onClick={() => {
                    const out = lightboxOutput.output;
                    setLightboxOutput(null);
                    void reverseOutput(out);
                  }}
                >
                  <ScanText size={13} aria-hidden />反推提示词
                </button>
              )}
              <a
                className="button small"
                href={`${lightboxOutput.output.view_url}&download=true`}
                download={lightboxOutput.output.filename}
              >
                <Download size={13} aria-hidden />下载原图
              </a>
            </div>
          </section>
        </div>
      )}

      {reverseOpen && (
        <ImageReverseModal
          projectId={projectId || 'default'}
          workflow={null}
          promptIsJson={false}
          realEnabled={realEnabled}
          initialProvider={provider}
          accounts={accounts}
          balances={balances}
          initialJob={activeReverseJob}
          initialSource={activeReverseSource}
          onJob={(job) => onJob?.(job)}
          onClose={() => {
            setReverseOpen(false);
            setActiveReverseJob(null);
            setActiveReverseSource(null);
          }}
          onApply={handleReverseApply}
        />
      )}

      <LlmPromptAssistantDrawer
        open={llmOpen}
        projectId={projectId}
        workflow={llmWorkflowContext}
        paramsSnapshot={formValues}
        currentPrompt={currentPositive}
        currentNegativePrompt={currentNegative}
        isJsonWorkflow={false}
        gallery={gallery}
        initialAsset={activeLlmAsset}
        onClearInitialAsset={() => setActiveLlmAsset(null)}
        onBackfill={handleLlmBackfill}
        onSaveToPromptLibrary={(pos, neg) => void handleSaveFavorite(pos, neg)}
        onOpenSettings={onOpenSettings}
        onClose={() => {
          setLlmOpen(false);
          setActiveLlmAsset(null);
        }}
      />

      {promptLibTab && (
        <PromptLibraryModal
          targetLabel={targetLabel}
          initialTab={promptLibTab}
          initialDialect={scratch.dialect}
          gallery={gallery}
          onAppend={handleAppendTags}
          onReplace={handleReplaceTags}
          onClose={() => setPromptLibTab(null)}
          onToast={onToast}
        />
      )}

      {danbooruOpen && (
        <DanbooruModal
          targetLabel={targetLabel}
          initialDialect={scratch.dialect}
          onAppend={handleAppendTags}
          onReplace={handleReplaceTags}
          onClose={() => setDanbooruOpen(false)}
          onToast={onToast}
        />
      )}

      {poseWearOpen && (
        <PoseWearModal
          targetLabel={targetLabel}
          initialDialect={scratch.dialect}
          onAppend={handleAppendTags}
          onReplace={handleReplaceTags}
          onClose={() => setPoseWearOpen(false)}
          onToast={onToast}
        />
      )}
    </div>
  );
}
