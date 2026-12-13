import { useCallback, useEffect, useMemo, useRef, useState, type ClipboardEvent } from 'react';
import {
  ArrowLeftRight,
  BookOpen,
  Bot,
  ChevronRight,
  Download,
  ExternalLink,
  Film,
  Grid2x2,
  Image as ImageIcon,
  Layers,
  Loader2,
  Minus,
  Pencil,
  Play,
  Plus,
  Puzzle,
  RefreshCw,
  RotateCcw,
  ScanText,
  SlidersHorizontal,
  Sparkles,
  Square,
  Star,
  Wifi,
  WifiOff,
  X,
  ZoomIn,
} from 'lucide-react';
import {
  apiMessage,
  fetchNativeOutputBytes,
  getNativeOutputs,
  type CuAccountOverview,
  type GalleryAsset,
  type GpuInstanceSummary,
  type GpuJob,
  type GpuWorkflow,
  type NativeOutputAsset,
  type Provider,
} from '../lib/gpu-api';
import type { GpuAccount } from '../components/AccountDirectory';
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
import { PromptAutocompleteInput } from '../components/PromptAutocompleteInput';
import { TagCapsuleEditor } from '../components/TagCapsuleEditor';
import { FixedPromptPanel } from '../components/FixedPromptPanel';
import { JsonPromptEditor } from '../components/JsonPromptEditor';
import { MaskEditorModal } from '../components/MaskEditorModal';
import { MossLayoutModal } from '../components/MossLayoutModal';
import { WorkflowCoverLightbox } from '../components/WorkflowCoverLightbox';
import {
  PromptBatchParserModal,
  type BatchApplySinglePayload,
  type BatchSubmitEntryPayload,
  type BatchSubmitOutcome,
} from '../components/PromptBatchParserModal';
import {
  NativeParamForm,
  NativeImageFieldsForm,
  type MaskEditorLaunchRequest,
} from '../components/NativeParamForm';
import {
  NativeH3MediaPanel,
  NativeH3VideoConfigSection,
  NativeVideoFieldsForm,
  SeedVR2VideoProfileBar,
} from '../components/NativeVideoControls';
import {
  alignH3Length,
  computeH3KeyframeIndices,
  type H3KeyframeDraft,
  type SeedVR2VideoProfilePreset,
} from '../lib/h3-video';
import { NativePresetPanel } from '../components/NativePresetPanel';
import { NativePresetLibraryModal } from '../components/NativePresetLibraryModal';
import {
  NativeCreateResults,
  type NativeOutputEntry,
  type NativeSessionRun,
} from '../components/NativeCreateResults';
import {
  NativeCreateFieldCustomizerModal,
  NativeCreateWorkflowPickerModal,
} from '../components/NativeCreateModals';
import { addPromptFavorite } from '../lib/prompt-library-api';
import {
  appendTagsToPrompt,
  detectWorkflowDialect,
  replacePromptWithTags,
  type PromptDialect,
} from '../lib/prompt-dialect';
import {
  composePrompt,
  defaultFixedPromptConfig,
  isFixedPromptActive,
  joinPromptParts,
  normalizeFixedPromptConfig,
  type FixedPromptConfig,
} from '../lib/fixed-prompts';
import { mergeJsonPrompt, parseJsonPrompt } from '../lib/json-prompt';
import {
  composeFixedPromptIntoMossLayout,
  hasNegativeTextConflicts,
  isAnyMossLayoutJson,
  isMossLayoutPrompt,
  isMossWorkflowMeta,
  normalizeLlmMossLayoutToCompiled,
  parseMossLayoutPrompt,
  rescaleCompiledMossLayout,
  snap16,
  stripNegativeTextConflicts,
  type MossLayoutLaunchRequest,
  type MossLayoutReferenceImage,
} from '../lib/moss-layout';
import { extractClipboardFiles, isCoveredByOtherModal } from '../lib/clipboard-paste';
import { detectMossVariantFromMeta, remainingBatchEntries } from '../lib/prompt-batch-params';
import { containsMixedPrompt, parseMultiPrompts } from '../lib/prompt-parser';
import type { WorkspaceOverview, WorkspaceWorkflowItem } from '../lib/native-workspace';
import {
  bindNativeWorkflowApi,
  getNativeWorkspaceOverview,
  nativeCoverInitial,
  nativeCoverTone,
  nativeWorkflowCoverUrl,
  nativeWorkflowTitle,
  peekCachedWorkspaceOverview,
} from '../lib/native-workflows-api';
import {
  createNativeCreatePreset,
  deleteNativeCreatePreset,
  getNativeCreateSchema,
  getNativeCreateStatus,
  getNativeModelPreparationStatus,
  interruptNativeCreate,
  prepareNativeCreateModels,
  saveNativeCreateFixedPrompts,
  submitNativeCreate,
  submitNativeCreateBatch,
  updateNativeCreatePreset,
  uploadNativeCreateImageFile,
  uploadNativeCreateStudioAsset,
  uploadNativeCreateVideoAsset,
  uploadNativeCreateVideoFile,
  type NativeCreateOutputItem,
  type NativeCreateSchemaResponse,
  type NativeModelPrepResult,
  type NativeWorkflowPreset,
} from '../lib/native-create-api';
import { Card } from '../components/ui';
import { ConfirmDialog, type ToastItem } from '../components/Feedback';
import promptLibStyles from '../components/PromptLibraryModals.module.css';
import orgStyles from '../components/WorkflowOrganizer.module.css';
import createStyles from './NativeCreatePage.module.css';
import styles from '../gpu.module.css';

const LAST_WF_STORAGE_KEY = 'studio-native-create-last-wf-v1';
const SCRATCH_STORAGE_KEY = 'studio-prompt-tools-scratch-v1';

/** 常用画幅（与 main 创作工作台保持一致，含比例图标与视频小尺寸自适应）。 */
const RATIOS = [
  { label: '1:1', rw: 1, rh: 1, size: [1024, 1024] as const },
  { label: '3:4', rw: 3, rh: 4, size: [832, 1216] as const },
  { label: '9:16', rw: 9, rh: 16, size: [768, 1344] as const },
  { label: '4:3', rw: 4, rh: 3, size: [1216, 832] as const },
  { label: '16:9', rw: 16, rh: 9, size: [1344, 768] as const },
] as const;

const roundTo = (value: number, step: number) => Math.max(step, Math.round(value / step) * step);

function buildSizes(defW: number, defH: number, step: number, min: number, max: number) {
  const area = defW * defH;
  const scale = area > 0 && area < 650_000;
  const clamp = (v: number) => Math.min(max, Math.max(min, v));
  return RATIOS.map((ratio) => {
    let w: number = ratio.size[0];
    let h: number = ratio.size[1];
    if (scale) {
      h = Math.sqrt((area * ratio.rh) / ratio.rw);
      w = (h * ratio.rw) / ratio.rh;
      w = roundTo(w, step);
      h = roundTo(h, step);
    }
    return { ...ratio, w: clamp(w), h: clamp(h) };
  });
}

type SelectedWorkflowRef = { source: 'comfy' | 'warmup'; path: string };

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

function loadPromptScratch(): { positive: string; negative: string; dialect: PromptDialect | null } {
  try {
    const raw = localStorage.getItem(SCRATCH_STORAGE_KEY);
    if (!raw) return { positive: '', negative: '', dialect: null };
    const parsed = JSON.parse(raw) as Record<string, unknown>;
    return {
      positive: typeof parsed.positive === 'string' ? parsed.positive : '',
      negative: typeof parsed.negative === 'string' ? parsed.negative : '',
      dialect: parsed.dialect === 'natural' ? 'natural' : parsed.dialect === 'anima' ? 'anima' : null,
    };
  } catch {
    return { positive: '', negative: '', dialect: null };
  }
}

function normalizeH3Keyframes(raw: unknown): H3KeyframeDraft[] {
  if (!Array.isArray(raw)) return [];
  return raw
    .map((item): H3KeyframeDraft | null => {
      if (typeof item === 'string' && item.trim()) return { image: item.trim(), frame_idx: null };
      if (item && typeof item === 'object' && typeof (item as { image?: unknown }).image === 'string') {
        const img = String((item as { image: string }).image).trim();
        if (!img) return null;
        const rawIdx = (item as { frame_idx?: unknown }).frame_idx;
        const frameIdx = rawIdx != null && rawIdx !== '' && Number.isFinite(Number(rawIdx)) ? Math.round(Number(rawIdx)) : null;
        return { image: img, frame_idx: frameIdx };
      }
      return null;
    })
    .filter((x): x is H3KeyframeDraft => x !== null);
}

function normalizeH3RefImages(raw: unknown): string[] {
  if (!Array.isArray(raw)) return [];
  return raw.map((x) => (typeof x === 'string' ? x.trim() : '')).filter(Boolean);
}

export interface LlmApplyToCreateRequest {
  token: string;
  workflowKey?: string | null;
  workflowTitle?: string | null;
  positive: string;
  negative: string;
  jsonText?: string | null;
}

export interface NativeCreatePageProps {
  desktop?: boolean;
  adminRole?: boolean;
  realEnabled: boolean;
  provider: Provider;
  accounts: GpuAccount[];
  balances?: CuAccountOverview[];
  instances: GpuInstanceSummary[];
  initialWorkflow?: SelectedWorkflowRef | null;
  onConsumeInitialWorkflow?: () => void;
  mossLayoutLaunch?: MossLayoutLaunchRequest | null;
  onConsumeMossLayoutLaunch?: () => void;
  llmApplyLaunch?: LlmApplyToCreateRequest | null;
  onConsumeLlmApplyLaunch?: () => void;
  reverseLaunch?: ReverseLaunchSource | null;
  onConsumeReverseLaunch?: () => void;
  reverseReview?: GpuJob | null;
  onConsumeReverseReview?: () => void;
  onJob?: (job: GpuJob) => void;
  onOpenNative: () => void;
  onOpenWorkflows: () => void;
  onOpenNativeGallery: () => void;
  onOpenSettings?: () => void;
  onRefreshUsage?: () => void | Promise<unknown>;
  onToast: (message: string, tone?: ToastItem['tone']) => void;
}

export function NativeCreatePage({
  desktop = true,
  adminRole = false,
  realEnabled,
  provider,
  accounts,
  balances,
  instances,
  initialWorkflow = null,
  onConsumeInitialWorkflow,
  mossLayoutLaunch = null,
  onConsumeMossLayoutLaunch,
  llmApplyLaunch = null,
  onConsumeLlmApplyLaunch,
  reverseLaunch = null,
  onConsumeReverseLaunch,
  reverseReview = null,
  onConsumeReverseReview,
  onJob,
  onOpenNative,
  onOpenWorkflows,
  onOpenNativeGallery,
  onOpenSettings,
  onRefreshUsage,
  onToast,
}: NativeCreatePageProps) {
  const initialCachedOverview = useMemo(() => peekCachedWorkspaceOverview(), []);
  const [overview, setOverview] = useState<WorkspaceOverview | null>(initialCachedOverview);
  const [loadingOverview, setLoadingOverview] = useState(!initialCachedOverview);
  const overviewSwrTimer = useRef<number | null>(null);
  const [selectedRef, setSelectedRef] = useState<SelectedWorkflowRef | null>(() => loadSavedWorkflowRef());

  const [schema, setSchema] = useState<NativeCreateSchemaResponse | null>(null);
  const [loadingSchema, setLoadingSchema] = useState(false);
  const [schemaError, setSchemaError] = useState('');

  const [formValues, setFormValues] = useState<Record<string, unknown>>({});
  const [scratch, setScratch] = useState(() => loadPromptScratch());
  const [customSizeOpen, setCustomSizeOpen] = useState(false);

  // Per-workflow fixed prompts & presets
  const [fixedPrompts, setFixedPrompts] = useState<FixedPromptConfig>(() => defaultFixedPromptConfig());
  const [fixedSyncing, setFixedSyncing] = useState(false);
  const fixedSaveTimer = useRef<number | null>(null);
  const [presets, setPresets] = useState<NativeWorkflowPreset[]>([]);
  const [selectedPresetId, setSelectedPresetId] = useState('');
  const [deletingPreset, setDeletingPreset] = useState<NativeWorkflowPreset | null>(null);

  // Generation controls
  const [batchCount, setBatchCount] = useState(1);
  const [randomizeSeed, setRandomizeSeed] = useState(true);
  const [lastUsedSeed, setLastUsedSeed] = useState<number | null>(null);
  const [submitting, setSubmitting] = useState(false);
  const [prepStatusText, setPrepStatusText] = useState('');
  const [interrupting, setInterrupting] = useState(false);
  const [submitError, setSubmitError] = useState('');
  const [presetLibraryOpen, setPresetLibraryOpen] = useState(false);

  // Image & video uploads
  const [uploadingFieldKey, setUploadingFieldKey] = useState('');
  const [uploadedThumbs, setUploadedThumbs] = useState<Record<string, string>>({});
  const [h3MediaThumbs, setH3MediaThumbs] = useState<Record<string, string>>({});
  const uploadedThumbsRef = useRef<Record<string, string>>({});
  const h3MediaThumbsRef = useRef<Record<string, string>>({});
  const alphaBaseThumbsRef = useRef<Record<string, string>>({});
  const mountedRef = useRef(true);
  const overviewSeqRef = useRef(0);
  const schemaSeqRef = useRef(0);
  const schemaAbortRef = useRef<AbortController | null>(null);
  const pendingReuseRef = useRef<{ source?: 'comfy' | 'warmup'; path?: string; values: Record<string, unknown> } | null>(null);
  const [nativeGalleryAssets, setNativeGalleryAssets] = useState<GalleryAsset[]>([]);
  const nativeGalleryLoadedRef = useRef(false);

  const revokeAllThumbs = useCallback(() => {
    const seen = new Set<string>();
    const collect = (map: Record<string, string>) => {
      Object.values(map).forEach((url) => {
        if (url.startsWith('blob:') && !seen.has(url)) {
          seen.add(url);
          URL.revokeObjectURL(url);
        }
      });
    };
    collect(uploadedThumbsRef.current);
    collect(h3MediaThumbsRef.current);
    collect(alphaBaseThumbsRef.current);
    uploadedThumbsRef.current = {};
    h3MediaThumbsRef.current = {};
    alphaBaseThumbsRef.current = {};
  }, []);

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
      schemaAbortRef.current?.abort();
      revokeAllThumbs();
    };
  }, [revokeAllThumbs]);

  // Live session runs & lightbox
  const [runs, setRuns] = useState<NativeSessionRun[]>([]);
  const [lightboxEntry, setLightboxEntry] = useState<NativeOutputEntry | null>(null);

  useEffect(() => {
    if (!lightboxEntry) return;
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === 'Escape') {
        event.preventDefault();
        setLightboxEntry(null);
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [lightboxEntry]);

  // Modals & drawers
  const [wfPickerOpen, setWfPickerOpen] = useState(false);
  const [customizerOpen, setCustomizerOpen] = useState(false);
  const [reverseOpen, setReverseOpen] = useState(false);
  const [activeReverseSource, setActiveReverseSource] = useState<ReverseLaunchSource | null>(null);
  const [activeReverseJob, setActiveReverseJob] = useState<GpuJob | null>(null);
  const [llmOpen, setLlmOpen] = useState(false);
  const [batchParser, setBatchParser] = useState<{ open: boolean; initialText: string }>({
    open: false,
    initialText: '',
  });
  const [dismissedMixedPrompt, setDismissedMixedPrompt] = useState('');
  const [mossLayoutModal, setMossLayoutModal] = useState<{
    open: boolean;
    initialTab: 'inspector' | 'ai';
    initialReference?: MossLayoutReferenceImage | null;
    overridePrompt?: string;
    overrideWidth?: number;
    overrideHeight?: number;
  }>({
    open: false,
    initialTab: 'inspector',
    initialReference: null,
  });
  const [maskEditorReq, setMaskEditorReq] = useState<MaskEditorLaunchRequest | null>(null);
  const [brokenCovers, setBrokenCovers] = useState<Set<string>>(() => new Set());
  const [coverLightbox, setCoverLightbox] = useState<{ assetId: string; title: string } | null>(null);
  const resultsAnchorRef = useRef<HTMLElement | null>(null);
  const [promptModal, setPromptModal] = useState<
    | { kind: 'library'; target: 'positive' | 'negative' }
    | { kind: 'posewear'; target: 'positive' | 'negative' }
    | { kind: 'danbooru'; target: 'positive' | 'negative' }
    | null
  >(null);

  // Native instance status
  const activeNativeInstance = useMemo(
    () =>
      instances.find(
        (i) =>
          !i.runtime_deleted
          && i.instance_pool === 'native'
          && ['requested', 'allocating', 'preparing', 'ready', 'busy', 'retained_idle'].includes(
            String(i.state || '').toLowerCase(),
          ),
      ) || null,
    [instances],
  );
  const nativeOnlineReady = Boolean(
    activeNativeInstance
    && ['ready', 'busy', 'retained_idle'].includes(String(activeNativeInstance.state || '').toLowerCase()),
  );
  const nativeStarting = Boolean(activeNativeInstance && !nativeOnlineReady);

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

  // External handoffs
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
    if (!mossLayoutLaunch) return;
    const req = mossLayoutLaunch;
    const rawKey = String(req.workflowKey || '');
    const sep = rawKey.indexOf(':');
    const wfSource = sep > 0 ? rawKey.slice(0, sep) : '';
    const wfPath = sep > 0 ? rawKey.slice(sep + 1) : '';
    const targetRef: SelectedWorkflowRef | null =
      (wfSource === 'comfy' || wfSource === 'warmup') && wfPath
        ? { source: wfSource, path: wfPath }
        : null;

    const patchValues: Record<string, unknown> = {};
    if (req.prompt) patchValues.positive_prompt = req.prompt;
    if (req.width && req.width >= 256) patchValues.width = snap16(req.width);
    if (req.height && req.height >= 256) patchValues.height = snap16(req.height);

    const schemaReadyForSelected = Boolean(
      schema
      && !loadingSchema
      && selectedRef
      && schema.source === selectedRef.source
      && schema.path === selectedRef.path,
    );

    if (targetRef && (selectedRef?.source !== targetRef.source || selectedRef?.path !== targetRef.path)) {
      if (Object.keys(patchValues).length > 0) {
        pendingReuseRef.current = {
          source: targetRef.source,
          path: targetRef.path,
          values: patchValues,
        };
      }
      setSelectedRef(targetRef);
    } else if (Object.keys(patchValues).length > 0) {
      if (!schemaReadyForSelected) {
        pendingReuseRef.current = {
          source: (targetRef || selectedRef)?.source,
          path: (targetRef || selectedRef)?.path,
          values: patchValues,
        };
      }
      setFormValues((prev) => ({ ...prev, ...patchValues }));
    }

    if (req.prompt) {
      setScratch((prev) => ({ ...prev, positive: req.prompt! }));
    }
    if (req.seed != null) {
      setLastUsedSeed(req.seed);
    }

    const refItem: MossLayoutReferenceImage = {
      id: `gallery:${req.token}`,
      label: req.label,
      imageUrl: req.imageUrl,
      ...(req.prompt ? { prompt: req.prompt } : {}),
      ...(req.width ? { width: snap16(req.width) } : {}),
      ...(req.height ? { height: snap16(req.height) } : {}),
      ...(req.seed != null ? { seed: req.seed } : {}),
      source: 'gallery',
    };
    setMossLayoutModal({
      open: true,
      initialTab: 'inspector',
      initialReference: refItem,
      overridePrompt: req.prompt || undefined,
      overrideWidth: req.width ? snap16(req.width) : undefined,
      overrideHeight: req.height ? snap16(req.height) : undefined,
    });
    onConsumeMossLayoutLaunch?.();
  }, [mossLayoutLaunch, selectedRef, schema, loadingSchema, onConsumeMossLayoutLaunch]);

  useEffect(() => {
    if (!llmApplyLaunch) return;
    const req = llmApplyLaunch;
    const rawKey = String(req.workflowKey || '');
    const sep = rawKey.indexOf(':');
    const wfSource = sep > 0 ? rawKey.slice(0, sep) : '';
    const wfPath = sep > 0 ? rawKey.slice(sep + 1) : '';
    const targetRef: SelectedWorkflowRef | null =
      (wfSource === 'comfy' || wfSource === 'warmup') && wfPath
        ? { source: wfSource, path: wfPath }
        : null;

    const patchValues: Record<string, unknown> = {};
    let resolvedPositive = '';
    const candidateJson = req.jsonText || req.positive || '';
    let appliedMossLayout = false;
    if (candidateJson && isAnyMossLayoutJson(candidateJson)) {
      const normalized = normalizeLlmMossLayoutToCompiled(candidateJson, 1024, 1024);
      if (normalized.ok) {
        resolvedPositive = normalized.compiled;
        patchValues.positive_prompt = normalized.compiled;
        patchValues.width = normalized.width;
        patchValues.height = normalized.height;
        appliedMossLayout = true;
      }
    }
    if (!appliedMossLayout) {
      if (req.jsonText && req.jsonText.trim()) {
        resolvedPositive = req.jsonText;
        patchValues.positive_prompt = req.jsonText;
      } else if (req.positive && req.positive.trim()) {
        resolvedPositive = req.positive;
        patchValues.positive_prompt = req.positive;
      }
    }
    if (req.negative && req.negative.trim()) {
      patchValues.negative_prompt = req.negative;
    }

    const schemaReadyForSelected = Boolean(
      schema
      && !loadingSchema
      && selectedRef
      && schema.source === selectedRef.source
      && schema.path === selectedRef.path,
    );

    const switchingWorkflow = Boolean(
      targetRef && (selectedRef?.source !== targetRef.source || selectedRef?.path !== targetRef.path),
    );

    if (switchingWorkflow && targetRef) {
      if (Object.keys(patchValues).length > 0) {
        pendingReuseRef.current = {
          source: targetRef.source,
          path: targetRef.path,
          values: patchValues,
        };
      }
      setSelectedRef(targetRef);
    } else if (Object.keys(patchValues).length > 0) {
      if (!schemaReadyForSelected) {
        pendingReuseRef.current = {
          source: (targetRef || selectedRef)?.source,
          path: (targetRef || selectedRef)?.path,
          values: patchValues,
        };
      }
      setFormValues((prev) => ({ ...prev, ...patchValues }));
    }

    if (resolvedPositive) {
      setScratch((prev) => ({ ...prev, positive: resolvedPositive }));
    }
    if (req.negative && req.negative.trim()) {
      setScratch((prev) => ({ ...prev, negative: req.negative }));
    }

    const wfLabel = req.workflowTitle || wfPath;
    onToast(
      switchingWorkflow && wfLabel
        ? `已切换到「${wfLabel}」并填入提示词`
        : appliedMossLayout
          ? '已套用历史 MOSS 坐标排版提示词到创作表单'
          : '已将历史提示词填入创作表单',
      'success',
    );
    onConsumeLlmApplyLaunch?.();
  }, [llmApplyLaunch, selectedRef, schema, loadingSchema, onToast, onConsumeLlmApplyLaunch]);

  // Load workspace overview (instant local cache + SWR background sync)
  const loadOverview = useCallback(async (forceRefresh = false, silentFollowUp = false) => {
    const seq = ++overviewSeqRef.current;
    if (overviewSwrTimer.current != null) {
      window.clearTimeout(overviewSwrTimer.current);
      overviewSwrTimer.current = null;
    }
    if (!silentFollowUp && !peekCachedWorkspaceOverview()) {
      setLoadingOverview(true);
    }
    try {
      const data = await getNativeWorkspaceOverview(forceRefresh);
      if (!mountedRef.current || seq !== overviewSeqRef.current) return;
      setOverview(data);
      if (data.cache_refreshing && !forceRefresh && !silentFollowUp) {
        overviewSwrTimer.current = window.setTimeout(() => {
          overviewSwrTimer.current = null;
          if (mountedRef.current) {
            void loadOverview(false, true);
          }
        }, 1800);
      }
    } catch {
      /* handled softly */
    } finally {
      if (mountedRef.current && seq === overviewSeqRef.current) {
        setLoadingOverview(false);
      }
    }
  }, []);

  useEffect(() => {
    void loadOverview(false);
    return () => {
      overviewSeqRef.current += 1;
      if (overviewSwrTimer.current != null) {
        window.clearTimeout(overviewSwrTimer.current);
        overviewSwrTimer.current = null;
      }
    };
  }, [loadOverview]);

  const allSelectableWorkflows = useMemo<WorkspaceWorkflowItem[]>(() => {
    if (!overview?.workflows) return [];
    const active = overview.workflows.active || [];
    const standaloneWarmups = (overview.workflows.warmup || []).filter((w) => !w.bound_to_canvas_path);
    return [...active, ...standaloneWarmups].filter((w) => !w.hidden);
  }, [overview]);

  const isWfRunnable = (w: WorkspaceWorkflowItem) =>
    w.source === 'warmup' || Boolean(w.bound_api_exists) || Boolean(w.api_runnable);

  // Quick-switch strip: prioritize favorites + runnable workflows (bound canvas or pure API)
  const quickSwitchWorkflows = useMemo<WorkspaceWorkflowItem[]>(() => {
    return [...allSelectableWorkflows]
      .sort((a, b) => {
        const favDiff = (b.favorite ? 1 : 0) - (a.favorite ? 1 : 0);
        if (favDiff !== 0) return favDiff;
        const runDiff = (isWfRunnable(a) ? 0 : 1) - (isWfRunnable(b) ? 0 : 1);
        if (runDiff !== 0) return runDiff;
        return (b.last_prepared_at || 0) - (a.last_prepared_at || 0)
          || nativeWorkflowTitle(a).localeCompare(nativeWorkflowTitle(b));
      })
      .slice(0, 8);
  }, [allSelectableWorkflows]);

  // Auto-pick first runnable workflow if nothing selected yet
  useEffect(() => {
    if (selectedRef || !allSelectableWorkflows.length) return;
    const firstFavRunnable = allSelectableWorkflows.find((w) => isWfRunnable(w) && w.favorite);
    const firstRunnable = allSelectableWorkflows.find((w) => isWfRunnable(w));
    const chosen = firstFavRunnable || firstRunnable || allSelectableWorkflows[0];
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
    schemaAbortRef.current?.abort();
    const controller = new AbortController();
    schemaAbortRef.current = controller;
    const seq = ++schemaSeqRef.current;

    setLoadingSchema(true);
    setSchemaError('');
    setSubmitError('');
    setSelectedPresetId('');
    setCustomSizeOpen(false);
    revokeAllThumbs();
    setUploadedThumbs({});
    setH3MediaThumbs({});
    try {
      const data = await getNativeCreateSchema(ref.source, ref.path, controller.signal);
      if (!mountedRef.current || seq !== schemaSeqRef.current) return;
      setSchema(data);
      const defaults: Record<string, unknown> = {};
      for (const f of data.fields) {
        defaults[f.key] = f.default;
      }
      const pendingReuse = pendingReuseRef.current;
      if (
        pendingReuse
        && (!pendingReuse.source || pendingReuse.source === ref.source)
        && (!pendingReuse.path || pendingReuse.path === ref.path)
      ) {
        pendingReuseRef.current = null;
        Object.assign(defaults, pendingReuse.values);
      }
      setFormValues(defaults);
      setFixedPrompts(normalizeFixedPromptConfig(data.fixed_prompts));
      setPresets(data.presets || []);
      if (typeof defaults.positive_prompt === 'string' && defaults.positive_prompt.trim()) {
        setScratch((prev) => ({ ...prev, positive: prev.positive || String(defaults.positive_prompt) }));
      }
      if (typeof defaults.negative_prompt === 'string' && defaults.negative_prompt.trim()) {
        setScratch((prev) => ({ ...prev, negative: prev.negative || String(defaults.negative_prompt) }));
      }
    } catch (cause) {
      if (controller.signal.aborted || !mountedRef.current || seq !== schemaSeqRef.current) return;
      setSchema(null);
      setFixedPrompts(defaultFixedPromptConfig());
      setPresets([]);
      setSchemaError(apiMessage(cause));
    } finally {
      if (mountedRef.current && seq === schemaSeqRef.current) {
        setLoadingSchema(false);
      }
    }
  }, [revokeAllThumbs]);

  useEffect(() => {
    if (!selectedRef) {
      schemaAbortRef.current?.abort();
      setSchema(null);
      return;
    }
    void fetchSchema(selectedRef);
  }, [selectedRef, fetchSchema]);

  useEffect(() => {
    if (!llmOpen && promptModal?.kind !== 'library') return;
    if (nativeGalleryLoadedRef.current) return;
    nativeGalleryLoadedRef.current = true;
    void getNativeOutputs({ limit: 48 })
      .then((res) => {
        if (!mountedRef.current) return;
        const mapped: GalleryAsset[] = (res.items || [])
          .filter((item) => String(item.mime || '').toLowerCase().startsWith('image/'))
          .map((item) => ({
            id: `native:${item.id}`,
            project_id: '',
            filename: item.filename,
            mime: item.mime,
            size: item.size,
            created_at: item.created_at || item.modified_at || undefined,
            thumbnail_url: item.thumbnail_url,
            download_url: item.content_url,
            metadata: {
              workflow_key: item.workflow_key || undefined,
              width: item.width || undefined,
              height: item.height || undefined,
            },
          }));
        setNativeGalleryAssets(mapped);
      })
      .catch(() => {
        nativeGalleryLoadedRef.current = false;
      });
  }, [llmOpen, promptModal]);

  // Debounced persist of fixed prompts
  const handleFixedPromptsChange = useCallback(
    (next: FixedPromptConfig) => {
      setFixedPrompts(next);
      if (!selectedRef) return;
      if (fixedSaveTimer.current != null) window.clearTimeout(fixedSaveTimer.current);
      setFixedSyncing(true);
      const refSnapshot = selectedRef;
      fixedSaveTimer.current = window.setTimeout(() => {
        void saveNativeCreateFixedPrompts(refSnapshot.source, refSnapshot.path, next)
          .catch(() => {
            /* keep local edits */
          })
          .finally(() => setFixedSyncing(false));
      }, 450);
    },
    [selectedRef],
  );

  useEffect(() => () => {
    if (fixedSaveTimer.current != null) window.clearTimeout(fixedSaveTimer.current);
  }, []);

  // Group fields matching main's 3-layer UX (prompt / image / size / options / advanced)
  const positiveField = useMemo(
    () => schema?.fields.find((f) => f.kind === 'prompt_positive') || null,
    [schema],
  );
  const negativeField = useMemo(
    () => schema?.fields.find((f) => f.kind === 'prompt_negative') || null,
    [schema],
  );
  const imageFields = useMemo(
    () => (schema?.fields || []).filter((f) => f.section === 'image'),
    [schema],
  );
  const videoFields = useMemo(
    () => (schema?.fields || []).filter((f) => f.section === 'video'),
    [schema],
  );
  const videoProfile = schema?.video_profile || null;
  const h3Mode = videoProfile?.h3_mode || null;
  const isSeedvr2Video = Boolean(videoProfile?.seedvr2_video);
  const h3Keyframes = useMemo<H3KeyframeDraft[]>(
    () => normalizeH3Keyframes(formValues.h3_keyframes),
    [formValues.h3_keyframes],
  );
  const h3RefImages = useMemo<string[]>(
    () => normalizeH3RefImages(formValues.h3_ref_images),
    [formValues.h3_ref_images],
  );
  const widthField = useMemo(
    () => (schema?.fields || []).find((f) => f.key === 'width') || null,
    [schema],
  );
  const heightField = useMemo(
    () => (schema?.fields || []).find((f) => f.key === 'height') || null,
    [schema],
  );
  const optionFields = useMemo(
    () => (schema?.fields || []).filter((f) => f.section === 'options' || f.section === 'lora' || f.section === 'custom'),
    [schema],
  );
  const advancedFields = useMemo(
    () => (schema?.fields || []).filter((f) => f.section === 'sampler' || f.section === 'params'),
    [schema],
  );

  const promptIsJson = Boolean(positiveField?.is_json);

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

  const patchFormValue = useCallback((key: string, value: unknown) => {
    setFormValues((prev) => ({ ...prev, [key]: value }));
  }, []);

  const updateH3Keyframes = useCallback(
    (updater: H3KeyframeDraft[] | ((prev: H3KeyframeDraft[]) => H3KeyframeDraft[])) => {
      setFormValues((prev) => {
        const current = normalizeH3Keyframes(prev.h3_keyframes);
        const next = typeof updater === 'function' ? updater(current) : updater;
        return { ...prev, h3_keyframes: next };
      });
    },
    [],
  );

  const updateH3RefImages = useCallback(
    (updater: string[] | ((prev: string[]) => string[])) => {
      setFormValues((prev) => {
        const current = normalizeH3RefImages(prev.h3_ref_images);
        const next = typeof updater === 'function' ? updater(current) : updater;
        return { ...prev, h3_ref_images: next };
      });
    },
    [],
  );

  // Workflow metadata & dialect
  const selectedTitle = selectedWorkflowItem
    ? nativeWorkflowTitle(selectedWorkflowItem)
    : selectedRef
      ? nativeWorkflowTitle({ path: selectedRef.path, display_name: schema?.display_name })
      : '请选择原生工作流';
  const selectedCoverId = selectedWorkflowItem?.cover_asset_id || schema?.cover_asset_id || null;
  const selectedCoverUrl = selectedCoverId && !brokenCovers.has(selectedCoverId)
    ? nativeWorkflowCoverUrl(selectedCoverId, true)
    : null;
  const selectedCategory = selectedWorkflowItem?.category || schema?.category || null;
  const selectedSubtitle = selectedWorkflowItem?.description || schema?.description || selectedRef?.path || '';

  const autoDialect = useMemo<PromptDialect>(
    () => detectWorkflowDialect(selectedRef?.path, selectedCategory, selectedTitle),
    [selectedTitle, selectedCategory, selectedRef],
  );

  const effectiveDialect: PromptDialect = scratch.dialect ?? autoDialect;

  // Resolution presets matching main's ratioGrid
  const sizeStep = Number(widthField?.step || heightField?.step || 8) || 8;
  const minSide = Number(widthField?.min || heightField?.min || 64) || 64;
  const maxSide = Number(widthField?.max || heightField?.max || 4096) || 4096;
  const defW = Number(widthField?.default || 1024) || 1024;
  const defH = Number(heightField?.default || 1024) || 1024;
  const sizes = useMemo(
    () => buildSizes(defW, defH, sizeStep, minSide, maxSide),
    [defW, defH, sizeStep, minSide, maxSide],
  );
  const curW = Number(formValues.width ?? defW);
  const curH = Number(formValues.height ?? defH);
  const matchedRatio = sizes.find((s) => s.w === curW && s.h === curH);
  const showCustomSize = customSizeOpen || (!matchedRatio && Boolean(widthField || heightField));

  const isMossWorkflow = useMemo(() => {
    if (isMossWorkflowMeta(selectedRef?.path, schema?.preset_id, selectedTitle)) return true;
    return Boolean(
      (schema?.available_inputs || []).some((inp) => {
        const val = typeof inp.default === 'string' ? inp.default : '';
        return /\bmoss(?:[-_ ]?image)?\b/i.test(val.replace(/[_./\\-]+/g, ' '));
      }),
    );
  }, [selectedRef?.path, schema?.preset_id, schema?.available_inputs, selectedTitle]);
  const mossVariant = useMemo(
    () =>
      detectMossVariantFromMeta(
        selectedRef?.path,
        schema?.preset_id,
        selectedTitle,
        (schema?.available_inputs || [])
          .map((inp) => (typeof inp.default === 'string' ? inp.default : ''))
          .filter(Boolean),
      ),
    [selectedRef?.path, schema?.preset_id, schema?.available_inputs, selectedTitle],
  );
  const isLayoutPrompt = useMemo(() => isMossLayoutPrompt(currentPositive), [currentPositive]);
  const mixedPromptBanner = useMemo(() => {
    if (promptIsJson || isLayoutPrompt) return null;
    const raw = currentPositive.trim();
    if (!raw || raw === dismissedMixedPrompt) return null;
    if (!containsMixedPrompt(raw)) return null;
    const parsed = parseMultiPrompts(raw);
    if (!parsed.length) return null;
    const hasParsedParams = parsed.some((it) => Object.keys(it.params || {}).length > 0 || Boolean(it.negative_prompt));
    if (parsed.length < 2 && !hasParsedParams) return null;
    return { count: parsed.length, raw };
  }, [promptIsJson, isLayoutPrompt, currentPositive, dismissedMixedPrompt]);
  const parsedMossLayout = useMemo(
    () => (isLayoutPrompt ? parseMossLayoutPrompt(currentPositive, curW, curH) : null),
    [isLayoutPrompt, currentPositive, curW, curH],
  );
  const mossNeedsSizeFix = Boolean(
    isLayoutPrompt && (parsedMossLayout?.outOfBounds || curW % 16 !== 0 || curH % 16 !== 0),
  );
  const mossHasNegConflict = Boolean(
    isLayoutPrompt && parsedMossLayout?.hasTextItems && hasNegativeTextConflicts(currentNegative),
  );

  // Advanced summary preview (e.g. "24步 · CFG 5.5 · euler")
  const advSummary = useMemo(() => {
    const parts: string[] = [];
    if (formValues.steps != null) parts.push(`${formValues.steps}步`);
    if (formValues.cfg != null) parts.push(`CFG ${formValues.cfg}`);
    else if (formValues.guidance != null) parts.push(`引导 ${formValues.guidance}`);
    if (typeof formValues.sampler_name === 'string' && formValues.sampler_name) parts.push(formValues.sampler_name);
    if (typeof formValues.scheduler === 'string' && formValues.scheduler) parts.push(formValues.scheduler);
    return parts.slice(0, 4).join(' · ');
  }, [formValues]);

  const visibleOptionFields = useMemo(() => {
    const defaultByKey = new Map<string, unknown>();
    for (const f of schema?.fields || []) defaultByKey.set(f.key, f.default);
    return optionFields.filter((field) => {
      if (!field.visible_when) return true;
      const depKey = field.visible_when.key;
      const curVal = formValues[depKey] !== undefined ? formValues[depKey] : defaultByKey.get(depKey);
      return curVal === field.visible_when.equals;
    });
  }, [optionFields, schema?.fields, formValues]);

  const optionModifiedCount = useMemo(() => {
    let count = 0;
    for (const f of visibleOptionFields) {
      const cur = formValues[f.key] !== undefined ? formValues[f.key] : f.default;
      const def = f.default;
      if (typeof cur === 'number' && typeof def === 'number') {
        if (Math.abs(cur - def) > 1e-6) count += 1;
      } else if (cur !== def) {
        count += 1;
      }
    }
    return count;
  }, [visibleOptionFields, formValues]);

  const resetOptionFields = useCallback(() => {
    setFormValues((prev) => {
      const next = { ...prev };
      for (const f of optionFields) {
        next[f.key] = f.default;
      }
      return next;
    });
  }, [optionFields]);

  // Prompt tools handlers
  const applyPromptLibraryTags = useCallback(
    (target: 'positive' | 'negative', tags: string[], mode: 'append' | 'replace') => {
      const current = target === 'positive' ? currentPositive : currentNegative;
      const next = mode === 'replace'
        ? replacePromptWithTags(tags)
        : appendTagsToPrompt(current, tags);
      if (target === 'positive') setPositiveText(next);
      else setNegativeText(next);
      onToast(
        mode === 'replace'
          ? `已替换${target === 'positive' ? '正向' : '负向'}提示词`
          : `已追加 ${tags.length} 条到${target === 'positive' ? '正向' : '负向'}提示词`,
        'success',
      );
    },
    [currentPositive, currentNegative, setPositiveText, setNegativeText, onToast],
  );

  const applyArtistsToFixedPrompt = useCallback(
    (tags: string[]) => {
      const nextText = appendTagsToPrompt(fixedPrompts.positive.text, tags);
      handleFixedPromptsChange({
        ...fixedPrompts,
        positive: { ...fixedPrompts.positive, enabled: true, text: nextText },
      });
      onToast(`已将 ${tags.length} 个画师标签加入固定提示词`, 'success');
    },
    [fixedPrompts, handleFixedPromptsChange, onToast],
  );

  const handleReverseApply = useCallback(
    (text: string, mode: ReverseApplyMode): string | undefined => {
      const clean = text.trim();
      if (!clean) return '反推结果为空';
      if (promptIsJson) {
        const parsed = parseJsonPrompt(clean);
        if (parsed.ok) {
          const base = parseJsonPrompt(currentPositive, { allowEmpty: true });
          const nextObj = mode === 'append' && base.ok ? mergeJsonPrompt(base.value, parsed.value) : parsed.value;
          setPositiveText(JSON.stringify(nextObj, null, 2));
        } else {
          setPositiveText(clean);
        }
      } else {
        setPositiveText(mode === 'replace' ? clean : appendTagsToPrompt(currentPositive, [clean]));
      }
      onToast(mode === 'replace' ? '已将反推结果填入正向提示词' : '已将反推结果追加到正向提示词', 'success');
      return undefined;
    },
    [promptIsJson, currentPositive, setPositiveText, onToast],
  );

  const applyReverseRatio = useCallback(
    (width: number, height: number) => {
      if (!widthField || !heightField || !width || !height) return;
      const score = (c: (typeof sizes)[number]) => Math.abs(Math.log((c.w / c.h) / (width / height)));
      const nearest = sizes.reduce((best, c) => (score(c) < score(best) ? c : best));
      setFormValues((prev) => ({ ...prev, width: nearest.w, height: nearest.h }));
    },
    [widthField, heightField, sizes],
  );

  const handleLlmBackfill = useCallback(
    (payload: LlmBackfillPayload): boolean => {
      const candidateJson = payload.jsonText || (payload.applyPositive ? payload.positive : '');
      if (candidateJson && payload.applyPositive && !promptIsJson && (isMossWorkflow || isAnyMossLayoutJson(candidateJson))) {
        const normalized = normalizeLlmMossLayoutToCompiled(candidateJson, curW, curH);
        if (normalized.ok) {
          setPositiveText(normalized.compiled);
          setFormValues((prev) => ({
            ...prev,
            ...(widthField ? { width: normalized.width } : {}),
            ...(heightField ? { height: normalized.height } : {}),
          }));
          if (normalized.hasTextItems && currentNegative && hasNegativeTextConflicts(currentNegative)) {
            const cleanedNeg = stripNegativeTextConflicts(currentNegative);
            if (cleanedNeg !== currentNegative) setNegativeText(cleanedNeg);
          }
          onToast('已套用 AI 生成的 MOSS 坐标排版，可点击「坐标排版」继续拖拽微调', 'success');
          return true;
        }
      }
      if (payload.jsonText && payload.applyPositive) {
        if (payload.mode === 'merge_json') {
          const parsed = parseJsonPrompt(payload.jsonText);
          const base = parseJsonPrompt(currentPositive, { allowEmpty: true });
          if (parsed.ok && base.ok) {
            setPositiveText(JSON.stringify(mergeJsonPrompt(base.value, parsed.value), null, 2));
            onToast('已合并回填结构化提示词', 'success');
            return true;
          }
        }
        setPositiveText(payload.jsonText);
        onToast('已回填结构化提示词', 'success');
        return true;
      }
      if (payload.applyPositive && typeof payload.positive === 'string') {
        setPositiveText(
          payload.mode === 'append'
            ? joinPromptParts(currentPositive, payload.positive, 'comma')
            : payload.positive,
        );
      }
      if (payload.applyNegative && typeof payload.negative === 'string') {
        setNegativeText(
          payload.mode === 'append'
            ? joinPromptParts(currentNegative, payload.negative, 'comma')
            : payload.negative,
        );
      }
      onToast('已回填到创作表单', 'success');
      return true;
    },
    [
      promptIsJson,
      isMossWorkflow,
      curW,
      curH,
      widthField,
      heightField,
      currentPositive,
      currentNegative,
      setPositiveText,
      setNegativeText,
      onToast,
    ],
  );

  const handleSaveFavorite = useCallback(
    async (positive: string, negative: string) => {
      const text = positive.trim() || negative.trim();
      if (!text) return;
      try {
        await addPromptFavorite(text, 'AI 助手', text.slice(0, 32));
        onToast('已保存到提示词收藏', 'success');
      } catch (err) {
        onToast(err instanceof Error ? err.message : '收藏失败', 'error');
      }
    },
    [onToast],
  );

  // Preset handlers
  const handleApplyPreset = useCallback(
    (preset: NativeWorkflowPreset) => {
      setFormValues((prev) => {
        const next = { ...prev };
        for (const [k, v] of Object.entries(preset.values || {})) {
          if (!preset.include_main_prompt && (k === 'positive_prompt' || k === 'negative_prompt')) continue;
          next[k] = v;
        }
        return next;
      });
      if (preset.include_main_prompt) {
        if (typeof preset.values?.positive_prompt === 'string') {
          setScratch((prev) => ({ ...prev, positive: String(preset.values.positive_prompt) }));
        }
        if (typeof preset.values?.negative_prompt === 'string') {
          setScratch((prev) => ({ ...prev, negative: String(preset.values.negative_prompt) }));
        }
      }
      if (preset.fixed_prompts) {
        handleFixedPromptsChange(normalizeFixedPromptConfig(preset.fixed_prompts));
      }
      onToast(`已应用预设「${preset.name}」`, 'success');
    },
    [handleFixedPromptsChange, onToast],
  );

  const buildPresetSnapshotValues = useCallback(
    (includeMainPrompt: boolean) => {
      const out: Record<string, unknown> = {};
      for (const [k, v] of Object.entries(formValues)) {
        if (!includeMainPrompt && (k === 'positive_prompt' || k === 'negative_prompt')) continue;
        out[k] = v;
      }
      return out;
    },
    [formValues],
  );

  const handleSavePreset = useCallback(
    async (name: string, includeMainPrompt: boolean) => {
      if (!selectedRef) return;
      try {
        const created = await createNativeCreatePreset({
          source: selectedRef.source,
          path: selectedRef.path,
          name,
          include_main_prompt: includeMainPrompt,
          values: buildPresetSnapshotValues(includeMainPrompt),
          fixed_prompts: fixedPrompts,
        });
        setPresets((prev) => [created, ...prev]);
        setSelectedPresetId(created.id);
        onToast(`已保存预设「${created.name}」`, 'success');
      } catch (cause) {
        onToast(apiMessage(cause), 'error');
      }
    },
    [selectedRef, buildPresetSnapshotValues, fixedPrompts, onToast],
  );

  const handleUpdatePreset = useCallback(
    async (preset: NativeWorkflowPreset, includeMainPrompt: boolean) => {
      if (!selectedRef) return;
      try {
        const updated = await updateNativeCreatePreset(preset.id, {
          source: selectedRef.source,
          path: selectedRef.path,
          include_main_prompt: includeMainPrompt,
          values: buildPresetSnapshotValues(includeMainPrompt),
          fixed_prompts: fixedPrompts,
        });
        setPresets((prev) => prev.map((p) => (p.id === updated.id ? updated : p)));
        onToast(`已更新预设「${updated.name}」`, 'success');
      } catch (cause) {
        onToast(apiMessage(cause), 'error');
      }
    },
    [selectedRef, buildPresetSnapshotValues, fixedPrompts, onToast],
  );

  const handleToggleStarPreset = useCallback(
    async (preset: NativeWorkflowPreset, nextStarred: boolean) => {
      if (!selectedRef) return;
      try {
        const updated = await updateNativeCreatePreset(preset.id, {
          source: selectedRef.source,
          path: selectedRef.path,
          starred: nextStarred,
        });
        setPresets((prev) => prev.map((p) => (p.id === updated.id ? updated : p)));
      } catch (cause) {
        onToast(apiMessage(cause), 'error');
      }
    },
    [selectedRef, onToast],
  );

  const handleClearPresetCover = useCallback(
    async (preset: NativeWorkflowPreset) => {
      if (!selectedRef) return;
      try {
        const updated = await updateNativeCreatePreset(preset.id, {
          source: selectedRef.source,
          path: selectedRef.path,
          cover_asset_id: null,
        });
        setPresets((prev) => prev.map((p) => (p.id === updated.id ? updated : p)));
        onToast('已清除预设封面', 'success');
      } catch (cause) {
        onToast(apiMessage(cause), 'error');
      }
    },
    [selectedRef, onToast],
  );

  const handleConfirmDeletePreset = useCallback(async () => {
    if (!deletingPreset || !selectedRef) return;
    const target = deletingPreset;
    setDeletingPreset(null);
    try {
      await deleteNativeCreatePreset(target.id, selectedRef.source, selectedRef.path);
      setPresets((prev) => prev.filter((p) => p.id !== target.id));
      if (selectedPresetId === target.id) setSelectedPresetId('');
      onToast(`已删除预设「${target.name}」`, 'success');
    } catch (cause) {
      onToast(apiMessage(cause), 'error');
    }
  }, [deletingPreset, selectedRef, selectedPresetId, onToast]);

  // Image uploads & clipboard paste
  const handleUploadImageFile = useCallback(
    async (
      fieldKey: string,
      file: File,
      options?: { rethrow?: boolean; preserveAlphaBase?: boolean; preserveAlphaBaseUrl?: string },
    ) => {
      if (!nativeOnlineReady) {
        const msg = '请先启动原生 ComfyUI 实例后再上传参考图';
        onToast(msg, 'warning');
        if (options?.rethrow) throw new Error(msg);
        return;
      }
      const seqAtStart = schemaSeqRef.current;
      setUploadingFieldKey(fieldKey);
      try {
        const res = await uploadNativeCreateImageFile(file);
        if (!mountedRef.current || schemaSeqRef.current !== seqAtStart) {
          return;
        }
        const val = res.subfolder ? `${res.subfolder}/${res.name}` : res.name;
        setFormValues((prev) => ({ ...prev, [fieldKey]: val }));
        const nextBlobUrl = URL.createObjectURL(file);
        setUploadedThumbs((prev) => {
          const oldUrl = prev[fieldKey];
          if (options?.preserveAlphaBase) {
            if (!alphaBaseThumbsRef.current[fieldKey]) {
              const baseToPreserve = oldUrl || options.preserveAlphaBaseUrl;
              if (baseToPreserve) {
                alphaBaseThumbsRef.current[fieldKey] = baseToPreserve;
              }
            } else if (
              oldUrl
              && oldUrl.startsWith('blob:')
              && oldUrl !== alphaBaseThumbsRef.current[fieldKey]
            ) {
              URL.revokeObjectURL(oldUrl);
            }
          } else {
            const oldBase = alphaBaseThumbsRef.current[fieldKey];
            if (oldBase && oldBase.startsWith('blob:') && oldBase !== oldUrl) {
              URL.revokeObjectURL(oldBase);
            }
            delete alphaBaseThumbsRef.current[fieldKey];
            if (oldUrl && oldUrl.startsWith('blob:')) URL.revokeObjectURL(oldUrl);
          }
          const next = { ...prev, [fieldKey]: nextBlobUrl };
          uploadedThumbsRef.current = next;
          return next;
        });
        onToast(`已上传参考图：${res.name}`, 'success');
      } catch (cause) {
        onToast(apiMessage(cause), 'error');
        if (options?.rethrow) throw cause;
      } finally {
        if (mountedRef.current && schemaSeqRef.current === seqAtStart) {
          setUploadingFieldKey('');
        }
      }
    },
    [nativeOnlineReady, onToast],
  );

  const handlePickNativeOutput = useCallback(
    async (fieldKey: string, asset: NativeOutputAsset) => {
      if (!nativeOnlineReady) {
        onToast('请先启动原生 ComfyUI 实例后再使用参考图', 'warning');
        return;
      }
      const seqAtStart = schemaSeqRef.current;
      setUploadingFieldKey(fieldKey);
      try {
        const bytes = await fetchNativeOutputBytes(asset.content_url);
        if (!mountedRef.current || schemaSeqRef.current !== seqAtStart) return;
        const copy = new Uint8Array(bytes.byteLength);
        copy.set(bytes);
        const file = new File([copy.buffer], asset.filename || 'reference.png', {
          type: asset.mime || 'image/png',
        });
        const res = await uploadNativeCreateImageFile(file);
        if (!mountedRef.current || schemaSeqRef.current !== seqAtStart) return;
        const val = res.subfolder ? `${res.subfolder}/${res.name}` : res.name;
        setFormValues((prev) => ({ ...prev, [fieldKey]: val }));
        const nextBlobUrl = URL.createObjectURL(file);
        setUploadedThumbs((prev) => {
          const oldUrl = prev[fieldKey];
          const oldBase = alphaBaseThumbsRef.current[fieldKey];
          if (oldBase && oldBase.startsWith('blob:') && oldBase !== oldUrl) {
            URL.revokeObjectURL(oldBase);
          }
          delete alphaBaseThumbsRef.current[fieldKey];
          if (oldUrl && oldUrl.startsWith('blob:')) URL.revokeObjectURL(oldUrl);
          const next = { ...prev, [fieldKey]: nextBlobUrl };
          uploadedThumbsRef.current = next;
          return next;
        });
        onToast(`已载入参考图：${res.name}`, 'success');
      } catch (cause) {
        if (mountedRef.current) onToast(apiMessage(cause), 'error');
      } finally {
        if (mountedRef.current && schemaSeqRef.current === seqAtStart) {
          setUploadingFieldKey('');
        }
      }
    },
    [nativeOnlineReady, onToast],
  );

  const handleUploadVideoFile = useCallback(
    async (fieldKey: string, file: File) => {
      if (!nativeOnlineReady) {
        onToast('请先启动原生 ComfyUI 实例后再上传源视频', 'warning');
        return;
      }
      const seqAtStart = schemaSeqRef.current;
      setUploadingFieldKey(fieldKey);
      try {
        const res = await uploadNativeCreateVideoFile(file);
        if (!mountedRef.current || schemaSeqRef.current !== seqAtStart) return;
        const remotePath = res.subfolder ? `${res.subfolder}/${res.name}` : res.name;
        const blobUrl = URL.createObjectURL(file);
        setFormValues((prev) => ({ ...prev, [fieldKey]: remotePath }));
        setUploadedThumbs((prev) => {
          const old = prev[fieldKey];
          if (old && old.startsWith('blob:')) URL.revokeObjectURL(old);
          const next = { ...prev, [fieldKey]: blobUrl };
          uploadedThumbsRef.current = next;
          return next;
        });
        onToast(`已上传源视频：${res.name}`, 'success');
      } catch (cause) {
        onToast(apiMessage(cause), 'error');
      } finally {
        if (mountedRef.current && schemaSeqRef.current === seqAtStart) {
          setUploadingFieldKey('');
        }
      }
    },
    [nativeOnlineReady, onToast],
  );

  const handlePickNativeVideoOutput = useCallback(
    async (fieldKey: string, asset: NativeOutputAsset) => {
      if (!nativeOnlineReady) {
        onToast('请先启动原生 ComfyUI 实例后再使用原生视频', 'warning');
        return;
      }
      const seqAtStart = schemaSeqRef.current;
      setUploadingFieldKey(fieldKey);
      try {
        const res = await uploadNativeCreateVideoAsset(`native:${asset.id}`);
        if (!mountedRef.current || schemaSeqRef.current !== seqAtStart) return;
        const remotePath = res.subfolder ? `${res.subfolder}/${res.name}` : res.name;
        setFormValues((prev) => ({ ...prev, [fieldKey]: remotePath }));
        setUploadedThumbs((prev) => {
          const old = prev[fieldKey];
          if (old && old.startsWith('blob:')) URL.revokeObjectURL(old);
          const next = { ...prev, [fieldKey]: asset.content_url };
          uploadedThumbsRef.current = next;
          return next;
        });
        onToast(`已从原生作品载入视频：${asset.filename || res.name}`, 'success');
      } catch (cause) {
        onToast(apiMessage(cause), 'error');
      } finally {
        if (mountedRef.current && schemaSeqRef.current === seqAtStart) {
          setUploadingFieldKey('');
        }
      }
    },
    [nativeOnlineReady, onToast],
  );

  const handleUploadH3MediaFile = useCallback(
    async (file: File): Promise<string | null> => {
      if (!nativeOnlineReady) {
        onToast('请先启动原生 ComfyUI 实例后再上传图片', 'warning');
        return null;
      }
      const seqAtStart = schemaSeqRef.current;
      setUploadingFieldKey('__h3_media__');
      try {
        const res = await uploadNativeCreateImageFile(file);
        if (!mountedRef.current || schemaSeqRef.current !== seqAtStart) return null;
        const remotePath = res.subfolder ? `${res.subfolder}/${res.name}` : res.name;
        const blobUrl = URL.createObjectURL(file);
        setH3MediaThumbs((prev) => {
          const next = { ...prev, [remotePath]: blobUrl };
          h3MediaThumbsRef.current = next;
          return next;
        });
        onToast(`已添加图片：${res.name}`, 'success');
        return remotePath;
      } catch (cause) {
        onToast(apiMessage(cause), 'error');
        return null;
      } finally {
        if (mountedRef.current && schemaSeqRef.current === seqAtStart) {
          setUploadingFieldKey('');
        }
      }
    },
    [nativeOnlineReady, onToast],
  );

  const handlePickH3NativeAsset = useCallback(
    async (asset: NativeOutputAsset): Promise<string | null> => {
      if (!nativeOnlineReady) {
        onToast('请先启动原生 ComfyUI 实例后再选取参考图', 'warning');
        return null;
      }
      const seqAtStart = schemaSeqRef.current;
      setUploadingFieldKey('__h3_media__');
      try {
        const res = await uploadNativeCreateStudioAsset(`native:${asset.id}`);
        if (!mountedRef.current || schemaSeqRef.current !== seqAtStart) return null;
        const remotePath = res.subfolder ? `${res.subfolder}/${res.name}` : res.name;
        setH3MediaThumbs((prev) => {
          const next = { ...prev, [remotePath]: asset.thumbnail_url || asset.content_url };
          h3MediaThumbsRef.current = next;
          return next;
        });
        onToast(`已从原生作品载入：${asset.filename || res.name}`, 'success');
        return remotePath;
      } catch (cause) {
        onToast(apiMessage(cause), 'error');
        return null;
      } finally {
        if (mountedRef.current && schemaSeqRef.current === seqAtStart) {
          setUploadingFieldKey('');
        }
      }
    },
    [nativeOnlineReady, onToast],
  );

  const handleApplySeedVR2VideoProfile = useCallback(
    (profile: SeedVR2VideoProfilePreset) => {
      setFormValues((prev) => ({ ...prev, ...profile.values }));
      onToast(`已应用「${profile.title}」超分档位`, 'success');
    },
    [onToast],
  );

  const handleFormPaste = useCallback(
    async (e: ClipboardEvent<HTMLDivElement>) => {
      if ((!imageFields.length && !h3Mode) || isCoveredByOtherModal(e.currentTarget)) return;
      const files = extractClipboardFiles(e.clipboardData).filter((f) => f.type.startsWith('image/'));
      if (!files.length) return;
      e.preventDefault();
      if (h3Mode === 'ref') {
        const maxItems = videoProfile?.max_ref_images || 9;
        if (h3RefImages.length >= maxItems) {
          onToast(`最多支持 ${maxItems} 张参考图`, 'warning');
          return;
        }
        const remoteName = await handleUploadH3MediaFile(files[0]);
        if (remoteName) {
          updateH3RefImages((prev) => (prev.length >= maxItems ? prev : [...prev, remoteName].slice(0, maxItems)));
        }
        return;
      }
      if (h3Mode === 'keyframes' || h3Mode === 'continue') {
        const maxItems = videoProfile?.max_keyframes || (h3Mode === 'continue' ? 8 : 9);
        if (h3Keyframes.length >= maxItems) {
          onToast(`最多支持 ${maxItems} 张关键帧`, 'warning');
          return;
        }
        const remoteName = await handleUploadH3MediaFile(files[0]);
        if (remoteName) {
          updateH3Keyframes((prev) =>
            prev.length >= maxItems ? prev : [...prev, { image: remoteName, frame_idx: null }].slice(0, maxItems),
          );
        }
        return;
      }
      const targetField = imageFields.find((f) => f.image_role !== 'mask') || imageFields[0];
      await handleUploadImageFile(targetField.key, files[0]);
    },
    [imageFields, h3Mode, videoProfile, h3RefImages.length, h3Keyframes.length, handleUploadH3MediaFile, updateH3RefImages, updateH3Keyframes, handleUploadImageFile, onToast],
  );

  const ensureNativeModelsPrepared = useCallback(
    async (
      ref: SelectedWorkflowRef,
      valuesForPrep: Record<string, unknown>,
      onStatus: (text: string) => void,
    ): Promise<boolean> => {
      onStatus('正在检查工作流所需模型…');
      let prep: NativeModelPrepResult = await prepareNativeCreateModels({
        source: ref.source,
        path: ref.path,
        values: valuesForPrep,
      });
      const formatPrepProgress = (res: NativeModelPrepResult): string => {
        const models = res.models || [];
        const active = models.find((m) => m.state === 'downloading') || models.find((m) => m.state === 'pending');
        if (!active) return '正在准备所需模型…';
        const doneCount = models.filter((m) => m.state === 'ready').length;
        const totalBytes = Number(active.total_bytes || active.size || 0);
        const curBytes = Number(active.bytes || 0);
        const pct = totalBytes > 0 && curBytes > 0 ? ` ${Math.min(99, Math.round((curBytes / totalBytes) * 100))}%` : '';
        const srcLabel = active.source === 'drive' ? '从 Drive 拉取' : active.source === 'external' ? '从公开外链下载' : '准备中';
        return `准备模型 (${doneCount}/${models.length})：${active.name || '模型'} · ${srcLabel}${pct}`;
      };
      if (prep.id && (!prep.state || prep.state === 'preparing')) {
        const prepId = prep.id;
        onStatus(formatPrepProgress(prep));
        const startedAt = Date.now();
        let isFirstPoll = true;
        while (isFirstPoll || prep.state === 'preparing') {
          if (!mountedRef.current) return false;
          if (Date.now() - startedAt > 25 * 60 * 1000) {
            throw new Error('模型下载等待超时，请检查 Colab 实例状态后重试');
          }
          const delayMs = isFirstPoll && (!prep.state || !(prep.models && prep.models.length > 0)) ? 200 : 1200;
          isFirstPoll = false;
          await new Promise((resolve) => window.setTimeout(resolve, delayMs));
          if (!mountedRef.current) return false;
          prep = await getNativeModelPreparationStatus(prepId);
          if (!mountedRef.current) return false;
          if (prep.state === 'preparing') {
            onStatus(formatPrepProgress(prep));
          }
        }
      }
      if (!mountedRef.current) return false;
      if (prep.state !== 'ready') {
        const failures = (prep.models || []).filter((m) => m.state !== 'ready');
        const detail = prep.message
          || failures.map((m) => `${m.category || 'model'}/${m.name || ''}：${m.error || m.state}`).join('；')
          || '模型准备失败，请检查模型库与网络连接';
        throw new Error(detail);
      }
      return true;
    },
    [],
  );

  // Submit generation (auto-prepares missing preset/local models + Fixed Prompts auto-composition!)
  const handleSubmit = useCallback(async () => {
    if (!selectedRef || !schema?.runnable || submitting) return;
    if (!nativeOnlineReady) {
      setSubmitError('原生 ComfyUI 尚未就绪，请先前往「原生 ComfyUI」启动实例。');
      return;
    }
    setSubmitting(true);
    setPrepStatusText('');
    setSubmitError('');
    try {
      const submitValues: Record<string, unknown> = { ...formValues };
      if (positiveField && !promptIsJson) {
        const rawPos = String(formValues[positiveField.key] ?? '');
        submitValues[positiveField.key] = isMossLayoutPrompt(rawPos)
          ? composeFixedPromptIntoMossLayout(rawPos, fixedPrompts.positive)
          : composePrompt(rawPos, fixedPrompts.positive);
      }
      if (negativeField) {
        submitValues[negativeField.key] = composePrompt(
          String(formValues[negativeField.key] ?? ''),
          fixedPrompts.negative,
        );
      }

      const ready = await ensureNativeModelsPrepared(selectedRef, submitValues, setPrepStatusText);
      if (!ready) return;

      setPrepStatusText('模型就绪，正在提交任务…');
      const res = await submitNativeCreate({
        source: selectedRef.source,
        path: selectedRef.path,
        values: submitValues,
        batch_count: batchCount,
        randomize_seed: randomizeSeed,
      });
      const title = schema.display_name || nativeWorkflowTitle({ path: selectedRef.path, display_name: null });
      const now = Date.now();
      const createdRuns: NativeSessionRun[] = res.items.map((item, idx) => ({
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
      setRuns((prev) => [...createdRuns, ...prev].slice(0, Math.max(40, Math.min(100, createdRuns.length + 20))));
      if (onRefreshUsage) void Promise.resolve(onRefreshUsage()).catch(() => {});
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
      setPrepStatusText('');
    }
  }, [
    selectedRef,
    schema,
    submitting,
    nativeOnlineReady,
    formValues,
    positiveField,
    negativeField,
    promptIsJson,
    fixedPrompts,
    ensureNativeModelsPrepared,
    batchCount,
    randomizeSeed,
    onRefreshUsage,
    onToast,
  ]);

  const handleBatchApplySingle = useCallback(
    (payload: BatchApplySinglePayload) => {
      setFormValues((prev) => ({ ...prev, ...payload.values }));
      setScratch((prev) => ({
        ...prev,
        positive: payload.positive,
        negative: payload.negative,
      }));
      setBatchCount(payload.count);
      setRandomizeSeed(payload.randomizeSeed);
      onToast(`已将「${payload.title}」填入创作表单`, 'success');
    },
    [onToast],
  );

  const handleBatchSubmit = useCallback(
    async ({
      entries,
      applyFixedPrompts,
      onProgress,
    }: {
      entries: BatchSubmitEntryPayload[];
      applyFixedPrompts: boolean;
      onProgress?: (text: string) => void;
    }): Promise<BatchSubmitOutcome> => {
      if (!selectedRef || !schema?.runnable) {
        throw new Error('当前工作流尚未绑定可执行 API，无法直接提交');
      }
      if (!nativeOnlineReady) {
        throw new Error('原生 ComfyUI 尚未就绪，请先前往「原生 ComfyUI」启动实例。');
      }
      if (!entries.length) {
        return { submittedCount: 0, remainingEntries: [] };
      }

      const composedEntries = entries.map((entry) => {
        const nextValues: Record<string, unknown> = { ...entry.values };
        if (applyFixedPrompts && positiveField && !promptIsJson) {
          const rawPos = String(nextValues[positiveField.key] ?? '');
          nextValues[positiveField.key] = isMossLayoutPrompt(rawPos)
            ? composeFixedPromptIntoMossLayout(rawPos, fixedPrompts.positive)
            : composePrompt(rawPos, fixedPrompts.positive);
        }
        if (applyFixedPrompts && negativeField) {
          nextValues[negativeField.key] = composePrompt(
            String(nextValues[negativeField.key] ?? ''),
            fixedPrompts.negative,
          );
        }
        return {
          title: entry.title,
          values: nextValues,
          batch_count: entry.batch_count,
          randomize_seed: entry.randomize_seed,
        };
      });

      setSubmitting(true);
      setSubmitError('');
      try {
        const ready = await ensureNativeModelsPrepared(selectedRef, composedEntries[0].values, (text) => {
          setPrepStatusText(text);
          onProgress?.(text);
        });
        if (!ready) {
          return { submittedCount: 0, remainingEntries: remainingBatchEntries(composedEntries, []) };
        }

        const submitMsg = `模型就绪，正在按序提交 ${composedEntries.length} 条分镜至原生 ComfyUI…`;
        setPrepStatusText(submitMsg);
        onProgress?.(submitMsg);

        const res = await submitNativeCreateBatch({
          source: selectedRef.source,
          path: selectedRef.path,
          base_values: formValues,
          items: composedEntries,
          randomize_seed: randomizeSeed,
        });

        const wfTitle = schema.display_name || nativeWorkflowTitle({ path: selectedRef.path, display_name: null });
        const now = Date.now();
        const createdRuns: NativeSessionRun[] = res.items.map((item, idx) => ({
          id: `${item.prompt_id}-${idx}`,
          promptId: item.prompt_id,
          workflowTitle: wfTitle,
          batchLabel: item.title || undefined,
          workflowSource: selectedRef.source,
          workflowPath: selectedRef.path,
          createdAt: now + idx,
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
        if (createdRuns.length > 0) {
          setRuns((prev) =>
            [...createdRuns, ...prev].slice(0, Math.max(40, Math.min(100, createdRuns.length + 20))),
          );
          if (onRefreshUsage) void Promise.resolve(onRefreshUsage()).catch(() => {});
        }

        const failedList = res.failed_items || [];
        if (failedList.length === 0) {
          onToast(
            `已按序提交 ${composedEntries.length} 条分镜（共 ${res.items.length} 张）至原生 ComfyUI`,
            'success',
          );
          return { submittedCount: res.items.length, remainingEntries: [] };
        }

        const errMsg = failedList.map((f) => `${f.title || `第 ${f.item_index + 1} 条`}：${f.error}`).join('；');
        onToast(`已入队 ${res.items.length} 张，部分分镜提交失败`, 'warning');
        return {
          submittedCount: res.items.length,
          remainingEntries: remainingBatchEntries(composedEntries, res.items),
          errorMessage: errMsg,
        };
      } catch (cause) {
        const msg = apiMessage(cause);
        setSubmitError(msg);
        onToast(msg, 'error');
        throw new Error(msg);
      } finally {
        setSubmitting(false);
        setPrepStatusText('');
      }
    },
    [
      selectedRef,
      schema,
      nativeOnlineReady,
      positiveField,
      negativeField,
      promptIsJson,
      fixedPrompts,
      ensureNativeModelsPrepared,
      formValues,
      randomizeSeed,
      onRefreshUsage,
      onToast,
    ],
  );

  const handleInterrupt = useCallback(async () => {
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
  }, [interrupting, onToast]);

  // Poll active runs
  const activePromptIds = useMemo(
    () =>
      runs
        .filter((r) => r.state === 'queued' || r.state === 'running' || r.state === 'unknown')
        .map((r) => r.promptId),
    [runs],
  );
  const activePromptIdsKey = activePromptIds.join(',');
  const activePromptIdsRef = useRef<string[]>(activePromptIds);
  activePromptIdsRef.current = activePromptIds;
  const statusPollSeqRef = useRef(0);

  useEffect(() => {
    if (!activePromptIdsKey) return;
    const controller = new AbortController();
    let timer: number | undefined;
    let inFlight = false;

    const clearTimer = () => {
      if (timer !== undefined) {
        window.clearTimeout(timer);
        timer = undefined;
      }
    };

    const schedule = () => {
      clearTimer();
      if (controller.signal.aborted || (typeof document !== 'undefined' && document.hidden)) return;
      timer = window.setTimeout(() => {
        void poll();
      }, 1800);
    };

    const poll = async () => {
      clearTimer();
      if (controller.signal.aborted || inFlight) return;
      const ids = activePromptIdsRef.current;
      if (!ids.length) return;
      inFlight = true;
      const seq = ++statusPollSeqRef.current;
      try {
        const res = await getNativeCreateStatus(ids, controller.signal);
        if (controller.signal.aborted || seq !== statusPollSeqRef.current) return;
        setRuns((prev) =>
          prev.map((run) => {
            const next = res.items[run.promptId];
            if (!next) return run;
            if (run.state === 'completed' && next.state !== 'completed') return run;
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
      } finally {
        inFlight = false;
        schedule();
      }
    };

    const onVisibilityChange = () => {
      if (controller.signal.aborted) return;
      if (document.hidden) {
        clearTimer();
      } else {
        void poll();
      }
    };

    if (typeof document !== 'undefined') {
      document.addEventListener('visibilitychange', onVisibilityChange);
    }

    if (typeof document === 'undefined' || !document.hidden) {
      void poll();
    }

    return () => {
      statusPollSeqRef.current += 1;
      controller.abort();
      clearTimer();
      if (typeof document !== 'undefined') {
        document.removeEventListener('visibilitychange', onVisibilityChange);
      }
    };
  }, [activePromptIdsKey]);

  // Output actions (reverse, use-as-reference, reuse params)
  const reverseOutput = useCallback(
    async (output: NativeCreateOutputItem) => {
      try {
        const resp = await fetch(output.view_url, { credentials: 'include' });
        if (!resp.ok) throw new Error(`读取输出失败（HTTP ${resp.status}）`);
        const blob = await resp.blob();
        const file = new File([blob], output.filename, { type: blob.type || 'image/png' });
        setActiveReverseJob(null);
        setActiveReverseSource({ kind: 'file', file, label: `原生出图 · ${output.filename}`, token: `${Date.now()}` });
        setReverseOpen(true);
      } catch (cause) {
        onToast(apiMessage(cause), 'error');
      }
    },
    [onToast],
  );

  const useOutputAsReference = useCallback(
    async (output: NativeCreateOutputItem) => {
      if (!imageFields.length && !h3Mode) return;
      if (h3Mode === 'ref') {
        const maxItems = videoProfile?.max_ref_images || 9;
        if (h3RefImages.length >= maxItems) {
          onToast(`最多支持 ${maxItems} 张参考图`, 'warning');
          return;
        }
      } else if (h3Mode === 'keyframes' || h3Mode === 'continue') {
        const maxItems = videoProfile?.max_keyframes || (h3Mode === 'continue' ? 8 : 9);
        if (h3Keyframes.length >= maxItems) {
          onToast(`最多支持 ${maxItems} 张关键帧`, 'warning');
          return;
        }
      }
      try {
        const resp = await fetch(output.view_url, { credentials: 'include' });
        if (!resp.ok) throw new Error(`读取输出失败（HTTP ${resp.status}）`);
        const blob = await resp.blob();
        const file = new File([blob], output.filename, { type: blob.type || 'image/png' });
        if (h3Mode === 'ref') {
          const maxItems = videoProfile?.max_ref_images || 9;
          const remoteName = await handleUploadH3MediaFile(file);
          if (remoteName) {
            setFormValues((prev) => {
              const current = normalizeH3RefImages(prev.h3_ref_images);
              if (current.length >= maxItems) return prev;
              return { ...prev, h3_ref_images: [...current, remoteName].slice(0, maxItems) };
            });
          }
          return;
        }
        if (h3Mode === 'keyframes' || h3Mode === 'continue') {
          const maxItems = videoProfile?.max_keyframes || (h3Mode === 'continue' ? 8 : 9);
          const remoteName = await handleUploadH3MediaFile(file);
          if (remoteName) {
            setFormValues((prev) => {
              const current = normalizeH3Keyframes(prev.h3_keyframes);
              if (current.length >= maxItems) return prev;
              const hasCustom = current.some((item) => item.frame_idx != null);
              const safeLen = alignH3Length(Number(prev.length ?? 124));
              const continueFrames = Number(prev.h3_continue_frames ?? 5);
              const indices = computeH3KeyframeIndices(current.length + 1, safeLen, {
                continueMode: h3Mode === 'continue',
                continueFrames,
                customFrames: hasCustom ? [...current.map((item) => item.frame_idx), null] : null,
              });
              const defaultFrameIdx = hasCustom ? (indices[current.length] ?? null) : null;
              return {
                ...prev,
                h3_keyframes: [...current, { image: remoteName, frame_idx: defaultFrameIdx }].slice(0, maxItems),
              };
            });
          }
          return;
        }
        const targetField = imageFields.find((f) => f.image_role !== 'mask') || imageFields[0];
        await handleUploadImageFile(targetField.key, file);
      } catch (cause) {
        onToast(apiMessage(cause), 'error');
      }
    },
    [imageFields, h3Mode, videoProfile, h3RefImages.length, h3Keyframes.length, handleUploadH3MediaFile, handleUploadImageFile, onToast],
  );

  const reuseRun = useCallback(
    (run: NativeSessionRun) => {
      const switchingWorkflow =
        selectedRef?.source !== run.workflowSource || selectedRef?.path !== run.workflowPath;
      if (switchingWorkflow) {
        pendingReuseRef.current = {
          source: run.workflowSource,
          path: run.workflowPath,
          values: { ...run.resolvedValues },
        };
        setSelectedRef({ source: run.workflowSource, path: run.workflowPath });
      } else {
        setFormValues((prev) => ({ ...prev, ...run.resolvedValues }));
      }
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
    },
    [selectedRef, onToast],
  );

  const recentMossReferences = useMemo<MossLayoutReferenceImage[]>(() => {
    const out: MossLayoutReferenceImage[] = [];
    for (const run of runs) {
      const rawPrompt = typeof run.resolvedValues?.positive_prompt === 'string'
        ? run.resolvedValues.positive_prompt
        : '';
      const hasMossPrompt = isMossLayoutPrompt(rawPrompt);
      const runW = Number(run.resolvedValues?.width);
      const runH = Number(run.resolvedValues?.height);
      for (const output of run.outputs) {
        if (output.media_kind !== 'image') continue;
        out.push({
          id: `session:${run.id}:${output.node_id}:${output.filename}`,
          label: `${output.filename}${run.usedSeed != null ? ` · Seed ${run.usedSeed}` : ''}`,
          imageUrl: output.view_url,
          ...(hasMossPrompt ? { prompt: rawPrompt } : {}),
          ...(Number.isFinite(runW) && runW >= 256 ? { width: snap16(runW) } : {}),
          ...(Number.isFinite(runH) && runH >= 256 ? { height: snap16(runH) } : {}),
          ...(run.usedSeed != null ? { seed: run.usedSeed } : {}),
          source: 'session',
        });
      }
    }
    return out;
  }, [runs]);

  const openMossLayoutEditor = useCallback(
    (initialTab: 'inspector' | 'ai' = 'inspector') => {
      const trimmed = currentPositive.trim();
      const matchedRecent = trimmed
        ? recentMossReferences.find((r) => r.prompt && r.prompt.trim() === trimmed) || null
        : null;
      setMossLayoutModal({
        open: true,
        initialTab,
        initialReference: matchedRecent,
      });
    },
    [currentPositive, recentMossReferences],
  );

  const openMossLayoutWithEntry = useCallback(
    (entry: NativeOutputEntry) => {
      reuseRun(entry.run);
      const rawPrompt = typeof entry.run.resolvedValues?.positive_prompt === 'string'
        ? entry.run.resolvedValues.positive_prompt
        : '';
      const runW = Number(entry.run.resolvedValues?.width);
      const runH = Number(entry.run.resolvedValues?.height);
      const w = Number.isFinite(runW) && runW >= 256 ? snap16(runW) : curW;
      const h = Number.isFinite(runH) && runH >= 256 ? snap16(runH) : curH;
      const refItem: MossLayoutReferenceImage = {
        id: `session:${entry.run.id}:${entry.output.node_id}:${entry.output.filename}`,
        label: `${entry.output.filename}${entry.run.usedSeed != null ? ` · Seed ${entry.run.usedSeed}` : ''}`,
        imageUrl: entry.output.view_url,
        ...(isMossLayoutPrompt(rawPrompt) ? { prompt: rawPrompt } : {}),
        width: w,
        height: h,
        ...(entry.run.usedSeed != null ? { seed: entry.run.usedSeed } : {}),
        source: 'session',
      };
      setMossLayoutModal({
        open: true,
        initialTab: 'inspector',
        initialReference: refItem,
        overridePrompt: rawPrompt || undefined,
        overrideWidth: w,
        overrideHeight: h,
      });
    },
    [reuseRun, curW, curH],
  );

  // LLM workflow context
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

  const activeFixedCount =
    (isFixedPromptActive(fixedPrompts.positive) ? 1 : 0)
    + (isFixedPromptActive(fixedPrompts.negative) ? 1 : 0);

  const submitButton = (
    <div className="actions" style={{ gap: 8 }}>
      {activePromptIds.length > 0 && (
        <button
          type="button"
          className="button danger small"
          disabled={interrupting}
          onClick={() => void handleInterrupt()}
        >
          <Square size={13} aria-hidden />
          {interrupting ? '中断中…' : '中断'}
        </button>
      )}
      <button
        type="button"
        className="button"
        disabled={submitting || !schema?.runnable || !nativeOnlineReady}
        onClick={() => void handleSubmit()}
      >
        {submitting ? (
          <>
            <Loader2 size={15} className={styles.spin} aria-hidden />
            {prepStatusText ? '准备模型中…' : '提交中…'}
          </>
        ) : (
          <>
            <Play size={15} aria-hidden />
            {batchCount > 1 ? `立即生成 ${batchCount} 张` : '立即生成'}
          </>
        )}
      </button>
    </div>
  );

  return (
    <div className={styles.createColumns}>
      {/* ─────────────── LEFT COLUMN: MAIN-GRADE FORM WORKBENCH ─────────────── */}
      <div className={styles.createForm} onPaste={(e) => void handleFormPaste(e)}>
        <section className={`${styles.stack} ${styles.createFields}`} aria-label={desktop ? '创作参数' : undefined}>
          {/* 1. 运行状态紧凑摘要栏 */}
          <section className={styles.card} aria-label="运行状态">
            <div className={styles.runtimeSummaryBar}>
              <div className={styles.runtimeSummaryText}>
                <span className={styles.runtimeBadge} data-mode={nativeOnlineReady ? 'colab' : 'mock'}>
                  {nativeOnlineReady ? (
                    <Wifi size={13} aria-hidden />
                  ) : nativeStarting ? (
                    <Loader2 size={13} className={styles.spin} aria-hidden />
                  ) : (
                    <WifiOff size={13} aria-hidden />
                  )}
                  {nativeOnlineReady ? '原生就绪' : nativeStarting ? '启动中' : '未启动'}
                </span>
                <span className="small muted">
                  {nativeOnlineReady
                    ? `${activeNativeInstance?.gpu_reported || 'Colab GPU'} · 直连原生 ComfyUI`
                    : nativeStarting
                      ? '正在准备原生 ComfyUI 运行环境…'
                      : schema?.object_info_source === 'cache'
                        ? '离线编辑中（已启用缓存节点选项）· 出图前需先启动原生 ComfyUI'
                        : '离线编辑中 · 出图前请先启动原生 ComfyUI 实例'}
                </span>
              </div>
              <div className={styles.runtimeSummaryActions}>
                <button type="button" className="button secondary small" onClick={onOpenNative}>
                  {nativeOnlineReady ? '打开画布' : nativeStarting ? '查看进度' : '启动原生'}
                </button>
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
          </section>

          {/* 2. 工作流 + 快捷切换条 + 参数预设 */}
          <Card
            icon={<Layers size={17} strokeWidth={1.6} aria-hidden />}
            title="工作流"
            aside={
              <div className="actions" style={{ gap: 6 }}>
                {schema?.runnable && selectedRef && (
                  <button
                    type="button"
                    className="button secondary small"
                    title="自定义暴露到表单的节点参数（含模型/LoRA 切换）"
                    onClick={() => setCustomizerOpen(true)}
                  >
                    <SlidersHorizontal size={13} aria-hidden />
                    字段
                  </button>
                )}
                <button
                  type="button"
                  className="button secondary small"
                  title="浏览并一键导入内置预设工作流（核心 8 套 + 进阶 5 套）"
                  onClick={() => setPresetLibraryOpen(true)}
                >
                  <Sparkles size={13} aria-hidden />
                  预设库
                </button>
                <button
                  type="button"
                  className="button secondary small"
                  onClick={() => setWfPickerOpen(true)}
                >
                  切换工作流
                  <ChevronRight size={14} aria-hidden />
                </button>
              </div>
            }
          >
            <div className={styles.wfCard}>
              {selectedCoverUrl && selectedCoverId ? (
                <button
                  type="button"
                  className={`${styles.wfThumb} ${orgStyles.coverZoomBtn}`}
                  style={{ padding: 0, overflow: 'hidden', position: 'relative', border: 0 }}
                  title="点击放大查看工作流封面"
                  aria-label={`放大查看「${selectedTitle}」封面`}
                  onClick={() => setCoverLightbox({ assetId: selectedCoverId, title: selectedTitle })}
                >
                  <img
                    src={selectedCoverUrl}
                    alt=""
                    style={{ width: '100%', height: '100%', objectFit: 'cover', display: 'block' }}
                    onError={() => {
                      if (selectedCoverId) {
                        setBrokenCovers((prev) => new Set(prev).add(selectedCoverId));
                      }
                    }}
                  />
                  <span className={orgStyles.coverZoomHint} aria-hidden>
                    <ZoomIn size={10} />
                  </span>
                </button>
              ) : (
                <button
                  type="button"
                  className={styles.wfThumb}
                  style={{ padding: 0, overflow: 'hidden', border: 0, cursor: 'pointer' }}
                  aria-label="切换工作流"
                  onClick={() => setWfPickerOpen(true)}
                >
                  <span
                    className={orgStyles.coverFallback}
                    data-tone={nativeCoverTone(selectedCategory, selectedRef?.path)}
                    style={{ width: '100%', height: '100%', display: 'grid', placeItems: 'center' }}
                  >
                    {nativeCoverInitial(selectedTitle, selectedCategory)}
                  </span>
                </button>
              )}
              <button
                type="button"
                className={styles.wfBodyBtn}
                onClick={() => setWfPickerOpen(true)}
              >
                <span className={styles.wfName}>
                  <strong>{selectedTitle}</strong>
                  {selectedCategory && <span className={orgStyles.miniBadge}>{selectedCategory}</span>}
                  {selectedRef && (
                    <span className="pill">
                      {selectedRef.source === 'warmup' ? 'API' : schema?.runnable ? 'API' : '画布 UI'}
                    </span>
                  )}
                </span>
                <small className="muted">
                  {selectedSubtitle || (loadingOverview ? '正在加载工作流…' : '点击选择原生 ComfyUI 工作流')}
                </small>
              </button>
            </div>

            {quickSwitchWorkflows.length > 1 && (
              <div className={orgStyles.quickStrip} aria-label="常用工作流快捷切换">
                {quickSwitchWorkflows.map((wf) => {
                  const key = `${wf.source}:${wf.path}`;
                  const active = selectedRef?.source === wf.source && selectedRef?.path === wf.path;
                  const title = nativeWorkflowTitle(wf);
                  const coverUrl = wf.cover_asset_id && !brokenCovers.has(wf.cover_asset_id)
                    ? nativeWorkflowCoverUrl(wf.cover_asset_id, true)
                    : null;
                  return (
                    <button
                      key={key}
                      type="button"
                      className={orgStyles.quickPill}
                      data-active={active}
                      title={`${title}（${wf.source === 'warmup' ? '纯 API' : wf.bound_api_exists ? 'API 已就绪' : '仅画布'}）`}
                      onClick={() => {
                        if (wf.source === 'warmup' || wf.source === 'comfy') {
                          setSelectedRef({ source: wf.source, path: wf.path });
                        }
                      }}
                    >
                      <span className={orgStyles.quickPillThumb}>
                        {coverUrl ? (
                          <img
                            src={coverUrl}
                            alt=""
                            loading="lazy"
                            decoding="async"
                            onError={() => {
                              if (wf.cover_asset_id) {
                                setBrokenCovers((prev) => new Set(prev).add(wf.cover_asset_id!));
                              }
                            }}
                          />
                        ) : (
                          <span
                            className={orgStyles.coverFallback}
                            data-tone={nativeCoverTone(wf.category, wf.path)}
                          >
                            {nativeCoverInitial(title, wf.category)}
                          </span>
                        )}
                      </span>
                      {wf.favorite && <Star size={11} fill="#eab308" color="#eab308" aria-hidden style={{ flex: 'none' }} />}
                      <span className={orgStyles.quickPillText}>{title}</span>
                    </button>
                  );
                })}
              </div>
            )}

            {schema && schema.runnable && selectedRef?.source === 'comfy' && (schema.bound_api_stale || schema.canvas_captured_api_available) && (
              <div className="status" style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 8, flexWrap: 'wrap' }}>
                <span className="small">
                  {schema.canvas_captured_api_available
                    ? '检测到你在原生 ComfyUI 画布运行了新版工作流，可一键同步为最新绑定 API。'
                    : '该画布工作流近期有修改，绑定的 API 可能不是最新版本。'}
                </span>
                <div className="actions" style={{ gap: 6 }}>
                  {schema.canvas_captured_api_available && (
                    <button
                      type="button"
                      className="button small"
                      onClick={() => {
                        void bindNativeWorkflowApi({ canvas_path: selectedRef.path, use_captured: true })
                          .then(() => {
                            onToast('已同步画布最新运行的 API 工作流', 'success');
                            void loadOverview(true);
                            void fetchSchema(selectedRef);
                          })
                          .catch((cause) => onToast(apiMessage(cause), 'error'));
                      }}
                    >
                      <RefreshCw size={13} aria-hidden />一键同步新 API
                    </button>
                  )}
                  <button type="button" className="button secondary small" onClick={onOpenWorkflows}>
                    管理绑定
                  </button>
                </div>
              </div>
            )}

            {schema && !schema.runnable && (
              <div className="status" style={{ display: 'grid', gap: 8 }}>
                <span className="small">{schema.reason}</span>
                <div className="actions" style={{ gap: 6, flexWrap: 'wrap' }}>
                  {selectedRef?.source === 'comfy' && schema.canvas_captured_api_available && (
                    <button
                      type="button"
                      className="button small"
                      onClick={() => {
                        void bindNativeWorkflowApi({ canvas_path: selectedRef.path, use_captured: true })
                          .then(() => {
                            onToast('已将画布最近运行捕获的 API 绑定到此工作流', 'success');
                            void loadOverview(true);
                            void fetchSchema(selectedRef);
                          })
                          .catch((cause) => onToast(apiMessage(cause), 'error'));
                      }}
                    >
                      <Sparkles size={13} aria-hidden />
                      一键同步画布捕获的 API
                    </button>
                  )}
                  {selectedRef?.source === 'comfy' && schema.paired_api_workflow && (
                    <button
                      type="button"
                      className="button small"
                      onClick={() => {
                        void bindNativeWorkflowApi({
                          canvas_path: selectedRef.path,
                          warmup_path: schema.paired_api_workflow!.path,
                        })
                          .then(() => {
                            onToast(`已将同名 API「${schema.paired_api_workflow!.path}」绑定到此画布`, 'success');
                            void loadOverview(true);
                            void fetchSchema(selectedRef);
                          })
                          .catch((cause) => onToast(apiMessage(cause), 'error'));
                      }}
                    >
                      <Sparkles size={13} aria-hidden />
                      一键绑定同名 API 并创作
                    </button>
                  )}
                  <button
                    type="button"
                    className={`button small ${schema.paired_api_workflow || schema.canvas_captured_api_available ? 'secondary' : ''}`}
                    onClick={onOpenNative}
                  >
                    <ExternalLink size={13} aria-hidden />
                    打开画布运行/导出
                  </button>
                  <button type="button" className="button secondary small" onClick={onOpenWorkflows}>
                    前往「资产 → 工作流」绑定 API
                  </button>
                </div>
              </div>
            )}

            {schemaError && <p className="status error">{schemaError}</p>}

            {schema?.runnable && (
              <NativePresetPanel
                presets={presets}
                values={formValues}
                fixedPrompts={fixedPrompts}
                disabled={loadingSchema}
                selectedPresetId={selectedPresetId}
                onSelectPresetId={setSelectedPresetId}
                onApplyPreset={handleApplyPreset}
                onSavePreset={(name, inc) => void handleSavePreset(name, inc)}
                onUpdatePreset={(p, inc) => void handleUpdatePreset(p, inc)}
                onToggleStarPreset={(p, next) => void handleToggleStarPreset(p, next)}
                onClearPresetCover={(p) => void handleClearPresetCover(p)}
                onRequestDeletePreset={(p) => setDeletingPreset(p)}
              />
            )}
          </Card>

          {/* 3. 提示词（完整复用 main 的补全输入框 + 标签胶囊 + 固定提示词 + 紧凑工具栏） */}
          <Card
            icon={<Pencil size={17} strokeWidth={1.6} aria-hidden />}
            title={promptIsJson ? '提示词 · 结构化 JSON' : isLayoutPrompt ? '提示词 · MOSS 坐标排版' : '提示词'}
            aside={
              <div className={promptLibStyles.promptToolbar}>
                {(isMossWorkflow || isLayoutPrompt) && (
                  <button
                    className={isLayoutPrompt ? 'button small' : 'button secondary small'}
                    type="button"
                    title="打开 MOSS 可视化坐标排版编辑器（支持拖拽画框 + 原图对照微调 + AI 按编号填词联动）"
                    onClick={() => openMossLayoutEditor('inspector')}
                  >
                    <Grid2x2 size={14} aria-hidden />
                    坐标排版
                  </button>
                )}
                {!promptIsJson && (
                  <>
                    <button
                      className={promptLibStyles.promptActionBtn}
                      type="button"
                      title="解析多镜头 Markdown 分镜稿 / 混排提示词与参数，支持逐条微调后按序批量提交"
                      onClick={() =>
                        setBatchParser({
                          open: true,
                          initialText: containsMixedPrompt(currentPositive) ? currentPositive : '',
                        })
                      }
                    >
                      <Layers size={14} aria-hidden />
                      分镜 / 批量
                    </button>
                    <button
                      className={promptLibStyles.promptActionBtn}
                      type="button"
                      onClick={() => setPromptModal({ kind: 'library', target: 'positive' })}
                    >
                      <BookOpen size={14} aria-hidden />
                      词库 / 卡片
                    </button>
                    <button
                      className={promptLibStyles.promptActionBtn}
                      type="button"
                      onClick={() => setPromptModal({ kind: 'posewear', target: 'positive' })}
                    >
                      <Puzzle size={14} aria-hidden />
                      搭配 / 盲盒
                    </button>
                    <button
                      className={promptLibStyles.promptActionBtn}
                      type="button"
                      onClick={() => setPromptModal({ kind: 'danbooru', target: 'positive' })}
                    >
                      <Sparkles size={14} aria-hidden />
                      Danbooru
                    </button>
                    <button
                      type="button"
                      className={createStyles.dialectBtn}
                      title="点击切换提示词补全风格（Booru 标签 / 自然语言）"
                      onClick={() =>
                        setScratch((prev) => ({
                          ...prev,
                          dialect: effectiveDialect === 'anima' ? 'natural' : 'anima',
                        }))
                      }
                    >
                      {effectiveDialect === 'anima' ? 'Booru' : '自然语言'}
                    </button>
                  </>
                )}
                <button
                  className="button secondary small"
                  type="button"
                  onClick={() => {
                    setLlmOpen(true);
                  }}
                >
                  <Sparkles size={14} aria-hidden />
                  AI 提示词助手
                </button>
                <button
                  className="button secondary small"
                  type="button"
                  onClick={() => {
                    setActiveReverseJob(null);
                    setActiveReverseSource(null);
                    setReverseOpen(true);
                  }}
                >
                  <ScanText size={14} aria-hidden />
                  图片反推
                </button>
              </div>
            }
          >
            {promptIsJson ? (
              <JsonPromptEditor
                ariaLabel="提示词"
                value={currentPositive}
                schema={null}
                defaultExample={positiveField?.default}
                disabled={loadingSchema}
                allowEmpty={isFixedPromptActive(fixedPrompts.positive)}
                placeholder='{"summary": {"caption": "..."}}'
                onChange={setPositiveText}
                onSubmitShortcut={() => {
                  if (schema?.runnable && nativeOnlineReady && !submitting) void handleSubmit();
                }}
              />
            ) : (
              <>
                <PromptAutocompleteInput
                  ariaLabel="正向提示词"
                  value={currentPositive}
                  disabled={loadingSchema}
                  dialect={effectiveDialect}
                  placeholder={
                    loadingSchema
                      ? '正在加载工作流参数…'
                      : '描述想要的画面（支持中英补全、@画师、__卡片__ 动态抽卡，Ctrl+Enter 直接生成）…'
                  }
                  rows={3}
                  onChange={setPositiveText}
                  onSubmitShortcut={() => {
                    if (schema?.runnable && nativeOnlineReady && !submitting) void handleSubmit();
                  }}
                />
                {mixedPromptBanner && (
                  <div className={createStyles.mossBanner} role="status">
                    <span className={createStyles.mossBannerTitle}>
                      <Layers size={14} aria-hidden />
                      <strong>
                        {mixedPromptBanner.count >= 2
                          ? `检测到 ${mixedPromptBanner.count} 条混排分镜/提示词`
                          : '检测到带参数的混排提示词格式'}
                      </strong>
                      <span className="muted">可一键拆分正负词与参数并按序批量出图</span>
                    </span>
                    <div className="actions" style={{ gap: 6 }}>
                      <button
                        type="button"
                        className="button small"
                        onClick={() => setBatchParser({ open: true, initialText: mixedPromptBanner.raw })}
                      >
                        用批量解析器拆分
                      </button>
                      <button
                        type="button"
                        className="button ghost small"
                        onClick={() => setDismissedMixedPrompt(mixedPromptBanner.raw)}
                      >
                        忽略
                      </button>
                    </div>
                  </div>
                )}
                {isLayoutPrompt ? (
                  <>
                    <div className={createStyles.mossBanner}>
                      <span className={createStyles.mossBannerTitle}>
                        <Grid2x2 size={14} aria-hidden />
                        <strong>MOSS 坐标排版</strong>
                        <span>
                          ·{' '}
                          {parsedMossLayout?.draft?.summary?.canvas === 'multi_panel'
                            ? '多格漫画'
                            : parsedMossLayout?.draft?.summary?.canvas === 'collage'
                              ? '视觉拼贴'
                              : '单幅海报'}{' '}
                          · {parsedMossLayout?.draft?.items?.length || 0} 个区块
                        </span>
                      </span>
                      <div className="actions" style={{ gap: 6 }}>
                        <button
                          type="button"
                          className="button secondary small"
                          onClick={() => openMossLayoutEditor('inspector')}
                        >
                          可视化编辑
                        </button>
                        <button
                          type="button"
                          className="button secondary small"
                          onClick={() => openMossLayoutEditor('ai')}
                        >
                          <Bot size={13} aria-hidden />
                          AI 框选填词
                        </button>
                        <button
                          type="button"
                          className="button ghost small"
                          onClick={() => {
                            const cap = parsedMossLayout?.draft?.summary?.caption || '';
                            setPositiveText(cap);
                            onToast('已还原为纯文本全局描述', 'info');
                          }}
                        >
                          还原为纯文本
                        </button>
                      </div>
                    </div>

                    {mossNeedsSizeFix && (
                      <div className={createStyles.mossWarnBanner} role="status">
                        <span>
                          当前尺寸 {curW}×{curH} 与 JSON 坐标框越界或非 16 倍数，建议同步重算坐标以防切边报错。
                        </span>
                        <button
                          type="button"
                          className="button secondary small"
                          onClick={() => {
                            const w16 = snap16(curW, 832);
                            const h16 = snap16(curH, 1248);
                            const rescaled = rescaleCompiledMossLayout(currentPositive, w16, h16);
                            setPositiveText(rescaled);
                            setFormValues((prev) => ({
                              ...prev,
                              ...(widthField ? { width: w16 } : {}),
                              ...(heightField ? { height: h16 } : {}),
                            }));
                            onToast(`已自动重算 JSON 坐标适配 ${w16}×${h16}`, 'success');
                          }}
                        >
                          自动适配当前尺寸
                        </button>
                      </div>
                    )}

                    {mossHasNegConflict && (
                      <div className={createStyles.mossWarnBanner} role="status">
                        <span>
                          JSON 排版中包含文字区块，但负向提示词带有 <code>text</code> / <code>speech bubbles</code>，可能拦截出字。
                        </span>
                        <button
                          type="button"
                          className="button secondary small"
                          onClick={() => {
                            setNegativeText(stripNegativeTextConflicts(currentNegative));
                            onToast('已移除负向中的 text / speech bubbles 冲突词', 'success');
                          }}
                        >
                          一键清理负向文字冲突
                        </button>
                      </div>
                    )}
                  </>
                ) : (
                  <TagCapsuleEditor
                    value={currentPositive}
                    onChange={setPositiveText}
                    disabled={loadingSchema}
                    storageKey="native-positive"
                    scopeKey={selectedRef ? `${selectedRef.source}:${selectedRef.path}` : 'draft'}
                    defaultOpen
                    onToast={onToast}
                  />
                )}
              </>
            )}

            {(negativeField || !schema?.runnable) && (
              <div className="field">
                <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 8 }}>
                  <label htmlFor="native-create-neg">
                    {negativeField ? negativeField.label : '负向提示词（草稿）'}
                  </label>
                  <button
                    type="button"
                    className={promptLibStyles.promptActionBtn}
                    onClick={() => setPromptModal({ kind: 'library', target: 'negative' })}
                  >
                    <BookOpen size={13} aria-hidden />
                    负面词库
                  </button>
                </div>
                <PromptAutocompleteInput
                  id="native-create-neg"
                  ariaLabel="负向提示词"
                  value={currentNegative}
                  disabled={loadingSchema}
                  dialect={effectiveDialect}
                  placeholder="不希望画面中出现的元素（选填），例如：lowres, blurry, extra fingers..."
                  rows={2}
                  onChange={setNegativeText}
                  onSubmitShortcut={() => {
                    if (schema?.runnable && nativeOnlineReady && !submitting) void handleSubmit();
                  }}
                />
                <TagCapsuleEditor
                  value={currentNegative}
                  onChange={setNegativeText}
                  disabled={loadingSchema}
                  storageKey="native-negative"
                  scopeKey={selectedRef ? `${selectedRef.source}:${selectedRef.path}` : 'draft'}
                  compact
                  onToast={onToast}
                />
              </div>
            )}

            {schema?.runnable && (
              <FixedPromptPanel
                config={fixedPrompts}
                onChange={handleFixedPromptsChange}
                scopeKey={selectedRef ? `${selectedRef.source}:${selectedRef.path}` : 'native'}
                disabled={loadingSchema}
                syncing={fixedSyncing}
                mainPrompt={currentPositive}
                negativePrompt={currentNegative}
                hasNegative={Boolean(negativeField)}
                triggerWords={[]}
                onSubmitShortcut={() => {
                  if (schema?.runnable && nativeOnlineReady && !submitting) void handleSubmit();
                }}
                onToast={onToast}
              />
            )}
          </Card>

          {/* 4a. 源视频（LoadVideo 节点：H3 续写 / SeedVR2 视频超分 / 任意视频转视频） */}
          {schema?.runnable && videoFields.length > 0 && (
            <Card
              icon={<Film size={17} strokeWidth={1.6} aria-hidden />}
              title={h3Mode === 'continue' ? '上一段源视频（路线 B 尾段续写）' : '源视频素材'}
              aside={<span className="muted small">MP4 / WebM / MOV / MKV</span>}
            >
              <NativeVideoFieldsForm
                fields={videoFields}
                values={formValues}
                uploadedPreviews={uploadedThumbs}
                uploadingFieldKey={uploadingFieldKey}
                nativeOnlineReady={nativeOnlineReady}
                onUploadFile={(key, file) => void handleUploadVideoFile(key, file)}
                onPickNativeOutput={(key, asset) => void handlePickNativeVideoOutput(key, asset)}
                onClearField={(key) => {
                  const def = videoFields.find((f) => f.key === key)?.default ?? '';
                  setFormValues((prev) => ({ ...prev, [key]: def }));
                  setUploadedThumbs((prev) => {
                    const oldUrl = prev[key];
                    if (oldUrl && oldUrl.startsWith('blob:')) URL.revokeObjectURL(oldUrl);
                    const next = { ...prev };
                    delete next[key];
                    uploadedThumbsRef.current = next;
                    return next;
                  });
                }}
              />
            </Card>
          )}

          {/* 4a-2. SeedVR2 视频超分一键档位 */}
          {schema?.runnable && isSeedvr2Video && (
            <Card
              icon={<Sparkles size={17} strokeWidth={1.6} aria-hidden />}
              title="SeedVR2 视频超分档位"
              aside={<span className="muted small">零插件 · 保留原音轨</span>}
            >
              <SeedVR2VideoProfileBar
                values={formValues}
                onApplyProfile={handleApplySeedVR2VideoProfile}
              />
            </Card>
          )}

          {/* 4b. MiniMax H3 动态多关键帧 / 多参考图（1~9 张） */}
          {schema?.runnable && h3Mode && (
            <Card
              icon={<ImageIcon size={17} strokeWidth={1.6} aria-hidden />}
              title={
                h3Mode === 'ref'
                  ? '多参考图锁主体（1~9 张）'
                  : h3Mode === 'continue'
                    ? '目标关键帧引导（可选 · 0~8 张）'
                    : '多关键帧时间轴（1~9 张 · 路线 A）'
              }
              aside={
                <span className="muted small">
                  {h3Mode === 'ref' ? '<Picture 1..9>' : '动态 MiniMaxH3AddGuide'}
                </span>
              }
            >
              <NativeH3MediaPanel
                mode={h3Mode}
                length={Number(formValues.length ?? 124)}
                continueFrames={Number(formValues.h3_continue_frames ?? 5)}
                maxItems={
                  h3Mode === 'ref'
                    ? (videoProfile?.max_ref_images || 9)
                    : (videoProfile?.max_keyframes || (h3Mode === 'continue' ? 8 : 9))
                }
                keyframes={h3Keyframes}
                refImages={h3RefImages}
                thumbByRemoteName={h3MediaThumbs}
                uploading={uploadingFieldKey === '__h3_media__'}
                nativeOnlineReady={nativeOnlineReady}
                onUploadFile={handleUploadH3MediaFile}
                onPickNativeAsset={handlePickH3NativeAsset}
                onChangeKeyframes={updateH3Keyframes}
                onChangeRefImages={updateH3RefImages}
                onInsertPictureToken={(token) => {
                  const base = currentPositive.trim();
                  setPositiveText(base ? `${base} ${token}` : `${token} `);
                }}
              />
            </Card>
          )}

          {/* 4c. 参考图片（普通 LoadImage 节点） */}
          {schema?.runnable && !h3Mode && imageFields.length > 0 && (
            <Card
              icon={<ImageIcon size={17} strokeWidth={1.6} aria-hidden />}
              title="参考图片"
              aside={<span className="muted small">拖拽或 Ctrl+V 粘贴</span>}
            >
              <NativeImageFieldsForm
                fields={imageFields}
                values={formValues}
                uploadedThumbs={uploadedThumbs}
                uploadingFieldKey={uploadingFieldKey}
                nativeOnlineReady={nativeOnlineReady}
                onUploadFile={(key, file) => void handleUploadImageFile(key, file)}
                onPickNativeOutput={(key, asset) => void handlePickNativeOutput(key, asset)}
                onOpenMaskEditor={(req) => {
                  if (req.exportMode === 'alpha') {
                    const origBase = alphaBaseThumbsRef.current[req.fieldKey];
                    if (origBase) {
                      setMaskEditorReq({
                        ...req,
                        baseImageUrl: origBase,
                        existingMaskUrl: uploadedThumbsRef.current[req.fieldKey] || req.existingMaskUrl,
                      });
                      return;
                    }
                  }
                  setMaskEditorReq(req);
                }}
                onClearField={(key) => {
                  const def = imageFields.find((f) => f.key === key)?.default ?? '';
                  setFormValues((prev) => ({ ...prev, [key]: def }));
                  setUploadedThumbs((prev) => {
                    const oldUrl = prev[key];
                    const oldBase = alphaBaseThumbsRef.current[key];
                    if (oldBase && oldBase.startsWith('blob:') && oldBase !== oldUrl) {
                      URL.revokeObjectURL(oldBase);
                    }
                    delete alphaBaseThumbsRef.current[key];
                    if (oldUrl && oldUrl.startsWith('blob:')) URL.revokeObjectURL(oldUrl);
                    const next = { ...prev };
                    delete next[key];
                    uploadedThumbsRef.current = next;
                    return next;
                  });
                }}
              />
            </Card>
          )}

          {/* 5. 画面尺寸 / H3 视频规格与画质 */}
          {schema?.runnable && h3Mode && (
            <Card
              icon={<Film size={17} strokeWidth={1.6} aria-hidden />}
              title="视频规格与画质"
              aside={
                <span className={styles.sizeBadge}>
                  {curW} × {curH} · {(alignH3Length(Number(formValues.length ?? 124)) / 24).toFixed(1)}s
                </span>
              }
            >
              <NativeH3VideoConfigSection
                mode={h3Mode}
                width={curW}
                height={curH}
                length={Number(formValues.length ?? 124)}
                continueFrames={String(formValues.h3_continue_frames ?? '5')}
                videoCrf={String(formValues.video_crf ?? '15')}
                hasSaveVideo={Boolean(videoProfile?.has_save_video)}
                onChangeWidthHeight={(w, h) => setFormValues((prev) => ({ ...prev, width: w, height: h }))}
                onChangeLength={(len) => patchFormValue('length', len)}
                onChangeContinueFrames={(cf) => patchFormValue('h3_continue_frames', cf)}
                onChangeVideoCrf={(crf) => patchFormValue('video_crf', crf)}
              />
            </Card>
          )}

          {schema?.runnable && !h3Mode && (widthField || heightField) && (
            <Card
              icon={<ImageIcon size={17} strokeWidth={1.6} aria-hidden />}
              title="画面尺寸"
              aside={<span className={styles.sizeBadge}>{curW} × {curH}</span>}
            >
              <div className={styles.ratioGrid} role="radiogroup" aria-label="常用画面比例">
                {sizes.map((s) => {
                  const active = !customSizeOpen && curW === s.w && curH === s.h;
                  const maxDim = Math.max(s.rw, s.rh);
                  const boxW = Math.round((s.rw / maxDim) * 20);
                  const boxH = Math.round((s.rh / maxDim) * 20);
                  return (
                    <button
                      key={s.label}
                      type="button"
                      role="radio"
                      aria-checked={active}
                      className={styles.ratioChip}
                      data-active={active}
                      onClick={() => {
                        setCustomSizeOpen(false);
                        setFormValues((prev) => ({ ...prev, width: s.w, height: s.h }));
                      }}
                    >
                      <span className={styles.ratioShape} aria-hidden>
                        <i style={{ width: boxW, height: boxH }} />
                      </span>
                      <strong>{s.label}</strong>
                      <small>{s.w}×{s.h}</small>
                    </button>
                  );
                })}
                <button
                  type="button"
                  role="radio"
                  aria-checked={showCustomSize}
                  className={styles.ratioChip}
                  data-active={showCustomSize}
                  onClick={() => setCustomSizeOpen((v) => !v)}
                >
                  <span className={styles.ratioShape} aria-hidden>
                    <i className={styles.ratioDashed} style={{ width: 18, height: 18 }} />
                  </span>
                  <strong>自定义</strong>
                  <small>{curW}×{curH}</small>
                </button>
              </div>

              {showCustomSize && (
                <>
                  <div className={styles.customSize}>
                    {widthField && (
                      <label className={styles.sizeInput}>
                        <span>宽</span>
                        <input
                          type="number"
                          inputMode="numeric"
                          min={minSide}
                          max={maxSide}
                          step={sizeStep}
                          value={String(formValues.width ?? '')}
                          onChange={(e) => patchFormValue('width', Number(e.target.value) || 0)}
                        />
                        <em>px</em>
                      </label>
                    )}
                    {widthField && heightField && (
                      <button
                        type="button"
                        className="button secondary small"
                        title="交换宽高"
                        onClick={() =>
                          setFormValues((prev) => ({
                            ...prev,
                            width: prev.height ?? defH,
                            height: prev.width ?? defW,
                          }))
                        }
                      >
                        <ArrowLeftRight size={14} aria-hidden />
                      </button>
                    )}
                    {heightField && (
                      <label className={styles.sizeInput}>
                        <span>高</span>
                        <input
                          type="number"
                          inputMode="numeric"
                          min={minSide}
                          max={maxSide}
                          step={sizeStep}
                          value={String(formValues.height ?? '')}
                          onChange={(e) => patchFormValue('height', Number(e.target.value) || 0)}
                        />
                        <em>px</em>
                      </label>
                    )}
                  </div>
                  <p className="muted small" style={{ margin: 0 }}>
                    建议取 {sizeStep} 的倍数，范围 {minSide}–{maxSide}。
                  </p>
                </>
              )}
            </Card>
          )}

          {/* 6. 生成选项（默认折叠，含视频帧数/FPS、LoRA 权重、自定义钉选节点字段） */}
          {schema?.runnable && visibleOptionFields.length > 0 && (
            <details
              key={selectedRef ? `options:${selectedRef.source}:${selectedRef.path}` : 'options'}
              className={`foldable ${styles.advanced}`}
            >
              <summary>
                <span className={styles.advTitle}>
                  <SlidersHorizontal size={17} strokeWidth={1.6} aria-hidden />
                  生成选项
                  <span className="pill">{visibleOptionFields.length} 项</span>
                </span>
                <span className={createStyles.advPreview}>
                  {optionModifiedCount > 0 ? `已调整 ${optionModifiedCount} 项` : '工作流默认'}
                </span>
              </summary>
              <div className="foldContent">
                <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 8, flexWrap: 'wrap' }}>
                  <p className="muted small" style={{ margin: 0 }}>
                    默认使用工作流预设值，不需要调整时保持折叠即可防误触。
                  </p>
                  <div style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}>
                    {optionModifiedCount > 0 && (
                      <button
                        type="button"
                        className="button ghost small"
                        disabled={loadingSchema}
                        onClick={resetOptionFields}
                      >
                        恢复默认
                      </button>
                    )}
                    <button
                      type="button"
                      className="button secondary small"
                      onClick={() => setCustomizerOpen(true)}
                    >
                      管理字段
                    </button>
                  </div>
                </div>
                <NativeParamForm
                  fields={optionFields}
                  values={formValues}
                  onChange={patchFormValue}
                  disabled={loadingSchema}
                />
              </div>
            </details>
          )}

          {/* 7. 生成数量（对齐 main 的步进器） */}
          {schema?.runnable && (
            <Card>
              <div className={styles.countRow}>
                <div>
                  <strong>生成数量</strong>
                  <p className="muted small" style={{ margin: '2px 0 0' }}>
                    一次提交 1~20 张，多张会自动递增不同随机种子并按序排队执行。
                  </p>
                </div>
                <div className={styles.stepper}>
                  <button
                    type="button"
                    aria-label="减少数量"
                    disabled={batchCount <= 1}
                    onClick={() => setBatchCount((c) => Math.max(1, c - 1))}
                  >
                    <Minus size={16} strokeWidth={1.8} aria-hidden />
                  </button>
                  <input
                    aria-label="生成数量"
                    type="number"
                    inputMode="numeric"
                    min={1}
                    max={20}
                    value={batchCount}
                    onChange={(e) => setBatchCount(Math.max(1, Math.min(20, Number(e.target.value) || 1)))}
                  />
                  <button
                    type="button"
                    aria-label="增加数量"
                    disabled={batchCount >= 20}
                    onClick={() => setBatchCount((c) => Math.min(20, c + 1))}
                  >
                    <Plus size={16} strokeWidth={1.8} aria-hidden />
                  </button>
                </div>
              </div>
            </Card>
          )}

          {/* 8. 高级参数（默认折叠，含步数/CFG/重绘/采样器/调度器/种子/多阶段采样器等） */}
          {schema?.runnable && advancedFields.length > 0 && (
            <details className={`foldable ${styles.advanced}`}>
              <summary>
                <span className={styles.advTitle}>
                  <SlidersHorizontal size={17} strokeWidth={1.6} aria-hidden />
                  高级参数
                  <span className="pill">{advancedFields.length} 项</span>
                </span>
                {advSummary && <span className={createStyles.advPreview}>{advSummary}</span>}
              </summary>
              <div className="foldContent">
                <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 8, flexWrap: 'wrap' }}>
                  <p className="muted small" style={{ margin: 0 }}>
                    一般不用改；不确定时保持工作流默认值即可。
                  </p>
                  <button
                    type="button"
                    className="button secondary small"
                    onClick={() => setCustomizerOpen(true)}
                  >
                    <SlidersHorizontal size={13} aria-hidden />
                    暴露更多节点参数（含模型 / LoRA）
                  </button>
                </div>
                <NativeParamForm
                  fields={advancedFields}
                  values={formValues}
                  onChange={patchFormValue}
                  randomizeSeed={randomizeSeed}
                  onRandomizeSeedChange={setRandomizeSeed}
                  lastUsedSeed={lastUsedSeed}
                  disabled={loadingSchema}
                />
              </div>
            </details>
          )}

        </section>

        {/* 桌面端吸底提交栏（与 main 完全一致） */}
        {desktop && (
          <div className={styles.createSubmit}>
            {prepStatusText && <p className="status" role="status" style={{ margin: 0 }}>{prepStatusText}</p>}
            {submitError && <p className="status error" role="alert" style={{ margin: 0 }}>{submitError}</p>}
            <div className={styles.submitRow}>
              <span>
                {nativeOnlineReady ? `原生 ComfyUI (${activeNativeInstance?.gpu_reported || 'GPU'})` : '原生 ComfyUI 未启动'}
                {' · '}
                {batchCount} 张
                {activeFixedCount > 0 ? ` · 已启用固定提示词` : ''}
              </span>
              {submitButton}
            </div>
          </div>
        )}
      </div>

      {/* ─────────────── RIGHT COLUMN: STICKY MAIN-GRADE PREVIEW CANVAS ─────────────── */}
      <NativeCreateResults
        containerRef={resultsAnchorRef}
        runs={runs}
        hasImageField={imageFields.length > 0 || Boolean(h3Mode)}
        workflowTitle={selectedRef ? selectedTitle : undefined}
        targetWidth={widthField && heightField ? curW : null}
        targetHeight={widthField && heightField ? curH : null}
        ratioLabel={matchedRatio?.label || null}
        batchCount={batchCount}
        mediaKind={h3Mode || isSeedvr2Video || videoFields.length > 0 ? 'video' : 'image'}
        runtimeState={nativeOnlineReady ? 'ready' : nativeStarting ? 'starting' : 'offline'}
        gpuLabel={activeNativeInstance?.gpu_reported || null}
        onOpenNative={onOpenNative}
        onOpenNativeGallery={onOpenNativeGallery}
        onClearRuns={() => setRuns([])}
        onOpenLightbox={setLightboxEntry}
        onReuseRun={reuseRun}
        onEditMossLayout={openMossLayoutWithEntry}
        onReverseOutput={(out) => void reverseOutput(out)}
        onUseOutputAsReference={(out) => void useOutputAsReference(out)}
      />

      {/* 移动端底部悬浮生成条（方案 A：随时一键生成 / 启动原生 / 跳转结果预览） */}
      {!desktop && (
        <div className={styles.mobileCreateDock} role="region" aria-label="快捷生成栏">
          {prepStatusText && (
            <p className={`status ${styles.mobileCreateDockStatus}`} role="status">
              {prepStatusText}
            </p>
          )}
          {submitError && (
            <p className={`status error ${styles.mobileCreateDockStatus}`} role="alert">
              {submitError}
            </p>
          )}
          <div className={styles.mobileCreateDockRow}>
            <div className={styles.mobileCreateDockInfo}>
              <button
                type="button"
                className={styles.mobileCreateDockJump}
                onClick={() => resultsAnchorRef.current?.scrollIntoView({ behavior: 'smooth', block: 'start' })}
              >
                {activePromptIds.length > 0 ? (
                  <>
                    <Loader2 size={13} className={styles.spin} aria-hidden />
                    <span>生成中 ({activePromptIds.length})</span>
                  </>
                ) : (
                  <>
                    <ImageIcon size={13} aria-hidden />
                    <span>{runs.length > 0 ? `结果 (${runs.length})` : '结果预览'}</span>
                  </>
                )}
              </button>
              <span className={styles.mobileCreateDockMeta}>
                {widthField && heightField ? `${batchCount}张 · ${curW}×${curH}` : `${batchCount}张`}
              </span>
            </div>
            <div className={styles.mobileCreateDockActions}>
              {activePromptIds.length > 0 && (
                <button
                  type="button"
                  className="button danger small"
                  disabled={interrupting}
                  onClick={() => void handleInterrupt()}
                >
                  <Square size={12} aria-hidden />
                  {interrupting ? '中断中' : '中断'}
                </button>
              )}
              {nativeOnlineReady ? (
                <button
                  type="button"
                  className="button small"
                  disabled={submitting || !schema?.runnable}
                  onClick={() => void handleSubmit()}
                >
                  {submitting ? (
                    <>
                      <Loader2 size={14} className={styles.spin} aria-hidden />
                      {prepStatusText ? '准备模型…' : '提交中…'}
                    </>
                  ) : (
                    <>
                      <Play size={14} aria-hidden />
                      {batchCount > 1 ? `立即生成 ${batchCount} 张` : '立即生成'}
                    </>
                  )}
                </button>
              ) : (
                <button
                  type="button"
                  className="button small"
                  onClick={onOpenNative}
                >
                  {nativeStarting ? (
                    <>
                      <Loader2 size={14} className={styles.spin} aria-hidden />
                      查看进度
                    </>
                  ) : (
                    <>
                      <Wifi size={14} aria-hidden />
                      启动原生
                    </>
                  )}
                </button>
              )}
            </div>
          </div>
        </div>
      )}

      {/* ─────────────── MODALS & DRAWERS ─────────────── */}
      <WorkflowCoverLightbox
        coverAssetId={coverLightbox?.assetId ?? null}
        title={coverLightbox?.title}
        onClose={() => setCoverLightbox(null)}
      />

      {wfPickerOpen && (
        <NativeCreateWorkflowPickerModal
          workflows={allSelectableWorkflows}
          categories={overview?.workflow_categories || []}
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

      {lightboxEntry && (
        <div
          className={styles.dialogBackdrop}
          data-lightbox="true"
          role="presentation"
          onClick={() => setLightboxEntry(null)}
        >
          <section
            className={orgStyles.pickerDialog}
            style={{ maxWidth: 920 }}
            role="dialog"
            aria-modal="true"
            aria-label="预览输出"
            onClick={(e) => e.stopPropagation()}
          >
            <div className={orgStyles.pickerHead}>
              <div className={orgStyles.pickerHeadTitle}>
                <h2>{lightboxEntry.output.filename}</h2>
                {lightboxEntry.run.usedSeed != null && (
                  <span className={orgStyles.miniBadge}>Seed {lightboxEntry.run.usedSeed}</span>
                )}
              </div>
              <button type="button" className="iconButton" aria-label="关闭" onClick={() => setLightboxEntry(null)}>
                <X size={16} aria-hidden />
              </button>
            </div>
            {lightboxEntry.output.media_kind === 'video' ? (
              <video
                className={createStyles.lightboxImg}
                src={lightboxEntry.output.view_url}
                controls
                autoPlay
                playsInline
              />
            ) : lightboxEntry.output.media_kind === 'audio' ? (
              <audio
                src={lightboxEntry.output.view_url}
                controls
                style={{ width: '100%', margin: '16px 0' }}
              />
            ) : (
              <img className={createStyles.lightboxImg} src={lightboxEntry.output.view_url} alt="" />
            )}
            <div className="actions" style={{ justifyContent: 'flex-end' }}>
              {lightboxEntry.output.media_kind === 'image'
                && isMossLayoutPrompt(lightboxEntry.run.resolvedValues?.positive_prompt) && (
                <button
                  type="button"
                  className="button small"
                  onClick={() => {
                    const entry = lightboxEntry;
                    setLightboxEntry(null);
                    openMossLayoutWithEntry(entry);
                  }}
                >
                  <Grid2x2 size={13} aria-hidden />对照调坐标
                </button>
              )}
              <button
                type="button"
                className="button secondary small"
                onClick={() => {
                  reuseRun(lightboxEntry.run);
                  setLightboxEntry(null);
                }}
              >
                <RotateCcw size={13} aria-hidden />复用本次参数
              </button>
              {lightboxEntry.output.media_kind === 'image' && (
                <button
                  type="button"
                  className="button secondary small"
                  onClick={() => {
                    const out = lightboxEntry.output;
                    setLightboxEntry(null);
                    void reverseOutput(out);
                  }}
                >
                  <ScanText size={13} aria-hidden />反推提示词
                </button>
              )}
              <a
                className="button small"
                href={`${lightboxEntry.output.view_url}&download=true`}
                download={lightboxEntry.output.filename}
              >
                <Download size={13} aria-hidden />{lightboxEntry.output.media_kind === 'image' ? '下载原图' : '下载'}
              </a>
            </div>
          </section>
        </div>
      )}

      {reverseOpen && (
        <ImageReverseModal
          workflow={null}
          promptIsJson={promptIsJson}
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
          onRatio={widthField && heightField ? applyReverseRatio : undefined}
        />
      )}

      <LlmPromptAssistantDrawer
        open={llmOpen}
        workflow={llmWorkflowContext}
        paramsSnapshot={formValues}
        currentPrompt={currentPositive}
        currentNegativePrompt={currentNegative}
        isJsonWorkflow={promptIsJson}
        allowMossLayout={isMossWorkflow || isLayoutPrompt}
        gallery={nativeGalleryAssets}
        initialAsset={null}
        onClearInitialAsset={() => {}}
        onBackfill={handleLlmBackfill}
        onOpenBatchParser={(rawText) => {
          setLlmOpen(false);
          setBatchParser({ open: true, initialText: rawText });
        }}
        onSaveToPromptLibrary={(pos, neg) => void handleSaveFavorite(pos, neg)}
        onOpenSettings={onOpenSettings}
        onClose={() => {
          setLlmOpen(false);
        }}
      />

      {maskEditorReq && (
        <MaskEditorModal
          title={maskEditorReq.title}
          imageUrl={maskEditorReq.baseImageUrl}
          existingMaskUrl={maskEditorReq.existingMaskUrl}
          exportMode={maskEditorReq.exportMode}
          onClose={() => setMaskEditorReq(null)}
          onSave={async (file) => {
            await handleUploadImageFile(maskEditorReq.fieldKey, file, {
              rethrow: true,
              preserveAlphaBase: maskEditorReq.exportMode === 'alpha',
              preserveAlphaBaseUrl: maskEditorReq.exportMode === 'alpha' ? maskEditorReq.baseImageUrl : undefined,
            });
          }}
        />
      )}

      {mossLayoutModal.open && (
        <MossLayoutModal
          width={mossLayoutModal.overrideWidth ?? curW}
          height={mossLayoutModal.overrideHeight ?? curH}
          currentPrompt={mossLayoutModal.overridePrompt ?? currentPositive}
          currentNegativePrompt={currentNegative}
          workflow={llmWorkflowContext}
          paramsSnapshot={formValues}
          initialTab={mossLayoutModal.initialTab}
          initialReference={mossLayoutModal.initialReference ?? null}
          recentReferences={recentMossReferences}
          onOpenLlmSettings={onOpenSettings}
          onClose={() => setMossLayoutModal({ open: false, initialTab: 'inspector', initialReference: null })}
          onApply={({ prompt: compiledPrompt, width: nextW, height: nextH, hasTextItems }) => {
            setPositiveText(compiledPrompt);
            setFormValues((prev) => ({
              ...prev,
              ...(widthField ? { width: nextW } : {}),
              ...(heightField ? { height: nextH } : {}),
            }));
            if (hasTextItems && currentNegative && hasNegativeTextConflicts(currentNegative)) {
              const cleanedNeg = stripNegativeTextConflicts(currentNegative);
              if (cleanedNeg !== currentNegative) setNegativeText(cleanedNeg);
            }
            onToast(`已应用 MOSS 坐标排版（${nextW}×${nextH}）`, 'success');
          }}
        />
      )}

      {promptModal?.kind === 'library' && (
        <PromptLibraryModal
          targetLabel={promptModal.target === 'negative' ? '负面提示词' : '正面提示词'}
          initialTab="prompts"
          initialDialect={effectiveDialect}
          gallery={nativeGalleryAssets}
          onAppend={(tags) => applyPromptLibraryTags(promptModal.target, tags, 'append')}
          onReplace={(tags) => applyPromptLibraryTags(promptModal.target, tags, 'replace')}
          onClose={() => setPromptModal(null)}
          onToast={onToast}
        />
      )}

      {promptModal?.kind === 'posewear' && (
        <PoseWearModal
          targetLabel={promptModal.target === 'negative' ? '负面提示词' : '正面提示词'}
          initialDialect={effectiveDialect}
          onAppend={(tags) => applyPromptLibraryTags(promptModal.target, tags, 'append')}
          onReplace={(tags) => applyPromptLibraryTags(promptModal.target, tags, 'replace')}
          onClose={() => setPromptModal(null)}
          onToast={onToast}
        />
      )}

      {promptModal?.kind === 'danbooru' && (
        <DanbooruModal
          targetLabel={promptModal.target === 'negative' ? '负面提示词' : '正面提示词'}
          initialDialect={effectiveDialect}
          onAppend={(tags) => applyPromptLibraryTags(promptModal.target, tags, 'append')}
          onReplace={(tags) => applyPromptLibraryTags(promptModal.target, tags, 'replace')}
          onApplyArtistsToFixed={schema?.runnable ? applyArtistsToFixedPrompt : undefined}
          onClose={() => setPromptModal(null)}
          onToast={onToast}
        />
      )}

      {presetLibraryOpen && (
        <NativePresetLibraryModal
          adminRole={adminRole}
          canWrite={nativeOnlineReady || Boolean(overview?.drive_connected && overview?.offline_writable)}
          onClose={() => setPresetLibraryOpen(false)}
          onImported={() => {
            void loadOverview(true);
          }}
          onOpenInCreate={(ref) => {
            setSelectedRef(ref);
            void loadOverview(true);
          }}
          onToast={onToast}
        />
      )}

      <PromptBatchParserModal
        open={batchParser.open}
        initialText={batchParser.initialText}
        fields={schema?.fields || []}
        formValues={formValues}
        defaultCount={batchCount}
        defaultRandomizeSeed={randomizeSeed}
        isVideo={Boolean(h3Mode || isSeedvr2Video || videoFields.length > 0)}
        mossVariant={mossVariant}
        hasActiveFixedPrompts={activeFixedCount > 0}
        canSubmitNow={Boolean(schema?.runnable && nativeOnlineReady)}
        submitBlockedReason={
          !schema?.runnable
            ? '当前工作流尚未绑定可执行 API'
            : !nativeOnlineReady
              ? '原生 ComfyUI 尚未启动，请先启动实例'
              : ''
        }
        onClose={() => setBatchParser((prev) => ({ ...prev, open: false }))}
        onApplySingle={handleBatchApplySingle}
        onSubmitBatch={handleBatchSubmit}
      />

      <ConfirmDialog
        open={Boolean(deletingPreset)}
        title="删除参数预设？"
        description={deletingPreset ? `将删除预设「${deletingPreset.name}」，不会影响已有作品。` : ''}
        confirmLabel="确认删除"
        danger
        onCancel={() => setDeletingPreset(null)}
        onConfirm={() => void handleConfirmDeletePreset()}
      />
    </div>
  );
}
