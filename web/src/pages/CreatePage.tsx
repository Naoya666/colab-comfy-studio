import { useEffect, useMemo, useState, type Dispatch, type ReactNode, type SetStateAction } from 'react';
import {
  Sparkles, Image as ImageIcon, Film, Layers, Pencil, SlidersHorizontal, Play, Monitor, Cloud,
  ChevronRight, ChevronDown, Minus, Plus, Star, ArrowLeftRight, ScanText, BookOpen, Puzzle,
} from 'lucide-react';
import type {
  CreationWorkflowPrefs, CreationWorkflowPrefsPatch,
  GalleryAsset, GpuJob, GpuManifest, GpuModel, GpuPreset, GpuSettings, GpuSpecKey, GpuUsage, GpuWorkflow, Project, Provider,
} from '../lib/gpu-api';
import { getGpuWorkflowSchema } from '../lib/gpu-api';
import {
  domainBadgeLabel,
  findTransferableInstancesForCreation,
  instanceIdOfCard,
  type TransferFocusTarget,
} from '../lib/domain-transfer';
import { GpuParamForm, splitParams } from '../components/GpuParamForm';
import { FixedPromptPanel } from '../components/FixedPromptPanel';
import { JsonPromptEditor } from '../components/JsonPromptEditor';
import { PresetSelectorPanel } from '../components/PresetSelectorPanel';
import { TagCapsuleEditor } from '../components/TagCapsuleEditor';
import { PromptAutocompleteInput } from '../components/PromptAutocompleteInput';
import { PromptLibraryModal } from '../components/PromptLibraryModal';
import { PoseWearModal } from '../components/PoseWearModal';
import { DanbooruModal } from '../components/DanbooruModal';
import { ImageReverseModal, type ReverseApplyMode, type ReverseLaunchSource } from '../components/ImageReverseModal';
import { LlmPromptAssistantDrawer, type LlmBackfillPayload } from '../components/LlmPromptAssistantDrawer';
import { addPromptFavorite } from '../lib/prompt-library-api';
import { extractClipboardFiles, isCoveredByOtherModal } from '../lib/clipboard-paste';
import { ReferencePicker, supportsReferences } from '../components/ReferencePicker';
import { RuntimeSelection, hasReusableCreationInstanceForSpec, isAccountSelectable } from '../components/RuntimeSelection';
import type { RuntimeSelectionValue } from '../components/RuntimeSelection';
import { accountAllowsAllocationSpec, normalizeAllocationKey } from '../lib/account-allocations';
import { accountStrategyLabel } from '../lib/account-selection';
import { computeLabel } from '../components/WorkflowGpuSelection';
import type { GpuAccount, GpuInstance } from '../components/AccountDirectory';
import { Card, InfoTip, Segmented } from '../components/ui';
import { ConfirmDialog, type ToastItem } from '../components/Feedback';
import type { FixedPromptConfig, TriggerWordChip } from '../lib/fixed-prompts';
import { isFixedPromptActive, joinPromptParts } from '../lib/fixed-prompts';
import { isJsonParameter, mergeJsonPrompt, parseJsonPrompt, type JsonSchemaNode } from '../lib/json-prompt';
import { RUNTIME_HELP } from '../lib/labels';
import { formatRateSourceTag } from '../lib/rate-format';
import { useBodyScrollLock } from '../lib/modal-scroll-lock';
import { defaultPreserveOriginalImages, manifestImageParams, workflowTitle } from '../lib/workflow-copy';
import {
  EMPTY_CREATION_WORKFLOW_PREFS,
  familyBadgeInitial,
  familyBadgeTone,
  getPrefItem,
  resolveWorkflowCover,
  resolveWorkflowDisplayTitle,
  resolveWorkflowFamily,
  resolveWorkflowSummaryLine,
  selectVisibleCategoryEntry,
  sortWorkflowEntries,
} from '../lib/creation-workflow-prefs';
import { WorkflowPickerModal } from '../components/WorkflowPickerModal';
import { appendTagsToPrompt, detectWorkflowDialect, replacePromptWithTags } from '../lib/prompt-dialect';
import { parameterList, parameterKey, cuNumber, shown } from '../lib/ui-helpers';
import styles from '../gpu.module.css';
import promptLibStyles from '../components/PromptLibraryModals.module.css';
import orgStyles from '../components/WorkflowOrganizer.module.css';

type Category = 'image' | 'video';
export type RuntimeChoice = RuntimeSelectionValue;

const isVideoKey = (key: string) => /i2v|video|ref2v|t2v/i.test(key);
const LIFECYCLE_SHORT: Record<RuntimeChoice['lifecycle'], string> = {
  save: '节省模式',
  batch: '批次复用',
  smart: '智能保留',
  retain: '保留机器',
};

/** 常用画幅。图片使用固定尺寸表；视频等小分辨率工作流按工作流默认像素量等比换算。 */
const RATIOS = [
  { label: '1:1', rw: 1, rh: 1, size: [992, 992] },
  { label: '3:4', rw: 3, rh: 4, size: [768, 1024] },
  { label: '9:16', rw: 9, rh: 16, size: [576, 1024] },
  { label: '4:3', rw: 4, rh: 3, size: [1024, 768] },
  { label: '16:9', rw: 16, rh: 9, size: [1024, 576] },
] as const;

const roundTo = (value: number, step: number) => Math.max(step, Math.round(value / step) * step);

function buildSizes(defW: number, defH: number, step: number, min: number, max: number) {
  const area = defW * defH;
  const scale = area > 0 && area < 700_000;
  const clamp = (v: number) => Math.min(max, Math.max(min, v));
  return RATIOS.map((ratio) => {
    let [w, h]: number[] = [...ratio.size];
    if (scale) {
      h = Math.sqrt(area * ratio.rh / ratio.rw);
      w = h * ratio.rw / ratio.rh;
      w = roundTo(w, step);
      h = roundTo(h, step);
    }
    return { ...ratio, w: clamp(w), h: clamp(h) };
  });
}

export function CreatePanel({
  projectId, projectTitle, projects = [], referenceScope = 'project', onReferenceScopeChange,
  models, workflows, workflowPrefs = EMPTY_CREATION_WORKFLOW_PREFS, onPatchWorkflowPrefs, onRefreshWorkflowPrefs, presets, settings, usage, computeSpec, specBelowDefaultError, onEditGuard, manifest, params, setParams,
  fixedPrompts, onFixedPromptsChange, fixedPromptsSyncing = false, triggerWords = [], gallery, coverGallery,
  selectedAssets, setSelectedAssets, uploadProgress, onUpload,
  preserveOriginalImages, onPreserveOriginalImagesChange,
  setModelId, workflowId, setWorkflowId,
  runtime, setRuntime, maxRuntime, setMaxRuntime, batchCount, setBatchCount, batchMode,
  runtimeChoice, accounts, instances, onRuntimeChoiceChange, gpuOrder, onFocusTransfer,
  gpuSelection, loading, error, onSubmit,
  selectedPresetId, onSelectPresetId,
  onApplyPreset, onSavePreset, onUpdatePreset, onDeletePreset, onToggleStarPreset, onClearPresetCover, onToast,
  children, desktop, draftReady,
  reverseReview, onCloseReverseReview, reverseLaunch, onCloseReverseLaunch, onReverseJob,
  llmLaunchAsset, onClearLlmLaunchAsset, onOpenLlmSettings,
}: {
  gpuSelection?: ReactNode;
  reverseReview?: GpuJob | null;
  onCloseReverseReview?: () => void;
  reverseLaunch?: ReverseLaunchSource | null;
  onCloseReverseLaunch?: () => void;
  onReverseJob?: (job: GpuJob) => void;
  llmLaunchAsset?: GalleryAsset | null;
  onClearLlmLaunchAsset?: () => void;
  onOpenLlmSettings?: () => void;
  children?: ReactNode;
  desktop: boolean;
  draftReady: boolean;
  gpuOrder?: GpuSpecKey[];
  onFocusTransfer?: (target: TransferFocusTarget) => void;
  projectId: string;
  projectTitle?: string;
  projects?: Project[];
  referenceScope?: 'project' | 'all';
  onReferenceScopeChange?: (scope: 'project' | 'all') => void;
  models: GpuModel[];
  workflows: GpuWorkflow[];
  workflowPrefs?: CreationWorkflowPrefs;
  onPatchWorkflowPrefs?: (patch: CreationWorkflowPrefsPatch, successMsg?: string) => Promise<void>;
  onRefreshWorkflowPrefs?: () => void;
  presets: GpuPreset[];
  settings: GpuSettings | null;
  usage: GpuUsage | null;
  computeSpec: Record<string, unknown> | null;
  specBelowDefaultError?: string;
  onEditGuard: () => void;
  manifest: GpuManifest | null;
  params: Record<string, unknown>;
  setParams: Dispatch<SetStateAction<Record<string, unknown>>>;
  fixedPrompts: FixedPromptConfig;
  onFixedPromptsChange: (next: FixedPromptConfig) => void;
  fixedPromptsSyncing?: boolean;
  triggerWords?: TriggerWordChip[];
  gallery: GalleryAsset[];
  coverGallery?: GalleryAsset[];
  selectedAssets: string[];
  setSelectedAssets: (value: string[]) => void;
  uploadProgress: Record<string, number>;
  onUpload: (file: File) => Promise<GalleryAsset | void>;
  preserveOriginalImages?: boolean;
  onPreserveOriginalImagesChange?: (next: boolean) => void;
  modelId: string;
  setModelId: (value: string) => void;
  workflowId: string;
  setWorkflowId: (value: string) => void;
  runtime: Provider;
  setRuntime: (value: Provider) => void;
  maxRuntime: number;
  setMaxRuntime: (value: number) => void;
  batchCount: number;
  setBatchCount: (n: number) => void;
  batchMode: 'save' | 'smart' | 'batch' | 'retain';
  setBatchMode: (m: 'save' | 'smart' | 'batch' | 'retain') => void;
  runtimeChoice: RuntimeChoice;
  accounts: GpuAccount[];
  instances: GpuInstance[];
  onRuntimeChoiceChange: (value: RuntimeChoice) => void;
  loading: string;
  error: string;
  onSubmit: () => void;
  selectedPresetId: string;
  onSelectPresetId: (id: string) => void;
  onApplyPreset: (preset: GpuPreset) => void;
  onSavePreset: (name: string, includeMainPrompt: boolean) => void;
  onUpdatePreset?: (preset: GpuPreset, includeMainPrompt: boolean) => void;
  onDeletePreset?: (preset: GpuPreset) => void;
  onToggleStarPreset?: (preset: GpuPreset, starred: boolean) => void;
  onClearPresetCover?: (preset: GpuPreset) => void;
  onToast?: (message: string, tone?: ToastItem['tone']) => void;
}) {
  const [pickerOpen, setPickerOpen] = useState(false);
  const [pickerCategory, setPickerCategory] = useState<Category | null>(null);
  const [reverseOpen, setReverseOpen] = useState(false);
  const [llmDrawerOpen, setLlmDrawerOpen] = useState(false);

  useEffect(() => {
    if (llmLaunchAsset) {
      setLlmDrawerOpen(true);
    }
  }, [llmLaunchAsset]);
  const [promptModal, setPromptModal] = useState<null | {
    kind: 'library' | 'posewear' | 'danbooru';
    target: 'positive' | 'negative';
  }>(null);
  const [customSize, setCustomSize] = useState(false);
  const [deletingPreset, setDeletingPreset] = useState<GpuPreset | null>(null);
  const [runtimeExpanded, setRuntimeExpanded] = useState(false);
  const [brokenCoverIds, setBrokenCoverIds] = useState<Set<string>>(() => new Set());

  useBodyScrollLock(pickerOpen);
  useEffect(() => {
    if (pickerOpen && onRefreshWorkflowPrefs) onRefreshWorkflowPrefs();
  }, [pickerOpen, onRefreshWorkflowPrefs]);

  const [estimatedSchema, setEstimatedSchema] = useState<GpuManifest | null>(null);
  useEffect(() => {
    setEstimatedSchema(null);
    if (runtime !== 'colab' || !computeSpec || !workflowId) return;
    let live = true;
    void getGpuWorkflowSchema(workflowId, computeSpec).then(value => {
      if (live) setEstimatedSchema(value);
    }, () => {});
    return () => { live = false; };
  }, [computeSpec, runtime, workflowId]);

  /* ───── 工作流分组：同一个 workflow_key 的所有版本归为一族 ───── */
  const families = useMemo(() => {
    const map = new Map<string, { key: string; modelId: string; items: GpuWorkflow[]; category: Category }>();
    workflows.forEach((wf) => {
      const fam = map.get(wf.workflow_key) || { key: wf.workflow_key, modelId: wf.model_id, items: [], category: isVideoKey(wf.workflow_key) ? 'video' as Category : 'image' as Category };
      fam.items.push(wf);
      map.set(wf.workflow_key, fam);
    });
    map.forEach((fam) => fam.items.sort((a, b) => String(b.workflow_version).localeCompare(String(a.workflow_version), undefined, { numeric: true })));
    return [...map.values()];
  }, [workflows]);

  const activeWorkflow = workflows.find((item) => item.id === workflowId);
  const currentFamily = activeWorkflow ? families.find((f) => f.key === activeWorkflow.workflow_key) : undefined;
  const category: Category = currentFamily?.category || 'image';
  const modelName = (id?: string) => models.find((m) => m.model_id === id)?.display_name || id || '';
  const pickable = (fam: typeof families[number]) => fam.items.some((i) => i.state === 'published') ? fam.items.filter((i) => i.state === 'published') : fam.items;

  function chooseWorkflow(wf: GpuWorkflow) {
    setModelId(wf.model_id);
    setWorkflowId(wf.id);
    if (activeWorkflow && activeWorkflow.workflow_key !== wf.workflow_key) {
      onSelectPresetId('');
    }
    if (onPatchWorkflowPrefs && (!activeWorkflow || activeWorkflow.workflow_key !== wf.workflow_key)) {
      void onPatchWorkflowPrefs({ items: [{ workflow_key: wf.workflow_key, touch_used: true }] });
    }
  }
  function chooseFamily(fam: typeof families[number]) {
    const list = pickable(fam);
    const target = list.find((i) => i.active) || list[0];
    if (target) chooseWorkflow(target);
  }
  function switchCategory(next: Category) {
    if (next === category) return;
    const candidates = families.filter((f) => f.category === next);
    if (!candidates.length) return;
    const chosen = selectVisibleCategoryEntry(candidates, workflowPrefs, (f) => {
      const sample = pickable(f)[0] || f.items[0];
      const pref = getPrefItem(workflowPrefs, f.key);
      return {
        title: resolveWorkflowDisplayTitle(sample, workflowPrefs),
        favorite: Boolean(pref?.favorite),
        lastUsedAt: pref?.last_used_at || 0,
      };
    });
    if (chosen) {
      chooseFamily(chosen);
      return;
    }
    setPickerCategory(next);
    setPickerOpen(true);
  }

  const activeWorkflowTitle = activeWorkflow
    ? resolveWorkflowDisplayTitle(activeWorkflow, workflowPrefs)
    : '';
  const activeWorkflowFamily = activeWorkflow
    ? resolveWorkflowFamily(activeWorkflow, workflowPrefs).family
    : null;
  const activeWorkflowCover = activeWorkflow
    ? resolveWorkflowCover(activeWorkflow.workflow_key, workflowPrefs, gallery, true)
    : { assetId: null, url: null, source: 'none' as const };
  const subtitle = activeWorkflow
    ? resolveWorkflowSummaryLine(activeWorkflow, workflowPrefs, modelName(activeWorkflow.model_id))
    : '';

  const quickSwitchItems = useMemo(() => {
    const sameCategory = families.filter(
      (f) => f.category === category && !getPrefItem(workflowPrefs, f.key)?.hidden,
    );
    if (sameCategory.length < 2) return [];
    const candidates = sameCategory
      .map((fam) => {
        const sample = pickable(fam)[0] || fam.items[0];
        const pref = getPrefItem(workflowPrefs, fam.key);
        return {
          key: fam.key,
          fam,
          title: resolveWorkflowDisplayTitle(sample, workflowPrefs),
          family: resolveWorkflowFamily(sample, workflowPrefs).family,
          favorite: Boolean(pref?.favorite),
          lastUsedAt: pref?.last_used_at || 0,
        };
      })
      .filter((entry) => entry.favorite || entry.lastUsedAt > 0);
    return sortWorkflowEntries(candidates, 'smart').slice(0, 6);
  }, [families, category, workflowPrefs]);

  /* ───── 提示词、尺寸 ───── */
  const plist = useMemo(() => parameterList(manifest), [manifest]);
  const keys = useMemo(() => plist.map((p, i) => parameterKey(p, i)), [plist]);
  const promptKey = keys.find((k) => k === 'prompt') || keys.find((k) => /prompt|caption/i.test(k) && !/negative/i.test(k)) || 'prompt';
  const negativePromptKey = keys.find((k) => /(^|_)negative(_prompt)?$/i.test(k)) || '';
  const promptParam = useMemo(
    () => plist.find((p, i) => parameterKey(p, i) === promptKey) || null,
    [plist, promptKey],
  );
  const negativePromptParam = useMemo(
    () => (negativePromptKey ? plist.find((p, i) => parameterKey(p, i) === negativePromptKey) || null : null),
    [plist, negativePromptKey],
  );
  const promptIsJson = isJsonParameter(promptParam);
  const hasSize = keys.includes('width') && keys.includes('height');
  const wParam = plist.find((p, i) => parameterKey(p, i) === 'width');
  const hParam = plist.find((p, i) => parameterKey(p, i) === 'height');
  const step = Number(wParam?.step) > 1 ? Number(wParam?.step) : 16;
  const minSide = Math.max(Number(wParam?.min) || 0, Number(hParam?.min) || 0, 256);
  const maxSide = Math.min(Number(wParam?.max) || 2048, Number(hParam?.max) || 2048);
  const sizes = useMemo(
    () => buildSizes(Number(wParam?.default) || 0, Number(hParam?.default) || 0, step, minSide, maxSide),
    [wParam, hParam, step, minSide, maxSide],
  );
  const curW = Number(params.width) || 0;
  const curH = Number(params.height) || 0;
  const matched = sizes.find((s) => s.w === curW && s.h === curH);
  const showCustom = customSize || !matched;

  useEffect(() => { setCustomSize(false); }, [workflowId]);

  const excluded = useMemo(
    () => [promptKey, ...(negativePromptKey ? [negativePromptKey] : []), ...(hasSize ? ['width', 'height'] : [])],
    [promptKey, negativePromptKey, hasSize],
  );
  const split = useMemo(() => splitParams(manifest, excluded), [manifest, excluded]);
  const promptValue = typeof params[promptKey] === 'object' && params[promptKey] !== null
    ? JSON.stringify(params[promptKey], null, 2)
    : String(params[promptKey] ?? '');
  const negativePromptValue = negativePromptKey ? String(params[negativePromptKey] ?? '') : '';

  const jsonValidationError = useMemo(() => {
    if (!draftReady) return '';
    if (promptIsJson) {
      const hasActiveFixed = isFixedPromptActive(fixedPrompts.positive);
      const parsed = parseJsonPrompt(promptValue, { allowEmpty: promptParam?.required === false || hasActiveFixed });
      if (!parsed.ok) return `提示词 JSON 无效：${parsed.error}`;
      if (hasActiveFixed) {
        const fixedParsed = parseJsonPrompt(fixedPrompts.positive.text, { allowEmpty: true });
        if (!fixedParsed.ok) return `固定正面 JSON 片段无效：${fixedParsed.error}`;
      }
    }
    for (let i = 0; i < plist.length; i += 1) {
      const p = plist[i];
      const k = parameterKey(p, i);
      if (k === promptKey || !isJsonParameter(p)) continue;
      const val = params[k];
      if (p.required === false && (val === '' || val === null || val === undefined)) continue;
      const parsed = parseJsonPrompt(val, { allowEmpty: p.required === false });
      if (!parsed.ok) return `参数「${p.label || k}」JSON 无效：${parsed.error}`;
    }
    return '';
  }, [draftReady, promptIsJson, promptValue, promptParam, fixedPrompts.positive, plist, promptKey, params]);
  const patch = (next: Record<string, unknown>) => setParams((current) => ({ ...current, ...next }));

  const workflowDialect = useMemo(
    () => detectWorkflowDialect(
      activeWorkflow?.workflow_key,
      activeWorkflow?.model_id,
      activeWorkflow ? workflowTitle(activeWorkflow) : '',
    ),
    [activeWorkflow],
  );

  function applyPromptLibraryTags(
    target: 'positive' | 'negative',
    tags: string[],
    mode: 'append' | 'replace',
  ) {
    const key = target === 'negative' && negativePromptKey ? negativePromptKey : promptKey;
    const currentText = target === 'negative' && negativePromptKey ? negativePromptValue : promptValue;
    const nextText = mode === 'replace'
      ? replacePromptWithTags(tags)
      : appendTagsToPrompt(currentText, tags);
    patch({ [key]: nextText });
  }

  function applyArtistsToFixedPrompt(artists: string[]) {
    if (!artists.length) return;
    const cur = fixedPrompts.positive;
    const nextText = appendTagsToPrompt(cur.text || '', artists);
    onFixedPromptsChange({
      ...fixedPrompts,
      positive: {
        ...cur,
        enabled: true,
        text: nextText,
      },
    });
  }

  function applyReverse(text: string, mode: ReverseApplyMode) {
    if (!draftReady || !promptParam) return '请先选择已加载的创作工作流';
    if (promptIsJson) {
      const parsed = parseJsonPrompt(text);
      if (!parsed.ok) return parsed.error;
      const base = parseJsonPrompt(promptValue, { allowEmpty: true });
      if (mode === 'merge' && !base.ok) return '请先修正创作页当前的 JSON 提示词';
      const value = mode === 'merge' && base.ok ? mergeJsonPrompt(base.value, parsed.value, {
        schema: promptParam.json_schema as JsonSchemaNode | undefined,
      }) : parsed.value;
      patch({ [promptKey]: JSON.stringify(value, null, 2) });
    } else {
      patch({ [promptKey]: mode === 'append' ? joinPromptParts(promptValue, text, 'comma') : text });
    }
  }

  function applyLlmBackfill(payload: LlmBackfillPayload): boolean {
    if (!draftReady || !promptParam) {
      onToast?.('请先选择已加载的创作工作流', 'error');
      return false;
    }
    if (promptIsJson && payload.jsonText != null) {
      const parsed = parseJsonPrompt(payload.jsonText);
      if (!parsed.ok) {
        onToast?.(parsed.error, 'error');
        return false;
      }
      const schemaObj = promptParam.json_schema as JsonSchemaNode | undefined;
      const allowedProps = schemaObj && typeof schemaObj === 'object'
        ? (schemaObj.properties || schemaObj.fields)
        : undefined;
      let incoming = parsed.value;
      if (payload.mode === 'merge_json' && allowedProps && incoming && typeof incoming === 'object' && !Array.isArray(incoming)) {
        const filtered: Record<string, unknown> = {};
        for (const [k, v] of Object.entries(incoming as Record<string, unknown>)) {
          if (k in allowedProps) filtered[k] = v;
        }
        incoming = filtered;
      }
      const base = parseJsonPrompt(promptValue, { allowEmpty: true });
      const value = payload.mode === 'merge_json' && base.ok
        ? mergeJsonPrompt(base.value, incoming, { schema: schemaObj })
        : incoming;
      patch({ [promptKey]: JSON.stringify(value, null, 2) });
      onToast?.('已回填结构化 JSON 提示词', 'success');
      return true;
    }
    const updates: Record<string, unknown> = {};
    if (payload.applyPositive && payload.positive != null) {
      updates[promptKey] = payload.mode === 'append'
        ? joinPromptParts(promptValue, payload.positive, 'comma')
        : payload.positive;
    }
    if (payload.applyNegative && negativePromptKey && payload.negative != null) {
      const curNeg = String(params[negativePromptKey] ?? '');
      updates[negativePromptKey] = payload.mode === 'append'
        ? joinPromptParts(curNeg, payload.negative, 'comma')
        : payload.negative;
    }
    if (Object.keys(updates).length) {
      patch(updates);
      onToast?.('已回填提示词到创作表单', 'success');
      return true;
    }
    return false;
  }

  function saveLlmToPromptLibrary(positive: string) {
    const clean = positive.trim();
    if (!clean) return;
    void addPromptFavorite(clean, 'AI 助手')
      .then(() => onToast?.('已存入提示词库（AI 助手分类）', 'success'))
      .catch((cause) => onToast?.(cause instanceof Error ? cause.message : '存入提示词库失败', 'error'));
  }

  function applyReverseRatio(width: number, height: number) {
    const score = (candidate: typeof sizes[number]) => Math.abs(Math.log((candidate.w / candidate.h) / (width / height)));
    const nearest = sizes.reduce((best, candidate) => score(candidate) < score(best) ? candidate : best);
    const fit = (size: number, spec: typeof wParam) => {
      const minimum = Number(spec?.min) || 1;
      const maximum = Number(spec?.max) || 2048;
      const increment = Number(spec?.step) || 1;
      return minimum + Math.max(0, Math.min(Math.floor((maximum - minimum) / increment),
        Math.round((size - minimum) / increment))) * increment;
    };
    patch({ width: fit(nearest.w, wParam), height: fit(nearest.h, hParam) });
  }


  const hasDeclaredAssets = Boolean(
    (manifest?.assets as { required?: unknown[]; optional?: unknown[] } | undefined)?.required?.length
    || (manifest?.assets as { required?: unknown[]; optional?: unknown[] } | undefined)?.optional?.length,
  );
  const showGeneralReferencePicker = Boolean(manifest && supportsReferences(manifest) && (split.assets.length === 0 || hasDeclaredAssets));
  const imageParams = manifestImageParams(manifest);
  const preserveAllImages = preserveOriginalImages ?? defaultPreserveOriginalImages(manifest);
  const mixedImageDefaults = preserveOriginalImages === undefined && !preserveAllImages
    && imageParams.some((param) => param.preserve_original === true);

  const effectiveComputeSpec = computeSpec || (manifest?.compute_spec as Record<string, unknown> | undefined);
  const targetSpecKey = runtime === 'colab' ? normalizeAllocationKey(effectiveComputeSpec) : null;
  const selectableAccounts = accounts.filter(isAccountSelectable);
  const specUsableAccounts = selectableAccounts.filter(
    (account) => !targetSpecKey || accountAllowsAllocationSpec(account, targetSpecKey) || hasReusableCreationInstanceForSpec(instances, account.account_id, effectiveComputeSpec, gpuOrder),
  );
  const effectiveAccountId = runtimeChoice.accountId || (specUsableAccounts.length === 1 ? specUsableAccounts[0].account_id : null);
  const selectedAccount = accounts.find((a) => a.account_id === effectiveAccountId);
  const selectedAccountAlias = selectedAccount?.alias || effectiveAccountId;
  const selectedInstanceObj = instances.find((item) => (item.id || item.instance_id) === runtimeChoice.instanceId);
  const accountSpecBlockedReason = runtime === 'colab' && !runtimeChoice.instanceId && targetSpecKey
    ? (runtimeChoice.accountId
        ? (selectedAccount && isAccountSelectable(selectedAccount) && !specUsableAccounts.some((a) => a.account_id === selectedAccount.account_id)
            ? `账号「${selectedAccount.alias || selectedAccount.account_id}」不允许分配 ${targetSpecKey}，且无兼容空闲机器可复用；请切换账号或在账号目录中开启。`
            : '')
        : (selectableAccounts.length > 0 && specUsableAccounts.length === 0
            ? `当前没有允许分配 ${targetSpecKey} 的可用 Google 账号，请在设置中的账号目录开启。`
            : ''))
    : '';
  const transferableForCreation = useMemo(
    () => (runtime === 'colab' ? findTransferableInstancesForCreation(instances, effectiveComputeSpec, gpuOrder) : []),
    [runtime, instances, effectiveComputeSpec, gpuOrder],
  );
  const runtimeSummary = [
    runtime === 'mock' ? '离线模拟' : 'Colab GPU',
    selectedAccountAlias ? `账号 ${selectedAccountAlias}` : accountStrategyLabel(runtimeChoice.accountSelectionStrategy),
    ...(runtime === 'colab' ? [computeLabel(effectiveComputeSpec)] : []),
    selectedInstanceObj ? (selectedInstanceObj.instance_label || selectedInstanceObj.label || '指定机器') : '自动分配',
    LIFECYCLE_SHORT[runtimeChoice.lifecycle] + (['smart', 'retain'].includes(runtimeChoice.lifecycle) ? ` ${runtimeChoice.retainIdleMinutes}分` : ''),
  ].join(' · ');

  async function handleFormPaste(e: React.ClipboardEvent) {
    if (!manifest || !supportsReferences(manifest)) return;
    if (isCoveredByOtherModal(e.currentTarget)) return;
    const files = extractClipboardFiles(e.clipboardData).filter((f) => /^(image|video|audio)\//.test(f.type));
    if (!files.length) return;
    e.preventDefault();
    const uploaded = await onUpload(files[0]);
    if (uploaded && split.assets.length > 0) {
      setParams((current) => {
        const targetSlot = split.assets.find((entry) => !current[entry.key]) || split.assets[0];
        return { ...current, [targetSlot.key]: uploaded.id };
      });
    }
  }

  if (!projectId) {
    return (
      <div className="empty">
        <strong>请先选择或新建项目</strong>
        <span>点右上角的项目名称，项目用来归档你的参数预设、素材和作品。</span>
      </div>
    );
  }

  const guard = usage?.guard;
  const blockedAccounts = guard?.hard_tripped_accounts || [];
  const candidateAccounts = specUsableAccounts.length > 0
    ? specUsableAccounts
    : accounts.filter(account => account.enabled !== false && account.allow_allocation !== false && (!targetSpecKey || accountAllowsAllocationSpec(account, targetSpecKey)));
  const floorBlocked = effectiveAccountId
    ? blockedAccounts.some(account => account.account_id === effectiveAccountId)
    : candidateAccounts.length > 0 && candidateAccounts.every(account => blockedAccounts.some(blocked => blocked.account_id === account.account_id));
  const cuBlocked = runtime === 'colab' && (guard?.soft_tripped || floorBlocked);
  const estimateSource = computeSpec ? estimatedSchema : manifest;
  const variant = parameterList(estimateSource).find(parameter => parameter.variants);
  const mode = variant && params[parameterKey(variant, 0)];
  const estimates = estimateSource?.estimates as Record<string, number | null> | undefined;
  const estimate = typeof mode === 'string' && estimates ? estimates[mode] : estimateSource?.estimated_units;
  const estimateRateTag = formatRateSourceTag(estimateSource) || '参考';
  const cuHint = runtime === 'colab' && <>
    {cuBlocked && <p className="status error" role="alert">
      {floorBlocked ? guard?.message : guard?.daily_message}。
      <button className={styles.linkButton} type="button" onClick={onEditGuard}>查看 CU 熔断设置</button>
    </p>}
    <p className="muted small">{estimate == null ? '估算费率未知' : `每个任务约 ${cuNumber(estimate)} CU（${estimateRateTag}）`}</p>
  </>;

  const specBlocked = runtime === 'colab' && (Boolean(specBelowDefaultError) || Boolean(accountSpecBlockedReason));
  const submitBusy = loading === 'submit' || loading === 'preview';
  const submitButton = (
    <button className={desktop ? 'button' : 'button big'} disabled={!draftReady || submitBusy || !!cuBlocked || specBlocked || Boolean(jsonValidationError)} type="button" onClick={onSubmit}>
      <Sparkles size={18} strokeWidth={1.8} aria-hidden />{loading === 'submit' ? '提交中…' : loading === 'preview' ? '检查复用中…' : '立即生成'}
    </button>
  );
  const effectiveError = specBelowDefaultError || accountSpecBlockedReason || jsonValidationError || error;
  const submitError = effectiveError && <p className="status error" role="alert">{effectiveError}</p>;

  return (
    <div className={styles.createForm} onPaste={(e) => void handleFormPaste(e)}>
      <section className={`${styles.stack} ${styles.createFields}`} aria-label={desktop ? '创作参数' : undefined}>
        {/* 1 运行模式紧凑摘要栏（可展开完整运行设置） */}
        <section className={styles.card} aria-label="运行设置">
          <div className={styles.runtimeSummaryBar}>
            <div className={styles.runtimeSummaryText}>
              <span className={styles.runtimeBadge} data-mode={runtime}>
                {runtime === 'mock' ? <Monitor size={14} aria-hidden /> : <Cloud size={14} aria-hidden />}
                {runtime === 'mock' ? '模拟' : 'Colab'}
              </span>
              <span className="small muted">{runtimeSummary}</span>
            </div>
            <div className={styles.runtimeSummaryActions}>
              <InfoTip
                label="运行方式说明"
                text={<><span className={styles.tipLine}><b>离线模拟</b>：{RUNTIME_HELP.mock}</span><span className={styles.tipLine}><b>Colab GPU</b>：{RUNTIME_HELP.colab}</span></>}
              />
              <button
                type="button"
                className="button secondary small"
                aria-expanded={runtimeExpanded}
                onClick={() => setRuntimeExpanded((open) => !open)}
              >
                {runtimeExpanded ? '收起设置' : '运行设置'}
                <ChevronDown size={14} aria-hidden className={runtimeExpanded ? styles.chevOpen : styles.chev} />
              </button>
            </div>
          </div>

          {transferableForCreation.length > 0 && onFocusTransfer && (
            <div className="status" role="status" aria-label="其他域空闲 GPU 转移提示" style={{ display: 'flex', flexWrap: 'wrap', alignItems: 'center', justifyContent: 'space-between', gap: 8 }}>
              <span className="small">
                当前「{domainBadgeLabel(transferableForCreation[0])}」有空闲 {transferableForCreation[0].gpu_reported || 'GPU'} 满足本工作流规格，可免重新抢卡直接转移至创作池。
              </span>
              <button
                type="button"
                className="button secondary small"
                onClick={() => onFocusTransfer({ instanceId: instanceIdOfCard(transferableForCreation[0]), targetPool: 'creation' })}
              >
                <ArrowLeftRight size={14} aria-hidden />
                去实例中心转移至创作池
              </button>
            </div>
          )}

          {runtimeExpanded && (
            <div className={styles.stack}>
              <Segmented<Provider>
                ariaLabel="运行方式"
                value={runtime}
                onChange={setRuntime}
                options={[
                  { value: 'mock', label: '离线模拟', sub: '不扣 CU', icon: <Monitor size={17} strokeWidth={1.6} aria-hidden /> },
                  { value: 'colab', label: 'Colab GPU', sub: settings?.real_enabled ? '真实出图' : '未启用', disabled: !settings?.real_enabled, icon: <Cloud size={17} strokeWidth={1.6} aria-hidden /> },
                ]}
              />
              <RuntimeSelection value={runtimeChoice} accounts={accounts} balances={usage?.accounts} instances={instances} provider={runtime}
                targetSpec={effectiveComputeSpec} gpuOrder={gpuOrder} onChange={onRuntimeChoiceChange} />
              {gpuSelection}
              {batchMode === 'retain' && <p className="muted small">保留机器会继续产生 CU；本站只承诺保留到设定截止，Google 仍可能提前回收。</p>}
              {runtime === 'colab' && (
                <div className="field">
                  <label htmlFor="max-runtime">单个任务最长运行（分钟）</label>
                  <input id="max-runtime" type="number" inputMode="numeric" min={1} step={1} value={maxRuntime} onChange={(e) => setMaxRuntime(Number(e.target.value))} />
                  <span className={styles.hint}>超时会被强制关机，已花的 CU 不退。</span>
                </div>
              )}
              <p className="muted small">
                {runtime === 'mock' ? RUNTIME_HELP.mock : `${RUNTIME_HELP.colab}今日已扣 ${cuNumber(usage?.today_actual_cu)} CU${guard?.daily_limit_cu == null ? '' : ` / ${cuNumber(guard.daily_limit_cu)} CU`}。`}
              </p>
            </div>
          )}
        </section>

        {/* 2 创作类型 + 工作流 */}
        <Card
          icon={<Layers size={17} strokeWidth={1.6} aria-hidden />}
          title="工作流"
          aside={<button type="button" className={styles.linkButton} onClick={() => { setPickerCategory(null); setPickerOpen(true); }}>切换<ChevronRight size={15} strokeWidth={1.6} aria-hidden /></button>}
        >
          <Segmented<Category>
            ariaLabel="创作类型"
            value={category}
            onChange={switchCategory}
            options={[
              { value: 'image', label: '图片生成', icon: <ImageIcon size={17} strokeWidth={1.6} aria-hidden />, disabled: !families.some((f) => f.category === 'image') },
              { value: 'video', label: '视频生成', icon: <Film size={17} strokeWidth={1.6} aria-hidden />, disabled: !families.some((f) => f.category === 'video') },
            ]}
          />
          {activeWorkflow ? (
            <button type="button" className={styles.wfCard} onClick={() => { setPickerCategory(null); setPickerOpen(true); }} aria-label="切换工作流">
              <span className={`${orgStyles.coverBox} ${orgStyles.coverBoxLg}`}>
                {activeWorkflowCover.url && activeWorkflowCover.assetId && !brokenCoverIds.has(activeWorkflowCover.assetId) ? (
                  <img
                    src={activeWorkflowCover.url}
                    alt=""
                    onError={() => {
                      if (activeWorkflowCover.assetId) {
                        setBrokenCoverIds((prev) => new Set(prev).add(activeWorkflowCover.assetId!));
                      }
                    }}
                  />
                ) : (
                  <span
                    className={orgStyles.coverFallback}
                    data-tone={familyBadgeTone(activeWorkflowFamily)}
                  >
                    {familyBadgeInitial(activeWorkflowFamily, activeWorkflowTitle)}
                  </span>
                )}
              </span>
              <span className={styles.wfBody}>
                <span className={styles.wfName}>
                  <strong>{activeWorkflowTitle}</strong>
                  {activeWorkflowFamily && <span className={orgStyles.miniBadge}>{activeWorkflowFamily}</span>}
                  <span className="pill">v{activeWorkflow.workflow_version}</span>
                </span>
                <small className="muted">{subtitle || activeWorkflow.workflow_key}</small>
              </span>
            </button>
          ) : <p className="muted small">{workflows.some(wf => wf.state === 'published')
            ? '请切换到一个已发布的工作流。'
            : '还没有可用的工作流，请先到「资产 › 工作流」发布一个。'}</p>}
          {quickSwitchItems.length > 0 && (
            <div className={orgStyles.quickStrip} aria-label="常用工作流快捷切换">
              {quickSwitchItems.map((entry) => {
                const active = currentFamily?.key === entry.key;
                const cover = resolveWorkflowCover(entry.key, workflowPrefs, gallery, true);
                const hasImg = Boolean(cover.url && cover.assetId && !brokenCoverIds.has(cover.assetId));
                return (
                  <button
                    key={entry.key}
                    type="button"
                    className={orgStyles.quickPill}
                    data-active={active}
                    title={entry.title}
                    onClick={() => chooseFamily(entry.fam)}
                  >
                    <span className={orgStyles.quickPillThumb}>
                      {hasImg && cover.url ? (
                        <img
                          src={cover.url}
                          alt=""
                          loading="lazy"
                          decoding="async"
                          onError={() => {
                            if (cover.assetId) {
                              setBrokenCoverIds((prev) => new Set(prev).add(cover.assetId!));
                            }
                          }}
                        />
                      ) : (
                        <span
                          className={orgStyles.coverFallback}
                          data-tone={familyBadgeTone(entry.family)}
                        >
                          {familyBadgeInitial(entry.family, entry.title)}
                        </span>
                      )}
                    </span>
                    {entry.favorite && <Star size={11} fill="#eab308" color="#eab308" aria-hidden style={{ flex: 'none' }} />}
                    <span className={orgStyles.quickPillText}>{entry.title}</span>
                  </button>
                );
              })}
            </div>
          )}
          <PresetSelectorPanel
            presets={presets}
            activeWorkflow={activeWorkflow}
            workflows={workflows}
            manifest={manifest}
            params={params}
            fixedPrompts={fixedPrompts}
            promptKey={promptKey}
            gallery={gallery}
            draftReady={draftReady}
            selectedPresetId={selectedPresetId}
            onSelectPresetId={onSelectPresetId}
            onApplyPreset={onApplyPreset}
            onSavePreset={onSavePreset}
            onUpdatePreset={onUpdatePreset}
            onToggleStarPreset={onToggleStarPreset}
            onClearPresetCover={onClearPresetCover}
            onRequestDeletePreset={onDeletePreset ? (p) => setDeletingPreset(p) : undefined}
          />
        </Card>

        {/* 3 提示词（含负面提示词与固定提示词） */}
        <Card
          icon={<Pencil size={17} strokeWidth={1.6} aria-hidden />}
          title={promptIsJson ? '提示词 · 结构化 JSON' : '提示词'}
          aside={(
            <div className={promptLibStyles.promptToolbar}>
              {!promptIsJson && (
                <>
                  <button
                    className={promptLibStyles.promptActionBtn}
                    type="button"
                    disabled={!draftReady}
                    onClick={() => setPromptModal({ kind: 'library', target: 'positive' })}
                  >
                    <BookOpen size={14} aria-hidden />
                    词库 / 卡片
                  </button>
                  <button
                    className={promptLibStyles.promptActionBtn}
                    type="button"
                    disabled={!draftReady}
                    onClick={() => setPromptModal({ kind: 'posewear', target: 'positive' })}
                  >
                    <Puzzle size={14} aria-hidden />
                    搭配 / 盲盒
                  </button>
                  <button
                    className={promptLibStyles.promptActionBtn}
                    type="button"
                    disabled={!draftReady}
                    onClick={() => setPromptModal({ kind: 'danbooru', target: 'positive' })}
                  >
                    <Sparkles size={14} aria-hidden />
                    Danbooru
                  </button>
                </>
              )}
              <button
                className="button secondary small"
                type="button"
                disabled={!draftReady}
                onClick={() => setLlmDrawerOpen(true)}
              >
                <Sparkles size={15} aria-hidden />
                AI 助手
              </button>
              <button
                className="button secondary small"
                type="button"
                disabled={!draftReady}
                onClick={() => setReverseOpen(true)}
              >
                <ScanText size={15} aria-hidden />
                图片反推
              </button>
            </div>
          )}
        >
          {promptModal?.kind === 'library' && (
            <PromptLibraryModal
              targetLabel={promptModal.target === 'negative' ? '负面提示词' : '正面提示词'}
              initialDialect={workflowDialect}
              gallery={gallery}
              onAppend={(tags) => applyPromptLibraryTags(promptModal.target, tags, 'append')}
              onReplace={(tags) => applyPromptLibraryTags(promptModal.target, tags, 'replace')}
              onClose={() => setPromptModal(null)}
              onToast={onToast}
            />
          )}
          {promptModal?.kind === 'posewear' && (
            <PoseWearModal
              targetLabel={promptModal.target === 'negative' ? '负面提示词' : '正面提示词'}
              initialDialect={workflowDialect}
              onAppend={(tags) => applyPromptLibraryTags(promptModal.target, tags, 'append')}
              onReplace={(tags) => applyPromptLibraryTags(promptModal.target, tags, 'replace')}
              onClose={() => setPromptModal(null)}
              onToast={onToast}
            />
          )}
          {promptModal?.kind === 'danbooru' && (
            <DanbooruModal
              targetLabel={promptModal.target === 'negative' ? '负面提示词' : '正面提示词'}
              initialDialect={workflowDialect}
              onAppend={(tags) => applyPromptLibraryTags(promptModal.target, tags, 'append')}
              onReplace={(tags) => applyPromptLibraryTags(promptModal.target, tags, 'replace')}
              onApplyArtistsToFixed={applyArtistsToFixedPrompt}
              onClose={() => setPromptModal(null)}
              onToast={onToast}
            />
          )}
          {(reverseOpen || reverseReview || reverseLaunch) && <ImageReverseModal
            projectId={projectId}
            workflow={activeWorkflow ? { workflow_id: workflowId, workflow_key: activeWorkflow.workflow_key,
              workflow_version: activeWorkflow.workflow_version } : null}
            promptIsJson={promptIsJson}
            realEnabled={Boolean(settings?.real_enabled && settings.offline_mode !== true)}
            initialProvider={runtime}
            initialAccount={runtimeChoice.accountId}
            initialAccountStrategy={runtimeChoice.accountSelectionStrategy}
            balances={usage?.accounts}
            accounts={accounts}
            referenceId={selectedAssets[0] || Object.values(params).find((value): value is string =>
              typeof value === 'string' && gallery.some((asset) => asset.id === value))}
            initialJob={reverseReview}
            initialSource={reverseLaunch}
            onJob={(job) => onReverseJob?.(job)}
            onClose={() => { setReverseOpen(false); onCloseReverseReview?.(); onCloseReverseLaunch?.(); }}
            onApply={applyReverse}
            onRatio={hasSize ? applyReverseRatio : undefined}
          />}
          {llmDrawerOpen && (
            <LlmPromptAssistantDrawer
              open={llmDrawerOpen}
              projectId={projectId || null}
              workflow={activeWorkflow || null}
              paramsSnapshot={params}
              currentPrompt={promptValue}
              currentNegativePrompt={negativePromptKey ? String(params[negativePromptKey] ?? '') : ''}
              isJsonWorkflow={promptIsJson}
              jsonSchemaKeys={
                promptParam?.json_schema && typeof promptParam.json_schema === 'object'
                  ? Object.keys(((promptParam.json_schema as JsonSchemaNode).properties || (promptParam.json_schema as JsonSchemaNode).fields || {}))
                  : undefined
              }
              gallery={gallery}
              initialAsset={llmLaunchAsset}
              onClearInitialAsset={onClearLlmLaunchAsset}
              onBackfill={applyLlmBackfill}
              onSaveToPromptLibrary={(pos) => saveLlmToPromptLibrary(pos)}
              onOpenSettings={() => {
                setLlmDrawerOpen(false);
                onOpenLlmSettings?.();
              }}
              onClose={() => {
                setLlmDrawerOpen(false);
                onClearLlmLaunchAsset?.();
              }}
            />
          )}
          {promptIsJson ? (
            <JsonPromptEditor
              ariaLabel="提示词"
              value={promptValue}
              schema={(promptParam?.json_schema as JsonSchemaNode | undefined) || null}
              defaultExample={promptParam?.default}
              disabled={!draftReady}
              allowEmpty={promptParam?.required === false || isFixedPromptActive(fixedPrompts.positive)}
              placeholder={loading === 'schema' ? '正在加载工作流参数…' : '{"summary": {"caption": "..."}}'}
              onChange={(next) => patch({ [promptKey]: next })}
              onSubmitShortcut={() => {
                if (draftReady && loading !== 'submit' && !jsonValidationError) onSubmit();
              }}
            />
          ) : (
            <>
              <PromptAutocompleteInput
                ariaLabel="提示词"
                value={promptValue}
                disabled={!draftReady}
                dialect={workflowDialect}
                placeholder={loading === 'schema' ? '正在加载工作流参数…' : '描述想要的画面（支持中英补全、@画师、__卡片__ 动态抽卡）……'}
                rows={3}
                onChange={(next) => patch({ [promptKey]: next })}
                onSubmitShortcut={() => {
                  if (draftReady && loading !== 'submit') onSubmit();
                }}
              />
              <TagCapsuleEditor
                value={promptValue}
                onChange={(next) => patch({ [promptKey]: next })}
                disabled={!draftReady}
                storageKey="main-positive"
                scopeKey={`${projectId}:${workflowId}`}
                defaultOpen
                triggerWords={triggerWords}
                onToast={onToast}
              />
            </>
          )}
          {negativePromptKey ? (
            <div className="field">
              <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 8 }}>
                <label htmlFor={`gpu-${negativePromptKey}`}>负面提示词</label>
                <button
                  type="button"
                  className={promptLibStyles.promptActionBtn}
                  disabled={!draftReady}
                  onClick={() => setPromptModal({ kind: 'library', target: 'negative' })}
                >
                  <BookOpen size={13} aria-hidden />
                  负面词库
                </button>
              </div>
              <PromptAutocompleteInput
                id={`gpu-${negativePromptKey}`}
                ariaLabel="负面提示词"
                value={negativePromptValue}
                disabled={!draftReady}
                dialect={workflowDialect}
                placeholder="不希望画面中出现的元素（选填），例如：lowres, blurry, extra fingers..."
                rows={2}
                onChange={(next) => patch({ [negativePromptKey]: next })}
                onSubmitShortcut={() => {
                  if (draftReady && loading !== 'submit') onSubmit();
                }}
              />
              <TagCapsuleEditor
                value={negativePromptValue}
                onChange={(next) => patch({ [negativePromptKey]: next })}
                disabled={!draftReady}
                storageKey="main-negative"
                scopeKey={`${projectId}:${workflowId}`}
                defaultOpen={false}
                compact
                onToast={onToast}
              />
            </div>
          ) : null}
          <FixedPromptPanel
            config={fixedPrompts}
            onChange={onFixedPromptsChange}
            scopeKey={`${projectId}:${workflowId}`}
            disabled={!draftReady}
            syncing={fixedPromptsSyncing}
            mainPrompt={promptValue}
            negativePrompt={negativePromptValue}
            hasNegative={Boolean(negativePromptKey)}
            positiveSpec={promptParam}
            negativeSpec={negativePromptParam}
            triggerWords={triggerWords}
            onToast={onToast}
            onSubmitShortcut={() => {
              if (draftReady && loading !== 'submit' && !jsonValidationError) onSubmit();
            }}
          />
        </Card>

        {/* 4 参考素材（有素材槽位时放在前面，方便图生图/图生视频） */}
        {manifest && (split.assets.length > 0 || showGeneralReferencePicker) && (
          <Card
            icon={<ImageIcon size={17} strokeWidth={1.6} aria-hidden />}
            title="参考素材"
            aside={onReferenceScopeChange ? (
              <div className={styles.chipRow} role="group" aria-label="参考素材范围">
                <button
                  type="button"
                  className={styles.chip}
                  data-active={referenceScope === 'project'}
                  aria-pressed={referenceScope === 'project'}
                  onClick={() => onReferenceScopeChange('project')}
                >
                  当前项目
                </button>
                <button
                  type="button"
                  className={styles.chip}
                  data-active={referenceScope === 'all'}
                  aria-pressed={referenceScope === 'all'}
                  onClick={() => onReferenceScopeChange('all')}
                >
                  全部项目
                </button>
              </div>
            ) : undefined}
          >
            <GpuParamForm section="assets" manifest={manifest} values={params} assets={gallery} currentProjectId={projectId} projects={projects} uploadProgress={uploadProgress}
              onChange={(k, v) => patch({ [k]: v })} onUpload={onUpload} excludeKeys={excluded} />
            {showGeneralReferencePicker && (
              <ReferencePicker manifest={manifest} assets={gallery} selected={selectedAssets} currentProjectId={projectId} projects={projects} onChange={setSelectedAssets} onUpload={async (file) => { await onUpload(file); }} />
            )}
            {onPreserveOriginalImagesChange && imageParams.length > 0 && (
              <div style={{ marginTop: 10, paddingTop: 10, borderTop: '1px solid var(--border, rgba(148,163,184,0.18))' }}>
                <label style={{ display: 'flex', alignItems: 'center', gap: 8, cursor: 'pointer', fontSize: 13 }}>
                  <input
                    type="checkbox"
                    checked={preserveAllImages}
                    ref={(input) => { if (input) input.indeterminate = mixedImageDefaults; }}
                    onChange={(event) => onPreserveOriginalImagesChange(event.target.checked)}
                  />
                  <span><strong>原图直传（不压缩）</strong></span>
                </label>
                <p className="muted small" style={{ margin: '4px 0 0 22px' }}>
                  {mixedImageDefaults ? '按工作流设置分别处理各参考图。启用后，所有参考图都将保留原格式与分辨率。' : preserveAllImages
                    ? '保留原分辨率与原格式（PNG/JPG/WebP，单图最高 20MB），超过 400KB 自动分块上传至 Colab，适合超分、精修与图生图。'
                    : '自动缩图并转为 JPEG（≤400KB）随启动代码下发，适合视频参考图，启动更快。'}
                </p>
              </div>
            )}
          </Card>
        )}

        {/* 5 画面尺寸 */}
        {hasSize && (
          <Card
            icon={<SlidersHorizontal size={17} strokeWidth={1.6} aria-hidden />}
            title="画面尺寸"
            aside={<span className={styles.sizeBadge}>{curW || '—'} × {curH || '—'}</span>}
          >
            <div className={styles.ratioGrid} role="group" aria-label="画幅比例">
              {sizes.map((s) => {
                const on = !showCustom && matched?.label === s.label;
                const box = 22;
                const bw = s.rw >= s.rh ? box : Math.round(box * s.rw / s.rh);
                const bh = s.rh >= s.rw ? box : Math.round(box * s.rh / s.rw);
                return (
                  <button key={s.label} type="button" className={styles.ratioChip} data-active={on} aria-pressed={on}
                    onClick={() => { setCustomSize(false); patch({ width: s.w, height: s.h }); }}>
                    <span className={styles.ratioShape} aria-hidden><i style={{ width: bw, height: bh }} /></span>
                    <strong>{s.label}</strong>
                    <small>{s.w}×{s.h}</small>
                  </button>
                );
              })}
              <button type="button" className={styles.ratioChip} data-active={showCustom} aria-pressed={showCustom} onClick={() => setCustomSize(true)}>
                <span className={styles.ratioShape} aria-hidden><i className={styles.ratioDashed} style={{ width: 22, height: 16 }} /></span>
                <strong>自定义</strong>
                <small>手动输入</small>
              </button>
            </div>
            {showCustom && (
              <div className={styles.customSize}>
                <label className={styles.sizeInput}>
                  <span>宽</span>
                  <input type="number" inputMode="numeric" min={minSide} max={maxSide} step={step} value={String(params.width ?? '')}
                    onChange={(e) => patch({ width: Number(e.target.value) || 0 })} />
                  <em>px</em>
                </label>
                <button
                  type="button"
                  className={styles.iconGhost}
                  aria-label="互换宽高"
                  title="互换宽高"
                  disabled={!curW && !curH}
                  onClick={() => patch({ width: curH, height: curW })}
                >
                  <ArrowLeftRight size={15} strokeWidth={1.7} aria-hidden />
                </button>
                <label className={styles.sizeInput}>
                  <span>高</span>
                  <input type="number" inputMode="numeric" min={minSide} max={maxSide} step={step} value={String(params.height ?? '')}
                    onChange={(e) => patch({ height: Number(e.target.value) || 0 })} />
                  <em>px</em>
                </label>
              </div>
            )}
            {showCustom && <p className="muted small">建议取 {step} 的倍数，范围 {minSide}–{maxSide}。尺寸越大越慢、越费 CU。</p>}
          </Card>
        )}

        {/* 6 常用选项（反向提示词 / 时长 / 模式） */}
        {split.options.length > 0 && (
          <Card icon={<SlidersHorizontal size={17} strokeWidth={1.6} aria-hidden />} title="生成选项">
            <GpuParamForm section="options" manifest={manifest} values={params} assets={gallery} uploadProgress={uploadProgress}
              onChange={(k, v) => patch({ [k]: v })} onUpload={onUpload} excludeKeys={excluded} />
          </Card>
        )}

        {/* 7 数量 */}
        <Card>
          <div className={styles.countRow}>
            <div>
              <strong>生成数量</strong>
              <p className="muted small">一次提交几张/几段，多个会按顺序排队并自动归为一批。</p>
            </div>
            <div className={styles.stepper}>
              <button type="button" aria-label="减少数量" disabled={batchCount <= 1} onClick={() => setBatchCount(Math.max(1, batchCount - 1))}><Minus size={16} strokeWidth={1.8} aria-hidden /></button>
              <input aria-label="生成数量" type="number" inputMode="numeric" min={1} max={100} value={batchCount}
                onChange={(e) => setBatchCount(Math.max(1, Math.min(100, Number(e.target.value) || 1)))} />
              <button type="button" aria-label="增加数量" disabled={batchCount >= 100} onClick={() => setBatchCount(Math.min(100, batchCount + 1))}><Plus size={16} strokeWidth={1.8} aria-hidden /></button>
            </div>
          </div>
        </Card>

        {/* 8 高级参数：默认折叠 */}
        {split.advanced.length > 0 && (
          <details className={`foldable ${styles.advanced}`}>
            <summary>
              <span className={styles.advTitle}><SlidersHorizontal size={17} strokeWidth={1.6} aria-hidden />高级参数<span className="pill">{split.advanced.length} 项</span></span>
            </summary>
            <div className="foldContent">
              <p className="muted small">一般不用改。不确定时保持默认即可。</p>
              <GpuParamForm section="advanced" manifest={manifest} values={params} assets={gallery} uploadProgress={uploadProgress}
                onChange={(k, v) => patch({ [k]: v })} onUpload={onUpload} excludeKeys={excluded} />
            </div>
          </details>
        )}

        {children}

        {!desktop && <Card icon={<Play size={17} strokeWidth={1.6} aria-hidden />} title="开始生成" aside={projectTitle ? <span className="muted small">保存至「{projectTitle}」</span> : undefined}>{cuHint}{submitButton}{submitError}</Card>}
      </section>
      {desktop && <div className={styles.createSubmit}>
        {submitError}
        {cuHint}
        <div className={styles.submitRow}>
          <span>{runtime === 'mock' ? '离线模拟' : 'Colab GPU'} · {batchCount} 个任务{projectTitle ? ` · 保存至「${projectTitle}」` : ''}</span>
          {submitButton}
        </div>
      </div>}

      {/* 工作流选择面板 */}
      <WorkflowPickerModal
        open={pickerOpen}
        category={pickerCategory ?? category}
        families={families}
        allWorkflows={workflows}
        currentWorkflowId={workflowId}
        currentFamilyKey={currentFamily?.key}
        prefs={workflowPrefs}
        gallery={coverGallery || gallery}
        modelName={modelName}
        pickable={pickable}
        onChooseFamily={(fam) => { setPickerCategory(null); chooseFamily(fam); }}
        onChooseWorkflow={(wf) => { setPickerCategory(null); chooseWorkflow(wf); }}
        onPatchPrefs={onPatchWorkflowPrefs || (async () => {})}
        onClose={() => { setPickerOpen(false); setPickerCategory(null); }}
      />

      <ConfirmDialog
        open={Boolean(deletingPreset)}
        title="删除参数预设？"
        description={deletingPreset ? `将删除预设「${deletingPreset.name}」，不会影响已有任务和作品。` : ''}
        confirmLabel="确认删除"
        danger
        onCancel={() => setDeletingPreset(null)}
        onConfirm={() => {
          if (deletingPreset && onDeletePreset) {
            onDeletePreset(deletingPreset);
            if (selectedPresetId === deletingPreset.id) onSelectPresetId('');
          }
          setDeletingPreset(null);
        }}
      />
    </div>
  );
}
