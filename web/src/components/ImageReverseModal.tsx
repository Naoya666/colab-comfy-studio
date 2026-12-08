import { useEffect, useMemo, useRef, useState } from 'react';
import { Clipboard, RotateCcw, ScanText, SlidersHorizontal, X } from 'lucide-react';
import {
  ApiError, REVERSE_STYLE_LABELS, apiMessage, createReverseJob,
  deleteReverseStage, formatReverseModelLabel, formatReverseStyleLabel, getGpuJob, getReferenceAssets,
  getReverseCatalog, previewReverseJob, reverseJobThumbnailUrl, stageReverseImage,
  type GalleryAsset, type GpuJob, type Provider, type ReverseBinding, type ReverseCatalog, type ReversePreview,
  type ReverseProvider, type ReverseSelection, type ReverseStage, type ReverseStyle, type ReverseSubmission, type ReverseTarget,
} from '../lib/gpu-api';
import { cancelGpuJob } from '../lib/gpu-api';
import { formatAllocationRetryHeadline, formatRetrySpec } from '../lib/allocation-retry-copy';
import { formatDuration } from '../lib/job-history';
import { formatHourlyRateOption, formatRateOptionSuffix } from '../lib/rate-format';
import { listLlmPresets, type LlmPreset } from '../lib/llm-api';
import { parseJsonPrompt } from '../lib/json-prompt';
import { jobStageLabel, jobStateLabel } from '../lib/job-stage-rows';
import { useBodyScrollLock } from '../lib/modal-scroll-lock';
import {
  DEFAULT_BLOCKED_TAGS_TEXT,
  buildCombinedDualPrompt,
  candidateFloorBounds,
  countBlacklistMatchesInResult,
  evaluateReverseTags,
  readStoredBlockedTags,
  writeStoredBlockedTags,
  type ReverseFilterOptions,
} from '../lib/reverse-tag-filter';
import { buildReverseJobStages, computeTimelineSegments } from '../lib/stage-timeline';
import { HIGH_MEM_ONLY_ACCELERATORS } from '../lib/gpu-spec-order';
import { keyId, terminalStates } from '../lib/ui-helpers';
import type { GpuAccount } from './AccountDirectory';
import { ImageSourceDropzone, type ImageSourceMeta } from './ImageSourceDropzone';
import { isGenericClipboardFilename } from '../lib/clipboard-paste';
import { JsonCodeBlock } from './JsonCodeBlock';
import { ReverseTagBreakdown } from './ReverseTagBreakdown';
import { StageTimelineBar } from './StageTimelineBar';
import styles from '../gpu.module.css';

const FAMILY_NAMES = {
  wd14: 'WD14 v3',
  joycaption: 'JoyCaption Beta One',
  qwen_vl: 'Qwen-VL',
  llm_api: 'LLM 视觉 API（免 GPU）',
};
const RELATIONS = { match: '同规格', downgrade: '降级复用', upgrade: '高于所选' };
const NATURAL_LANGUAGE_STYLES: ReverseStyle[] = ['english_detailed', 'english_concise', 'chinese_detailed'];

function specName(spec?: ReverseTarget['effective_spec'] | null) {
  if (!spec) return '';
  if (spec.accelerator === 'LLM_API') return 'LLM 视觉 API';
  if (spec.variant === 'VARIANT_CLOUD' || spec.accelerator === 'HF_SPACE') return 'HF Space 云端';
  if (spec.variant === 'VARIANT_CPU') return 'CPU';
  const accel = String(spec.accelerator || '').toUpperCase();
  const isHighMem = spec.shape === 'SHAPE_HIGHMEM' && !HIGH_MEM_ONLY_ACCELERATORS.has(accel);
  return `${spec.accelerator}${isHighMem ? ' 高内存' : ''}`;
}

function targetKey(target: ReverseTarget) {
  if (target.target_mode === 'hf_space') return 'hf_space';
  if (target.target_mode === 'llm_api') return 'llm_api';
  return target.target_instance_id || 'new';
}

function clampThreshold(value: number, floor: number): number {
  if (!Number.isFinite(value)) return floor;
  return Math.max(floor, Math.min(1, value));
}

import {
  ACCOUNT_STRATEGY_OPTIONS,
  DEFAULT_GPU_ACCOUNT_STRATEGY,
  accountStrategyLabel,
  decodeAccountSelectValue,
  encodeAccountSelectValue,
  normalizeAccountStrategy,
  shouldShowAutoStrategies,
  type AccountSelectionStrategy,
} from '../lib/account-selection';
import { AccountSelectOptions } from './AccountSelectOptions';
import type { CuAccount } from '../lib/gpu-api';
import { isAccountSelectable } from '../lib/instance-display';

export type ReverseApplyMode = 'replace' | 'append' | 'merge';

export type ReverseLaunchSource =
  | { kind: 'asset'; assetId: string; label?: string; token: string }
  | { kind: 'file'; file: File; label?: string; token: string };

export function ImageReverseModal({
  projectId, workflow, promptIsJson, realEnabled, initialProvider, initialAccount, initialAccountStrategy, accounts, balances, referenceId,
  initialJob, initialSource, onJob, onClose, onApply, onRatio,
}: {
  projectId: string;
  workflow: ReverseBinding | null;
  promptIsJson: boolean;
  realEnabled: boolean;
  initialProvider: Provider;
  initialAccount?: string | null;
  initialAccountStrategy?: AccountSelectionStrategy;
  accounts: GpuAccount[];
  balances?: CuAccount[];
  referenceId?: string;
  initialJob?: GpuJob | null;
  initialSource?: ReverseLaunchSource | null;
  onJob: (job: GpuJob) => void;
  onClose: () => void;
  onApply: (text: string, mode: ReverseApplyMode) => string | undefined;
  onRatio?: (width: number, height: number) => void;
}) {
  const isHistoryReview = Boolean(initialJob);
  const dialog = useRef<HTMLDialogElement>(null);
  const stageRef = useRef<ReverseStage | null>(null);
  const stageSeqRef = useRef(0);
  const autoStagedTokenRef = useRef('');
  const alive = useRef(false);
  const pending = useRef<{ key: string; body: ReverseSubmission } | null>(null);
  const bound = useRef(false);

  const [stage, setStage] = useState<ReverseStage | null>(null);
  const [sourceMeta, setSourceMeta] = useState<ImageSourceMeta | null>(null);
  const [assets, setAssets] = useState<GalleryAsset[] | null>(null);
  const [busy, setBusy] = useState('');
  const [error, setError] = useState('');
  const [notice, setNotice] = useState('');
  const [catalog, setCatalog] = useState<ReverseCatalog | null>(null);
  const [provider, setProvider] = useState<ReverseProvider>(realEnabled ? initialProvider : 'mock');
  const [account, setAccount] = useState(initialAccount || '');
  const [accountStrategy, setAccountStrategy] = useState<AccountSelectionStrategy>(
    () => normalizeAccountStrategy(initialAccountStrategy, DEFAULT_GPU_ACCOUNT_STRATEGY),
  );
  const selectableAccounts = accounts.filter(isAccountSelectable);
  const showAutoStrategies = shouldShowAutoStrategies(selectableAccounts.length);
  const effectiveAccount = account || (!showAutoStrategies && selectableAccounts.length === 1 ? selectableAccounts[0].account_id : '');
  const [reverseMode, setReverseMode] = useState<'single' | 'dual'>('single');
  const [modelKey, setModel] = useState('wd14-swinv2-v3');
  const [style, setStyle] = useState<ReverseStyle>('danbooru_tags');
  const [includeTags, setIncludeTags] = useState(false);
  const [tagModelKey, setTagModelKey] = useState('wd14-swinv2-v3');
  const [specIndex, setSpecIndex] = useState('');
  const [lifecycle, setLifecycle] = useState<ReverseSelection['lifecycle']>('smart');
  const [idle, setIdle] = useState('15');
  const [limit, setLimit] = useState('15');
  const [extra, setExtra] = useState('');
  const [llmProviderId, setLlmProviderId] = useState('');
  const [llmPresetId, setLlmPresetId] = useState('builtin:reverse_default');
  const [llmReversePresets, setLlmReversePresets] = useState<LlmPreset[]>([]);

  // WD14 parameters (shared between submit form and zero-compute post-filter)
  const [general, setGeneral] = useState(() =>
    initialJob?.reverse_request?.wd14_general_threshold != null
      ? String(initialJob.reverse_request.wd14_general_threshold)
      : '0.35',
  );
  const [character, setCharacter] = useState(() =>
    initialJob?.reverse_request?.wd14_character_threshold != null
      ? String(initialJob.reverse_request.wd14_character_threshold)
      : '0.85',
  );
  const [generalMcut, setGeneralMcut] = useState(() =>
    initialJob?.reverse_request?.wd14_general_mcut ?? false,
  );
  const [characterMcut, setCharacterMcut] = useState(() =>
    initialJob?.reverse_request?.wd14_character_mcut ?? false,
  );
  const [rating, setRating] = useState(() =>
    initialJob?.reverse_request?.wd14_keep_rating ?? false,
  );
  const [replaceUnderscores, setReplaceUnderscores] = useState(() =>
    initialJob?.reverse_request?.wd14_replace_underscores ?? true,
  );
  const [showZh, setShowZh] = useState(true);
  const [blockedTagsText, setBlockedTagsText] = useState<string>(() => readStoredBlockedTags());
  const [blacklistEnabled, setBlacklistEnabled] = useState(!isHistoryReview);
  const [filterApplied, setFilterApplied] = useState(false);
  const [manualOverrides, setManualOverrides] = useState<Record<string, boolean>>({});
  const [textDirty, setTextDirty] = useState(false);
  const [thumbError, setThumbError] = useState(false);

  const [preview, setPreview] = useState<ReversePreview | null>(null);
  const [selected, setSelected] = useState('');
  const [shortening, setShortening] = useState(false);
  const [job, setJob] = useState<GpuJob | null>(initialJob || null);
  const [fetchedAtMs, setFetchedAtMs] = useState<number>(() => Date.now());
  const [clockMs, setClockMs] = useState<number>(() => Date.now());
  const [result, setResult] = useState(initialJob?.reverse_result?.prompt_text || '');
  const [captionResult, setCaptionResult] = useState(initialJob?.reverse_result?.caption_text || '');
  const [tagsResult, setTagsResult] = useState(initialJob?.reverse_result?.tags_text || '');
  const [freeResult, setFreeResult] = useState(false);
  const [mismatchAccepted, setMismatchAccepted] = useState(false);
  const [controlsOpen] = useState(() => (typeof window === 'undefined' ? true : window.innerWidth >= 768));

  useBodyScrollLock(true);

  useEffect(() => {
    alive.current = true;
    const element = dialog.current;
    if (!element?.open) element?.showModal();
    return () => {
      alive.current = false;
      element?.close();
      if (stageRef.current && !bound.current) void deleteReverseStage(stageRef.current.staged_image_id).catch(() => {});
    };
  }, []);

  useEffect(() => {
    if (initialJob) return;
    const controller = new AbortController();
    setCatalog(null);
    setError('');
    const catalogAccount = provider === 'colab' ? effectiveAccount : '';
    const catalogStrategy = provider === 'colab' && !effectiveAccount ? accountStrategy : undefined;
    void getReverseCatalog(provider, catalogAccount, controller.signal, projectId, catalogStrategy).then((next) => {
      if (!controller.signal.aborted) {
        setCatalog(next);
        if (next.llm_vision_providers?.length) {
          setLlmProviderId((cur) => {
            if (cur && next.llm_vision_providers?.some((p) => p.id === cur)) return cur;
            const defId = next.llm_defaults?.default_vision_provider_id;
            if (defId && next.llm_vision_providers?.some((p) => p.id === defId)) return defId;
            return next.llm_vision_providers?.[0]?.id || '';
          });
        }
        if (next.llm_defaults?.default_reverse_preset_id) {
          setLlmPresetId((cur) => cur || next.llm_defaults?.default_reverse_preset_id || 'builtin:reverse_default');
        }
      }
    }).catch((cause) => {
      if (!controller.signal.aborted) setError(apiMessage(cause));
    });
    return () => controller.abort();
  }, [accountStrategy, effectiveAccount, initialJob, projectId, provider]);

  useEffect(() => {
    if (initialJob) return;
    const controller = new AbortController();
    void listLlmPresets('reverse', controller.signal)
      .then((list) => {
        if (!controller.signal.aborted) setLlmReversePresets(list);
      })
      .catch(() => { /* optional */ });
    return () => controller.abort();
  }, [initialJob]);

  useEffect(() => {
    setThumbError(false);
  }, [job?.id, stage?.staged_image_id]);

  const jobId = job?.id;
  const active = Boolean(jobId && !terminalStates.has(job?.state || ''));

  useEffect(() => {
    if (!active) return;
    setClockMs(Date.now());
    const id = window.setInterval(() => setClockMs(Date.now()), 1000);
    return () => window.clearInterval(id);
  }, [active]);

  const generalNum = Number(general);
  const characterNum = Number(character);
  const safeGeneral = Number.isFinite(generalNum) ? Math.max(0, Math.min(1, generalNum)) : 0.35;
  const safeCharacter = Number.isFinite(characterNum) ? Math.max(0, Math.min(1, characterNum)) : 0.85;

  const currentFilterOptions = useMemo<ReverseFilterOptions>(() => ({
    generalThreshold: safeGeneral,
    characterThreshold: safeCharacter,
    generalMcut,
    characterMcut,
    generalMcutThreshold: job?.reverse_result?.general_mcut_applied
      ? (job.reverse_result.effective_general_threshold ?? null)
      : null,
    characterMcutThreshold: job?.reverse_result?.character_mcut_applied
      ? (job.reverse_result.effective_character_threshold ?? null)
      : null,
    generalFloor: job?.reverse_result?.general_candidate_floor ?? job?.reverse_result?.candidate_floor ?? 0.15,
    characterFloor: job?.reverse_result?.character_candidate_floor ?? job?.reverse_result?.candidate_floor ?? 0.15,
    keepRating: rating,
    replaceUnderscores,
    blockedTagsText,
    blacklistEnabled,
    manualOverrides,
  }), [
    blockedTagsText,
    blacklistEnabled,
    characterMcut,
    generalMcut,
    job?.reverse_result?.candidate_floor,
    job?.reverse_result?.character_candidate_floor,
    job?.reverse_result?.character_mcut_applied,
    job?.reverse_result?.effective_character_threshold,
    job?.reverse_result?.effective_general_threshold,
    job?.reverse_result?.general_candidate_floor,
    job?.reverse_result?.general_mcut_applied,
    manualOverrides,
    rating,
    replaceUnderscores,
    safeCharacter,
    safeGeneral,
  ]);

  const applyCompletedJobResult = useRef<(next: GpuJob) => void>(() => {});
  applyCompletedJobResult.current = (next: GpuJob) => {
    const rev = next.reverse_result;
    if (!rev) return;
    setManualOverrides({});
    setTextDirty(false);
    const nextGenMcut = next.reverse_request?.wd14_general_mcut ?? generalMcut;
    const nextCharMcut = next.reverse_request?.wd14_character_mcut ?? characterMcut;
    setGeneralMcut(Boolean(nextGenMcut));
    setCharacterMcut(Boolean(nextCharMcut));
    const hasStructuredWd14 = Boolean(rev.tags && rev.tags.length > 0);
    const dual = rev.format === 'dual' || (rev.caption_text != null && rev.tags_text != null);
    if (hasStructuredWd14 && !rev.candidates_truncated) {
      const evaluated = evaluateReverseTags(rev.tags, rev.ratings, {
        generalThreshold: next.reverse_request?.wd14_general_threshold ?? safeGeneral,
        characterThreshold: next.reverse_request?.wd14_character_threshold ?? safeCharacter,
        generalMcut: Boolean(nextGenMcut),
        characterMcut: Boolean(nextCharMcut),
        generalMcutThreshold: rev.general_mcut_applied ? (rev.effective_general_threshold ?? null) : null,
        characterMcutThreshold: rev.character_mcut_applied ? (rev.effective_character_threshold ?? null) : null,
        generalFloor: rev.general_candidate_floor ?? rev.candidate_floor ?? 0.15,
        characterFloor: rev.character_candidate_floor ?? rev.candidate_floor ?? 0.15,
        keepRating: next.reverse_request?.wd14_keep_rating ?? rating,
        replaceUnderscores: next.reverse_request?.wd14_replace_underscores ?? replaceUnderscores,
        blockedTagsText,
        blacklistEnabled: true,
        manualOverrides: {},
      });
      setBlacklistEnabled(true);
      setFilterApplied(true);
      if (dual) {
        setCaptionResult(rev.caption_text || '');
        setTagsResult(evaluated.tagsText);
        setResult(buildCombinedDualPrompt(rev.caption_text || '', evaluated.tagsText));
      } else {
        setResult(evaluated.tagsText);
        setCaptionResult('');
        setTagsResult(evaluated.tagsText);
      }
      return;
    }
    setFilterApplied(false);
    setResult(rev.prompt_text || '');
    setCaptionResult(rev.caption_text || '');
    setTagsResult(rev.tags_text || '');
  };

  useEffect(() => {
    if (!jobId || !active) return;
    let live = true;
    let timer = 0;
    async function poll() {
      try {
        const next = await getGpuJob(jobId!);
        if (!live) return;
        const now = Date.now();
        setFetchedAtMs(now);
        setClockMs(now);
        setJob(next);
        if (next.reverse_result) {
          applyCompletedJobResult.current(next);
        }
        if (terminalStates.has(next.state || '')) return;
      } catch (cause) {
        if (live) setError(apiMessage(cause));
      }
      if (live) timer = window.setTimeout(poll, 1800);
    }
    timer = window.setTimeout(poll, 900);
    return () => { live = false; window.clearTimeout(timer); };
  }, [active, jobId]);

  const isLlmApi = provider === 'llm_api';
  const localCatalogModels = catalog?.models.filter((item) => item.family !== 'llm_api') || [];
  const captionModels = localCatalogModels.filter((item) => item.output_styles.some((s) => NATURAL_LANGUAGE_STYLES.includes(s)));
  const tagModels = localCatalogModels.filter((item) => item.output_styles.includes('danbooru_tags'));
  const effectiveModelKey = isLlmApi
    ? 'llm-api-vision'
    : reverseMode === 'dual'
      ? (captionModels.some((item) => item.model_key === modelKey) ? modelKey : captionModels[0]?.model_key || modelKey)
      : (modelKey === 'llm-api-vision' ? (localCatalogModels[0]?.model_key || 'wd14-swinv2-v3') : modelKey);
  const model = catalog?.models.find((item) => item.model_key === effectiveModelKey);
  const availableStyles = reverseMode === 'dual' && !isLlmApi
    ? model?.output_styles.filter((item) => NATURAL_LANGUAGE_STYLES.includes(item))
    : model?.output_styles.filter((item) => item !== 'workflow_json' || (promptIsJson && workflow));
  const currentStyle = availableStyles?.includes(style)
    ? style
    : availableStyles?.[0] || (isLlmApi || reverseMode === 'dual' ? 'english_detailed' : 'danbooru_tags');
  const canIncludeTags = Boolean(!isLlmApi && reverseMode === 'single' && model && model.family !== 'wd14' && NATURAL_LANGUAGE_STYLES.includes(currentStyle));
  const currentTagModelKey = tagModels.some((item) => item.model_key === tagModelKey)
    ? tagModelKey
    : tagModels[0]?.model_key || tagModelKey;
  const effectiveTagModelKey = isLlmApi
    ? null
    : reverseMode === 'dual'
      ? (tagModels.length ? currentTagModelKey : null)
      : (canIncludeTags && includeTags ? effectiveModelKey : null);
  const tagModel = effectiveTagModelKey ? catalog?.models.find((item) => item.model_key === effectiveTagModelKey) : undefined;
  const usesWd14 = !isLlmApi && (model?.family === 'wd14' || tagModel?.family === 'wd14');
  const usesVlm = Boolean(isLlmApi || (model && model.family !== 'wd14'));
  const canUseHfSpace = Boolean(!isLlmApi && reverseMode === 'single' && model?.family === 'wd14');
  const isHfSpace = provider === 'hf_space';
  const llmVisionProviders = catalog?.llm_vision_providers || [];
  const selectedLlmProvider = llmVisionProviders.find((p) => p.id === llmProviderId) || llmVisionProviders[0] || null;

  useEffect(() => {
    if (provider === 'hf_space' && model && !canUseHfSpace) {
      setProvider(realEnabled ? 'colab' : 'mock');
      setSpecIndex('');
    }
  }, [canUseHfSpace, model, provider, realEnabled]);
  const requiredModelKeys = effectiveTagModelKey && effectiveTagModelKey !== effectiveModelKey
    ? [effectiveModelKey, effectiveTagModelKey]
    : [effectiveModelKey];
  const specs = catalog?.specs.filter((item) => requiredModelKeys.every((key) => item.eligible_models.includes(key))) || [];
  const chosenSpec = specs.find((item) => JSON.stringify(item.key) === specIndex) || specs[0];
  const selection: ReverseSelection = {
    provider, model_key: effectiveModelKey, tag_model_key: effectiveTagModelKey, compute_spec: chosenSpec?.key || null,
    account_id: provider === 'colab' && effectiveAccount ? effectiveAccount : null,
    ...(provider === 'colab' && !effectiveAccount ? { account_selection_strategy: accountStrategy } : {}),
    lifecycle,
    retain_idle_minutes: Number(idle), max_runtime_minutes: Number(limit),
  };
  const targets = preview ? [preview.create_new, ...preview.reusable_instances] : [];
  const target = targets.find((item) => targetKey(item) === selected);
  const binding = job?.reverse_request?.workflow_binding;
  const reverseResult = job?.reverse_result || null;
  const isJson = !freeResult && reverseResult?.format === 'json';
  const isDual = Boolean(!freeResult && reverseResult && (
    reverseResult.format === 'dual'
    || (reverseResult.caption_text != null && reverseResult.tags_text != null)
  ));
  const hasWd14Structured = Boolean(!freeResult && reverseResult && (
    (reverseResult.tags && reverseResult.tags.length > 0)
    || (reverseResult.ratings && reverseResult.ratings.length > 0)
  ));
  const hasWd14Tags = Boolean(!freeResult && reverseResult?.tags && reverseResult.tags.length > 0);
  const isVlmTagList = Boolean(!freeResult && reverseResult && reverseResult.format === 'tags' && !hasWd14Tags);
  const hasResult = Boolean((reverseResult && !active) || freeResult);

  const bounds = useMemo(() => candidateFloorBounds(reverseResult), [reverseResult]);
  const evaluated = useMemo(
    () => (hasWd14Structured ? evaluateReverseTags(reverseResult?.tags, reverseResult?.ratings, currentFilterOptions) : null),
    [currentFilterOptions, hasWd14Structured, reverseResult?.ratings, reverseResult?.tags],
  );
  const historyBlacklistDiffCount = useMemo(() => {
    if (!isHistoryReview || filterApplied || !hasWd14Tags) return 0;
    return countBlacklistMatchesInResult(reverseResult, safeGeneral, safeCharacter, rating, blockedTagsText);
  }, [blockedTagsText, filterApplied, hasWd14Tags, isHistoryReview, rating, reverseResult, safeCharacter, safeGeneral]);

  const activeTagsText = isDual ? tagsResult : result;
  const filterDiffersFromDirtyText = Boolean(
    textDirty && filterApplied && evaluated && evaluated.tagsText !== activeTagsText,
  );
  const combinedResult = buildCombinedDualPrompt(captionResult, tagsResult);
  const mismatch = Boolean(binding && (!workflow || workflow.workflow_id !== binding.workflow_id ||
    String(workflow.workflow_version) !== String(binding.workflow_version)));
  const dimensions = stage
    ? { orig_width: stage.orig_width, orig_height: stage.orig_height }
    : job?.reverse_request?.source_summary;
  const parsedJsonPreview = useMemo(() => (isJson ? parseJsonPrompt(result) : null), [isJson, result]);
  const jsonValid = !isJson || Boolean(parsedJsonPreview?.ok);
  const prettyJson = useMemo(() => {
    if (!isJson || !parsedJsonPreview?.ok) return '';
    try {
      return JSON.stringify(parsedJsonPreview.value, null, 2);
    } catch {
      return '';
    }
  }, [isJson, parsedJsonPreview]);

  const vlmTagChips = useMemo(() => {
    if (!isVlmTagList) return [];
    return result.split(/[,，\n]+/).map((item) => item.trim()).filter(Boolean);
  }, [isVlmTagList, result]);

  const elapsedDeltaSeconds = active ? Math.max(0, (clockMs - fetchedAtMs) / 1000) : 0;
  const timeline = useMemo(() => buildReverseJobStages({
    state: job?.state,
    stage: job?.stage,
    timings: (job?.timings || job?.worker_timings || null) as Record<string, number> | null,
    timingDetails: job?.timing_details || null,
    elapsedDeltaSeconds,
  }), [elapsedDeltaSeconds, job?.stage, job?.state, job?.timing_details, job?.timings, job?.worker_timings]);
  const timelineSummary = useMemo(() => computeTimelineSegments(timeline), [timeline]);

  const thumbSrc = stage?.thumbnail
    || (!thumbError && job?.id && job.reverse_request?.source_summary?.has_thumbnail
      ? reverseJobThumbnailUrl(job.id)
      : '');

  function syncFilteredText(nextOptions: ReverseFilterOptions, applyNow = true) {
    if (!hasWd14Tags || !reverseResult) return;
    if (applyNow) setFilterApplied(true);
    if (textDirty) return;
    const nextEval = evaluateReverseTags(reverseResult.tags, reverseResult.ratings, nextOptions);
    if (isDual) {
      setTagsResult(nextEval.tagsText);
      setResult(buildCombinedDualPrompt(captionResult, nextEval.tagsText));
    } else {
      setResult(nextEval.tagsText);
      setTagsResult(nextEval.tagsText);
    }
  }

  function updateGeneralThreshold(nextVal: string) {
    setGeneral(nextVal);
    const parsed = Number(nextVal);
    if (hasWd14Tags && Number.isFinite(parsed)) {
      syncFilteredText({ ...currentFilterOptions, generalThreshold: Math.max(0, Math.min(1, parsed)) });
    }
  }

  function updateCharacterThreshold(nextVal: string) {
    setCharacter(nextVal);
    const parsed = Number(nextVal);
    if (hasWd14Tags && Number.isFinite(parsed)) {
      syncFilteredText({ ...currentFilterOptions, characterThreshold: Math.max(0, Math.min(1, parsed)) });
    }
  }

  function updateGeneralMcut(nextVal: boolean) {
    setGeneralMcut(nextVal);
    if (hasWd14Tags) {
      syncFilteredText({ ...currentFilterOptions, generalMcut: nextVal });
    }
  }

  function updateCharacterMcut(nextVal: boolean) {
    setCharacterMcut(nextVal);
    if (hasWd14Tags) {
      syncFilteredText({ ...currentFilterOptions, characterMcut: nextVal });
    }
  }

  function updateKeepRating(nextVal: boolean) {
    setRating(nextVal);
    if (hasWd14Tags) {
      syncFilteredText({ ...currentFilterOptions, keepRating: nextVal });
    }
  }

  function updateReplaceUnderscores(nextVal: boolean) {
    setReplaceUnderscores(nextVal);
    if (hasWd14Tags) {
      syncFilteredText({ ...currentFilterOptions, replaceUnderscores: nextVal });
    }
  }

  function updateBlockedTags(nextText: string) {
    setBlockedTagsText(nextText);
    writeStoredBlockedTags(nextText);
    if (hasWd14Tags && (blacklistEnabled || filterApplied)) {
      const nextEnabled = true;
      setBlacklistEnabled(nextEnabled);
      syncFilteredText({ ...currentFilterOptions, blockedTagsText: nextText, blacklistEnabled: nextEnabled });
    }
  }

  function resetBlockedTags() {
    updateBlockedTags(DEFAULT_BLOCKED_TAGS_TEXT);
    setNotice('已恢复默认过滤词');
  }

  function toggleBlacklistEnabled(nextEnabled: boolean) {
    setBlacklistEnabled(nextEnabled);
    if (hasWd14Tags) {
      syncFilteredText({ ...currentFilterOptions, blacklistEnabled: nextEnabled });
    }
  }

  function toggleTag(tagKey: string, nextSelected: boolean) {
    const nextOverrides = { ...manualOverrides, [tagKey]: nextSelected };
    setManualOverrides(nextOverrides);
    syncFilteredText({ ...currentFilterOptions, manualOverrides: nextOverrides });
  }

  function applyFilteredToTextarea() {
    if (!evaluated) return;
    setTextDirty(false);
    setFilterApplied(true);
    if (isDual) {
      setTagsResult(evaluated.tagsText);
      setResult(buildCombinedDualPrompt(captionResult, evaluated.tagsText));
    } else {
      setResult(evaluated.tagsText);
      setTagsResult(evaluated.tagsText);
    }
    setNotice('已按当前筛选条件更新文本框');
  }

  async function stageSource(
    source: Parameters<typeof stageReverseImage>[0],
    meta?: ImageSourceMeta,
    options?: { force?: boolean },
  ) {
    if ((!options?.force && busy) || job || preview) return false;
    const seq = ++stageSeqRef.current;
    setBusy('stage');
    setError('');
    setNotice('');
    setFreeResult(false);
    try {
      const next = await stageReverseImage(source);
      if (!alive.current || seq !== stageSeqRef.current) {
        void deleteReverseStage(next.staged_image_id).catch(() => {});
        return false;
      }
      const previous = stageRef.current;
      stageRef.current = next;
      setStage(next);
      if (meta) {
        setSourceMeta(meta);
      } else if (source instanceof File) {
        setSourceMeta({ kind: 'upload', label: source.name ? `本地上传 · ${source.name}` : '本地上传' });
      } else if (source.source_kind === 'url') {
        let host = 'URL 导入';
        try { host = `URL · ${new URL(source.url).host}`; } catch { /* ignore */ }
        setSourceMeta({ kind: 'url', label: host });
      } else {
        setSourceMeta({ kind: 'asset', label: '作品库' });
      }
      if (previous) void deleteReverseStage(previous.staged_image_id).catch(() => {});
      return true;
    } catch (cause) {
      if (alive.current && seq === stageSeqRef.current) setError(apiMessage(cause));
      return false;
    } finally {
      if (alive.current && seq === stageSeqRef.current) setBusy('');
    }
  }

  const stageSourceRef = useRef(stageSource);
  stageSourceRef.current = stageSource;

  useEffect(() => {
    if (initialJob || !initialSource) return;
    if (autoStagedTokenRef.current === initialSource.token) return;
    let cancelled = false;
    const source = initialSource;
    const payload = source.kind === 'asset'
      ? { source_kind: 'asset' as const, asset_id: source.assetId }
      : source.file;
    const meta: ImageSourceMeta = source.kind === 'asset'
      ? { kind: 'asset', label: source.label || '作品库' }
      : { kind: 'upload', label: source.label || (source.file.name ? `原生作品 · ${source.file.name}` : '原生作品') };
    void stageSourceRef.current(payload, meta, { force: true }).then((ok) => {
      if (!cancelled && ok) {
        autoStagedTokenRef.current = source.token;
      }
    });
    return () => {
      cancelled = true;
    };
  }, [initialJob, initialSource]);

  async function loadGalleryAssets() {
    if (assets) return;
    setBusy('assets');
    setError('');
    try {
      setAssets((await getReferenceAssets()).filter((item) => item.mime?.startsWith('image/')));
    } catch (cause) {
      setError(apiMessage(cause));
    } finally {
      setBusy('');
    }
  }

  async function loadPreview() {
    if (!stage || busy || !model) return;
    if (!isHfSpace) {
      const validMinutes = (value: number) => Number.isSafeInteger(value) && value >= 1;
      if (!validMinutes(selection.retain_idle_minutes) || !validMinutes(selection.max_runtime_minutes)) {
        setError('空闲保留时间和运行时长应为至少 1 分钟的整数');
        return;
      }
    }
    if (usesWd14) {
      const checkVals = [
        ...(generalMcut ? [] : [general]),
        ...(characterMcut ? [] : [character]),
      ];
      if (checkVals.some((value) => !value.trim() || !(Number(value) >= 0 && Number(value) <= 1))) {
        setError('阈值必须在 0 到 1 之间');
        return;
      }
    }
    setBusy('preview');
    setError('');
    try {
      const next = await previewReverseJob({
        ...selection,
        ...(isHfSpace ? { compute_spec: null, account_id: null } : {}),
        project_id: projectId,
      });
      setPreview(next);
      setSelected(next.create_new.target_mode === 'hf_space' && next.create_new.selectable ? targetKey(next.create_new) : '');
      setShortening(false);
    } catch (cause) { setError(apiMessage(cause)); }
    finally { setBusy(''); }
  }

  async function submitLlmApiDirectly() {
    if (!stage || busy) return;
    if (!selectedLlmProvider) {
      setError('尚未配置支持视觉能力的 LLM 渠道，请前往「设置 → 通知与外部服务」添加视觉渠道。');
      return;
    }
    if (!selectedLlmProvider.model?.trim()) {
      setError('所选视觉渠道尚未填写默认模型名称，请前往「设置 → 通知与外部服务」补全后再试。');
      return;
    }
    setBusy('submit');
    setError('');
    const body: ReverseSubmission = {
      provider: 'llm_api',
      model_key: 'llm-api-vision',
      tag_model_key: null,
      compute_spec: null,
      account_id: null,
      lifecycle: 'smart',
      retain_idle_minutes: 15,
      max_runtime_minutes: 5,
      llm_provider_id: selectedLlmProvider.id,
      llm_preset_id: llmPresetId || 'builtin:reverse_default',
      expected_provider_version: selectedLlmProvider.version,
      expected_target: selectedLlmProvider.canonical_target,
      expected_model: selectedLlmProvider.model,
      project_id: projectId,
      staged_image_id: stage.staged_image_id,
      target_mode: 'llm_api',
      target_instance_id: null,
      confirm_lifetime_shortening: false,
      output_style: currentStyle,
      ...(currentStyle === 'workflow_json' && workflow ? {
        workflow_id: workflow.workflow_id, workflow_version: workflow.workflow_version,
      } : {}),
      extra_instruction: extra,
      wd14_general_threshold: safeGeneral,
      wd14_character_threshold: safeCharacter,
      wd14_general_mcut: generalMcut,
      wd14_character_mcut: characterMcut,
      wd14_keep_rating: rating,
      wd14_replace_underscores: replaceUnderscores,
    };
    const key = keyId();
    try {
      const created = await createReverseJob(body, key);
      bound.current = true;
      const now = Date.now();
      setFetchedAtMs(now);
      setClockMs(now);
      setJob(created);
      if (created.reverse_result) {
        applyCompletedJobResult.current(created);
      } else {
        setResult('');
        setCaptionResult('');
        setTagsResult('');
      }
      onJob(created);
    } catch (cause) {
      setError(apiMessage(cause));
    } finally {
      setBusy('');
    }
  }

  async function submit() {
    if (!target?.selectable || !stage || busy || (target.will_shorten_lifetime && !shortening)) return;
    if (isHfSpace && !target.space_url) {
      setPreview(null);
      setError('请重新预览并确认 Hugging Face Space 上传目标');
      return;
    }
    const body: ReverseSubmission = {
      ...selection,
      ...(isHfSpace ? { compute_spec: null, account_id: null, expected_space_url: target.space_url } : {}),
      project_id: projectId, staged_image_id: stage.staged_image_id,
      target_mode: target.target_mode, target_instance_id: target.target_instance_id || null,
      confirm_lifetime_shortening: shortening, output_style: currentStyle,
      ...(currentStyle === 'workflow_json' && workflow ? {
        workflow_id: workflow.workflow_id, workflow_version: workflow.workflow_version,
      } : {}),
      extra_instruction: usesVlm ? extra : '',
      wd14_general_threshold: safeGeneral,
      wd14_character_threshold: safeCharacter,
      wd14_general_mcut: generalMcut,
      wd14_character_mcut: characterMcut,
      wd14_keep_rating: rating, wd14_replace_underscores: replaceUnderscores,
    };
    if (!pending.current || JSON.stringify(pending.current.body) !== JSON.stringify(body)) {
      pending.current = { key: keyId(), body };
    }
    setBusy('submit');
    setError('');
    try {
      const next = await createReverseJob(pending.current.body, pending.current.key);
      bound.current = true;
      const now = Date.now();
      setFetchedAtMs(now);
      setClockMs(now);
      setJob(next);
      if (next.reverse_result) {
        applyCompletedJobResult.current(next);
      } else {
        setResult('');
        setCaptionResult('');
        setTagsResult('');
      }
      onJob(next);
    } catch (cause) {
      if (cause instanceof ApiError && cause.code === 'HF_SPACE_TARGET_CHANGED') {
        setPreview(null);
        setSelected('');
        pending.current = null;
        setError(apiMessage(cause));
      } else if (!(cause instanceof ApiError) || cause.status === 0 || cause.status >= 500) {
        setError('尚未确认提交结果，请使用同一选项再次确认提交。');
      } else {
        setError(apiMessage(cause));
      }
    } finally { setBusy(''); }
  }

  async function cancel() {
    if (!jobId || busy) return;
    setBusy('cancel');
    setError('');
    try {
      const next = await cancelGpuJob(jobId);
      const now = Date.now();
      setFetchedAtMs(now);
      setClockMs(now);
      setJob(next);
      onJob(next);
    } catch (cause) { setError(apiMessage(cause)); }
    finally { setBusy(''); }
  }

  function fillText(text: string, mode: ReverseApplyMode, successNotice = '已填入主提示词') {
    const message = onApply(text, mode);
    setError(message || '');
    if (!message) setNotice(successNotice);
  }

  async function copyText(text: string, successNotice = '已复制提示词') {
    try { await navigator.clipboard.writeText(text); setNotice(successNotice); }
    catch { setError('无法访问剪贴板，请选择并手动复制提示词'); }
  }

  const close = () => { if (busy !== 'submit') onClose(); };

  const summaryDurationText = timelineSummary.hasMeasuredDuration
    ? `总耗时 ${formatDuration(timelineSummary.totalSeconds)}`
    : (typeof job?.execution_seconds === 'number' && Number.isFinite(job.execution_seconds) && job.execution_seconds >= 0
      ? `约 ${formatDuration(job.execution_seconds)}`
      : '暂无计时');

  const selectedAccountLabel = provider === 'colab'
    ? (effectiveAccount
      ? (accounts.find((item) => item.account_id === effectiveAccount)?.alias || '指定账号')
      : accountStrategyLabel(accountStrategy))
    : '';
  const reverseRetry = job?.allocation_retry ?? null;
  const reverseRetryActive = Boolean(reverseRetry?.active && active);
  const reverseRetryClockSec = Math.floor(clockMs / 1000);

  return (
    <dialog
      ref={dialog}
      className={`${styles.dialog} ${styles.reverseDialog} ${hasResult ? styles.reverseDialogWide : ''}`}
      aria-labelledby="image-reverse-title"
      onCancel={(event) => { event.preventDefault(); close(); }}
      onClick={(event) => { if (event.target === event.currentTarget) close(); }}
    >
      <div className={styles.cardHead}>
        <h2 id="image-reverse-title"><ScanText size={18} aria-hidden /> 图片反推</h2>
        <button type="button" className={styles.iconGhost} aria-label="关闭图片反推" disabled={busy === 'submit'} onClick={close}><X size={19} /></button>
      </div>
      {error && <p role="alert" className="status error">{error}</p>}
      {notice && <p role="status" className="muted small">{notice}</p>}

      {!job && !preview && !freeResult && <>
        <ImageSourceDropzone
          stage={stage}
          sourceMeta={sourceMeta}
          busy={busy === 'stage'}
          assetsLoading={busy === 'assets'}
          assets={assets}
          referenceId={referenceId}
          pasteEnabled={busy !== 'stage' && busy !== 'submit'}
          onSelectFile={(file, meta) => {
            const label = meta?.source === 'paste'
              ? (isGenericClipboardFilename(file.name) ? '剪贴板粘贴' : `剪贴板粘贴 · ${file.name}`)
              : (file.name ? `本地上传 · ${file.name}` : '本地上传');
            void stageSource(file, { kind: 'upload', label });
          }}
          onSubmitUrl={(nextUrl) => stageSource({ source_kind: 'url', url: nextUrl })}
          onOpenGallery={loadGalleryAssets}
          onSelectAsset={(assetId, label) => {
            void stageSource({ source_kind: 'asset', asset_id: assetId }, { kind: 'asset', label: label ? `作品库 · ${label}` : '作品库' });
          }}
          onSelectReference={referenceId ? () => {
            void stageSource({ source_kind: 'asset', asset_id: referenceId }, { kind: 'reference', label: '当前参考图' });
          } : undefined}
          onReadEmbedded={() => {
            if (!stage?.embedded_prompt.detected) return;
            setResult(stage.embedded_prompt.prompt_text || '');
            setFreeResult(true);
            setError('');
          }}
        />

        {/* 计算来源选择：自部署 / HF Space vs LLM 视觉 API（免 GPU） */}
        <div className={styles.segmented} role="tablist" aria-label="反推计算来源">
          <button
            type="button"
            role="tab"
            aria-selected={!isLlmApi}
            data-active={!isLlmApi}
            onClick={() => {
              if (isLlmApi) {
                setProvider(realEnabled ? 'colab' : 'mock');
                setModel('wd14-swinv2-v3');
                setSpecIndex('');
              }
            }}
          >
            Colab / HF Space 反推
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={isLlmApi}
            data-active={isLlmApi}
            onClick={() => {
              setProvider('llm_api');
              setReverseMode('single');
              setModel('llm-api-vision');
              setStyle('english_detailed');
              setSpecIndex('');
            }}
          >
            LLM 视觉 API（免 GPU）
          </button>
        </div>

        {isLlmApi ? (
          <div className={styles.stack}>
            <div className={styles.reverseGrid}>
              <label className="field">视觉 LLM 渠道
                <select
                  value={selectedLlmProvider?.id || ''}
                  disabled={!llmVisionProviders.length}
                  onChange={(e) => setLlmProviderId(e.target.value)}
                >
                  {!llmVisionProviders.length && <option value="">尚未配置支持视觉的 LLM 渠道</option>}
                  {llmVisionProviders.map((p) => (
                    <option key={p.id} value={p.id}>{p.name} · {p.model}</option>
                  ))}
                </select>
              </label>
              <label className="field">输出风格
                <select value={currentStyle} onChange={(e) => setStyle(e.target.value as ReverseStyle)}>
                  {(availableStyles || ['english_detailed', 'english_concise', 'chinese_detailed', 'danbooru_tags']).map((item) => (
                    <option key={item} value={item}>{REVERSE_STYLE_LABELS[item]}</option>
                  ))}
                </select>
              </label>
            </div>
            <label className="field">反推预设
              <select value={llmPresetId} onChange={(e) => setLlmPresetId(e.target.value)}>
                {llmReversePresets.length === 0 ? (
                  <option value="builtin:reverse_default">默认 · 通用视觉反推</option>
                ) : (
                  llmReversePresets.map((p) => (
                    <option key={p.id} value={p.id}>{p.readonly ? '★ ' : ''}{p.name}</option>
                  ))
                )}
              </select>
            </label>
            <label className="field">附加指令（选填）
              <textarea maxLength={500} rows={2} value={extra} placeholder="例如：重点描述人物服装纹理与光影氛围…" onChange={(e) => setExtra(e.target.value)} />
            </label>
            <div className={styles.reverseNotice}>
              <span className="small">
                {selectedLlmProvider
                  ? selectedLlmProvider.model?.trim()
                    ? <>发送目标：<strong>{selectedLlmProvider.name}</strong> · <code>{selectedLlmProvider.model}</code>（0 CU · 免开机）</>
                    : <>视觉渠道 <strong>{selectedLlmProvider.name}</strong> 尚未配置默认模型，请先前往「设置 → 通知与外部服务」填写模型名称。</>
                  : '尚未配置可用视觉渠道，请前往「设置 → 通知与外部服务」添加并启用视觉能力。'}
              </span>
              <span className="muted small">
                反推输入最高 {catalog?.llm_reverse_max_edge ?? 1344}px（配置长边超过 1344px 时自动按 1344px 执行），原图用完即物理销毁。
              </span>
            </div>
            <button
              className="button"
              type="button"
              disabled={!stage || !selectedLlmProvider || !selectedLlmProvider.model?.trim() || Boolean(busy)}
              onClick={() => void submitLlmApiDirectly()}
            >
              {busy === 'submit' ? '正在提交视觉反推…' : '开始 LLM 视觉反推（免 GPU）'}
            </button>
          </div>
        ) : (
        <>
        <div className={styles.segmented} role="tablist" aria-label="反推模式">
          <button type="button" role="tab" aria-selected={reverseMode === 'single'} data-active={reverseMode === 'single'}
            disabled={!catalog} onClick={() => { setReverseMode('single'); setSpecIndex(''); }}>单模型</button>
          <button type="button" role="tab" aria-selected={reverseMode === 'dual'} data-active={reverseMode === 'dual'}
            disabled={!catalog} onClick={() => {
              setReverseMode('dual');
              setSpecIndex('');
              if (captionModels.length && !captionModels.some((item) => item.model_key === modelKey)) {
                setModel(captionModels[0].model_key);
              }
              if (!NATURAL_LANGUAGE_STYLES.includes(style)) setStyle('english_detailed');
            }}>双模型组合</button>
        </div>

        {reverseMode === 'single' ? <>
          <div className={styles.reverseGrid}>
            <label className="field">反推模型
              <select value={effectiveModelKey} disabled={!catalog} onChange={(event) => {
                setModel(event.target.value); setSpecIndex('');
              }}>
                {!catalog && <option value={modelKey}>正在加载模型目录…</option>}
                {(Object.keys(FAMILY_NAMES) as ReverseCatalog['models'][number]['family'][]).filter((f) => f !== 'llm_api').map((family) =>
                  <optgroup key={family} label={FAMILY_NAMES[family]}>
                    {localCatalogModels.filter((item) => item.family === family).map((item) =>
                      <option key={item.model_key} value={item.model_key}>{item.label}</option>)}
                  </optgroup>)}
              </select>
            </label>
            <label className="field">输出风格
              <select value={currentStyle} disabled={!model} onChange={(event) => setStyle(event.target.value as ReverseStyle)}>
                {(availableStyles || []).map((item) => <option key={item} value={item}>{REVERSE_STYLE_LABELS[item]}</option>)}
              </select>
            </label>
          </div>
          {canIncludeTags && <label className={styles.checkRow}>
            <input type="checkbox" checked={includeTags} onChange={(event) => setIncludeTags(event.target.checked)} />
            同时输出 Danbooru 标签（同模型二次推理）
          </label>}
        </> : <>
          <div className={styles.reverseGrid}>
            <label className="field">自然语言模型
              <select value={effectiveModelKey} disabled={!catalog} onChange={(event) => {
                setModel(event.target.value); setSpecIndex('');
              }}>
                {!catalog && <option value={effectiveModelKey}>正在加载模型目录…</option>}
                {(Object.keys(FAMILY_NAMES) as ReverseCatalog['models'][number]['family'][]).map((family) => {
                  const items = captionModels.filter((item) => item.family === family);
                  return items.length ? <optgroup key={family} label={FAMILY_NAMES[family]}>
                    {items.map((item) => <option key={item.model_key} value={item.model_key}>{item.label}</option>)}
                  </optgroup> : null;
                })}
              </select>
            </label>
            <label className="field">自然语言风格
              <select value={currentStyle} disabled={!model} onChange={(event) => setStyle(event.target.value as ReverseStyle)}>
                {(availableStyles || []).map((item) => <option key={item} value={item}>{REVERSE_STYLE_LABELS[item]}</option>)}
              </select>
            </label>
          </div>
          <label className="field">标签模型（Danbooru 标签）
            <select value={currentTagModelKey} disabled={!catalog} onChange={(event) => {
              setTagModelKey(event.target.value); setSpecIndex('');
            }}>
              {!catalog && <option value={tagModelKey}>正在加载模型目录…</option>}
              {(Object.keys(FAMILY_NAMES) as ReverseCatalog['models'][number]['family'][]).map((family) => {
                const items = tagModels.filter((item) => item.family === family);
                return items.length ? <optgroup key={family} label={FAMILY_NAMES[family]}>
                  {items.map((item) => <option key={item.model_key} value={item.model_key}>{item.label}</option>)}
                </optgroup> : null;
              })}
            </select>
          </label>
        </>}

        {usesWd14 && <details className="foldable">
          <summary>WD14 标签阈值与自动过滤{(generalMcut || characterMcut) ? ' · MCut 自适应' : ''}</summary>
          <div className={`foldContent ${styles.stack}`}>
            <div className={styles.reverseGrid}>
              <label className="field">通用阈值{generalMcut ? '（MCut 自动）' : ''}
                <input
                  type="number"
                  min="0"
                  max="1"
                  step="0.01"
                  value={general}
                  disabled={generalMcut}
                  onChange={(e) => setGeneral(e.target.value)}
                />
              </label>
              <label className="field">角色阈值{characterMcut ? '（MCut 自动）' : ''}
                <input
                  type="number"
                  min="0"
                  max="1"
                  step="0.01"
                  value={character}
                  disabled={characterMcut}
                  onChange={(e) => setCharacter(e.target.value)}
                />
              </label>
              <label className={styles.checkRow}>
                <input type="checkbox" checked={generalMcut} onChange={(e) => setGeneralMcut(e.target.checked)} />
                通用标签 MCut 自适应阈值
              </label>
              <label className={styles.checkRow}>
                <input type="checkbox" checked={characterMcut} onChange={(e) => setCharacterMcut(e.target.checked)} />
                角色标签 MCut 自适应阈值
              </label>
              <label className={styles.checkRow}><input type="checkbox" checked={rating} onChange={(e) => setRating(e.target.checked)} />保留评分标签</label>
              <label className={styles.checkRow}><input type="checkbox" checked={replaceUnderscores} onChange={(e) => setReplaceUnderscores(e.target.checked)} />下划线换为空格</label>
            </div>
            {(generalMcut || characterMcut) && (
              <p className="muted small">MCut 会按预测概率的最大落差自动计算截断阈值（角色 MCut 保底 0.15），出结果后仍可零算力随时开关或改回手动滑块。</p>
            )}
            <div className={styles.stack}>
              <div className={styles.reverseBlacklistHeader}>
                <span className="small">自动过滤标签（结果页可零算力随时开关）</span>
                <button type="button" className="button ghost small" onClick={resetBlockedTags}>
                  <RotateCcw size={12} aria-hidden />恢复默认
                </button>
              </div>
              <textarea
                aria-label="自动过滤标签"
                rows={2}
                value={blockedTagsText}
                onChange={(e) => {
                  setBlockedTagsText(e.target.value);
                  writeStoredBlockedTags(e.target.value);
                }}
              />
            </div>
          </div>
        </details>}

        {usesVlm && <label className="field">{effectiveTagModelKey ? '附加指令（选填，仅作用于自然语言描述）' : '附加指令（选填）'}
          <textarea maxLength={500} rows={2} value={extra} onChange={(e) => setExtra(e.target.value)} />
        </label>}

        {canUseHfSpace && (
          <div className={styles.segmented} role="tablist" aria-label="WD14 执行方式">
            <button
              type="button"
              role="tab"
              aria-selected={!isHfSpace}
              data-active={!isHfSpace}
              onClick={() => {
                if (isHfSpace) {
                  setProvider(realEnabled ? 'colab' : 'mock');
                  setSpecIndex('');
                }
              }}
            >
              {realEnabled ? '自部署（Colab）' : '离线模拟'}
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={isHfSpace}
              data-active={isHfSpace}
              onClick={() => {
                setProvider('hf_space');
                setSpecIndex('');
              }}
            >
              云端免费（HF Space · 免开 CPU）
            </button>
          </div>
        )}

        {isHfSpace ? (
          <div className={styles.reverseNotice}>
            <span className="small">
              当前 Space：<code>{catalog?.hf_space?.effective_space_url || 'https://huggingface.co/spaces/SmilingWolf/wd-tagger'}</code>
              {catalog?.hf_space?.hf_token_configured ? '（已配置 HF Token）' : ''}
            </span>
            <span className="muted small">
              无需启动 Colab 实例（0 CU）。图片将发送至外部 Hugging Face Space 推理，请勿上传私密或敏感图片；可在「设置 → 通知与外部服务」中自定义 Space 地址或 HF Token。
            </span>
          </div>
        ) : (
        <details className="foldable">
          <summary>
            算力与保留 · {provider === 'mock' ? '离线模拟' : `Colab · ${selectedAccountLabel}`}{chosenSpec ? ` · ${specName(chosenSpec.key)}${provider === 'colab' && chosenSpec.hourly_rate != null ? `（${chosenSpec.hourly_rate.toFixed(2)} CU/h）` : ''}` : ''} · {idle} 分钟
          </summary>
          <div className={`foldContent ${styles.reverseGrid}`}>
            <label className="field">运行方式
              <select value={provider} onChange={(e) => { setProvider(e.target.value as ReverseProvider); setSpecIndex(''); }}>
                {canUseHfSpace && <option value="hf_space">云端免费（HF Space · 免开 CPU）</option>}
                {realEnabled && <option value="colab">Colab</option>}
                <option value="mock">离线模拟</option>
              </select>
            </label>
            <label className="field">新建规格
              <select value={chosenSpec ? JSON.stringify(chosenSpec.key) : ''} onChange={(e) => setSpecIndex(e.target.value)}>
                {!specs.length && <option value="">暂无可用规格</option>}
                {specs.map((item) => (
                  <option key={JSON.stringify(item.key)} value={JSON.stringify(item.key)}>
                    {specName(item.key)}{provider === 'colab' ? ` · ${formatHourlyRateOption(item.hourly_rate, item)}` : ''}
                  </option>
                ))}
              </select>
            </label>
            {provider === 'colab' && <label className="field">新建实例账号
              <select
                value={effectiveAccount ? effectiveAccount : encodeAccountSelectValue(null, accountStrategy, DEFAULT_GPU_ACCOUNT_STRATEGY)}
                onChange={(e) => {
                  const decoded = decodeAccountSelectValue(e.target.value, accountStrategy);
                  setAccount(decoded.accountId || '');
                  if (!decoded.accountId) setAccountStrategy(decoded.strategy);
                  setSpecIndex('');
                }}
              >
                <AccountSelectOptions
                  accounts={selectableAccounts.map((item) => ({ ...item, keyId: item.account_id }))}
                  eligibleCount={selectableAccounts.length}
                  selectedAccountId={effectiveAccount || null}
                  selectedStrategy={accountStrategy}
                  defaultStrategy={DEFAULT_GPU_ACCOUNT_STRATEGY}
                  balances={balances}
                  invalidAccountLabel={
                    effectiveAccount && !selectableAccounts.some((item) => item.account_id === effectiveAccount)
                      ? `${accounts.find((item) => item.account_id === effectiveAccount)?.alias || effectiveAccount}（不可用）`
                      : null
                  }
                  forceShowAutoOption={!effectiveAccount && selectableAccounts.length === 0}
                />
              </select>
              {!effectiveAccount && showAutoStrategies && (
                <small className="muted">{ACCOUNT_STRATEGY_OPTIONS.find((item) => item.value === accountStrategy)?.shortHint}</small>
              )}
            </label>}
            <label className="field">保留模式
              <select value={lifecycle} onChange={(e) => setLifecycle(e.target.value as ReverseSelection['lifecycle'])}>
                <option value="save">用完即释放</option><option value="smart">智能保留</option><option value="retain">保留机器</option>
              </select>
            </label>
            <label className="field">空闲保留（分钟）<input type="number" min="1" step="1" value={idle} onChange={(e) => setIdle(e.target.value)} /></label>
            <label className="field">最长运行（分钟）<input type="number" min="1" step="1" value={limit} onChange={(e) => setLimit(e.target.value)} /></label>
          </div>
          <p className="muted small">保留设置只作用于创作域实例。借用原生实例沿用原保留时间。</p>
        </details>
        )}
        {catalog?.spec_error && <p className="muted small">{catalog.spec_error}</p>}
        <button className="button" type="button" disabled={!stage || !model || Boolean(busy)} onClick={() => void loadPreview()}>
          {busy === 'preview' ? '正在检查可用实例…' : '开始反推'}
        </button>
        </>
        )}
      </>}

      {preview && !job && <section className={styles.stack} aria-label="确认反推算力">
        <h3>确认反推算力</h3>
        <div className={styles.reverseTargets} role="radiogroup" aria-label="选择反推实例">
          {targets.map((option) => <label className={styles.reverseTarget} key={targetKey(option)} data-disabled={!option.selectable}>
            <input type="radio" name="reverse-target" checked={selected === targetKey(option)}
              disabled={!option.selectable || Boolean(busy)} onChange={() => { setSelected(targetKey(option)); setShortening(false); }} />
            <span>
              <strong>
                {option.target_mode === 'hf_space'
                  ? '云端免费（HF Space） · 0 CU 免开机'
                  : `${option.target_mode === 'create_new' ? '新建所选规格' : (option.instance_label || '复用实例')} · ${specName(option.effective_spec) || '未选规格'}`}
              </strong>
              <span className="muted small">{option.target_mode === 'hf_space' ? [
                option.is_custom_space ? '自定义 Space' : '官方默认 Space',
                option.space_url,
                option.hf_token_configured ? '已配置 HF Token' : '',
                '0.00 CU',
              ].filter(Boolean).join(' · ') : [
                option.instance_pool === 'native' ? '原生域' : '创作域',
                option.spec_relation && RELATIONS[option.spec_relation], option.cached_model_hit && '模型已缓存',
                option.hourly_rate != null && `${option.hourly_rate.toFixed(2)} CU/小时${formatRateOptionSuffix(option) ? `（${formatRateOptionSuffix(option)}）` : ''}`,
                option.idle_deadline_at && `保留至 ${new Date(option.idle_deadline_at * 1000).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })}`,
                option.target_mode === 'create_new' && `${lifecycle === 'save' ? '任务后释放' : `空闲保留 ${idle} 分钟`} · 最长运行 ${limit} 分钟`,
              ].filter(Boolean).join(' · ')}</span>
              {(option.reason || option.warning) && <span className="small">{option.reason || option.warning}</span>}
            </span>
          </label>)}
        </div>
        {target?.will_shorten_lifetime && <div className={styles.reverseNotice}>
          <span>{target.shortening_reasons?.join('。')}</span>
          <label className={styles.checkRow}><input type="checkbox" checked={shortening} onChange={(e) => setShortening(e.target.checked)} />确认缩短保留时间</label>
        </div>}
        {target?.instance_pool === 'native' && <p className={styles.reverseNotice}>借用期间原生界面暂停写入，反推结束后恢复。实例仍属于原生域，模型缓存与原保留时间会保留。</p>}
        <div className={styles.reverseActions}>
          <button type="button" className="button secondary" disabled={Boolean(busy)} onClick={() => { setPreview(null); setError(''); }}>返回设置</button>
          <button type="button" className="button" disabled={!target?.selectable || Boolean(busy) || Boolean(target?.will_shorten_lifetime && !shortening)}
            onClick={() => void submit()}>{busy === 'submit' ? '正在提交…' : '确认提交'}</button>
        </div>
      </section>}

      {job && !hasResult && <>
        <p role="status" className="small">
          {reverseRetryActive && reverseRetry
            ? formatAllocationRetryHeadline(reverseRetry, reverseRetryClockSec)
            : (
              <>
                {jobStateLabel(job.state)}
                {job.stage_detail ? ` · ${job.stage_detail}` : job.stage ? ` · ${jobStageLabel(job.stage)}` : ''}
              </>
            )}
        </p>
        {reverseRetryActive && reverseRetry && (
          <div className={styles.reverseNotice} role="status" aria-label="反推自动排队抢卡状态">
            <span>
              已尝试 {reverseRetry.attempt ?? 1} 次（重试 {reverseRetry.retries_used ?? 0}/{reverseRetry.max_retries ?? 20}）
              {reverseRetry.candidate_specs && reverseRetry.candidate_specs.length > 0 && (
                <> · 候选显卡：{reverseRetry.candidate_specs.map((item) => formatRetrySpec(item)).join(' → ')}</>
              )}
              {reverseRetry.last_error_message ? ` · 上次：${reverseRetry.last_error_message}` : ''}
            </span>
            {reverseRetry.excluded_accounts && Object.keys(reverseRetry.excluded_accounts).length > 0 && (
              <span className="muted small">
                已移出异常账号：{Object.values(reverseRetry.excluded_accounts).map((item) => `${item.alias || '账号'}（${item.code || '异常'}）`).join('、')}
              </span>
            )}
          </div>
        )}
        {reverseRetry && !reverseRetryActive && ['exhausted', 'aborted'].includes(reverseRetry.phase || '') && (
          <div className={styles.reverseNotice} role="alert">
            <strong>{reverseRetry.phase === 'exhausted' ? '自动排队抢卡已达重试上限' : '自动排队抢卡已停止'}</strong>
            {reverseRetry.stop_reason && <span className="muted small">{reverseRetry.stop_reason}</span>}
          </div>
        )}
        <StageTimelineBar
          title="反推进度"
          items={timeline}
          fallbackTotalSeconds={job.execution_seconds}
          activeDetail={job.stage_detail}
          activeProgress={job.stage_progress}
        />
        {active && <div className={styles.reverseActions}>
          <button className="button secondary" type="button" disabled={Boolean(busy) || job.cancel_requested === true} onClick={() => void cancel()}>
            {job.cancel_requested ? '正在取消…' : reverseRetryActive ? '停止排队' : '取消反推'}
          </button>
          <span className="muted small">关闭弹窗后可在任务页查看进度。</span>
        </div>}
        {job.error_message && <p role="alert" className="status error">{job.error_message}</p>}
        {!active && job.state === 'failed' && job.provider === 'hf_space' && (
          <div className={styles.reverseActions}>
            <button
              type="button"
              className="button secondary small"
              onClick={() => {
                setJob(null);
                setPreview(null);
                setStage(null);
                stageRef.current = null;
                bound.current = false;
                setError('');
                setProvider(realEnabled ? 'colab' : 'mock');
                setNotice('已切换为自部署模式，请重新选择图片后提交。');
              }}
            >
              改用 {realEnabled ? 'Colab' : '本地模拟'} 重试
            </button>
          </div>
        )}
        {!active && job.state === 'failed' && job.provider === 'llm_api' && (
          <div className={styles.reverseActions}>
            <button
              type="button"
              className="button secondary small"
              onClick={() => {
                setJob(null);
                setPreview(null);
                setStage(null);
                stageRef.current = null;
                bound.current = false;
                setError('');
                setNotice('已返回反推设置，可更换视觉渠道/预设或重新选择图片后重试。');
              }}
            >
              返回设置重试
            </button>
          </div>
        )}
      </>}

      {hasResult && (
        <div className={styles.stack}>
          {job && (
            <>
              <div className={styles.reverseResultStatusBar} role="status">
                <span>
                  {jobStateLabel(job.state)}
                  {job.reverse_request ? ` · ${formatReverseModelLabel(job.reverse_request)}` : ''}
                  {` · ${summaryDurationText}`}
                </span>
              </div>
              {timeline.length > 0 && (
                <details className="foldable">
                  <summary>阶段耗时明细（{summaryDurationText}）</summary>
                  <div className="foldContent">
                    <StageTimelineBar
                      title="反推进度"
                      items={timeline}
                      fallbackTotalSeconds={job.execution_seconds}
                    />
                  </div>
                </details>
              )}
              {job.error_message && <p role="alert" className="status error">{job.error_message}</p>}
            </>
          )}

          <div className={styles.reverseWideLayout}>
            <aside className={styles.reverseWideSidebar} aria-label="原图与参数调节">
              {thumbSrc && (
                <div className={styles.reverseWideThumbCard}>
                  <img
                    className={styles.reverseWideThumb}
                    src={thumbSrc}
                    alt="反推原图缩略图"
                    onError={() => setThumbError(true)}
                  />
                  {dimensions && (
                    <span className="muted small">{dimensions.orig_width} × {dimensions.orig_height}</span>
                  )}
                </div>
              )}

              <dl className={styles.kv}>
                {freeResult ? (
                  <>
                    <dt>来源</dt><dd>PNG 内嵌元数据（0 算力直读）</dd>
                  </>
                ) : job?.reverse_request ? (
                  <>
                    <dt>模型</dt><dd>{formatReverseModelLabel(job.reverse_request)}</dd>
                    <dt>风格</dt><dd>{formatReverseStyleLabel(job.reverse_request)}</dd>
                    {(job.provider === 'hf_space' || job.reverse_request.target_mode === 'hf_space') && (
                      <>
                        <dt>运行方式</dt>
                        <dd>HF Space 云端（0 CU{job.reverse_request.hf_space_custom ? ' · 自定义' : ''}）</dd>
                      </>
                    )}
                    {(job.provider === 'llm_api' || job.reverse_request.target_mode === 'llm_api') && (
                      <>
                        <dt>运行方式</dt>
                        <dd>
                          LLM 视觉 API（0 CU）
                          {reverseResult?.llm_provider_name || job.reverse_request.llm_provider_name
                            ? ` · ${reverseResult?.llm_provider_name || job.reverse_request.llm_provider_name}`
                            : ''}
                          {reverseResult?.llm_model || job.reverse_request.llm_model
                            ? ` (${reverseResult?.llm_model || job.reverse_request.llm_model})`
                            : ''}
                        </dd>
                        {reverseResult?.usage?.total_tokens != null && (
                          <>
                            <dt>Token 用量</dt>
                            <dd>
                              {reverseResult.usage.total_tokens}
                              {reverseResult.usage.prompt_tokens != null
                                ? `（输入 ${reverseResult.usage.prompt_tokens} / 输出 ${reverseResult.usage.completion_tokens ?? 0}）`
                                : ''}
                            </dd>
                          </>
                        )}
                      </>
                    )}
                    {reverseResult?.inference_seconds != null && (
                      <>
                        <dt>推理耗时</dt><dd>{formatDuration(reverseResult.inference_seconds)}</dd>
                      </>
                    )}
                  </>
                ) : null}
                {dimensions && !thumbSrc && (
                  <>
                    <dt>分辨率</dt><dd>{dimensions.orig_width} × {dimensions.orig_height}</dd>
                  </>
                )}
              </dl>

              {reverseResult?.thinking && (
                <details className="foldable">
                  <summary>思考过程（{reverseResult.thinking.length} 字）</summary>
                  <div className="foldContent">
                    <pre style={{ margin: 0, whiteSpace: 'pre-wrap', wordBreak: 'break-word', fontSize: 12, maxHeight: 220, overflowY: 'auto' }}>
                      {reverseResult.thinking}
                    </pre>
                  </div>
                </details>
              )}

              {hasWd14Tags && (
                <details className={`foldable ${styles.reverseControlSection}`} open={controlsOpen}>
                  <summary>
                    <span style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}>
                      <SlidersHorizontal size={13} aria-hidden />
                      实时微调（0 算力）
                    </span>
                  </summary>
                  <div className={`foldContent ${styles.stack}`}>
                    {historyBlacklistDiffCount > 0 && !filterApplied && (
                      <div className={styles.reverseNotice}>
                        <span className="small">本地黑名单可过滤此历史结果中的 {historyBlacklistDiffCount} 个标签。</span>
                        <button
                          type="button"
                          className="button secondary small"
                          onClick={() => {
                            setBlacklistEnabled(true);
                            syncFilteredText({ ...currentFilterOptions, blacklistEnabled: true }, true);
                          }}
                        >
                          应用当前过滤规则
                        </button>
                      </div>
                    )}

                    <label className={styles.reverseSliderField}>
                      <span className={styles.reverseSliderHead}>
                        <span>通用阈值{generalMcut ? '（MCut）' : ''}</span>
                        <strong>
                          {(generalMcut && evaluated
                            ? evaluated.effectiveGeneralThreshold
                            : clampThreshold(safeGeneral, bounds.generalFloor)).toFixed(2)}
                        </strong>
                      </span>
                      <input
                        type="range"
                        aria-label="实时通用阈值"
                        min={bounds.generalFloor}
                        max={1}
                        step={0.01}
                        disabled={generalMcut}
                        value={clampThreshold(
                          generalMcut && evaluated ? evaluated.effectiveGeneralThreshold : safeGeneral,
                          bounds.generalFloor,
                        )}
                        onChange={(e) => updateGeneralThreshold(e.target.value)}
                      />
                    </label>
                    <label className={styles.checkRow}>
                      <input
                        type="checkbox"
                        checked={generalMcut}
                        onChange={(e) => updateGeneralMcut(e.target.checked)}
                      />
                      通用标签 MCut 自适应
                    </label>

                    <label className={styles.reverseSliderField}>
                      <span className={styles.reverseSliderHead}>
                        <span>角色阈值{characterMcut ? '（MCut）' : ''}</span>
                        <strong>
                          {(characterMcut && evaluated
                            ? evaluated.effectiveCharacterThreshold
                            : clampThreshold(safeCharacter, bounds.characterFloor)).toFixed(2)}
                        </strong>
                      </span>
                      <input
                        type="range"
                        aria-label="实时角色阈值"
                        min={bounds.characterFloor}
                        max={1}
                        step={0.01}
                        disabled={characterMcut}
                        value={clampThreshold(
                          characterMcut && evaluated ? evaluated.effectiveCharacterThreshold : safeCharacter,
                          bounds.characterFloor,
                        )}
                        onChange={(e) => updateCharacterThreshold(e.target.value)}
                      />
                    </label>
                    <label className={styles.checkRow}>
                      <input
                        type="checkbox"
                        checked={characterMcut}
                        onChange={(e) => updateCharacterMcut(e.target.checked)}
                      />
                      角色标签 MCut 自适应
                    </label>

                    <label className={styles.checkRow}>
                      <input
                        type="checkbox"
                        checked={rating}
                        onChange={(e) => updateKeepRating(e.target.checked)}
                      />
                      保留评分标签
                    </label>
                    <label className={styles.checkRow}>
                      <input
                        type="checkbox"
                        checked={replaceUnderscores}
                        onChange={(e) => updateReplaceUnderscores(e.target.checked)}
                      />
                      下划线换为空格
                    </label>
                    <label className={styles.checkRow}>
                      <input
                        type="checkbox"
                        checked={showZh}
                        onChange={(e) => setShowZh(e.target.checked)}
                      />
                      显示中文释义
                    </label>

                    <div className={styles.stack}>
                      <div className={styles.reverseBlacklistHeader}>
                        <span className="small">自动过滤标签</span>
                        {evaluated && evaluated.autoFilteredCount > 0 && blacklistEnabled && (
                          <span className="pill">已自动过滤 {evaluated.autoFilteredCount} 个</span>
                        )}
                      </div>
                      <div className={styles.reverseActions}>
                        <label className={styles.checkRow}>
                          <input
                            type="checkbox"
                            checked={blacklistEnabled}
                            onChange={(e) => toggleBlacklistEnabled(e.target.checked)}
                          />
                          {blacklistEnabled ? '启用过滤' : '已暂停本次过滤'}
                        </label>
                        <button type="button" className="button ghost small" onClick={resetBlockedTags}>
                          <RotateCcw size={12} aria-hidden />恢复默认
                        </button>
                      </div>
                      <textarea
                        aria-label="结果页自动过滤标签"
                        rows={3}
                        value={blockedTagsText}
                        onChange={(e) => updateBlockedTags(e.target.value)}
                      />
                    </div>
                  </div>
                </details>
              )}
            </aside>

            <div className={styles.reverseWideMain}>
              {isDual ? (
                <>
                  <section className={styles.reverseResultBlock} aria-label="自然语言反推结果">
                    <label className="field">自然语言
                      <textarea rows={5} value={captionResult} onChange={(e) => setCaptionResult(e.target.value)} />
                    </label>
                    <div className={styles.reverseActions}>
                      <button type="button" className="button secondary small" disabled={!captionResult.trim()}
                        onClick={() => fillText(captionResult, 'replace', '已填入自然语言')}>替换主提示词</button>
                      {!promptIsJson && <button type="button" className="button secondary small" disabled={!captionResult.trim()}
                        onClick={() => fillText(captionResult, 'append', '已追加自然语言')}>追加到末尾</button>}
                      <button type="button" className="button secondary small" disabled={!captionResult.trim()}
                        onClick={() => void copyText(captionResult, '已复制自然语言')}><Clipboard size={15} />复制</button>
                    </div>
                  </section>

                  <section className={styles.reverseResultBlock} aria-label="Danbooru 标签反推结果">
                    {filterDiffersFromDirtyText && (
                      <div className={styles.reverseDirtyBanner} role="status">
                        <span className="small">筛选条件已变化，当前保留你的手动修改</span>
                        <button type="button" className="button secondary small" onClick={applyFilteredToTextarea}>
                          用新筛选结果更新文本框
                        </button>
                      </div>
                    )}
                    <label className="field">Danbooru 标签
                      <textarea
                        rows={4}
                        value={tagsResult}
                        onChange={(e) => {
                          setTagsResult(e.target.value);
                          setTextDirty(true);
                        }}
                      />
                    </label>
                    {!tagsResult.trim() && (
                      <p className="muted small" role="status">
                        当前阈值或过滤规则下无匹配标签，请调低阈值或放宽过滤词。
                      </p>
                    )}
                    <div className={styles.reverseActions}>
                      <button type="button" className="button secondary small" disabled={!tagsResult.trim()}
                        onClick={() => fillText(tagsResult, 'replace', '已填入 Danbooru 标签')}>替换主提示词</button>
                      {!promptIsJson && <button type="button" className="button secondary small" disabled={!tagsResult.trim()}
                        onClick={() => fillText(tagsResult, 'append', '已追加 Danbooru 标签')}>追加到末尾</button>}
                      <button type="button" className="button secondary small" disabled={!tagsResult.trim()}
                        onClick={() => void copyText(tagsResult, '已复制 Danbooru 标签')}><Clipboard size={15} />复制</button>
                    </div>
                  </section>

                  <div className={styles.reverseActions}>
                    <button type="button" className="button" disabled={!combinedResult.trim()}
                      onClick={() => fillText(combinedResult, 'replace', '已合并填入主提示词')}>合并填入</button>
                    {!promptIsJson && <button type="button" className="button secondary" disabled={!combinedResult.trim()}
                      onClick={() => fillText(combinedResult, 'append', '已合并追加到末尾')}>合并追加到末尾</button>}
                    <button type="button" className="button secondary" disabled={!combinedResult.trim()}
                      onClick={() => void copyText(combinedResult, '已复制合并提示词')}><Clipboard size={15} />合并复制</button>
                    {onRatio && dimensions && <button type="button" className="button secondary"
                      onClick={() => { onRatio(dimensions.orig_width, dimensions.orig_height); setNotice('已调整画幅'); }}>按此图比例调整画幅</button>}
                  </div>
                </>
              ) : (
                <section className={styles.reverseResultBlock} aria-label="反推提示词结果">
                  {mismatch && <div className={styles.reverseNotice}>
                    <strong>当前已切换工作流，JSON 结构可能不匹配</strong>
                    <label className={styles.checkRow}><input type="checkbox" checked={mismatchAccepted}
                      onChange={(e) => setMismatchAccepted(e.target.checked)} />确认填入当前工作流</label>
                  </div>}
                  {!jsonValid && <p role="alert" className="status error">请先修正结果中的 JSON 再回填。</p>}
                  {filterDiffersFromDirtyText && (
                    <div className={styles.reverseDirtyBanner} role="status">
                      <span className="small">筛选条件已变化，当前保留你的手动修改</span>
                      <button type="button" className="button secondary small" onClick={applyFilteredToTextarea}>
                        用新筛选结果更新文本框
                      </button>
                    </div>
                  )}
                  <label className="field">反推结果
                    <textarea
                      rows={hasWd14Structured ? 5 : 8}
                      value={result}
                      onChange={(e) => {
                        setResult(e.target.value);
                        if (hasWd14Tags) setTextDirty(true);
                      }}
                    />
                  </label>
                  {hasWd14Tags && !result.trim() && (
                    <p className="muted small" role="status">
                      当前阈值或过滤规则下无匹配标签，请调低阈值或放宽过滤词。
                    </p>
                  )}
                  {isJson && jsonValid && prettyJson && (
                    <JsonCodeBlock pretty={prettyJson} compact={result.trim()} summary="展开格式化 JSON 预览" />
                  )}
                  {isVlmTagList && vlmTagChips.length > 0 && (
                    <div className={styles.reverseTagChips} aria-label="点击可快速移除标签">
                      {vlmTagChips.map((chip, idx) => (
                        <button
                          key={`${chip}-${idx}`}
                          type="button"
                          className={styles.reverseTagChip}
                          title="点击移除此标签"
                          onClick={() => {
                            const next = vlmTagChips.filter((_, i) => i !== idx).join(', ');
                            setResult(next);
                          }}
                        >
                          <span>{chip}</span>
                          <X size={11} aria-hidden />
                        </button>
                      ))}
                    </div>
                  )}
                  <div className={styles.reverseActions}>
                    <button type="button" className="button" disabled={!result.trim() || !jsonValid || (mismatch && !mismatchAccepted)}
                      onClick={() => fillText(result, 'replace')}>替换主提示词</button>
                    {(isJson ? promptIsJson : !promptIsJson) && <button type="button" className="button secondary"
                      disabled={!result.trim() || !jsonValid || (mismatch && !mismatchAccepted)}
                      onClick={() => fillText(result, isJson ? 'merge' : 'append')}>{isJson ? '合并到当前 JSON' : '追加到末尾'}</button>}
                    <button type="button" className="button secondary" disabled={!result.trim()} onClick={() => void copyText(result)}><Clipboard size={15} />复制</button>
                    {onRatio && dimensions && <button type="button" className="button secondary"
                      onClick={() => { onRatio(dimensions.orig_width, dimensions.orig_height); setNotice('已调整画幅'); }}>按此图比例调整画幅</button>}
                    {freeResult && <button type="button" className="button secondary" onClick={() => { setFreeResult(false); setNotice(''); }}>返回图片设置</button>}
                  </div>
                </section>
              )}

              {hasWd14Structured && reverseResult && (
                <ReverseTagBreakdown
                  result={reverseResult}
                  mode="interactive"
                  showZh={showZh}
                  filterOptions={currentFilterOptions}
                  characterTags={evaluated?.characterTags}
                  generalTags={evaluated?.generalTags}
                  selectedCount={evaluated?.selectedCount}
                  onToggleTag={toggleTag}
                />
              )}
            </div>
          </div>
        </div>
      )}
    </dialog>
  );
}
