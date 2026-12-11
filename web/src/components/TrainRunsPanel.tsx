import { Suspense, lazy, useCallback, useEffect, useMemo, useState } from 'react';
import {
  Activity,
  AlertTriangle,
  ArrowLeft,
  CheckCircle2,
  Cpu,
  Flame,
  HardDrive,
  Layers,
  Loader2,
  MemoryStick,
  Play,
  Plus,
  RefreshCw,
  RotateCcw,
  SlidersHorizontal,
  Sparkles,
  Square,
  Terminal,
  Trash2,
  Zap,
} from 'lucide-react';
import { apiMessage, type CuAccount, type NativeOutputAsset } from '../lib/gpu-api';
import {
  bindTrainBaseModelPreset,
  cleanupTrainRunArtifacts,
  getTrainRecipes,
  getTrainRunDetail,
  listTrainDatasets,
  listTrainRuns,
  previewTrainRun,
  promoteTrainCheckpoint,
  resumeTrainRun,
  stopTrainRun,
  submitTrainRun,
  trainSampleThumbUrl,
  type FizgigMountedLoraRef,
  type TrainArchCapabilities,
  type TrainCheckpointRecord,
  type TrainDataset,
  type TrainLossPoint,
  type TrainRecipeItem,
  type TrainRecipesResponse,
  type TrainRunDetail,
  type TrainRunPreviewResponse,
  type TrainRunRecord,
  type TrainingSlotStatus,
} from '../lib/train-api';
import {
  ACTIVE_RUN_STATES,
  buildTrainStageTimeline,
  checkpointOriginLabel,
  computeLossChartGeometry,
  defaultGpuForArch,
  extractSpecAccelerator,
  formatBytesCompact,
  groupCheckpointsForMatrix,
  minVramForArch,
  resolveArchCapabilities,
  TRAIN_GPU_SPECS,
  trainRunStateLabel,
} from '../lib/train-studio-helpers';
import {
  DEFAULT_GPU_ACCOUNT_STRATEGY,
  decodeAccountSelectValue,
  encodeAccountSelectValue,
  type AccountSelectionStrategy,
} from '../lib/account-selection';
import { isAccountSelectable } from '../lib/instance-display';
import { formatDateTime } from '../lib/ui-helpers';
import { formatGiB, ratioTone } from '../lib/native-resource-metrics';
import { useSmartPoll } from '../lib/smart-poll';
import type { GpuAccount } from './AccountDirectory';
import { AccountSelectOptions, type AccountSelectOptionItem } from './AccountSelectOptions';
import { ConfirmDialog } from './Feedback';
import { StageTimelineBar } from './StageTimelineBar';
import { Card, InfoTip } from './ui';
import styles from './TrainStudio.module.css';

const GalleryViewer = lazy(() => import('./GalleryViewer').then((m) => ({ default: m.GalleryViewer })));

export interface TrainRunsPanelProps {
  accounts: GpuAccount[];
  balances?: CuAccount[];
  slot: TrainingSlotStatus | null;
  selectedRunId: string;
  onSelectRunId: (runId: string) => void;
  onRefreshSlot: () => void;
  onOpenFizgig: (loraToMount?: FizgigMountedLoraRef) => void;
  onOpenInstanceCenter?: () => void;
  onTryLoraInCreate?: (modelName: string) => void;
  onToast?: (message: string, tone?: 'info' | 'success' | 'warning' | 'error') => void;
}

function TrainLossChart({ history }: { history: TrainLossPoint[] }) {
  const [hoverIdx, setHoverIdx] = useState<number | null>(null);
  const geom = useMemo(() => computeLossChartGeometry(history), [history]);

  if (!geom) {
    return (
      <div className={styles.emptyInline}>
        暂无 Loss 采样点（进入训练循环后每若干步自动更新）
      </div>
    );
  }

  const activePt = hoverIdx != null && geom.points[hoverIdx]
    ? geom.points[hoverIdx]
    : geom.points[geom.points.length - 1];

  return (
    <div className={styles.lossChartWrap}>
      <div className={styles.lossChartMeta}>
        <span className="small">
          Step <strong>{activePt.step}</strong> · Loss <strong>{activePt.loss.toFixed(4)}</strong>
        </span>
        <span className="muted small">
          Min {geom.minLoss.toFixed(4)} / Max {geom.maxLoss.toFixed(4)} · 共 {geom.points.length} 点
        </span>
      </div>
      <svg
        className={styles.lossSvg}
        viewBox={`0 0 ${geom.width} ${geom.height}`}
        role="img"
        aria-label={`训练 Loss 曲线，最新 Step ${geom.maxStep}，Loss ${geom.latestLoss.toFixed(4)}`}
      >
        <line x1={44} y1={14} x2={44} y2={geom.height - 24} stroke="var(--line)" strokeWidth={1} />
        <line x1={44} y1={geom.height - 24} x2={geom.width - 14} y2={geom.height - 24} stroke="var(--line)" strokeWidth={1} />
        <text x={40} y={18} textAnchor="end" fontSize="10" fill="var(--muted)">{geom.maxLoss.toFixed(3)}</text>
        <text x={40} y={geom.height - 24} textAnchor="end" fontSize="10" fill="var(--muted)">{geom.minLoss.toFixed(3)}</text>
        <text x={44} y={geom.height - 8} textAnchor="start" fontSize="10" fill="var(--muted)">Step {geom.minStep}</text>
        <text x={geom.width - 14} y={geom.height - 8} textAnchor="end" fontSize="10" fill="var(--muted)">Step {geom.maxStep}</text>

        {geom.areaPath && (
          <path d={geom.areaPath} fill="var(--workspace-accent-soft, rgba(16,185,129,0.12))" />
        )}
        {geom.points.length >= 2 && (
          <polyline
            fill="none"
            stroke="var(--workspace-accent, var(--text))"
            strokeWidth={1.8}
            strokeLinejoin="round"
            strokeLinecap="round"
            points={geom.polyline}
          />
        )}
        {geom.points.map((pt, idx) => (
          <circle
            key={`${pt.step}-${idx}`}
            cx={pt.x}
            cy={pt.y}
            r={hoverIdx === idx ? 4 : (geom.points.length <= 40 ? 2.2 : 1.5)}
            fill={hoverIdx === idx ? 'var(--primary)' : 'var(--workspace-accent, var(--text))'}
            style={{ cursor: 'pointer' }}
            onMouseEnter={() => setHoverIdx(idx)}
            onMouseLeave={() => setHoverIdx(null)}
          >
            <title>{`Step ${pt.step}: Loss ${pt.loss.toFixed(5)}`}</title>
          </circle>
        ))}
      </svg>
    </div>
  );
}

interface LightboxSampleItem {
  id: string;
  label: string;
  url: string;
  checkpointId: string;
  promptIndex: number;
  promptText: string;
  epoch: number | null;
}

export function TrainRunsPanel({
  accounts,
  balances,
  slot,
  selectedRunId,
  onSelectRunId,
  onRefreshSlot,
  onOpenFizgig,
  onOpenInstanceCenter,
  onTryLoraInCreate,
  onToast,
}: TrainRunsPanelProps) {
  const [runs, setRuns] = useState<TrainRunRecord[]>([]);
  const [loadingRuns, setLoadingRuns] = useState(true);
  const [viewMode, setViewMode] = useState<'list' | 'create' | 'detail'>(() => (selectedRunId ? 'detail' : 'list'));
  const [detail, setDetail] = useState<TrainRunDetail | null>(null);
  const [detailLoading, setDetailLoading] = useState(false);

  // Create form data
  const [datasets, setDatasets] = useState<TrainDataset[]>([]);
  const [recipesData, setRecipesData] = useState<TrainRecipesResponse | null>(null);
  const [recipeId, setRecipeId] = useState<string>('anima-character');
  const [datasetId, setDatasetId] = useState<string>('');
  const [runName, setRunName] = useState<string>('');
  const [triggerWord, setTriggerWord] = useState<string>('');
  const [downloadPriority, setDownloadPriority] = useState<'external_first' | 'drive_first'>('external_first');
  const [selectedAccountId, setSelectedAccountId] = useState<string | null>(null);
  const [accountStrategy, setAccountStrategy] = useState<AccountSelectionStrategy>(DEFAULT_GPU_ACCOUNT_STRATEGY);
  const [selectedAccel, setSelectedAccel] = useState<string>('L4');
  const [maxTrainEpochs, setMaxTrainEpochs] = useState<number>(16);
  const [numRepeats, setNumRepeats] = useState<number>(2);
  const [batchSize, setBatchSize] = useState<number>(1);
  const [sampleEveryN, setSampleEveryN] = useState<number>(4);
  const [samplePromptsText, setSamplePromptsText] = useState<string>('');
  const [sampleSeed, setSampleSeed] = useState<number>(42);
  const [postRetMode, setPostRetMode] = useState<'save' | 'retain'>('save');
  const [postRetMinutes, setPostRetMinutes] = useState<number>(15);
  const [maxCuBudget, setMaxCuBudget] = useState<string>('');
  const [maxRuntimeMinutes, setMaxRuntimeMinutes] = useState<number>(360);

  // Tier 3 advanced params
  const [networkType, setNetworkType] = useState<string>('lora');
  const [networkDim, setNetworkDim] = useState<number>(16);
  const [networkAlpha, setNetworkAlpha] = useState<number>(16);
  const [learningRate, setLearningRate] = useState<number>(5e-5);
  const [optimizer, setOptimizer] = useState<string>('adamw8bit');
  const [lrScheduler, setLrScheduler] = useState<string>('cosine');
  const [resolution, setResolution] = useState<number>(1024);
  const [precisionMode, setPrecisionMode] = useState<string>('auto');
  const [enableDop, setEnableDop] = useState<boolean>(true);
  const [blockSwap, setBlockSwap] = useState<string>('auto');
  const [saveEveryN, setSaveEveryN] = useState<number>(4);
  const [saveState, setSaveState] = useState<boolean>(true);
  const [keepTokens, setKeepTokens] = useState<number>(1);
  const [useSpeedLoraPreview, setUseSpeedLoraPreview] = useState<boolean>(false);
  const [mossLownoiseSchedule, setMossLownoiseSchedule] = useState<string>('11:7:40:8:3');
  const [bindingPresetMode, setBindingPresetMode] = useState<'' | 'remote_only' | 'import_drive'>('');

  const [preview, setPreview] = useState<TrainRunPreviewResponse | null>(null);
  const [previewError, setPreviewError] = useState('');
  const [previewLoading, setPreviewLoading] = useState(false);
  const [submitting, setSubmitting] = useState(false);

  // Detail actions & modals
  const [busyAction, setBusyAction] = useState('');
  const [confirmForceAbort, setConfirmForceAbort] = useState(false);
  const [promoteTarget, setPromoteTarget] = useState<TrainCheckpointRecord | null>(null);
  const [promoteFilename, setPromoteFilename] = useState('');
  const [promoteDisplayName, setPromoteDisplayName] = useState('');
  const [promoteTriggers, setPromoteTriggers] = useState('');
  const [resumeModalOpen, setResumeModalOpen] = useState(false);
  const [resumeTargetEpochs, setResumeTargetEpochs] = useState<number>(24);
  const [resumeAccel, setResumeAccel] = useState<string>('L4');
  const [resumeAccountId, setResumeAccountId] = useState<string | null>(null);
  const [resumeAccountStrategy, setResumeAccountStrategy] = useState<AccountSelectionStrategy>(DEFAULT_GPU_ACCOUNT_STRATEGY);
  const [resumeCuBudget, setResumeCuBudget] = useState<string>('');
  const [resumeRetMode, setResumeRetMode] = useState<'save' | 'retain'>('save');
  const [resumeRetMinutes, setResumeRetMinutes] = useState<number>(15);
  const [cleanCkpts, setCleanCkpts] = useState(false);
  const [cleanState, setCleanState] = useState(false);
  const [cleanupError, setCleanupError] = useState('');
  const [lightboxIdx, setLightboxIdx] = useState<number | null>(null);

  // Sync external selectedRunId prop -> viewMode
  useEffect(() => {
    if (selectedRunId) {
      setViewMode('detail');
    }
  }, [selectedRunId]);

  const loadRuns = useCallback(async (signal?: AbortSignal) => {
    try {
      const list = await listTrainRuns(undefined, 50);
      if (!signal?.aborted) setRuns(list);
    } catch {
      // keep existing list
    } finally {
      if (!signal?.aborted) setLoadingRuns(false);
    }
  }, []);

  const loadRunDetail = useCallback(async (runId: string, signal?: AbortSignal) => {
    if (!runId) return;
    try {
      const data = await getTrainRunDetail(runId);
      if (!signal?.aborted) setDetail(data);
    } catch (cause) {
      if (!signal?.aborted) onToast?.(`读取炼丹详情失败：${apiMessage(cause)}`, 'error');
    } finally {
      if (!signal?.aborted) setDetailLoading(false);
    }
  }, [onToast]);

  const hasActiveRuns = useMemo(
    () => runs.some((r) => ACTIVE_RUN_STATES.has(r.state)) || Boolean(detail && ACTIVE_RUN_STATES.has(detail.state)),
    [runs, detail],
  );

  useSmartPoll(
    useCallback(async (signal?: AbortSignal) => {
      await loadRuns(signal);
      if (viewMode === 'detail' && selectedRunId) {
        await loadRunDetail(selectedRunId, signal);
      }
    }, [loadRuns, loadRunDetail, viewMode, selectedRunId]),
    {
      enabled: true,
      active: hasActiveRuns || Boolean(slot?.occupied),
      activeMs: 4000,
      idleMs: 15000,
    },
  );

  // Load datasets & recipes when entering create mode
  useEffect(() => {
    if (viewMode !== 'create') return;
    let live = true;
    void Promise.all([
      listTrainDatasets().catch(() => [] as TrainDataset[]),
      getTrainRecipes(selectedAccel).catch(() => null),
    ]).then(([dsList, rec]) => {
      if (!live) return;
      setDatasets(dsList);
      setRecipesData(rec);
      if (!datasetId && dsList.length > 0) {
        const firstReady = dsList.find((d) => d.included_count > 0) || dsList[0];
        setDatasetId(firstReady.id);
        if (!runName) setRunName(`${firstReady.name}_anima`.slice(0, 60));
        if (!triggerWord && firstReady.trigger_word) setTriggerWord(firstReady.trigger_word);
        if (!samplePromptsText && firstReady.trigger_word) {
          setSamplePromptsText(`${firstReady.trigger_word}, masterpiece, best quality, 1girl, portrait`);
        }
      }
    });
    return () => { live = false; };
  }, [viewMode, selectedAccel]);

  // Apply recipe defaults when switching recipe
  function applyRecipe(recipe: TrainRecipeItem) {
    if (!recipe.available) return;
    setRecipeId(recipe.id);
    const d = recipe.defaults;
    setNetworkType(d.network_type);
    setNetworkDim(d.network_dim);
    setNetworkAlpha(d.network_alpha);
    setLearningRate(d.learning_rate);
    setOptimizer(d.optimizer);
    setLrScheduler(d.lr_scheduler);
    setMaxTrainEpochs(d.max_train_epochs);
    setNumRepeats(d.num_repeats);
    setBatchSize(d.batch_size);
    setSaveEveryN(d.save_every_n_epochs);
    setSampleEveryN(d.sample_every_n_epochs);
    setResolution(d.resolution);
    setPrecisionMode(d.precision_mode);
    setEnableDop(d.enable_dop);
    setBlockSwap(String(d.block_swap));
    setSaveState(d.save_state);
    setKeepTokens(d.keep_tokens);
    setUseSpeedLoraPreview(Boolean(d.use_speed_lora_preview ?? recipe.arch === 'krea2'));
    setMossLownoiseSchedule(
      d.moss_lownoise_schedule !== undefined
        ? String(d.moss_lownoise_schedule)
        : (recipe.arch === 'moss' ? '11:7:40:8:3' : ''),
    );
    const nextAccel = defaultGpuForArch(recipe.arch, selectedAccel);
    if (nextAccel !== selectedAccel) {
      setSelectedAccel(nextAccel);
      onToast?.(`${recipe.name} 最低需要 ${minVramForArch(recipe.arch)} GiB 显存，已自动切换至 ${nextAccel}`, 'info');
    }
    const ds = datasets.find((item) => item.id === datasetId);
    if (ds && (!runName || /_(?:anima|krea2|moss)$/.test(runName))) {
      setRunName(`${ds.name}_${recipe.arch}`.slice(0, 60));
    }
  }

  const selectedRecipe = useMemo(
    () => (recipesData?.recipes || []).find((r) => r.id === recipeId) || null,
    [recipesData, recipeId],
  );
  const selectedArch = selectedRecipe?.arch || 'anima';
  const archCaps = useMemo(
    () => resolveArchCapabilities(recipesData, selectedArch, selectedAccel) as TrainArchCapabilities | null,
    [recipesData, selectedArch, selectedAccel],
  );
  const minVramNeeded = archCaps?.min_vram_gb ?? minVramForArch(selectedArch);
  const selectedSpecObj = useMemo(
    () => (TRAIN_GPU_SPECS.find((g) => g.accelerator === selectedAccel) || TRAIN_GPU_SPECS[1]).spec,
    [selectedAccel],
  );

  const accountItems = useMemo<AccountSelectOptionItem[]>(() => (
    accounts
      .filter((a) => !a.archived)
      .map((a) => ({
        keyId: a.account_id,
        account_id: a.account_id,
        alias: a.alias,
        email_masked: a.email_masked,
        disabled: !isAccountSelectable(a),
        statusSuffix: isAccountSelectable(a) ? undefined : '不可分配',
      }))
  ), [accounts]);
  const eligibleAccountCount = useMemo(() => accountItems.filter((a) => !a.disabled).length, [accountItems]);

  const parsedPrompts = useMemo(
    () => samplePromptsText.split('\n').map((s) => s.trim()).filter(Boolean).slice(0, 6),
    [samplePromptsText],
  );

  const buildRunPayload = useCallback(() => {
    const parsedBudget = Number(maxCuBudget);
    const parsedBlockSwap = blockSwap === 'auto' ? 'auto' : Math.max(0, Math.floor(Number(blockSwap) || 0));
    return {
      dataset_id: datasetId,
      recipe_id: recipeId,
      arch: selectedArch,
      name: runName.trim() || undefined,
      trigger_word: triggerWord.trim(),
      download_priority: downloadPriority,
      account_id: selectedAccountId || undefined,
      requested_spec: selectedSpecObj,
      network_type: networkType,
      network_dim: networkDim,
      network_alpha: networkAlpha,
      learning_rate: learningRate,
      optimizer,
      lr_scheduler: lrScheduler,
      max_train_epochs: maxTrainEpochs,
      num_repeats: numRepeats,
      batch_size: batchSize,
      save_every_n_epochs: saveEveryN,
      sample_every_n_epochs: sampleEveryN,
      sample_prompts: parsedPrompts,
      sample_seed: sampleSeed,
      resolution,
      precision_mode: precisionMode,
      enable_dop: enableDop,
      block_swap: parsedBlockSwap,
      save_state: saveState,
      keep_tokens: keepTokens,
      use_speed_lora_preview: useSpeedLoraPreview,
      moss_lownoise_schedule: selectedArch === 'moss' ? mossLownoiseSchedule.trim() : undefined,
      post_completion_retention: {
        mode: postRetMode,
        idle_minutes: postRetMode === 'retain' ? postRetMinutes : 0,
      },
      max_cu_budget: Number.isFinite(parsedBudget) && parsedBudget > 0 ? parsedBudget : undefined,
      max_runtime_minutes: maxRuntimeMinutes,
      allow_hot_reuse: true,
    };
  }, [
    datasetId, recipeId, selectedArch, runName, triggerWord, downloadPriority,
    selectedAccountId, selectedSpecObj, networkType, networkDim, networkAlpha,
    learningRate, optimizer, lrScheduler, maxTrainEpochs, numRepeats, batchSize,
    saveEveryN, sampleEveryN, parsedPrompts, sampleSeed, resolution, precisionMode,
    enableDop, blockSwap, saveState, keepTokens, useSpeedLoraPreview, mossLownoiseSchedule,
    postRetMode, postRetMinutes, maxCuBudget, maxRuntimeMinutes,
  ]);

  useEffect(() => {
    if (viewMode !== 'create' || !datasetId) return;
    let live = true;
    const timer = window.setTimeout(async () => {
      setPreviewLoading(true);
      setPreviewError('');
      try {
        const res = await previewTrainRun(buildRunPayload());
        if (live) setPreview(res);
      } catch (cause) {
        if (live) {
          setPreview(null);
          setPreviewError(apiMessage(cause));
        }
      } finally {
        if (live) setPreviewLoading(false);
      }
    }, 260);
    return () => { live = false; window.clearTimeout(timer); };
  }, [viewMode, datasetId, buildRunPayload]);

  async function handleSubmitRun() {
    if (submitting || !datasetId) return;
    setSubmitting(true);
    try {
      const created = await submitTrainRun(buildRunPayload());
      onToast?.(`轻炼丹任务「${created.name}」已提交，等待分配算力`, 'success');
      onSelectRunId(created.id);
      setViewMode('detail');
      setDetailLoading(true);
      void loadRunDetail(created.id);
      void loadRuns();
      onRefreshSlot();
    } catch (cause) {
      onToast?.(`提交炼丹任务失败：${apiMessage(cause)}`, 'error');
    } finally {
      setSubmitting(false);
    }
  }

  async function handleStopRun(mode: 'save_and_stop' | 'force_abort') {
    if (!detail || busyAction) return;
    setBusyAction(mode);
    try {
      await stopTrainRun(detail.id, mode);
      setConfirmForceAbort(false);
      onToast?.(
        mode === 'force_abort'
          ? '已下发立即强停指令，正在销毁远端实例'
          : '已下发保存并早停指令，将在本 Epoch 边界存盘同步后退出',
        'info',
      );
      void loadRunDetail(detail.id);
      onRefreshSlot();
    } catch (cause) {
      onToast?.(`停止任务失败：${apiMessage(cause)}`, 'error');
    } finally {
      setBusyAction('');
    }
  }

  function openPromoteModal(ckpt: TrainCheckpointRecord) {
    setPromoteTarget(ckpt);
    setPromoteFilename(ckpt.filename);
    setPromoteDisplayName(ckpt.lora_name || ckpt.filename.replace(/\.safetensors$/i, ''));
    setPromoteTriggers(detail?.trigger_word || '');
  }

  async function handleConfirmPromote() {
    if (!detail || !promoteTarget || busyAction) return;
    setBusyAction('promote');
    try {
      const triggers = promoteTriggers.split(/[,，]/).map((s) => s.trim()).filter(Boolean);
      const res = await promoteTrainCheckpoint(detail.id, promoteTarget.id, {
        filename: promoteFilename.trim() || promoteTarget.filename,
        display_name: promoteDisplayName.trim() || promoteTarget.filename,
        trigger_words: triggers,
      });
      setPromoteTarget(null);
      onToast?.(
        res.idempotent
          ? '该检查点已在模型库中（幂等命中）'
          : `已复制核验并入库模型库「${promoteDisplayName || promoteTarget.filename}」`,
        'success',
      );
      void loadRunDetail(detail.id);
    } catch (cause) {
      onToast?.(`入库模型库失败：${apiMessage(cause)}`, 'error');
    } finally {
      setBusyAction('');
    }
  }

  function openResumeModal() {
    if (!detail) return;
    const savedEp = detail.latest_verified_state_epoch ?? 0;
    const prevMax = Number((detail.config as Record<string, unknown> | undefined)?.max_train_epochs || 16);
    setResumeTargetEpochs(Math.max(savedEp + 4, prevMax));
    const prevAccel = extractSpecAccelerator(detail.actual_spec || detail.requested_spec);
    setResumeAccel(defaultGpuForArch(detail.arch, prevAccel));
    setResumeAccountId(detail.account_id || null);
    setResumeAccountStrategy(DEFAULT_GPU_ACCOUNT_STRATEGY);
    setResumeCuBudget('');
    setResumeRetMode('save');
    setResumeRetMinutes(15);
    setResumeModalOpen(true);
  }

  async function handleConfirmResume() {
    if (!detail || busyAction) return;
    setBusyAction('resume');
    try {
      const specObj = (TRAIN_GPU_SPECS.find((g) => g.accelerator === resumeAccel) || TRAIN_GPU_SPECS[1]).spec;
      const parsedBudget = Number(resumeCuBudget);
      const child = await resumeTrainRun(detail.id, {
        account_id: resumeAccountId || undefined,
        max_train_epochs: resumeTargetEpochs,
        requested_spec: specObj,
        max_cu_budget: Number.isFinite(parsedBudget) && parsedBudget > 0 ? parsedBudget : undefined,
        post_completion_retention: {
          mode: resumeRetMode,
          idle_minutes: resumeRetMode === 'retain' ? resumeRetMinutes : 0,
        },
      });
      setResumeModalOpen(false);
      onToast?.(`已派生续训任务「${child.name}」，已事务锁定源代际状态防清理`, 'success');
      onSelectRunId(child.id);
      setDetailLoading(true);
      void loadRunDetail(child.id);
      void loadRuns();
      onRefreshSlot();
    } catch (cause) {
      onToast?.(`发起续训失败：${apiMessage(cause)}`, 'error');
    } finally {
      setBusyAction('');
    }
  }

  async function handleBindPresetModels(mode: 'remote_only' | 'import_drive') {
    if (bindingPresetMode) return;
    setBindingPresetMode(mode);
    try {
      const res = await bindTrainBaseModelPreset(selectedArch, { mode, include_optional: false });
      const refreshed = await getTrainRecipes(selectedAccel).catch(() => null);
      if (refreshed) setRecipesData(refreshed);
      if (mode === 'remote_only') {
        onToast?.(`已将 ${selectedArch.toUpperCase()} 底模预设（${res.bound_count} 个组件）以仅外链方式登记到模型库（0 Drive 配额）`, 'success');
      } else {
        onToast?.(
          res.queued_count > 0
            ? `已加入 ${res.queued_count} 个 ${selectedArch.toUpperCase()} 底模至 Drive 后台缓存队列（已有 ${res.already_ready_count} 个就绪）`
            : `${selectedArch.toUpperCase()} 底模预设已全部在 Google Drive 中就绪`,
          'success',
        );
      }
    } catch (cause) {
      onToast?.(`底模预设绑定失败：${apiMessage(cause)}`, 'error');
    } finally {
      setBindingPresetMode('');
    }
  }

  async function handleCleanupArtifacts() {
    if (!detail || busyAction || (!cleanCkpts && !cleanState)) return;
    setBusyAction('cleanup');
    setCleanupError('');
    try {
      const res = await cleanupTrainRunArtifacts(detail.id, {
        delete_unpromoted_checkpoints: cleanCkpts,
        delete_state: cleanState,
      });
      setCleanCkpts(false);
      setCleanState(false);
      onToast?.(
        `已清理 ${res.cleaned_checkpoint_ids.length} 个未入库检查点与 ${res.cleaned_state_folder_ids.length} 个状态目录（释放约 ${formatBytesCompact(res.freed_bytes)}，已入库模型与样图完好保留）`,
        'success',
      );
      void loadRunDetail(detail.id);
    } catch (cause) {
      const msg = apiMessage(cause);
      setCleanupError(msg);
      onToast?.(msg, 'warning');
      void loadRunDetail(detail.id);
    } finally {
      setBusyAction('');
    }
  }

  // Build flat lightbox items for GalleryViewer comparison across checkpoints × prompts
  const lightboxItems = useMemo<LightboxSampleItem[]>(() => {
    if (!detail) return [];
    const list: LightboxSampleItem[] = [];
    const samplePrompts = Array.isArray((detail.config as Record<string, unknown> | undefined)?.sample_prompts)
      ? ((detail.config as Record<string, unknown>).sample_prompts as string[])
      : [];
    for (const ckpt of detail.checkpoints || []) {
      for (const s of ckpt.samples || []) {
        const pIdx = typeof s.prompt_index === 'number' ? s.prompt_index : 0;
        list.push({
          id: `${ckpt.id}:${pIdx}`,
          label: `${ckpt.filename} · Prompt #${pIdx + 1}`,
          url: trainSampleThumbUrl(detail.id, ckpt.id, pIdx),
          checkpointId: ckpt.id,
          promptIndex: pIdx,
          promptText: s.prompt || samplePrompts[pIdx] || `验证 Prompt #${pIdx + 1}`,
          epoch: ckpt.epoch,
        });
      }
    }
    return list;
  }, [detail]);

  const activeLightbox = lightboxIdx != null ? lightboxItems[lightboxIdx] || null : null;
  const lightboxViewerAsset = useMemo<NativeOutputAsset | null>(() => {
    if (!activeLightbox) return null;
    return {
      id: activeLightbox.id,
      filename: activeLightbox.label,
      mime: 'image/webp',
      size: 0,
      created_at: detail?.updated_at || new Date().toISOString(),
      content_url: activeLightbox.url,
      preview_url: activeLightbox.url,
      prompt: activeLightbox.promptText,
    } as unknown as NativeOutputAsset;
  }, [activeLightbox, detail?.updated_at]);

  // ── Render: Create View (3-Tier Progressive Disclosure) ───────────────────
  if (viewMode === 'create') {
    const recipes = recipesData?.recipes || [];
    const selectedDataset = datasets.find((d) => d.id === datasetId) || null;
    const catalogMap = recipesData?.base_model_catalog || recipesData?.catalog || {};
    const baseModels = preview?.base_models || catalogMap[selectedArch]?.components || {};
    const visibleBaseModels = Object.entries(baseModels).filter(([role, comp]) => {
      if (!comp.optional) return true;
      return role === 'speed_lora' && useSpeedLoraPreview;
    });
    const caps = preview?.capabilities || archCaps;

    return (
      <div className={styles.sectionStack} data-train-create-form>
        <div className={styles.sectionHeader}>
          <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
            <button type="button" className="button ghost small" onClick={() => setViewMode('list')}>
              <ArrowLeft size={14} aria-hidden />
              返回列表
            </button>
            <h2>新建轻炼丹任务</h2>
          </div>
          <button type="button" className="button ghost small" onClick={() => onOpenFizgig()}>
            <Terminal size={14} aria-hidden />
            想自由调参 / 看热力图 / Repair Studio？前往原生 Fizgig
          </button>
        </div>

        {/* Tier 1: 2x3 Recipe Radio Cards */}
        <Card icon={<Sparkles size={17} strokeWidth={1.6} aria-hidden />} title="第 1 层 · 选择场景配方">
          <div className={styles.recipeGrid} role="radiogroup" aria-label="轻炼丹配方">
            {recipes.map((recipe) => {
              const selected = recipe.id === recipeId;
              return (
                <button
                  key={recipe.id}
                  type="button"
                  role="radio"
                  aria-checked={selected}
                  disabled={!recipe.available}
                  className={styles.recipeCard}
                  data-selected={selected ? 'true' : undefined}
                  data-disabled={!recipe.available ? 'true' : undefined}
                  onClick={() => applyRecipe(recipe)}
                >
                  <div className={styles.recipeCardHead}>
                    <strong>{recipe.name}</strong>
                    <span className="pill">{recipe.available ? recipe.arch.toUpperCase() : '阶段 3 开放'}</span>
                  </div>
                  <p className="muted small" style={{ margin: 0 }}>{recipe.summary}</p>
                  <div className="muted small">
                    推荐 {recipe.recommended_steps_range[0]}–{recipe.recommended_steps_range[1]} 步 · dim {recipe.defaults.network_dim}/α{recipe.defaults.network_alpha}
                  </div>
                </button>
              );
            })}
          </div>
        </Card>

        {/* Tier 2: Core Always-Visible Card */}
        <Card icon={<Flame size={17} strokeWidth={1.6} aria-hidden />} title="第 2 层 · 核心训练配置与算力预估">
          {preview?.can_hot_reuse && (
            <div className={styles.hotReuseBanner} role="status">
              <Zap size={16} aria-hidden />
              <div>
                <strong>0 等待热复用当前同规格热机</strong>
                <div className="muted small">{preview.hot_reuse_reason}</div>
              </div>
            </div>
          )}

          {previewError && (
            <div className={styles.errorBanner} role="alert">
              <AlertTriangle size={15} aria-hidden />
              <span>{previewError}</span>
            </div>
          )}

          <div className={styles.formGrid2}>
            <div className={styles.fieldGroup}>
              <label htmlFor="train-dataset">训练数据集</label>
              <select
                id="train-dataset"
                value={datasetId}
                onChange={(e) => {
                  const id = e.target.value;
                  setDatasetId(id);
                  const ds = datasets.find((d) => d.id === id);
                  if (ds) {
                    setRunName(`${ds.name}_${selectedArch}`.slice(0, 60));
                    if (ds.trigger_word) setTriggerWord(ds.trigger_word);
                  }
                }}
              >
                <option value="">请选择数据集…</option>
                {datasets.map((ds) => (
                  <option key={ds.id} value={ds.id} disabled={ds.included_count <= 0}>
                    {ds.name}（{ds.included_count} 张启用 · 已标 {ds.captioned_count} 张）
                  </option>
                ))}
              </select>
              {selectedDataset && selectedDataset.captioned_count < selectedDataset.included_count && (
                <span className={styles.warnInlineText}>
                  提示：仍有 {selectedDataset.included_count - selectedDataset.captioned_count} 张图片未打标，建议先在数据集工作台完成批量打标。
                </span>
              )}
            </div>

            <div className={styles.fieldGroup}>
              <label htmlFor="train-download-priority">底模获取策略（默认外链直拉，不占 Drive 配额）</label>
              <select
                id="train-download-priority"
                value={downloadPriority}
                onChange={(e) => setDownloadPriority(e.target.value as 'external_first' | 'drive_first')}
              >
                <option value="external_first">外链直拉优先（external_first · 推荐）</option>
                <option value="drive_first">优先复用 Drive 模型库缓存（drive_first）</option>
              </select>
            </div>
          </div>

          {/* Base Models Resolution Strip */}
          {visibleBaseModels.length > 0 && (
            <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
              <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', flexWrap: 'wrap', gap: 8 }}>
                <span className="small muted">
                  当前架构（{selectedArch.toUpperCase()}）训练底模预设 · 预计本地 SSD 约{' '}
                  <strong>
                    {visibleBaseModels.reduce((acc, [, c]) => acc + Number(c.approx_gb || 0), 0).toFixed(1)} GB
                  </strong>
                </span>
                <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
                  <button
                    type="button"
                    className="button ghost small"
                    disabled={Boolean(bindingPresetMode)}
                    onClick={() => void handleBindPresetModels('remote_only')}
                  >
                    {bindingPresetMode === 'remote_only' ? '绑定中…' : '一键绑定外链到模型库'}
                  </button>
                  <button
                    type="button"
                    className="button ghost small"
                    disabled={Boolean(bindingPresetMode)}
                    onClick={() => void handleBindPresetModels('import_drive')}
                  >
                    {bindingPresetMode === 'import_drive' ? '入队中…' : '可选缓存至 Drive'}
                  </button>
                </div>
              </div>
              <div className={styles.baseModelGrid}>
                {visibleBaseModels.map(([role, comp]) => {
                  const inDrive = Boolean(comp.in_drive || comp.drive_ready || comp.resolved_source === 'drive_library');
                  return (
                    <div key={role} className={styles.baseModelCell}>
                      <div className={styles.baseModelHead}>
                        <strong>{comp.label || comp.filename}</strong>
                        <span className="pill">
                          {comp.optional ? '预览加速 · ' : ''}
                          {inDrive ? 'Drive 就绪' : '外链直拉'}
                        </span>
                      </div>
                      <span className="muted small">{comp.filename}{comp.approx_gb ? ` · ~${comp.approx_gb} GB` : ''}</span>
                    </div>
                  );
                })}
              </div>
            </div>
          )}

          <div className={styles.formGrid2}>
            <div className={styles.fieldGroup}>
              <label htmlFor="train-run-name">产物 LoRA 名称</label>
              <input
                id="train-run-name"
                type="text"
                maxLength={80}
                value={runName}
                onChange={(e) => setRunName(e.target.value)}
                placeholder="例如 my_style_anima"
              />
            </div>
            <div className={styles.fieldGroup}>
              <label htmlFor="train-trigger-word">触发词（写入元数据与入库默认触发词）</label>
              <input
                id="train-trigger-word"
                type="text"
                maxLength={120}
                value={triggerWord}
                onChange={(e) => setTriggerWord(e.target.value)}
                placeholder="例如 sks_style"
              />
            </div>
          </div>

          <div className={styles.formGrid3}>
            <div className={styles.fieldGroup}>
              <label htmlFor="train-epochs">训练轮数（Epochs）</label>
              <input
                id="train-epochs"
                type="number"
                min={1}
                max={200}
                value={maxTrainEpochs}
                onChange={(e) => setMaxTrainEpochs(Math.max(1, Math.min(200, Number(e.target.value) || 1)))}
              />
            </div>
            <div className={styles.fieldGroup}>
              <label htmlFor="train-repeats">每图重复次数（Repeats）</label>
              <input
                id="train-repeats"
                type="number"
                min={1}
                max={50}
                value={numRepeats}
                onChange={(e) => setNumRepeats(Math.max(1, Math.min(50, Number(e.target.value) || 1)))}
              />
            </div>
            <div className={styles.fieldGroup}>
              <label htmlFor="train-batch">Batch Size</label>
              <input
                id="train-batch"
                type="number"
                min={1}
                max={8}
                value={batchSize}
                onChange={(e) => setBatchSize(Math.max(1, Math.min(8, Number(e.target.value) || 1)))}
              />
            </div>
          </div>

          {preview?.estimate && (
            <div className={styles.estimateStrip}>
              <span>总步数 <strong>{preview.estimate.total_steps}</strong>（{preview.estimate.steps_per_epoch} 步/Epoch）</span>
              <span>单 Epoch 约 <strong>{Math.round(preview.estimate.single_epoch_seconds)}s</strong></span>
              <span>预计总时长 <strong>{preview.estimate.estimated_total_minutes.toFixed(1)} 分钟</strong></span>
              <span>
                预估消耗 <strong>{preview.estimate.estimated_cu != null ? `${preview.estimate.estimated_cu.toFixed(2)} CU` : '按实结算'}</strong>
                {preview.estimate.hourly_cu_rate != null ? `（${preview.estimate.hourly_cu_rate.toFixed(2)} CU/h）` : ''}
              </span>
            </div>
          )}

          {preview?.estimate?.exceeds_graceful_window && (
            <div className={styles.warnBanner} role="status">
              <AlertTriangle size={15} aria-hidden />
              <span>{preview.estimate.graceful_window_warning}</span>
            </div>
          )}

          <div className={styles.formGrid2}>
            <div className={styles.fieldGroup}>
              <label htmlFor="train-sample-prompts">验证样图提示词（每行 1 条，最多 6 条，用于挑丹矩阵）</label>
              <textarea
                id="train-sample-prompts"
                rows={3}
                value={samplePromptsText}
                onChange={(e) => setSamplePromptsText(e.target.value)}
                placeholder="每行输入一条验证提示词，例如：&#10;sks_style, 1girl, upper body, studio lighting"
              />
            </div>
            <div className={styles.fieldGroup}>
              <div className={styles.formGrid2}>
                <div className={styles.fieldGroup}>
                  <label htmlFor="train-sample-every">每 N Epoch 采样</label>
                  <input
                    id="train-sample-every"
                    type="number"
                    min={0}
                    max={50}
                    value={sampleEveryN}
                    onChange={(e) => setSampleEveryN(Math.max(0, Math.min(50, Number(e.target.value) || 0)))}
                  />
                </div>
                <div className={styles.fieldGroup}>
                  <label htmlFor="train-sample-seed">固定种子</label>
                  <input
                    id="train-sample-seed"
                    type="number"
                    value={sampleSeed}
                    onChange={(e) => setSampleSeed(Number(e.target.value) || 42)}
                  />
                </div>
              </div>
              <span className="muted small">设为 0 可关闭训练期间样图采样以加速训练。</span>
            </div>
          </div>

          <div className={styles.formGrid2}>
            <div className={styles.fieldGroup}>
              <label htmlFor="train-account">Colab 计算账号（显式选号优先）</label>
              <select
                id="train-account"
                value={encodeAccountSelectValue(selectedAccountId, accountStrategy, DEFAULT_GPU_ACCOUNT_STRATEGY)}
                onChange={(e) => {
                  const decoded = decodeAccountSelectValue(e.target.value, DEFAULT_GPU_ACCOUNT_STRATEGY);
                  setSelectedAccountId(decoded.accountId);
                  setAccountStrategy(decoded.strategy);
                }}
              >
                <AccountSelectOptions
                  accounts={accountItems}
                  eligibleCount={eligibleAccountCount}
                  selectedAccountId={selectedAccountId}
                  selectedStrategy={accountStrategy}
                  balances={balances}
                  forceShowAutoOption
                />
              </select>
            </div>
            <div className={styles.fieldGroup}>
              <label htmlFor="train-gpu">GPU 规格（开机无卡仅向上升配，拿卡后自动重算精度）</label>
              <select
                id="train-gpu"
                value={selectedAccel}
                onChange={(e) => setSelectedAccel(e.target.value)}
              >
                {TRAIN_GPU_SPECS.map((g) => (
                  <option key={g.accelerator} value={g.accelerator} disabled={g.vramGb < minVramNeeded}>
                    {g.label}{g.vramGb < minVramNeeded ? `（低于 ${minVramNeeded} GB 门槛）` : ''}
                  </option>
                ))}
              </select>
              {caps?.effective_auto_precision_note && (
                <span className="muted small">{caps.effective_auto_precision_note}</span>
              )}
            </div>
          </div>

          <div className={styles.formGrid3}>
            <div className={styles.fieldGroup}>
              <label>完成后实例策略</label>
              <div className={styles.radioRow}>
                <label className={styles.radioChip} data-active={postRetMode === 'save' ? 'true' : undefined}>
                  <input type="radio" name="post-ret" checked={postRetMode === 'save'} onChange={() => setPostRetMode('save')} />
                  跑完即毁
                </label>
                <label className={styles.radioChip} data-active={postRetMode === 'retain' ? 'true' : undefined}>
                  <input type="radio" name="post-ret" checked={postRetMode === 'retain'} onChange={() => setPostRetMode('retain')} />
                  短保留 {postRetMinutes}m
                </label>
              </div>
              {postRetMode === 'retain' && (
                <div className={styles.presetBtnRow} style={{ marginTop: 6 }}>
                  {[5, 15, 30, 60].map((m) => (
                    <button
                      key={m}
                      type="button"
                      className={postRetMinutes === m ? 'button small' : 'button secondary small'}
                      onClick={() => setPostRetMinutes(m)}
                    >
                      {m}m
                    </button>
                  ))}
                </div>
              )}
            </div>

            <div className={styles.fieldGroup}>
              <label htmlFor="train-cu-budget">本次 CU 软预算（触发优雅早停，可选）</label>
              <input
                id="train-cu-budget"
                type="number"
                min={0.5}
                step={0.5}
                placeholder="例如 10"
                value={maxCuBudget}
                onChange={(e) => setMaxCuBudget(e.target.value)}
              />
            </div>

            <div className={styles.fieldGroup}>
              <label htmlFor="train-hard-min">安全硬时限（分钟，提前 10m 触发早停）</label>
              <input
                id="train-hard-min"
                type="number"
                min={30}
                max={720}
                step={30}
                value={maxRuntimeMinutes}
                onChange={(e) => setMaxRuntimeMinutes(Math.max(30, Math.min(720, Number(e.target.value) || 360)))}
              />
            </div>
          </div>
        </Card>

        {/* Tier 3: Collapsible Advanced Parameters (Capability-Driven) */}
        <details className={styles.advancedDetails}>
          <summary className={styles.advancedSummary}>
            <SlidersHorizontal size={15} aria-hidden />
            <strong>第 3 层 · 高级参数（能力矩阵驱动校验）</strong>
            <span className="muted small">
              {networkType.toUpperCase()} dim={networkDim}/α={networkAlpha} · {optimizer} · {resolution}px · {precisionMode}
            </span>
          </summary>

          <div className={styles.advancedBody}>
            <div className={styles.formGrid3}>
              <div className={styles.fieldGroup}>
                <label htmlFor="adv-net-type">
                  网络类型
                  <InfoTip label="网络类型说明" text="LoRA 通用稳健；LoKR 适合画风迁移，受能力矩阵约束。" />
                </label>
                <select id="adv-net-type" value={networkType} onChange={(e) => setNetworkType(e.target.value)}>
                  {(caps?.network_types || [{ value: 'lora', enabled: true }, { value: 'lokr', enabled: true }]).map((opt) => (
                    <option key={String(opt.value)} value={String(opt.value)} disabled={!opt.enabled}>
                      {String(opt.value).toUpperCase()}{!opt.enabled && opt.reason ? `（${opt.reason}）` : ''}
                    </option>
                  ))}
                </select>
              </div>

              <div className={styles.fieldGroup}>
                <label htmlFor="adv-dim">Rank (network_dim)</label>
                <input
                  id="adv-dim"
                  type="number"
                  min={4}
                  max={128}
                  step={4}
                  value={networkDim}
                  onChange={(e) => setNetworkDim(Math.max(4, Math.min(128, Number(e.target.value) || 16)))}
                />
              </div>

              <div className={styles.fieldGroup}>
                <label htmlFor="adv-alpha">Alpha (network_alpha)</label>
                <input
                  id="adv-alpha"
                  type="number"
                  min={1}
                  max={128}
                  step={1}
                  value={networkAlpha}
                  onChange={(e) => setNetworkAlpha(Math.max(1, Math.min(128, Number(e.target.value) || 16)))}
                />
              </div>
            </div>

            <div className={styles.formGrid3}>
              <div className={styles.fieldGroup}>
                <label htmlFor="adv-opt">
                  优化器
                  <InfoTip label="优化器说明" text="Prodigy 为自适应学习率，通常需配合 LR=1.0；默认推荐 adamw8bit。" />
                </label>
                <select id="adv-opt" value={optimizer} onChange={(e) => setOptimizer(e.target.value)}>
                  {(caps?.optimizers || [{ value: 'adamw8bit', enabled: true }, { value: 'prodigy', enabled: true }, { value: 'adafactor', enabled: true }]).map((opt) => (
                    <option key={String(opt.value)} value={String(opt.value)} disabled={!opt.enabled}>
                      {String(opt.value)}{!opt.enabled && opt.reason ? `（${opt.reason}）` : ''}
                    </option>
                  ))}
                </select>
              </div>

              <div className={styles.fieldGroup}>
                <label htmlFor="adv-lr">学习率 (Learning Rate)</label>
                <input
                  id="adv-lr"
                  type="number"
                  step="0.00001"
                  value={learningRate}
                  onChange={(e) => setLearningRate(Number(e.target.value) || 5e-5)}
                />
              </div>

              <div className={styles.fieldGroup}>
                <label htmlFor="adv-sched">学习率调度器</label>
                <select id="adv-sched" value={lrScheduler} onChange={(e) => setLrScheduler(e.target.value)}>
                  {(caps?.lr_schedulers || [{ value: 'cosine', enabled: true }, { value: 'constant_with_warmup', enabled: true }, { value: 'constant', enabled: true }]).map((opt) => (
                    <option key={String(opt.value)} value={String(opt.value)} disabled={!opt.enabled}>
                      {String(opt.value)}{!opt.enabled && opt.reason ? `（${opt.reason}）` : ''}
                    </option>
                  ))}
                </select>
              </div>
            </div>

            <div className={styles.formGrid3}>
              <div className={styles.fieldGroup}>
                <label htmlFor="adv-res">
                  训练分辨率
                  <InfoTip label="分辨率说明" text="T4 建议 768px 以兼顾步速与 360s 优雅早停窗口；L4 及以上推荐 1024px。" />
                </label>
                <select id="adv-res" value={resolution} onChange={(e) => setResolution(Number(e.target.value))}>
                  {(caps?.resolutions || [{ value: 768, enabled: true }, { value: 1024, enabled: true }]).map((opt) => (
                    <option key={String(opt.value)} value={Number(opt.value)} disabled={!opt.enabled}>
                      {String(opt.value)}×{String(opt.value)}{!opt.enabled && opt.reason ? `（${opt.reason}）` : ''}
                    </option>
                  ))}
                </select>
              </div>

              <div className={styles.fieldGroup}>
                <label htmlFor="adv-prec">
                  精度 / 量化档位
                  <InfoTip label="精度档位说明" text="auto 在 L4/A100 上启用原生 bf16，在 T4 上经 PoC-7 冻结强制使用硬件 Tensor Core int8。" />
                </label>
                <select id="adv-prec" value={precisionMode} onChange={(e) => setPrecisionMode(e.target.value)}>
                  {(caps?.precision_modes || [
                    { value: 'auto', enabled: true },
                    { value: 'bf16', enabled: true },
                    { value: 'int8', enabled: true },
                    { value: 'nf4', enabled: true },
                  ]).map((opt) => (
                    <option key={String(opt.value)} value={String(opt.value)} disabled={!opt.enabled}>
                      {String(opt.value)}{!opt.enabled && opt.reason ? `（${opt.reason}）` : ''}
                    </option>
                  ))}
                </select>
              </div>

              <div className={styles.fieldGroup}>
                <label htmlFor="adv-bswap">Block Swap（auto 或 0–{caps?.block_swap_max ?? 28}）</label>
                <input
                  id="adv-bswap"
                  type="text"
                  value={blockSwap}
                  onChange={(e) => setBlockSwap(e.target.value)}
                />
              </div>
            </div>

            <div className={styles.formGrid3}>
              <div className={styles.fieldGroup}>
                <label htmlFor="adv-save-n">每 N Epoch 保存权重</label>
                <input
                  id="adv-save-n"
                  type="number"
                  min={1}
                  max={50}
                  value={saveEveryN}
                  onChange={(e) => setSaveEveryN(Math.max(1, Math.min(50, Number(e.target.value) || 4)))}
                />
              </div>
              <div className={styles.fieldGroup}>
                <label htmlFor="adv-keep-tok">keep_tokens</label>
                <input
                  id="adv-keep-tok"
                  type="number"
                  min={0}
                  max={20}
                  value={keepTokens}
                  onChange={(e) => setKeepTokens(Math.max(0, Math.min(20, Number(e.target.value) || 0)))}
                />
              </div>
              <div className={styles.fieldGroup} style={{ justifyContent: 'flex-end' }}>
                <label className={styles.checkRow}>
                  <input
                    type="checkbox"
                    checked={enableDop}
                    disabled={caps?.dop_supported === false}
                    onChange={(e) => setEnableDop(e.target.checked)}
                  />
                  <span className="small">启用 DOP（防底模概念遗忘）</span>
                </label>
                <label className={styles.checkRow}>
                  <input
                    type="checkbox"
                    checked={saveState}
                    onChange={(e) => setSaveState(e.target.checked)}
                  />
                  <span className="small">保存代际 state（支持断点续训）</span>
                </label>
                {caps?.supports_speed_lora_preview && (
                  <label className={styles.checkRow}>
                    <input
                      type="checkbox"
                      checked={useSpeedLoraPreview}
                      onChange={(e) => setUseSpeedLoraPreview(e.target.checked)}
                    />
                    <span className="small">
                      预览采样挂载 <code>--speed_lora</code>（8–10 步加速采样，不参与训练）
                    </span>
                  </label>
                )}
              </div>
            </div>

            {selectedArch === 'moss' && (
              <div className={styles.formGrid2}>
                <div className={styles.fieldGroup}>
                  <label htmlFor="adv-moss-sched">
                    MOSS-Image Clean-end share 时间步调度（<code>lownoise_pct</code>）
                    <InfoTip
                      label="MOSS 时间步调度说明"
                      text="Fizgig 推荐默认 11:7:40:8:3（前 7 Epoch 保持 11% 低噪占比，第 8 Epoch 切至 40% 且每 3 Epoch 回落一次防过拟合），留空则退回原版 11% 分布。"
                    />
                  </label>
                  <input
                    id="adv-moss-sched"
                    type="text"
                    value={mossLownoiseSchedule}
                    placeholder="11:7:40:8:3"
                    onChange={(e) => setMossLownoiseSchedule(e.target.value)}
                  />
                </div>
                <div className={styles.fieldGroup} style={{ justifyContent: 'flex-end' }}>
                  <span className="muted small">
                    CLI 将自动映射为 <code>--family moss_image</code> 并强制分步预缓存 9B Qwen3.5 TE 后卸载释放显存。
                  </span>
                </div>
              </div>
            )}
          </div>
        </details>

        <div className={styles.submitFooter}>
          <button type="button" className="button secondary" onClick={() => setViewMode('list')}>取消</button>
          <button
            type="button"
            className="button"
            disabled={submitting || previewLoading || !datasetId || Boolean(previewError) || Boolean(slot?.occupied && !preview?.can_hot_reuse)}
            onClick={() => void handleSubmitRun()}
          >
            {submitting ? <Loader2 size={15} className={styles.spin} aria-hidden /> : <Play size={15} aria-hidden />}
            {preview?.can_hot_reuse ? '0 等待热复用并开始炼丹' : '冻结数据集并提交轻炼丹'}
          </button>
        </div>
      </div>
    );
  }

  // ── Render: Run Detail & Checkpoint Selection Matrix ──────────────────────
  if (viewMode === 'detail' && selectedRunId) {
    if (detailLoading && !detail) {
      return <p className="muted small" role="status">正在加载炼丹详情…</p>;
    }
    if (!detail) {
      return (
        <div className={styles.placeholderCard}>
          <p className="muted small">未找到该炼丹任务</p>
          <button type="button" className="button secondary small" onClick={() => { onSelectRunId(''); setViewMode('list'); }}>
            返回任务列表
          </button>
        </div>
      );
    }

    const isActive = ACTIVE_RUN_STATES.has(detail.state);
    const stageItems = buildTrainStageTimeline(
      detail,
      (detail.job as { timings?: Record<string, number> } | null)?.timings || null,
    );
    const totalEp = detail.progress?.total_epochs || Number((detail.config as Record<string, unknown> | undefined)?.max_train_epochs || 0);
    const curEp = detail.progress?.current_epoch ?? 0;
    const totalStep = detail.progress?.total_steps ?? 0;
    const curStep = detail.progress?.current_step ?? 0;
    const stepPct = totalStep > 0 ? Math.min(100, (curStep / totalStep) * 100) : null;
    const tel = detail.telemetry || null;
    const vramPct = tel?.vram_used_bytes != null && tel.vram_total_bytes
      ? (tel.vram_used_bytes / tel.vram_total_bytes) * 100
      : null;
    const ramPct = tel?.ram_used_bytes != null && tel.ram_total_bytes
      ? (tel.ram_used_bytes / tel.ram_total_bytes) * 100
      : null;
    const diskPct = tel?.disk_free_bytes != null && tel.disk_total_bytes
      ? ((tel.disk_total_bytes - tel.disk_free_bytes) / tel.disk_total_bytes) * 100
      : null;
    const ckptGroups = groupCheckpointsForMatrix(detail.checkpoints || []);
    const stateFolder = detail.latest_verified_state_folder_id;
    const canResume = !isActive && stateFolder && !detail.artifacts_cleaned && !detail.pending_state_cleanup?.includes(stateFolder);
    const canHotSwitchFizgig = !isActive && Boolean(slot?.hot_reusable_for_fizgig);
    const samplePrompts = Array.isArray((detail.config as Record<string, unknown> | undefined)?.sample_prompts)
      ? ((detail.config as Record<string, unknown>).sample_prompts as string[])
      : [];

    return (
      <div className={styles.sectionStack} data-train-run-detail>
        <div className={styles.sectionHeader}>
          <div style={{ display: 'flex', alignItems: 'center', gap: 10, flexWrap: 'wrap' }}>
            <button
              type="button"
              className="button ghost small"
              onClick={() => { onSelectRunId(''); setViewMode('list'); }}
            >
              <ArrowLeft size={14} aria-hidden />
              返回列表
            </button>
            <h2>{detail.name}</h2>
            <span className="pill">{detail.arch.toUpperCase()}</span>
            <span className="pill">{detail.run_mode === 'fizgig_native' ? '原生 Fizgig' : '轻炼丹'}</span>
            <span className="pill">{trainRunStateLabel(detail.state)}</span>
            {detail.resume_from_epoch != null && (
              <span className="pill">续训自 Epoch {detail.resume_from_epoch}</span>
            )}
          </div>
          <div className={styles.headerActions}>
            {isActive && detail.state !== 'stopping' && (
              <button
                type="button"
                className="button secondary small"
                disabled={Boolean(busyAction)}
                onClick={() => void handleStopRun('save_and_stop')}
              >
                <Square size={13} aria-hidden />
                保存并早停
              </button>
            )}
            {isActive && (
              <button
                type="button"
                className="button ghost small"
                disabled={Boolean(busyAction)}
                onClick={() => setConfirmForceAbort(true)}
              >
                立即强停
              </button>
            )}
            {isActive && onOpenInstanceCenter && (
              <button type="button" className="button ghost small" onClick={onOpenInstanceCenter}>
                续期 / 延硬上限
              </button>
            )}
            {canHotSwitchFizgig && (
              <button
                type="button"
                className="button small"
                onClick={() => onOpenFizgig()}
              >
                <Zap size={13} aria-hidden />
                5 秒热切原生 Fizgig
              </button>
            )}
            {canResume && (
              <button type="button" className="button secondary small" onClick={openResumeModal}>
                <RotateCcw size={13} aria-hidden />
                从 Epoch {detail.latest_verified_state_epoch} 续训
              </button>
            )}
            <button
              type="button"
              className="button ghost small"
              onClick={() => void loadRunDetail(detail.id)}
            >
              <RefreshCw size={13} aria-hidden />
            </button>
          </div>
        </div>

        {/* Error / Stop Reason Banner */}
        {(detail.error_message || detail.stop_reason) && (
          <div className={detail.state === 'failed' ? styles.errorBanner : styles.noticeBanner}>
            <AlertTriangle size={15} aria-hidden />
            <span>
              {detail.error_message
                ? `${detail.error_code ? `[${detail.error_code}] ` : ''}${detail.error_message}`
                : `结束原因：${detail.stop_reason}`}
            </span>
          </div>
        )}

        {/* Top: 8-Stage Timeline + Runtime Telemetry */}
        <div className={styles.detailTopGrid}>
          <Card icon={<Layers size={16} strokeWidth={1.6} aria-hidden />} title="8 阶段炼丹时间轴">
            <StageTimelineBar
              title="训练阶段进度"
              items={stageItems}
              activeDetail={
                isActive && totalStep > 0
                  ? `Epoch ${curEp}/${totalEp || '?'} · Step ${curStep}/${totalStep}${detail.progress?.loss_ema != null ? ` · Loss ${detail.progress.loss_ema.toFixed(4)}` : ''}`
                  : null
              }
              activeProgress={isActive ? stepPct : null}
            />
          </Card>

          <Card icon={<Cpu size={16} strokeWidth={1.6} aria-hidden />} title="运行时遥测与算力消耗">
            <div className={styles.telemetryMiniGrid}>
              <div className={styles.kvBox}>
                <span><Activity size={12} aria-hidden /> 显存 VRAM</span>
                <strong>
                  {tel?.vram_used_bytes != null && tel.vram_total_bytes
                    ? `${formatGiB(tel.vram_used_bytes)} / ${formatGiB(tel.vram_total_bytes)}`
                    : extractSpecAccelerator(detail.actual_spec || detail.requested_spec)}
                </strong>
                {vramPct != null && (
                  <div className={styles.miniMeter}><span data-tone={ratioTone(vramPct)} style={{ width: `${Math.min(100, vramPct)}%` }} /></div>
                )}
              </div>

              <div className={styles.kvBox}>
                <span><MemoryStick size={12} aria-hidden /> 系统内存 RAM</span>
                <strong>
                  {tel?.ram_used_bytes != null && tel.ram_total_bytes
                    ? `${formatGiB(tel.ram_used_bytes)} / ${formatGiB(tel.ram_total_bytes)}`
                    : '—'}
                </strong>
                {ramPct != null && (
                  <div className={styles.miniMeter}><span data-tone={ratioTone(ramPct)} style={{ width: `${Math.min(100, ramPct)}%` }} /></div>
                )}
              </div>

              <div className={styles.kvBox}>
                <span><HardDrive size={12} aria-hidden /> 本地磁盘 SSD</span>
                <strong>
                  {tel?.disk_free_bytes != null
                    ? `剩余 ${formatGiB(tel.disk_free_bytes)}`
                    : '—'}
                </strong>
                {diskPct != null && (
                  <div className={styles.miniMeter}><span data-tone={ratioTone(diskPct)} style={{ width: `${Math.min(100, diskPct)}%` }} /></div>
                )}
              </div>

              <div className={styles.kvBox}>
                <span>本轮增量 CU</span>
                <strong>{(detail.cu_spent ?? 0).toFixed(2)} CU</strong>
                <small className="muted">
                  实卡 {extractSpecAccelerator(detail.actual_spec || detail.requested_spec)}
                  {detail.progress?.it_per_sec ? ` · ${detail.progress.it_per_sec.toFixed(2)} it/s` : ''}
                </small>
              </div>
            </div>
          </Card>
        </div>

        {/* Middle: Pure SVG Loss Curve + Collapsible Sanitized Tail Log */}
        <Card icon={<Activity size={16} strokeWidth={1.6} aria-hidden />} title="在线 Loss 曲线与脱敏尾部日志">
          <TrainLossChart history={detail.loss_history || []} />
          <details className={styles.inlineDetails} style={{ marginTop: 10 }} open={isActive}>
            <summary className="small muted">脱敏尾部日志（最近 {(detail.tail_log || []).length} 行）</summary>
            <pre className={styles.captionTailLog} style={{ marginTop: 8 }}>
              {(detail.tail_log && detail.tail_log.length > 0)
                ? detail.tail_log.join('\n')
                : '暂无日志输出…'}
            </pre>
          </details>
        </Card>

        {/* Bottom: Checkpoint x Sample Prompt 2D Selection Matrix */}
        <Card
          icon={<Sparkles size={16} strokeWidth={1.6} aria-hidden />}
          title="Checkpoint × Sample Prompt 挑丹矩阵"
          aside={<span className="pill">{(detail.checkpoints || []).length} 个检查点</span>}
        >
          {ckptGroups.length === 0 ? (
            <div className={styles.emptyInline}>
              尚未收到已核验同步的检查点（训练到达保存周期或 Repair Studio 保存后自动出现）
            </div>
          ) : (
            <div className={styles.matrixGroupStack}>
              {ckptGroups.map((group) => (
                <div key={group.loraName} className={styles.matrixGroup}>
                  <div className={styles.matrixGroupTitle}>
                    <strong>LoRA 分组：{group.loraName}</strong>
                    <span className="muted small">{group.checkpoints.length} 个检查点</span>
                  </div>
                  <div className={styles.matrixScroll}>
                    <table className={styles.matrixTable}>
                      <thead>
                        <tr>
                          <th>检查点 / 来源</th>
                          {group.promptIndices.map((pIdx) => (
                            <th key={pIdx} title={samplePrompts[pIdx] || `Prompt #${pIdx + 1}`}>
                              Prompt #{pIdx + 1}
                            </th>
                          ))}
                          <th>操作</th>
                        </tr>
                      </thead>
                      <tbody>
                        {group.checkpoints.map((ckpt) => {
                          const sampleMap = new Map((ckpt.samples || []).map((s) => [s.prompt_index, s]));
                          return (
                            <tr key={ckpt.id}>
                              <td>
                                <div className={styles.ckptCellMeta}>
                                  <strong>{ckpt.epoch != null ? `Epoch ${ckpt.epoch}` : ckpt.filename}</strong>
                                  <div className={styles.pillRow}>
                                    <span className="pill">{checkpointOriginLabel(ckpt.artifact_origin)}</span>
                                    <span className="pill">{ckpt.state === 'promoted' ? '已入库' : ckpt.state}</span>
                                  </div>
                                  <span className="muted small">
                                    {ckpt.step != null ? `Step ${ckpt.step} · ` : ''}{formatBytesCompact(ckpt.size_bytes)}
                                  </span>
                                </div>
                              </td>
                              {group.promptIndices.map((pIdx) => {
                                const sample = sampleMap.get(pIdx);
                                const lbIndex = lightboxItems.findIndex(
                                  (item) => item.checkpointId === ckpt.id && item.promptIndex === pIdx,
                                );
                                return (
                                  <td key={pIdx}>
                                    {sample ? (
                                      <button
                                        type="button"
                                        className={styles.sampleThumbBtn}
                                        onClick={() => { if (lbIndex >= 0) setLightboxIdx(lbIndex); }}
                                        title="点击在灯箱中放大对比（支持 ← / → 切换）"
                                      >
                                        <img
                                          src={trainSampleThumbUrl(detail.id, ckpt.id, pIdx)}
                                          alt={`${ckpt.filename} Prompt ${pIdx + 1}`}
                                          loading="lazy"
                                        />
                                      </button>
                                    ) : (
                                      <span className="muted small">—</span>
                                    )}
                                  </td>
                                );
                              })}
                              <td>
                                <div className={styles.matrixRowActions}>
                                  {ckpt.state === 'promoted' ? (
                                    <>
                                      <span className={styles.promotedTag}><CheckCircle2 size={13} aria-hidden /> 已入库</span>
                                      {onTryLoraInCreate && (
                                        <button
                                          type="button"
                                          className="button secondary small"
                                          onClick={() => onTryLoraInCreate(ckpt.filename)}
                                        >
                                          去创作页试用 ↗
                                        </button>
                                      )}
                                    </>
                                  ) : ckpt.state === 'ready' ? (
                                    <button
                                      type="button"
                                      className="button small"
                                      onClick={() => openPromoteModal(ckpt)}
                                    >
                                      入库模型库
                                    </button>
                                  ) : null}
                                  {(ckpt.state === 'ready' || ckpt.state === 'promoted') && (
                                    <button
                                      type="button"
                                      className="button secondary small"
                                      onClick={() => onOpenFizgig({
                                        source_kind: 'checkpoint',
                                        id: ckpt.id,
                                        run_id: detail.id,
                                        arch: detail.arch,
                                        filename: ckpt.filename,
                                        size_bytes: ckpt.size_bytes ?? undefined,
                                      })}
                                    >
                                      送入 Repair Studio
                                    </button>
                                  )}
                                  {canResume && ckpt.epoch != null && ckpt.epoch === detail.latest_verified_state_epoch && (
                                    <button
                                      type="button"
                                      className="button ghost small"
                                      onClick={openResumeModal}
                                    >
                                      从此代续训
                                    </button>
                                  )}
                                </div>
                              </td>
                            </tr>
                          );
                        })}
                      </tbody>
                    </table>
                  </div>
                </div>
              ))}
            </div>
          )}

          {/* Opt-in Independent Cleanup Section (Default Unchecked) */}
          <div className={styles.cleanupBox}>
            <div className={styles.cleanupHead}>
              <Trash2 size={14} aria-hidden />
              <strong>独立清理中间产物（默认不勾选，绝不触碰已入库模型库权重与样图）</strong>
            </div>
            <div className={styles.cleanupChecks}>
              <label className={styles.checkRow}>
                <input type="checkbox" checked={cleanCkpts} onChange={(e) => setCleanCkpts(e.target.checked)} />
                <span className="small">清理未入库的中间检查点 `.safetensors`</span>
              </label>
              <label className={styles.checkRow}>
                <input type="checkbox" checked={cleanState} onChange={(e) => setCleanState(e.target.checked)} />
                <span className="small">清理未被续训引用的代际 `state/` 目录（清理后本任务将不可续训）</span>
              </label>
            </div>
            {cleanupError && (
              <div className={styles.errorBanner} role="alert">
                <AlertTriangle size={14} aria-hidden />
                <span>{cleanupError}</span>
              </div>
            )}
            <div>
              <button
                type="button"
                className="button secondary small"
                disabled={busyAction === 'cleanup' || (!cleanCkpts && !cleanState)}
                onClick={() => void handleCleanupArtifacts()}
              >
                {busyAction === 'cleanup' ? '正在清理…' : '执行独立清理'}
              </button>
            </div>
          </div>
        </Card>

        {/* Promote Checkpoint Modal */}
        {promoteTarget && (
          <div className={styles.modalBackdrop} role="presentation" onClick={() => { if (!busyAction) setPromoteTarget(null); }}>
            <section className={styles.modalCard} role="dialog" aria-modal="true" aria-label="入库模型库" onClick={(e) => e.stopPropagation()}>
              <h3>入库模型库（两段式仅复制 + 魔数/SHA-256 核验）</h3>
              <p className="muted small" style={{ margin: 0 }}>
                源检查点：{promoteTarget.filename}（{formatBytesCompact(promoteTarget.size_bytes)}）。入库仅复制到模型库 <code>loras</code> 目录，不会隐式删除原检查点。
              </p>
              <div className={styles.fieldGroup}>
                <label htmlFor="promote-display">展示名称</label>
                <input id="promote-display" type="text" value={promoteDisplayName} onChange={(e) => setPromoteDisplayName(e.target.value)} />
              </div>
              <div className={styles.fieldGroup}>
                <label htmlFor="promote-file">目标文件名（.safetensors）</label>
                <input id="promote-file" type="text" value={promoteFilename} onChange={(e) => setPromoteFilename(e.target.value)} />
              </div>
              <div className={styles.fieldGroup}>
                <label htmlFor="promote-triggers">触发词（逗号分隔，可选）</label>
                <input id="promote-triggers" type="text" value={promoteTriggers} onChange={(e) => setPromoteTriggers(e.target.value)} />
              </div>
              <div className={styles.modalActions}>
                <button type="button" className="button secondary small" disabled={Boolean(busyAction)} onClick={() => setPromoteTarget(null)}>取消</button>
                <button type="button" className="button small" disabled={busyAction === 'promote'} onClick={() => void handleConfirmPromote()}>
                  {busyAction === 'promote' ? '复制核验中…' : '确认入库模型库'}
                </button>
              </div>
            </section>
          </div>
        )}

        {/* Resume Run Modal */}
        {resumeModalOpen && (
          <div className={styles.modalBackdrop} role="presentation" onClick={() => { if (!busyAction) setResumeModalOpen(false); }}>
            <section className={styles.modalCard} role="dialog" aria-modal="true" aria-label="从代际状态续训" onClick={(e) => e.stopPropagation()}>
              <h3>从 Epoch {detail.latest_verified_state_epoch} 派生断点续训（{detail.arch.toUpperCase()}）</h3>
              <p className="muted small" style={{ margin: 0 }}>
                将复用冻结的 <code>manifest.json</code> 并通过 <code>--resume</code> 精准接续优化器与 RNG 状态；本次续训预计追加{' '}
                <strong>+{Math.max(1, resumeTargetEpochs - (detail.latest_verified_state_epoch ?? 0))} Epochs</strong>
                {detail.arch === 'krea2' || detail.arch === 'moss'
                  ? `（${detail.arch.toUpperCase()} 最低需要 ${minVramForArch(detail.arch)} GiB 显存，新机将自动重新预缓存特征并从断点续跑）`
                  : ''}
                ；提交时会在数据库事务内锁定源状态防止被误清理。
              </p>
              <div className={styles.formGrid2}>
                <div className={styles.fieldGroup}>
                  <label htmlFor="resume-epochs">目标总 Epoch（需 &gt; {detail.latest_verified_state_epoch}）</label>
                  <input
                    id="resume-epochs"
                    type="number"
                    min={(detail.latest_verified_state_epoch ?? 0) + 1}
                    max={200}
                    value={resumeTargetEpochs}
                    onChange={(e) => setResumeTargetEpochs(Number(e.target.value) || (detail.latest_verified_state_epoch ?? 0) + 4)}
                  />
                </div>
                <div className={styles.fieldGroup}>
                  <label htmlFor="resume-gpu">GPU 规格（≥ {minVramForArch(detail.arch)} GB）</label>
                  <select id="resume-gpu" value={resumeAccel} onChange={(e) => setResumeAccel(e.target.value)}>
                    {TRAIN_GPU_SPECS.map((g) => {
                      const tooSmall = g.vramGb < minVramForArch(detail.arch);
                      return (
                        <option key={g.accelerator} value={g.accelerator} disabled={tooSmall}>
                          {g.label}{tooSmall ? `（低于 ${minVramForArch(detail.arch)} GB 门槛）` : ''}
                        </option>
                      );
                    })}
                  </select>
                </div>
              </div>
              <div className={styles.formGrid2}>
                <div className={styles.fieldGroup}>
                  <label htmlFor="resume-account">Colab 计算账号（默认继承原任务）</label>
                  <select
                    id="resume-account"
                    value={encodeAccountSelectValue(resumeAccountId, resumeAccountStrategy, DEFAULT_GPU_ACCOUNT_STRATEGY)}
                    onChange={(e) => {
                      const decoded = decodeAccountSelectValue(e.target.value, DEFAULT_GPU_ACCOUNT_STRATEGY);
                      setResumeAccountId(decoded.accountId);
                      setResumeAccountStrategy(decoded.strategy);
                    }}
                  >
                    <AccountSelectOptions
                      accounts={accountItems}
                      eligibleCount={eligibleAccountCount}
                      selectedAccountId={resumeAccountId}
                      selectedStrategy={resumeAccountStrategy}
                      balances={balances}
                      forceShowAutoOption
                    />
                  </select>
                </div>
                <div className={styles.fieldGroup}>
                  <label htmlFor="resume-cu">本轮新增 CU 预算（可选）</label>
                  <input id="resume-cu" type="number" min={0.5} step={0.5} value={resumeCuBudget} onChange={(e) => setResumeCuBudget(e.target.value)} placeholder="留空继承原设定" />
                </div>
              </div>
              <div className={styles.fieldGroup}>
                <label>完成后策略</label>
                <div className={styles.radioRow}>
                  <label className={styles.radioChip} data-active={resumeRetMode === 'save' ? 'true' : undefined}>
                    <input type="radio" name="resume-ret" checked={resumeRetMode === 'save'} onChange={() => setResumeRetMode('save')} />
                    跑完即毁
                  </label>
                  <label className={styles.radioChip} data-active={resumeRetMode === 'retain' ? 'true' : undefined}>
                    <input type="radio" name="resume-ret" checked={resumeRetMode === 'retain'} onChange={() => setResumeRetMode('retain')} />
                    保留 {resumeRetMinutes}m
                  </label>
                </div>
                {resumeRetMode === 'retain' && (
                  <div className={styles.presetBtnRow} style={{ marginTop: 6 }}>
                    {[5, 15, 30, 60].map((m) => (
                      <button
                        key={m}
                        type="button"
                        className={resumeRetMinutes === m ? 'button small' : 'button secondary small'}
                        onClick={() => setResumeRetMinutes(m)}
                      >
                        {m}m
                      </button>
                    ))}
                  </div>
                )}
              </div>
              <div className={styles.modalActions}>
                <button type="button" className="button secondary small" disabled={Boolean(busyAction)} onClick={() => setResumeModalOpen(false)}>取消</button>
                <button type="button" className="button small" disabled={busyAction === 'resume'} onClick={() => void handleConfirmResume()}>
                  {busyAction === 'resume' ? '提交中…' : '确认发起续训'}
                </button>
              </div>
            </section>
          </div>
        )}

        {/* Sample Lightbox reusing GalleryViewer */}
        {activeLightbox && lightboxViewerAsset && (
          <div className={styles.modalBackdrop} role="presentation" onClick={() => setLightboxIdx(null)}>
            <section
              className={styles.lightboxDialog}
              role="dialog"
              aria-modal="true"
              aria-label="样图灯箱对比"
              onClick={(e) => e.stopPropagation()}
            >
              <Suspense fallback={<p className="muted small">正在加载灯箱…</p>}>
                <GalleryViewer
                  item={{ kind: 'native', asset: lightboxViewerAsset }}
                  workflows={[]}
                  navCount={lightboxItems.length}
                  navIndex={lightboxIdx ?? 0}
                  inlineViewer={false}
                  viewerJob={null}
                  viewerJobError=""
                  error=""
                  onStep={(delta) => {
                    setLightboxIdx((cur) => {
                      if (cur == null || lightboxItems.length === 0) return null;
                      return (cur + delta + lightboxItems.length) % lightboxItems.length;
                    });
                  }}
                  onClose={() => setLightboxIdx(null)}
                  onError={() => {}}
                  onToast={(msg, tone) => onToast?.(msg, tone)}
                />
              </Suspense>
            </section>
          </div>
        )}

        <ConfirmDialog
          open={confirmForceAbort}
          title="确认立即强停炼丹任务？"
          description="强停会跳过优雅存盘并直接销毁 Colab 运行时，当前未保存的 Epoch 进度将丢失（此前已核验上传的检查点与状态不受影响）。"
          confirmLabel="确认立即强停"
          danger
          busy={busyAction === 'force_abort'}
          onCancel={() => setConfirmForceAbort(false)}
          onConfirm={() => void handleStopRun('force_abort')}
        />
      </div>
    );
  }

  // ── Render: Run List View ─────────────────────────────────────────────────
  return (
    <div className={styles.sectionStack} data-train-runs-list>
      <div className={styles.sectionHeader}>
        <div>
          <h2>轻炼丹任务与产物库</h2>
          <p className="muted small" style={{ margin: '2px 0 0' }}>
            三层配方引导、冻结 manifest 可复现续训、在线 Loss 与 Checkpoint × Prompt 挑丹矩阵。
          </p>
        </div>
        <div className={styles.headerActions}>
          <button type="button" className="button ghost small" onClick={() => void loadRuns()}>
            <RefreshCw size={14} aria-hidden />
            刷新
          </button>
          <button
            type="button"
            className="button small"
            onClick={() => setViewMode('create')}
          >
            <Plus size={14} aria-hidden />
            新建轻炼丹
          </button>
        </div>
      </div>

      {loadingRuns ? (
        <p className="muted small" role="status">正在加载炼丹记录…</p>
      ) : runs.length === 0 ? (
        <div className={styles.placeholderCard}>
          <Flame size={28} strokeWidth={1.5} className="muted" aria-hidden />
          <strong>还没有炼丹任务记录</strong>
          <p className="muted small" style={{ maxWidth: 440, margin: 0 }}>
            先在数据集工作台准备好图片与标签，即可使用 Anima 配方一键发起轻炼丹，或在原生 Fizgig 工作台直接进行交互式修丹。
          </p>
          <div className={styles.headerActions}>
            <button type="button" className="button small" onClick={() => setViewMode('create')}>
              <Plus size={14} aria-hidden />
              发起首次轻炼丹
            </button>
            <button type="button" className="button secondary small" onClick={() => onOpenFizgig()}>
              <Terminal size={14} aria-hidden />
              启动原生 Fizgig
            </button>
          </div>
        </div>
      ) : (
        <div className={styles.runListGrid}>
          {runs.map((run) => {
            const ep = run.progress?.current_epoch ?? 0;
            const totalEp = run.progress?.total_epochs || Number((run.config as Record<string, unknown> | undefined)?.max_train_epochs || 0);
            const isAct = ACTIVE_RUN_STATES.has(run.state);
            return (
              <article
                key={run.id}
                className={styles.runCard}
                onClick={() => {
                  onSelectRunId(run.id);
                  setDetailLoading(true);
                  setViewMode('detail');
                  void loadRunDetail(run.id);
                }}
              >
                <div className={styles.runCardHead}>
                  <div className={styles.runCardTitle}>
                    <strong>{run.name}</strong>
                    <span className="pill">{run.arch.toUpperCase()}</span>
                    <span className="pill">{run.run_mode === 'fizgig_native' ? '原生 Fizgig' : '轻炼丹'}</span>
                  </div>
                  <span className="pill" data-active={isAct ? 'true' : undefined}>
                    {trainRunStateLabel(run.state)}
                  </span>
                </div>
                <div className={styles.runCardMeta}>
                  <span>GPU {extractSpecAccelerator(run.actual_spec || run.requested_spec)}</span>
                  {totalEp > 0 && <span>Epoch {ep}/{totalEp}</span>}
                  {run.latest_verified_state_epoch != null && <span>可续训代际 Ep {run.latest_verified_state_epoch}</span>}
                  <span>CU {(run.cu_spent ?? 0).toFixed(2)}</span>
                  <span className="muted">{formatDateTime(run.created_at)}</span>
                </div>
              </article>
            );
          })}
        </div>
      )}
    </div>
  );
}
