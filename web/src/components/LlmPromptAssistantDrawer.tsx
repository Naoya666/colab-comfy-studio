import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { createPortal } from 'react-dom';
import {
  AlertTriangle,
  BookmarkPlus,
  Bot,
  Check,
  Copy,
  History,
  ImagePlus,
  Images,
  Layers,
  Send,
  SlidersHorizontal,
  Sparkles,
  Square,
  Trash2,
  X,
} from 'lucide-react';
import {
  apiMessage,
  assetUrl,
  type GalleryAsset,
  type GpuWorkflow,
} from '../lib/gpu-api';
import {
  cancelLlmGeneration,
  deleteLlmGeneration,
  deleteLlmStagedImage,
  dryRunLlmPreset,
  evaluateBackfillCompatibility,
  getLlmConfig,
  getLlmGeneration,
  listLlmGenerations,
  listLlmPresets,
  presetUsesRawJson,
  resolveEffectiveTargetProvider,
  stageLlmImage,
  startLlmGeneration,
  subscribeLlmGenerationStream,
  type LlmAttachedImageInput,
  type LlmConfig,
  type LlmDryRunResult,
  type LlmGeneration,
  type LlmPreset,
  type LlmStreamSnapshot,
} from '../lib/llm-api';
import { extractClipboardFiles } from '../lib/clipboard-paste';
import { isAnyMossLayoutJson } from '../lib/moss-layout';
import { containsMixedPrompt, parseMultiPrompts } from '../lib/prompt-parser';
import { useBodyScrollLock } from '../lib/modal-scroll-lock';
import { formatDateTime, keyId } from '../lib/ui-helpers';
import { LlmPresetEditorModal } from './LlmPresetEditorModal';
import styles from '../gpu.module.css';
import llmStyles from './LlmAssistant.module.css';

interface AttachedItem {
  key: string;
  source: 'stage' | 'asset' | 'workflow_ref';
  stage_id?: string;
  asset_id?: string;
  label: string;
  thumbUrl: string;
}

export interface LlmBackfillPayload {
  mode: 'replace' | 'append' | 'merge_json';
  positive?: string;
  negative?: string;
  applyPositive: boolean;
  applyNegative: boolean;
  jsonText?: string;
}

export interface LlmPromptAssistantDrawerProps {
  open: boolean;
  workflow: GpuWorkflow | null;
  paramsSnapshot: Record<string, unknown>;
  currentPrompt: string;
  currentNegativePrompt: string;
  isJsonWorkflow: boolean;
  allowMossLayout?: boolean;
  jsonSchemaKeys?: string[];
  gallery: GalleryAsset[];
  initialAsset?: GalleryAsset | null;
  onClearInitialAsset?: () => void;
  onBackfill: (payload: LlmBackfillPayload) => boolean | void;
  onOpenBatchParser?: (rawText: string) => void;
  onSaveToPromptLibrary?: (positive: string, negative: string) => void;
  onOpenSettings?: () => void;
  onClose: () => void;
}

export function LlmPromptAssistantDrawer({
  open,
  workflow,
  paramsSnapshot,
  currentPrompt,
  currentNegativePrompt,
  isJsonWorkflow,
  allowMossLayout = false,
  jsonSchemaKeys,
  gallery,
  initialAsset,
  onClearInitialAsset,
  onBackfill,
  onOpenBatchParser,
  onSaveToPromptLibrary,
  onOpenSettings,
  onClose,
}: LlmPromptAssistantDrawerProps) {
  const [tab, setTab] = useState<'generate' | 'history'>('generate');
  const [config, setConfig] = useState<LlmConfig | null>(null);
  const [allPresets, setAllPresets] = useState<LlmPreset[]>([]);
  const [selectedPresetId, setSelectedPresetId] = useState<string>('builtin:creation_smart_expand');
  const [overrideProviderId, setOverrideProviderId] = useState<string>('');
  const [presetEditorOpen, setPresetEditorOpen] = useState(false);

  const [dryContext, setDryContext] = useState<LlmDryRunResult | null>(null);
  const [userInput, setUserInput] = useState('');
  const [attachments, setAttachments] = useState<AttachedItem[]>([]);
  const [uploadingImage, setUploadingImage] = useState(false);
  const [galleryPickerOpen, setGalleryPickerOpen] = useState(false);

  // Active generation & streaming state
  const [activeGen, setActiveGen] = useState<LlmGeneration | null>(null);
  const [streamState, setStreamState] = useState<'idle' | 'running' | 'completed' | 'cancelled' | 'failed'>('idle');
  const [streamThinking, setStreamThinking] = useState('');
  const [streamRaw, setStreamRaw] = useState('');
  const [editPositive, setEditPositive] = useState('');
  const [editNegative, setEditNegative] = useState('');
  const [applyPositive, setApplyPositive] = useState(true);
  const [applyNegative, setApplyNegative] = useState(true);
  const [followupInput, setFollowupInput] = useState('');
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState('');
  const [notice, setNotice] = useState('');

  // History tab
  const [historyItems, setHistoryItems] = useState<LlmGeneration[]>([]);
  const [historyLoading, setHistoryLoading] = useState(false);
  const [historySearch, setHistorySearch] = useState('');

  const unsubRef = useRef<(() => void) | null>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);

  useBodyScrollLock(open);

  useEffect(() => {
    if (!open || presetEditorOpen) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onClose();
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [open, presetEditorOpen, onClose]);

  const presets = useMemo(() => allPresets.filter((p) => p.scope === 'creation'), [allPresets]);

  const loadConfigAndPresets = useCallback(async (selectPreset?: string) => {
    try {
      const [cfg, fullList] = await Promise.all([getLlmConfig(), listLlmPresets()]);
      const creationList = fullList.filter((p) => p.scope === 'creation');
      setConfig(cfg);
      setAllPresets(fullList);
      if (selectPreset && creationList.some((p) => p.id === selectPreset)) {
        setSelectedPresetId(selectPreset);
      } else if (cfg.defaults.default_creation_preset_id && creationList.some((p) => p.id === cfg.defaults.default_creation_preset_id)) {
        setSelectedPresetId((cur) => (creationList.some((p) => p.id === cur) ? cur : cfg.defaults.default_creation_preset_id));
      }
    } catch (cause) {
      setError(apiMessage(cause));
    }
  }, []);

  useEffect(() => {
    if (!open) return;
    void loadConfigAndPresets();
  }, [open, loadConfigAndPresets]);

  // Refresh dry-run workflow context whenever drawer opens or workflow/preset changes
  useEffect(() => {
    if (!open) return;
    let alive = true;
    dryRunLlmPreset({
      preset_id: selectedPresetId,
      workflow_id: workflow?.id || null,
      params_snapshot: paramsSnapshot,
      current_prompt: currentPrompt,
      current_negative_prompt: currentNegativePrompt,
    })
      .then((res) => {
        if (alive) setDryContext(res);
      })
      .catch(() => {
        /* non-fatal preview */
      });
    return () => {
      alive = false;
    };
  }, [open, selectedPresetId, workflow?.id]);

  // Attach initialAsset when opened via 「发给提示词助手」
  useEffect(() => {
    if (!open || !initialAsset) return;
    setTab('generate');
    setAttachments((prev) => {
      if (prev.some((a) => a.asset_id === initialAsset.id)) return prev;
      const maxImgs = config?.defaults.max_attached_images ?? 4;
      if (prev.length >= maxImgs) return prev;
      return [
        ...prev,
        {
          key: `asset:${initialAsset.id}`,
          source: 'asset',
          asset_id: initialAsset.id,
          label: `图${prev.length + 1} · 作品参考`,
          thumbUrl: assetUrl(initialAsset, true),
        },
      ];
    });
    onClearInitialAsset?.();
  }, [open, initialAsset, config?.defaults.max_attached_images, onClearInitialAsset]);

  // Cleanup SSE on unmount
  useEffect(() => {
    return () => {
      unsubRef.current?.();
      unsubRef.current = null;
    };
  }, []);

  const loadHistory = useCallback(async () => {
    setHistoryLoading(true);
    try {
      const res = await listLlmGenerations({
        q: historySearch.trim() || null,
        limit: 60,
      });
      setHistoryItems(res.items);
    } catch (cause) {
      setError(apiMessage(cause));
    } finally {
      setHistoryLoading(false);
    }
  }, [historySearch]);

  useEffect(() => {
    if (open && tab === 'history') {
      void loadHistory();
    }
  }, [open, tab, loadHistory]);

  const selectedPreset = useMemo(
    () => presets.find((p) => p.id === selectedPresetId) || presets[0] || null,
    [presets, selectedPresetId],
  );

  const targetResolution = useMemo(
    () =>
      resolveEffectiveTargetProvider(config, {
        overrideProviderId: overrideProviderId || null,
        preset: selectedPreset,
        hasAttachedImages: attachments.length > 0,
      }),
    [config, overrideProviderId, selectedPreset, attachments.length],
  );

  const usesRawJson = useMemo(() => presetUsesRawJson(selectedPreset), [selectedPreset]);

  // Workflow reference slots that currently have an asset_id in paramsSnapshot
  const workflowRefOptions = useMemo(() => {
    const slots = dryContext?.effective_slots?.reference_slots || [];
    return slots
      .filter((s) => s.has_image && typeof paramsSnapshot[s.key] === 'string' && String(paramsSnapshot[s.key]).trim())
      .map((s) => {
        const assetId = String(paramsSnapshot[s.key]);
        const found = gallery.find((g) => g.id === assetId);
        return {
          key: s.key,
          label: s.label,
          assetId,
          thumbUrl: found ? assetUrl(found, true) : `/api/assets/${encodeURIComponent(assetId)}/thumbnail`,
        };
      });
  }, [dryContext, paramsSnapshot, gallery]);

  const hasEffectiveNegative = Boolean(dryContext?.effective_slots?.negative_effective);

  const backfillCompat = useMemo(() => {
    if (!activeGen) {
      return {
        canBackfill: true,
        isCrossWorkflow: false,
        allowNegative: hasEffectiveNegative,
        notice: '',
      };
    }
    return evaluateBackfillCompatibility(activeGen, {
      workflow_key: workflow?.workflow_key,
      workflow_version: workflow?.workflow_version,
      isJsonMode: isJsonWorkflow,
      allowMossLayout,
      hasEffectiveNegative,
      jsonSchemaKeys,
    });
  }, [activeGen, workflow?.workflow_key, workflow?.workflow_version, isJsonWorkflow, allowMossLayout, hasEffectiveNegative, jsonSchemaKeys]);

  useEffect(() => {
    setApplyNegative(backfillCompat.allowNegative && Boolean(editNegative.trim()));
  }, [backfillCompat.allowNegative, editNegative]);

  const isDualOutput =
    activeGen?.output_mode === 'dual'
    || (activeGen == null && dryContext?.resolved_output_mode === 'dual')
    || Boolean(editNegative.trim());
  const isJsonOutput = activeGen?.output_mode === 'workflow_json' || (!activeGen && isJsonWorkflow);
  const isMossLayoutOutput = Boolean(
    isJsonOutput && allowMossLayout && !isJsonWorkflow && isAnyMossLayoutJson(activeGen?.parsed?.json_output ?? editPositive),
  );
  const batchParsePreview = useMemo(() => {
    if (!open || isJsonOutput || isMossLayoutOutput) {
      return { count: 0, hasMixed: false, sourceText: '' };
    }
    const rawTrimmed = streamRaw.trim();
    const editTrimmed = editPositive.trim();
    if (!rawTrimmed && !editTrimmed) {
      return { count: 0, hasMixed: false, sourceText: '' };
    }
    const rawItems = rawTrimmed ? parseMultiPrompts(rawTrimmed) : [];
    const editItems = editTrimmed ? parseMultiPrompts(editTrimmed) : [];
    const useRaw = rawItems.length > editItems.length || (!editTrimmed && Boolean(rawTrimmed));
    const sourceText = useRaw ? rawTrimmed : editTrimmed;
    const count = useRaw ? rawItems.length : editItems.length;
    const hasMixed = containsMixedPrompt(sourceText);
    return { count, hasMixed, sourceText };
  }, [open, isJsonOutput, isMossLayoutOutput, streamRaw, editPositive]);

  if (!open) return null;

  const maxImages = config?.defaults.max_attached_images ?? 4;

  async function handleAddFiles(files: FileList | File[]) {
    if (uploadingImage) return;
    const arr = Array.from(files).filter((f) => f.type.startsWith('image/'));
    if (!arr.length) return;
    if (attachments.length >= maxImages) {
      setError(`单次最多附带 ${maxImages} 张图片。`);
      return;
    }
    setUploadingImage(true);
    setError('');
    try {
      const remaining = maxImages - attachments.length;
      for (const file of arr.slice(0, remaining)) {
        const staged = await stageLlmImage(file);
        setAttachments((prev) => [
          ...prev,
          {
            key: `stage:${staged.stage_id}`,
            source: 'stage',
            stage_id: staged.stage_id,
            label: `图${prev.length + 1} · 临时附图`,
            thumbUrl: staged.thumbnail,
          },
        ]);
      }
    } catch (cause) {
      setError(apiMessage(cause));
    } finally {
      setUploadingImage(false);
    }
  }

  async function handleRemoveAttachment(item: AttachedItem) {
    setAttachments((prev) => prev.filter((a) => a.key !== item.key));
    if (item.source === 'stage' && item.stage_id) {
      await deleteLlmStagedImage(item.stage_id).catch(() => undefined);
    }
  }

  function toggleWorkflowRef(refItem: { key: string; label: string; assetId: string; thumbUrl: string }) {
    const k = `wfref:${refItem.key}`;
    setAttachments((prev) => {
      if (prev.some((a) => a.key === k)) {
        return prev.filter((a) => a.key !== k);
      }
      if (prev.length >= maxImages) {
        setError(`单次最多附带 ${maxImages} 张图片。`);
        return prev;
      }
      return [
        ...prev,
        {
          key: k,
          source: 'workflow_ref',
          asset_id: refItem.assetId,
          label: `图${prev.length + 1} · 工作流${refItem.label}`,
          thumbUrl: refItem.thumbUrl,
        },
      ];
    });
  }

  function addGalleryAsset(asset: GalleryAsset) {
    setAttachments((prev) => {
      if (prev.some((a) => a.asset_id === asset.id)) return prev;
      if (prev.length >= maxImages) {
        setError(`单次最多附带 ${maxImages} 张图片。`);
        return prev;
      }
      return [
        ...prev,
        {
          key: `asset:${asset.id}`,
          source: 'asset',
          asset_id: asset.id,
          label: `图${prev.length + 1} · 作品库`,
          thumbUrl: assetUrl(asset, true),
        },
      ];
    });
    setGalleryPickerOpen(false);
  }

  function applySnapshotToUi(snap: LlmStreamSnapshot, genMeta?: LlmGeneration | null) {
    setStreamState(snap.state);
    setStreamThinking(snap.thinking || '');
    setStreamRaw(snap.raw_output || '');
    if (snap.parsed) {
      setEditPositive(snap.parsed.positive || '');
      setEditNegative(snap.parsed.negative || '');
    }
    if (snap.state === 'failed' && snap.error_message) {
      setError(snap.error_message);
    }
    setActiveGen((prev) => {
      const base = genMeta ?? prev;
      if (!base) return prev;
      return {
        ...base,
        state: snap.state,
        thinking: snap.thinking,
        raw_output: snap.raw_output,
        parsed: snap.parsed || base.parsed,
        usage: snap.usage ?? base.usage,
        truncated: snap.truncated,
        duration_ms: snap.duration_ms || base.duration_ms,
        error_code: snap.error_code,
        error_message: snap.error_message,
        warnings: snap.warnings || base.warnings,
      };
    });
  }

  async function submitGeneration(isFollowup: boolean) {
    if (submitting || streamState === 'running') return;
    const promptInput = isFollowup ? followupInput.trim() : userInput.trim();
    if (!promptInput && !attachments.length && !currentPrompt.trim()) {
      setError('请输入你的想法、微调指令或附带参考图。');
      return;
    }
    if (!targetResolution.provider || !targetResolution.model || targetResolution.reason) {
      setError(targetResolution.reason || '请先配置可用的 LLM 渠道。');
      return;
    }

    setSubmitting(true);
    setError('');
    setNotice('');
    unsubRef.current?.();
    unsubRef.current = null;

    const attachedPayload: LlmAttachedImageInput[] = attachments.map((a, i) => ({
      source: a.source,
      stage_id: a.stage_id ?? null,
      asset_id: a.asset_id ?? null,
      label: a.label || `图${i + 1}`,
    }));

    const isJsonOutput = activeGen?.output_mode === 'workflow_json' || isJsonWorkflow;
    const idempotencyKey = keyId();

    try {
      const res = await startLlmGeneration(
        {
          workflow_id: workflow?.id || null,
          params_snapshot: paramsSnapshot,
          preset_id: selectedPresetId,
          provider_id: targetResolution.provider.id,
          model_override: selectedPreset?.model_override || null,
          expected_provider_id: targetResolution.provider.id,
          expected_provider_version: targetResolution.provider.version,
          expected_target: targetResolution.provider.canonical_target,
          expected_model: targetResolution.model,
          user_input: promptInput,
          current_prompt: currentPrompt,
          current_negative_prompt: currentNegativePrompt,
          attached_images: attachedPayload,
          ...(isFollowup && activeGen
            ? {
                parent_generation_id: activeGen.id,
                ...(isJsonOutput
                  ? { draft_json: editPositive }
                  : {
                      draft_positive: editPositive,
                      draft_negative: editNegative,
                    }),
              }
            : {}),
        },
        idempotencyKey,
      );

      // Clear staged attachments once bound to this generation
      setAttachments((prev) => prev.filter((a) => a.source !== 'stage'));
      if (isFollowup) setFollowupInput('');

      setActiveGen(res.generation);
      setStreamState(res.state);
      setStreamThinking(res.generation.thinking || '');
      setStreamRaw(res.generation.raw_output || '');
      setEditPositive(res.generation.parsed?.positive || '');
      setEditNegative(res.generation.parsed?.negative || '');

      attachGenerationStream(res.generation_id, res.generation);
    } catch (cause) {
      setError(apiMessage(cause));
    } finally {
      setSubmitting(false);
    }
  }

  function attachGenerationStream(generationId: string, baseGen: LlmGeneration, initialAfterSeq?: number | null) {
    unsubRef.current?.();
    unsubRef.current = subscribeLlmGenerationStream(
      generationId,
      {
        onSnapshot: (snap) => {
          applySnapshotToUi(snap, baseGen);
        },
        onThinkingDelta: (delta) => {
          setStreamThinking((prev) => prev + delta);
        },
        onContentDelta: (delta) => {
          setStreamRaw((prev) => prev + delta);
        },
        onTerminal: (_ev, snap) => {
          applySnapshotToUi(snap, baseGen);
          unsubRef.current = null;
        },
        onConnectionError: (err) => {
          setError(`流式连接中断（后台仍将继续运行落库）：${err.message}`);
          void getLlmGeneration(generationId)
            .then((fresh) => {
              setActiveGen(fresh);
              setStreamState(fresh.state);
              setStreamThinking(fresh.thinking || '');
              setStreamRaw(fresh.raw_output || '');
              setEditPositive(fresh.parsed?.positive || '');
              setEditNegative(fresh.parsed?.negative || '');
            })
            .catch(() => undefined);
        },
      },
      { initialAfterSeq },
    );
  }

  async function handleStop() {
    if (!activeGen) return;
    try {
      const stopped = await cancelLlmGeneration(activeGen.id);
      unsubRef.current?.();
      unsubRef.current = null;
      setActiveGen(stopped);
      setStreamState(stopped.state);
      setStreamThinking(stopped.thinking || '');
      setStreamRaw(stopped.raw_output || '');
      setEditPositive(stopped.parsed?.positive || '');
      setEditNegative(stopped.parsed?.negative || '');
      setNotice('已停止生成，已接收的部分内容已保留。');
    } catch (cause) {
      setError(apiMessage(cause));
    }
  }

  async function openHistoryRecord(item: LlmGeneration) {
    setError('');
    setNotice('');
    unsubRef.current?.();
    unsubRef.current = null;
    try {
      const detail = await getLlmGeneration(item.id);
      setActiveGen(detail);
      setStreamState(detail.state);
      setStreamThinking(detail.thinking || '');
      setStreamRaw(detail.raw_output || '');
      setEditPositive(detail.parsed?.positive || '');
      setEditNegative(detail.parsed?.negative || '');
      setTab('generate');
      if (detail.state === 'running') {
        attachGenerationStream(detail.id, detail, detail.last_seq ?? null);
      }
    } catch (cause) {
      setError(apiMessage(cause));
    }
  }

  async function handleDeleteHistory(item: LlmGeneration, e: React.MouseEvent) {
    e.stopPropagation();
    try {
      await deleteLlmGeneration(item.id);
      setHistoryItems((prev) => prev.filter((x) => x.id !== item.id));
    } catch (cause) {
      setError(apiMessage(cause));
    }
  }

  function handleBackfillClick(mode: 'replace' | 'append' | 'merge_json') {
    if (!backfillCompat.canBackfill) {
      setError(backfillCompat.notice || '当前产出与工作流格式不兼容，请复制或手工编辑。');
      return;
    }
    const isJson = activeGen?.output_mode === 'workflow_json' || isJsonWorkflow;
    const applied = onBackfill({
      mode,
      positive: editPositive,
      negative: editNegative,
      applyPositive,
      applyNegative: applyNegative && backfillCompat.allowNegative,
      jsonText: isJson ? editPositive : undefined,
    });
    if (applied === false) return;
    setNotice(mode === 'replace' ? '已替换回填到创作表单。' : mode === 'merge_json' ? '已合并合法字段到 JSON 表单。' : '已追加到创作表单。');
  }

  async function handleCopyText(text: string) {
    try {
      await navigator.clipboard.writeText(text);
      setNotice('已复制到剪贴板。');
    } catch {
      setError('复制失败，请手动选中复制。');
    }
  }

  const imageAssets = gallery.filter((a) => a.mime.startsWith('image/') && a.local_offloaded !== true);

  const drawerNode = (
    <div className={llmStyles.drawerBackdrop} role="presentation" onClick={onClose}>
      <aside
        className={llmStyles.drawerPanel}
        role="dialog"
        aria-modal="true"
        aria-label="AI 提示词助手"
        onClick={(e) => e.stopPropagation()}
      >
        {/* 顶栏 */}
        <div className={llmStyles.drawerHeader}>
          <div className={llmStyles.drawerHeaderTitle}>
            <Sparkles size={18} strokeWidth={1.7} aria-hidden />
            <h2>AI 提示词助手</h2>
            <div style={{ display: 'flex', gap: 4 }}>
              <button
                type="button"
                className={tab === 'generate' ? 'button small' : 'button ghost small'}
                onClick={() => setTab('generate')}
              >
                生成
              </button>
              <button
                type="button"
                className={tab === 'history' ? 'button small' : 'button ghost small'}
                onClick={() => setTab('history')}
              >
                <History size={13} aria-hidden />
                历史记录
              </button>
            </div>
          </div>
          <button type="button" className={styles.iconGhost} aria-label="关闭" onClick={onClose}>
            <X size={18} aria-hidden />
          </button>
        </div>

        <div className={llmStyles.drawerBody}>
          {error && <p className="status error" role="alert">{error}</p>}
          {notice && <p className="status ok" role="status">{notice}</p>}

          {tab === 'generate' ? (
            <>
              {/* 预设与渠道覆写 */}
              <div className={llmStyles.toolbarRow}>
                <select
                  aria-label="提示词预设"
                  className={llmStyles.presetSelect}
                  value={selectedPresetId}
                  onChange={(e) => setSelectedPresetId(e.target.value)}
                >
                  {presets.map((p) => (
                    <option key={p.id} value={p.id}>
                      {p.readonly ? '★ ' : ''}{p.name}
                    </option>
                  ))}
                </select>
                <button
                  type="button"
                  className="button secondary small"
                  onClick={() => setPresetEditorOpen(true)}
                >
                  <SlidersHorizontal size={13} aria-hidden />
                  编辑预设
                </button>
                <select
                  aria-label="渠道覆写"
                  className={llmStyles.channelSelect}
                  value={overrideProviderId}
                  onChange={(e) => setOverrideProviderId(e.target.value)}
                >
                  <option value="">自动渠道（默认）</option>
                  {(config?.providers || [])
                    .filter((p) => p.state === 'enabled')
                    .map((p) => (
                      <option key={p.id} value={p.id}>
                        {p.name}{p.supports_vision ? ' · 视觉' : ''}
                      </option>
                    ))}
                </select>
              </div>

              {/* 工作流上下文折叠条 */}
              <details className={llmStyles.contextBar}>
                <summary className={llmStyles.contextSummary}>
                  <Bot size={14} aria-hidden />
                  <strong>工作流上下文</strong>
                  {workflow ? (
                    <>
                      <span className="pill">{workflow.workflow_key}</span>
                      <span className="pill">方言：{dryContext?.dialect || 'auto'}</span>
                      <span className="pill">
                        输出：
                        {dryContext?.resolved_output_mode === 'workflow_json'
                          ? '结构化 JSON'
                          : dryContext?.resolved_output_mode === 'dual'
                            ? '正向 + 负向'
                            : '仅正向'}
                      </span>
                      {dryContext && !dryContext.effective_slots.negative_effective && (
                        <span className="pill">
                          负向已关闭（{dryContext.effective_slots.negative_disabled_reason === 'low_cfg' ? '低 CFG' : '无负向槽'}）
                        </span>
                      )}
                    </>
                  ) : (
                    <span className="muted">未绑定具体工作流</span>
                  )}
                </summary>
                {dryContext && (
                  <pre className={llmStyles.contextPre}>{dryContext.workflow_context}</pre>
                )}
              </details>

              {/* 指令输入与自由附图区 */}
              <div style={{ display: 'grid', gap: 8 }}>
                <textarea
                  rows={3}
                  placeholder="输入你的画面想法、扩写需求或改词指令（支持 Ctrl+V 直接粘贴参考图或刚生成的问题图）…"
                  value={userInput}
                  onChange={(e) => setUserInput(e.target.value)}
                  onPaste={(e) => {
                    const files = extractClipboardFiles(e.clipboardData).filter((f) => f.type.startsWith('image/'));
                    if (files.length) {
                      e.preventDefault();
                      void handleAddFiles(files);
                    }
                  }}
                />

                {/* 附图操作栏 */}
                <div className={llmStyles.toolbarRow}>
                  <button
                    type="button"
                    className="button secondary small"
                    disabled={uploadingImage || attachments.length >= maxImages}
                    onClick={() => fileInputRef.current?.click()}
                  >
                    <ImagePlus size={14} aria-hidden />
                    {uploadingImage ? '处理图片中…' : `上传/粘贴附图 (${attachments.length}/${maxImages})`}
                  </button>
                  <input
                    ref={fileInputRef}
                    type="file"
                    accept="image/png,image/jpeg,image/webp,image/gif,image/bmp"
                    multiple
                    hidden
                    onChange={(e) => {
                      if (e.target.files?.length) void handleAddFiles(e.target.files);
                      e.currentTarget.value = '';
                    }}
                  />
                  {imageAssets.length > 0 && (
                    <button
                      type="button"
                      className="button secondary small"
                      disabled={attachments.length >= maxImages}
                      onClick={() => setGalleryPickerOpen((v) => !v)}
                    >
                      <Images size={14} aria-hidden />
                      从作品库选图
                    </button>
                  )}
                  {workflowRefOptions.map((refItem) => {
                    const active = attachments.some((a) => a.key === `wfref:${refItem.key}`);
                    return (
                      <button
                        key={refItem.key}
                        type="button"
                        className={active ? 'button small' : 'button ghost small'}
                        onClick={() => toggleWorkflowRef(refItem)}
                      >
                        {active && <Check size={12} aria-hidden />}
                        附带工作流「{refItem.label}」
                      </button>
                    );
                  })}
                </div>

                {/* 作品库快捷选图面板 */}
                {galleryPickerOpen && (
                  <div className={llmStyles.resultCard}>
                    <div className={llmStyles.toolbarRow} style={{ justifyContent: 'space-between' }}>
                      <span className="small muted">选择作品作为 AI 看图参考（绝不修改工作流参考槽位）：</span>
                      <button type="button" className="button ghost small" onClick={() => setGalleryPickerOpen(false)}>关闭</button>
                    </div>
                    <div className={llmStyles.galleryPickerGrid}>
                      {imageAssets.slice(0, 30).map((asset) => (
                        <button
                          key={asset.id}
                          type="button"
                          className={llmStyles.galleryPickBtn}
                          title={asset.filename || asset.id}
                          onClick={() => addGalleryAsset(asset)}
                        >
                          <img src={assetUrl(asset, true)} alt="" loading="lazy" />
                        </button>
                      ))}
                    </div>
                  </div>
                )}

                {/* 已附带图片条 */}
                {attachments.length > 0 && (
                  <div className={llmStyles.attachStrip}>
                    {attachments.map((item) => (
                      <div key={item.key} className={llmStyles.attachChip}>
                        <img className={llmStyles.attachThumb} src={item.thumbUrl} alt="" />
                        <span>{item.label}</span>
                        <button
                          type="button"
                          className={styles.iconGhost}
                          style={{ padding: 2 }}
                          aria-label={`移除 ${item.label}`}
                          onClick={() => void handleRemoveAttachment(item)}
                        >
                          <X size={13} aria-hidden />
                        </button>
                      </div>
                    ))}
                  </div>
                )}
              </div>

              {/* 发送目标明示条 + 提交按钮 */}
              <div className={llmStyles.targetBanner}>
                <div className={llmStyles.targetBadges}>
                  {targetResolution.provider ? (
                    <>
                      <span className="pill solid">
                        发送至：{targetResolution.provider.name} · {targetResolution.model}
                      </span>
                      <span className="pill">
                        附带：{attachments.length > 0 ? `${attachments.length} 张图 + ` : ''}工作流摘要
                      </span>
                      {targetResolution.autoSwitchedToVision && (
                        <span className="pill">因附图已自动切至视觉渠道</span>
                      )}
                      {usesRawJson && (
                        <span className="pill">含完整工作流 JSON</span>
                      )}
                    </>
                  ) : (
                    <span className="muted small">
                      {targetResolution.reason || '尚未配置 LLM 渠道'}
                      {onOpenSettings && (
                        <>
                          {' '}
                          <button type="button" className={styles.linkButton} onClick={onOpenSettings}>
                            前往设置配置
                          </button>
                        </>
                      )}
                    </span>
                  )}
                </div>

                {streamState === 'running' ? (
                  <button type="button" className="button danger small" onClick={() => void handleStop()}>
                    <Square size={13} aria-hidden />
                    停止生成
                  </button>
                ) : (
                  <button
                    type="button"
                    className="button small"
                    disabled={submitting || !targetResolution.provider || Boolean(targetResolution.reason)}
                    onClick={() => void submitGeneration(false)}
                  >
                    <Send size={13} aria-hidden />
                    {submitting ? '提交中…' : '生成提示词'}
                  </button>
                )}
              </div>

              {/* 流式输出与回填预览区 */}
              {(activeGen || streamState !== 'idle') && (
                <div className={llmStyles.resultCard}>
                  <div className={llmStyles.toolbarRow} style={{ justifyContent: 'space-between' }}>
                    <div className={llmStyles.targetBadges}>
                      <strong className="small">
                        {streamState === 'running'
                          ? '正在流式生成（关闭页面后台仍会落库）…'
                          : streamState === 'completed'
                            ? '生成完成'
                            : streamState === 'cancelled'
                              ? '已停止（保留部分结果）'
                              : '生成中断 / 失败'}
                      </strong>
                      {activeGen?.duration_ms ? <span className="pill">{(activeGen.duration_ms / 1000).toFixed(1)}s</span> : null}
                      {activeGen?.usage?.total_tokens ? (
                        <span className="pill">
                          Tokens: {activeGen.usage.total_tokens}
                          {activeGen.usage.prompt_tokens != null ? ` (${activeGen.usage.prompt_tokens}+${activeGen.usage.completion_tokens ?? 0})` : ''}
                        </span>
                      ) : null}
                      {activeGen?.truncated && <span className="pill">已触发 128 KiB 截断保护</span>}
                    </div>
                    {activeGen && (
                      <button
                        type="button"
                        className="button ghost small"
                        onClick={() => void handleCopyText(editPositive || streamRaw)}
                      >
                        <Copy size={13} aria-hidden />复制
                      </button>
                    )}
                  </div>

                  {activeGen?.warnings && activeGen.warnings.length > 0 && (
                    <p className="status warn small">{activeGen.warnings.join(' ')}</p>
                  )}

                  {streamThinking && (
                    <details className={llmStyles.thinkingBox}>
                      <summary style={{ cursor: 'pointer' }}>思考过程（{streamThinking.length} 字）</summary>
                      <pre className={llmStyles.contextPre}>{streamThinking}</pre>
                    </details>
                  )}

                  {streamState === 'running' ? (
                    <pre className={llmStyles.contextPre} style={{ maxHeight: 300 }}>
                      {streamRaw || '等待模型输出首字…'}
                    </pre>
                  ) : (
                    <>
                      {activeGen?.parsed?.parse_warning && (
                        <p className="status warn small">{activeGen.parsed.parse_warning}</p>
                      )}
                      {activeGen?.parsed?.json_schema_warnings && activeGen.parsed.json_schema_warnings.length > 0 && (
                        <div className="status warn small" role="status">
                          <div style={{ display: 'flex', alignItems: 'center', gap: 5, fontWeight: 600 }}>
                            <AlertTriangle size={14} aria-hidden />JSON Schema 校验提示：
                          </div>
                          <ul style={{ margin: '4px 0 0 18px', padding: 0 }}>
                            {activeGen.parsed.json_schema_warnings.map((w, i) => <li key={i}>{w}</li>)}
                          </ul>
                        </div>
                      )}
                      {backfillCompat.notice && (
                        <p className={backfillCompat.canBackfill ? 'status warn small' : 'status error small'}>
                          {backfillCompat.notice}
                        </p>
                      )}

                      <div className="field">
                        <label style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
                          <input
                            type="checkbox"
                            checked={applyPositive}
                            onChange={(e) => setApplyPositive(e.target.checked)}
                          />
                          {isJsonOutput ? '结构化 JSON 产出（可直接编辑修正）' : '正向提示词（可直接微调后回填或追问）'}
                        </label>
                        <textarea
                          className={llmStyles.resultTextarea}
                          rows={isJsonOutput ? 8 : 5}
                          value={editPositive}
                          onChange={(e) => setEditPositive(e.target.value)}
                        />
                      </div>

                      {!isJsonOutput && isDualOutput && (
                        <div className="field">
                          <label style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
                            <input
                              type="checkbox"
                              checked={applyNegative && backfillCompat.allowNegative}
                              disabled={!backfillCompat.allowNegative}
                              onChange={(e) => setApplyNegative(e.target.checked)}
                            />
                            负向提示词{!backfillCompat.allowNegative ? '（当前工作流无有效负向槽，回填已禁用）' : ''}
                          </label>
                          <textarea
                            className={llmStyles.resultTextarea}
                            style={{ minHeight: 72 }}
                            rows={3}
                            value={editNegative}
                            onChange={(e) => setEditNegative(e.target.value)}
                          />
                        </div>
                      )}

                      <details className="foldable">
                        <summary className="small muted">查看模型原始输出（{streamRaw.length} 字）</summary>
                        <pre className={llmStyles.contextPre}>{streamRaw}</pre>
                      </details>

                      {/* 回填与存库动作 */}
                      <div className={llmStyles.toolbarRow}>
                        {isMossLayoutOutput ? (
                          <button
                            type="button"
                            className="button small"
                            disabled={!backfillCompat.canBackfill || !editPositive.trim()}
                            onClick={() => handleBackfillClick('replace')}
                          >
                            套用为 MOSS 坐标排版
                          </button>
                        ) : isJsonOutput ? (
                          <>
                            <button
                              type="button"
                              className="button small"
                              disabled={!backfillCompat.canBackfill || !editPositive.trim()}
                              onClick={() => handleBackfillClick('merge_json')}
                            >
                              合并合法字段到 JSON
                            </button>
                            <button
                              type="button"
                              className="button secondary small"
                              disabled={!backfillCompat.canBackfill || !editPositive.trim()}
                              onClick={() => handleBackfillClick('replace')}
                            >
                              整体替换 JSON
                            </button>
                          </>
                        ) : (
                          <>
                            {onOpenBatchParser && batchParsePreview.count >= 2 && (
                              <button
                                type="button"
                                className="button small"
                                onClick={() => onOpenBatchParser(batchParsePreview.sourceText)}
                              >
                                <Layers size={13} aria-hidden />
                                解析为批量任务（{batchParsePreview.count} 镜）
                              </button>
                            )}
                            <button
                              type="button"
                              className={onOpenBatchParser && batchParsePreview.count >= 2 ? 'button secondary small' : 'button small'}
                              disabled={!backfillCompat.canBackfill || (!applyPositive && !applyNegative)}
                              onClick={() => handleBackfillClick('replace')}
                            >
                              替换回填表单
                            </button>
                            <button
                              type="button"
                              className="button secondary small"
                              disabled={!backfillCompat.canBackfill || (!applyPositive && !applyNegative)}
                              onClick={() => handleBackfillClick('append')}
                            >
                              追加到表单
                            </button>
                            {onOpenBatchParser && batchParsePreview.count < 2 && batchParsePreview.sourceText && (
                              <button
                                type="button"
                                className="button secondary small"
                                title="将回复送入混排分镜解析器，提取参数或微调后提交"
                                onClick={() => onOpenBatchParser(batchParsePreview.sourceText)}
                              >
                                <Layers size={13} aria-hidden />
                                {batchParsePreview.hasMixed ? '解析混排参数' : '分镜 / 批量解析'}
                              </button>
                            )}
                          </>
                        )}
                        {onSaveToPromptLibrary && !isJsonOutput && editPositive.trim() && (
                          <button
                            type="button"
                            className="button ghost small"
                            onClick={() => onSaveToPromptLibrary(editPositive, editNegative)}
                          >
                            <BookmarkPlus size={13} aria-hidden />
                            存入提示词库
                          </button>
                        )}
                      </div>

                      {/* 快捷追问改词栏 */}
                      <div className={llmStyles.followupRow}>
                        <input
                          value={followupInput}
                          placeholder="基于上方编辑框当前内容追问微调，例如：把色调改成冷蓝雨夜、保留人物服装…"
                          onChange={(e) => setFollowupInput(e.target.value)}
                          onKeyDown={(e) => {
                            if (e.key === 'Enter' && !e.shiftKey && followupInput.trim()) {
                              e.preventDefault();
                              void submitGeneration(true);
                            }
                          }}
                        />
                        <button
                          type="button"
                          className="button secondary small"
                          disabled={submitting || !followupInput.trim() || !targetResolution.provider}
                          onClick={() => void submitGeneration(true)}
                        >
                          基于此结果微调
                        </button>
                      </div>
                    </>
                  )}
                </div>
              )}
            </>
          ) : (
            /* 历史记录 Tab */
            <div style={{ display: 'grid', gap: 10 }}>
              <div className={llmStyles.toolbarRow}>
                <input
                  style={{ flex: 1, minWidth: 160 }}
                  value={historySearch}
                  placeholder="搜索历史输入、提示词或模型…"
                  onChange={(e) => setHistorySearch(e.target.value)}
                />
              </div>

              {historyLoading ? (
                <p className="muted small">正在加载历史记录…</p>
              ) : historyItems.length === 0 ? (
                <p className="muted small">暂无提示词助手历史记录。</p>
              ) : (
                <div className={llmStyles.historyList}>
                  {historyItems.map((item) => (
                    <div key={item.id} className={llmStyles.historyItem} onClick={() => void openHistoryRecord(item)}>
                      <div className={llmStyles.historyMeta}>
                        <div className={llmStyles.targetBadges}>
                          <span className={item.state === 'completed' ? 'pill solid' : 'pill'}>
                            {item.state === 'completed' ? '完成' : item.state === 'running' ? '生成中' : item.state === 'cancelled' ? '已停止' : '失败'}
                          </span>
                          <span className="pill">{item.preset_name}</span>
                          {item.workflow_key && <span className="pill">{item.workflow_key}</span>}
                          <span className="muted">{item.model}</span>
                        </div>
                        <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
                          <span className="muted">{formatDateTime(item.created_at ?? undefined)}</span>
                          {item.state !== 'running' && (
                            <button
                              type="button"
                              className={styles.iconGhost}
                              style={{ padding: 2 }}
                              aria-label="删除历史"
                              onClick={(e) => void handleDeleteHistory(item, e)}
                            >
                              <Trash2 size={13} aria-hidden />
                            </button>
                          )}
                        </div>
                      </div>
                      {item.user_input && (
                        <div className="muted small">指令：{item.user_input}</div>
                      )}
                      <div className={llmStyles.historySnippet}>
                        {item.parsed?.positive || item.error_message || '（无文本输出）'}
                      </div>
                      {item.attached_images.length > 0 && (
                        <div className={llmStyles.attachStrip}>
                          {item.attached_images.map((img) =>
                            img.thumb_url ? (
                              <img key={img.index} className={llmStyles.attachThumb} src={img.thumb_url} alt={img.label} />
                            ) : null,
                          )}
                        </div>
                      )}
                    </div>
                  ))}
                </div>
              )}
            </div>
          )}
        </div>
      </aside>
    </div>
  );

  return (
    <>
      {typeof document !== 'undefined' ? createPortal(drawerNode, document.body) : drawerNode}
      <LlmPresetEditorModal
        open={presetEditorOpen}
        presets={allPresets}
        providers={config?.providers || []}
        initialPresetId={selectedPresetId}
        defaultScope="creation"
        contextSnapshot={{
          workflow_id: workflow?.id || null,
          params_snapshot: paramsSnapshot,
          current_prompt: currentPrompt,
          current_negative_prompt: currentNegativePrompt,
          user_input: userInput,
        }}
        onPresetsChanged={async (nextId) => {
          await loadConfigAndPresets(nextId);
        }}
        onClose={() => setPresetEditorOpen(false)}
      />
    </>
  );
}
