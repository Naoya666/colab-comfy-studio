import { useEffect, useMemo, useRef, useState } from 'react';
import { createPortal } from 'react-dom';
import {
  AlertTriangle,
  ArrowLeft,
  ArrowRight,
  CheckSquare,
  ChevronDown,
  ChevronUp,
  ClipboardPaste,
  Layers,
  Loader2,
  Play,
  RotateCcw,
  Shuffle,
  SlidersHorizontal,
  Trash2,
  X,
} from 'lucide-react';
import type { NativeFormField } from '../lib/native-create-api';
import {
  ASPECT_RATIOS,
  MOSS_VARIANT_PRESETS,
  RESOLUTION_TIERS,
  SAMPLER_OPTIONS,
  SCHEDULER_OPTIONS,
  applyParamEdit,
  applySizePresetEdit,
  buildBatchSubmissions,
  clampBatchCount,
  detectImageTierAndRatio,
  getMossParamWarnings,
  hasDifferingParsedValues,
  highResVramLevel,
  inferTierAndRatio,
  inspectNativeBatchSchema,
  mapBatchSubmissionToNativeValues,
  matchParsedLorasToFields,
  resolveBatchItemParams,
  resolveImageSize,
  type BatchItemEdit,
  type BatchParamKey,
  type BatchParamOverrides,
  type MossVariant,
} from '../lib/prompt-batch-params';
import { parseMultiPrompts, stripLoraTags, type ParsedPromptItem } from '../lib/prompt-parser';
import { useBodyScrollLock } from '../lib/modal-scroll-lock';
import modalStyles from './PromptBatchParserModal.module.css';

export interface BatchSubmitEntryPayload {
  title: string;
  values: Record<string, unknown>;
  batch_count: number;
  randomize_seed: boolean;
}

export interface BatchApplySinglePayload {
  title: string;
  values: Record<string, unknown>;
  positive: string;
  negative: string;
  count: number;
  randomizeSeed: boolean;
}

export interface BatchSubmitOutcome {
  submittedCount: number;
  remainingEntries: Array<{ index: number } & Pick<BatchSubmitEntryPayload, 'batch_count' | 'randomize_seed'>>;
  errorMessage?: string;
}

export interface PromptBatchParserModalProps {
  open: boolean;
  initialText?: string;
  fields: NativeFormField[];
  formValues: Record<string, unknown>;
  defaultCount?: number;
  defaultRandomizeSeed?: boolean;
  isVideo?: boolean;
  mossVariant?: MossVariant;
  hasActiveFixedPrompts?: boolean;
  canSubmitNow?: boolean;
  submitBlockedReason?: string;
  onClose: () => void;
  onApplySingle: (payload: BatchApplySinglePayload) => void;
  onSubmitBatch: (args: {
    entries: BatchSubmitEntryPayload[];
    applyFixedPrompts: boolean;
    onProgress?: (text: string) => void;
  }) => Promise<BatchSubmitOutcome>;
}

const PARAM_KEY_LABELS: Record<BatchParamKey, string> = {
  width: '宽度',
  height: '高度',
  steps: '步数',
  cfg: 'CFG/引导',
  shift: 'Shift',
  seed: 'Seed',
  sampler: '采样器',
  scheduler: '调度器',
  denoise: '重绘幅度',
};

export function PromptBatchParserModal({
  open,
  initialText = '',
  fields,
  formValues,
  defaultCount = 1,
  defaultRandomizeSeed = true,
  isVideo = false,
  mossVariant = null,
  hasActiveFixedPrompts = false,
  canSubmitNow = true,
  submitBlockedReason = '',
  onClose,
  onApplySingle,
  onSubmitBatch,
}: PromptBatchParserModalProps) {
  const rawRef = useRef<HTMLTextAreaElement>(null);
  const [rawText, setRawText] = useState(initialText);
  const [orderedItems, setOrderedItems] = useState<ParsedPromptItem[]>([]);
  const [disabledIndices, setDisabledIndices] = useState<Set<number>>(() => new Set());
  const [pendingRetries, setPendingRetries] = useState(
    () => new Map<ParsedPromptItem, Pick<BatchSubmitEntryPayload, 'batch_count' | 'randomize_seed'>>(),
  );
  const [activeIdx, setActiveIdx] = useState(0);
  const [edits, setEdits] = useState<Record<number, BatchItemEdit>>({});
  const [countPerItem, setCountPerItem] = useState<number | ''>(() => clampBatchCount(defaultCount, 1, 20));
  const [paramScope, setParamScope] = useState<'all' | 'current'>('all');
  const [globalOverrides, setGlobalOverrides] = useState<BatchParamOverrides>({});
  const [itemOverrides, setItemOverrides] = useState<Record<number, BatchParamOverrides>>({});
  const [showAdvanced, setShowAdvanced] = useState(false);
  const [stripUnmatchedLoras, setStripUnmatchedLoras] = useState(true);
  const [applyFixedPrompts, setApplyFixedPrompts] = useState(true);
  const [busy, setBusy] = useState(false);
  const [progressText, setProgressText] = useState('');
  const [submitError, setSubmitError] = useState('');
  const [submitNotice, setSubmitNotice] = useState('');
  const [clipboardHint, setClipboardHint] = useState('');

  useBodyScrollLock(open);

  // 每次打开或外部传入新文本时同步初始化
  useEffect(() => {
    if (!open) return;
    const nextRaw = initialText || '';
    setRawText(nextRaw);
    setOrderedItems(parseMultiPrompts(nextRaw));
    setDisabledIndices(new Set());
    setPendingRetries(new Map());
    setActiveIdx(0);
    setEdits({});
    setGlobalOverrides({});
    setItemOverrides({});
    setCountPerItem(clampBatchCount(defaultCount, 1, 20));
    setSubmitError('');
    setSubmitNotice('');
    setProgressText('');
    setClipboardHint('');
  }, [open, initialText, defaultCount]);

  useEffect(() => {
    if (!open || busy) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        e.preventDefault();
        onClose();
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [open, busy, onClose]);

  const bridge = useMemo(() => inspectNativeBatchSchema(fields, formValues), [fields, formValues]);
  const items = orderedItems;
  const safeIdx = Math.min(activeIdx, Math.max(0, items.length - 1));
  const currentItem: ParsedPromptItem = items[safeIdx] || {
    title: '图 1',
    prompt: '',
    negative_prompt: '',
    params: {},
    loras: [],
  };

  const activePos = edits[safeIdx]?.prompt ?? currentItem.prompt;
  const activeNeg = edits[safeIdx]?.negative_prompt ?? currentItem.negative_prompt;

  const isMulti = items.length > 1;
  const effectiveScope: 'all' | 'current' = isMulti ? paramScope : 'current';
  const hasShift = Boolean(bridge.shiftField);
  const showShift = !isVideo && hasShift;

  const resolved = useMemo(
    () =>
      resolveBatchItemParams(
        bridge.baseParams,
        currentItem.params || {},
        globalOverrides,
        itemOverrides[safeIdx] || {},
        { isVideo, hasShift: showShift },
      ),
    [bridge.baseParams, currentItem.params, globalOverrides, itemOverrides, safeIdx, isVideo, showShift],
  );

  const currentLoraMatch = useMemo(
    () => matchParsedLorasToFields(currentItem.loras || [], bridge.loraFields),
    [currentItem.loras, bridge.loraFields],
  );
  const anyUnmatchedLoras = useMemo(
    () => items.some((it) => matchParsedLorasToFields(it.loras || [], bridge.loraFields).unmatched.length > 0),
    [items, bridge.loraFields],
  );

  // 检查当前项中有哪些文本解析出的参数在当前工作流未暴露
  const ignoredParsedKeys = useMemo(() => {
    const p = currentItem.params || {};
    const ignored: BatchParamKey[] = [];
    if (p.width !== undefined && !bridge.widthField) ignored.push('width');
    if (p.height !== undefined && !bridge.heightField) ignored.push('height');
    if (p.steps !== undefined && !bridge.stepsField) ignored.push('steps');
    if (p.cfg !== undefined && !bridge.cfgField) ignored.push('cfg');
    if (p.shift !== undefined && !bridge.shiftField) ignored.push('shift');
    if (p.sampler !== undefined && !bridge.samplerField) ignored.push('sampler');
    if (p.scheduler !== undefined && !bridge.schedulerField) ignored.push('scheduler');
    if (p.denoise !== undefined && !bridge.denoiseField) ignored.push('denoise');
    if (p.seed !== undefined && !bridge.seedField) ignored.push('seed');
    return ignored;
  }, [currentItem.params, bridge]);

  const mossWarnings = !isVideo ? getMossParamWarnings(mossVariant, resolved.display) : [];
  const sizeMatch = detectImageTierAndRatio(resolved.display.width, resolved.display.height);
  const inferredSize = inferTierAndRatio(resolved.display.width, resolved.display.height);
  const vramRisk = !isVideo ? highResVramLevel(resolved.display.width, resolved.display.height) : '';

  const samplerChoices = useMemo(() => {
    const baseOpts = bridge.samplerField?.options?.length
      ? [...bridge.samplerField.options]
      : [...SAMPLER_OPTIONS];
    const cur = typeof resolved.display.sampler === 'string' ? resolved.display.sampler : '';
    if (cur && !baseOpts.includes(cur)) baseOpts.unshift(cur);
    return baseOpts;
  }, [bridge.samplerField?.options, resolved.display.sampler]);

  const schedulerChoices = useMemo(() => {
    const baseOpts = bridge.schedulerField?.options?.length
      ? [...bridge.schedulerField.options]
      : [...SCHEDULER_OPTIONS];
    const cur = typeof resolved.display.scheduler === 'string' ? resolved.display.scheduler : '';
    if (cur && !baseOpts.includes(cur)) baseOpts.unshift(cur);
    return baseOpts;
  }, [bridge.schedulerField?.options, resolved.display.scheduler]);

  const hasAnyOverride =
    Object.keys(globalOverrides).length > 0
    || Object.values(itemOverrides).some((entry) => entry && Object.keys(entry).length > 0);
  const differsAcrossItems = useMemo(
    () => isMulti && hasDifferingParsedValues(items, bridge.baseParams),
    [isMulti, items, bridge.baseParams],
  );

  const safeCount = clampBatchCount(countPerItem, defaultCount, 20);
  const enabledIndices = useMemo(
    () => items.map((_, idx) => idx).filter((idx) => !disabledIndices.has(idx)),
    [items, disabledIndices],
  );
  const countFor = (idx: number) => pendingRetries.get(items[idx])?.batch_count ?? safeCount;
  const countForEntries = (indices: number[]) => indices.reduce((sum, index) => sum + countFor(index), 0);
  const totalSubmitCount = countForEntries(enabledIndices);
  const exceedsBatchLimit = enabledIndices.length > 50 || totalSubmitCount > 60;
  const unitLabel = isVideo ? '段' : '张';

  if (!open) return null;

  const handleRawChange = (val: string) => {
    setRawText(val);
    setOrderedItems(parseMultiPrompts(val));
    setDisabledIndices(new Set());
    setPendingRetries(new Map());
    setEdits({});
    setItemOverrides({});
    setActiveIdx(0);
    setSubmitError('');
    setSubmitNotice('');
    setClipboardHint('');
  };

  const handlePaste = async () => {
    setClipboardHint('');
    try {
      if (!navigator.clipboard?.readText) throw new Error('no-clipboard');
      const text = await navigator.clipboard.readText();
      if (text) {
        handleRawChange(text);
      } else {
        rawRef.current?.focus({ preventScroll: true });
        setClipboardHint('剪贴板为空，可直接按 Ctrl+V 粘贴到输入框');
      }
    } catch {
      rawRef.current?.focus({ preventScroll: true });
      setClipboardHint('浏览器限制读取剪贴板，请直接按 Ctrl+V 粘贴');
    }
  };

  const handleSelectAllRaw = () => {
    const el = rawRef.current;
    if (!el) return;
    el.focus({ preventScroll: true });
    el.select();
  };

  const handleToggleItemEnabled = (idx: number) => {
    setDisabledIndices((prev) => {
      const next = new Set(prev);
      if (next.has(idx)) next.delete(idx);
      else next.add(idx);
      return next;
    });
  };

  const handleMoveItem = (idx: number, delta: -1 | 1) => {
    const target = idx + delta;
    if (target < 0 || target >= items.length) return;
    const swap = <T,>(arr: T[]): T[] => {
      const copy = [...arr];
      const tmp = copy[idx];
      copy[idx] = copy[target];
      copy[target] = tmp;
      return copy;
    };
    setOrderedItems((prev) => swap(prev));
    setDisabledIndices((prev) => {
      const next = new Set<number>();
      for (const i of prev) {
        if (i === idx) next.add(target);
        else if (i === target) next.add(idx);
        else next.add(i);
      }
      return next;
    });
    setEdits((prev) => {
      const next = { ...prev };
      const a = prev[idx];
      const b = prev[target];
      if (b !== undefined) next[idx] = b;
      else delete next[idx];
      if (a !== undefined) next[target] = a;
      else delete next[target];
      return next;
    });
    setItemOverrides((prev) => {
      const next = { ...prev };
      const a = prev[idx];
      const b = prev[target];
      if (b !== undefined) next[idx] = b;
      else delete next[idx];
      if (a !== undefined) next[target] = a;
      else delete next[target];
      return next;
    });
    if (activeIdx === idx) setActiveIdx(target);
    else if (activeIdx === target) setActiveIdx(idx);
  };

  const editParam = (key: BatchParamKey, value: number | string) => {
    const next = applyParamEdit({
      scope: effectiveScope,
      index: safeIdx,
      key,
      value,
      globalOverrides,
      itemOverrides,
    });
    setGlobalOverrides(next.globalOverrides);
    setItemOverrides(next.itemOverrides);
  };

  const editSizePreset = (width: number, height: number) => {
    const next = applySizePresetEdit({
      scope: effectiveScope,
      index: safeIdx,
      width,
      height,
      globalOverrides,
      itemOverrides,
    });
    setGlobalOverrides(next.globalOverrides);
    setItemOverrides(next.itemOverrides);
  };

  const applyMossPreset = () => {
    if (!mossVariant) return;
    const preset = MOSS_VARIANT_PRESETS[mossVariant];
    let state = { globalOverrides, itemOverrides };
    for (const key of ['shift', 'steps', 'cfg', 'sampler', 'scheduler'] as const) {
      state = applyParamEdit({
        scope: effectiveScope,
        index: safeIdx,
        key,
        value: preset[key],
        ...state,
      });
    }
    if (mossVariant === 'base' && Number(resolved.display.width) * Number(resolved.display.height) > 2_200_000) {
      state = applySizePresetEdit({
        scope: effectiveScope,
        index: safeIdx,
        width: preset.width,
        height: preset.height,
        ...state,
      });
    }
    setGlobalOverrides(state.globalOverrides);
    setItemOverrides(state.itemOverrides);
  };

  const buildMappedEntryForIndex = (idx: number) => {
    const rawSub = buildBatchSubmissions([items[idx]], {
      edits: edits[idx] ? { 0: edits[idx] } : {},
      baseParams: bridge.baseParams,
      globalOverrides,
      itemOverrides: itemOverrides[idx] ? { 0: itemOverrides[idx] } : {},
      countPerItem: safeCount,
      isVideo,
      hasShift: showShift,
    })[0];

    const mapped = mapBatchSubmissionToNativeValues(rawSub, bridge, {
      baseFormValues: formValues,
      defaultRandomizeSeed,
      stripUnmatchedLoras,
      stripLoraFn: stripLoraTags,
    });
    return { rawSub, mapped };
  };

  const handleApplyCurrentToForm = () => {
    if (!items.length) return;
    const { rawSub, mapped } = buildMappedEntryForIndex(safeIdx);
    const finalPos = bridge.positiveField
      ? String(mapped.values[bridge.positiveField.key] ?? rawSub.prompt)
      : rawSub.prompt;
    const finalNeg = bridge.negativeField
      ? String(mapped.values[bridge.negativeField.key] ?? rawSub.negative_prompt)
      : rawSub.negative_prompt;
    onApplySingle({
      title: rawSub.title,
      values: mapped.values,
      positive: finalPos,
      negative: finalNeg,
      count: safeCount,
      randomizeSeed: mapped.randomizeSeed,
    });
    onClose();
  };

  const runBatchEntries = async (targetIndices: number[]) => {
    if (!targetIndices.length || busy) return;
    if (!canSubmitNow) {
      setSubmitError(submitBlockedReason || '当前工作流不可直接提交，请确认原生 ComfyUI 已就绪。');
      return;
    }
    if (targetIndices.length > 50 || countForEntries(targetIndices) > 60) {
      setSubmitError('单次批量提交上限为 50 条分镜且总计不超过 60 张，请取消勾选部分分镜或降低每镜数量。');
      return;
    }
    setBusy(true);
    setSubmitError('');
    setSubmitNotice('');
    setProgressText(`正在准备提交 ${targetIndices.length} 条分镜…`);
    try {
      const entries: BatchSubmitEntryPayload[] = targetIndices.map((idx) => {
        const { rawSub, mapped } = buildMappedEntryForIndex(idx);
        const retry = pendingRetries.get(items[idx]);
        return {
          title: rawSub.title,
          values: mapped.values,
          batch_count: retry?.batch_count ?? rawSub.n,
          randomize_seed: (retry?.randomize_seed ?? false) || mapped.randomizeSeed,
        };
      });

      const outcome = await onSubmitBatch({
        entries,
        applyFixedPrompts,
        onProgress: (text) => setProgressText(text),
      });

      if (outcome.remainingEntries.length === 0) {
        onClose();
        return;
      }

      const remaining = new Map(
        outcome.remainingEntries.map(({ index, ...entry }) => [targetIndices[index], entry]),
      );
      setPendingRetries((prev) => {
        const next = new Map(prev);
        for (const idx of targetIndices) {
          const retry = remaining.get(idx);
          if (retry) next.set(items[idx], retry);
          else next.delete(items[idx]);
        }
        return next;
      });
      setDisabledIndices((prev) => {
        const next = new Set(prev);
        for (const idx of targetIndices) {
          if (remaining.has(idx)) next.delete(idx);
          else next.add(idx);
        }
        return next;
      });
      const remainingCount = outcome.remainingEntries.reduce((sum, entry) => sum + entry.batch_count, 0);
      setSubmitNotice(
        `已入队 ${outcome.submittedCount} ${unitLabel}，还有 ${remaining.size} 镜共 ${remainingCount} ${unitLabel}待重试。`,
      );
      if (outcome.errorMessage) setSubmitError(outcome.errorMessage);
    } catch (cause) {
      setSubmitError(cause instanceof Error ? cause.message : String(cause));
    } finally {
      setBusy(false);
      setProgressText('');
    }
  };

  const statusBadge =
    resolved.overriddenKeys.length > 0
      ? '已手动调节'
      : resolved.parsedKeys.length > 0
        ? '已识别文本参数'
        : '沿用当前表单参数';

  const modalNode = (
    <div
      className={modalStyles.backdrop}
      role="presentation"
      onClick={() => {
        if (!busy) onClose();
      }}
    >
      <section
        className={modalStyles.modal}
        role="dialog"
        aria-modal="true"
        aria-label="混排分镜稿 / 多提示词批量解析器"
        onClick={(e) => e.stopPropagation()}
      >
        <div className={modalStyles.header}>
          <div className={modalStyles.headerTitle}>
            <Layers size={18} strokeWidth={1.7} aria-hidden />
            <h2>{isMulti ? `混排分镜批量解析（共 ${items.length} 条）` : '混排提示词解析器'}</h2>
            {isMulti && (
              <span className="pill">
                已选 {enabledIndices.length}/{items.length} 镜
              </span>
            )}
          </div>
          <button
            type="button"
            className="iconButton"
            aria-label="关闭"
            disabled={busy}
            onClick={onClose}
          >
            <X size={16} aria-hidden />
          </button>
        </div>

        <div className={modalStyles.body}>
          {/* 1. 原始分镜稿输入区 */}
          <div style={{ display: 'grid', gap: 6 }}>
            <div className={modalStyles.sectionHeader}>
              <span className={modalStyles.sectionLabel}>
                粘贴分镜稿 / 多提示词（自动剥离 Markdown 标题、代码块、参数表、&lt;think&gt; 与文末说明）
              </span>
              <div className="actions" style={{ gap: 6 }}>
                <button type="button" className="button secondary small" disabled={busy} onClick={() => void handlePaste()}>
                  <ClipboardPaste size={13} aria-hidden />
                  粘贴
                </button>
                <button
                  type="button"
                  className="button ghost small"
                  disabled={busy || !rawText}
                  onClick={handleSelectAllRaw}
                >
                  <CheckSquare size={13} aria-hidden />
                  全选
                </button>
                <button
                  type="button"
                  className="button ghost small"
                  disabled={busy || !rawText}
                  onClick={() => handleRawChange('')}
                >
                  <Trash2 size={13} aria-hidden />
                  清空
                </button>
              </div>
            </div>
            <textarea
              ref={rawRef}
              className={modalStyles.rawTextarea}
              placeholder="在此粘贴来自内置 AI 提示词助手或外部大模型的分镜稿（支持 ### 分镜 1 / **Prompt**: / 图 1： / JSON 数组 / 数字列表）…"
              value={rawText}
              onChange={(e) => handleRawChange(e.target.value)}
            />
            {clipboardHint && <span className="muted small">{clipboardHint}</span>}
          </div>

          {items.length > 0 && rawText.trim() ? (
            <>
              {/* 2. 多镜头队列条（勾选 + 排序 + 切换） */}
              {isMulti && (
                <div className={modalStyles.shotStripWrap}>
                  <div className={modalStyles.sectionHeader}>
                    <span className="small muted">
                      按序队列（勾选参与批量提交，可用箭头微调顺序）
                    </span>
                    <div className="actions" style={{ gap: 6 }}>
                      <button
                        type="button"
                        className="button ghost small"
                        disabled={busy || disabledIndices.size === 0}
                        onClick={() => setDisabledIndices(new Set())}
                      >
                        全选全部
                      </button>
                      <button
                        type="button"
                        className="button ghost small"
                        disabled={busy || disabledIndices.size === items.length}
                        onClick={() => setDisabledIndices(new Set(items.map((_, i) => i)))}
                      >
                        全部取消
                      </button>
                    </div>
                  </div>
                  <div className={modalStyles.shotStrip}>
                    {items.map((it, idx) => {
                      const disabled = disabledIndices.has(idx);
                      const modified =
                        Boolean(itemOverrides[idx] && Object.keys(itemOverrides[idx]).length > 0)
                        || Boolean(
                          edits[idx]
                          && (edits[idx].prompt !== undefined || edits[idx].negative_prompt !== undefined),
                        );
                      const sizeHint =
                        it.params?.width && it.params?.height ? `${it.params.width}×${it.params.height}` : '';
                      return (
                        <div
                          key={`${idx}-${it.title}`}
                          className={modalStyles.shotChip}
                          data-active={idx === safeIdx}
                          data-disabled={disabled}
                        >
                          <input
                            type="checkbox"
                            checked={!disabled}
                            aria-label={`选择 ${it.title}`}
                            disabled={busy}
                            onChange={() => handleToggleItemEnabled(idx)}
                          />
                          <button
                            type="button"
                            className={modalStyles.shotSelectBtn}
                            onClick={() => setActiveIdx(idx)}
                          >
                            <span>{it.title || `图 ${idx + 1}`}</span>
                            {sizeHint && <span className={modalStyles.shotMeta}>{sizeHint}</span>}
                            {modified && <span className="pill">已调</span>}
                          </button>
                          <button
                            type="button"
                            className={modalStyles.shotMoveBtn}
                            title="前移一位"
                            aria-label="前移一位"
                            disabled={busy || idx === 0}
                            onClick={() => handleMoveItem(idx, -1)}
                          >
                            <ArrowLeft size={12} aria-hidden />
                          </button>
                          <button
                            type="button"
                            className={modalStyles.shotMoveBtn}
                            title="后移一位"
                            aria-label="后移一位"
                            disabled={busy || idx === items.length - 1}
                            onClick={() => handleMoveItem(idx, 1)}
                          >
                            <ArrowRight size={12} aria-hidden />
                          </button>
                        </div>
                      );
                    })}
                  </div>
                </div>
              )}

              {/* 3. 正/负向提示词单条微调 */}
              <div className={modalStyles.promptGrid}>
                <div className="field">
                  <label>
                    正向提示词（{activePos.length} 字符）
                    {isMulti ? ` · ${currentItem.title}` : ''}
                  </label>
                  <textarea
                    className={modalStyles.promptTextarea}
                    value={activePos}
                    onChange={(e) =>
                      setEdits((prev) => ({
                        ...prev,
                        [safeIdx]: { ...prev[safeIdx], prompt: e.target.value },
                      }))
                    }
                  />
                </div>
                <div className="field">
                  <label>
                    负向提示词（{activeNeg.length} 字符）
                    {!bridge.negativeField ? ' · 当前工作流无负向槽，提交时将忽略' : ''}
                  </label>
                  <textarea
                    className={modalStyles.promptTextarea}
                    placeholder="未识别到负向提示词"
                    value={activeNeg}
                    onChange={(e) =>
                      setEdits((prev) => ({
                        ...prev,
                        [safeIdx]: { ...prev[safeIdx], negative_prompt: e.target.value },
                      }))
                    }
                  />
                </div>
              </div>

              {/* LoRA 识别提示 & 未匹配标签自动剥离开关 */}
              {(currentLoraMatch.matched.length > 0 || currentLoraMatch.unmatched.length > 0 || anyUnmatchedLoras) && (
                <div className={modalStyles.infoBox}>
                  <div className={modalStyles.chipRow}>
                    <strong>识别到 LoRA：</strong>
                    {currentLoraMatch.matched.map(({ lora, field }) => (
                      <span key={`${lora.name}:${field.key}`} className="pill solid">
                        {lora.name} ({lora.strength}) → {field.label}
                      </span>
                    ))}
                    {currentLoraMatch.unmatched.map((lora) => (
                      <span key={`unmatched:${lora.name}`} className="pill">
                        {lora.name} ({lora.strength}) · 工作流未挂载
                      </span>
                    ))}
                  </div>
                  {anyUnmatchedLoras && (
                    <label className={modalStyles.toggleLabel}>
                      <input
                        type="checkbox"
                        checked={stripUnmatchedLoras}
                        onChange={(e) => setStripUnmatchedLoras(e.target.checked)}
                      />
                      提交时自动从提示词剥离未匹配的 &lt;lora:...&gt; 标签
                    </label>
                  )}
                </div>
              )}

              {/* 工作流固定提示词联动提示 */}
              {hasActiveFixedPrompts && (
                <div className={modalStyles.infoBox}>
                  <span>当前工作流已启用「固定提示词（前后缀）」。</span>
                  <label className={modalStyles.toggleLabel}>
                    <input
                      type="checkbox"
                      checked={applyFixedPrompts}
                      onChange={(e) => setApplyFixedPrompts(e.target.checked)}
                    />
                    批量提交时自动拼入工作流固定提示词
                  </label>
                </div>
              )}

              {/* 4. 参数调节区（动态映射当前工作流 Schema） */}
              <div className={modalStyles.paramsCard}>
                <div className={modalStyles.sectionHeader}>
                  <div className={modalStyles.chipRow}>
                    <SlidersHorizontal size={15} aria-hidden />
                    <strong className="small">生成参数调节</strong>
                    <span className="pill">{statusBadge}</span>
                  </div>
                  {hasAnyOverride && (
                    <button
                      type="button"
                      className="button ghost small"
                      disabled={busy}
                      onClick={() => {
                        setGlobalOverrides({});
                        setItemOverrides({});
                      }}
                    >
                      <RotateCcw size={12} aria-hidden />
                      重置手动覆写
                    </button>
                  )}
                </div>

                {isMulti && (
                  <div style={{ display: 'grid', gap: 4 }}>
                    <div className={modalStyles.chipRow}>
                      <button
                        type="button"
                        className={modalStyles.chipBtn}
                        data-active={paramScope === 'all'}
                        onClick={() => setParamScope('all')}
                      >
                        统一应用全部（{items.length} 条）
                      </button>
                      <button
                        type="button"
                        className={modalStyles.chipBtn}
                        data-active={paramScope === 'current'}
                        onClick={() => setParamScope('current')}
                      >
                        仅调当前（{currentItem.title || `图 ${safeIdx + 1}`}）
                      </button>
                    </div>
                    {paramScope === 'all' && differsAcrossItems && (
                      <span className="muted small">
                        各条原识别参数不完全一致；此处修改的项会同步覆盖全部条目，未改项保留各自解析值。
                      </span>
                    )}
                  </div>
                )}

                {/* 每镜抽卡张数 */}
                <div className={modalStyles.sectionHeader}>
                  <span className="small muted">每条生成数量</span>
                  <div className={modalStyles.chipRow}>
                    {[1, 2, 4].map((num) => (
                      <button
                        key={num}
                        type="button"
                        className={modalStyles.chipBtn}
                        data-active={Number(countPerItem) === num}
                        onClick={() => setCountPerItem(num)}
                      >
                        {num} {unitLabel}
                      </button>
                    ))}
                    <input
                      type="number"
                      min={1}
                      max={20}
                      step={1}
                      aria-label="每条生成数量"
                      style={{ width: 64, minHeight: 28, textAlign: 'center' }}
                      value={countPerItem}
                      onChange={(e) =>
                        setCountPerItem(e.target.value === '' ? '' : clampBatchCount(e.target.value, 1, 20))
                      }
                      onBlur={() => setCountPerItem(safeCount)}
                    />
                    <span className="small muted">{unitLabel}</span>
                  </div>
                </div>

                {/* 分辨率档位与常用比例（仅当工作流含宽高字段且非视频模式显示） */}
                {!isVideo && bridge.widthField && bridge.heightField && (
                  <div style={{ display: 'grid', gap: 6 }}>
                    <div className={modalStyles.chipRow}>
                      <span className="small muted">基础分辨率</span>
                      {RESOLUTION_TIERS.map((tier) => (
                        <button
                          key={tier.id}
                          type="button"
                          className={modalStyles.chipBtn}
                          data-active={sizeMatch.tier === tier.id}
                          onClick={() => {
                            const [w, h] = resolveImageSize(tier.id, sizeMatch.ratio || inferredSize.ratio || '1:1');
                            editSizePreset(w, h);
                          }}
                        >
                          {tier.label}
                        </button>
                      ))}
                    </div>
                    <div className={modalStyles.chipRow}>
                      {ASPECT_RATIOS.map((r) => {
                        const targetTier = sizeMatch.tier || inferredSize.tier || '1K';
                        const [pw, ph] = resolveImageSize(targetTier, r.id);
                        return (
                          <button
                            key={r.id}
                            type="button"
                            className={modalStyles.chipBtn}
                            data-active={sizeMatch.ratio === r.id}
                            title={`${r.label} (${pw}×${ph})`}
                            onClick={() => editSizePreset(pw, ph)}
                          >
                            {r.label}
                          </button>
                        );
                      })}
                    </div>
                    {vramRisk && (
                      <div className={modalStyles.warnBox} role="status">
                        <span>{vramRisk} 直出显存占用与耗时较高，若显存吃紧建议先用 1K/2K 出图再超分。</span>
                      </div>
                    )}
                  </div>
                )}

                {/* 核心数值参数 */}
                <div className={modalStyles.paramGrid}>
                  {bridge.widthField && (
                    <div className={modalStyles.paramField}>
                      <label>宽度 Width</label>
                      <input
                        type="number"
                        min={bridge.widthField.min ?? 64}
                        max={bridge.widthField.max ?? 4096}
                        step={bridge.widthField.step ?? 8}
                        value={resolved.display.width ?? ''}
                        onChange={(e) => editParam('width', e.target.value === '' ? '' : Number(e.target.value))}
                      />
                    </div>
                  )}
                  {bridge.heightField && (
                    <div className={modalStyles.paramField}>
                      <label>高度 Height</label>
                      <input
                        type="number"
                        min={bridge.heightField.min ?? 64}
                        max={bridge.heightField.max ?? 4096}
                        step={bridge.heightField.step ?? 8}
                        value={resolved.display.height ?? ''}
                        onChange={(e) => editParam('height', e.target.value === '' ? '' : Number(e.target.value))}
                      />
                    </div>
                  )}
                  {bridge.stepsField && (
                    <div className={modalStyles.paramField}>
                      <label>采样步数 Steps</label>
                      <input
                        type="number"
                        min={bridge.stepsField.min ?? 1}
                        max={bridge.stepsField.max ?? 150}
                        step={1}
                        value={resolved.display.steps ?? ''}
                        onChange={(e) => editParam('steps', e.target.value === '' ? '' : Number(e.target.value))}
                      />
                    </div>
                  )}
                  {!isVideo && bridge.cfgField && (
                    <div className={modalStyles.paramField}>
                      <label>{bridge.cfgField.key === 'guidance' ? '引导强度 Guidance' : '引导系数 CFG'}</label>
                      <input
                        type="number"
                        min={bridge.cfgField.min ?? 0}
                        max={bridge.cfgField.max ?? 30}
                        step={0.1}
                        value={resolved.display.cfg ?? ''}
                        onChange={(e) => editParam('cfg', e.target.value === '' ? '' : Number(e.target.value))}
                      />
                    </div>
                  )}
                  {showShift && bridge.shiftField && (
                    <div className={modalStyles.paramField}>
                      <label>
                        {mossVariant === 'base'
                          ? '流调度 Shift（建议 4.5~5.5）'
                          : mossVariant === 'sft'
                            ? '流调度 Shift（建议 3.2~3.8）'
                            : '流调度 Shift'}
                      </label>
                      <input
                        type="number"
                        min={bridge.shiftField.min ?? 0}
                        max={bridge.shiftField.max ?? 20}
                        step={0.1}
                        value={resolved.display.shift ?? ''}
                        onChange={(e) => editParam('shift', e.target.value === '' ? '' : Number(e.target.value))}
                      />
                    </div>
                  )}
                </div>

                {/* MOSS 参数区间提示 */}
                {mossWarnings.length > 0 && mossVariant && (
                  <div className={modalStyles.warnBox} role="status">
                    <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
                      <AlertTriangle size={14} aria-hidden />
                      <span>{mossWarnings.join('；')}</span>
                    </div>
                    <div>
                      <button type="button" className="button secondary small" onClick={applyMossPreset}>
                        一键套用 {MOSS_VARIANT_PRESETS[mossVariant].label} 推荐参数
                      </button>
                    </div>
                  </div>
                )}

                {/* 当前工作流未暴露的已解析参数提示 */}
                {ignoredParsedKeys.length > 0 && (
                  <span className="muted small">
                    说明：当前工作流未暴露 {ignoredParsedKeys.map((k) => PARAM_KEY_LABELS[k]).join('、')}，这些已解析参数将在提交时自动忽略。
                  </span>
                )}

                {/* 折叠高级参数 */}
                {(bridge.seedField || bridge.samplerField || bridge.schedulerField || (!isVideo && bridge.denoiseField)) && (
                  <>
                    <button
                      type="button"
                      className={modalStyles.advToggle}
                      aria-expanded={showAdvanced}
                      onClick={() => setShowAdvanced((v) => !v)}
                    >
                      {showAdvanced ? <ChevronUp size={14} aria-hidden /> : <ChevronDown size={14} aria-hidden />}
                      <span>高级采样参数（Seed / Sampler / Scheduler{!isVideo && bridge.denoiseField ? ' / Denoise' : ''}）</span>
                    </button>

                    {showAdvanced && (
                      <div className={modalStyles.paramGrid}>
                        {bridge.seedField && (
                          <div className={modalStyles.paramField}>
                            <label>Seed（-1 随机）</label>
                            <div className={modalStyles.seedRow}>
                              <input
                                type="number"
                                step={1}
                                value={resolved.display.seed ?? ''}
                                onChange={(e) =>
                                  editParam('seed', e.target.value === '' ? '' : Number(e.target.value))
                                }
                              />
                              <button
                                type="button"
                                className="button secondary small"
                                title="设为随机种子 (-1)"
                                onClick={() => editParam('seed', -1)}
                              >
                                <Shuffle size={13} aria-hidden />
                              </button>
                            </div>
                          </div>
                        )}
                        {bridge.samplerField && (
                          <div className={modalStyles.paramField}>
                            <label>采样器 Sampler</label>
                            <select
                              value={String(resolved.display.sampler || samplerChoices[0] || 'euler')}
                              onChange={(e) => editParam('sampler', e.target.value)}
                            >
                              {samplerChoices.map((opt) => (
                                <option key={opt} value={opt}>
                                  {opt}
                                </option>
                              ))}
                            </select>
                          </div>
                        )}
                        {bridge.schedulerField && (
                          <div className={modalStyles.paramField}>
                            <label>调度器 Scheduler</label>
                            <select
                              value={String(resolved.display.scheduler || schedulerChoices[0] || 'normal')}
                              onChange={(e) => editParam('scheduler', e.target.value)}
                            >
                              {schedulerChoices.map((opt) => (
                                <option key={opt} value={opt}>
                                  {opt}
                                </option>
                              ))}
                            </select>
                          </div>
                        )}
                        {!isVideo && bridge.denoiseField && (
                          <div className={modalStyles.paramField}>
                            <label>重绘幅度 Denoise</label>
                            <input
                              type="number"
                              min={0}
                              max={1}
                              step={0.05}
                              value={resolved.display.denoise ?? ''}
                              onChange={(e) =>
                                editParam('denoise', e.target.value === '' ? '' : Number(e.target.value))
                              }
                            />
                          </div>
                        )}
                      </div>
                    )}
                  </>
                )}
              </div>
            </>
          ) : (
            <p className="muted small" style={{ margin: 0 }}>
              支持单条或连续多条混排提示词（如 <code>### 分镜 1</code>、<code>**Prompt**:</code>、<code>图 1：</code>、Markdown 参数表或 JSON 数组），自动切分并允许逐条微调参数后按序批量提交。
            </p>
          )}

          {progressText && <p className="status" role="status" style={{ margin: 0 }}>{progressText}</p>}
          {submitNotice && <p className="status ok" role="status" style={{ margin: 0 }}>{submitNotice}</p>}
          {submitError && <p className="status error" role="alert" style={{ margin: 0 }}>{submitError}</p>}
          {!canSubmitNow && submitBlockedReason && (
            <p className="status warn" role="status" style={{ margin: 0 }}>
              {submitBlockedReason}（仍可使用「仅填入当前镜到表单」先回填草稿）
            </p>
          )}
          {exceedsBatchLimit && (
            <p className="status warn" role="status" style={{ margin: 0 }}>
              单次批量提交上限为 50 条分镜且总计不超过 60 {unitLabel}（当前 {enabledIndices.length} 镜，共 {totalSubmitCount} {unitLabel}）。
            </p>
          )}
        </div>

        <div className={modalStyles.footer}>
          <button type="button" className="button secondary small" disabled={busy} onClick={onClose}>
            取消
          </button>
          <div className={modalStyles.footerActions}>
            <button
              type="button"
              className="button secondary small"
              disabled={busy || !items.length || (!activePos && !activeNeg)}
              onClick={handleApplyCurrentToForm}
            >
              仅填入当前镜到表单
            </button>
            {isMulti ? (
              <>
                <button
                  type="button"
                  className="button secondary small"
                  disabled={busy || !canSubmitNow || (!activePos && !activeNeg)}
                  onClick={() => void runBatchEntries([safeIdx])}
                >
                  仅生成当前镜
                </button>
                <button
                  type="button"
                  className="button small"
                  disabled={busy || !canSubmitNow || enabledIndices.length === 0 || exceedsBatchLimit}
                  onClick={() => void runBatchEntries(enabledIndices)}
                >
                  {busy ? (
                    <>
                      <Loader2 size={14} className="spin" aria-hidden />
                      {progressText || '正在批量提交…'}
                    </>
                  ) : (
                    <>
                      <Play size={14} aria-hidden />
                      按序批量提交（{enabledIndices.length} 镜，共 {totalSubmitCount} {unitLabel}）
                    </>
                  )}
                </button>
              </>
            ) : (
              <button
                type="button"
                className="button small"
                disabled={busy || !canSubmitNow || !items.length || (!activePos && !activeNeg)}
                onClick={() => void runBatchEntries([0])}
              >
                {busy ? (
                  <>
                    <Loader2 size={14} className="spin" aria-hidden />
                    提交中…
                  </>
                ) : (
                  <>
                    <Play size={14} aria-hidden />
                    应用并生成（{countFor(0)} {unitLabel}）
                  </>
                )}
              </button>
            )}
          </div>
        </div>
      </section>
    </div>
  );

  return typeof document !== 'undefined' ? createPortal(modalNode, document.body) : modalNode;
}
