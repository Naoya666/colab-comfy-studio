import { useEffect, useMemo, useState } from 'react';
import { ChevronDown, Pin, Sparkles } from 'lucide-react';
import type { GpuParameter } from '../lib/gpu-api';
import {
  SEPARATOR_OPTIONS,
  composeJsonSlot,
  composePrompt,
  hasFixedPromptText,
  hasTriggerWordInText,
  isFixedPromptActive,
  summarizeFixedPrompts,
  toggleTriggerWordInText,
  type FixedPromptConfig,
  type FixedPromptSlot,
  type PromptPosition,
  type PromptSeparator,
  type TriggerWordChip,
} from '../lib/fixed-prompts';
import {
  findCandidateTriggerPaths,
  hasTriggerWordInJson,
  isJsonParameter,
  toggleTriggerWordInJson,
  tryParseJsonContainer,
  type JsonSchemaNode,
} from '../lib/json-prompt';
import { JsonCodeBlock } from './JsonCodeBlock';
import { JsonPromptEditor } from './JsonPromptEditor';
import { TagCapsuleEditor } from './TagCapsuleEditor';
import styles from '../gpu.module.css';

interface FixedPromptPanelProps {
  config: FixedPromptConfig;
  onChange: (next: FixedPromptConfig) => void;
  scopeKey?: string;
  disabled?: boolean;
  syncing?: boolean;
  mainPrompt: string;
  negativePrompt: string;
  hasNegative: boolean;
  positiveSpec?: GpuParameter | null;
  negativeSpec?: GpuParameter | null;
  triggerWords: TriggerWordChip[];
  onSubmitShortcut?: () => void;
  onToast?: (message: string, tone?: 'info' | 'success' | 'error') => void;
}

export function FixedPromptPanel({
  config,
  onChange,
  scopeKey,
  disabled = false,
  syncing = false,
  mainPrompt,
  negativePrompt,
  hasNegative,
  positiveSpec = null,
  negativeSpec = null,
  triggerWords,
  onSubmitShortcut,
  onToast,
}: FixedPromptPanelProps) {
  const [open, setOpen] = useState(false);

  const positiveIsJson = isJsonParameter(positiveSpec);
  const negativeIsJson = isJsonParameter(negativeSpec);

  const effectiveConfig = useMemo<FixedPromptConfig>(() => ({
    positive: positiveIsJson ? { ...config.positive, mode: 'json' } : config.positive,
    negative: negativeIsJson ? { ...config.negative, mode: 'json' } : config.negative,
  }), [config, positiveIsJson, negativeIsJson]);

  const summary = summarizeFixedPrompts(effectiveConfig, hasNegative);
  const posActive = isFixedPromptActive(effectiveConfig.positive);
  const negActive = hasNegative && isFixedPromptActive(effectiveConfig.negative);

  const positiveSampleObj = useMemo(
    () => tryParseJsonContainer(mainPrompt) || tryParseJsonContainer(positiveSpec?.default) || {},
    [mainPrompt, positiveSpec],
  );
  const triggerTargetOptions = useMemo(
    () => (positiveIsJson
      ? findCandidateTriggerPaths(positiveSampleObj, (positiveSpec?.json_schema as JsonSchemaNode | undefined) || null)
      : []),
    [positiveIsJson, positiveSampleObj, positiveSpec],
  );
  const [selectedTriggerPath, setSelectedTriggerPath] = useState('');
  useEffect(() => {
    if (!triggerTargetOptions.length) return;
    if (!triggerTargetOptions.some((opt) => opt.path === selectedTriggerPath)) {
      setSelectedTriggerPath(triggerTargetOptions[0].path);
    }
  }, [triggerTargetOptions, selectedTriggerPath]);
  const activeTriggerTarget = triggerTargetOptions.find((opt) => opt.path === selectedTriggerPath)
    || triggerTargetOptions[0]
    || { path: 'summary.meta', kind: 'string_array' as const, label: 'summary.meta' };

  function updateSlot(kind: 'positive' | 'negative', patch: Partial<FixedPromptSlot>) {
    const isJson = kind === 'positive' ? positiveIsJson : negativeIsJson;
    onChange({
      ...config,
      [kind]: {
        ...config[kind],
        ...patch,
        ...(isJson ? { mode: 'json' as const } : {}),
      },
    });
  }

  function toggleAllActive() {
    const nextEnabled = summary.activeCount === 0;
    onChange({
      positive: hasFixedPromptText(config.positive)
        ? { ...config.positive, enabled: nextEnabled, ...(positiveIsJson ? { mode: 'json' as const } : {}) }
        : config.positive,
      negative: hasNegative && hasFixedPromptText(config.negative)
        ? { ...config.negative, enabled: nextEnabled, ...(negativeIsJson ? { mode: 'json' as const } : {}) }
        : config.negative,
    });
  }

  function handleTriggerClick(word: string) {
    if (positiveIsJson) {
      const alreadyIn = hasTriggerWordInJson(
        config.positive.text,
        word,
        activeTriggerTarget.path,
        activeTriggerTarget.kind,
      );
      const nextText = toggleTriggerWordInJson(
        config.positive.text,
        word,
        activeTriggerTarget.path,
        activeTriggerTarget.kind,
        config.positive.separator,
      );
      updateSlot('positive', {
        text: nextText,
        enabled: alreadyIn ? config.positive.enabled : true,
        mode: 'json',
      });
      return;
    }
    const alreadyIn = hasTriggerWordInText(config.positive.text, word);
    const nextText = toggleTriggerWordInText(config.positive.text, word, config.positive.separator);
    updateSlot('positive', {
      text: nextText,
      enabled: alreadyIn ? config.positive.enabled : true,
    });
  }

  function handleKeyDown(e: React.KeyboardEvent<HTMLTextAreaElement>) {
    if ((e.ctrlKey || e.metaKey) && e.key === 'Enter' && !disabled && onSubmitShortcut) {
      e.preventDefault();
      onSubmitShortcut();
    }
  }

  const positivePreviewResult = useMemo(() => {
    if (!posActive) return null;
    if (positiveIsJson) {
      return composeJsonSlot(mainPrompt, effectiveConfig.positive, positiveSpec, { pretty: true });
    }
    return { ok: true as const, text: composePrompt(mainPrompt, effectiveConfig.positive) };
  }, [posActive, positiveIsJson, mainPrompt, effectiveConfig.positive, positiveSpec]);

  const negativePreviewResult = useMemo(() => {
    if (!negActive) return null;
    if (negativeIsJson) {
      return composeJsonSlot(negativePrompt, effectiveConfig.negative, negativeSpec, { pretty: true });
    }
    return { ok: true as const, text: composePrompt(negativePrompt, effectiveConfig.negative) };
  }, [negActive, negativeIsJson, negativePrompt, effectiveConfig.negative, negativeSpec]);

  return (
    <div className={styles.fixedPromptBox} data-active={summary.activeCount > 0}>
      <div className={styles.fixedPromptHeader}>
        <button
          type="button"
          className={styles.fixedPromptToggle}
          aria-expanded={open}
          disabled={disabled}
          onClick={() => setOpen((curr) => !curr)}
        >
          <span className={styles.fixedPromptTitle}>
            <Pin size={14} strokeWidth={1.7} aria-hidden />
            <strong>固定提示词</strong>
            <span
              className={styles.fixedPromptStatus}
              data-tone={summary.activeCount > 0 ? 'active' : summary.hasAnyText ? 'paused' : 'empty'}
            >
              {summary.summaryText}
            </span>
          </span>
          <ChevronDown size={15} aria-hidden className={open ? styles.chevOpen : styles.chev} />
        </button>
        {summary.hasAnyText && (
          <button
            type="button"
            className="button secondary small"
            disabled={disabled}
            aria-pressed={summary.activeCount > 0}
            title={summary.activeCount > 0 ? '临时暂停固定提示词（保留文本）' : '重新启用固定提示词'}
            onClick={toggleAllActive}
          >
            {summary.activeCount > 0 ? '暂停' : '启用'}
          </button>
        )}
      </div>

      {open && (
        <div className={styles.fixedPromptBody}>
          {/* 正面固定提示词 */}
          <div className={styles.fixedSlot}>
            <div className={styles.fixedSlotBar}>
              <label className={styles.checkRow}>
                <input
                  type="checkbox"
                  checked={config.positive.enabled}
                  disabled={disabled}
                  onChange={(e) => updateSlot('positive', { enabled: e.target.checked })}
                />
                <span>{positiveIsJson ? '固定正面 JSON 片段' : '固定正面提示词'}</span>
              </label>
              <div className={styles.fixedSlotControls}>
                {positiveIsJson ? (
                  <span className="pill" title="同名字符串字段以主输入在前、固定片段追加在后合并">主输入优先 · 追加合并</span>
                ) : (
                  <div className={styles.fixedPosGroup} role="group" aria-label="正面固定提示词位置">
                    {([
                      ['prefix', '前置'],
                      ['suffix', '后置'],
                    ] as const).map(([pos, label]) => (
                      <button
                        key={pos}
                        type="button"
                        className={styles.fixedPosBtn}
                        data-active={config.positive.position === pos}
                        aria-pressed={config.positive.position === pos}
                        disabled={disabled}
                        onClick={() => updateSlot('positive', { position: pos as PromptPosition })}
                      >
                        {label}
                      </button>
                    ))}
                  </div>
                )}
                <select
                  aria-label="正面固定提示词分隔符"
                  className={styles.miniSelect}
                  value={config.positive.separator}
                  disabled={disabled}
                  onChange={(e) => updateSlot('positive', { separator: e.target.value as PromptSeparator })}
                >
                  {SEPARATOR_OPTIONS.map((opt) => (
                    <option key={opt.value} value={opt.value}>{opt.label}</option>
                  ))}
                </select>
              </div>
            </div>
            {positiveIsJson ? (
              <JsonPromptEditor
                ariaLabel="正面固定 JSON 片段"
                value={config.positive.text}
                schema={(positiveSpec?.json_schema as JsonSchemaNode | undefined) || null}
                defaultExample={positiveSampleObj}
                disabled={disabled}
                compact
                allowEmpty
                placeholder='{"summary": {"meta": ["anime illustration"]}, "shot": {"camera": "..."}}'
                onChange={(next) => updateSlot('positive', { text: next, mode: 'json' })}
                onSubmitShortcut={onSubmitShortcut}
              />
            ) : (
              <>
                <textarea
                  aria-label="正面固定提示词"
                  value={config.positive.text}
                  disabled={disabled}
                  rows={2}
                  placeholder="LoRA 触发词、固定画风或角色外貌（按当前项目 + 工作流自动同步）"
                  onChange={(e) => updateSlot('positive', { text: e.target.value })}
                  onKeyDown={handleKeyDown}
                />
                <TagCapsuleEditor
                  value={config.positive.text}
                  onChange={(next) => updateSlot('positive', { text: next })}
                  disabled={disabled}
                  storageKey="fixed-positive"
                  scopeKey={scopeKey}
                  defaultOpen={false}
                  compact
                  triggerWords={triggerWords}
                  onToast={onToast}
                />
              </>
            )}
            {triggerWords.length > 0 && (
              <div className={styles.triggerWordSection}>
                <div className={styles.triggerWordHead}>
                  <span className={styles.triggerWordLabel}>
                    <Sparkles size={13} aria-hidden />
                    当前 LoRA 触发词
                  </span>
                  <span className="muted small">
                    {positiveIsJson ? '点击写入或移出固定 JSON 字段' : '点击加入或移出正面固定词'}
                  </span>
                </div>
                {positiveIsJson && triggerTargetOptions.length > 0 && (
                  <div className={styles.jsonTriggerTargetRow}>
                    <label className="muted small" htmlFor="json-trigger-target">写入目标字段</label>
                    <select
                      id="json-trigger-target"
                      className={styles.miniSelect}
                      value={activeTriggerTarget.path}
                      disabled={disabled}
                      onChange={(e) => setSelectedTriggerPath(e.target.value)}
                    >
                      {triggerTargetOptions.map((opt) => (
                        <option key={opt.path} value={opt.path}>{opt.label}</option>
                      ))}
                    </select>
                  </div>
                )}
                <div className={styles.chipRow} role="group" aria-label="LoRA 触发词快捷胶囊">
                  {triggerWords.map((item) => {
                    const active = positiveIsJson
                      ? hasTriggerWordInJson(config.positive.text, item.word, activeTriggerTarget.path, activeTriggerTarget.kind)
                      : hasTriggerWordInText(config.positive.text, item.word);
                    return (
                      <button
                        key={item.word}
                        type="button"
                        className={styles.triggerChip}
                        data-active={active}
                        aria-pressed={active}
                        disabled={disabled}
                        title={`来源：${item.sources.join('、')}`}
                        onClick={() => handleTriggerClick(item.word)}
                      >
                        {item.word}
                      </button>
                    );
                  })}
                </div>
              </div>
            )}
          </div>

          {/* 负面固定提示词 */}
          {hasNegative && (
            <div className={styles.fixedSlot}>
              <div className={styles.fixedSlotBar}>
                <label className={styles.checkRow}>
                  <input
                    type="checkbox"
                    checked={config.negative.enabled}
                    disabled={disabled}
                    onChange={(e) => updateSlot('negative', { enabled: e.target.checked })}
                  />
                  <span>固定负面提示词</span>
                </label>
                <div className={styles.fixedSlotControls}>
                  <div className={styles.fixedPosGroup} role="group" aria-label="负面固定提示词位置">
                    {([
                      ['prefix', '前置'],
                      ['suffix', '后置'],
                    ] as const).map(([pos, label]) => (
                      <button
                        key={pos}
                        type="button"
                        className={styles.fixedPosBtn}
                        data-active={config.negative.position === pos}
                        aria-pressed={config.negative.position === pos}
                        disabled={disabled}
                        onClick={() => updateSlot('negative', { position: pos as PromptPosition })}
                      >
                        {label}
                      </button>
                    ))}
                  </div>
                  <select
                    aria-label="负面固定提示词分隔符"
                    className={styles.miniSelect}
                    value={config.negative.separator}
                    disabled={disabled}
                    onChange={(e) => updateSlot('negative', { separator: e.target.value as PromptSeparator })}
                  >
                    {SEPARATOR_OPTIONS.map((opt) => (
                      <option key={opt.value} value={opt.value}>{opt.label}</option>
                    ))}
                  </select>
                </div>
              </div>
              <textarea
                aria-label="负面固定提示词"
                value={config.negative.text}
                disabled={disabled}
                rows={2}
                placeholder="固定负面提示词，例如：lowres, blurry, bad anatomy..."
                onChange={(e) => updateSlot('negative', { text: e.target.value })}
                onKeyDown={handleKeyDown}
              />
              <TagCapsuleEditor
                value={config.negative.text}
                onChange={(next) => updateSlot('negative', { text: next })}
                disabled={disabled}
                storageKey="fixed-negative"
                scopeKey={scopeKey}
                defaultOpen={false}
                compact
                onToast={onToast}
              />
            </div>
          )}

          {/* 最终生效预览 */}
          {(posActive || negActive) && (
            <div className={styles.fixedPromptPreview} aria-live="polite">
              <div className={styles.fixedPromptPreviewHead}>
                <span>最终生效预览</span>
                {syncing && <small className="muted">同步中…</small>}
              </div>
              {posActive && positivePreviewResult && (
                positivePreviewResult.ok ? (
                  positiveIsJson ? (
                    <JsonCodeBlock
                      defaultOpen
                      summary="正面（JSON 合并结果）"
                      pretty={positivePreviewResult.text}
                      compact={(() => {
                        const parsed = tryParseJsonContainer(positivePreviewResult.text);
                        return parsed ? JSON.stringify(parsed) : undefined;
                      })()}
                    />
                  ) : (
                    <p className={styles.fixedPromptPreviewLine}>
                      <strong>正面：</strong>
                      <span>{positivePreviewResult.text}</span>
                    </p>
                  )
                ) : (
                  <p className="status error" role="alert">{positivePreviewResult.error}</p>
                )
              )}
              {negActive && negativePreviewResult && (
                negativePreviewResult.ok ? (
                  negativeIsJson ? (
                    <JsonCodeBlock defaultOpen summary="负面（JSON 合并结果）" pretty={negativePreviewResult.text} />
                  ) : (
                    <p className={styles.fixedPromptPreviewLine}>
                      <strong>负面：</strong>
                      <span>{negativePreviewResult.text}</span>
                    </p>
                  )
                ) : (
                  <p className="status error" role="alert">{negativePreviewResult.error}</p>
                )
              )}
            </div>
          )}

          {!posActive && !negActive && syncing && (
            <p className="muted small">正在同步固定提示词…</p>
          )}
        </div>
      )}
    </div>
  );
}
