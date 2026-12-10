import { useCallback, useEffect, useMemo, useState } from 'react';
import {
  AlertTriangle,
  Cpu,
  Loader2,
  RefreshCw,
  Server,
  Sparkles,
  X,
} from 'lucide-react';
import { apiMessage, getGoogleAccounts, type GoogleAccount } from '../lib/gpu-api';
import {
  previewDatasetCaption,
  submitDatasetCaptionJob,
  type CaptionComputeOption,
  type CaptionEngineKey,
  type CaptionPreviewResponse,
  type CaptionRunRecord,
  type TrainDataset,
} from '../lib/train-api';
import styles from './TrainStudio.module.css';

const ENGINE_GROUPS: Array<{
  title: string;
  engines: Array<{ key: CaptionEngineKey; name: string; compute: string; hint: string }>;
}> = [
  {
    title: 'Colab CPU 标签器（超低价）',
    engines: [
      { key: 'wd14-swinv2-v3', name: 'WD14 SwinV2 v3', compute: 'CPU', hint: 'Anima 主力 · ~0.07 CU/h' },
      { key: 'wd14-eva02-large-v3', name: 'WD14 EVA02-Large v3', compute: 'CPU', hint: '高精度角色细节标签' },
    ],
  },
  {
    title: 'Colab T4 常驻 llama-server（自然语言 / 双模态）',
    engines: [
      { key: 'qwen3-vl-8b-instruct-q4', name: 'Qwen3-VL-8B Instruct', compute: 'T4', hint: 'Krea-2 / MOSS / Anima 细节最强' },
      { key: 'qwen25-vl-7b-captioner-relaxed-q4', name: 'Qwen2.5-VL-7B Relaxed', compute: 'T4', hint: '生图专精、无审查叙事' },
      { key: 'joycaption-beta-one-q4', name: 'JoyCaption Beta One', compute: 'T4', hint: '欧美/二次元风格化描述' },
      { key: 'anima-dual', name: 'Anima 双模态串联', compute: 'T4', hint: 'WD14 标签 + Qwen3-VL 描述一次输出' },
    ],
  },
  {
    title: '免 GPU 备选通道（零 CU）',
    engines: [
      { key: 'hf_space_wd14', name: 'HF Space WD14', compute: '免 GPU', hint: '外部免费补标（勿传私密图）' },
      { key: 'llm_api', name: '外部 LLM 视觉 API', compute: '免 GPU', hint: '调用已配置视觉 LLM 渠道' },
    ],
  },
];

function defaultEngineForArch(arch: TrainDataset['target_arch']): CaptionEngineKey {
  if (arch === 'anima') return 'wd14-swinv2-v3';
  if (arch === 'krea2' || arch === 'moss') return 'qwen3-vl-8b-instruct-q4';
  return 'wd14-swinv2-v3';
}

function defaultTemplateForConcept(concept: TrainDataset['concept_type']): string {
  if (concept === 'style') return 'style_debias';
  if (concept === 'character') return 'character_debias';
  return 'objective_full';
}

export function DatasetCaptionModal({
  open,
  dataset,
  resumeRun,
  onClose,
  onSubmitted,
  onToast,
}: {
  open: boolean;
  dataset: TrainDataset;
  resumeRun?: CaptionRunRecord | null;
  onClose: () => void;
  onSubmitted: (run: CaptionRunRecord) => void;
  onToast?: (message: string, tone?: 'info' | 'success' | 'warning' | 'error') => void;
}) {
  const [engine, setEngine] = useState<CaptionEngineKey>(() =>
    resumeRun?.engine || defaultEngineForArch(dataset.target_arch),
  );
  const [overwriteMode, setOverwriteMode] = useState<'uncaptioned_only' | 'overwrite_all'>('uncaptioned_only');
  const [retryFailed, setRetryFailed] = useState(true);
  const [promptTemplate, setPromptTemplate] = useState<string>(() => defaultTemplateForConcept(dataset.concept_type));
  const [customUserPrompt, setCustomUserPrompt] = useState(dataset.default_caption_prompt || '');
  const [savePromptToDataset, setSavePromptToDataset] = useState(false);
  const [prependTrigger, setPrependTrigger] = useState(Boolean(dataset.trigger_word));
  const [lifecycle, setLifecycle] = useState<'save' | 'retain'>('save');
  const [retainIdleMinutes, setRetainIdleMinutes] = useState(10);
  const [accountId, setAccountId] = useState<string>('');
  const [accounts, setAccounts] = useState<GoogleAccount[]>([]);
  const [llmProviderId, setLlmProviderId] = useState<string>('');

  const [preview, setPreview] = useState<CaptionPreviewResponse | null>(null);
  const [previewLoading, setPreviewLoading] = useState(false);
  const [previewError, setPreviewError] = useState('');
  const [selectedChoiceKey, setSelectedChoiceKey] = useState<string>('create_new');
  const [confirmShortening, setConfirmShortening] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [submitError, setSubmitError] = useState('');
  const [idempotencyKey, setIdempotencyKey] = useState<string>('');

  // Reset modal state on open
  useEffect(() => {
    if (!open) return;
    setEngine(resumeRun?.engine || defaultEngineForArch(dataset.target_arch));
    setOverwriteMode('uncaptioned_only');
    setRetryFailed(true);
    setPromptTemplate(defaultTemplateForConcept(dataset.concept_type));
    setCustomUserPrompt(dataset.default_caption_prompt || '');
    setSavePromptToDataset(false);
    setPrependTrigger(Boolean(dataset.trigger_word));
    setLifecycle('save');
    setRetainIdleMinutes(10);
    setConfirmShortening(false);
    setSubmitError('');
    setIdempotencyKey(`caption-${dataset.id}-${Date.now()}-${Math.random().toString(36).slice(2, 8)}`);

    const controller = new AbortController();
    void getGoogleAccounts(controller.signal)
      .then((rows) => {
        const usable = (rows || []).filter((a) => a.state !== 'archived' && a.enabled !== false && a.colab?.connected);
        setAccounts(usable);
      })
      .catch(() => {});
    return () => controller.abort();
  }, [open, dataset.id, dataset.target_arch, dataset.concept_type, dataset.default_caption_prompt, dataset.trigger_word, resumeRun?.id, resumeRun?.engine]);

  const loadPreview = useCallback(async () => {
    if (!open) return;
    setPreviewLoading(true);
    setPreviewError('');
    try {
      const res = await previewDatasetCaption(dataset.id, {
        engine,
        account_id: accountId || undefined,
        lifecycle,
        retain_idle_minutes: lifecycle === 'retain' ? retainIdleMinutes : 0,
        overwrite_mode: overwriteMode,
        resume_from_run_id: resumeRun?.id || undefined,
        retry_failed: resumeRun ? retryFailed : false,
        llm_provider_id: llmProviderId || undefined,
      });
      setPreview(res);
      if (res.recommendation.target_mode === 'reuse_instance' && res.recommendation.target_instance_id) {
        setSelectedChoiceKey(`reuse:${res.recommendation.target_instance_id}`);
      } else {
        setSelectedChoiceKey(res.create_new.target_mode);
      }
      if (!llmProviderId && res.llm_vision_providers?.length) {
        setLlmProviderId(res.llm_vision_providers[0].id);
      }
    } catch (err) {
      setPreviewError(apiMessage(err));
    } finally {
      setPreviewLoading(false);
    }
  }, [open, dataset.id, engine, accountId, lifecycle, retainIdleMinutes, overwriteMode, resumeRun, retryFailed, llmProviderId]);

  useEffect(() => {
    if (!open) return;
    void loadPreview();
  }, [open, loadPreview]);

  const usesVlmPrompt = useMemo(
    () => engine !== 'wd14-swinv2-v3' && engine !== 'wd14-eva02-large-v3' && engine !== 'hf_space_wd14',
    [engine],
  );
  const isCloudFree = engine === 'hf_space_wd14' || engine === 'llm_api';

  const selectedOption: CaptionComputeOption | null = useMemo(() => {
    if (!preview) return null;
    if (selectedChoiceKey.startsWith('reuse:')) {
      const id = selectedChoiceKey.slice('reuse:'.length);
      return preview.reusable_instances.find((item) => item.target_instance_id === id) || preview.create_new;
    }
    return preview.create_new;
  }, [preview, selectedChoiceKey]);

  async function handleSubmit() {
    if (!preview || !selectedOption || !selectedOption.selectable || submitting) return;
    setSubmitting(true);
    setSubmitError('');
    try {
      const run = await submitDatasetCaptionJob(
        dataset.id,
        {
          engine,
          provider: preview.provider,
          account_id: selectedOption.target_mode === 'create_new' ? (accountId || undefined) : undefined,
          lifecycle,
          retain_idle_minutes: lifecycle === 'retain' ? retainIdleMinutes : 0,
          overwrite_mode: overwriteMode,
          resume_from_run_id: resumeRun?.id || undefined,
          retry_failed: resumeRun ? retryFailed : false,
          target_mode: selectedOption.target_mode,
          target_instance_id: selectedOption.target_instance_id || undefined,
          confirm_lifetime_shortening: confirmShortening,
          prompt_template: promptTemplate,
          custom_user_prompt: promptTemplate === 'custom' ? customUserPrompt.trim() : undefined,
          save_prompt_to_dataset: promptTemplate === 'custom' && savePromptToDataset,
          prepend_trigger: prependTrigger,
          llm_provider_id: engine === 'llm_api' ? (llmProviderId || undefined) : undefined,
        },
        idempotencyKey,
      );
      onToast?.(
        `批量打标任务已提交（共 ${run.total_count} 张，引擎：${run.engine_label || run.engine}）`,
        'success',
      );
      onSubmitted(run);
      onClose();
    } catch (err) {
      setSubmitError(apiMessage(err));
    } finally {
      setSubmitting(false);
    }
  }

  if (!open) return null;

  const targetCount = preview?.target_summary.target_count ?? 0;

  return (
    <div className={styles.modalBackdrop} role="presentation" onClick={() => !submitting && onClose()}>
      <section
        className={`${styles.modalCard} ${styles.captionModalCard}`}
        role="dialog"
        aria-modal="true"
        aria-label={resumeRun ? '续跑批量打标' : 'Colab 批量打标'}
        onClick={(e) => e.stopPropagation()}
      >
        <div className={styles.modalHeader}>
          <div>
            <h3>
              <Sparkles size={16} aria-hidden />{' '}
              {resumeRun ? '续跑未完成批量打标' : 'Colab 批量打标'}
            </h3>
            <div className="muted small">
              数据集：{dataset.name}
              {dataset.trigger_word ? ` · 触发词：${dataset.trigger_word}` : ''}
            </div>
          </div>
          <button
            type="button"
            className="button ghost small"
            disabled={submitting}
            onClick={onClose}
            aria-label="关闭弹窗"
          >
            <X size={15} aria-hidden />
          </button>
        </div>

        <div className={styles.captionModalBody}>
          {/* 1. Engine picker */}
          <div className={styles.captionSection}>
            <div className={styles.captionSectionTitle}>1. 选择打标引擎</div>
            {ENGINE_GROUPS.map((group) => (
              <div key={group.title} className={styles.captionEngineGroup}>
                <div className="muted small" style={{ marginBottom: 6 }}>{group.title}</div>
                <div className={styles.captionEngineGrid}>
                  {group.engines.map((item) => (
                    <button
                      key={item.key}
                      type="button"
                      className={styles.captionOptionCard}
                      data-active={engine === item.key}
                      onClick={() => setEngine(item.key)}
                    >
                      <div className={styles.captionOptionHead}>
                        <strong>{item.name}</strong>
                        <span className={styles.badge}>{item.compute}</span>
                      </div>
                      <span className="muted small">{item.hint}</span>
                    </button>
                  ))}
                </div>
              </div>
            ))}
          </div>

          {/* 2. Target scope & prompt options */}
          <div className={styles.captionSection}>
            <div className={styles.captionSectionTitle}>2. 打标范围与提示词策略</div>
            {resumeRun ? (
              <div className={styles.captionNotice}>
                <div>
                  续跑模式（来源批次 <code>{resumeRun.id.slice(0, 14)}</code>）：自动跳过已完成{' '}
                  <strong>{preview?.target_summary.skipped_completed_count ?? resumeRun.completed_count}</strong> 张，
                  挂起人工冲突 <strong>{preview?.target_summary.held_conflict_count ?? resumeRun.conflict_count}</strong> 张，
                  重跑未确认 <strong>{preview?.target_summary.unacked_count ?? resumeRun.unacked_count}</strong> 张。
                </div>
                <label className={styles.toggleSwitch} style={{ marginTop: 6 }}>
                  <input
                    type="checkbox"
                    checked={retryFailed}
                    onChange={(e) => setRetryFailed(e.target.checked)}
                  />
                  <span className="small">同时重试上次失败项（{resumeRun.failed_count} 张）</span>
                </label>
              </div>
            ) : (
              <div className={styles.filterChips}>
                <button
                  type="button"
                  className={styles.chipButton}
                  data-active={overwriteMode === 'uncaptioned_only'}
                  onClick={() => setOverwriteMode('uncaptioned_only')}
                >
                  仅标注空白图片（推荐）
                </button>
                <button
                  type="button"
                  className={styles.chipButton}
                  data-active={overwriteMode === 'overwrite_all'}
                  onClick={() => setOverwriteMode('overwrite_all')}
                >
                  重标全部纳入训练图片
                </button>
              </div>
            )}

            {dataset.trigger_word && engine !== 'anima-dual' && (
              <label className={styles.toggleSwitch}>
                <input
                  type="checkbox"
                  checked={prependTrigger}
                  onChange={(e) => setPrependTrigger(e.target.checked)}
                />
                <span className="small">自动前置触发词「{dataset.trigger_word}」</span>
              </label>
            )}
            {engine === 'anima-dual' && (
              <div className="muted small">
                Anima 双模态规范格式：
                <code>
                  {dataset.trigger_word ? `${dataset.trigger_word}, ` : ''}
                  &lt;wd14_tags&gt;. &lt;vlm_caption&gt;
                </code>
              </div>
            )}

            {usesVlmPrompt && (
              <div className={styles.captionPromptBox}>
                <div className={styles.fieldRow}>
                  <label className={styles.fieldLabel}>
                    <span>去偏提示词模板</span>
                    <select
                      className={styles.fieldSelect}
                      value={promptTemplate}
                      onChange={(e) => setPromptTemplate(e.target.value)}
                    >
                      <option value="style_debias">画风去偏（炼画风推荐，省略笔触/画风词）</option>
                      <option value="character_debias">角色去偏（炼角色推荐，弱化固定五官）</option>
                      <option value="objective_full">完整客观（通用 / 概念描述）</option>
                      <option value="custom">自定义提示词</option>
                    </select>
                  </label>
                </div>
                {promptTemplate === 'custom' && (
                  <>
                    <textarea
                      className={styles.captionTextarea}
                      rows={3}
                      placeholder="输入自定义 VLM 打标指令…"
                      value={customUserPrompt}
                      onChange={(e) => setCustomUserPrompt(e.target.value)}
                    />
                    <label className={styles.toggleSwitch}>
                      <input
                        type="checkbox"
                        checked={savePromptToDataset}
                        onChange={(e) => setSavePromptToDataset(e.target.checked)}
                      />
                      <span className="small muted">同时保存为该数据集的默认打标提示词</span>
                    </label>
                  </>
                )}
              </div>
            )}
          </div>

          {/* 3. Compute preview & explicit two-choice cards */}
          <div className={styles.captionSection}>
            <div className={styles.captionSectionHead}>
              <div className={styles.captionSectionTitle}>3. 算力分配预检与显式确认</div>
              <button
                type="button"
                className="button ghost small"
                disabled={previewLoading}
                onClick={() => void loadPreview()}
              >
                <RefreshCw size={13} className={previewLoading ? styles.spin : undefined} aria-hidden /> 刷新预检
              </button>
            </div>

            {!isCloudFree && (
              <div className={styles.fieldRow}>
                <label className={styles.fieldLabel}>
                  <span>新建实例计算账号（可选指定）</span>
                  <select
                    className={styles.fieldSelect}
                    value={accountId}
                    onChange={(e) => setAccountId(e.target.value)}
                  >
                    <option value="">自动选择可用 Colab 账号</option>
                    {accounts.map((acc) => (
                      <option key={acc.account_id} value={acc.account_id}>
                        {acc.alias || acc.email_masked || acc.account_id}
                      </option>
                    ))}
                  </select>
                </label>
                <label className={styles.fieldLabel}>
                  <span>跑完后实例策略</span>
                  <select
                    className={styles.fieldSelect}
                    value={lifecycle === 'save' ? 'save' : `retain:${retainIdleMinutes}`}
                    onChange={(e) => {
                      const val = e.target.value;
                      if (val === 'save') {
                        setLifecycle('save');
                        setRetainIdleMinutes(0);
                      } else {
                        setLifecycle('retain');
                        setRetainIdleMinutes(Number(val.split(':')[1] || 10));
                      }
                    }}
                  >
                    <option value="save">跑完即毁（默认最省 CU）</option>
                    <option value="retain:5">完成后短保留 5 分钟</option>
                    <option value="retain:10">完成后短保留 10 分钟</option>
                    <option value="retain:15">完成后短保留 15 分钟</option>
                  </select>
                </label>
              </div>
            )}

            {engine === 'llm_api' && preview?.llm_vision_providers && preview.llm_vision_providers.length > 0 && (
              <label className={styles.fieldLabel}>
                <span>视觉 LLM 渠道</span>
                <select
                  className={styles.fieldSelect}
                  value={llmProviderId}
                  onChange={(e) => setLlmProviderId(e.target.value)}
                >
                  {preview.llm_vision_providers.map((p) => (
                    <option key={p.id} value={p.id}>
                      {p.name} ({p.model})
                    </option>
                  ))}
                </select>
              </label>
            )}

            {previewLoading && (
              <div className={styles.captionNotice}>
                <Loader2 size={14} className={styles.spin} aria-hidden /> 正在预检待打标图片与可用算力实例…
              </div>
            )}
            {previewError && (
              <div className="status error" role="alert">{previewError}</div>
            )}

            {preview && !previewLoading && (
              <>
                <div className={styles.captionRecommendBanner}>
                  <div>
                    <strong>待打标 {targetCount} 张</strong> · 预计耗时约 <strong>{preview.estimated_minutes}</strong> 分钟 · 传输通道：
                    {preview.download_channel === 'signed_public_url'
                      ? '公网 HMAC 签名只读流式（零 Drive Token）'
                      : preview.download_channel === 'short_lived_drive_token'
                        ? '内网受控短期只读令牌（超 45m 自动刷新）'
                        : '服务端直连'}
                  </div>
                  <div className="muted small" style={{ marginTop: 4 }}>
                    推荐方案：{preview.recommendation.reason}
                  </div>
                </div>

                <div className={styles.captionChoiceList}>
                  {/* Option A: Create new / Cloud free */}
                  <button
                    type="button"
                    className={styles.captionComputeCard}
                    data-active={selectedChoiceKey === preview.create_new.target_mode}
                    disabled={!preview.create_new.selectable}
                    onClick={() => setSelectedChoiceKey(preview.create_new.target_mode)}
                  >
                    <div className={styles.captionOptionHead}>
                      <span>
                        <Cpu size={14} aria-hidden />{' '}
                        <strong>
                          {preview.create_new.target_mode === 'create_new'
                            ? `新建独立 ${preview.create_new.effective_spec.accelerator === 'NONE' ? 'CPU' : preview.create_new.effective_spec.accelerator} 实例`
                            : preview.create_new.target_mode === 'hf_space'
                              ? 'Hugging Face Space 免 GPU 云端'
                              : '外部 LLM 视觉 API（免 GPU）'}
                        </strong>
                      </span>
                      <div style={{ display: 'flex', gap: 6 }}>
                        {preview.recommendation.target_mode === preview.create_new.target_mode && (
                          <span className={styles.badgeAccent}>推荐</span>
                        )}
                        <span className={styles.badge}>
                          {preview.create_new.hourly_rate ? `${preview.create_new.hourly_rate.toFixed(2)} CU/h` : '0 CU/h'}
                        </span>
                      </div>
                    </div>
                    <div className="muted small">
                      {preview.create_new.target_mode === 'create_new'
                        ? (lifecycle === 'save' ? '跑完自动销毁实例（严禁占用炼丹池）' : `跑完短保留 ${retainIdleMinutes} 分钟`)
                        : (preview.create_new.warning || '零 CU 免 GPU 通道')}
                    </div>
                    {preview.create_new.reason && (
                      <div className={styles.captionWarnText}>{preview.create_new.reason}</div>
                    )}
                  </button>

                  {/* Option B: Reusable / Borrowed native instances (NEVER POOL_TRAINING) */}
                  {preview.reusable_instances.map((opt) => {
                    const key = `reuse:${opt.target_instance_id}`;
                    const isRecommended =
                      preview.recommendation.target_mode === 'reuse_instance'
                      && preview.recommendation.target_instance_id === opt.target_instance_id;
                    return (
                      <button
                        key={key}
                        type="button"
                        className={styles.captionComputeCard}
                        data-active={selectedChoiceKey === key}
                        disabled={!opt.selectable}
                        onClick={() => setSelectedChoiceKey(key)}
                      >
                        <div className={styles.captionOptionHead}>
                          <span>
                            <Server size={14} aria-hidden />{' '}
                            <strong>
                              {opt.borrowed_native ? '借用空闲原生 ComfyUI 实例' : '复用空闲打标实例'}
                              （{opt.accelerator === 'NONE' ? 'CPU' : opt.accelerator}）
                            </strong>
                          </span>
                          <div style={{ display: 'flex', gap: 6 }}>
                            {isRecommended && <span className={styles.badgeAccent}>推荐</span>}
                            {opt.cached_model_hit && <span className={styles.badge}>模型已缓存</span>}
                            <span className={styles.badge}>0 等待</span>
                          </div>
                        </div>
                        <div className="muted small">
                          {opt.instance_label || opt.target_instance_id}
                          {opt.warning ? ` · ${opt.warning}` : ''}
                        </div>
                        {opt.overkill_hint && (
                          <div className={styles.captionWarnText}>
                            <AlertTriangle size={12} aria-hidden /> {opt.overkill_hint}
                          </div>
                        )}
                        {opt.reason && (
                          <div className={styles.captionWarnText}>{opt.reason}</div>
                        )}
                      </button>
                    );
                  })}
                </div>

                {selectedOption?.will_shorten_lifetime && (
                  <label className={styles.toggleSwitch}>
                    <input
                      type="checkbox"
                      checked={confirmShortening}
                      onChange={(e) => setConfirmShortening(e.target.checked)}
                    />
                    <span className="small">确认缩短该复用实例的保留时间</span>
                  </label>
                )}
              </>
            )}

            {submitError && (
              <div className="status error" role="alert">{submitError}</div>
            )}
          </div>
        </div>

        <div className={styles.modalFooter}>
          <button
            type="button"
            className="button secondary small"
            disabled={submitting}
            onClick={onClose}
          >
            取消
          </button>
          <button
            type="button"
            className="button primary small"
            disabled={
              submitting
              || previewLoading
              || !selectedOption?.selectable
              || targetCount === 0
              || (Boolean(selectedOption?.will_shorten_lifetime) && !confirmShortening)
            }
            onClick={() => void handleSubmit()}
          >
            {submitting ? (
              <>
                <Loader2 size={14} className={styles.spin} aria-hidden /> 提交中…
              </>
            ) : (
              <>
                <Sparkles size={14} aria-hidden /> 确认开始批量打标（{targetCount} 张）
              </>
            )}
          </button>
        </div>
      </section>
    </div>
  );
}
