import { useEffect, useRef, useState } from 'react';
import { Clipboard, ImageUp, ScanText, X } from 'lucide-react';
import {
  ApiError, REVERSE_STYLE_LABELS, apiMessage, assetUrl, cancelGpuJob, createReverseJob,
  deleteReverseStage, getGpuJob, getReferenceAssets, getReverseCatalog, previewReverseJob, stageReverseImage,
  type GalleryAsset, type GpuJob, type Provider, type ReverseBinding, type ReverseCatalog, type ReversePreview,
  type ReverseSelection, type ReverseStage, type ReverseStyle, type ReverseSubmission, type ReverseTarget,
} from '../lib/gpu-api';
import { joinPromptParts } from '../lib/fixed-prompts';
import { parseJsonPrompt } from '../lib/json-prompt';
import { jobStageLabel, jobStateLabel } from '../lib/job-stage-rows';
import { useBodyScrollLock } from '../lib/modal-scroll-lock';
import { keyId, terminalStates } from '../lib/ui-helpers';
import type { GpuAccount } from './AccountDirectory';
import { StageTimelineBar } from './StageTimelineBar';
import styles from '../gpu.module.css';

const FAMILY_NAMES = { wd14: 'WD14 v3', joycaption: 'JoyCaption Beta One', qwen_vl: 'Qwen-VL' };
const RELATIONS = { match: '同规格', downgrade: '降级复用', upgrade: '高于所选' };
const STAGES = ['reverse_prepare_runtime', 'reverse_download_model', 'reverse_model_reuse', 'reverse_free_memory', 'reverse_infer'];
const NATURAL_LANGUAGE_STYLES: ReverseStyle[] = ['english_detailed', 'english_concise', 'chinese_detailed'];

function specName(spec?: ReverseTarget['effective_spec'] | null) {
  if (!spec) return '';
  if (spec.variant === 'VARIANT_CPU') return 'CPU';
  return `${spec.accelerator}${spec.shape === 'SHAPE_HIGHMEM' ? ' 高内存' : ''}`;
}

function targetKey(target: ReverseTarget) {
  return target.target_instance_id || 'new';
}

export type ReverseApplyMode = 'replace' | 'append' | 'merge';

export function ImageReverseModal({
  projectId, workflow, promptIsJson, realEnabled, initialProvider, initialAccount, accounts, referenceId,
  initialJob, onJob, onClose, onApply, onRatio,
}: {
  projectId: string;
  workflow: ReverseBinding | null;
  promptIsJson: boolean;
  realEnabled: boolean;
  initialProvider: Provider;
  initialAccount?: string | null;
  accounts: GpuAccount[];
  referenceId?: string;
  initialJob?: GpuJob | null;
  onJob: (job: GpuJob) => void;
  onClose: () => void;
  onApply: (text: string, mode: ReverseApplyMode) => string | undefined;
  onRatio?: (width: number, height: number) => void;
}) {
  const dialog = useRef<HTMLDialogElement>(null);
  const fileInput = useRef<HTMLInputElement>(null);
  const stageRef = useRef<ReverseStage | null>(null);
  const alive = useRef(false);
  const pending = useRef<{ key: string; body: ReverseSubmission } | null>(null);
  const bound = useRef(false);
  const [stage, setStage] = useState<ReverseStage | null>(null);
  const [url, setUrl] = useState('');
  const [picking, setPicking] = useState(false);
  const [assets, setAssets] = useState<GalleryAsset[] | null>(null);
  const [busy, setBusy] = useState('');
  const [error, setError] = useState('');
  const [notice, setNotice] = useState('');
  const [catalog, setCatalog] = useState<ReverseCatalog | null>(null);
  const [provider, setProvider] = useState<Provider>(realEnabled ? initialProvider : 'mock');
  const [account, setAccount] = useState(initialAccount || '');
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
  const [general, setGeneral] = useState('0.35');
  const [character, setCharacter] = useState('0.85');
  const [rating, setRating] = useState(false);
  const [replaceUnderscores, setReplaceUnderscores] = useState(true);
  const [preview, setPreview] = useState<ReversePreview | null>(null);
  const [selected, setSelected] = useState('');
  const [shortening, setShortening] = useState(false);
  const [job, setJob] = useState<GpuJob | null>(initialJob || null);
  const [result, setResult] = useState(initialJob?.reverse_result?.prompt_text || '');
  const [captionResult, setCaptionResult] = useState(initialJob?.reverse_result?.caption_text || '');
  const [tagsResult, setTagsResult] = useState(initialJob?.reverse_result?.tags_text || '');
  const [freeResult, setFreeResult] = useState(false);
  const [mismatchAccepted, setMismatchAccepted] = useState(false);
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
    void getReverseCatalog(provider, provider === 'colab' ? account : '', controller.signal).then((next) => {
      if (!controller.signal.aborted) setCatalog(next);
    }).catch((cause) => {
      if (!controller.signal.aborted) setError(apiMessage(cause));
    });
    return () => controller.abort();
  }, [account, initialJob, provider]);

  const jobId = job?.id;
  const active = Boolean(jobId && !terminalStates.has(job?.state || ''));
  useEffect(() => {
    if (!jobId || !active) return;
    let live = true;
    let timer = 0;
    async function poll() {
      try {
        const next = await getGpuJob(jobId!);
        if (!live) return;
        setJob(next);
        if (next.reverse_result) {
          setResult(next.reverse_result.prompt_text);
          setCaptionResult(next.reverse_result.caption_text || '');
          setTagsResult(next.reverse_result.tags_text || '');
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

  const captionModels = catalog?.models.filter((item) => item.output_styles.some((s) => NATURAL_LANGUAGE_STYLES.includes(s))) || [];
  const tagModels = catalog?.models.filter((item) => item.output_styles.includes('danbooru_tags')) || [];
  const effectiveModelKey = reverseMode === 'dual'
    ? (captionModels.some((item) => item.model_key === modelKey) ? modelKey : captionModels[0]?.model_key || modelKey)
    : modelKey;
  const model = catalog?.models.find((item) => item.model_key === effectiveModelKey);
  const availableStyles = reverseMode === 'dual'
    ? model?.output_styles.filter((item) => NATURAL_LANGUAGE_STYLES.includes(item))
    : model?.output_styles.filter((item) => item !== 'workflow_json' || (promptIsJson && workflow));
  const currentStyle = availableStyles?.includes(style)
    ? style
    : availableStyles?.[0] || (reverseMode === 'dual' ? 'english_detailed' : 'danbooru_tags');
  const canIncludeTags = Boolean(reverseMode === 'single' && model && model.family !== 'wd14' && NATURAL_LANGUAGE_STYLES.includes(currentStyle));
  const currentTagModelKey = tagModels.some((item) => item.model_key === tagModelKey)
    ? tagModelKey
    : tagModels[0]?.model_key || tagModelKey;
  const effectiveTagModelKey = reverseMode === 'dual'
    ? (tagModels.length ? currentTagModelKey : null)
    : (canIncludeTags && includeTags ? effectiveModelKey : null);
  const tagModel = effectiveTagModelKey ? catalog?.models.find((item) => item.model_key === effectiveTagModelKey) : undefined;
  const usesWd14 = model?.family === 'wd14' || tagModel?.family === 'wd14';
  const usesVlm = Boolean(model && model.family !== 'wd14');
  const requiredModelKeys = effectiveTagModelKey && effectiveTagModelKey !== effectiveModelKey
    ? [effectiveModelKey, effectiveTagModelKey]
    : [effectiveModelKey];
  const specs = catalog?.specs.filter((item) => requiredModelKeys.every((key) => item.eligible_models.includes(key))) || [];
  const chosenSpec = specs.find((item) => JSON.stringify(item.key) === specIndex) || specs[0];
  const selection: ReverseSelection = {
    provider, model_key: effectiveModelKey, tag_model_key: effectiveTagModelKey, compute_spec: chosenSpec?.key || null,
    account_id: provider === 'colab' && account ? account : null, lifecycle,
    retain_idle_minutes: Number(idle), max_runtime_minutes: Number(limit),
  };
  const targets = preview ? [preview.create_new, ...preview.reusable_instances] : [];
  const target = targets.find((item) => targetKey(item) === selected);
  const binding = job?.reverse_request?.workflow_binding;
  const isJson = job?.reverse_result?.format === 'json';
  const isDual = Boolean(!freeResult && job?.reverse_result && (
    job.reverse_result.format === 'dual'
    || (job.reverse_result.caption_text != null && job.reverse_result.tags_text != null)
  ));
  const combinedResult = joinPromptParts(captionResult, tagsResult, 'comma');
  const mismatch = Boolean(binding && (!workflow || workflow.workflow_id !== binding.workflow_id ||
    String(workflow.workflow_version) !== String(binding.workflow_version)));
  const dimensions = stage
    ? { orig_width: stage.orig_width, orig_height: stage.orig_height }
    : job?.reverse_request?.source_summary;
  const jsonValid = !isJson || parseJsonPrompt(result).ok;

  async function stageSource(source: Parameters<typeof stageReverseImage>[0]) {
    if (busy || job || preview) return;
    setBusy('stage');
    setError('');
    setNotice('');
    setFreeResult(false);
    try {
      const next = await stageReverseImage(source);
      if (!alive.current) {
        void deleteReverseStage(next.staged_image_id).catch(() => {});
        return;
      }
      const previous = stageRef.current;
      stageRef.current = next;
      setStage(next);
      setPicking(false);
      if (previous) void deleteReverseStage(previous.staged_image_id).catch(() => {});
    } catch (cause) { if (alive.current) setError(apiMessage(cause)); }
    finally { if (alive.current) setBusy(''); }
  }

  async function chooseAsset() {
    setPicking(!picking);
    if (assets || picking) return;
    setBusy('assets');
    setError('');
    try { setAssets((await getReferenceAssets()).filter((item) => item.mime?.startsWith('image/'))); }
    catch (cause) { setError(apiMessage(cause)); }
    finally { setBusy(''); }
  }

  async function loadPreview() {
    if (!stage || busy || !model) return;
    const validMinutes = (value: number) => Number.isSafeInteger(value) && value >= 1;
    if (!validMinutes(selection.retain_idle_minutes) || !validMinutes(selection.max_runtime_minutes)) {
      setError('空闲保留时间和运行时长应为至少 1 分钟的整数');
      return;
    }
    if (usesWd14 && [general, character].some((value) => !value.trim() || !(Number(value) >= 0 && Number(value) <= 1))) {
      setError('阈值必须在 0 到 1 之间');
      return;
    }
    setBusy('preview');
    setError('');
    try {
      setPreview(await previewReverseJob(selection));
      setSelected('');
      setShortening(false);
    } catch (cause) { setError(apiMessage(cause)); }
    finally { setBusy(''); }
  }

  async function submit() {
    if (!target?.selectable || !stage || busy || (target.will_shorten_lifetime && !shortening)) return;
    const body: ReverseSubmission = {
      ...selection, project_id: projectId, staged_image_id: stage.staged_image_id,
      target_mode: target.target_mode, target_instance_id: target.target_instance_id || null,
      confirm_lifetime_shortening: shortening, output_style: currentStyle,
      ...(currentStyle === 'workflow_json' && workflow ? {
        workflow_id: workflow.workflow_id, workflow_version: workflow.workflow_version,
      } : {}),
      extra_instruction: usesVlm ? extra : '', wd14_general_threshold: Number(general),
      wd14_character_threshold: Number(character), wd14_keep_rating: rating, wd14_replace_underscores: replaceUnderscores,
    };
    if (!pending.current || JSON.stringify(pending.current.body) !== JSON.stringify(body)) {
      pending.current = { key: keyId(), body };
    }
    setBusy('submit');
    setError('');
    try {
      const next = await createReverseJob(pending.current.body, pending.current.key);
      bound.current = true;
      setJob(next);
      setResult(next.reverse_result?.prompt_text || '');
      setCaptionResult(next.reverse_result?.caption_text || '');
      setTagsResult(next.reverse_result?.tags_text || '');
      onJob(next);
    } catch (cause) {
      if (!(cause instanceof ApiError) || cause.status === 0 || cause.status >= 500) {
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
  const timings = (job?.timings || job?.worker_timings || {}) as Record<string, number>;
  const timeline = STAGES.filter((key) => key in timings || key === job?.stage).map((key) => ({
    key, label: jobStageLabel(key), seconds: typeof timings[key] === 'number' ? timings[key] : null,
    status: key === job?.stage && active ? 'in_progress' as const : job?.state === 'failed' && key === job?.stage
      ? 'failed' as const : 'completed' as const,
  }));

  return (
    <dialog ref={dialog} className={`${styles.dialog} ${styles.reverseDialog}`} aria-labelledby="image-reverse-title"
      onCancel={(event) => { event.preventDefault(); close(); }}
      onClick={(event) => { if (event.target === event.currentTarget) close(); }}
      onPaste={(event) => {
        const file = Array.from(event.clipboardData.files).find((item) => item.type.startsWith('image/'));
        if (file && !job && !preview) { event.preventDefault(); void stageSource(file); }
      }}>
      <div className={styles.cardHead}>
        <h2 id="image-reverse-title"><ScanText size={18} aria-hidden /> 图片反推</h2>
        <button type="button" className={styles.iconGhost} aria-label="关闭图片反推" disabled={busy === 'submit'} onClick={close}><X size={19} /></button>
      </div>
      {error && <p role="alert" className="status error">{error}</p>}
      {notice && <p role="status" className="muted small">{notice}</p>}

      {!job && !preview && !freeResult && <>
        <section className={styles.reverseSource} onDragOver={(event) => event.preventDefault()} onDrop={(event) => {
          event.preventDefault();
          const file = event.dataTransfer.files[0];
          if (file) void stageSource(file);
        }}>
          <input ref={fileInput} type="file" hidden accept="image/png,image/jpeg,image/webp,image/gif,image/bmp"
            onChange={(event) => {
              const file = event.currentTarget.files?.[0];
              event.currentTarget.value = '';
              if (file) void stageSource(file);
            }} />
          {stage && <img className={styles.reverseThumbnail} src={stage.thumbnail} alt="反推图片预览" />}
          <div className={styles.stack}>
            <button type="button" className="button secondary small" disabled={Boolean(busy)}
              onClick={() => fileInput.current?.click()}><ImageUp size={16} />{stage ? '更换本地图片' : '上传图片'}</button>
            <span className="muted small">{stage ? `${stage.orig_width} × ${stage.orig_height}` : '可拖拽或粘贴图片 · 最大 20 MiB'}</span>
          </div>
        </section>
        <form className={styles.reverseUrl} onSubmit={(event) => {
          event.preventDefault();
          if (url.trim()) void stageSource({ source_kind: 'url', url: url.trim() });
        }}>
          <input aria-label="图片 URL" placeholder="https:// 图片地址" value={url} onChange={(event) => setUrl(event.target.value)} />
          <button type="submit" className="button secondary small" disabled={Boolean(busy) || !url.trim()}>加载 URL</button>
        </form>
        <div className={styles.reverseActions}>
          <button type="button" className="button secondary small" disabled={!referenceId || Boolean(busy)}
            onClick={() => referenceId && void stageSource({ source_kind: 'asset', asset_id: referenceId })}>使用当前参考图</button>
          <button type="button" className="button secondary small" disabled={Boolean(busy)}
            aria-expanded={picking} onClick={() => void chooseAsset()}>从作品库选图</button>
        </div>
        {busy === 'stage' && <p role="status" className="muted small">正在加载图片…</p>}
        {picking && <div className={styles.reverseAssets}>
          {busy === 'assets' && <p role="status" className="small muted">正在读取作品库…</p>}
          {assets?.length === 0 && <p className="muted small">作品库暂无图片</p>}
          {assets?.map((asset) => <button type="button" key={asset.id} disabled={Boolean(busy)} className="button secondary small"
            onClick={() => void stageSource({ source_kind: 'asset', asset_id: asset.id })}>
            <img src={assetUrl(asset, true)} alt="" loading="lazy" />{asset.filename || asset.id}
          </button>)}
        </div>}
        <p className="muted small">临时上传和 URL 图片用完即销毁，任务只保留结果和来源摘要。</p>
        {stage?.embedded_prompt.detected && <div className={styles.reverseNotice}>
          <strong>检测到 PNG 内嵌提示词</strong>
          <button type="button" className="button secondary small" onClick={() => {
            setResult(stage.embedded_prompt.prompt_text || ''); setFreeResult(true); setError('');
          }}>免费直读</button>
        </div>}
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
                {(Object.keys(FAMILY_NAMES) as ReverseCatalog['models'][number]['family'][]).map((family) =>
                  <optgroup key={family} label={FAMILY_NAMES[family]}>
                    {catalog?.models.filter((item) => item.family === family).map((item) =>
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
          <summary>WD14 标签阈值</summary>
          <div className={`foldContent ${styles.reverseGrid}`}>
            <label className="field">通用阈值<input type="number" min="0" max="1" step="0.01" value={general} onChange={(e) => setGeneral(e.target.value)} /></label>
            <label className="field">角色阈值<input type="number" min="0" max="1" step="0.01" value={character} onChange={(e) => setCharacter(e.target.value)} /></label>
            <label className={styles.checkRow}><input type="checkbox" checked={rating} onChange={(e) => setRating(e.target.checked)} />保留评分标签</label>
            <label className={styles.checkRow}><input type="checkbox" checked={replaceUnderscores} onChange={(e) => setReplaceUnderscores(e.target.checked)} />下划线换为空格</label>
          </div>
        </details>}
        {usesVlm && <label className="field">{effectiveTagModelKey ? '附加指令（选填，仅作用于自然语言描述）' : '附加指令（选填）'}
          <textarea maxLength={500} rows={2} value={extra} onChange={(e) => setExtra(e.target.value)} />
        </label>}
        <details className="foldable">
          <summary>算力与保留 · {provider === 'mock' ? '离线模拟' : 'Colab'}{chosenSpec ? ` · ${specName(chosenSpec.key)}` : ''} · {idle} 分钟</summary>
          <div className={`foldContent ${styles.reverseGrid}`}>
            <label className="field">运行方式
              <select value={provider} onChange={(e) => { setProvider(e.target.value as Provider); setSpecIndex(''); }}>
                <option value="mock">离线模拟</option>
                {realEnabled && <option value="colab">Colab</option>}
              </select>
            </label>
            <label className="field">新建规格
              <select value={chosenSpec ? JSON.stringify(chosenSpec.key) : ''} onChange={(e) => setSpecIndex(e.target.value)}>
                {!specs.length && <option value="">暂无可用规格</option>}
                {specs.map((item) => <option key={JSON.stringify(item.key)} value={JSON.stringify(item.key)}>{specName(item.key)}</option>)}
              </select>
            </label>
            {provider === 'colab' && <label className="field">新建实例账号
              <select value={account} onChange={(e) => { setAccount(e.target.value); setSpecIndex(''); }}>
                <option value="">自动选择</option>
                {accounts.map((item) => <option key={item.account_id} value={item.account_id}>{item.alias}</option>)}
              </select>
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
        {catalog?.spec_error && <p className="muted small">{catalog.spec_error}</p>}
        <button className="button" type="button" disabled={!stage || !model || Boolean(busy)} onClick={() => void loadPreview()}>
          {busy === 'preview' ? '正在检查可用实例…' : '开始反推'}
        </button>
      </>}

      {preview && !job && <section className={styles.stack} aria-label="确认反推算力">
        <h3>确认反推算力</h3>
        <div className={styles.reverseTargets} role="radiogroup" aria-label="选择反推实例">
          {targets.map((option) => <label className={styles.reverseTarget} key={targetKey(option)} data-disabled={!option.selectable}>
            <input type="radio" name="reverse-target" checked={selected === targetKey(option)}
              disabled={!option.selectable || Boolean(busy)} onChange={() => { setSelected(targetKey(option)); setShortening(false); }} />
            <span>
              <strong>{option.target_mode === 'create_new' ? '新建所选规格' : (option.instance_label || '复用实例')} · {specName(option.effective_spec) || '未选规格'}</strong>
              <span className="muted small">{[
                option.instance_pool === 'native' ? '原生域' : '创作域',
                option.spec_relation && RELATIONS[option.spec_relation], option.cached_model_hit && '模型已缓存',
                option.hourly_rate != null && `${option.hourly_rate.toFixed(2)} CU/小时`,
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

      {job && <>
        <p role="status" className="small">{jobStateLabel(job.state)}{job.stage && ` · ${jobStageLabel(job.stage)}`}</p>
        <StageTimelineBar title="反推进度" items={timeline} />
        {active && <div className={styles.reverseActions}>
          <button className="button secondary" type="button" disabled={Boolean(busy) || job.cancel_requested === true} onClick={() => void cancel()}>
            {job.cancel_requested ? '正在取消…' : '取消反推'}
          </button>
          <span className="muted small">关闭弹窗后可在任务页查看进度。</span>
        </div>}
        {job.error_message && <p role="alert" className="status error">{job.error_message}</p>}
      </>}

      {((job?.reverse_result && !active) || freeResult) && (isDual ? <>
        <section className={styles.reverseResultBlock} aria-label="自然语言反推结果">
          <label className="field">自然语言<textarea rows={5} value={captionResult} onChange={(e) => setCaptionResult(e.target.value)} /></label>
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
          <label className="field">Danbooru 标签<textarea rows={4} value={tagsResult} onChange={(e) => setTagsResult(e.target.value)} /></label>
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
      </> : <>
        {mismatch && <div className={styles.reverseNotice}>
          <strong>当前已切换工作流，JSON 结构可能不匹配</strong>
          <label className={styles.checkRow}><input type="checkbox" checked={mismatchAccepted}
            onChange={(e) => setMismatchAccepted(e.target.checked)} />确认填入当前工作流</label>
        </div>}
        {!jsonValid && <p role="alert" className="status error">请先修正结果中的 JSON 再回填。</p>}
        <label className="field">反推结果<textarea rows={8} value={result} onChange={(e) => setResult(e.target.value)} /></label>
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
      </>)}
    </dialog>
  );
}
