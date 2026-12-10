import { useEffect, useMemo, useRef, useState } from 'react';
import {
  AlertTriangle,
  Check,
  CheckCircle2,
  Clock,
  Copy,
  Download,
  ExternalLink,
  Fingerprint,
  HelpCircle,
  KeyRound,
  Link2,
  Loader2,
  Search,
  SlidersHorizontal,
  Sparkles,
  X,
} from 'lucide-react';
import { apiMessage } from '../lib/gpu-api';
import {
  ACTIVE_MODEL_STATES,
  buildExternalSearchUrls,
  buildSourceSearchParams,
  bytesLabel,
  candidatePlatform,
  candidatePlatformLabel,
  CIVITAI_SEARCH_TYPE_OPTIONS,
  CIVITAI_SEARCHABLE_TYPES,
  cleanSearchQuery,
  COMMON_CIVITAI_BASE_MODELS,
  defaultSearchQuery,
  dependencyApi,
  dependencySourceUrl,
  effectiveModelSize,
  formatCompactCount,
  isLookupHashInput,
  libraryApi,
  modelBasename,
  modelStatus,
  readStoredModelSearchPrefs,
  safeRelativePathFor,
  shortHash,
  sourceHostLabel,
  writeStoredModelSearchPrefs,
  type Dependency,
  type LibraryModel,
  type ModelSearchPlatform,
  type ModelTask,
  type ResolvedModelFile,
  type SourceCandidate,
  type SourceSearchAuthStatus,
  type SourceSearchResponse,
} from '../lib/model-library';
import styles from '../gpu.module.css';

type SourceLookup =
  | { kind: 'search' | 'resolve'; pending: true; query?: string; platform?: ModelSearchPlatform; resolveLabel?: string }
  | { kind: 'search' | 'resolve'; error: string; query?: string; platform?: ModelSearchPlatform; resolveLabel?: string }
  | {
      kind: 'search';
      candidates: SourceCandidate[];
      warnings: string[];
      query: string;
      platform: ModelSearchPlatform;
      authStatus?: SourceSearchAuthStatus;
    }
  | { kind: 'resolve'; files: ResolvedModelFile[]; resolvedUrl: string; resolveLabel?: string };

function statusTone(status: string, optional: boolean): 'ready' | 'active' | 'warn' | 'danger' | 'muted' {
  if (optional && status !== 'matched' && status !== 'remote_only' && !ACTIVE_MODEL_STATES.has(status)) return 'muted';
  if (status === 'matched' || status === 'ready' || status === 'remote_only') return 'ready';
  if (ACTIVE_MODEL_STATES.has(status)) return 'active';
  if (status === 'failed' || status === 'missing') return 'danger';
  return 'warn';
}

function StatusIcon({ tone }: { tone: ReturnType<typeof statusTone> }) {
  if (tone === 'ready') return <CheckCircle2 size={13} strokeWidth={2} aria-hidden />;
  if (tone === 'active') return <Clock size={13} strokeWidth={2} aria-hidden />;
  if (tone === 'danger') return <AlertTriangle size={13} strokeWidth={2} aria-hidden />;
  if (tone === 'warn') return <AlertTriangle size={13} strokeWidth={2} aria-hidden />;
  return <HelpCircle size={13} strokeWidth={2} aria-hidden />;
}

export interface DependencyCardProps {
  mode: 'workflow' | 'library';
  dep: Dependency;
  models: LibraryModel[];
  tasks?: ModelTask[];
  availableTypes: string[];
  workflowId?: string;
  boundModel?: LibraryModel;
  candidateModels?: LibraryModel[];
  effectiveStatus?: string;
  civitaiTokenConfigured?: boolean | null;
  onOpenSettings?: () => void;
  onSourceAuthStatus?: (status: SourceSearchAuthStatus) => void;
  refresh: () => Promise<void>;
  onBind?: (modelId: string, strengths: Record<string, number>, disabled: boolean) => void;
  onLibraryModelImported?: (depId: string, model: LibraryModel) => void;
  onLocateLibraryModel?: (model: LibraryModel) => void;
}

export function DependencyCard({
  mode,
  dep,
  models,
  tasks = [],
  availableTypes,
  workflowId,
  boundModel,
  candidateModels,
  effectiveStatus,
  civitaiTokenConfigured,
  onOpenSettings,
  onSourceAuthStatus,
  refresh,
  onBind,
  onLibraryModelImported,
  onLocateLibraryModel,
}: DependencyCardProps) {
  const sourceUrl = dependencySourceUrl(dep);
  const bound = boundModel ?? models.find((m) => m.id === dep.model_id);
  const candidates = candidateModels ?? (
    dep.candidates?.length
      ? models.filter((m) => dep.candidates?.includes(m.id))
      : []
  );
  const activeTask = bound
    ? tasks.find((t) => t.model_id === bound.id && ACTIVE_MODEL_STATES.has(t.state))
    : undefined;
  const displayStatus = effectiveStatus || (bound
    ? (bound.state === 'ready' ? 'matched' : bound.state === 'remote_only' ? 'remote_only' : (activeTask?.state || bound.state))
    : dep.status);
  const isOptional = !dep.required || Boolean(dep.disabled) || Boolean(dep.bypassed);
  const tone = statusTone(displayStatus, isOptional);
  const isManualReview = displayStatus === 'manual_review';
  const isReady = displayStatus === 'matched' || displayStatus === 'ready' || displayStatus === 'remote_only';

  const [chosen, setChosen] = useState(dep.model_id || '');
  const [strengths, setStrengths] = useState<Record<string, number>>(dep.strengths || {});
  const [disabled, setDisabled] = useState(dep.disabled || false);
  const [targetType, setTargetType] = useState(dep.model_type !== 'unknown' ? dep.model_type : '');
  const [url, setUrl] = useState(sourceUrl || '');
  const hintDisplayName = (dep.display_name || dep.weight?.display_name || '').trim();
  const preferredSearchSeed = hintDisplayName && hintDisplayName !== dep.reference
    ? hintDisplayName
    : dep.reference;
  const [searchQuery, setSearchQuery] = useState(() => defaultSearchQuery(preferredSearchSeed));
  const [searchPlatform, setSearchPlatform] = useState<ModelSearchPlatform>('all');
  const [includeNsfw, setIncludeNsfw] = useState<boolean>(() => readStoredModelSearchPrefs().includeNsfw);
  const [searchTypeFilter, setSearchTypeFilter] = useState<string>('');
  const [searchCreator, setSearchCreator] = useState<string>('');
  const [searchBaseModel, setSearchBaseModel] = useState<string>('');
  const [showAdvancedSearch, setShowAdvancedSearch] = useState(false);
  const [lookup, setLookup] = useState<SourceLookup | null>(null);
  const [showManualUrl, setShowManualUrl] = useState(false);
  const [showBindEditor, setShowBindEditor] = useState(false);
  const [submittingFile, setSubmittingFile] = useState(false);
  const [actionError, setActionError] = useState('');
  const [actionNotice, setActionNotice] = useState('');
  const [copiedKey, setCopiedKey] = useState<string>('');
  const searchSeqRef = useRef(0);

  const pending = lookup !== null && 'pending' in lookup;
  const defaultCivitaiType = CIVITAI_SEARCHABLE_TYPES.has(dep.model_type) ? dep.model_type : '';
  const cleanedSeedQuery = useMemo(() => cleanSearchQuery(preferredSearchSeed), [preferredSearchSeed]);

  useEffect(() => {
    setChosen(dep.model_id || '');
    setStrengths(dep.strengths || {});
    setDisabled(dep.disabled || false);
  }, [dep]);

  useEffect(() => {
    if (dep.model_type !== 'unknown') {
      setTargetType(dep.model_type);
    }
  }, [dep.model_type]);

  useEffect(() => {
    setUrl(sourceUrl || '');
    setSearchQuery(defaultSearchQuery(preferredSearchSeed));
    setSearchCreator('');
    setSearchBaseModel('');
    setSearchTypeFilter('');
  }, [dep.id, preferredSearchSeed, sourceUrl]);

  const compatibleModels = useMemo(
    () => models.filter((m) => dep.model_type === 'unknown' || m.model_type === dep.model_type),
    [models, dep.model_type],
  );

  const effectiveCivitaiTokenConfigured = useMemo(() => {
    if (lookup?.kind === 'search' && 'authStatus' in lookup && typeof lookup.authStatus?.civitai === 'boolean') {
      return lookup.authStatus.civitai;
    }
    return civitaiTokenConfigured;
  }, [lookup, civitaiTokenConfigured]);

  useEffect(() => () => {
    searchSeqRef.current += 1;
  }, []);

  function closeLookup() {
    searchSeqRef.current += 1;
    setLookup(null);
  }

  function copyText(key: string, text: string) {
    void navigator.clipboard?.writeText(text).then(() => {
      setCopiedKey(key);
      window.setTimeout(() => setCopiedKey((curr) => (curr === key ? '' : curr)), 1600);
    }).catch(() => {});
  }

  async function runSearch(overrides?: {
    query?: string;
    platform?: ModelSearchPlatform;
    includeNsfw?: boolean;
    creator?: string;
    modelType?: string;
    baseModel?: string;
  }) {
    const q = (overrides?.query ?? searchQuery).trim();
    const creator = (overrides?.creator ?? searchCreator).trim();
    const platform = overrides?.platform ?? searchPlatform;
    const nsfw = overrides?.includeNsfw ?? includeNsfw;
    const modelType = overrides?.modelType !== undefined ? overrides.modelType : searchTypeFilter;
    const baseModel = (overrides?.baseModel ?? searchBaseModel).trim();
    if (!q && !creator) {
      setActionError('请输入搜索关键词或作者名');
      return;
    }
    const seq = ++searchSeqRef.current;
    setLookup({ kind: 'search', pending: true, query: q || `@${creator}`, platform });
    setActionError('');
    setActionNotice('');
    try {
      const params = buildSourceSearchParams({
        query: q,
        platform,
        includeNsfw: nsfw,
        creator,
        modelType,
        baseModel,
      });
      const res = await libraryApi<SourceSearchResponse>('/search?' + params.toString());
      if (searchSeqRef.current !== seq) return;
      if (res.auth_status) {
        onSourceAuthStatus?.(res.auth_status);
      }
      setLookup({
        kind: 'search',
        candidates: res.candidates || [],
        warnings: res.warnings || [],
        query: q || `@${creator}`,
        platform,
        authStatus: res.auth_status,
      });
    } catch (e) {
      if (searchSeqRef.current !== seq) return;
      setLookup({ kind: 'search', error: apiMessage(e), query: q || `@${creator}`, platform });
    }
  }

  async function runResolve(overrideInput?: string) {
    const targetInput = (overrideInput ?? url).trim();
    if (!targetInput) return;
    if (isLookupHashInput(targetInput)) {
      await runHashResolve(targetInput);
      return;
    }
    const seq = ++searchSeqRef.current;
    setUrl(targetInput);
    setLookup({ kind: 'resolve', pending: true, resolveLabel: targetInput });
    setActionError('');
    setActionNotice('');
    try {
      const resolvedModelType = targetType || (dep.model_type !== 'unknown' ? dep.model_type : undefined);
      const { files } = await libraryApi<{ files: ResolvedModelFile[] }>('/resolve', {
        url: targetInput,
        model_type: resolvedModelType,
        filename: modelBasename(dep.reference),
        expected_sha256: dep.expected_sha256 || undefined,
      });
      if (searchSeqRef.current !== seq) return;
      setLookup({ kind: 'resolve', files: files || [], resolvedUrl: targetInput });
    } catch (e) {
      if (searchSeqRef.current !== seq) return;
      setLookup({ kind: 'resolve', error: apiMessage(e) });
    }
  }

  async function runHashResolve(hashValue: string) {
    const cleaned = hashValue.trim();
    if (!isLookupHashInput(cleaned)) {
      setActionError('请输入 8–64 位十六进制 Hash（支持 AutoV2 短 Hash 或完整 SHA-256）');
      return;
    }
    const seq = ++searchSeqRef.current;
    const label = `Hash ${shortHash(cleaned)}`;
    setLookup({ kind: 'resolve', pending: true, resolveLabel: label });
    setActionError('');
    setActionNotice('');
    try {
      const resolvedModelType = targetType || (dep.model_type !== 'unknown' ? dep.model_type : undefined);
      const payload: Record<string, unknown> = cleaned.length === 64
        ? { sha256: cleaned }
        : { hash: cleaned };
      if (resolvedModelType) payload.model_type = resolvedModelType;
      const { files } = await libraryApi<{ files: ResolvedModelFile[] }>('/resolve', payload);
      if (searchSeqRef.current !== seq) return;
      setLookup({
        kind: 'resolve',
        files: files || [],
        resolvedUrl: files?.[0]?.source_url || '',
        resolveLabel: label,
      });
    } catch (e) {
      if (searchSeqRef.current !== seq) return;
      setLookup({ kind: 'resolve', error: apiMessage(e), resolveLabel: label });
    }
  }

  function handlePlatformSelect(nextPlatform: ModelSearchPlatform) {
    setSearchPlatform(nextPlatform);
    let nextType = searchTypeFilter;
    if (nextPlatform === 'huggingface') {
      nextType = '';
      setSearchTypeFilter('');
    } else if ((nextPlatform === 'civitai' || nextPlatform === 'civitai_red') && !searchTypeFilter && defaultCivitaiType) {
      nextType = defaultCivitaiType;
      setSearchTypeFilter(defaultCivitaiType);
    } else if (nextPlatform === 'all' && searchTypeFilter === defaultCivitaiType) {
      nextType = '';
      setSearchTypeFilter('');
    }
    if (searchQuery.trim() || searchCreator.trim()) {
      void runSearch({ platform: nextPlatform, modelType: nextType });
    }
  }

  function handleToggleNsfw(nextNsfw: boolean) {
    setIncludeNsfw(nextNsfw);
    writeStoredModelSearchPrefs({ includeNsfw: nextNsfw });
    if (searchQuery.trim() || searchCreator.trim()) {
      void runSearch({ includeNsfw: nextNsfw });
    }
  }

  async function commitResolvedFile(file: ResolvedModelFile, options?: { remoteOnly?: boolean }) {
    const remoteOnly = Boolean(options?.remoteOnly);
    const resolvedType = (
      (dep.model_type !== 'unknown' ? dep.model_type : '')
      || targetType
      || (file.model_type && file.model_type !== 'unknown' ? file.model_type : '')
    );
    if (!resolvedType) {
      setActionError('请先选择目标模型目录（如 diffusion_models / loras / checkpoints），再入库。');
      return;
    }
    if (mode === 'workflow' && !window.confirm('确认使用此具体文件并绑定到当前工作流？请核对模型版本与架构。')) {
      return;
    }
    setSubmittingFile(true);
    setActionError('');
    setActionNotice('');
    try {
      const relPath = safeRelativePathFor(dep.reference, file.filename);
      const model = await libraryApi<LibraryModel>('', {
        ...file,
        model_type: resolvedType,
        ...(relPath ? { relative_path: relPath } : {}),
        ...(remoteOnly ? { remote_only: true } : {}),
      });
      if (mode === 'workflow' && workflowId) {
        await dependencyApi(workflowId, 'bind', {
          dependency_id: dep.id,
          model_id: model.id,
          confirm_unknown: true,
        });
      }
      if (!remoteOnly) {
        await libraryApi(`/${model.id}/prepare`, {});
      }
      if (mode === 'library') {
        onLibraryModelImported?.(dep.id, model);
        setActionNotice(
          remoteOnly
            ? `已绑定为虚拟模型（不存 Drive）：${model.filename}`
            : `已加入模型库准备队列：${model.filename}`,
        );
      } else {
        setActionNotice(
          remoteOnly
            ? `已绑定为虚拟模型（不存 Drive）：${model.filename}`
            : `已绑定并加入准备队列：${model.filename}`,
        );
      }
      await refresh();
      closeLookup();
      setShowManualUrl(false);
    } catch (e) {
      setActionError(apiMessage(e));
    } finally {
      setSubmittingFile(false);
    }
  }

  const strengthEntries = Object.entries(strengths);
  const effectiveFileSize = dep.expected_size || dep.weight?.size;
  const effectiveSha = dep.expected_sha256 || dep.weight?.sha256;
  const lookupHash = effectiveSha || dep.hash_prefix || '';
  const expectedBasename = modelBasename(dep.reference);
  const showInlineUrlForm = showManualUrl || (!sourceUrl && !isReady && !isManualReview && !bound);
  const externalSearchSeed = (searchQuery.trim() || cleanedSeedQuery || defaultSearchQuery(preferredSearchSeed));
  const externalUrls = useMemo(() => buildExternalSearchUrls(externalSearchSeed), [externalSearchSeed]);
  const showCleanedSuggestion = Boolean(
    cleanedSeedQuery
    && cleanedSeedQuery.toLowerCase() !== searchQuery.trim().toLowerCase(),
  );
  const showCivitaiTokenHint = (
    effectiveCivitaiTokenConfigured === false
    && searchPlatform !== 'huggingface'
    && (includeNsfw || searchPlatform === 'civitai_red' || (lookup?.kind === 'search' && 'candidates' in lookup && lookup.candidates.length === 0))
  );
  const baseModelListId = `civitai-base-models-${dep.id}`;

  return (
    <article className={styles.depCard} data-tone={tone}>
      {/* Row 1: Title + badges + status */}
      <div className={styles.depHead}>
        <div className={styles.depTitleBlock}>
          <div className={styles.depNameRow}>
            <code className={styles.depFileName} title={dep.reference}>{dep.reference}</code>
            {!isManualReview && (
              <button
                type="button"
                className={styles.depCopyBtn}
                title="复制模型名称"
                aria-label={`复制 ${dep.reference}`}
                onClick={() => copyText('name', dep.reference)}
              >
                {copiedKey === 'name' ? <Check size={12} aria-hidden /> : <Copy size={12} aria-hidden />}
              </button>
            )}
          </div>
          <div className={styles.depMetaRow}>
            <span className={styles.depTag}>{dep.model_type}</span>
            {dep.weight?.source === 'civitai' && <span className={styles.depTag}>Civitai 来源</span>}
            {dep.weight?.source === 'manual' && <span className={styles.depTag}>需重新绑定</span>}
            {dep.architecture && dep.architecture !== 'unknown' && (
              <span className={styles.depTag}>{dep.architecture}</span>
            )}
            {isOptional && <span className={styles.depTag}>{dep.disabled ? '已关闭' : dep.bypassed ? '已旁路' : '可选'}</span>}
            {dep.detected_via === 'metadata' && <span className={styles.depTag}>工作流元数据</span>}
            {dep.detected_via === 'heuristic' && <span className={styles.depTag}>推断线索</span>}
            <span className="muted small">节点 {dep.node_id} · {dep.node_type}</span>
            {effectiveFileSize ? <span className="muted small">· {bytesLabel(effectiveFileSize)}</span> : null}
            {effectiveSha ? (
              <button
                type="button"
                className={styles.depHashChip}
                title={`点击复制完整 SHA-256：${effectiveSha}`}
                onClick={() => copyText('sha', effectiveSha)}
              >
                SHA {shortHash(effectiveSha)}
                {copiedKey === 'sha' ? <Check size={11} aria-hidden /> : <Copy size={11} aria-hidden />}
              </button>
            ) : dep.hash_prefix ? (
              <button
                type="button"
                className={styles.depHashChip}
                title={`点击复制模型短 Hash：${dep.hash_prefix}`}
                onClick={() => copyText('sha', dep.hash_prefix!)}
              >
                Hash {shortHash(dep.hash_prefix)}
                {copiedKey === 'sha' ? <Check size={11} aria-hidden /> : <Copy size={11} aria-hidden />}
              </button>
            ) : null}
          </div>
          {hintDisplayName && hintDisplayName !== dep.reference && hintDisplayName !== expectedBasename && (
            <div className={styles.depMetaRow}>
              <span className="small">模型名称：<strong>{hintDisplayName}</strong></span>
              <button
                type="button"
                className={styles.depCopyBtn}
                title="复制模型名称"
                aria-label={`复制模型名称 ${hintDisplayName}`}
                onClick={() => copyText('displayName', hintDisplayName)}
              >
                {copiedKey === 'displayName' ? <Check size={12} aria-hidden /> : <Copy size={12} aria-hidden />}
              </button>
            </div>
          )}
        </div>

        <span className={styles.depStatusBadge} data-tone={tone}>
          <StatusIcon tone={tone} />
          {modelStatus[displayStatus] || displayStatus}
        </span>
      </div>

      {/* Bound / matched library model summary */}
      {bound && (
        <div className={styles.depMatchedBar}>
          <div className={styles.depMatchedInfo}>
            <strong>{bound.display_name}</strong>
            <span className="muted small">
              {bound.relative_path || bound.filename} · {modelStatus[bound.state] || bound.state} · {bytesLabel(effectiveModelSize(bound))}
              {strengthEntries.length > 0 && ` · ${strengthEntries.map(([k, v]) => `${k}=${v}`).join(' / ')}`}
            </span>
            {bound.trigger_words?.length ? (
              <span className="muted small">触发词：{bound.trigger_words.join(', ')}</span>
            ) : null}
            {bound.error && <span className={styles.errorText}>{bound.error}</span>}
          </div>
          <div className={styles.depMatchedActions}>
            {mode === 'library' && onLocateLibraryModel && (
              <button type="button" className="button ghost small" onClick={() => onLocateLibraryModel(bound)}>
                在库中查看
              </button>
            )}
            {bound.state !== 'ready' && !activeTask && (
              <button
                type="button"
                className="button secondary small"
                onClick={() => void libraryApi(`/${bound.id}/prepare`, {}).then(refresh).catch((e) => setActionError(apiMessage(e)))}
              >
                {bound.state === 'remote_only' ? '缓存到 Drive' : '准备模型'}
              </button>
            )}
          </div>
        </div>
      )}

      {/* Live download / verify progress */}
      {activeTask && (
        <div className={styles.depProgressBox}>
          <div className={styles.progressText}>
            <span>{modelStatus[activeTask.state] || activeTask.state}</span>
            <span>
              {activeTask.bytes ? bytesLabel(activeTask.bytes) : '0 B'}
              {activeTask.total ? ` / ${bytesLabel(activeTask.total)}` : ''}
              {activeTask.speed ? ` · ${(activeTask.speed / 1024 ** 2).toFixed(1)} MB/s` : ''}
            </span>
          </div>
          <div className={styles.progress} data-indeterminate={!activeTask.total}>
            <span style={activeTask.total ? { width: `${Math.min(100, (activeTask.bytes / activeTask.total) * 100)}%` } : undefined} />
          </div>
        </div>
      )}

      {/* Existing same-filename candidates in local model library */}
      {!bound && candidates.length > 0 && (
        <div className={styles.depCandidateHint}>
          <span className="small">
            模型库已有同名文件（{candidates.length} 项）：
            {candidates.map((m) => `${m.display_name}（${modelStatus[m.state] || m.state}）`).join('、')}
          </span>
          {mode === 'library' && onLocateLibraryModel && (
            <button type="button" className="button ghost small" onClick={() => onLocateLibraryModel(candidates[0])}>
              定位模型
            </button>
          )}
          {mode === 'workflow' && onBind && candidates.length === 1 && (
            <button
              type="button"
              className="button secondary small"
              onClick={() => onBind(candidates[0].id, strengths, disabled)}
            >
              直接绑定此文件
            </button>
          )}
        </div>
      )}

      {dep.weight?.source === 'manual' && !bound && (
        <div className={styles.depNoticeStrip}>
          <p className="small">
            原导出工作流使用了私有存储模型「{hintDisplayName || expectedBasename}」
            {effectiveSha ? `（SHA-256：${shortHash(effectiveSha)}）` : ''}。
            请根据模型名称自行搜索或上传到模型库并绑定，全部绑定就绪后点击上方「将当前绑定生成新草稿」。
          </p>
        </div>
      )}

      {dep.weight?.source === 'civitai' && !bound && mode === 'workflow' && (
        <div className={styles.depInfoStrip}>
          <p className="muted small">
            此权重来自 Civitai：可点击上方「准备全部缺失模型」或下方「解析并绑定准备」自动下载到你的模型库，准备完成后点击「将当前绑定生成新草稿」即可启用。
          </p>
        </div>
      )}

      {/* Embedded workflow source URL (when present) */}
      {sourceUrl && (
        <div className={styles.depSourceRow}>
          <div className={styles.depSourceMain}>
            <span className={styles.depSourceBadge}>
              <Link2 size={12} aria-hidden />
              {sourceHostLabel(sourceUrl)}
            </span>
            <a href={sourceUrl} target="_blank" rel="noreferrer" className={styles.depSourceLink} title={sourceUrl}>
              {sourceUrl}
            </a>
          </div>
          <div className={styles.depSourceBtns}>
            <button
              type="button"
              className="button ghost small"
              title="复制来源链接"
              onClick={() => copyText('sourceUrl', sourceUrl)}
            >
              {copiedKey === 'sourceUrl' ? <Check size={13} aria-hidden /> : <Copy size={13} aria-hidden />}
              {copiedKey === 'sourceUrl' ? '已复制' : '复制'}
            </button>
            <a href={sourceUrl} target="_blank" rel="noreferrer" className="button ghost small" title="新标签页打开链接">
              <ExternalLink size={13} aria-hidden />
              打开
            </a>
            {!isReady && !activeTask && (
              <button
                type="button"
                className="button small"
                disabled={pending || submittingFile}
                onClick={() => void runResolve(sourceUrl)}
              >
                <Download size={13} aria-hidden />
                {mode === 'library' ? '解析并入库准备' : '解析并绑定准备'}
              </button>
            )}
          </div>
        </div>
      )}

      {dep.source_error && <p className={styles.errorText}>{dep.source_error}</p>}
      {dep.source_conflict && (
        <p className="muted small">检测到该节点存在多个冲突的来源元数据，建议核对后再解析入库。</p>
      )}

      {/* Action bar */}
      {!isManualReview && (
        <div className={styles.depActionBar}>
          {dep.model_type === 'unknown' && mode === 'library' && !bound && (
            <label className={styles.depInlineSelect}>
              <span className="muted small">入库目录</span>
              <select
                aria-label={`${dep.reference} 入库目录`}
                value={targetType}
                onChange={(e) => setTargetType(e.target.value)}
              >
                <option value="">选择目录</option>
                {availableTypes.map((t) => <option key={t} value={t}>{t}</option>)}
              </select>
            </label>
          )}

          <button
            type="button"
            className="button secondary small"
            disabled={pending || submittingFile}
            onClick={() => void runSearch()}
          >
            <Search size={13} aria-hidden />
            搜索来源候选
          </button>

          {lookupHash && !isReady && !activeTask && (
            <button
              type="button"
              className="button secondary small"
              disabled={pending || submittingFile}
              title={`使用 ${effectiveSha ? 'SHA-256' : '短 Hash'} 在 Civitai 表站与里站精确反查`}
              onClick={() => void runHashResolve(lookupHash)}
            >
              <Fingerprint size={13} aria-hidden />
              按 Hash 精确反查
            </button>
          )}

          {(!showInlineUrlForm || sourceUrl) && (
            <button
              type="button"
              className="button ghost small"
              onClick={() => setShowManualUrl((open) => !open)}
            >
              <Link2 size={13} aria-hidden />
              {showManualUrl ? '收起链接输入' : sourceUrl ? '更换 / 手动填链接' : '手动填链接 / Hash'}
            </button>
          )}

          {mode === 'workflow' && onBind && (
            <button
              type="button"
              className="button ghost small"
              aria-expanded={showBindEditor}
              onClick={() => setShowBindEditor((open) => !open)}
            >
              <SlidersHorizontal size={13} aria-hidden />
              {showBindEditor ? '收起绑定配置' : bound ? '替换模型 / 权重' : '从模型库绑定'}
            </button>
          )}
        </div>
      )}

      {/* Workflow bind / replace & LoRA weight editor (collapsible) */}
      {mode === 'workflow' && onBind && showBindEditor && !isManualReview && (
        <div className={styles.depSubPanel}>
          <div className={styles.depBindGrid}>
            <label className="field">
              <span className="label">绑定 / 替换模型库文件</span>
              <select value={chosen} onChange={(e) => setChosen(e.target.value)}>
                <option value="">选择模型库文件</option>
                {compatibleModels.map((m) => (
                  <option key={m.id} value={m.id}>
                    {m.display_name} · {m.architecture} · {modelStatus[m.state] || m.state}
                  </option>
                ))}
              </select>
            </label>
            {strengthEntries.map(([key, value]) => (
              <label key={key} className="field">
                <span className="label">{key}</span>
                <input
                  type="number"
                  min={-3}
                  max={3}
                  step={0.05}
                  value={value}
                  onChange={(e) => setStrengths({ ...strengths, [key]: Number(e.target.value) })}
                />
              </label>
            ))}
          </div>
          <div className={styles.depBindFooter}>
            {strengthEntries.length > 0 ? (
              <label className={styles.checkRow}>
                <input type="checkbox" checked={disabled} onChange={(e) => setDisabled(e.target.checked)} />
                <span>关闭此 LoRA</span>
              </label>
            ) : <span />}
            <button
              type="button"
              className="button small"
              disabled={!chosen}
              onClick={() => onBind(chosen, strengths, disabled)}
            >
              保存绑定与权重
            </button>
          </div>
        </div>
      )}

      {/* Inline manual URL input + resolve */}
      {showInlineUrlForm && !isManualReview && (
        <form
          className={styles.depInlineUrlForm}
          onSubmit={(e) => {
            e.preventDefault();
            void runResolve();
          }}
        >
          <input
            type="text"
            aria-label={`${dep.reference} 模型来源链接或 Hash`}
            value={url}
            onChange={(e) => setUrl(e.target.value)}
            placeholder="粘贴 Civitai / Civitai.red / Hugging Face / HTTPS 链接，或 8–64 位模型 Hash"
          />
          <button
            type="submit"
            className="button secondary small"
            disabled={!url.trim() || pending || submittingFile}
          >
            {isLookupHashInput(url) ? '反查 Hash' : '解析链接'}
          </button>
        </form>
      )}

      {actionError && <p role="alert" className="status error">{actionError}</p>}
      {actionNotice && <p role="status" className="status">{actionNotice}</p>}

      {/* Lookup Panel: Search Source Candidates */}
      {lookup?.kind === 'search' && (
        <section className={styles.depSubPanel} aria-label="搜索来源候选">
          <div className={styles.depSubPanelHead}>
            <strong>来源候选搜索</strong>
            <div className={styles.depSearchHeadRight}>
              <button
                type="button"
                className="button ghost small"
                aria-expanded={showAdvancedSearch}
                onClick={() => setShowAdvancedSearch((v) => !v)}
              >
                <SlidersHorizontal size={13} aria-hidden />
                {showAdvancedSearch ? '收起筛选' : '作者 / 底模筛选'}
              </button>
              <button
                type="button"
                className={styles.iconGhost}
                aria-label="关闭搜索候选"
                onClick={closeLookup}
              >
                <X size={15} aria-hidden />
              </button>
            </div>
          </div>

          <form
            className={styles.depInlineUrlForm}
            onSubmit={(e) => {
              e.preventDefault();
              void runSearch();
            }}
          >
            <input
              aria-label="候选搜索关键词"
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              placeholder="输入模型关键词（可留空并配合下方作者名搜索）"
            />
            <button
              type="submit"
              className="button secondary small"
              disabled={(!searchQuery.trim() && !searchCreator.trim()) || pending}
            >
              <Search size={13} aria-hidden />
              搜索
            </button>
          </form>

          {showCleanedSuggestion && (
            <div className={styles.depSearchHintBar}>
              <span className="muted small">关键词较长或含精度/版本后缀？试试精简词：</span>
              <button
                type="button"
                className={styles.depFilterChip}
                disabled={pending}
                onClick={() => {
                  setSearchQuery(cleanedSeedQuery);
                  void runSearch({ query: cleanedSeedQuery });
                }}
              >
                <Sparkles size={11} aria-hidden />
                {cleanedSeedQuery}
              </button>
            </div>
          )}

          {/* Plan B: explicit platform selector + independent NSFW toggle + type selector */}
          <div className={styles.depSearchControls}>
            <div className={styles.depFilterBar} role="group" aria-label="搜索平台">
              {([
                ['all', includeNsfw ? '全部（含里站）' : '全部'],
                ['civitai', 'Civitai'],
                ['civitai_red', 'Civitai.red'],
                ['huggingface', 'Hugging Face'],
              ] as const).map(([key, label]) => (
                <button
                  key={key}
                  type="button"
                  className={styles.depFilterChip}
                  data-active={searchPlatform === key}
                  data-platform={key}
                  disabled={pending}
                  onClick={() => handlePlatformSelect(key)}
                >
                  {label}
                </button>
              ))}
            </div>

            <div className={styles.depSearchControlsRight}>
              {searchPlatform !== 'huggingface' && (
                <select
                  aria-label="模型类型筛选"
                  className={styles.depSearchSelect}
                  value={searchTypeFilter}
                  disabled={pending}
                  onChange={(e) => {
                    const nextType = e.target.value;
                    setSearchTypeFilter(nextType);
                    if (searchQuery.trim() || searchCreator.trim()) {
                      void runSearch({ modelType: nextType });
                    }
                  }}
                >
                  {CIVITAI_SEARCH_TYPE_OPTIONS.map((opt) => (
                    <option key={opt.value || 'all'} value={opt.value}>{opt.label}</option>
                  ))}
                </select>
              )}

              <label className={styles.depSearchToggle} title="控制 Civitai 表站与里站的 NSFW 过滤条件">
                <input
                  type="checkbox"
                  checked={includeNsfw}
                  disabled={pending}
                  onChange={(e) => handleToggleNsfw(e.target.checked)}
                />
                <span>包含 NSFW</span>
              </label>
            </div>
          </div>

          {(showAdvancedSearch || searchCreator.trim() || searchBaseModel.trim()) && (
            <form
              className={styles.depSearchAdvRow}
              onSubmit={(e) => {
                e.preventDefault();
                void runSearch();
              }}
            >
              <label className={styles.depSearchAdvField}>
                <span className="muted small">作者</span>
                <input
                  aria-label="按作者筛选"
                  value={searchCreator}
                  disabled={pending}
                  placeholder="Civitai / HF 作者用户名"
                  onChange={(e) => setSearchCreator(e.target.value)}
                />
              </label>
              {searchPlatform !== 'huggingface' && (
                <label className={styles.depSearchAdvField}>
                  <span className="muted small">底模 (Civitai)</span>
                  <input
                    aria-label="按底模筛选"
                    list={baseModelListId}
                    value={searchBaseModel}
                    disabled={pending}
                    placeholder="如 Illustrious / Pony / Flux.1 D"
                    onChange={(e) => setSearchBaseModel(e.target.value)}
                  />
                  <datalist id={baseModelListId}>
                    {COMMON_CIVITAI_BASE_MODELS.map((bm) => (
                      <option key={bm} value={bm} />
                    ))}
                  </datalist>
                </label>
              )}
              <button
                type="submit"
                className="button secondary small"
                disabled={(!searchQuery.trim() && !searchCreator.trim()) || pending}
              >
                应用筛选
              </button>
              {(searchCreator || searchBaseModel || searchTypeFilter) && (
                <button
                  type="button"
                  className="button ghost small"
                  disabled={pending}
                  onClick={() => {
                    setSearchCreator('');
                    setSearchBaseModel('');
                    setSearchTypeFilter('');
                    if (searchQuery.trim()) {
                      void runSearch({ creator: '', baseModel: '', modelType: '' });
                    }
                  }}
                >
                  重置
                </button>
              )}
            </form>
          )}

          {showCivitaiTokenHint && (
            <div className={styles.depTokenHint}>
              <KeyRound size={13} aria-hidden />
              <span className="small">
                当前未配置 Civitai API Key：里站（Civitai.red）及部分 NSFW / 需登录 LoRA 可能无法搜出或下载。
              </span>
              {onOpenSettings && (
                <button type="button" className="button ghost small" onClick={onOpenSettings}>
                  去配置 Key
                </button>
              )}
            </div>
          )}

          {'pending' in lookup && (
            <p role="status" className={styles.depLoadingLine}>
              <Loader2 size={14} className={styles.spin} aria-hidden />
              {lookup.platform === 'civitai_red'
                ? `正在 Civitai.red（里站）搜索「${lookup.query}」…`
                : lookup.platform === 'civitai'
                  ? `正在 Civitai 搜索「${lookup.query}」…`
                  : lookup.platform === 'huggingface'
                    ? `正在 Hugging Face 搜索「${lookup.query}」…`
                    : `正在${includeNsfw ? ' Civitai / Civitai.red / Hugging Face ' : ' Civitai 与 Hugging Face '}搜索「${lookup.query}」…`}
            </p>
          )}
          {'error' in lookup && <p role="alert" className="status error">{lookup.error}</p>}

          {'candidates' in lookup && (
            <>
              {lookup.warnings.length > 0 && (
                <p className="muted small">{lookup.warnings.join('；')}</p>
              )}

              {lookup.candidates.length > 0 ? (
                <div className={styles.depCandidateList}>
                  {lookup.candidates.map((candidate, index) => {
                    const platform = candidatePlatform(candidate);
                    const platformLabel = candidatePlatformLabel(candidate);
                    const shortUrl = candidate.url.replace(/^https?:\/\//, '');
                    const baseModels = candidate.base_models || [];
                    const visibleBaseModels = baseModels.slice(0, 3);
                    const extraBaseModelCount = Math.max(0, baseModels.length - visibleBaseModels.length);
                    const downloadsLabel = formatCompactCount(candidate.downloads);
                    return (
                      <div className={styles.depCandidateItem} key={`${candidate.url}-${index}`}>
                        <div className={styles.depCandidateMain}>
                          <div className={styles.depCandidateTitleRow}>
                            <span
                              className={styles.depSourceBadge}
                              data-platform={platform === 'huggingface' ? 'hf' : platform}
                            >
                              {platformLabel}
                            </span>
                            <a
                              href={candidate.url}
                              target="_blank"
                              rel="noreferrer"
                              className={styles.depCandidateName}
                              title={candidate.name}
                            >
                              {candidate.name}
                            </a>
                          </div>
                          <div className={styles.depCandidateMeta}>
                            {candidate.type && <span className={styles.depTag}>{candidate.type}</span>}
                            {visibleBaseModels.map((bm) => (
                              <span key={bm} className={styles.depTag}>{bm}</span>
                            ))}
                            {extraBaseModelCount > 0 && (
                              <span className="muted small" title={baseModels.join(', ')}>+{extraBaseModelCount}</span>
                            )}
                            {candidate.nsfw && <span className={styles.depNsfwTag}>NSFW</span>}
                            {candidate.early_access && (
                              <span className={styles.depWarnTag} title="该模型存在 Early Access / 需 Buzz 解锁的版本">
                                Early Access
                              </span>
                            )}
                            {candidate.gated && (
                              <span className={styles.depWarnTag} title="Hugging Face 受限仓库，需接受许可并配置 HF Token">
                                需授权
                              </span>
                            )}
                            {candidate.creator && (
                              <button
                                type="button"
                                className={styles.depCreatorLink}
                                title={`点击按作者 ${candidate.creator} 搜索`}
                                onClick={() => {
                                  setSearchCreator(candidate.creator!);
                                  setShowAdvancedSearch(true);
                                  void runSearch({ creator: candidate.creator! });
                                }}
                              >
                                @{candidate.creator}
                              </button>
                            )}
                            {downloadsLabel && (
                              <span className="muted small">{downloadsLabel} 下载</span>
                            )}
                          </div>
                          <span className={styles.depCandidateUrl}>{shortUrl}</span>
                        </div>
                        <div className={styles.depCandidateActions}>
                          <a
                            href={candidate.url}
                            target="_blank"
                            rel="noreferrer"
                            className="button ghost small"
                            title="在新标签页确认"
                          >
                            <ExternalLink size={13} aria-hidden />
                            打开
                          </a>
                          <button
                            type="button"
                            className="button secondary small"
                            disabled={pending || submittingFile}
                            onClick={() => {
                              setShowManualUrl(true);
                              void runResolve(candidate.url);
                            }}
                          >
                            填入并解析
                          </button>
                        </div>
                      </div>
                    );
                  })}
                </div>
              ) : (
                <p role="status" className="muted small">
                  未找到匹配候选，可尝试缩短关键词、切换至 Civitai.red（里站）、放宽类型/底模筛选，或使用下方网页直搜找到页面链接后粘贴解析。
                </p>
              )}
            </>
          )}

          {/* External web search fallback */}
          {externalSearchSeed && (
            <div className={styles.depExternalSearchRow}>
              <span className="muted small">网页直搜兜底：</span>
              <a href={externalUrls.civitai} target="_blank" rel="noreferrer" className={styles.depExternalLink}>
                Civitai <ExternalLink size={11} aria-hidden />
              </a>
              <a href={externalUrls.civitaiRed} target="_blank" rel="noreferrer" className={styles.depExternalLink}>
                Civitai.red <ExternalLink size={11} aria-hidden />
              </a>
              <a href={externalUrls.huggingface} target="_blank" rel="noreferrer" className={styles.depExternalLink}>
                Hugging Face <ExternalLink size={11} aria-hidden />
              </a>
            </div>
          )}
        </section>
      )}

      {/* Lookup Panel: Resolved Concrete Files */}
      {lookup?.kind === 'resolve' && (
        <section className={styles.depSubPanel} aria-label="解析来源候选">
          <div className={styles.depSubPanelHead}>
            <strong>
              解析出的模型文件
              {lookup.resolveLabel ? ` · ${lookup.resolveLabel}` : ''}
            </strong>
            <button
              type="button"
              className={styles.iconGhost}
              aria-label="关闭文件解析列表"
              onClick={closeLookup}
            >
              <X size={15} aria-hidden />
            </button>
          </div>

          {'pending' in lookup && (
            <p role="status" className={styles.depLoadingLine}>
              <Loader2 size={14} className={styles.spin} aria-hidden />
              正在解析模型来源并读取文件元信息…
            </p>
          )}
          {'error' in lookup && <p role="alert" className="status error">{lookup.error}</p>}

          {'files' in lookup && (
            lookup.files.length > 0 ? (
              <div className={styles.depFileList}>
                {lookup.files.map((file, index) => {
                  const fileSize = Number(file.expected_size || file.reported_size || 0);
                  const isExactName = file.filename.toLowerCase() === expectedBasename.toLowerCase();
                  const fileSha = typeof file.expected_sha256 === 'string' ? file.expected_sha256 : '';
                  const fileTypeLabel = (file.model_type && file.model_type !== 'unknown')
                    ? file.model_type
                    : (targetType || dep.model_type);
                  const filePlatform = file.source_url
                    ? candidatePlatform({ url: file.source_url, source: file.source === 'civitai' ? undefined : file.source })
                    : null;
                  return (
                    <div className={styles.depFileRow} key={`${file.filename}-${index}`} data-exact={isExactName}>
                      <div className={styles.depFileMain}>
                        <div className={styles.depNameRow}>
                          <code className={styles.depFileName}>{file.filename}</code>
                          {isExactName && <span className={styles.depExactBadge}>文件名匹配</span>}
                          {filePlatform === 'civitai_red' && (
                            <span className={styles.depSourceBadge} data-platform="civitai_red">Civitai.red</span>
                          )}
                        </div>
                        <div className={styles.depMetaRow}>
                          <span className={styles.depTag}>{fileTypeLabel}</span>
                          {file.architecture && file.architecture !== 'unknown' && (
                            <span className={styles.depTag}>{String(file.architecture)}</span>
                          )}
                          {file.nsfw && <span className={styles.depNsfwTag}>NSFW</span>}
                          {file.early_access && <span className={styles.depWarnTag}>Early Access</span>}
                          {file.version_name && <span className="muted small">{String(file.version_name)}</span>}
                          {file.creator && <span className="muted small">@{String(file.creator)}</span>}
                          <span className="muted small">{bytesLabel(fileSize)}</span>
                          {fileSha && (
                            <span className="muted small" title={fileSha}>SHA {shortHash(fileSha)}</span>
                          )}
                        </div>
                      </div>
                      <div className={styles.depFileActions}>
                        <button
                          type="button"
                          className="button secondary small"
                          disabled={submittingFile}
                          title="仅记录模型名、SHA-256 与下载链接，不写入 Google Drive"
                          onClick={() => void commitResolvedFile(file, { remoteOnly: true })}
                        >
                          <Link2 size={13} aria-hidden />
                          {submittingFile ? '提交中…' : '仅绑定链接'}
                        </button>
                        <button
                          type="button"
                          className="button small"
                          disabled={submittingFile}
                          onClick={() => void commitResolvedFile(file)}
                        >
                          {submittingFile
                            ? '提交中…'
                            : mode === 'library'
                              ? '下载到 Drive'
                              : '绑定并下载'}
                        </button>
                      </div>
                    </div>
                  );
                })}
              </div>
            ) : (
              <p role="status" className="muted small">该来源未返回受支持的模型文件。</p>
            )
          )}
        </section>
      )}
    </article>
  );
}
