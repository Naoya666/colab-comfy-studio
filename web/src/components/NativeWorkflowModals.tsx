import { useEffect, useMemo, useState } from 'react';
import {
  ArrowDown,
  ArrowUp,
  Check,
  Cloud,
  Eye,
  EyeOff,
  FileCode2,
  FolderPlus,
  Image as ImageIcon,
  Layers,
  Loader2,
  Pencil,
  Plus,
  Search,
  Star,
  Trash2,
  Upload,
  Wifi,
  X,
} from 'lucide-react';
import { apiMessage, getNativeOutputs, type NativeOutputAsset } from '../lib/gpu-api';
import { useBodyScrollLock } from '../lib/modal-scroll-lock';
import {
  extractPlainComfyWorkflow,
  extractPng,
  MAX_IMAGE,
  parseWorkflowJson,
} from '../lib/png-workflow';
import type { WorkspaceWorkflowItem } from '../lib/native-workspace';
import {
  fetchNativeWorkflowUrl,
  importNativeWorkflow,
  isApiPromptGraph,
  isUiWorkflowGraph,
  nativeCoverAssetId,
  nativeCoverInitial,
  nativeCoverTone,
  nativeWorkflowCoverUrl,
  nativeWorkflowPrefKey,
  nativeWorkflowPrefSource,
  nativeWorkflowTitle,
  normalizeImportFilename,
  patchNativeWorkflowPrefs,
  type NativeWorkflowImportResponse,
  type NativeWorkflowImportTarget,
  type PendingNativeWorkflowImport,
} from '../lib/native-workflows-api';
import { WorkflowSourceDropzone } from './WorkflowSourceDropzone';
import orgStyles from './WorkflowOrganizer.module.css';
import styles from '../gpu.module.css';

/* ────────────────────── 1. Metadata & Cover Editor Modal ────────────────────── */

export function NativeWorkflowMetadataModal({
  workflow,
  categories,
  onClose,
  onSaved,
}: {
  workflow: WorkspaceWorkflowItem;
  categories: string[];
  onClose: () => void;
  onSaved: (message: string) => void;
}) {
  useBodyScrollLock(true);

  const [displayName, setDisplayName] = useState(workflow.display_name || '');
  const [category, setCategory] = useState(workflow.category || '');
  const [newCategoryInput, setNewCategoryInput] = useState('');
  const [addingCategory, setAddingCategory] = useState(false);
  const [description, setDescription] = useState(workflow.description || '');
  const [llmNotes, setLlmNotes] = useState(workflow.llm_prompt_notes || '');
  const [coverAssetId, setCoverAssetId] = useState(workflow.cover_asset_id || '');
  const [coverBroken, setCoverBroken] = useState(false);
  const [favorite, setFavorite] = useState(Boolean(workflow.favorite));
  const [hidden, setHidden] = useState(Boolean(workflow.hidden));
  const [coverSearch, setCoverSearch] = useState('');
  const [nativeOutputs, setNativeOutputs] = useState<NativeOutputAsset[]>([]);
  const [loadingCovers, setLoadingCovers] = useState(true);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState('');

  useEffect(() => {
    const controller = new AbortController();
    let alive = true;
    setLoadingCovers(true);
    getNativeOutputs({ mediaType: 'image', limit: 60 }, controller.signal)
      .then((page) => {
        if (alive) setNativeOutputs(page.items || []);
      })
      .catch(() => {
        if (alive) setNativeOutputs([]);
      })
      .finally(() => {
        if (alive) setLoadingCovers(false);
      });
    return () => {
      alive = false;
      controller.abort();
    };
  }, []);

  useEffect(() => {
    setCoverBroken(false);
  }, [coverAssetId]);

  const imageAssets = useMemo(() => {
    const q = coverSearch.trim().toLowerCase();
    return nativeOutputs
      .filter((a) => (a.mime || '').startsWith('image/'))
      .filter((a) => !q || (a.filename || '').toLowerCase().includes(q) || a.id.toLowerCase().includes(q))
      .slice(0, 60);
  }, [nativeOutputs, coverSearch]);

  const currentCoverUrl = coverBroken ? null : nativeWorkflowCoverUrl(coverAssetId, true);

  const previewTitle = displayName.trim() || nativeWorkflowTitle({ path: workflow.path, display_name: null });
  const tone = nativeCoverTone(category || null, workflow.path);
  const initial = nativeCoverInitial(previewTitle, category || null);

  async function handleSubmit(e: React.FormEvent) {
    e.preventDefault();
    if (saving) return;
    setSaving(true);
    setError('');
    try {
      const targetCategory = addingCategory && newCategoryInput.trim()
        ? newCategoryInput.trim()
        : category.trim();
      const shouldAddCategory = Boolean(targetCategory && !categories.includes(targetCategory));
      await patchNativeWorkflowPrefs({
        ...(shouldAddCategory ? { add_category: targetCategory } : {}),
        items: [
          {
            source: nativeWorkflowPrefSource(workflow.source),
            path: workflow.path,
            display_name: displayName.trim() || null,
            category: targetCategory || null,
            description: description.trim() || null,
            llm_prompt_notes: llmNotes.trim() || null,
            cover_asset_id: coverAssetId || null,
            favorite,
            hidden,
          },
        ],
      });
      onSaved(`已保存「${previewTitle}」的元信息`);
    } catch (cause) {
      setError(apiMessage(cause));
    } finally {
      setSaving(false);
    }
  }

  return (
    <div className={styles.dialogBackdrop} role="presentation" onClick={onClose}>
      <section
        className={orgStyles.subDialog}
        role="dialog"
        aria-modal="true"
        aria-label="编辑工作流信息与封面"
        onClick={(e) => e.stopPropagation()}
      >
        <div className={orgStyles.pickerHead}>
          <div className={orgStyles.pickerHeadTitle}>
            <h2>编辑工作流信息</h2>
            <span className="muted small" style={{ fontFamily: 'ui-monospace, monospace' }}>{workflow.path}</span>
          </div>
          <button type="button" className="iconButton" aria-label="关闭" onClick={onClose}>
            <X size={16} aria-hidden />
          </button>
        </div>

        <form className={orgStyles.formStack} onSubmit={(e) => void handleSubmit(e)}>
          {/* Cover preview + quick toggles */}
          <div className={orgStyles.coverPreviewRow}>
            <div className={orgStyles.coverBox}>
              {currentCoverUrl ? (
                <img src={currentCoverUrl} alt="" onError={() => setCoverBroken(true)} />
              ) : (
                <div className={orgStyles.coverFallback} data-tone={tone}>{initial}</div>
              )}
            </div>
            <div style={{ flex: '1 1 auto', minWidth: 0, display: 'grid', gap: 6 }}>
              <strong style={{ fontSize: '0.88rem', overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
                {previewTitle}
              </strong>
              <div className="actions" style={{ gap: 6 }}>
                <button
                  type="button"
                  className={orgStyles.toggleChip}
                  data-active={favorite}
                  onClick={() => setFavorite((v) => !v)}
                >
                  <Star size={13} fill={favorite ? 'currentColor' : 'none'} aria-hidden />
                  {favorite ? '已收藏' : '收藏'}
                </button>
                <button
                  type="button"
                  className={orgStyles.toggleChip}
                  data-active={hidden}
                  onClick={() => setHidden((v) => !v)}
                >
                  {hidden ? <EyeOff size={13} aria-hidden /> : <Eye size={13} aria-hidden />}
                  {hidden ? '已隐藏' : '正常显示'}
                </button>
                {coverAssetId && (
                  <button
                    type="button"
                    className="button ghost small"
                    onClick={() => setCoverAssetId('')}
                  >
                    清除封面
                  </button>
                )}
              </div>
            </div>
          </div>

          <label className="field">
            <span>展示名称（留空则使用文件名）</span>
            <input
              type="text"
              maxLength={120}
              placeholder={nativeWorkflowTitle({ path: workflow.path, display_name: null })}
              value={displayName}
              onChange={(e) => setDisplayName(e.target.value)}
            />
          </label>

          <div className="field">
            <span>架构 / 分类</span>
            <div style={{ display: 'flex', gap: 8, alignItems: 'center' }}>
              {addingCategory ? (
                <>
                  <input
                    type="text"
                    maxLength={40}
                    placeholder="输入新分类名，如 Flux / Wan2.2 / Illustrious"
                    value={newCategoryInput}
                    onChange={(e) => setNewCategoryInput(e.target.value)}
                    style={{ flex: 1 }}
                  />
                  <button
                    type="button"
                    className="button secondary small"
                    onClick={() => { setAddingCategory(false); setNewCategoryInput(''); }}
                  >
                    取消
                  </button>
                </>
              ) : (
                <>
                  <select
                    value={category}
                    onChange={(e) => setCategory(e.target.value)}
                    style={{ flex: 1 }}
                  >
                    <option value="">未分类</option>
                    {categories.map((cat) => (
                      <option key={cat} value={cat}>{cat}</option>
                    ))}
                  </select>
                  <button
                    type="button"
                    className="button secondary small"
                    onClick={() => setAddingCategory(true)}
                  >
                    <Plus size={13} aria-hidden />新建分类
                  </button>
                </>
              )}
            </div>
          </div>

          <label className="field">
            <span>简介 / 用途说明</span>
            <textarea
              rows={2}
              maxLength={600}
              placeholder="记录模型搭配、推荐分辨率、采样步数或适用场景…"
              value={description}
              onChange={(e) => setDescription(e.target.value)}
            />
          </label>

          <label className="field">
            <span>AI 提示词写作笔记（供提示词助手参考）</span>
            <textarea
              rows={3}
              maxLength={4000}
              placeholder="例如：此工作流偏好自然语言长句 / Danbooru 标签；负面提示词留空即可…"
              value={llmNotes}
              onChange={(e) => setLlmNotes(e.target.value)}
            />
          </label>

          {/* Gallery cover picker */}
          <div className="field">
            <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 8 }}>
              <span>从原生作品库（Drive）选择封面</span>
              <span className="muted small">{loadingCovers ? '读取中…' : `共 ${imageAssets.length} 张图片`}</span>
            </div>
            {loadingCovers ? (
              <p className="muted small">正在读取 Google Drive 原生作品…</p>
            ) : nativeOutputs.length > 0 ? (
              <>
                <div className={orgStyles.searchWrap} style={{ flex: 'none' }}>
                  <Search size={14} className={orgStyles.searchIcon} aria-hidden />
                  <input
                    type="text"
                    className={orgStyles.searchInput}
                    placeholder="按文件名筛选封面图…"
                    value={coverSearch}
                    onChange={(e) => setCoverSearch(e.target.value)}
                  />
                  {coverSearch && (
                    <button
                      type="button"
                      className={orgStyles.searchClear}
                      aria-label="清空"
                      onClick={() => setCoverSearch('')}
                    >
                      <X size={13} aria-hidden />
                    </button>
                  )}
                </div>
                {imageAssets.length > 0 ? (
                  <div className={orgStyles.coverPickerGrid}>
                    {imageAssets.map((asset) => {
                      const encodedId = nativeCoverAssetId(asset.id);
                      const selected = encodedId === coverAssetId;
                      return (
                        <button
                          key={asset.id}
                          type="button"
                          className={orgStyles.coverPickThumb}
                          data-active={selected}
                          title={asset.filename || asset.id}
                          onClick={() => setCoverAssetId(selected ? '' : encodedId)}
                        >
                          <img src={asset.thumbnail_url || asset.content_url} alt="" loading="lazy" />
                        </button>
                      );
                    })}
                  </div>
                ) : (
                  <p className="muted small">没有匹配的图片。</p>
                )}
              </>
            ) : (
              <p className="muted small">原生作品库（Drive）暂无图片；也可在「作品」页查看任意图片时点击「设为工作流封面」。</p>
            )}
          </div>

          {error && <p className="status error" role="alert">{error}</p>}

          <div className="actions" style={{ justifyContent: 'flex-end' }}>
            <button type="button" className="button secondary" disabled={saving} onClick={onClose}>
              取消
            </button>
            <button type="submit" className="button" disabled={saving}>
              {saving ? <><Loader2 size={14} className={styles.spin} aria-hidden />保存中…</> : '保存更改'}
            </button>
          </div>
        </form>
      </section>
    </div>
  );
}

/* ────────────────────── 2. Category Manager Modal ────────────────────── */

export function NativeWorkflowCategoryModal({
  categories,
  countsByCategory,
  onClose,
  onChanged,
}: {
  categories: string[];
  countsByCategory: Record<string, number>;
  onClose: () => void;
  onChanged: (message: string) => void;
}) {
  useBodyScrollLock(true);

  const [newName, setNewName] = useState('');
  const [renaming, setRenaming] = useState<string | null>(null);
  const [renameText, setRenameText] = useState('');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');

  async function handleAdd(e: React.FormEvent) {
    e.preventDefault();
    const trimmed = newName.trim();
    if (!trimmed || busy) return;
    if (categories.includes(trimmed)) {
      setError(`分类「${trimmed}」已存在`);
      return;
    }
    setBusy(true);
    setError('');
    try {
      await patchNativeWorkflowPrefs({ add_category: trimmed });
      setNewName('');
      onChanged(`已添加分类「${trimmed}」`);
    } catch (cause) {
      setError(apiMessage(cause));
    } finally {
      setBusy(false);
    }
  }

  async function handleRename(from: string) {
    const to = renameText.trim();
    if (!to || to === from || busy) {
      setRenaming(null);
      return;
    }
    setBusy(true);
    setError('');
    try {
      await patchNativeWorkflowPrefs({ rename_category: { from, to } });
      setRenaming(null);
      setRenameText('');
      onChanged(`已将分类「${from}」重命名为「${to}」`);
    } catch (cause) {
      setError(apiMessage(cause));
    } finally {
      setBusy(false);
    }
  }

  async function handleDelete(cat: string) {
    if (busy) return;
    setBusy(true);
    setError('');
    try {
      await patchNativeWorkflowPrefs({ delete_category: cat });
      onChanged(`已删除分类「${cat}」（相关工作流已移至未分类）`);
    } catch (cause) {
      setError(apiMessage(cause));
    } finally {
      setBusy(false);
    }
  }

  async function handleMove(index: number, delta: -1 | 1) {
    const nextIdx = index + delta;
    if (nextIdx < 0 || nextIdx >= categories.length || busy) return;
    const next = [...categories];
    const [moved] = next.splice(index, 1);
    next.splice(nextIdx, 0, moved);
    setBusy(true);
    setError('');
    try {
      await patchNativeWorkflowPrefs({ reorder_categories: next });
      onChanged('已更新分类排序');
    } catch (cause) {
      setError(apiMessage(cause));
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className={styles.dialogBackdrop} role="presentation" onClick={onClose}>
      <section
        className={orgStyles.subDialog}
        role="dialog"
        aria-modal="true"
        aria-label="管理工作流分类"
        onClick={(e) => e.stopPropagation()}
      >
        <div className={orgStyles.pickerHead}>
          <div className={orgStyles.pickerHeadTitle}>
            <Layers size={16} aria-hidden />
            <h2>管理架构 / 分类</h2>
          </div>
          <button type="button" className="iconButton" aria-label="关闭" onClick={onClose}>
            <X size={16} aria-hidden />
          </button>
        </div>

        <p className="muted small" style={{ margin: 0 }}>
          分类会同步保存到原生工作流偏好中，供「资产 → 工作流」和「原生 ComfyUI」模型预热共用。
        </p>

        <form onSubmit={(e) => void handleAdd(e)} style={{ display: 'flex', gap: 8 }}>
          <input
            type="text"
            maxLength={40}
            placeholder="新增分类名（如 Flux / Z-Image / Wan2.2）"
            value={newName}
            disabled={busy}
            onChange={(e) => setNewName(e.target.value)}
            style={{ flex: 1 }}
          />
          <button type="submit" className="button small" disabled={busy || !newName.trim()}>
            <FolderPlus size={14} aria-hidden />添加
          </button>
        </form>

        {error && <p className="status error" role="alert">{error}</p>}

        <div className={orgStyles.listStack}>
          {categories.length === 0 ? (
            <p className="muted small">还没有自定义分类。</p>
          ) : (
            categories.map((cat, idx) => (
              <div key={cat} className={orgStyles.familyRow}>
                {renaming === cat ? (
                  <div style={{ display: 'flex', gap: 6, flex: 1 }}>
                    <input
                      type="text"
                      maxLength={40}
                      value={renameText}
                      autoFocus
                      disabled={busy}
                      onChange={(e) => setRenameText(e.target.value)}
                      onKeyDown={(e) => {
                        if (e.key === 'Enter') {
                          e.preventDefault();
                          void handleRename(cat);
                        } else if (e.key === 'Escape') {
                          setRenaming(null);
                        }
                      }}
                      style={{ flex: 1 }}
                    />
                    <button type="button" className="button small" disabled={busy} onClick={() => void handleRename(cat)}>
                      <Check size={13} aria-hidden />确定
                    </button>
                    <button type="button" className="button ghost small" disabled={busy} onClick={() => setRenaming(null)}>
                      取消
                    </button>
                  </div>
                ) : (
                  <>
                    <div className={orgStyles.familyRowName}>
                      <span>{cat}</span>
                      <span className={orgStyles.miniBadge}>{countsByCategory[cat] || 0}</span>
                    </div>
                    <button
                      type="button"
                      className={orgStyles.iconBtn}
                      title="上移"
                      disabled={busy || idx === 0}
                      onClick={() => void handleMove(idx, -1)}
                    >
                      <ArrowUp size={14} aria-hidden />
                    </button>
                    <button
                      type="button"
                      className={orgStyles.iconBtn}
                      title="下移"
                      disabled={busy || idx === categories.length - 1}
                      onClick={() => void handleMove(idx, 1)}
                    >
                      <ArrowDown size={14} aria-hidden />
                    </button>
                    <button
                      type="button"
                      className={orgStyles.iconBtn}
                      title="重命名"
                      disabled={busy}
                      onClick={() => { setRenaming(cat); setRenameText(cat); }}
                    >
                      <Pencil size={14} aria-hidden />
                    </button>
                    <button
                      type="button"
                      className={orgStyles.iconBtn}
                      title="删除分类"
                      disabled={busy}
                      onClick={() => void handleDelete(cat)}
                    >
                      <Trash2 size={14} aria-hidden />
                    </button>
                  </>
                )}
              </div>
            ))
          )}
        </div>

        <div className="actions" style={{ justifyContent: 'flex-end' }}>
          <button type="button" className="button secondary" onClick={onClose}>完成</button>
        </div>
      </section>
    </div>
  );
}

/* ────────────────────── 3. Online + Offline Import Modal ────────────────────── */

type ParsedImportSource = {
  workflow: Record<string, unknown>;
  isUi: boolean;
  isApi: boolean;
  nodeCount: number;
  modelFiles: string[];
  warnings: string[];
  sourceLabel: string;
  thumbUrl?: string;
};

export function NativeWorkflowImportModal({
  categories,
  onlineAvailable,
  offlineWritable,
  lockReason,
  initialImport,
  onClose,
  onImported,
}: {
  categories: string[];
  onlineAvailable: boolean;
  offlineWritable: boolean;
  lockReason?: string | null;
  initialImport?: PendingNativeWorkflowImport | null;
  onClose: () => void;
  onImported: (res: NativeWorkflowImportResponse) => void;
}) {
  useBodyScrollLock(true);

  const [parsed, setParsed] = useState<ParsedImportSource | null>(() => {
    if (!initialImport) return null;
    const isUi = isUiWorkflowGraph(initialImport.workflow);
    const isApi = !isUi && isApiPromptGraph(initialImport.workflow);
    const nodeCount = isUi && Array.isArray(initialImport.workflow.nodes)
      ? initialImport.workflow.nodes.length
      : Object.keys(initialImport.workflow).length;
    return {
      workflow: initialImport.workflow,
      isUi,
      isApi,
      nodeCount,
      modelFiles: [],
      warnings: isApi ? ['检测到纯 API Prompt 格式，导入画布目录时可自动转为可视化节点图。'] : [],
      sourceLabel: initialImport.sourceHint || '来自 PNG 原图提取',
      thumbUrl: initialImport.thumbUrl,
    };
  });
  const [parsing, setParsing] = useState(false);
  const [parseError, setParseError] = useState('');

  const [pathInput, setPathInput] = useState(() =>
    initialImport ? normalizeImportFilename(initialImport.filename) : '',
  );
  const [target, setTarget] = useState<NativeWorkflowImportTarget>('comfy');
  const [overwrite, setOverwrite] = useState(false);
  const [convertApiToCanvas, setConvertApiToCanvas] = useState(true);
  const [displayName, setDisplayName] = useState(initialImport?.suggestedTitle || '');
  const [category, setCategory] = useState('');
  const [description, setDescription] = useState('');
  const [submitting, setSubmitting] = useState(false);
  const [submitError, setSubmitError] = useState('');

  useEffect(() => {
    if (!initialImport) return;
    setPathInput(normalizeImportFilename(initialImport.filename));
    if (initialImport.suggestedTitle) setDisplayName(initialImport.suggestedTitle);
  }, [initialImport]);

  function applyExtractedPayload(
    wf: Record<string, unknown> | undefined,
    prompt: Record<string, unknown> | undefined,
    meta: {
      filename: string;
      sourceLabel: string;
      modelFiles?: string[];
      warnings?: string[];
      thumbUrl?: string;
    },
  ) {
    const chosen = wf || prompt;
    if (!chosen) {
      throw new Error('未检测到有效的 ComfyUI 工作流或 API Prompt 数据');
    }
    const isUi = isUiWorkflowGraph(chosen);
    const isApi = !isUi && isApiPromptGraph(chosen);
    const nodeCount = isUi && Array.isArray(chosen.nodes)
      ? chosen.nodes.length
      : Object.keys(chosen).length;
    setParsed({
      workflow: chosen,
      isUi,
      isApi,
      nodeCount,
      modelFiles: meta.modelFiles || [],
      warnings: meta.warnings || [],
      sourceLabel: meta.sourceLabel,
      thumbUrl: meta.thumbUrl,
    });
    const normalized = normalizeImportFilename(meta.filename);
    if (normalized) setPathInput(normalized);
    setParseError('');
    setSubmitError('');
  }

  async function handleSelectFile(file: File) {
    setParsing(true);
    setParseError('');
    setSubmitError('');
    try {
      const lower = file.name.toLowerCase();
      if (lower.endsWith('.png') || file.type === 'image/png') {
        if (file.size > MAX_IMAGE) throw new Error('PNG 图片超过 32 MiB 限制');
        const buf = await file.arrayBuffer();
        const extracted = await extractPng(new Uint8Array(buf));
        const thumbUrl = URL.createObjectURL(file);
        applyExtractedPayload(extracted.workflow, extracted.prompt, {
          filename: file.name,
          sourceLabel: `PNG 原图 · ${file.name}`,
          modelFiles: extracted.model_files,
          warnings: extracted.warnings,
          thumbUrl,
        });
      } else {
        const text = await file.text();
        const { value, sanitizedNonFinite } = parseWorkflowJson(text);
        if (!value || typeof value !== 'object' || Array.isArray(value)) {
          throw new Error('JSON 根节点必须是对象');
        }
        const extracted = extractPlainComfyWorkflow(value as Record<string, unknown>, {
          fileSize: file.size,
          warnings: sanitizedNonFinite ? ['已自动清理非标准数值（NaN/Infinity）'] : [],
        });
        applyExtractedPayload(extracted.workflow, extracted.prompt, {
          filename: file.name,
          sourceLabel: `JSON 文件 · ${file.name}`,
          modelFiles: extracted.model_files,
          warnings: extracted.warnings,
        });
      }
    } catch (cause) {
      setParseError(apiMessage(cause));
    } finally {
      setParsing(false);
    }
  }

  async function handleSubmitUrl(url: string): Promise<boolean> {
    setParsing(true);
    setParseError('');
    setSubmitError('');
    try {
      const res = await fetchNativeWorkflowUrl(url.trim());
      if (!res.ui_graph && !res.api_graph && !res.workflow) {
        throw new Error('该链接中未找到 ComfyUI 工作流节点数据（可能是 A1111 参数图或普通图片）');
      }
      applyExtractedPayload(res.ui_graph || undefined, res.api_graph || (res.ui_graph ? undefined : res.workflow), {
        filename: res.source_name || 'imported-workflow.json',
        sourceLabel: `URL 拉取 · ${res.source_host || 'HTTPS'}`,
        modelFiles: [],
        warnings: res.warnings || [],
        thumbUrl: res.preview_data_url || undefined,
      });
      return true;
    } catch (cause) {
      setParseError(apiMessage(cause));
      return false;
    } finally {
      setParsing(false);
    }
  }

  async function handleSubmitPaste(text: string): Promise<boolean> {
    setParsing(true);
    setParseError('');
    setSubmitError('');
    try {
      const { value, sanitizedNonFinite } = parseWorkflowJson(text);
      if (!value || typeof value !== 'object' || Array.isArray(value)) {
        throw new Error('粘贴的内容不是有效的 JSON 对象');
      }
      const extracted = extractPlainComfyWorkflow(value as Record<string, unknown>, {
        warnings: sanitizedNonFinite ? ['已自动清理非标准数值（NaN/Infinity）'] : [],
      });
      applyExtractedPayload(extracted.workflow, extracted.prompt, {
        filename: 'pasted-workflow.json',
        sourceLabel: '剪贴板 JSON',
        modelFiles: extracted.model_files,
        warnings: extracted.warnings,
      });
      return true;
    } catch (cause) {
      setParseError(apiMessage(cause));
      return false;
    } finally {
      setParsing(false);
    }
  }

  async function handleImport(e: React.FormEvent) {
    e.preventDefault();
    if (!parsed || submitting) return;
    const normalizedPath = normalizeImportFilename(pathInput);
    if (!normalizedPath) {
      setSubmitError('请填写有效的工作流文件名（如 flux-portrait.json）');
      return;
    }
    setSubmitting(true);
    setSubmitError('');
    try {
      const hasMeta = Boolean(displayName.trim() || category.trim() || description.trim());
      const res = await importNativeWorkflow({
        path: normalizedPath,
        workflow: parsed.workflow,
        target,
        overwrite,
        convert_api_to_canvas: target === 'comfy' && parsed.isApi ? convertApiToCanvas : false,
        metadata: hasMeta
          ? {
              ...(displayName.trim() ? { display_name: displayName.trim() } : {}),
              ...(category.trim() ? { category: category.trim() } : {}),
              ...(description.trim() ? { description: description.trim() } : {}),
            }
          : undefined,
      });
      onImported(res);
    } catch (cause) {
      setSubmitError(apiMessage(cause));
    } finally {
      setSubmitting(false);
    }
  }

  const modeToneLabel = onlineAvailable
    ? '当前原生 ComfyUI 在线：将直接推送至实时实例画布'
    : offlineWritable
      ? '当前无运行实例：将离线直写 Google Drive 工作区，下次开机自动加载'
      : (lockReason || '实例处于过渡状态，请稍后再试');

  return (
    <div className={styles.dialogBackdrop} role="presentation" onClick={onClose}>
      <section
        className={orgStyles.pickerDialog}
        style={{ maxWidth: 680 }}
        role="dialog"
        aria-modal="true"
        aria-label="导入原生 ComfyUI 工作流"
        onClick={(e) => e.stopPropagation()}
      >
        <div className={orgStyles.pickerHead}>
          <div className={orgStyles.pickerHeadTitle}>
            <Upload size={17} aria-hidden />
            <h2>导入工作流</h2>
            <span className={orgStyles.miniBadge} data-tone={onlineAvailable ? 'active' : undefined}>
              {onlineAvailable ? <Wifi size={11} aria-hidden /> : <Cloud size={11} aria-hidden />}
              {onlineAvailable ? '在线直写 ComfyUI' : '离线直写 Drive'}
            </span>
          </div>
          <button type="button" className="iconButton" aria-label="关闭" onClick={onClose}>
            <X size={16} aria-hidden />
          </button>
        </div>

        <p className="muted small" style={{ margin: 0 }}>{modeToneLabel}</p>

        <div className={orgStyles.pickerBody}>
          {!parsed ? (
            <WorkflowSourceDropzone
              description="支持拖拽/选择 ComfyUI 工作流 .json、含元数据的 .png 原图、粘贴 JSON 文本或输入 GitHub / HuggingFace / Civitai 链接"
              busy={parsing}
              busyLabel="正在解析工作流…"
              onSelectFile={handleSelectFile}
              onSubmitUrl={handleSubmitUrl}
              onSubmitPaste={handleSubmitPaste}
            />
          ) : (
            <form id="native-wf-import-form" className={orgStyles.formStack} onSubmit={(e) => void handleImport(e)}>
              <div className={orgStyles.coverPreviewRow}>
                {parsed.thumbUrl ? (
                  <div className={orgStyles.coverBox}>
                    <img src={parsed.thumbUrl} alt="" />
                  </div>
                ) : (
                  <div className={orgStyles.coverBox}>
                    <div className={orgStyles.coverFallback} data-tone="krea">
                      <FileCode2 size={20} aria-hidden />
                    </div>
                  </div>
                )}
                <div style={{ flex: 1, minWidth: 0, display: 'grid', gap: 4 }}>
                  <div style={{ display: 'flex', alignItems: 'center', gap: 6, flexWrap: 'wrap' }}>
                    <strong style={{ fontSize: '0.88rem' }}>{parsed.sourceLabel}</strong>
                    <span className={orgStyles.miniBadge}>
                      {parsed.isUi ? '画布 UI 图' : parsed.isApi ? 'API Prompt' : 'JSON 图'}
                    </span>
                    <span className={orgStyles.miniBadge}>{parsed.nodeCount} 节点</span>
                    {parsed.modelFiles.length > 0 && (
                      <span className={orgStyles.miniBadge}>{parsed.modelFiles.length} 个模型引用</span>
                    )}
                  </div>
                  {parsed.warnings.length > 0 && (
                    <span className="muted small">{parsed.warnings[0]}</span>
                  )}
                </div>
                <button
                  type="button"
                  className="button ghost small"
                  onClick={() => { setParsed(null); setSubmitError(''); }}
                >
                  重选来源
                </button>
              </div>

              <label className="field">
                <span>保存文件名（可含子目录，如 <code>flux/portrait.json</code>）</span>
                <input
                  type="text"
                  required
                  placeholder="my-workflow.json"
                  value={pathInput}
                  onChange={(e) => setPathInput(e.target.value)}
                />
              </label>

              <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(200px, 1fr))', gap: 10 }}>
                <label className="field">
                  <span>目标目录</span>
                  <select
                    value={target}
                    onChange={(e) => setTarget(e.target.value as NativeWorkflowImportTarget)}
                  >
                    <option value="comfy">ComfyUI 画布目录（默认）</option>
                    <option value="warmup">预热 API 目录（warmup）</option>
                  </select>
                </label>

                <label className="field">
                  <span>架构 / 分类（可选）</span>
                  <select value={category} onChange={(e) => setCategory(e.target.value)}>
                    <option value="">暂不分类</option>
                    {categories.map((cat) => (
                      <option key={cat} value={cat}>{cat}</option>
                    ))}
                  </select>
                </label>
              </div>

              <label className="field">
                <span>展示名称（可选，留空则显示文件名）</span>
                <input
                  type="text"
                  maxLength={120}
                  placeholder="如：Flux 写实人像 v2"
                  value={displayName}
                  onChange={(e) => setDisplayName(e.target.value)}
                />
              </label>

              <label className="field">
                <span>简介 / 备注（可选）</span>
                <textarea
                  rows={2}
                  maxLength={600}
                  placeholder="记录适用模型、采样器或注意事项…"
                  value={description}
                  onChange={(e) => setDescription(e.target.value)}
                />
              </label>

              <div style={{ display: 'flex', flexWrap: 'wrap', gap: 14 }}>
                <label style={{ display: 'inline-flex', alignItems: 'center', gap: 6, fontSize: '0.82rem', cursor: 'pointer' }}>
                  <input
                    type="checkbox"
                    checked={overwrite}
                    onChange={(e) => setOverwrite(e.target.checked)}
                  />
                  若同名文件已存在则覆盖
                </label>
                {target === 'comfy' && parsed.isApi && (
                  <label style={{ display: 'inline-flex', alignItems: 'center', gap: 6, fontSize: '0.82rem', cursor: 'pointer' }}>
                    <input
                      type="checkbox"
                      checked={convertApiToCanvas}
                      onChange={(e) => setConvertApiToCanvas(e.target.checked)}
                    />
                    自动将纯 API Prompt 转为 ComfyUI 可视化画布
                  </label>
                )}
              </div>
            </form>
          )}

          {parseError && <p className="status error" role="alert">{parseError}</p>}
          {submitError && <p className="status error" role="alert">{submitError}</p>}
        </div>

        <div className="actions" style={{ justifyContent: 'flex-end', flexShrink: 0 }}>
          <button type="button" className="button secondary" disabled={submitting} onClick={onClose}>
            取消
          </button>
          {parsed && (
            <button
              type="submit"
              form="native-wf-import-form"
              className="button"
              disabled={submitting || (!onlineAvailable && !offlineWritable)}
            >
              {submitting ? (
                <><Loader2 size={14} className={styles.spin} aria-hidden />导入中…</>
              ) : onlineAvailable ? (
                '推送至在线 ComfyUI'
              ) : (
                '写入 Drive 工作区'
              )}
            </button>
          )}
        </div>
      </section>
    </div>
  );
}

/* ────────────────────── 4. Pick Native Workflow for Cover Modal ────────────────────── */

export function SetNativeWorkflowCoverModal({
  asset,
  workflows,
  onClose,
  onSaved,
}: {
  asset: NativeOutputAsset;
  workflows: WorkspaceWorkflowItem[];
  onClose: () => void;
  onSaved: (message: string) => void;
}) {
  useBodyScrollLock(true);

  const [query, setQuery] = useState('');
  const [savingKey, setSavingKey] = useState('');
  const [error, setError] = useState('');
  const [brokenIds, setBrokenIds] = useState<Set<string>>(() => new Set());
  const targetCoverId = nativeCoverAssetId(asset.id);

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    return workflows.filter((wf) => {
      if (!q) return true;
      const hay = `${nativeWorkflowTitle(wf)} ${wf.path} ${wf.category || ''}`.toLowerCase();
      return hay.includes(q);
    });
  }, [workflows, query]);

  async function assignCover(wf: WorkspaceWorkflowItem) {
    const key = nativeWorkflowPrefKey(wf);
    setSavingKey(key);
    setError('');
    try {
      await patchNativeWorkflowPrefs({
        items: [
          {
            source: nativeWorkflowPrefSource(wf.source),
            path: wf.path,
            cover_asset_id: targetCoverId,
          },
        ],
      });
      onSaved(`已将此图设为工作流「${nativeWorkflowTitle(wf)}」的封面`);
    } catch (cause) {
      setError(apiMessage(cause));
    } finally {
      setSavingKey('');
    }
  }

  return (
    <div className={styles.dialogBackdrop} role="presentation" onClick={onClose}>
      <section
        className={orgStyles.subDialog}
        role="dialog"
        aria-modal="true"
        aria-label="设为原生工作流封面"
        onClick={(e) => e.stopPropagation()}
      >
        <div className={orgStyles.pickerHead}>
          <div className={orgStyles.pickerHeadTitle}>
            <ImageIcon size={16} aria-hidden />
            <h2>设为原生工作流封面</h2>
          </div>
          <button type="button" className="iconButton" aria-label="关闭" onClick={onClose}>
            <X size={16} aria-hidden />
          </button>
        </div>

        <div className={orgStyles.coverPreviewRow}>
          <div className={orgStyles.coverBox}>
            <img src={asset.thumbnail_url || asset.content_url} alt="" />
          </div>
          <div style={{ minWidth: 0 }}>
            <strong style={{ fontSize: '0.86rem', display: 'block', overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
              {asset.filename || asset.id}
            </strong>
            <span className="muted small">点击下方任意原生工作流即可将此图设为封面。</span>
          </div>
        </div>

        <div className={orgStyles.searchWrap} style={{ flex: 'none' }}>
          <Search size={14} className={orgStyles.searchIcon} aria-hidden />
          <input
            type="text"
            className={orgStyles.searchInput}
            placeholder="搜索工作流名称、路径或分类…"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
          />
          {query && (
            <button type="button" className={orgStyles.searchClear} aria-label="清空" onClick={() => setQuery('')}>
              <X size={13} aria-hidden />
            </button>
          )}
        </div>

        {error && <p className="status error" role="alert">{error}</p>}

        <div className={orgStyles.listStack} style={{ maxHeight: 300, overflowY: 'auto' }}>
          {filtered.length === 0 ? (
            <p className="muted small">没有找到匹配的原生工作流。</p>
          ) : (
            filtered.map((wf) => {
              const key = nativeWorkflowPrefKey(wf);
              const title = nativeWorkflowTitle(wf);
              const coverUrl = wf.cover_asset_id && !brokenIds.has(wf.cover_asset_id)
                ? nativeWorkflowCoverUrl(wf.cover_asset_id, true)
                : null;
              const isCurrent = wf.cover_asset_id === targetCoverId;
              return (
                <button
                  key={`${wf.source}:${wf.path}`}
                  type="button"
                  className={orgStyles.wfTile}
                  style={{ textAlign: 'left', cursor: 'pointer' }}
                  data-on={isCurrent}
                  disabled={Boolean(savingKey)}
                  onClick={() => void assignCover(wf)}
                >
                  <div className={orgStyles.wfTileRow} style={{ alignItems: 'center' }}>
                    <div className={`${orgStyles.coverBox} ${orgStyles.coverBoxSm}`}>
                      {coverUrl ? (
                        <img
                          src={coverUrl}
                          alt=""
                          onError={() => {
                            if (wf.cover_asset_id) {
                              setBrokenIds((prev) => new Set(prev).add(wf.cover_asset_id!));
                            }
                          }}
                        />
                      ) : (
                        <div className={orgStyles.coverFallback} data-tone={nativeCoverTone(wf.category, wf.path)}>
                          {nativeCoverInitial(title, wf.category)}
                        </div>
                      )}
                    </div>
                    <div className={orgStyles.wfInfo}>
                      <span className={orgStyles.wfTitle}>{title}</span>
                      <span className={orgStyles.wfKeyLine}>{wf.path}</span>
                    </div>
                    {savingKey === key ? (
                      <Loader2 size={14} className={styles.spin} aria-hidden />
                    ) : isCurrent ? (
                      <span className={orgStyles.miniBadge} data-tone="active">当前封面</span>
                    ) : (
                      <span className={orgStyles.miniBadge}>选择</span>
                    )}
                  </div>
                </button>
              );
            })
          )}
        </div>
      </section>
    </div>
  );
}
