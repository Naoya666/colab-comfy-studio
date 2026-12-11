import { useEffect, useMemo, useRef, useState } from 'react';
import {
  AlertTriangle,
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
  Link2,
  Loader2,
  Pencil,
  Plus,
  Search,
  Sparkles,
  Star,
  Trash2,
  Upload,
  Wifi,
  X,
  ZoomIn,
} from 'lucide-react';
import { apiMessage, getNativeOutputs, type NativeOutputAsset } from '../lib/gpu-api';
import {
  formatClipboardWorkflowImageError,
  isGenericClipboardFilename,
  isImageFile,
  isPngFile,
  type FileDropSource,
} from '../lib/clipboard-paste';
import { useBodyScrollLock } from '../lib/modal-scroll-lock';
import type { PendingWorkflowDependencyInspect } from '../lib/model-library';
import {
  extractPlainComfyWorkflow,
  extractPng,
  MAX_IMAGE,
  parseWorkflowJson,
  type ExtractedWorkflow,
} from '../lib/png-workflow';
import { validateWorkflowUrlInput } from '../lib/workflow-import';
import { WorkflowCoverLightbox } from './WorkflowCoverLightbox';
import type { WorkspaceWorkflowItem } from '../lib/native-workspace';
import {
  bindNativeWorkflowApi,
  clearCachedWorkspaceOverview,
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
import { NativeWorkflowApiBindPanel } from './NativeWorkflowApiBindPanel';
import { WorkflowInspectModal } from './WorkflowInspectModal';
import { WorkflowSourceDropzone } from './WorkflowSourceDropzone';
import orgStyles from './WorkflowOrganizer.module.css';
import styles from '../gpu.module.css';

/* ────────────────────── 1. Metadata & Cover Editor Form / Modal ────────────────────── */

export function NativeWorkflowMetadataForm({
  workflow,
  categories,
  onCancel,
  onSaved,
}: {
  workflow: WorkspaceWorkflowItem;
  categories: string[];
  onCancel?: () => void;
  onSaved: (message: string) => void;
}) {

  const [displayName, setDisplayName] = useState(workflow.display_name || '');
  const [category, setCategory] = useState(workflow.category || '');
  const [newCategoryInput, setNewCategoryInput] = useState('');
  const [addingCategory, setAddingCategory] = useState(false);
  const [description, setDescription] = useState(workflow.description || '');
  const [llmNotes, setLlmNotes] = useState(workflow.llm_prompt_notes || '');
  const [coverAssetId, setCoverAssetId] = useState(workflow.cover_asset_id || '');
  const [coverBroken, setCoverBroken] = useState(false);
  const [coverPreviewOpen, setCoverPreviewOpen] = useState(false);
  const [favorite, setFavorite] = useState(Boolean(workflow.favorite));
  const [hidden, setHidden] = useState(Boolean(workflow.hidden));
  const [coverSearch, setCoverSearch] = useState('');
  const [debouncedCoverSearch, setDebouncedCoverSearch] = useState('');
  const [coverScope, setCoverScope] = useState<'own' | 'all'>('all');
  const scopeTouchedRef = useRef(false);
  const [ownCovers, setOwnCovers] = useState<{ items: NativeOutputAsset[]; total: number; hasMore: boolean }>({
    items: [],
    total: 0,
    hasMore: false,
  });
  const [allCovers, setAllCovers] = useState<{ items: NativeOutputAsset[]; total: number; hasMore: boolean }>({
    items: [],
    total: 0,
    hasMore: false,
  });
  const [searchCovers, setSearchCovers] = useState<{ items: NativeOutputAsset[]; total: number; hasMore: boolean }>({
    items: [],
    total: 0,
    hasMore: false,
  });
  const [loadingCovers, setLoadingCovers] = useState(true);
  const [searchingCovers, setSearchingCovers] = useState(false);
  const [loadingMoreCovers, setLoadingMoreCovers] = useState(false);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState('');
  const currentWfKey = nativeWorkflowPrefKey(workflow);
  const COVER_PAGE_SIZE = 48;

  useEffect(() => {
    const timer = window.setTimeout(() => setDebouncedCoverSearch(coverSearch.trim()), 200);
    return () => window.clearTimeout(timer);
  }, [coverSearch]);

  useEffect(() => {
    const controller = new AbortController();
    let alive = true;
    setLoadingCovers(true);
    Promise.all([
      getNativeOutputs(
        { mediaType: 'image', workflowKey: currentWfKey, limit: COVER_PAGE_SIZE, offset: 0 },
        controller.signal,
      ).catch(() => null),
      getNativeOutputs(
        { mediaType: 'image', limit: COVER_PAGE_SIZE, offset: 0 },
        controller.signal,
      ).catch(() => null),
    ])
      .then(([ownPage, allPage]) => {
        if (!alive) return;
        const ownItems = (ownPage?.items || []).filter((a) => (a.mime || '').startsWith('image/'));
        const ownTotal = typeof ownPage?.total === 'number' ? ownPage.total : ownItems.length;
        const allItems = (allPage?.items || []).filter((a) => (a.mime || '').startsWith('image/'));
        const allTotal = typeof allPage?.total === 'number' ? allPage.total : allItems.length;
        setOwnCovers({ items: ownItems, total: ownTotal, hasMore: Boolean(ownPage?.has_more) });
        setAllCovers({ items: allItems, total: allTotal, hasMore: Boolean(allPage?.has_more) });
        if (!scopeTouchedRef.current) {
          setCoverScope(ownTotal > 0 ? 'own' : 'all');
        }
      })
      .finally(() => {
        if (alive) setLoadingCovers(false);
      });
    return () => {
      alive = false;
      controller.abort();
    };
  }, [currentWfKey]);

  useEffect(() => {
    if (!debouncedCoverSearch) {
      setSearchingCovers(false);
      return;
    }
    const controller = new AbortController();
    let alive = true;
    setSearchingCovers(true);
    getNativeOutputs(
      {
        mediaType: 'image',
        workflowKey: coverScope === 'own' ? currentWfKey : '',
        q: debouncedCoverSearch,
        limit: COVER_PAGE_SIZE,
        offset: 0,
      },
      controller.signal,
    )
      .then((page) => {
        if (!alive) return;
        const items = (page.items || []).filter((a) => (a.mime || '').startsWith('image/'));
        setSearchCovers({
          items,
          total: typeof page.total === 'number' ? page.total : items.length,
          hasMore: Boolean(page.has_more),
        });
      })
      .catch(() => {
        if (alive) setSearchCovers({ items: [], total: 0, hasMore: false });
      })
      .finally(() => {
        if (alive) setSearchingCovers(false);
      });
    return () => {
      alive = false;
      controller.abort();
    };
  }, [debouncedCoverSearch, coverScope, currentWfKey]);

  useEffect(() => {
    setCoverBroken(false);
  }, [coverAssetId]);

  const activeCoverState = debouncedCoverSearch
    ? searchCovers
    : coverScope === 'own'
      ? ownCovers
      : allCovers;
  const imageAssets = activeCoverState.items;
  const activeCoverTotal = activeCoverState.total;
  const activeCoverHasMore = activeCoverState.hasMore;
  const loadMoreCoversSeqRef = useRef(0);
  const coverMountedRef = useRef(true);

  useEffect(() => {
    coverMountedRef.current = true;
    return () => {
      coverMountedRef.current = false;
      loadMoreCoversSeqRef.current += 1;
    };
  }, []);

  useEffect(() => {
    loadMoreCoversSeqRef.current += 1;
    setLoadingMoreCovers(false);
  }, [coverScope, debouncedCoverSearch, currentWfKey]);

  async function handleLoadMoreCovers() {
    if (loadingMoreCovers || !activeCoverHasMore) return;
    const seq = ++loadMoreCoversSeqRef.current;
    const reqScope = coverScope;
    const reqSearch = debouncedCoverSearch;
    const reqWfKey = currentWfKey;
    setLoadingMoreCovers(true);
    try {
      const page = await getNativeOutputs({
        mediaType: 'image',
        workflowKey: reqScope === 'own' ? reqWfKey : '',
        q: reqSearch,
        limit: COVER_PAGE_SIZE,
        offset: imageAssets.length,
      });
      if (!coverMountedRef.current || seq !== loadMoreCoversSeqRef.current) return;
      const nextItems = (page.items || []).filter((a) => (a.mime || '').startsWith('image/'));
      const mergeUnique = (prev: NativeOutputAsset[], incoming: NativeOutputAsset[]) => {
        const seen = new Set(prev.map((a) => a.id));
        const merged = [...prev];
        for (const item of incoming) {
          if (!seen.has(item.id)) {
            seen.add(item.id);
            merged.push(item);
          }
        }
        return merged;
      };
      if (reqSearch) {
        setSearchCovers((prev) => ({
          items: mergeUnique(prev.items, nextItems),
          total: typeof page.total === 'number' ? page.total : prev.total,
          hasMore: Boolean(page.has_more),
        }));
      } else if (reqScope === 'own') {
        setOwnCovers((prev) => ({
          items: mergeUnique(prev.items, nextItems),
          total: typeof page.total === 'number' ? page.total : prev.total,
          hasMore: Boolean(page.has_more),
        }));
      } else {
        setAllCovers((prev) => ({
          items: mergeUnique(prev.items, nextItems),
          total: typeof page.total === 'number' ? page.total : prev.total,
          hasMore: Boolean(page.has_more),
        }));
      }
    } catch {
      // Ignore transient pagination errors; user can retry.
    } finally {
      if (coverMountedRef.current && seq === loadMoreCoversSeqRef.current) {
        setLoadingMoreCovers(false);
      }
    }
  }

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
    <>
    <form className={orgStyles.formStack} onSubmit={(e) => void handleSubmit(e)}>
          {/* Cover preview + quick toggles */}
          <div className={orgStyles.coverPreviewRow}>
            {currentCoverUrl && coverAssetId ? (
              <button
                type="button"
                className={`${orgStyles.coverBox} ${orgStyles.coverZoomBtn}`}
                title="点击放大查看封面"
                aria-label={`放大查看「${previewTitle}」封面`}
                onClick={() => setCoverPreviewOpen(true)}
              >
                <img src={currentCoverUrl} alt="" onError={() => setCoverBroken(true)} />
                <span className={orgStyles.coverZoomHint} aria-hidden>
                  <ZoomIn size={11} />
                </span>
              </button>
            ) : (
              <div className={orgStyles.coverBox}>
                <div className={orgStyles.coverFallback} data-tone={tone}>{initial}</div>
              </div>
            )}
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
            <div className={orgStyles.coverScopeBar}>
              <span>从原生作品库（Drive）选择封面</span>
              {!loadingCovers && allCovers.total > 0 && (
                ownCovers.total > 0 ? (
                  <div className={orgStyles.coverScopeSegmented} role="tablist" aria-label="封面图片来源">
                    <button
                      type="button"
                      role="tab"
                      aria-selected={coverScope === 'own'}
                      data-active={coverScope === 'own'}
                      onClick={() => {
                        scopeTouchedRef.current = true;
                        setCoverScope('own');
                      }}
                    >
                      本工作流 <span className={orgStyles.coverScopeCount}>{ownCovers.total}</span>
                    </button>
                    <button
                      type="button"
                      role="tab"
                      aria-selected={coverScope === 'all'}
                      data-active={coverScope === 'all'}
                      onClick={() => {
                        scopeTouchedRef.current = true;
                        setCoverScope('all');
                      }}
                    >
                      全部 <span className={orgStyles.coverScopeCount}>{allCovers.total}</span>
                    </button>
                  </div>
                ) : (
                  <span className="muted small">共 {allCovers.total} 张图片</span>
                )
              )}
            </div>
            {loadingCovers ? (
              <p className="muted small">正在读取 Google Drive 原生作品…</p>
            ) : allCovers.total > 0 ? (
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
                {searchingCovers ? (
                  <p className="muted small">筛选中…</p>
                ) : imageAssets.length > 0 ? (
                  <div className={orgStyles.coverPickerScroll}>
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
                            aria-pressed={selected}
                            title={asset.filename || asset.id}
                            onClick={() => setCoverAssetId(selected ? '' : encodedId)}
                          >
                            <img src={asset.thumbnail_url || asset.content_url} alt="" loading="lazy" />
                            {selected && (
                              <span className={orgStyles.coverPickCheck} aria-hidden>
                                <Check size={12} strokeWidth={2.6} />
                              </span>
                            )}
                          </button>
                        );
                      })}
                    </div>
                    {activeCoverHasMore && (
                      <div className={orgStyles.coverLoadMoreRow}>
                        <button
                          type="button"
                          className="button secondary small"
                          disabled={loadingMoreCovers}
                          onClick={() => void handleLoadMoreCovers()}
                        >
                          {loadingMoreCovers ? (
                            <><Loader2 size={13} className={styles.spin} aria-hidden />加载中…</>
                          ) : (
                            `加载更多（已显示 ${imageAssets.length} / ${activeCoverTotal}）`
                          )}
                        </button>
                      </div>
                    )}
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
            {onCancel && (
              <button type="button" className="button secondary" disabled={saving} onClick={onCancel}>
                取消
              </button>
            )}
            <button type="submit" className="button" disabled={saving}>
              {saving ? <><Loader2 size={14} className={styles.spin} aria-hidden />保存中…</> : '保存更改'}
            </button>
          </div>
        </form>
      <WorkflowCoverLightbox
        coverAssetId={coverPreviewOpen ? coverAssetId : null}
        title={previewTitle}
        onClose={() => setCoverPreviewOpen(false)}
      />
    </>
  );
}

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
        <NativeWorkflowMetadataForm
          key={workflow.id}
          workflow={workflow}
          categories={categories}
          onCancel={onClose}
          onSaved={onSaved}
        />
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
  apiWorkflow?: Record<string, unknown> | null;
  isUi: boolean;
  isApi: boolean;
  hasBoth: boolean;
  nodeCount: number;
  modelFiles: string[];
  warnings: string[];
  sourceLabel: string;
  thumbUrl?: string;
};

type InspectedImportSource = {
  extracted: ExtractedWorkflow;
  label: string;
  sourceHost?: string;
  note?: string;
  thumbUrl?: string;
};

type ImportModalStep = 'select' | 'inspect' | 'form';

const A1111_PREVIEW_NOTE =
  '检测到 A1111 / Forge 参数图（不含 ComfyUI 节点图），仅供查看与复制提示词和生成参数，无法导入为 ComfyUI 工作流。';

function buildParsedFromExtracted(
  extracted: ExtractedWorkflow,
  sourceLabel: string,
  thumbUrl?: string,
): ParsedImportSource | null {
  const wf = extracted.workflow;
  const prompt = extracted.prompt;
  const uiCandidate = wf && isUiWorkflowGraph(wf) ? wf : undefined;
  const apiCandidate = prompt && isApiPromptGraph(prompt)
    ? prompt
    : (wf && !uiCandidate && isApiPromptGraph(wf) ? wf : undefined);
  const chosen = uiCandidate || apiCandidate || wf || prompt;
  if (!chosen) return null;
  const isUi = isUiWorkflowGraph(chosen);
  const isApi = !isUi && isApiPromptGraph(chosen);
  const hasBoth = Boolean(uiCandidate && apiCandidate);
  const nodeCount = isUi && Array.isArray(chosen.nodes)
    ? chosen.nodes.length
    : Object.keys(chosen).length;
  return {
    workflow: chosen,
    apiWorkflow: hasBoth ? apiCandidate! : (isApi ? chosen : null),
    isUi,
    isApi,
    hasBoth,
    nodeCount,
    modelFiles: extracted.model_files || [],
    warnings: extracted.warnings || [],
    sourceLabel,
    thumbUrl,
  };
}

function buildInitialImportState(initialImport?: PendingNativeWorkflowImport | null): {
  inspected: InspectedImportSource | null;
  parsed: ParsedImportSource | null;
} {
  if (!initialImport) return { inspected: null, parsed: null };
  const sourceLabel = initialImport.sourceHint || '来自 PNG 原图提取';
  let extracted: ExtractedWorkflow | null = initialImport.extracted || null;
  if (!extracted) {
    try {
      const combined: Record<string, unknown> = initialImport.apiWorkflow && isUiWorkflowGraph(initialImport.workflow)
        ? { workflow: initialImport.workflow, prompt: initialImport.apiWorkflow }
        : initialImport.workflow;
      extracted = extractPlainComfyWorkflow(combined);
    } catch {
      extracted = null;
    }
  }
  if (extracted) {
    const parsed = buildParsedFromExtracted(extracted, sourceLabel, initialImport.thumbUrl);
    return {
      inspected: {
        extracted,
        label: initialImport.suggestedTitle || initialImport.filename || '已提取工作流',
        thumbUrl: initialImport.thumbUrl,
      },
      parsed,
    };
  }
  const isUi = isUiWorkflowGraph(initialImport.workflow);
  const isApi = !isUi && isApiPromptGraph(initialImport.workflow);
  const hasBoth = Boolean(isUi && initialImport.apiWorkflow && isApiPromptGraph(initialImport.apiWorkflow));
  const nodeCount = isUi && Array.isArray(initialImport.workflow.nodes)
    ? initialImport.workflow.nodes.length
    : Object.keys(initialImport.workflow).length;
  return {
    inspected: null,
    parsed: {
      workflow: initialImport.workflow,
      apiWorkflow: hasBoth ? initialImport.apiWorkflow : (isApi ? initialImport.workflow : null),
      isUi,
      isApi,
      hasBoth,
      nodeCount,
      modelFiles: [],
      warnings: isApi ? ['检测到纯 API Prompt 格式：可直接作为「纯 API」工作流导入，或转为画布并保留 API 绑定。'] : [],
      sourceLabel,
      thumbUrl: initialImport.thumbUrl,
    },
  };
}

export function NativeWorkflowImportModal({
  categories,
  onlineAvailable,
  offlineWritable,
  lockReason,
  initialImport,
  onInspectModels,
  onClose,
  onImported,
}: {
  categories: string[];
  onlineAvailable: boolean;
  offlineWritable: boolean;
  lockReason?: string | null;
  initialImport?: PendingNativeWorkflowImport | null;
  onInspectModels?: (handoff: PendingWorkflowDependencyInspect) => void;
  onClose: () => void;
  onImported: (res: NativeWorkflowImportResponse) => void;
}) {
  useBodyScrollLock(true);

  const initialState = useMemo(() => buildInitialImportState(initialImport), [initialImport]);
  const [step, setStep] = useState<ImportModalStep>(() => (initialState.parsed ? 'form' : 'select'));
  const [inspected, setInspected] = useState<InspectedImportSource | null>(() => initialState.inspected);
  const [parsed, setParsed] = useState<ParsedImportSource | null>(() => initialState.parsed);
  const [parsing, setParsing] = useState(false);
  const [parseError, setParseError] = useState('');
  const parseSeqRef = useRef(0);

  const [pathInput, setPathInput] = useState(() =>
    initialImport ? normalizeImportFilename(initialImport.filename) : '',
  );
  const [target, setTarget] = useState<NativeWorkflowImportTarget>(() =>
    initialImport?.isApiOnly ? 'warmup' : 'comfy',
  );
  const [overwrite, setOverwrite] = useState(false);
  const [convertApiToCanvas, setConvertApiToCanvas] = useState(true);
  const [bindApi, setBindApi] = useState(true);
  const [displayName, setDisplayName] = useState(initialImport?.suggestedTitle || '');
  const [category, setCategory] = useState('');
  const [description, setDescription] = useState('');
  const [submitting, setSubmitting] = useState(false);
  const [submitError, setSubmitError] = useState('');
  const importThumbUrlRef = useRef<string | undefined>(undefined);

  const activeThumbUrl = inspected?.thumbUrl || parsed?.thumbUrl;
  useEffect(() => {
    const prev = importThumbUrlRef.current;
    const next = activeThumbUrl;
    if (prev && prev !== next && prev.startsWith('blob:')) {
      URL.revokeObjectURL(prev);
    }
    importThumbUrlRef.current = next;
  }, [activeThumbUrl]);

  useEffect(() => {
    return () => {
      const cur = importThumbUrlRef.current;
      if (cur && cur.startsWith('blob:')) {
        URL.revokeObjectURL(cur);
      }
      importThumbUrlRef.current = undefined;
    };
  }, []);

  useEffect(() => {
    if (!initialImport) return;
    setInspected(initialState.inspected);
    setParsed(initialState.parsed);
    setStep(initialState.parsed ? 'form' : 'select');
    setTarget(initialImport.isApiOnly ? 'warmup' : 'comfy');
    setBindApi(true);
    setPathInput(normalizeImportFilename(initialImport.filename));
    if (initialImport.suggestedTitle) setDisplayName(initialImport.suggestedTitle);
  }, [initialImport, initialState]);

  useEffect(() => {
    if (step === 'inspect') return;
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === 'Escape' && !submitting) {
        onClose();
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [step, submitting, onClose]);

  function resetToSelect() {
    parseSeqRef.current += 1;
    setParsing(false);
    setInspected(null);
    setParsed(null);
    setParseError('');
    setSubmitError('');
    setStep('select');
  }

  function enterInspection(
    extracted: ExtractedWorkflow,
    meta: {
      label: string;
      filename: string;
      sourceLabel: string;
      sourceHost?: string;
      note?: string;
      thumbUrl?: string;
    },
  ) {
    const nextParsed = buildParsedFromExtracted(extracted, meta.sourceLabel, meta.thumbUrl);
    if (!nextParsed && !extracted.parameters?.trim()) {
      throw new Error('未检测到有效的 ComfyUI 工作流或参数元数据');
    }
    setInspected({
      extracted,
      label: meta.label,
      sourceHost: meta.sourceHost,
      note: meta.note,
      thumbUrl: meta.thumbUrl,
    });
    setParsed(nextParsed);
    if (nextParsed) {
      if (nextParsed.isApi && !nextParsed.hasBoth) {
        setTarget('warmup');
      } else {
        setTarget('comfy');
      }
      setBindApi(true);
      const normalized = normalizeImportFilename(meta.filename);
      if (normalized) setPathInput(normalized);
    }
    setParseError('');
    setSubmitError('');
    setStep('inspect');
  }

  async function handleSelectFile(file: File, meta?: { source?: FileDropSource }) {
    const token = ++parseSeqRef.current;
    setParsing(true);
    setParseError('');
    setSubmitError('');
    let createdBlobUrl: string | undefined;
    try {
      if (isPngFile(file) || isImageFile(file)) {
        if (file.size > MAX_IMAGE) throw new Error('PNG 图片超过 32 MiB 限制');
        const buf = await file.arrayBuffer();
        const extracted = await extractPng(new Uint8Array(buf), { allowParametersOnly: true });
        if (token !== parseSeqRef.current) return;
        const label =
          meta?.source === 'paste' && isGenericClipboardFilename(file.name)
            ? '剪贴板 PNG 图片'
            : (file.name || 'PNG 图片');
        createdBlobUrl = URL.createObjectURL(file);
        enterInspection(extracted, {
          label,
          filename: file.name || 'pasted-workflow.png',
          sourceLabel: `PNG 原图 · ${label}`,
          thumbUrl: createdBlobUrl,
        });
        createdBlobUrl = undefined;
      } else {
        const text = await file.text();
        let value: unknown;
        let sanitizedNonFinite = false;
        try {
          const res = parseWorkflowJson(text);
          value = res.value;
          sanitizedNonFinite = res.sanitizedNonFinite;
        } catch {
          throw new Error('JSON 格式错误，请检查文件内容');
        }
        if (token !== parseSeqRef.current) return;
        if (!value || typeof value !== 'object' || Array.isArray(value)) {
          throw new Error('JSON 根节点必须是对象');
        }
        const extracted = extractPlainComfyWorkflow(value as Record<string, unknown>, {
          fileSize: file.size,
          warnings: sanitizedNonFinite ? ['已自动清理非标准数值（NaN/Infinity）'] : [],
        });
        const jsonLabel =
          meta?.source === 'paste' && isGenericClipboardFilename(file.name)
            ? '剪贴板工作流 JSON'
            : (file.name || '工作流 JSON');
        enterInspection(extracted, {
          label: jsonLabel,
          filename: file.name || 'pasted-workflow.json',
          sourceLabel: `JSON 文件 · ${jsonLabel}`,
        });
      }
    } catch (cause) {
      if (createdBlobUrl) URL.revokeObjectURL(createdBlobUrl);
      if (token === parseSeqRef.current) {
        const clipboardError = formatClipboardWorkflowImageError(cause, meta?.source);
        setParseError(clipboardError || apiMessage(cause));
      }
    } finally {
      if (token === parseSeqRef.current) setParsing(false);
    }
  }

  async function handleSubmitUrl(url: string): Promise<boolean> {
    const checked = validateWorkflowUrlInput(url);
    if (!checked.ok) {
      setParseError(checked.error);
      return false;
    }
    const token = ++parseSeqRef.current;
    setParsing(true);
    setParseError('');
    setSubmitError('');
    try {
      const res = await fetchNativeWorkflowUrl(checked.url, { allowPreview: true });
      if (token !== parseSeqRef.current) return false;
      let extracted: ExtractedWorkflow;
      if (res.kind === 'png' && res.extraction) {
        const mergedWarnings = [...(res.extraction.warnings || [])];
        for (const w of res.warnings || []) {
          if (w && !mergedWarnings.includes(w)) mergedWarnings.push(w);
        }
        extracted = {
          ...res.extraction,
          warnings: mergedWarnings,
        };
      } else {
        const payload: Record<string, unknown> | null =
          res.ui_graph && res.api_graph
            ? { workflow: res.ui_graph, prompt: res.api_graph }
            : (res.ui_graph || res.api_graph || res.workflow || null);
        if (!payload) {
          throw new Error('该链接中未找到 ComfyUI 工作流节点数据（可能是普通图片或无效 JSON）');
        }
        extracted = extractPlainComfyWorkflow(payload, {
          fileSize: typeof res.file_size === 'number' ? res.file_size : undefined,
          warnings: res.warnings || [],
        });
      }
      const label = res.source_name || res.source_host || (res.kind === 'png' ? '远程 PNG 图片' : '远程 ComfyUI 工作流');
      enterInspection(extracted, {
        label,
        filename: res.source_name || 'imported-workflow.json',
        sourceLabel: `URL 拉取 · ${res.source_host || 'HTTPS'}`,
        sourceHost: res.source_host || undefined,
        note: res.note || undefined,
        thumbUrl: res.preview_data_url || undefined,
      });
      return true;
    } catch (cause) {
      if (token === parseSeqRef.current) {
        setParseError(apiMessage(cause));
      }
      return false;
    } finally {
      if (token === parseSeqRef.current) setParsing(false);
    }
  }

  async function handleSubmitPaste(text: string): Promise<boolean> {
    const token = ++parseSeqRef.current;
    setParsing(true);
    setParseError('');
    setSubmitError('');
    try {
      let value: unknown;
      let sanitizedNonFinite = false;
      try {
        const res = parseWorkflowJson(text);
        value = res.value;
        sanitizedNonFinite = res.sanitizedNonFinite;
      } catch {
        setParseError('JSON 格式错误，请检查粘贴内容');
        return false;
      }
      if (token !== parseSeqRef.current) return false;
      if (!value || typeof value !== 'object' || Array.isArray(value)) {
        throw new Error('粘贴的内容不是有效的 JSON 对象');
      }
      const extracted = extractPlainComfyWorkflow(value as Record<string, unknown>, {
        fileSize: new TextEncoder().encode(text).length,
        warnings: sanitizedNonFinite ? ['已自动清理非标准数值（NaN/Infinity）'] : [],
      });
      enterInspection(extracted, {
        label: '粘贴的工作流 JSON',
        filename: 'pasted-workflow.json',
        sourceLabel: '剪贴板 JSON',
      });
      return true;
    } catch (cause) {
      if (token === parseSeqRef.current) {
        setParseError(apiMessage(cause));
      }
      return false;
    } finally {
      if (token === parseSeqRef.current) setParsing(false);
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
        ...(target === 'comfy' && parsed.hasBoth && parsed.apiWorkflow && bindApi
          ? { api_workflow: parsed.apiWorkflow, bind_api: true }
          : target === 'comfy' && parsed.isApi && convertApiToCanvas && bindApi
            ? { bind_api: true }
            : {}),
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

  if (step === 'inspect' && inspected) {
    return (
      <WorkflowInspectModal
        open
        label={inspected.label}
        extracted={inspected.extracted}
        sourceHost={inspected.sourceHost}
        note={inspected.note}
        thumbUrl={inspected.thumbUrl}
        canImportDraft={Boolean(parsed)}
        importLabel="导入至原生工作流"
        draftUnavailableReason={parsed ? undefined : A1111_PREVIEW_NOTE}
        onClose={onClose}
        onReset={resetToSelect}
        onImportDraft={parsed ? () => setStep('form') : undefined}
        onInspectModels={onInspectModels}
      />
    );
  }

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
              description="支持拖拽/选择 ComfyUI 工作流 .json、含元数据的 .png 原图、粘贴 JSON 文本或输入 GitHub / HuggingFace / Civitai 链接；解析后将先进入工作流验货台预览模型、参数与节点图"
              busy={parsing}
              busyLabel="正在解析工作流…"
              onSelectFile={handleSelectFile}
              onSubmitUrl={handleSubmitUrl}
              onSubmitPaste={handleSubmitPaste}
              onClearError={() => setParseError('')}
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
                    <span className={orgStyles.miniBadge} data-tone={parsed.hasBoth ? 'active' : undefined}>
                      {parsed.hasBoth ? '画布 + API 完整包' : parsed.isUi ? '画布 UI 图' : parsed.isApi ? '纯 API Prompt' : 'JSON 图'}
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
                <div style={{ display: 'flex', alignItems: 'center', gap: 6, flexShrink: 0 }}>
                  {inspected && (
                    <button
                      type="button"
                      className="button secondary small"
                      onClick={() => setStep('inspect')}
                    >
                      <Search size={13} aria-hidden />
                      返回验货台
                    </button>
                  )}
                  <button
                    type="button"
                    className="button ghost small"
                    onClick={resetToSelect}
                  >
                    重选来源
                  </button>
                </div>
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
                  <span>导入形态</span>
                  <select
                    value={target}
                    onChange={(e) => setTarget(e.target.value as NativeWorkflowImportTarget)}
                  >
                    <option value="comfy">画布工作流（ComfyUI 画布目录）</option>
                    <option value="warmup">独立「纯 API」工作流（供创作页使用）</option>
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
                {target === 'comfy' && parsed.hasBoth && (
                  <label style={{ display: 'inline-flex', alignItems: 'center', gap: 6, fontSize: '0.82rem', cursor: 'pointer' }}>
                    <input
                      type="checkbox"
                      checked={bindApi}
                      onChange={(e) => setBindApi(e.target.checked)}
                    />
                    同时绑定内嵌 API 工作流（导入后即可直接创作，Drive 备份 + 本地缓存）
                  </label>
                )}
                {target === 'comfy' && parsed.isApi && !parsed.hasBoth && (
                  <>
                    <label style={{ display: 'inline-flex', alignItems: 'center', gap: 6, fontSize: '0.82rem', cursor: 'pointer' }}>
                      <input
                        type="checkbox"
                        checked={convertApiToCanvas}
                        onChange={(e) => setConvertApiToCanvas(e.target.checked)}
                      />
                      自动转为 ComfyUI 可视化画布
                    </label>
                    {convertApiToCanvas && (
                      <label style={{ display: 'inline-flex', alignItems: 'center', gap: 6, fontSize: '0.82rem', cursor: 'pointer' }}>
                        <input
                          type="checkbox"
                          checked={bindApi}
                          onChange={(e) => setBindApi(e.target.checked)}
                        />
                        保留原 API 作为绑定执行体
                      </label>
                    )}
                  </>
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
    return workflows
      .filter((wf) => !(wf.source === 'warmup' && wf.bound_to_canvas_path))
      .filter((wf) => {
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

/* ────────────────────── 5. Bind / Manage API Workflow Modal ────────────────────── */

export function NativeWorkflowApiBindModal({
  workflow,
  standaloneWarmups,
  onlineAvailable,
  offlineWritable,
  lockReason,
  onClose,
  onChanged,
}: {
  workflow: WorkspaceWorkflowItem;
  standaloneWarmups: WorkspaceWorkflowItem[];
  onlineAvailable: boolean;
  offlineWritable: boolean;
  lockReason?: string | null;
  onClose: () => void;
  onChanged: (message: string) => void;
}) {
  useBodyScrollLock(true);
  const title = nativeWorkflowTitle(workflow);

  return (
    <div className={styles.dialogBackdrop} role="presentation" onClick={onClose}>
      <section
        className={orgStyles.pickerDialog}
        style={{ maxWidth: 660 }}
        role="dialog"
        aria-modal="true"
        aria-label="绑定与管理 API 工作流"
        onClick={(e) => e.stopPropagation()}
      >
        <div className={orgStyles.pickerHead}>
          <div className={orgStyles.pickerHeadTitle}>
            <Link2 size={17} aria-hidden />
            <h2>绑定 API 工作流</h2>
            <span className="muted small" style={{ fontFamily: 'ui-monospace, monospace' }}>{title}</span>
          </div>
          <button type="button" className="iconButton" aria-label="关闭" onClick={onClose}>
            <X size={16} aria-hidden />
          </button>
        </div>

        <div className={orgStyles.pickerBody}>
          <NativeWorkflowApiBindPanel
            workflow={workflow}
            standaloneWarmups={standaloneWarmups}
            onlineAvailable={onlineAvailable}
            offlineWritable={offlineWritable}
            lockReason={lockReason}
            onChanged={onChanged}
            onCancel={onClose}
          />
        </div>
      </section>
    </div>
  );
}

/* ────────────────────── 6. Bind Extracted API from Gallery to Existing Canvas Workflow ────────────────────── */

export function BindNativeOutputToWorkflowModal({
  asset,
  apiGraph,
  label,
  workflows,
  onClose,
  onBound,
}: {
  asset?: NativeOutputAsset | null;
  apiGraph: Record<string, unknown>;
  label: string;
  workflows: WorkspaceWorkflowItem[];
  onClose: () => void;
  onBound: (message: string) => void;
}) {
  useBodyScrollLock(true);

  const [query, setQuery] = useState('');
  const [setCoverIfEmpty, setSetCoverIfEmpty] = useState(Boolean(asset));
  const [savingKey, setSavingKey] = useState('');
  const [error, setError] = useState('');
  const [brokenIds, setBrokenIds] = useState<Set<string>>(() => new Set());

  const nodeCount = useMemo(() => Object.keys(apiGraph).length, [apiGraph]);
  const attributedKey = asset?.workflow_key || '';

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    const list = workflows
      .filter((wf) => wf.source === 'comfy')
      .filter((wf) => {
        if (!q) return true;
        const hay = `${nativeWorkflowTitle(wf)} ${wf.path} ${wf.category || ''}`.toLowerCase();
        return hay.includes(q);
      });
    return [...list].sort((a, b) => {
      const aMatch = attributedKey && nativeWorkflowPrefKey(a) === attributedKey ? 1 : 0;
      const bMatch = attributedKey && nativeWorkflowPrefKey(b) === attributedKey ? 1 : 0;
      if (aMatch !== bMatch) return bMatch - aMatch;
      const aUnbound = !a.bound_api_exists ? 1 : 0;
      const bUnbound = !b.bound_api_exists ? 1 : 0;
      if (aUnbound !== bUnbound) return bUnbound - aUnbound;
      const favDiff = (b.favorite ? 1 : 0) - (a.favorite ? 1 : 0);
      if (favDiff !== 0) return favDiff;
      return nativeWorkflowTitle(a).localeCompare(nativeWorkflowTitle(b), undefined, { numeric: true, sensitivity: 'base' });
    });
  }, [workflows, query, attributedKey]);

  async function bindToWorkflow(wf: WorkspaceWorkflowItem) {
    const key = nativeWorkflowPrefKey(wf);
    setSavingKey(key);
    setError('');
    try {
      const shouldSetCover = Boolean(asset && setCoverIfEmpty && !wf.cover_asset_id);
      const res = await bindNativeWorkflowApi({
        canvas_path: wf.path,
        api_workflow: apiGraph,
        cover_asset_id: shouldSetCover && asset ? nativeCoverAssetId(asset.id) : undefined,
        set_cover_if_empty: shouldSetCover,
      });
      clearCachedWorkspaceOverview();
      const coverNote = res.cover_assigned ? '，并已将该图设为封面' : '';
      onBound(`已将 API 工作流绑定到「${nativeWorkflowTitle(wf)}」（${res.bound_api_path}）${coverNote}`);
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
        style={{ maxWidth: 600 }}
        role="dialog"
        aria-modal="true"
        aria-label="绑定 API 至已有原生工作流"
        onClick={(e) => e.stopPropagation()}
      >
        <div className={orgStyles.pickerHead}>
          <div className={orgStyles.pickerHeadTitle}>
            <Link2 size={16} aria-hidden />
            <h2>绑定 API 至已有工作流</h2>
          </div>
          <button type="button" className="iconButton" aria-label="关闭" onClick={onClose}>
            <X size={16} aria-hidden />
          </button>
        </div>

        <div className={orgStyles.coverPreviewRow}>
          {asset ? (
            <div className={orgStyles.coverBox}>
              <img src={asset.thumbnail_url || asset.content_url} alt="" />
            </div>
          ) : null}
          <div style={{ minWidth: 0, display: 'grid', gap: 4 }}>
            <strong style={{ fontSize: '0.86rem', display: 'block', overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
              {asset?.filename || label}
            </strong>
            <div className={orgStyles.wfMetaLine}>
              <span className={orgStyles.miniBadge} data-tone="active">API Prompt · {nodeCount} 节点</span>
              {asset?.workflow_title && (
                <span className={orgStyles.miniBadge}>来源：{asset.workflow_title}</span>
              )}
            </div>
            <span className="muted small">点击下方任意画布工作流即可将其绑定为该工作流的可执行 API。</span>
          </div>
        </div>

        {asset && (
          <label className={orgStyles.coverCheckboxRow}>
            <input
              type="checkbox"
              checked={setCoverIfEmpty}
              onChange={(e) => setSetCoverIfEmpty(e.target.checked)}
            />
            若目标工作流暂无封面，同时将此图设为封面
          </label>
        )}

        <div className={orgStyles.searchWrap} style={{ flex: 'none' }}>
          <Search size={14} className={orgStyles.searchIcon} aria-hidden />
          <input
            type="text"
            className={orgStyles.searchInput}
            placeholder="搜索画布工作流名称、路径或分类…"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
          />
          {query && (
            <button type="button" className={orgStyles.searchClear} aria-label="清空" onClick={() => setQuery('')}>
              <X size={13} aria-hidden />
            </button>
          )}
        </div>

        {error && <p className="status error" role="alert" style={{ margin: 0 }}>{error}</p>}

        <div className={orgStyles.listStack} style={{ maxHeight: 320, overflowY: 'auto' }}>
          {filtered.length === 0 ? (
            <p className="muted small">没有找到可绑定的画布工作流。</p>
          ) : (
            filtered.map((wf) => {
              const key = nativeWorkflowPrefKey(wf);
              const title = nativeWorkflowTitle(wf);
              const isAttributedSource = Boolean(attributedKey && key === attributedKey);
              const coverUrl = wf.cover_asset_id && !brokenIds.has(wf.cover_asset_id)
                ? nativeWorkflowCoverUrl(wf.cover_asset_id, true)
                : null;
              return (
                <button
                  key={`${wf.source}:${wf.path}`}
                  type="button"
                  className={orgStyles.wfTile}
                  style={{ textAlign: 'left', cursor: 'pointer' }}
                  data-on={isAttributedSource}
                  disabled={Boolean(savingKey)}
                  onClick={() => void bindToWorkflow(wf)}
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
                      <div className={orgStyles.wfTitleRow}>
                        <span className={orgStyles.wfTitle}>{title}</span>
                      </div>
                      <span className={orgStyles.wfKeyLine}>{wf.path}</span>
                      <div className={orgStyles.wfMetaLine}>
                        {isAttributedSource && (
                          <span className={orgStyles.miniBadge} data-tone="active">
                            <Sparkles size={10} aria-hidden />来源工作流 · 推荐
                          </span>
                        )}
                        {wf.bound_api_exists ? (
                          <span className={orgStyles.miniBadge}>已有 API · 点击覆盖</span>
                        ) : (
                          <span className={orgStyles.miniBadge}>仅画布</span>
                        )}
                        {wf.bound_api_stale && (
                          <span
                            className={orgStyles.miniBadge}
                            style={{ borderColor: 'var(--warn, #d97706)', color: 'var(--warn, #d97706)' }}
                          >
                            <AlertTriangle size={10} aria-hidden />API 可能过期
                          </span>
                        )}
                      </div>
                    </div>
                    {savingKey === key ? (
                      <Loader2 size={14} className={styles.spin} aria-hidden />
                    ) : (
                      <span className={orgStyles.miniBadge} data-tone={isAttributedSource ? 'active' : undefined}>
                        绑定
                      </span>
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
