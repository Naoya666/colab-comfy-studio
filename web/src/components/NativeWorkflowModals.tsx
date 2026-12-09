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
  RefreshCw,
  Search,
  Sparkles,
  Star,
  Trash2,
  Unlink,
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
  bindNativeWorkflowApi,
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
  unbindNativeWorkflowApi,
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

  async function handleLoadMoreCovers() {
    if (loadingMoreCovers || !activeCoverHasMore) return;
    setLoadingMoreCovers(true);
    try {
      const page = await getNativeOutputs({
        mediaType: 'image',
        workflowKey: coverScope === 'own' ? currentWfKey : '',
        q: debouncedCoverSearch,
        limit: COVER_PAGE_SIZE,
        offset: imageAssets.length,
      });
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
      if (debouncedCoverSearch) {
        setSearchCovers((prev) => ({
          items: mergeUnique(prev.items, nextItems),
          total: typeof page.total === 'number' ? page.total : prev.total,
          hasMore: Boolean(page.has_more),
        }));
      } else if (coverScope === 'own') {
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
      setLoadingMoreCovers(false);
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
      apiWorkflow: null,
      isUi,
      isApi,
      hasBoth: false,
      nodeCount,
      modelFiles: [],
      warnings: isApi ? ['检测到纯 API Prompt 格式：可直接作为「纯 API」工作流导入，或转为画布并保留 API 绑定。'] : [],
      sourceLabel: initialImport.sourceHint || '来自 PNG 原图提取',
      thumbUrl: initialImport.thumbUrl,
    };
  });
  const [parsing, setParsing] = useState(false);
  const [parseError, setParseError] = useState('');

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
    const uiCandidate = wf && isUiWorkflowGraph(wf) ? wf : undefined;
    const apiCandidate = prompt && isApiPromptGraph(prompt)
      ? prompt
      : (wf && !uiCandidate && isApiPromptGraph(wf) ? wf : undefined);
    const chosen = uiCandidate || apiCandidate || wf || prompt;
    if (!chosen) {
      throw new Error('未检测到有效的 ComfyUI 工作流或 API Prompt 数据');
    }
    const isUi = isUiWorkflowGraph(chosen);
    const isApi = !isUi && isApiPromptGraph(chosen);
    const hasBoth = Boolean(uiCandidate && apiCandidate);
    const nodeCount = isUi && Array.isArray(chosen.nodes)
      ? chosen.nodes.length
      : Object.keys(chosen).length;
    setParsed({
      workflow: chosen,
      apiWorkflow: hasBoth ? apiCandidate! : (isApi ? chosen : null),
      isUi,
      isApi,
      hasBoth,
      nodeCount,
      modelFiles: meta.modelFiles || [],
      warnings: meta.warnings || [],
      sourceLabel: meta.sourceLabel,
      thumbUrl: meta.thumbUrl,
    });
    if (isApi && !hasBoth) {
      setTarget('warmup');
    } else {
      setTarget('comfy');
    }
    setBindApi(true);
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

  const [tab, setTab] = useState<'upload' | 'existing'>('upload');
  const [parsing, setParsing] = useState(false);
  const [parsedApi, setParsedApi] = useState<{
    graph: Record<string, unknown>;
    nodeCount: number;
    sourceLabel: string;
  } | null>(null);
  const [selectedWarmupPath, setSelectedWarmupPath] = useState('');
  const [deleteWarmupOnUnbind, setDeleteWarmupOnUnbind] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');

  const title = nativeWorkflowTitle(workflow);
  const canWriteDriveOrOnline = onlineAvailable || offlineWritable;

  function applyApiPayload(
    wf: Record<string, unknown> | undefined,
    prompt: Record<string, unknown> | undefined,
    sourceLabel: string,
  ) {
    const candidate = (prompt && isApiPromptGraph(prompt) ? prompt : undefined)
      || (wf && !isUiWorkflowGraph(wf) && isApiPromptGraph(wf) ? wf : undefined);
    if (!candidate) {
      throw new Error('未检测到有效的 ComfyUI API Prompt 数据（请导入 Save (API Format) JSON 或 ComfyUI 出图 PNG）');
    }
    setParsedApi({
      graph: candidate,
      nodeCount: Object.keys(candidate).length,
      sourceLabel,
    });
    setError('');
  }

  async function handleSelectFile(file: File) {
    setParsing(true);
    setError('');
    try {
      const lower = file.name.toLowerCase();
      if (lower.endsWith('.png') || file.type === 'image/png') {
        if (file.size > MAX_IMAGE) throw new Error('PNG 图片超过 32 MiB 限制');
        const buf = await file.arrayBuffer();
        const extracted = await extractPng(new Uint8Array(buf));
        applyApiPayload(extracted.workflow, extracted.prompt, `PNG 原图 · ${file.name}`);
      } else {
        const text = await file.text();
        const { value } = parseWorkflowJson(text);
        if (!value || typeof value !== 'object' || Array.isArray(value)) {
          throw new Error('JSON 根节点必须是对象');
        }
        const extracted = extractPlainComfyWorkflow(value as Record<string, unknown>, { fileSize: file.size });
        applyApiPayload(extracted.workflow, extracted.prompt, `JSON 文件 · ${file.name}`);
      }
    } catch (cause) {
      setError(apiMessage(cause));
    } finally {
      setParsing(false);
    }
  }

  async function handleSubmitUrl(url: string): Promise<boolean> {
    setParsing(true);
    setError('');
    try {
      const res = await fetchNativeWorkflowUrl(url.trim());
      applyApiPayload(res.ui_graph || res.workflow, res.api_graph || undefined, `URL · ${res.source_host || 'HTTPS'}`);
      return true;
    } catch (cause) {
      setError(apiMessage(cause));
      return false;
    } finally {
      setParsing(false);
    }
  }

  async function handleSubmitPaste(text: string): Promise<boolean> {
    setParsing(true);
    setError('');
    try {
      const { value } = parseWorkflowJson(text);
      if (!value || typeof value !== 'object' || Array.isArray(value)) {
        throw new Error('粘贴的内容不是有效的 JSON 对象');
      }
      const extracted = extractPlainComfyWorkflow(value as Record<string, unknown>);
      applyApiPayload(extracted.workflow, extracted.prompt, '剪贴板 API JSON');
      return true;
    } catch (cause) {
      setError(apiMessage(cause));
      return false;
    } finally {
      setParsing(false);
    }
  }

  async function handleBindUploaded() {
    if (!parsedApi || busy) return;
    setBusy(true);
    setError('');
    try {
      const res = await bindNativeWorkflowApi({
        canvas_path: workflow.path,
        api_workflow: parsedApi.graph,
      });
      onChanged(`已为「${title}」绑定 API 工作流（${res.bound_api_path}，已备份至 Drive 并本地缓存）`);
    } catch (cause) {
      setError(apiMessage(cause));
    } finally {
      setBusy(false);
    }
  }

  async function handleBindExisting() {
    if (!selectedWarmupPath || busy) return;
    setBusy(true);
    setError('');
    try {
      const res = await bindNativeWorkflowApi({
        canvas_path: workflow.path,
        warmup_path: selectedWarmupPath,
      });
      onChanged(`已将「${res.bound_api_path}」绑定到「${title}」`);
    } catch (cause) {
      setError(apiMessage(cause));
    } finally {
      setBusy(false);
    }
  }

  async function handleBindCaptured() {
    if (busy) return;
    setBusy(true);
    setError('');
    try {
      const res = await bindNativeWorkflowApi({
        canvas_path: workflow.path,
        use_captured: true,
      });
      onChanged(`已同步画布最近运行生成的 API 并绑定到「${title}」（${res.bound_api_path}）`);
    } catch (cause) {
      setError(apiMessage(cause));
    } finally {
      setBusy(false);
    }
  }

  async function handleUnbind() {
    if (busy) return;
    setBusy(true);
    setError('');
    try {
      const res = await unbindNativeWorkflowApi(workflow.path, deleteWarmupOnUnbind);
      const note = res.deleted_warmup_file ? '并移除了对应 Drive 文件' : '（Drive 备份文件已保留为独立纯 API 条目）';
      onChanged(`已解除「${title}」的 API 绑定${note}`);
    } catch (cause) {
      setError(apiMessage(cause));
    } finally {
      setBusy(false);
    }
  }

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
          {/* Current binding summary */}
          {workflow.bound_api_path ? (
            <div className={orgStyles.coverPreviewRow} style={{ alignItems: 'center', justifyContent: 'space-between', flexWrap: 'wrap' }}>
              <div style={{ display: 'grid', gap: 4, minWidth: 0, flex: '1 1 240px' }}>
                <div style={{ display: 'flex', alignItems: 'center', gap: 6, flexWrap: 'wrap' }}>
                  <strong style={{ fontSize: '0.86rem' }}>当前已绑定 API</strong>
                  <span className={orgStyles.miniBadge} data-tone="active">
                    {workflow.bound_api_exists ? 'Drive 备份 + 本地缓存' : '需重新同步'}
                  </span>
                  {typeof workflow.bound_api_node_count === 'number' && (
                    <span className={orgStyles.miniBadge}>{workflow.bound_api_node_count} 节点</span>
                  )}
                  {workflow.bound_api_stale && (
                    <span
                      className={orgStyles.miniBadge}
                      style={{ borderColor: 'var(--warn, #d97706)', color: 'var(--warn, #d97706)' }}
                    >
                      <AlertTriangle size={10} aria-hidden />画布已更新，建议重新绑定
                    </span>
                  )}
                </div>
                <span className="muted small" style={{ fontFamily: 'ui-monospace, monospace' }}>
                  warmup/{workflow.bound_api_path}
                </span>
              </div>
              <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
                {offlineWritable && (
                  <label style={{ display: 'inline-flex', alignItems: 'center', gap: 4, fontSize: '0.76rem', cursor: 'pointer' }}>
                    <input
                      type="checkbox"
                      checked={deleteWarmupOnUnbind}
                      onChange={(e) => setDeleteWarmupOnUnbind(e.target.checked)}
                    />
                    同时移至回收站
                  </label>
                )}
                <button
                  type="button"
                  className="button secondary small"
                  disabled={busy}
                  onClick={() => void handleUnbind()}
                >
                  <Unlink size={13} aria-hidden />解除绑定
                </button>
              </div>
            </div>
          ) : (
            <p className="muted small" style={{ margin: 0 }}>
              为此画布工作流绑定可执行 API Prompt（Save API Format JSON 或出图 PNG）后，即可直接在「创作」页通过表单出图，或一键导出为酒馆模板。API JSON 将在 Google Drive 保存备份并在本地持久化缓存。
            </p>
          )}

          {/* Captured canvas run API quick-sync */}
          {workflow.canvas_captured_api_available && (
            <div
              className="status"
              style={{
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'space-between',
                gap: 10,
                flexWrap: 'wrap',
              }}
            >
              <div style={{ display: 'grid', gap: 2 }}>
                <strong style={{ fontSize: '0.84rem', display: 'inline-flex', alignItems: 'center', gap: 5 }}>
                  <Sparkles size={14} aria-hidden />
                  发现画布最近一次运行的 API 记录
                </strong>
                <span className="muted small">
                  在原生 ComfyUI 运行该画布时已自动捕获编译后的 API Prompt，可一键同步并绑定。
                </span>
              </div>
              <button
                type="button"
                className="button small"
                disabled={busy || !canWriteDriveOrOnline}
                title={!canWriteDriveOrOnline ? (lockReason || '当前不可写 Drive') : undefined}
                onClick={() => void handleBindCaptured()}
              >
                {busy ? <Loader2 size={13} className={styles.spin} aria-hidden /> : <RefreshCw size={13} aria-hidden />}
                一键同步绑定
              </button>
            </div>
          )}

          {/* Source tabs */}
          {standaloneWarmups.length > 0 && (
            <div className={orgStyles.viewToggle} role="tablist" style={{ alignSelf: 'flex-start' }}>
              <button type="button" role="tab" data-active={tab === 'upload'} onClick={() => setTab('upload')}>
                上传 / 粘贴 API 或 PNG
              </button>
              <button type="button" role="tab" data-active={tab === 'existing'} onClick={() => setTab('existing')}>
                绑定已有纯 API ({standaloneWarmups.length})
              </button>
            </div>
          )}

          {tab === 'upload' ? (
            !parsedApi ? (
              <WorkflowSourceDropzone
                description="拖入/选择 Save (API Format) .json、含 prompt 的出图 .png、粘贴 API JSON 或输入链接"
                busy={parsing}
                busyLabel="正在解析 API Prompt…"
                onSelectFile={handleSelectFile}
                onSubmitUrl={handleSubmitUrl}
                onSubmitPaste={handleSubmitPaste}
              />
            ) : (
              <div className={orgStyles.coverPreviewRow} style={{ justifyContent: 'space-between', alignItems: 'center' }}>
                <div style={{ display: 'grid', gap: 4 }}>
                  <strong style={{ fontSize: '0.86rem' }}>{parsedApi.sourceLabel}</strong>
                  <div style={{ display: 'flex', gap: 6 }}>
                    <span className={orgStyles.miniBadge} data-tone="active">API Prompt 有效</span>
                    <span className={orgStyles.miniBadge}>{parsedApi.nodeCount} 节点</span>
                  </div>
                </div>
                <button
                  type="button"
                  className="button ghost small"
                  disabled={busy}
                  onClick={() => setParsedApi(null)}
                >
                  重选来源
                </button>
              </div>
            )
          ) : (
            <div className={orgStyles.listStack} style={{ maxHeight: 240, overflowY: 'auto' }}>
              {standaloneWarmups.map((w) => {
                const selected = selectedWarmupPath === w.path;
                return (
                  <button
                    key={w.path}
                    type="button"
                    className={orgStyles.wfTile}
                    data-on={selected}
                    style={{ textAlign: 'left', cursor: 'pointer' }}
                    onClick={() => setSelectedWarmupPath(w.path)}
                  >
                    <div className={orgStyles.wfTileRow} style={{ alignItems: 'center' }}>
                      <div className={orgStyles.wfInfo}>
                        <span className={orgStyles.wfTitle}>{nativeWorkflowTitle(w)}</span>
                        <span className={orgStyles.wfKeyLine}>{w.path} · {w.node_count} 节点</span>
                      </div>
                      {selected && <Check size={15} aria-hidden />}
                    </div>
                  </button>
                );
              })}
            </div>
          )}

          {!canWriteDriveOrOnline && tab === 'upload' && (
            <p className="muted small" style={{ margin: 0 }}>
              {lockReason || '当前实例处于过渡状态，暂无法写入新 API 文件；请等待就绪或切换绑定已有纯 API。'}
            </p>
          )}
          {error && <p className="status error" role="alert">{error}</p>}
        </div>

        <div className="actions" style={{ justifyContent: 'flex-end', flexShrink: 0 }}>
          <button type="button" className="button secondary" disabled={busy} onClick={onClose}>
            关闭
          </button>
          {tab === 'upload' && parsedApi && (
            <button
              type="button"
              className="button"
              disabled={busy || !canWriteDriveOrOnline}
              onClick={() => void handleBindUploaded()}
            >
              {busy ? <><Loader2 size={14} className={styles.spin} aria-hidden />保存中…</> : '保存并绑定 API'}
            </button>
          )}
          {tab === 'existing' && (
            <button
              type="button"
              className="button"
              disabled={busy || !selectedWarmupPath}
              onClick={() => void handleBindExisting()}
            >
              {busy ? <><Loader2 size={14} className={styles.spin} aria-hidden />绑定中…</> : '确认绑定'}
            </button>
          )}
        </div>
      </section>
    </div>
  );
}
