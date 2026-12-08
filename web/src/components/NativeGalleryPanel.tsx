import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { Check, CheckSquare, Cloud, CloudOff, CloudUpload, Film, Folder, Globe, Image as ImageIcon, Loader2, Play, RefreshCw, Search, Sparkles, Star, Trash2, Workflow, X } from 'lucide-react';
import {
  apiMessage,
  backfillNativeOutputAttributions,
  getNativeOutputs,
  type ImgBedAssetInfo,
  type NativeOutputAsset,
  type NativeOutputOriginFilter,
  type NativeOutputsPage,
} from '../lib/gpu-api';
import {
  isStrippableImageMime,
  loadImageDownloadMode,
  saveImageDownloadMode,
  type ImageDownloadMode,
} from '../lib/download-prefs';
import { bytesLabel } from '../lib/model-library';
import { BatchZipDownloadButton } from './BatchZipDownloadButton';
import { ConfirmDialog } from './Feedback';
import { ImgBedAssetModal } from './ImgBedAssetModal';
import { ImgBedBatchModal, type ImgBedBatchAction } from './ImgBedBatchModal';
import styles from '../gpu.module.css';

type Filter = 'all' | 'image' | 'video' | 'favorite' | 'unfavorited' | 'imgbed';

const PAGE_SIZE = 48;
const EMPTY_IMGBED_OVERRIDES: Record<string, ImgBedAssetInfo | null> = {};
const MAX_CACHE_ENTRIES = 8;
const BG_SYNC_POLL_MS = 1500;
const BG_SYNC_MAX_POLLS = 12;

type CachedGalleryState = {
  page: NativeOutputsPage;
  items: NativeOutputAsset[];
};

const nativeGalleryCache = new Map<string, CachedGalleryState>();

function buildGalleryCacheKey(
  filter: Filter,
  query: string,
  subfolder: string,
  workflowFilter: string,
  originFilter: NativeOutputOriginFilter,
): string {
  return JSON.stringify([filter, query.trim(), subfolder, workflowFilter, originFilter]);
}

function writeGalleryCache(key: string, entry: CachedGalleryState): void {
  if (nativeGalleryCache.has(key)) nativeGalleryCache.delete(key);
  nativeGalleryCache.set(key, entry);
  while (nativeGalleryCache.size > MAX_CACHE_ENTRIES) {
    const oldest = nativeGalleryCache.keys().next().value;
    if (oldest === undefined) break;
    nativeGalleryCache.delete(oldest);
  }
}

function dimsLabel(item: NativeOutputAsset): string {
  if (item.width && item.height) return `${item.width} × ${item.height}`;
  return item.size ? bytesLabel(item.size) : '';
}

function originBadgeLabel(origin?: NativeOutputAsset['origin'], apiKeyName?: string | null): string {
  if (origin === 'create') return '创作页';
  if (origin === 'canvas') return '画布';
  if (origin === 'external') return apiKeyName ? `外部 API · ${apiKeyName}` : '外部 API（酒馆）';
  return '';
}

export function NativeGalleryPanel({
  inspectedId,
  refreshToken,
  workflowFilter: controlledWorkflowFilter,
  onWorkflowFilterChange,
  favoriteOverrides,
  imgbedOverrides = EMPTY_IMGBED_OVERRIDES,
  deletedIds,
  onOpen,
  onFavorite,
  onAssetsUpdated,
  onToast,
  onBatchDelete,
  onBatchDownload,
}: {
  inspectedId?: string;
  refreshToken?: number;
  workflowFilter?: string;
  onWorkflowFilterChange?: (next: string) => void;
  favoriteOverrides: Record<string, boolean>;
  imgbedOverrides?: Record<string, ImgBedAssetInfo | null>;
  deletedIds: Set<string>;
  onOpen: (asset: NativeOutputAsset, ordered: NativeOutputAsset[]) => void;
  onFavorite: (asset: NativeOutputAsset) => void;
  onAssetsUpdated?: (updated: NativeOutputAsset[]) => void;
  onToast?: (message: string, tone?: 'info' | 'success' | 'error') => void;
  onBatchDelete?: (ids: string[]) => Promise<{ removedIds: string[]; error?: string }>;
  onBatchDownload?: (ids: string[], mode: ImageDownloadMode) => Promise<{ error?: string }>;
}) {
  const [filter, setFilter] = useState<Filter>('all');
  const [query, setQuery] = useState('');
  const [subfolder, setSubfolder] = useState('');
  const [localWorkflowFilter, setLocalWorkflowFilter] = useState('');
  const workflowFilter = controlledWorkflowFilter !== undefined ? controlledWorkflowFilter : localWorkflowFilter;
  const setWorkflowFilter = (next: string) => {
    if (onWorkflowFilterChange) onWorkflowFilterChange(next);
    else setLocalWorkflowFilter(next);
  };
  const [originFilter, setOriginFilter] = useState<NativeOutputOriginFilter>('all');
  const cacheKey = useMemo(
    () => buildGalleryCacheKey(filter, query, subfolder, workflowFilter, originFilter),
    [filter, query, subfolder, workflowFilter, originFilter],
  );
  const initialCached = nativeGalleryCache.get(cacheKey) || null;
  const [page, setPage] = useState<NativeOutputsPage | null>(() => initialCached?.page ?? null);
  const [items, setItems] = useState<NativeOutputAsset[]>(() => initialCached?.items ?? []);
  const [loading, setLoading] = useState(false);
  const [backgroundSyncing, setBackgroundSyncing] = useState(() => Boolean(initialCached?.page?.syncing));
  const [loadingMore, setLoadingMore] = useState(false);
  const [error, setError] = useState('');
  const [brokenThumbs, setBrokenThumbs] = useState<Set<string>>(() => new Set());
  const [batchMode, setBatchMode] = useState(false);
  const [checkedIds, setCheckedIds] = useState<Set<string>>(() => new Set());
  const [confirmBatchDelete, setConfirmBatchDelete] = useState<{ ids: string[]; title: string; description: string; error?: string } | null>(null);
  const [deletingBatch, setDeletingBatch] = useState(false);
  const [downloadingBatch, setDownloadingBatch] = useState(false);
  const [downloadMode, setDownloadMode] = useState<ImageDownloadMode>(() => loadImageDownloadMode());
  const [quickImgBedAssetId, setQuickImgBedAssetId] = useState<string | null>(null);
  const [imgbedBatchAction, setImgbedBatchAction] = useState<ImgBedBatchAction | null>(null);
  const [backfillingAttribution, setBackfillingAttribution] = useState(false);
  const seqRef = useRef(0);
  const itemsCountRef = useRef(items.length);
  const syncPollTimerRef = useRef<number | null>(null);
  const syncPollCountRef = useRef(0);

  itemsCountRef.current = items.length;

  const clearSyncPoll = useCallback(() => {
    if (syncPollTimerRef.current !== null) {
      window.clearTimeout(syncPollTimerRef.current);
      syncPollTimerRef.current = null;
    }
  }, []);

  const load = useCallback(async (opts: { refresh?: boolean; append?: boolean; offset?: number; silent?: boolean } = {}) => {
    const seq = ++seqRef.current;
    const append = Boolean(opts.append);
    const silent = Boolean(opts.silent);
    if (!silent) {
      clearSyncPoll();
      syncPollCountRef.current = 0;
    }
    if (append) setLoadingMore(true);
    else if (!silent) setLoading(true);
    if (!silent) setError('');
    try {
      const mediaType = filter === 'image' ? 'image' : filter === 'video' ? 'video' : 'all';
      const favorite = filter === 'favorite' ? 'only' : filter === 'unfavorited' ? 'unfavorited' : 'all';
      const imgbed = filter === 'imgbed' ? 'only' : 'all';
      const effectiveLimit = silent && !append ? Math.max(PAGE_SIZE, Math.min(200, itemsCountRef.current || PAGE_SIZE)) : PAGE_SIZE;
      const data = await getNativeOutputs({
        refresh: Boolean(opts.refresh),
        limit: effectiveLimit,
        offset: opts.offset ?? 0,
        mediaType,
        favorite,
        imgbed,
        q: query,
        subfolder,
        workflowKey: workflowFilter,
        origin: originFilter,
      });
      if (seq !== seqRef.current) return;
      setPage(data);
      setBackgroundSyncing(Boolean(data.syncing));
      setItems((curr) => {
        const nextItems = append
          ? [...curr, ...data.items.filter((x) => !curr.some((c) => c.id === x.id))]
          : data.items;
        if (data.connected) {
          writeGalleryCache(cacheKey, { page: data, items: nextItems });
        } else {
          nativeGalleryCache.clear();
        }
        return nextItems;
      });
      if (data.connected && data.syncing && !opts.refresh && syncPollCountRef.current < BG_SYNC_MAX_POLLS) {
        clearSyncPoll();
        syncPollTimerRef.current = window.setTimeout(() => {
          syncPollCountRef.current += 1;
          void load({ offset: 0, silent: true });
        }, BG_SYNC_POLL_MS);
      } else {
        clearSyncPoll();
      }
    } catch (cause) {
      if (seq === seqRef.current) {
        if (!silent) setError(apiMessage(cause));
        setBackgroundSyncing(false);
        clearSyncPoll();
      }
    } finally {
      if (seq === seqRef.current) {
        if (!silent) setLoading(false);
        setLoadingMore(false);
      }
    }
  }, [cacheKey, clearSyncPoll, filter, query, subfolder, workflowFilter, originFilter]);

  useEffect(() => {
    clearSyncPoll();
    syncPollCountRef.current = 0;
    const cached = nativeGalleryCache.get(cacheKey);
    if (cached) {
      setPage(cached.page);
      setItems(cached.items);
      setBackgroundSyncing(Boolean(cached.page.syncing));
    }
    const timer = window.setTimeout(() => void load({ offset: 0, silent: Boolean(cached) }), query ? 220 : 0);
    return () => {
      window.clearTimeout(timer);
      clearSyncPoll();
    };
  }, [cacheKey, clearSyncPoll, load, query, refreshToken]);

  const visible = useMemo(() => items
    .filter((item) => !deletedIds.has(item.id))
    .map((item) => {
      const hasFav = Object.prototype.hasOwnProperty.call(favoriteOverrides, item.id);
      const hasImgBed = Object.prototype.hasOwnProperty.call(imgbedOverrides, item.id);
      if (!hasFav && !hasImgBed) return item;
      return {
        ...item,
        ...(hasFav ? { favorite: favoriteOverrides[item.id] } : {}),
        ...(hasImgBed ? { imgbed: imgbedOverrides[item.id] } : {}),
      };
    })
    .filter((item) => {
      if (filter === 'favorite' && !item.favorite) return false;
      if (filter === 'unfavorited' && item.favorite) return false;
      if (filter === 'imgbed' && !item.imgbed?.remote_id) return false;
      return true;
    }), [items, deletedIds, favoriteOverrides, imgbedOverrides, filter]);

  const visibleById = useMemo(() => new Map(visible.map((item) => [item.id, item])), [visible]);
  const activeCheckedIds = useMemo(() => {
    return [...checkedIds].filter((id) => visibleById.has(id));
  }, [checkedIds, visibleById]);
  const checkedAssets = useMemo(
    () => activeCheckedIds.map((id) => visibleById.get(id)!).filter(Boolean),
    [activeCheckedIds, visibleById],
  );
  const checkedUploadableCount = useMemo(
    () => checkedAssets.filter((a) => !a.imgbed?.remote_id && a.mime.startsWith('image/')).length,
    [checkedAssets],
  );
  const checkedUploadedCount = useMemo(
    () => checkedAssets.filter((a) => Boolean(a.imgbed?.remote_id)).length,
    [checkedAssets],
  );
  const hasStrippableSelected = useMemo(
    () => activeCheckedIds.some((id) => isStrippableImageMime(visibleById.get(id)?.mime)),
    [activeCheckedIds, visibleById],
  );
  const quickImgBedAsset = useMemo(() => {
    if (!quickImgBedAssetId) return null;
    const fromVisible = visibleById.get(quickImgBedAssetId);
    if (fromVisible) return fromVisible;
    const raw = items.find((item) => item.id === quickImgBedAssetId);
    if (!raw) return null;
    return Object.prototype.hasOwnProperty.call(imgbedOverrides, raw.id)
      ? { ...raw, imgbed: imgbedOverrides[raw.id] }
      : raw;
  }, [quickImgBedAssetId, visibleById, items, imgbedOverrides]);

  const handleNativeAssetsUpdated = useCallback((updated: NativeOutputAsset[]) => {
    if (!updated.length) return;
    const map = new Map(updated.map((item) => [item.id, item]));
    setItems((curr) => {
      const nextItems = curr.map((item) => {
        const next = map.get(item.id);
        return next ? { ...item, ...next } : item;
      });
      const cached = nativeGalleryCache.get(cacheKey);
      if (cached) writeGalleryCache(cacheKey, { page: cached.page, items: nextItems });
      return nextItems;
    });
    onAssetsUpdated?.(updated);
  }, [cacheKey, onAssetsUpdated]);

  function handleDownloadModeChange(next: ImageDownloadMode) {
    setDownloadMode(next);
    saveImageDownloadMode(next);
  }

  async function executeBatchDownload(mode: ImageDownloadMode) {
    if (!onBatchDownload || !activeCheckedIds.length || downloadingBatch) return;
    setDownloadingBatch(true);
    try {
      await onBatchDownload(activeCheckedIds, mode);
    } finally {
      setDownloadingBatch(false);
    }
  }

  function toggleChecked(id: string) {
    setBatchMode(true);
    setCheckedIds((curr) => {
      const next = new Set(curr);
      if (next.has(id)) next.delete(id);
      else next.add(id);
      return next;
    });
  }

  function exitBatchMode() {
    setBatchMode(false);
    setCheckedIds(new Set());
  }

  async function executeBatchDelete() {
    if (!confirmBatchDelete || !onBatchDelete || deletingBatch) return;
    setDeletingBatch(true);
    try {
      const { removedIds, error: batchError } = await onBatchDelete(confirmBatchDelete.ids);
      const removed = new Set(removedIds);
      setCheckedIds((curr) => {
        const next = new Set(curr);
        removed.forEach((id) => next.delete(id));
        return next;
      });
      if (batchError) {
        const remainingIds = confirmBatchDelete.ids.filter((id) => !removed.has(id));
        setConfirmBatchDelete({
          ...confirmBatchDelete,
          ids: remainingIds,
          title: removed.size ? `移入回收站（剩余 ${remainingIds.length} 件）？` : confirmBatchDelete.title,
          error: batchError,
        });
      } else {
        setConfirmBatchDelete(null);
      }
    } finally {
      setDeletingBatch(false);
    }
  }

  async function handleBackfillAttribution() {
    if (backfillingAttribution || !page?.connected) return;
    setBackfillingAttribution(true);
    try {
      const res = await backfillNativeOutputAttributions({ max_scan: 300 });
      await load({ refresh: false, offset: 0 });
      const parts: string[] = [];
      if (res.scanned > 0) parts.push(`扫描 ${res.scanned} 张历史 PNG`);
      if (res.matched > 0) parts.push(`归属 ${res.matched} 张`);
      if (res.covers_assigned > 0) parts.push(`自动补全 ${res.covers_assigned} 个工作流封面`);
      if (!parts.length) {
        parts.push(
          res.skipped_already_scanned > 0
            ? `已全部扫描完成（共 ${res.skipped_already_scanned} 张历史 PNG）`
            : '暂无新的可扫描历史 PNG 作品',
        );
      }
      if (res.has_more) parts.push('仍有剩余历史作品，可再次点击继续扫描');
      onToast?.(parts.join('，'), res.matched > 0 || res.covers_assigned > 0 ? 'success' : 'info');
    } catch (cause) {
      onToast?.(apiMessage(cause), 'error');
    } finally {
      setBackfillingAttribution(false);
    }
  }

  const chip = (value: Filter, label: string, icon?: React.ReactNode) => (
    <button type="button" className={styles.chip} data-active={filter === value} onClick={() => setFilter(value)}>
      {icon}{label}
    </button>
  );

  return (
    <div className={styles.stack}>
      <div className={styles.pageTitle}>
        <h2>
          <ImageIcon size={20} strokeWidth={1.6} aria-hidden />
          原生作品（Drive）
          {page?.connected && <span className="pill">{page.total} 件</span>}
          {backgroundSyncing && !loading && <span className="pill muted">后台同步中…</span>}
        </h2>
        <div className={styles.titleActions}>
          <button
            type="button"
            className="button secondary small"
            disabled={loading}
            onClick={() => void load({ refresh: true, offset: 0 })}
          >
            <RefreshCw size={14} className={loading || backgroundSyncing ? styles.spin : undefined} aria-hidden />
            {loading ? '读取中…' : '刷新 Drive'}
          </button>
          {page?.connected && (
            <button
              type="button"
              className="button secondary small"
              disabled={backfillingAttribution || loading}
              title="按分片扫描历史 PNG 的 ComfyUI 元数据，补全作品来源工作流与工作流封面"
              onClick={() => void handleBackfillAttribution()}
            >
              {backfillingAttribution ? (
                <Loader2 size={14} className={styles.spin} aria-hidden />
              ) : (
                <Sparkles size={14} aria-hidden />
              )}
              {backfillingAttribution ? '扫描中…' : '同步来源'}
            </button>
          )}
          {(onBatchDelete || onBatchDownload) && visible.length > 0 && (
            <button
              type="button"
              className={`button small ${batchMode ? '' : 'secondary'}`}
              onClick={() => (batchMode ? exitBatchMode() : setBatchMode(true))}
            >
              {batchMode ? <><X size={14} aria-hidden />完成管理</> : <><CheckSquare size={14} aria-hidden />批量管理</>}
            </button>
          )}
        </div>
      </div>

      {page?.connected && (
        <p className="muted small">
          直读 Google Drive `native-comfy/output/`{page.account_alias ? `（${page.account_alias}）` : ''}，无需开机即可预览、收藏、上传图床、批量打包下载、导入参考素材或提取 PNG 工作流。
        </p>
      )}

      {error && <p className="status error" role="alert">{error}</p>}

      {batchMode && (onBatchDelete || onBatchDownload) && (
        <div className={styles.cleanupBar} role="toolbar" aria-label="批量管理原生作品">
          <strong>已选 {activeCheckedIds.length} 件</strong>
          <div className="actions">
            <button
              type="button"
              className="button secondary small"
              onClick={() => setCheckedIds(new Set(visible.map((a) => a.id)))}
            >
              全选当前 ({visible.length})
            </button>
            <button
              type="button"
              className="button secondary small"
              onClick={() => setCheckedIds(new Set(visible.filter((a) => !a.favorite).map((a) => a.id)))}
            >
              选中未收藏 ({visible.filter((a) => !a.favorite).length})
            </button>
            <button
              type="button"
              className="button ghost small"
              disabled={!activeCheckedIds.length}
              onClick={() => setCheckedIds(new Set())}
            >
              清空选择
            </button>
            {onBatchDownload && (
              <BatchZipDownloadButton
                count={activeCheckedIds.length}
                hasStrippable={hasStrippableSelected}
                busy={downloadingBatch}
                mode={downloadMode}
                onModeChange={handleDownloadModeChange}
                onDownload={(mode) => void executeBatchDownload(mode)}
              />
            )}
            <button
              type="button"
              className="button secondary small"
              disabled={!activeCheckedIds.length}
              onClick={() => setImgbedBatchAction('upload')}
            >
              <CloudUpload size={14} aria-hidden />批量上传图床 ({checkedUploadableCount})
            </button>
            <button
              type="button"
              className="button secondary small"
              disabled={checkedUploadedCount === 0}
              onClick={() => setImgbedBatchAction('delete')}
            >
              <CloudOff size={14} aria-hidden />批量从图床删除 ({checkedUploadedCount})
            </button>
            {onBatchDelete && (
              <button
                type="button"
                className="button danger small"
                disabled={!activeCheckedIds.length || deletingBatch}
                onClick={() => setConfirmBatchDelete({
                  ids: activeCheckedIds,
                  title: `将选中的 ${activeCheckedIds.length} 件作品移入回收站？`,
                  description: '文件将移入 Google Drive 回收站，可在 Drive 回收站中恢复。',
                })}
              >
                <Trash2 size={14} aria-hidden />批量移至回收站 ({activeCheckedIds.length})
              </button>
            )}
          </div>
        </div>
      )}

      {page && !page.connected ? (
        <div className="empty">
          <strong>无法读取 Drive 原生作品</strong>
          <span>{page.message || '请先在「设置」中连接 Google Drive 账号。'}</span>
        </div>
      ) : (
        <>
          <label className={styles.searchBox}>
            <Search size={17} strokeWidth={1.6} aria-hidden />
            <input
              aria-label="搜索原生作品"
              placeholder="搜索原生作品（文件名、子目录、来源工作流）"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
            />
            {query && (
              <button
                type="button"
                className={styles.searchClear}
                aria-label="清空搜索"
                onClick={() => setQuery('')}
              >
                <X size={14} aria-hidden />
              </button>
            )}
          </label>

          <div className={styles.filterBar}>
            <div className={styles.chipRow}>
              {chip('all', '全部')}
              {chip('image', '图片')}
              {chip('video', '视频')}
              {chip('favorite', '收藏', <Star size={13} strokeWidth={1.8} aria-hidden />)}
              {chip('unfavorited', '未收藏')}
              {chip('imgbed', '已上云', <Cloud size={13} strokeWidth={1.8} aria-hidden />)}
            </div>
            <div className={styles.filterRight} style={{ display: 'flex', flexWrap: 'wrap', gap: 8, alignItems: 'center' }}>
              {Boolean(page?.workflow_counts?.length || workflowFilter) && (
                <label className="small muted" style={{ display: 'inline-flex', alignItems: 'center', gap: 5 }}>
                  <Workflow size={13} aria-hidden />
                  <select
                    aria-label="按来源工作流筛选"
                    className={styles.miniSelect}
                    value={workflowFilter}
                    onChange={(e) => setWorkflowFilter(e.target.value)}
                  >
                    <option value="">全部工作流</option>
                    {(page?.workflow_counts || []).map((wf) => (
                      <option key={wf.workflow_key} value={wf.workflow_key}>
                        {wf.workflow_title} ({wf.count})
                      </option>
                    ))}
                    {workflowFilter && !(page?.workflow_counts || []).some((w) => w.workflow_key === workflowFilter) && (
                      <option value={workflowFilter}>{workflowFilter}</option>
                    )}
                  </select>
                </label>
              )}

              <label className="small muted" style={{ display: 'inline-flex', alignItems: 'center', gap: 5 }}>
                <Globe size={13} aria-hidden />
                <select
                  aria-label="按生成来源筛选"
                  className={styles.miniSelect}
                  value={originFilter}
                  onChange={(e) => setOriginFilter(e.target.value as NativeOutputOriginFilter)}
                >
                  <option value="all">全部来源</option>
                  <option value="hide_external">
                    隐藏外部 API（酒馆）
                    {page?.origin_counts?.external ? ` · -${page.origin_counts.external}` : ''}
                  </option>
                  <option value="external">
                    仅外部 API（酒馆）
                    {page?.origin_counts?.external ? ` (${page.origin_counts.external})` : ''}
                  </option>
                  <option value="create">
                    仅 Studio 创作页
                    {page?.origin_counts?.create ? ` (${page.origin_counts.create})` : ''}
                  </option>
                  <option value="canvas">
                    仅原生画布
                    {page?.origin_counts?.canvas ? ` (${page.origin_counts.canvas})` : ''}
                  </option>
                </select>
              </label>

              {Boolean(page?.subfolders?.length) && (
                <label className="small muted" style={{ display: 'inline-flex', alignItems: 'center', gap: 5 }}>
                  <Folder size={13} aria-hidden />
                  <select
                    aria-label="按子目录筛选"
                    className={styles.miniSelect}
                    value={subfolder}
                    onChange={(e) => setSubfolder(e.target.value)}
                  >
                    <option value="">全部目录</option>
                    {page!.subfolders.map((dir) => (
                      <option key={dir} value={dir}>{dir}</option>
                    ))}
                  </select>
                </label>
              )}
            </div>
          </div>

          {loading && !visible.length ? (
            <p className="muted small" role="status">正在读取 Drive 原生作品目录…</p>
          ) : visible.length ? (
            <div className={styles.galleryGrid}>
              {visible.map((asset) => {
                const isVideo = asset.mime.startsWith('video/');
                const isChecked = checkedIds.has(asset.id);
                const selected = batchMode ? isChecked : inspectedId === asset.id;
                const hud = dimsLabel(asset);
                const thumbBroken = brokenThumbs.has(asset.id);
                return (
                  <article className={styles.tile} key={asset.id} data-selected={selected}>
                    <div className={styles.tileMedia}>
                      <button
                        className={styles.tileCover}
                        type="button"
                        aria-label={`查看 ${asset.filename}`}
                        aria-pressed={inspectedId === undefined ? undefined : selected}
                        onClick={() => {
                          if (batchMode) {
                            toggleChecked(asset.id);
                            return;
                          }
                          onOpen(asset, visible);
                        }}
                      >
                        {isVideo && thumbBroken ? (
                          <video src={asset.content_url} preload="metadata" muted playsInline aria-label={asset.filename} />
                        ) : (
                          <img
                            loading="lazy"
                            decoding="async"
                            src={thumbBroken ? asset.content_url : asset.thumbnail_url}
                            alt={asset.filename}
                            onError={() => {
                              setBrokenThumbs((curr) => {
                                if (curr.has(asset.id)) return curr;
                                const next = new Set(curr);
                                next.add(asset.id);
                                return next;
                              });
                            }}
                          />
                        )}
                      </button>
                      <span className={styles.tileType}>
                        {isVideo ? <Film size={12} strokeWidth={1.8} aria-hidden /> : <ImageIcon size={12} strokeWidth={1.8} aria-hidden />}
                        {isVideo ? '视频' : '图片'}
                      </span>
                      {asset.imgbed?.remote_id && (
                        <span
                          className={styles.tileCloudBadge}
                          title={`已上传图床：/${asset.imgbed.folder || ''}`}
                        >
                          <Cloud size={11} strokeWidth={2} aria-hidden />
                          已上云
                        </span>
                      )}
                      {batchMode && (
                        <button
                          type="button"
                          className={styles.tileCheck}
                          data-on={isChecked}
                          aria-label={isChecked ? '取消选中' : '选中'}
                          aria-pressed={isChecked}
                          onClick={() => toggleChecked(asset.id)}
                        >
                          {isChecked && <Check size={13} strokeWidth={2.6} aria-hidden />}
                        </button>
                      )}
                      {(hud || isVideo) && (
                        <span className={styles.tileHud}>
                          {isVideo && <Play size={10} strokeWidth={2} aria-hidden />}
                          {hud || '视频'}
                        </span>
                      )}
                    </div>
                    <div className={styles.tileMeta}>
                      <div>
                        <strong title={asset.path}>{asset.filename}</strong>
                        <small className="muted" title={asset.workflow_key || asset.path}>
                          {[
                            asset.workflow_title || null,
                            originBadgeLabel(asset.origin, asset.api_key_name) || null,
                            (!asset.workflow_title && !asset.origin) ? (asset.subfolder || 'output/') : null,
                          ].filter(Boolean).join(' · ')}
                        </small>
                      </div>
                      <span className={styles.tileMetaActions}>
                        {!isVideo && (
                          <button
                            type="button"
                            className={styles.starBtn}
                            data-on={Boolean(asset.imgbed?.remote_id)}
                            aria-label={asset.imgbed?.remote_id ? '图床管理（已上云）' : '上传到图床'}
                            title={asset.imgbed?.remote_id ? '图床管理（已上云）' : '上传到图床'}
                            onClick={() => setQuickImgBedAssetId(asset.id)}
                          >
                            {asset.imgbed?.remote_id
                              ? <Cloud size={16} strokeWidth={1.8} aria-hidden />
                              : <CloudUpload size={16} strokeWidth={1.6} aria-hidden />}
                          </button>
                        )}
                        <button
                          type="button"
                          className={styles.starBtn}
                          data-on={Boolean(asset.favorite)}
                          aria-label={asset.favorite ? '取消收藏' : '收藏'}
                          onClick={() => onFavorite(asset)}
                        >
                          <Star size={17} strokeWidth={1.6} fill={asset.favorite ? 'currentColor' : 'none'} aria-hidden />
                        </button>
                      </span>
                    </div>
                  </article>
                );
              })}
            </div>
          ) : (
            <div className="empty">
              <strong>暂无符合条件的原生作品</strong>
              <span>原生 ComfyUI 保存到 Google Drive 的图片与视频会自动出现在这里。</span>
            </div>
          )}

          {page?.has_more && (
            <button
              className="button secondary block"
              type="button"
              disabled={loadingMore}
              onClick={() => void load({ append: true, offset: visible.length })}
            >
              {loadingMore ? '加载中…' : '加载更多原生作品'}
            </button>
          )}
        </>
      )}

      <ConfirmDialog
        open={Boolean(confirmBatchDelete)}
        title={confirmBatchDelete?.title || ''}
        description={confirmBatchDelete?.description}
        confirmLabel="移至回收站"
        danger
        busy={deletingBatch}
        error={confirmBatchDelete?.error}
        onCancel={() => setConfirmBatchDelete(null)}
        onConfirm={() => void executeBatchDelete()}
      />

      {quickImgBedAsset && (
        <ImgBedAssetModal
          kind="native"
          open={Boolean(quickImgBedAsset)}
          asset={quickImgBedAsset}
          onClose={() => setQuickImgBedAssetId(null)}
          onAssetUpdated={(updated) => handleNativeAssetsUpdated([updated])}
          onToast={(msg, tone) => onToast?.(msg, tone)}
        />
      )}

      {imgbedBatchAction && (
        <ImgBedBatchModal
          kind="native"
          open={Boolean(imgbedBatchAction)}
          action={imgbedBatchAction}
          assets={checkedAssets}
          onClose={() => setImgbedBatchAction(null)}
          onAssetsUpdated={handleNativeAssetsUpdated}
          onToast={(msg, tone) => onToast?.(msg, tone)}
        />
      )}
    </div>
  );
}
