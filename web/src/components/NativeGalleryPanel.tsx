import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { AlertTriangle, ArrowDownWideNarrow, Calendar, Check, CheckSquare, ChevronDown, ChevronLeft, ChevronRight, Cloud, CloudOff, CloudUpload, Database, Film, Folder, Globe, HardDrive, Image as ImageIcon, KeyRound, Loader2, Lock, Play, RefreshCw, Search, SlidersHorizontal, Sparkles, Star, Trash2, Workflow, X } from 'lucide-react';
import {
  apiMessage,
  backfillNativeOutputAttributions,
  getNativeOutputs,
  type ImgBedAssetInfo,
  type NativeOutputAsset,
  type NativeOutputOriginBucket,
  type NativeOutputsPage,
} from '../lib/gpu-api';
import { describeEncryptionBadge } from '../lib/drive-encryption-api';
import {
  isStrippableImageMime,
  loadImageDownloadMode,
  saveImageDownloadMode,
  type ImageDownloadMode,
} from '../lib/download-prefs';
import {
  GALLERY_DATE_PRESETS,
  GALLERY_PAGE_SIZE_OPTIONS,
  buildPaginationTokens,
  clampGalleryPage,
  computeTotalPages,
  formatGalleryDateRangeLabel,
  galleryDatePresetRange,
  isGalleryPageSize,
  loadGalleryPageSize,
  localTodayIsoFallback,
  matchGalleryDatePreset,
  saveGalleryPageSize,
  type GalleryPageSize,
} from '../lib/gallery-pagination';
import { bytesLabel } from '../lib/model-library';
import type { NativePageMeta, PendingNativePageTurn } from '../hooks/useGalleryState';
import { BatchZipDownloadButton } from './BatchZipDownloadButton';
import { ConfirmDialog } from './Feedback';
import { GalleryImportDatasetModal } from './GalleryImportDatasetModal';
import { ImgBedAssetModal } from './ImgBedAssetModal';
import { ImgBedBatchModal, type ImgBedBatchAction } from './ImgBedBatchModal';
import styles from '../gpu.module.css';

type Filter = 'all' | 'image' | 'video' | 'favorite' | 'unfavorited' | 'imgbed';

const EMPTY_IMGBED_OVERRIDES: Record<string, ImgBedAssetInfo | null> = {};
const MAX_CACHE_ENTRIES = 24;
const BG_SYNC_POLL_MS = 1500;
const BG_SYNC_MAX_POLLS = 12;

type CachedGalleryState = {
  page: NativeOutputsPage;
  items: NativeOutputAsset[];
};

const nativeGalleryCache = new Map<string, CachedGalleryState>();
let cachedGalleryAccountId: string | null = null;

if (typeof window !== 'undefined') {
  window.addEventListener('gpu-auth-expired', () => {
    nativeGalleryCache.clear();
    cachedGalleryAccountId = null;
  });
}

const ALL_ORIGIN_BUCKETS: NativeOutputOriginBucket[] = ['create', 'canvas', 'external', 'unknown'];

const ORIGIN_OPTIONS: { key: NativeOutputOriginBucket; label: string; shortLabel: string }[] = [
  { key: 'create', label: 'Studio 创作页', shortLabel: '创作页' },
  { key: 'canvas', label: '原生画布', shortLabel: '原生画布' },
  { key: 'external', label: '外部 API', shortLabel: '外部 API' },
  { key: 'unknown', label: '未归属', shortLabel: '未归属' },
];

function buildGalleryFilterSignature(
  filter: Filter,
  query: string,
  subfolder: string,
  workflowFilter: string,
  originKey: string,
  startDate: string,
  endDate: string,
  pageSize: GalleryPageSize,
  sort: 'newest' | 'largest',
  storage: 'all' | 'on_drive' | 'offloaded',
): string {
  return JSON.stringify([filter, query.trim(), subfolder, workflowFilter, originKey, startDate, endDate, pageSize, sort, storage]);
}

function buildGalleryCacheKey(filterSignature: string, pageNum: number): string {
  return `${filterSignature}#p${pageNum}`;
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
  if (origin === 'external') return apiKeyName ? `外部 API · ${apiKeyName}` : '外部 API';
  return '';
}

export function NativeGalleryPanel({
  inspectedId,
  initialAssetId,
  onInitialAssetConsumed,
  currentPage: controlledCurrentPage,
  onPageChange,
  pendingViewerTurn,
  onPendingViewerTurnConsumed,
  onPageDataChange,
  fallbackToday,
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
  onOpenStorageGovernance,
  showTrainTab = false,
}: {
  inspectedId?: string;
  initialAssetId?: string;
  onInitialAssetConsumed?: () => void;
  currentPage?: number;
  onPageChange?: (nextPage: number) => void;
  pendingViewerTurn?: PendingNativePageTurn | null;
  onPendingViewerTurnConsumed?: () => void;
  onPageDataChange?: (ordered: NativeOutputAsset[], meta: NativePageMeta) => void;
  fallbackToday?: string;
  refreshToken?: number;
  workflowFilter?: string;
  onWorkflowFilterChange?: (next: string) => void;
  favoriteOverrides: Record<string, boolean>;
  imgbedOverrides?: Record<string, ImgBedAssetInfo | null>;
  deletedIds: Set<string>;
  onOpen: (asset: NativeOutputAsset, ordered: NativeOutputAsset[], meta: NativePageMeta) => void;
  onFavorite: (asset: NativeOutputAsset) => void;
  onAssetsUpdated?: (updated: NativeOutputAsset[]) => void;
  onToast?: (message: string, tone?: 'info' | 'success' | 'error') => void;
  onBatchDelete?: (ids: string[]) => Promise<{ removedIds: string[]; error?: string }>;
  onBatchDownload?: (ids: string[], mode: ImageDownloadMode) => Promise<{ error?: string }>;
  onOpenStorageGovernance?: () => void;
  showTrainTab?: boolean;
}) {
  const [datasetImportOpen, setDatasetImportOpen] = useState(false);
  const [filter, setFilter] = useState<Filter>('all');
  const [sort, setSort] = useState<'newest' | 'largest'>('newest');
  const [storageFilter, setStorageFilter] = useState<'all' | 'on_drive' | 'offloaded'>('all');
  const [query, setQuery] = useState('');
  const [subfolder, setSubfolder] = useState('');
  const [localWorkflowFilter, setLocalWorkflowFilter] = useState('');
  const workflowFilter = controlledWorkflowFilter !== undefined ? controlledWorkflowFilter : localWorkflowFilter;
  const setWorkflowFilter = (next: string) => {
    if (onWorkflowFilterChange) onWorkflowFilterChange(next);
    else setLocalWorkflowFilter(next);
  };
  const [selectedOrigins, setSelectedOrigins] = useState<NativeOutputOriginBucket[]>(() => [...ALL_ORIGIN_BUCKETS]);
  const [startDate, setStartDate] = useState('');
  const [endDate, setEndDate] = useState('');
  const [draftStartDate, setDraftStartDate] = useState('');
  const [draftEndDate, setDraftEndDate] = useState('');
  const [dateMenuOpen, setDateMenuOpen] = useState(false);
  const dateMenuRef = useRef<HTMLDivElement | null>(null);
  const [pageSize, setPageSize] = useState<GalleryPageSize>(() => loadGalleryPageSize());
  const [localPage, setLocalPage] = useState(1);
  const currentPage = Math.max(1, Math.floor(controlledCurrentPage ?? localPage));
  const [jumpInput, setJumpInput] = useState('');
  const [mobileFiltersOpen, setMobileFiltersOpen] = useState(false);
  const [originMenuOpen, setOriginMenuOpen] = useState(false);
  const originMenuRef = useRef<HTMLDivElement | null>(null);
  const topRef = useRef<HTMLDivElement | null>(null);
  const shouldScrollTopRef = useRef(false);
  const onPageChangeRef = useRef(onPageChange);
  onPageChangeRef.current = onPageChange;
  const onPendingViewerTurnConsumedRef = useRef(onPendingViewerTurnConsumed);
  onPendingViewerTurnConsumedRef.current = onPendingViewerTurnConsumed;

  const setCurrentPage = useCallback((nextPage: number, opts?: { scrollTop?: boolean }) => {
    const normalized = Math.max(1, Math.floor(nextPage));
    if (opts?.scrollTop) shouldScrollTopRef.current = true;
    if (onPageChangeRef.current) onPageChangeRef.current(normalized);
    else setLocalPage(normalized);
  }, []);

  const isOriginFiltered = selectedOrigins.length < ALL_ORIGIN_BUCKETS.length;
  const originCacheKey = isOriginFiltered ? selectedOrigins.join(',') : 'all';
  const isDateFiltered = Boolean(startDate || endDate);
  const filterSignature = useMemo(
    () => buildGalleryFilterSignature(filter, query, subfolder, workflowFilter, originCacheKey, startDate, endDate, pageSize, sort, storageFilter),
    [filter, query, subfolder, workflowFilter, originCacheKey, startDate, endDate, pageSize, sort, storageFilter],
  );
  const cacheKey = useMemo(
    () => buildGalleryCacheKey(filterSignature, currentPage),
    [filterSignature, currentPage],
  );
  const initialCached = nativeGalleryCache.get(cacheKey) || null;
  const [page, setPage] = useState<NativeOutputsPage | null>(() => initialCached?.page ?? null);
  const [items, setItems] = useState<NativeOutputAsset[]>(() => initialCached?.items ?? []);
  const [loadedTarget, setLoadedTarget] = useState<{ cacheKey: string; page: number } | null>(() =>
    initialCached ? { cacheKey, page: currentPage } : null,
  );
  const [loading, setLoading] = useState(false);
  const [backgroundSyncing, setBackgroundSyncing] = useState(() => Boolean(initialCached?.page?.syncing));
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
  const syncPollTimerRef = useRef<number | null>(null);
  const syncPollCountRef = useRef(0);
  const prevFilterSigRef = useRef(filterSignature);
  const prevPageRef = useRef(currentPage);
  const prevRefreshTokenRef = useRef(refreshToken);
  const mountedRef = useRef(true);

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
      seqRef.current += 1;
      if (syncPollTimerRef.current !== null) {
        window.clearTimeout(syncPollTimerRef.current);
        syncPollTimerRef.current = null;
      }
    };
  }, []);

  const clearSyncPoll = useCallback(() => {
    if (syncPollTimerRef.current !== null) {
      window.clearTimeout(syncPollTimerRef.current);
      syncPollTimerRef.current = null;
    }
  }, []);

  const load = useCallback(async (opts: { refresh?: boolean; page?: number; silent?: boolean } = {}) => {
    const seq = ++seqRef.current;
    const targetPage = Math.max(1, Math.floor(opts.page ?? currentPage));
    const targetCacheKey = buildGalleryCacheKey(filterSignature, targetPage);
    const silent = Boolean(opts.silent);
    if (!silent) {
      clearSyncPoll();
      syncPollCountRef.current = 0;
    }
    if (opts.refresh) {
      nativeGalleryCache.clear();
    }
    if (!silent) setLoading(true);
    if (!silent) setError('');
    try {
      const mediaType = filter === 'image' ? 'image' : filter === 'video' ? 'video' : 'all';
      const favorite = filter === 'favorite' ? 'only' : filter === 'unfavorited' ? 'unfavorited' : 'all';
      const imgbed = filter === 'imgbed' ? 'only' : 'all';
      const offset = (targetPage - 1) * pageSize;
      const data = await getNativeOutputs({
        refresh: Boolean(opts.refresh),
        limit: pageSize,
        offset,
        mediaType,
        favorite,
        imgbed,
        q: query,
        subfolder,
        workflowKey: workflowFilter,
        origin: isOriginFiltered ? selectedOrigins : 'all',
        storage: storageFilter,
        sort,
        startDate,
        endDate,
      });
      if (!mountedRef.current || seq !== seqRef.current) return;
      if (data.connected) {
        const nextAccountId = data.account_id || null;
        if (cachedGalleryAccountId !== null && nextAccountId !== cachedGalleryAccountId) {
          nativeGalleryCache.clear();
        }
        cachedGalleryAccountId = nextAccountId;
        const nextTotalPages = computeTotalPages(data.total, pageSize);
        if (targetPage > nextTotalPages) {
          onPendingViewerTurnConsumedRef.current?.();
          setCurrentPage(nextTotalPages);
          return;
        }
        writeGalleryCache(targetCacheKey, { page: data, items: data.items });
      } else {
        nativeGalleryCache.clear();
        cachedGalleryAccountId = null;
      }
      setPage(data);
      setBackgroundSyncing(Boolean(data.syncing));
      setItems(data.items);
      setLoadedTarget({ cacheKey: targetCacheKey, page: targetPage });
      if (data.connected && data.syncing && !opts.refresh && syncPollCountRef.current < BG_SYNC_MAX_POLLS) {
        clearSyncPoll();
        syncPollTimerRef.current = window.setTimeout(() => {
          if (!mountedRef.current || seq !== seqRef.current) return;
          syncPollCountRef.current += 1;
          void load({ page: targetPage, silent: true });
        }, BG_SYNC_POLL_MS);
      } else {
        clearSyncPoll();
      }
    } catch (cause) {
      if (mountedRef.current && seq === seqRef.current) {
        if (!silent) setError(apiMessage(cause));
        setBackgroundSyncing(false);
        clearSyncPoll();
        onPendingViewerTurnConsumedRef.current?.();
      }
    } finally {
      if (mountedRef.current && seq === seqRef.current) {
        if (!silent) setLoading(false);
      }
    }
  }, [
    clearSyncPoll,
    currentPage,
    endDate,
    filter,
    filterSignature,
    isOriginFiltered,
    pageSize,
    query,
    selectedOrigins,
    setCurrentPage,
    sort,
    storageFilter,
    startDate,
    subfolder,
    workflowFilter,
  ]);

  useEffect(() => {
    if (!originMenuOpen) return;
    function onPointerDown(event: MouseEvent) {
      if (originMenuRef.current && !originMenuRef.current.contains(event.target as Node)) {
        setOriginMenuOpen(false);
      }
    }
    function onKeyDown(event: KeyboardEvent) {
      if (event.key === 'Escape') setOriginMenuOpen(false);
    }
    document.addEventListener('mousedown', onPointerDown);
    document.addEventListener('keydown', onKeyDown);
    return () => {
      document.removeEventListener('mousedown', onPointerDown);
      document.removeEventListener('keydown', onKeyDown);
    };
  }, [originMenuOpen]);

  useEffect(() => {
    setDraftStartDate(startDate);
    setDraftEndDate(endDate);
  }, [startDate, endDate, dateMenuOpen]);

  useEffect(() => {
    if (!dateMenuOpen) return;
    function onPointerDown(event: PointerEvent) {
      if (dateMenuRef.current && !dateMenuRef.current.contains(event.target as Node)) {
        setDateMenuOpen(false);
      }
    }
    function onKeyDown(event: KeyboardEvent) {
      if (event.key === 'Escape') setDateMenuOpen(false);
    }
    document.addEventListener('pointerdown', onPointerDown);
    document.addEventListener('keydown', onKeyDown);
    return () => {
      document.removeEventListener('pointerdown', onPointerDown);
      document.removeEventListener('keydown', onKeyDown);
    };
  }, [dateMenuOpen]);

  useEffect(() => {
    const filterChanged = prevFilterSigRef.current !== filterSignature;
    if (filterChanged) {
      prevFilterSigRef.current = filterSignature;
      setCheckedIds(new Set());
      setJumpInput('');
      if (currentPage !== 1) {
        setCurrentPage(1);
        return;
      }
    }
    if (prevPageRef.current !== currentPage) {
      prevPageRef.current = currentPage;
      setCheckedIds(new Set());
      setJumpInput('');
      if (shouldScrollTopRef.current) {
        shouldScrollTopRef.current = false;
        const rect = topRef.current?.getBoundingClientRect();
        if (rect && rect.top < 0) {
          topRef.current?.scrollIntoView({ behavior: 'smooth', block: 'start' });
        }
      }
    }
    if (prevRefreshTokenRef.current !== refreshToken) {
      prevRefreshTokenRef.current = refreshToken;
      nativeGalleryCache.clear();
    }

    clearSyncPoll();
    syncPollCountRef.current = 0;
    const cached = nativeGalleryCache.get(cacheKey);
    if (cached) {
      setPage(cached.page);
      setItems(cached.items);
      setLoadedTarget({ cacheKey, page: currentPage });
      setBackgroundSyncing(Boolean(cached.page.syncing));
    }
    const timer = window.setTimeout(
      () => void load({ page: currentPage, silent: Boolean(cached) }),
      filterChanged && query ? 220 : 0,
    );
    return () => {
      seqRef.current += 1;
      window.clearTimeout(timer);
      clearSyncPoll();
    };
  }, [cacheKey, clearSyncPoll, currentPage, filterSignature, load, query, refreshToken, setCurrentPage]);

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

  const totalItems = page?.total ?? 0;
  const totalPages = computeTotalPages(totalItems, pageSize);
  const pageMeta = useMemo<NativePageMeta>(
    () => ({ page: currentPage, pageSize, total: totalItems, totalPages }),
    [currentPage, pageSize, totalItems, totalPages],
  );
  const isCurrentPageLoaded = loadedTarget?.cacheKey === cacheKey && loadedTarget.page === currentPage;

  useEffect(() => {
    if (!isCurrentPageLoaded) return;
    onPageDataChange?.(visible, pageMeta);
  }, [isCurrentPageLoaded, visible, pageMeta, onPageDataChange]);

  useEffect(() => {
    if (!pendingViewerTurn) return;
    if (!isCurrentPageLoaded || currentPage !== pendingViewerTurn.targetPage) return;
    if (visible.length > 0) {
      const picked = pendingViewerTurn.edge === 'first' ? visible[0] : visible[visible.length - 1];
      onOpen(picked, visible, pageMeta);
      onPendingViewerTurnConsumed?.();
      return;
    }
    if (!loading) {
      onPendingViewerTurnConsumed?.();
    }
  }, [
    pendingViewerTurn,
    isCurrentPageLoaded,
    currentPage,
    visible,
    pageMeta,
    loading,
    onOpen,
    onPendingViewerTurnConsumed,
  ]);

  useEffect(() => {
    if (!initialAssetId) return;
    const matched = visibleById.get(initialAssetId);
    if (matched) {
      onOpen(matched, visible, pageMeta);
      onInitialAssetConsumed?.();
      return;
    }
    if (isCurrentPageLoaded && page && !loading) {
      onInitialAssetConsumed?.();
    }
  }, [initialAssetId, visibleById, visible, pageMeta, onOpen, onInitialAssetConsumed, isCurrentPageLoaded, page, loading]);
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
      nativeGalleryCache.clear();
      await load({ refresh: false, page: currentPage });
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

  const visibleOriginOptions = useMemo(() => {
    const unknownCount = page?.origin_counts?.unknown ?? 0;
    return ORIGIN_OPTIONS.filter(
      (opt) => opt.key !== 'unknown' || unknownCount > 0 || !selectedOrigins.includes('unknown'),
    );
  }, [page?.origin_counts?.unknown, selectedOrigins]);

  const toggleOrigin = (key: NativeOutputOriginBucket) => {
    setSelectedOrigins((curr) => {
      const exists = curr.includes(key);
      if (exists) {
        const next = curr.filter((k) => k !== key);
        return next.length === 0 ? [...ALL_ORIGIN_BUCKETS] : next;
      }
      return ALL_ORIGIN_BUCKETS.filter((k) => k === key || curr.includes(k));
    });
  };

  const selectOnlyOrigin = (key: NativeOutputOriginBucket) => {
    setSelectedOrigins([key]);
  };

  const resetOrigins = () => {
    setSelectedOrigins([...ALL_ORIGIN_BUCKETS]);
  };

  const originSummaryLabel = useMemo(() => {
    if (!isOriginFiltered) return '全部来源';
    const selectedVisible = visibleOriginOptions.filter((opt) => selectedOrigins.includes(opt.key));
    const unselectedVisible = visibleOriginOptions.filter((opt) => !selectedOrigins.includes(opt.key));
    if (selectedVisible.length === 1) return selectedVisible[0].label;
    if (unselectedVisible.length === 1) return `不含 ${unselectedVisible[0].shortLabel}`;
    if (selectedVisible.length > 0 && selectedVisible.length <= 2) {
      return selectedVisible.map((opt) => opt.shortLabel).join(' · ');
    }
    return `来源 (${selectedVisible.length})`;
  }, [isOriginFiltered, selectedOrigins, visibleOriginOptions]);

  const todayIso = page?.local_date || fallbackToday || localTodayIsoFallback();
  const draftDateInvalid = Boolean(draftStartDate && draftEndDate && draftStartDate > draftEndDate);
  const activeDraftDatePreset = matchGalleryDatePreset(todayIso, draftStartDate, draftEndDate);
  const dateSummaryLabel = useMemo(
    () => formatGalleryDateRangeLabel(todayIso, startDate, endDate),
    [todayIso, startDate, endDate],
  );

  const applyDateRange = (nextStart: string, nextEnd: string) => {
    if (nextStart && nextEnd && nextStart > nextEnd) return;
    setStartDate(nextStart);
    setEndDate(nextEnd);
    setDraftStartDate(nextStart);
    setDraftEndDate(nextEnd);
  };

  const resetDateRange = () => {
    applyDateRange('', '');
  };

  const handlePageSizeChange = (nextSize: number) => {
    if (!isGalleryPageSize(nextSize) || nextSize === pageSize) return;
    saveGalleryPageSize(nextSize);
    setPageSize(nextSize);
  };

  const handleJumpSubmit = (event: React.FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    const parsed = Number.parseInt(jumpInput.trim(), 10);
    if (!Number.isFinite(parsed)) return;
    const clamped = clampGalleryPage(parsed, totalItems, pageSize);
    setJumpInput('');
    if (clamped !== currentPage) {
      setCurrentPage(clamped, { scrollTop: true });
    }
  };

  const rangeStart = totalItems > 0 && visible.length > 0 ? (currentPage - 1) * pageSize + 1 : 0;
  const rangeEnd = rangeStart > 0 ? Math.min(totalItems, (currentPage - 1) * pageSize + visible.length) : 0;
  const paginationTokens = useMemo(
    () => buildPaginationTokens(currentPage, totalPages),
    [currentPage, totalPages],
  );

  const activeWorkflowTitle = useMemo(() => {
    if (!workflowFilter) return '';
    return page?.workflow_counts?.find((wf) => wf.workflow_key === workflowFilter)?.workflow_title || workflowFilter;
  }, [page?.workflow_counts, workflowFilter]);

  const activeSecondaryFilterCount =
    (isDateFiltered ? 1 : 0) + (workflowFilter ? 1 : 0) + (isOriginFiltered ? 1 : 0) + (subfolder ? 1 : 0);

  const driveTooltip = page?.connected
    ? `直读 Google Drive native-comfy/output/${page.account_alias ? `（${page.account_alias}）` : ''}`
    : '直读 Google Drive 原生作品目录';

  const renderDateRangeBody = (opts: { closeOnApply?: boolean } = {}) => {
    const dirty = draftStartDate !== startDate || draftEndDate !== endDate;
    return (
      <>
        <div className={styles.cuDateInputsRow}>
          <label className={styles.cuDateField}>
            <span>起始日期</span>
            <input
              type="date"
              aria-label="起始日期"
              value={draftStartDate}
              max={draftEndDate || undefined}
              onChange={(event) => setDraftStartDate(event.target.value)}
            />
          </label>
          <span className={styles.cuDateTil} aria-hidden>~</span>
          <label className={styles.cuDateField}>
            <span>终止日期</span>
            <input
              type="date"
              aria-label="终止日期"
              value={draftEndDate}
              min={draftStartDate || undefined}
              onChange={(event) => setDraftEndDate(event.target.value)}
            />
          </label>
        </div>

        {draftDateInvalid && <p className={styles.cuDateError} role="alert">起始日期不能晚于终止日期</p>}

        <div className={styles.cuPresetRow} role="group" aria-label="快捷日期范围">
          {GALLERY_DATE_PRESETS.map((preset) => {
            const range = galleryDatePresetRange(todayIso, preset.key);
            const active = activeDraftDatePreset === preset.key;
            return (
              <button
                key={preset.key}
                type="button"
                className={styles.cuPresetChip}
                data-active={active}
                aria-pressed={active}
                onClick={() => {
                  applyDateRange(range.start, range.end);
                  if (opts.closeOnApply) setDateMenuOpen(false);
                }}
              >
                {preset.label}
              </button>
            );
          })}
        </div>

        <div className={styles.cuDatePopoverFoot}>
          <button
            type="button"
            className="button ghost small"
            disabled={!isDateFiltered && !draftStartDate && !draftEndDate}
            onClick={() => {
              resetDateRange();
              if (opts.closeOnApply) setDateMenuOpen(false);
            }}
          >
            全部日期
          </button>
          <button
            type="button"
            className="button small"
            disabled={draftDateInvalid || (!opts.closeOnApply && !dirty)}
            onClick={() => {
              applyDateRange(draftStartDate, draftEndDate);
              if (opts.closeOnApply) setDateMenuOpen(false);
            }}
          >
            确认
          </button>
        </div>
      </>
    );
  };

  const renderOriginChecklist = () => (
    <div className={styles.originMultiList} role="group" aria-label="生成来源多选">
      {visibleOriginOptions.map((opt) => {
        const checked = selectedOrigins.includes(opt.key);
        const count = page?.origin_counts?.[opt.key];
        const isOnlyThis = selectedOrigins.length === 1 && selectedOrigins[0] === opt.key;
        return (
          <div className={styles.originMultiRow} key={opt.key}>
            <button
              type="button"
              className={styles.originMultiCheckBtn}
              role="checkbox"
              aria-checked={checked}
              onClick={() => toggleOrigin(opt.key)}
            >
              <span className={styles.originMultiBox} data-checked={checked} aria-hidden>
                {checked && <Check size={11} strokeWidth={2.8} />}
              </span>
              <span className={styles.originMultiName}>{opt.label}</span>
              {typeof count === 'number' && <span className={styles.originMultiCount}>{count}</span>}
            </button>
            {!isOnlyThis && (
              <button
                type="button"
                className={styles.originMultiOnlyBtn}
                onClick={() => selectOnlyOrigin(opt.key)}
                title={`仅查看「${opt.label}」`}
              >
                仅看
              </button>
            )}
          </div>
        );
      })}
    </div>
  );

  const chip = (value: Filter, label: string, icon?: React.ReactNode) => (
    <button type="button" className={styles.chip} data-active={filter === value} onClick={() => setFilter(value)}>
      {icon}{label}
    </button>
  );

  return (
    <div ref={topRef} className={`${styles.stack} ${styles.nativeGalleryStack}`} data-batch-mode={batchMode}>
      <div className={`${styles.pageTitle} ${styles.nativeGalleryHeader}`}>
        <h2 title={driveTooltip}>
          <ImageIcon size={19} strokeWidth={1.6} aria-hidden />
          原生作品
          {page?.connected && <span className="pill">{page.total}</span>}
          {page?.connected && typeof page.filtered_total_bytes === 'number' && page.filtered_total_bytes > 0 && (
            <span className="pill muted" title={`Drive 原生作品总占用 ${bytesLabel(page.drive_total_bytes)}`}>
              {bytesLabel(page.filtered_total_bytes)}
            </span>
          )}
          {backgroundSyncing && !loading && (
            <span className={`pill muted ${styles.nativeSyncBadgeDesktop}`}>后台同步中…</span>
          )}
        </h2>
        <div className={`${styles.titleActions} ${styles.nativeGalleryActions}`}>
          {onOpenStorageGovernance && page?.connected && (
            <button
              type="button"
              className={`button ghost small ${styles.nativeActionIconBtn}`}
              title="前往设置中的 Google Drive 空间治理中心"
              onClick={onOpenStorageGovernance}
            >
              <HardDrive size={14} aria-hidden />
              <span className={styles.nativeActionLabelMobileHide}>空间治理</span>
            </button>
          )}
          <button
            type="button"
            className={`button secondary small ${styles.nativeActionIconBtn}`}
            disabled={loading}
            aria-label={loading ? '读取中' : '刷新 Drive'}
            title={backgroundSyncing ? `后台同步中 · ${driveTooltip}` : `刷新 Drive（${driveTooltip}）`}
            onClick={() => void load({ refresh: true, page: currentPage })}
          >
            <RefreshCw size={14} className={loading || backgroundSyncing ? styles.spin : undefined} aria-hidden />
            <span className={styles.nativeActionLabelMobileHide}>{loading ? '读取中…' : '刷新'}</span>
          </button>
          {page?.connected && (
            <button
              type="button"
              className={`button secondary small ${styles.nativeActionIconBtn}`}
              disabled={backfillingAttribution || loading}
              aria-label={backfillingAttribution ? '扫描中' : '同步来源'}
              title="按分片扫描历史 PNG 的 ComfyUI 元数据，补全作品来源工作流与工作流封面"
              onClick={() => void handleBackfillAttribution()}
            >
              {backfillingAttribution ? (
                <Loader2 size={14} className={styles.spin} aria-hidden />
              ) : (
                <Sparkles size={14} aria-hidden />
              )}
              <span className={styles.nativeActionLabelMobileHide}>{backfillingAttribution ? '扫描中…' : '同步来源'}</span>
            </button>
          )}
          {(onBatchDelete || onBatchDownload) && visible.length > 0 && (
            <button
              type="button"
              className={`button small ${batchMode ? '' : 'secondary'}`}
              onClick={() => (batchMode ? exitBatchMode() : setBatchMode(true))}
            >
              {batchMode ? (
                <>
                  <X size={14} aria-hidden />
                  <span className={styles.nativeActionLabelMobileHide}>完成管理</span>
                  <span className={styles.nativeActionLabelMobileOnly}>完成</span>
                </>
              ) : (
                <>
                  <CheckSquare size={14} aria-hidden />
                  <span className={styles.nativeActionLabelMobileHide}>批量管理</span>
                  <span className={styles.nativeActionLabelMobileOnly}>管理</span>
                </>
              )}
            </button>
          )}
        </div>
      </div>

      {error && <p className="status error" role="alert">{error}</p>}

      {batchMode && (onBatchDelete || onBatchDownload) && (
        <div className={`${styles.cleanupBar} ${styles.galleryBatchBar}`} role="toolbar" aria-label="批量管理原生作品">
          <div className={styles.batchSelectRow}>
            <strong>已选 {activeCheckedIds.length} 件</strong>
            <div className={styles.batchQuickPicks}>
              <button
                type="button"
                className="button secondary small"
                onClick={() => setCheckedIds(new Set(visible.map((a) => a.id)))}
              >
                全选本页 ({visible.length})
              </button>
              <button
                type="button"
                className="button secondary small"
                onClick={() => setCheckedIds(new Set(visible.filter((a) => !a.favorite).map((a) => a.id)))}
              >
                本页未收藏 ({visible.filter((a) => !a.favorite).length})
              </button>
              <button
                type="button"
                className="button ghost small"
                disabled={!activeCheckedIds.length}
                onClick={() => setCheckedIds(new Set())}
              >
                清空
              </button>
            </div>
          </div>
          <div className={styles.batchDesktopActions}>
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
            {showTrainTab && (
              <button
                type="button"
                className="button secondary small"
                disabled={!activeCheckedIds.length}
                onClick={() => setDatasetImportOpen(true)}
              >
                <Database size={14} aria-hidden />加入数据集 ({activeCheckedIds.length})
              </button>
            )}
            <button
              type="button"
              className="button secondary small"
              disabled={!activeCheckedIds.length}
              onClick={() => setImgbedBatchAction('upload')}
            >
              <CloudUpload size={14} aria-hidden />上传图床 ({checkedUploadableCount})
            </button>
            <button
              type="button"
              className="button secondary small"
              disabled={checkedUploadedCount === 0}
              onClick={() => setImgbedBatchAction('delete')}
            >
              <CloudOff size={14} aria-hidden />移出图床 ({checkedUploadedCount})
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
                <Trash2 size={14} aria-hidden />回收站 ({activeCheckedIds.length})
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
          <div className={styles.mobileSearchRow}>
            <label className={styles.searchBox}>
              <Search size={16} strokeWidth={1.6} aria-hidden />
              <input
                aria-label="搜索原生作品"
                placeholder="搜索文件名、目录、工作流…"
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
            <button
              type="button"
              className={styles.mobileFilterTrigger}
              data-active={mobileFiltersOpen || activeSecondaryFilterCount > 0}
              aria-expanded={mobileFiltersOpen}
              aria-label="展开筛选条件"
              onClick={() => setMobileFiltersOpen((v) => !v)}
            >
              <SlidersHorizontal size={15} strokeWidth={1.8} aria-hidden />
              <span>筛选</span>
              {activeSecondaryFilterCount > 0 && (
                <span className={styles.mobileFilterBadge}>{activeSecondaryFilterCount}</span>
              )}
            </button>
          </div>

          <div className={styles.filterBar}>
            <div className={`${styles.chipRow} ${styles.mobileChipScroll}`}>
              {chip('all', '全部')}
              {chip('image', '图片')}
              {chip('video', '视频')}
              {chip('favorite', '收藏', <Star size={13} strokeWidth={1.8} aria-hidden />)}
              {chip('unfavorited', '未收藏')}
              {chip('imgbed', '已上云', <Cloud size={13} strokeWidth={1.8} aria-hidden />)}
            </div>
            <div className={`${styles.filterRight} ${styles.mobileCollapsibleFilters}`} data-open={mobileFiltersOpen}>
              <label className={`small muted ${styles.filterSelectWrap}`}>
                <Cloud size={13} aria-hidden />
                <select
                  aria-label="按存储位置筛选"
                  className={styles.miniSelect}
                  value={storageFilter}
                  onChange={(e) => {
                    const v = e.target.value;
                    setStorageFilter(v === 'on_drive' || v === 'offloaded' ? v : 'all');
                  }}
                >
                  <option value="all">全部存储</option>
                  <option value="on_drive">在 Google Drive</option>
                  <option value="offloaded">
                    仅图床托管{page?.offloaded_count ? ` (${page.offloaded_count})` : ''}
                  </option>
                </select>
              </label>
              <label className={`small muted ${styles.filterSelectWrap}`}>
                <ArrowDownWideNarrow size={13} aria-hidden />
                <select
                  aria-label="作品排序方式"
                  className={styles.miniSelect}
                  value={sort}
                  onChange={(e) => setSort(e.target.value === 'largest' ? 'largest' : 'newest')}
                >
                  <option value="newest">最新优先</option>
                  <option value="largest">按体积从大到小</option>
                </select>
              </label>
              <div className={`${styles.mobileOnlyFilterBlock} ${styles.galleryMobileDateBlock}`}>
                <div className={styles.originMultiHead}>
                  <span>日期范围</span>
                  {isDateFiltered && (
                    <button type="button" className={styles.originMultiReset} onClick={resetDateRange}>
                      全部日期
                    </button>
                  )}
                </div>
                {renderDateRangeBody({ closeOnApply: false })}
              </div>

              <div className={styles.mobileOnlyFilterBlock}>
                <div className={styles.originMultiHead}>
                  <span>来源（多选）</span>
                  {isOriginFiltered && (
                    <button type="button" className={styles.originMultiReset} onClick={resetOrigins}>
                      全选
                    </button>
                  )}
                </div>
                {renderOriginChecklist()}
              </div>

              <div className={`${styles.cuDatePickerWrap} ${styles.galleryDateDesktopWrap}`} ref={dateMenuRef}>
                <button
                  type="button"
                  className={styles.originMultiTrigger}
                  data-active={isDateFiltered}
                  aria-haspopup="dialog"
                  aria-expanded={dateMenuOpen}
                  aria-label="按日期范围筛选作品"
                  onClick={() => setDateMenuOpen((v) => !v)}
                >
                  <Calendar size={13} aria-hidden />
                  <span>{dateSummaryLabel}</span>
                  <ChevronDown size={13} aria-hidden />
                </button>
                {dateMenuOpen && (
                  <div className={`${styles.cuDatePopover} ${styles.galleryDatePopover}`} role="dialog" aria-label="选择作品日期范围">
                    {renderDateRangeBody({ closeOnApply: true })}
                  </div>
                )}
              </div>

              {Boolean(page?.workflow_counts?.length || workflowFilter) && (
                <label className={`small muted ${styles.filterSelectWrap}`}>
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

              <div className={`${styles.originMultiWrap} ${styles.originMultiDesktopWrap}`} ref={originMenuRef}>
                <button
                  type="button"
                  className={styles.originMultiTrigger}
                  data-active={isOriginFiltered}
                  aria-haspopup="dialog"
                  aria-expanded={originMenuOpen}
                  aria-label="按生成来源筛选（多选）"
                  onClick={() => setOriginMenuOpen((v) => !v)}
                >
                  <Globe size={13} aria-hidden />
                  <span>{originSummaryLabel}</span>
                  <ChevronDown size={13} aria-hidden />
                </button>
                {originMenuOpen && (
                  <div className={styles.originMultiPopover} role="dialog" aria-label="生成来源多选">
                    <div className={styles.originMultiHead}>
                      <span>生成来源（多选）</span>
                      {isOriginFiltered && (
                        <button type="button" className={styles.originMultiReset} onClick={resetOrigins}>
                          全选
                        </button>
                      )}
                    </div>
                    {renderOriginChecklist()}
                  </div>
                )}
              </div>

              {Boolean(page?.subfolders?.length) && (
                <label className={`small muted ${styles.filterSelectWrap}`}>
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

          {!mobileFiltersOpen && activeSecondaryFilterCount > 0 && (
            <div className={styles.mobileActiveFilters} aria-label="已启用的筛选条件">
              {isDateFiltered && (
                <button
                  type="button"
                  className={styles.activeFilterPill}
                  onClick={resetDateRange}
                  title="点击清除日期筛选"
                >
                  <Calendar size={11} aria-hidden />
                  <span>{dateSummaryLabel}</span>
                  <X size={11} aria-hidden />
                </button>
              )}
              {isOriginFiltered && (
                <button
                  type="button"
                  className={styles.activeFilterPill}
                  onClick={resetOrigins}
                  title="点击恢复全部来源"
                >
                  <Globe size={11} aria-hidden />
                  <span>{originSummaryLabel}</span>
                  <X size={11} aria-hidden />
                </button>
              )}
              {workflowFilter && (
                <button
                  type="button"
                  className={styles.activeFilterPill}
                  onClick={() => setWorkflowFilter('')}
                  title="点击清除工作流筛选"
                >
                  <Workflow size={11} aria-hidden />
                  <span>{activeWorkflowTitle}</span>
                  <X size={11} aria-hidden />
                </button>
              )}
              {subfolder && (
                <button
                  type="button"
                  className={styles.activeFilterPill}
                  onClick={() => setSubfolder('')}
                  title="点击清除目录筛选"
                >
                  <Folder size={11} aria-hidden />
                  <span>{subfolder}</span>
                  <X size={11} aria-hidden />
                </button>
              )}
              <button
                type="button"
                className={styles.activeFilterReset}
                onClick={() => {
                  resetDateRange();
                  resetOrigins();
                  setWorkflowFilter('');
                  setSubfolder('');
                }}
              >
                清除
              </button>
            </div>
          )}

          {page?.connected && totalItems > 0 && (
            <div className={styles.galleryTopPagerBar} aria-label="作品分页概览">
              <span className="muted small">
                {rangeStart > 0
                  ? `第 ${rangeStart}–${rangeEnd} 项 · 共 ${totalItems} 件`
                  : `共 ${totalItems} 件`}
              </span>
              {totalPages > 1 && (
                <div className={styles.galleryCompactPager} role="navigation" aria-label="快捷翻页">
                  <button
                    type="button"
                    className={`button secondary small ${styles.galleryPageIconBtn}`}
                    disabled={loading || currentPage <= 1}
                    aria-label="上一页"
                    title="上一页"
                    onClick={() => setCurrentPage(currentPage - 1, { scrollTop: true })}
                  >
                    <ChevronLeft size={14} aria-hidden />
                  </button>
                  <span className={styles.galleryCompactPageInfo} aria-live="polite">
                    {currentPage} / {totalPages}
                  </span>
                  <button
                    type="button"
                    className={`button secondary small ${styles.galleryPageIconBtn}`}
                    disabled={loading || currentPage >= totalPages}
                    aria-label="下一页"
                    title="下一页"
                    onClick={() => setCurrentPage(currentPage + 1, { scrollTop: true })}
                  >
                    <ChevronRight size={14} aria-hidden />
                  </button>
                </div>
              )}
            </div>
          )}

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
                const encBadge = describeEncryptionBadge(asset);
                const unreadableEncrypted = Boolean(asset.encrypted && asset.readable === false);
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
                          onOpen(asset, visible, pageMeta);
                        }}
                      >
                        {isVideo && thumbBroken && !unreadableEncrypted ? (
                          <video src={asset.content_url} preload="metadata" muted playsInline aria-label={asset.filename} />
                        ) : (
                          <img
                            loading="lazy"
                            decoding="async"
                            src={thumbBroken && !unreadableEncrypted ? asset.content_url : asset.thumbnail_url}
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
                      {asset.storage_state === 'drive_offloaded' ? (
                        <span
                          className={styles.tileCloudBadge}
                          title={
                            asset.offload_upload_mode === 'stripped'
                              ? '仅图床托管（去元数据副本，不含工作流元数据）'
                              : '仅图床托管（Drive 原图已释放，可随时拉回）'
                          }
                        >
                          <Cloud size={11} strokeWidth={2} aria-hidden />
                          仅图床托管{asset.offload_upload_mode === 'stripped' ? ' · 无工作流副本' : ''}
                        </span>
                      ) : asset.imgbed?.remote_id ? (
                        <span
                          className={styles.tileCloudBadge}
                          title={`已上传图床：/${asset.imgbed.folder || ''}`}
                        >
                          <Cloud size={11} strokeWidth={2} aria-hidden />
                          已上云
                        </span>
                      ) : null}
                      {encBadge && (
                        <span
                          className={styles.tileEncBadge}
                          data-tone={encBadge.tone}
                          title={encBadge.title}
                        >
                          {encBadge.kind === 'missing_key' ? (
                            <KeyRound size={10} strokeWidth={2} aria-hidden />
                          ) : encBadge.kind === 'encrypted' ? (
                            <Lock size={10} strokeWidth={2} aria-hidden />
                          ) : (
                            <AlertTriangle size={10} strokeWidth={2} aria-hidden />
                          )}
                          {encBadge.shortLabel}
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
                        {!isVideo && !unreadableEncrypted && (
                          <button
                            type="button"
                            className={styles.starBtn}
                            data-on={Boolean(asset.imgbed?.remote_id)}
                            aria-label={asset.imgbed?.remote_id ? '图床管理（已上云）' : '上传到图床'}
                            title={
                              asset.imgbed?.remote_id
                                ? '图床管理（已上云）'
                                : asset.encrypted
                                  ? '上传到图床（需明文外发二次确认）'
                                  : '上传到图床'
                            }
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

          {page?.connected && totalItems > 0 && (
            <nav className={styles.galleryPaginationBar} aria-label="作品分页导航">
              <div className={styles.galleryPaginationMeta}>
                <span className="muted small">
                  {rangeStart > 0
                    ? `第 ${rangeStart}–${rangeEnd} 项 / 共 ${totalItems} 件`
                    : `共 ${totalItems} 件`}
                </span>
                <label className={`small muted ${styles.galleryPageSizeLabel}`}>
                  <span>每页</span>
                  <select
                    aria-label="每页显示数量"
                    className={styles.miniSelect}
                    value={pageSize}
                    onChange={(event) => handlePageSizeChange(Number.parseInt(event.target.value, 10))}
                  >
                    {GALLERY_PAGE_SIZE_OPTIONS.map((opt) => (
                      <option key={opt} value={opt}>{opt} 件</option>
                    ))}
                  </select>
                </label>
              </div>

              {totalPages > 1 && (
                <div className={styles.galleryPaginationControls}>
                  <button
                    type="button"
                    className="button secondary small"
                    disabled={loading || currentPage <= 1}
                    onClick={() => setCurrentPage(currentPage - 1, { scrollTop: true })}
                  >
                    <ChevronLeft size={14} aria-hidden />
                    <span>上一页</span>
                  </button>

                  <div className={styles.galleryPageNumbers}>
                    {paginationTokens.map((token) =>
                      typeof token === 'number' ? (
                        <button
                          key={token}
                          type="button"
                          className={styles.galleryPageNumBtn}
                          data-active={token === currentPage}
                          aria-current={token === currentPage ? 'page' : undefined}
                          disabled={loading}
                          onClick={() => {
                            if (token !== currentPage) setCurrentPage(token, { scrollTop: true });
                          }}
                        >
                          {token}
                        </button>
                      ) : (
                        <span key={token} className={styles.galleryPageEllipsis} aria-hidden>…</span>
                      ),
                    )}
                  </div>

                  <span className={styles.galleryMobilePageIndicator} aria-live="polite">
                    第 {currentPage} / {totalPages} 页
                  </span>

                  <button
                    type="button"
                    className="button secondary small"
                    disabled={loading || currentPage >= totalPages}
                    onClick={() => setCurrentPage(currentPage + 1, { scrollTop: true })}
                  >
                    <span>下一页</span>
                    <ChevronRight size={14} aria-hidden />
                  </button>

                  <form className={styles.galleryJumpForm} onSubmit={handleJumpSubmit}>
                    <label className={styles.galleryJumpLabel}>
                      <span className="muted small">跳至</span>
                      <input
                        type="number"
                        min={1}
                        max={totalPages}
                        inputMode="numeric"
                        aria-label="跳转到指定页码"
                        placeholder={String(currentPage)}
                        value={jumpInput}
                        onChange={(event) => setJumpInput(event.target.value)}
                      />
                      <span className="muted small">页</span>
                    </label>
                    <button
                      type="submit"
                      className="button secondary small"
                      disabled={loading || !jumpInput.trim()}
                    >
                      跳转
                    </button>
                  </form>
                </div>
              )}
            </nav>
          )}
        </>
      )}

      {batchMode && (onBatchDelete || onBatchDownload) && (
        <div className={styles.mobileBatchDock} role="toolbar" aria-label="移动端批量操作">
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
          {showTrainTab && (
            <button
              type="button"
              className="button secondary small"
              disabled={!activeCheckedIds.length}
              onClick={() => setDatasetImportOpen(true)}
            >
              <Database size={14} aria-hidden />数据集 ({activeCheckedIds.length})
            </button>
          )}
          <button
            type="button"
            className="button secondary small"
            disabled={!activeCheckedIds.length}
            onClick={() => setImgbedBatchAction('upload')}
          >
            <CloudUpload size={14} aria-hidden />图床 ({checkedUploadableCount})
          </button>
          {checkedUploadedCount > 0 && (
            <button
              type="button"
              className="button secondary small"
              onClick={() => setImgbedBatchAction('delete')}
            >
              <CloudOff size={14} aria-hidden />删云 ({checkedUploadedCount})
            </button>
          )}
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
              <Trash2 size={14} aria-hidden />删除 ({activeCheckedIds.length})
            </button>
          )}
        </div>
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

      {showTrainTab && (
        <GalleryImportDatasetModal
          open={datasetImportOpen}
          fileIds={activeCheckedIds}
          onClose={() => setDatasetImportOpen(false)}
          onImported={(summary) => {
            onToast?.(summary, 'success');
            setCheckedIds(new Set());
            setBatchMode(false);
          }}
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
