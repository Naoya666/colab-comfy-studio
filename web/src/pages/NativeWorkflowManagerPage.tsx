import { Suspense, lazy, useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  AlertTriangle,
  ChevronLeft,
  ChevronRight,
  Cloud,
  FolderOpen,
  KeyRound,
  LayoutGrid,
  Link2,
  List,
  Loader2,
  Lock,
  MoreHorizontal,
  Puzzle,
  RefreshCw,
  Search,
  SlidersHorizontal,
  Sparkles,
  Star,
  Tag,
  Upload,
  X,
} from 'lucide-react';
import { describeEncryptionBadge } from '../lib/drive-encryption-api';
import { apiMessage, backfillNativeOutputAttributions } from '../lib/gpu-api';
import {
  formatRelativePreparedAt,
  type WorkflowFilterCategory,
  type WorkflowSortMode,
} from '../lib/native-model-prep';
import type { WorkspaceOverview, WorkspaceWorkflowItem } from '../lib/native-workspace';
import type { PendingWorkflowDependencyInspect } from '../lib/model-library';
import {
  exportNativeWorkflowTavern,
  getNativeWorkflowContent,
  getNativeWorkspaceOverview,
  nativeCoverInitial,
  nativeCoverTone,
  nativeWorkflowCoverUrl,
  nativeWorkflowPrefKey,
  nativeWorkflowPrefSource,
  nativeWorkflowTitle,
  patchNativeWorkflowPrefs,
  peekCachedWorkspaceOverview,
  runNativeWorkspaceWorkflowAction,
  type NativeWorkflowImportResponse,
  type PendingNativeWorkflowImport,
} from '../lib/native-workflows-api';
import { ConfirmDialog, type ToastItem } from '../components/Feedback';
import { NativePresetLibraryModal } from '../components/NativePresetLibraryModal';
import {
  NativeWorkflowDetailDrawer,
  type WorkflowDetailDrawerTab,
} from '../components/NativeWorkflowDetailDrawer';
import {
  NativeWorkflowCategoryModal,
  NativeWorkflowImportModal,
} from '../components/NativeWorkflowModals';
import type { WorkflowGraphPreviewData } from '../components/WorkflowGraphPreview';
import orgStyles from '../components/WorkflowOrganizer.module.css';
import styles from '../gpu.module.css';

const WorkflowGraphPreview = lazy(() =>
  import('../components/WorkflowGraphPreview').then((m) => ({ default: m.WorkflowGraphPreview })),
);

type BucketFilter = 'active' | 'archived' | 'hidden';
type CapabilityFilter = 'all' | 'runnable' | 'canvas_only' | 'pure_api';
type ViewMode = 'grid' | 'list';

const PAGE_SIZE_STORAGE_KEY = 'studio-native-workflow-page-size-v1';
const VIEW_MODE_STORAGE_KEY = 'studio-native-workflow-view-mode-v1';
const PAGE_SIZE_OPTIONS = [12, 20, 36, 48] as const;

function readStoredViewMode(): ViewMode {
  if (typeof window === 'undefined' || typeof window.localStorage === 'undefined') return 'grid';
  try {
    const val = window.localStorage.getItem(VIEW_MODE_STORAGE_KEY);
    return val === 'list' ? 'list' : 'grid';
  } catch {
    return 'grid';
  }
}

function readStoredPageSize(viewMode: ViewMode): number {
  if (typeof window !== 'undefined' && typeof window.localStorage !== 'undefined') {
    try {
      const raw = Number(window.localStorage.getItem(PAGE_SIZE_STORAGE_KEY));
      if (PAGE_SIZE_OPTIONS.includes(raw as (typeof PAGE_SIZE_OPTIONS)[number])) {
        return raw;
      }
    } catch {
      /* ignore */
    }
  }
  return viewMode === 'list' ? 20 : 12;
}

function buildPageNumbers(current: number, total: number): Array<number | 'ellipsis'> {
  if (total <= 7) {
    return Array.from({ length: total }, (_, idx) => idx + 1);
  }
  const pages: Array<number | 'ellipsis'> = [1];
  const start = Math.max(2, current - 1);
  const end = Math.min(total - 1, current + 1);
  if (start > 2) pages.push('ellipsis');
  for (let p = start; p <= end; p += 1) pages.push(p);
  if (end < total - 1) pages.push('ellipsis');
  pages.push(total);
  return pages;
}

export function NativeWorkflowManagerPage({
  adminRole,
  onlineNativeReady,
  pendingImport,
  onConsumePendingImport,
  onInspectWorkflowModels,
  onOpenNative,
  onOpenInCreate,
  onToast,
}: {
  adminRole: boolean;
  onlineNativeReady: boolean;
  pendingImport?: PendingNativeWorkflowImport | null;
  onConsumePendingImport?: () => void;
  onInspectWorkflowModels: (handoff: PendingWorkflowDependencyInspect) => void;
  onOpenNative: () => void;
  onOpenInCreate?: (ref: { source: 'comfy' | 'warmup'; path: string }) => void;
  onToast: (message: string, tone?: ToastItem['tone']) => void;
}) {
  const initialCached = useMemo(() => peekCachedWorkspaceOverview(), []);
  const [overview, setOverview] = useState<WorkspaceOverview | null>(initialCached);
  const [loading, setLoading] = useState(!initialCached);
  const [refreshing, setRefreshing] = useState(false);
  const [bgSyncing, setBgSyncing] = useState(false);
  const [error, setError] = useState('');
  const swrTimerRef = useRef<number | null>(null);

  const [bucket, setBucket] = useState<BucketFilter>('active');
  const [capFilter, setCapFilter] = useState<CapabilityFilter>('all');
  const [categoryFilter, setCategoryFilter] = useState<WorkflowFilterCategory>('__all__');
  const [query, setQuery] = useState('');
  const [sortMode, setSortMode] = useState<WorkflowSortMode>('recent_prep');
  const [viewMode, setViewMode] = useState<ViewMode>(() => readStoredViewMode());
  const [page, setPage] = useState(1);
  const [pageSize, setPageSize] = useState<number>(() => readStoredPageSize(readStoredViewMode()));
  const pageSizeTouchedRef = useRef(false);
  const listTopRef = useRef<HTMLDivElement | null>(null);

  const [drawerTarget, setDrawerTarget] = useState<{ id: string; tab: WorkflowDetailDrawerTab } | null>(null);
  const [showCategoryModal, setShowCategoryModal] = useState(false);
  const [showImportModal, setShowImportModal] = useState(false);
  const [showPresetLibrary, setShowPresetLibrary] = useState(false);
  const [activePendingImport, setActivePendingImport] = useState<PendingNativeWorkflowImport | null>(null);
  const [previewTarget, setPreviewTarget] = useState<WorkspaceWorkflowItem | null>(null);
  const [confirmTrash, setConfirmTrash] = useState<WorkspaceWorkflowItem | null>(null);

  const [busyKey, setBusyKey] = useState('');
  const [inspectingId, setInspectingId] = useState('');
  const [exportingId, setExportingId] = useState('');
  const [exportingTavernId, setExportingTavernId] = useState('');
  const [backfillingCovers, setBackfillingCovers] = useState(false);
  const [moreMenuOpen, setMoreMenuOpen] = useState(false);
  const [filtersOpen, setFiltersOpen] = useState(false);
  const moreMenuRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    if (!moreMenuOpen) return;
    const onPointerDown = (e: PointerEvent) => {
      if (moreMenuRef.current && !moreMenuRef.current.contains(e.target as Node)) {
        setMoreMenuOpen(false);
      }
    };
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setMoreMenuOpen(false);
    };
    window.addEventListener('pointerdown', onPointerDown);
    window.addEventListener('keydown', onKeyDown);
    return () => {
      window.removeEventListener('pointerdown', onPointerDown);
      window.removeEventListener('keydown', onKeyDown);
    };
  }, [moreMenuOpen]);

  const overviewSeqRef = useRef(0);
  const mountedRef = useRef(true);

  const loadOverview = useCallback(async (forceRefresh = false, silentFollowUp = false) => {
    const seq = ++overviewSeqRef.current;
    if (swrTimerRef.current != null) {
      window.clearTimeout(swrTimerRef.current);
      swrTimerRef.current = null;
    }
    if (forceRefresh) setRefreshing(true);
    else if (!silentFollowUp) setLoading((curr) => curr);
    setError('');
    try {
      const data = await getNativeWorkspaceOverview(forceRefresh);
      if (!mountedRef.current || seq !== overviewSeqRef.current) return;
      setOverview(data);
      if (data.cache_refreshing && !forceRefresh && !silentFollowUp) {
        setBgSyncing(true);
        swrTimerRef.current = window.setTimeout(() => {
          swrTimerRef.current = null;
          if (mountedRef.current) {
            void loadOverview(false, true);
          }
        }, 1800);
      } else {
        setBgSyncing(false);
      }
    } catch (cause) {
      if (!mountedRef.current || seq !== overviewSeqRef.current) return;
      setBgSyncing(false);
      if (!silentFollowUp) setError(apiMessage(cause));
    } finally {
      if (mountedRef.current && seq === overviewSeqRef.current) {
        setLoading(false);
        setRefreshing(false);
      }
    }
  }, []);

  useEffect(() => {
    mountedRef.current = true;
    void loadOverview(false);
    return () => {
      mountedRef.current = false;
      overviewSeqRef.current += 1;
      if (swrTimerRef.current != null) {
        window.clearTimeout(swrTimerRef.current);
        swrTimerRef.current = null;
      }
    };
  }, [loadOverview]);

  useEffect(() => {
    if (!pendingImport) return;
    setActivePendingImport(pendingImport);
    setShowImportModal(true);
    onConsumePendingImport?.();
  }, [pendingImport, onConsumePendingImport]);

  const [brokenCovers, setBrokenCovers] = useState<Set<string>>(() => new Set());

  const categories = overview?.workflow_categories || [];

  const activeItems = overview?.workflows?.active || [];
  const warmupItems = overview?.workflows?.warmup || [];
  const archivedItems = overview?.workflows?.archived || [];

  // Warmup API files bound to a canvas workflow are folded into their canvas card;
  // only unbound standalone pure-API workflows appear as independent entries in the unified list.
  const standaloneWarmups = useMemo(
    () => warmupItems.filter((w) => !w.bound_to_canvas_path),
    [warmupItems],
  );

  const unifiedActiveItems = useMemo(
    () => [...activeItems, ...standaloneWarmups].filter((w) => !w.hidden),
    [activeItems, standaloneWarmups],
  );
  const archivedCount = archivedItems.length;
  const hiddenItems = useMemo(
    () => [...activeItems, ...standaloneWarmups].filter((w) => w.hidden),
    [activeItems, standaloneWarmups],
  );

  const bucketItems = useMemo<WorkspaceWorkflowItem[]>(() => {
    if (bucket === 'active') return unifiedActiveItems;
    if (bucket === 'archived') return archivedItems;
    return hiddenItems;
  }, [bucket, unifiedActiveItems, archivedItems, hiddenItems]);

  const capCounts = useMemo(() => {
    let runnable = 0;
    let canvasOnly = 0;
    let pureApi = 0;
    for (const item of bucketItems) {
      if (item.source === 'warmup') {
        runnable += 1;
        pureApi += 1;
      } else if (item.bound_api_exists || item.api_runnable) {
        runnable += 1;
      } else {
        canvasOnly += 1;
      }
    }
    return { runnable, canvasOnly, pureApi };
  }, [bucketItems]);

  const counts = useMemo(() => {
    const byCategory: Record<string, number> = {};
    for (const cat of categories) byCategory[cat] = 0;
    let favorites = 0;
    let uncategorized = 0;
    for (const item of bucketItems) {
      if (item.favorite) favorites += 1;
      if (item.category) {
        byCategory[item.category] = (byCategory[item.category] || 0) + 1;
      } else {
        uncategorized += 1;
      }
    }
    return { total: bucketItems.length, favorites, uncategorized, byCategory };
  }, [bucketItems, categories]);

  const allCountsByCategory = useMemo(() => {
    const map: Record<string, number> = {};
    for (const cat of categories) map[cat] = 0;
    for (const item of [...activeItems, ...standaloneWarmups, ...archivedItems]) {
      if (item.category) map[item.category] = (map[item.category] || 0) + 1;
    }
    return map;
  }, [categories, activeItems, standaloneWarmups, archivedItems]);

  const filteredItems = useMemo(() => {
    const q = query.trim().toLowerCase();
    const list = bucketItems.filter((item) => {
      if (capFilter === 'runnable') {
        if (!(item.source === 'warmup' || item.bound_api_exists || item.api_runnable)) return false;
      } else if (capFilter === 'canvas_only') {
        if (item.source === 'warmup' || item.bound_api_exists || item.api_runnable) return false;
      } else if (capFilter === 'pure_api') {
        if (item.source !== 'warmup') return false;
      }
      if (categoryFilter === '__favorites__') {
        if (!item.favorite) return false;
      } else if (categoryFilter === '__uncategorized__') {
        if (item.category) return false;
      } else if (categoryFilter !== '__all__') {
        if (item.category !== categoryFilter) return false;
      }
      if (q) {
        const hay = `${nativeWorkflowTitle(item)} ${item.path} ${item.bound_api_path || ''} ${item.description || ''} ${item.category || ''} ${item.llm_prompt_notes || ''}`.toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    });

    const sorted = [...list];
    sorted.sort((a, b) => {
      if (sortMode === 'recent_prep') {
        const favDiff = (b.favorite ? 1 : 0) - (a.favorite ? 1 : 0);
        if (favDiff !== 0) return favDiff;
        const prepDiff = (b.last_prepared_at || 0) - (a.last_prepared_at || 0);
        if (prepDiff !== 0) return prepDiff;
        const modDiff = (b.modified_at || 0) - (a.modified_at || 0);
        if (modDiff !== 0) return modDiff;
        return nativeWorkflowTitle(a).localeCompare(nativeWorkflowTitle(b), undefined, { numeric: true, sensitivity: 'base' });
      }
      if (sortMode === 'modified') {
        const modDiff = (b.modified_at || 0) - (a.modified_at || 0);
        if (modDiff !== 0) return modDiff;
        return nativeWorkflowTitle(a).localeCompare(nativeWorkflowTitle(b), undefined, { numeric: true, sensitivity: 'base' });
      }
      return nativeWorkflowTitle(a).localeCompare(nativeWorkflowTitle(b), undefined, { numeric: true, sensitivity: 'base' });
    });
    return sorted;
  }, [bucketItems, capFilter, categoryFilter, query, sortMode]);

  const allWorkflowsById = useMemo(() => {
    const map = new Map<string, WorkspaceWorkflowItem>();
    for (const item of [...activeItems, ...standaloneWarmups, ...archivedItems]) {
      map.set(item.id, item);
    }
    return map;
  }, [activeItems, standaloneWarmups, archivedItems]);

  const activeDrawerWorkflow = drawerTarget ? (allWorkflowsById.get(drawerTarget.id) || null) : null;

  const totalPages = Math.max(1, Math.ceil(filteredItems.length / pageSize));
  const safePage = Math.min(page, totalPages);
  const pageStartIdx = (safePage - 1) * pageSize;
  const pagedItems = useMemo(
    () => filteredItems.slice(pageStartIdx, pageStartIdx + pageSize),
    [filteredItems, pageStartIdx, pageSize],
  );
  const pageNumbers = useMemo(() => buildPageNumbers(safePage, totalPages), [safePage, totalPages]);

  useEffect(() => {
    setPage(1);
  }, [bucket, capFilter, categoryFilter, query, sortMode, pageSize]);

  useEffect(() => {
    if (page > totalPages) {
      setPage(totalPages);
    }
  }, [page, totalPages]);

  function handleChangeViewMode(next: ViewMode) {
    setViewMode(next);
    try {
      window.localStorage.setItem(VIEW_MODE_STORAGE_KEY, next);
    } catch {
      /* ignore */
    }
    if (!pageSizeTouchedRef.current) {
      setPageSize(next === 'list' ? 20 : 12);
    }
  }

  function handleChangePageSize(next: number) {
    pageSizeTouchedRef.current = true;
    setPageSize(next);
    try {
      window.localStorage.setItem(PAGE_SIZE_STORAGE_KEY, String(next));
    } catch {
      /* ignore */
    }
  }

  function handleGoToPage(nextPage: number) {
    const clamped = Math.max(1, Math.min(totalPages, nextPage));
    if (clamped === safePage) return;
    setPage(clamped);
    listTopRef.current?.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
  }

  async function toggleFavorite(wf: WorkspaceWorkflowItem) {
    const key = nativeWorkflowPrefKey(wf);
    setBusyKey(`fav:${key}`);
    try {
      const next = !wf.favorite;
      await patchNativeWorkflowPrefs({
        items: [{ source: nativeWorkflowPrefSource(wf.source), path: wf.path, favorite: next }],
      });
      await loadOverview(false);
      onToast(next ? `已收藏「${nativeWorkflowTitle(wf)}」` : `已取消收藏「${nativeWorkflowTitle(wf)}」`, 'info');
    } catch (cause) {
      onToast(apiMessage(cause), 'error');
    } finally {
      setBusyKey('');
    }
  }

  async function toggleHidden(wf: WorkspaceWorkflowItem) {
    const key = nativeWorkflowPrefKey(wf);
    setBusyKey(`hide:${key}`);
    try {
      const next = !wf.hidden;
      await patchNativeWorkflowPrefs({
        items: [{ source: nativeWorkflowPrefSource(wf.source), path: wf.path, hidden: next }],
      });
      await loadOverview(false);
      onToast(next ? `已隐藏「${nativeWorkflowTitle(wf)}」` : `已恢复显示「${nativeWorkflowTitle(wf)}」`, 'info');
    } catch (cause) {
      onToast(apiMessage(cause), 'error');
    } finally {
      setBusyKey('');
    }
  }

  async function handleExportJson(wf: WorkspaceWorkflowItem) {
    if (wf.source === 'studio_db') return;
    setExportingId(wf.id);
    try {
      const res = await getNativeWorkflowContent(wf.source, wf.path);
      const blob = new Blob([JSON.stringify(res.workflow, null, 2)], { type: 'application/json;charset=utf-8' });
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = wf.path.split('/').pop() || 'workflow.json';
      a.click();
      window.setTimeout(() => URL.revokeObjectURL(url), 1000);
      onToast(`已导出 ${wf.path}`, 'success');
    } catch (cause) {
      onToast(`导出失败：${apiMessage(cause)}`, 'error');
    } finally {
      setExportingId('');
    }
  }

  async function handleInspectModels(wf: WorkspaceWorkflowItem) {
    if (wf.source === 'studio_db') return;
    setInspectingId(wf.id);
    try {
      const res = await getNativeWorkflowContent(wf.source, wf.path);
      const handoff: PendingWorkflowDependencyInspect = {
        label: nativeWorkflowTitle(wf),
        payload: res.workflow,
      };
      onInspectWorkflowModels(handoff);
    } catch (cause) {
      onToast(`读取工作流内容失败：${apiMessage(cause)}`, 'error');
    } finally {
      setInspectingId('');
    }
  }

  async function handleExportTavern(wf: WorkspaceWorkflowItem) {
    if (wf.source !== 'comfy' && wf.source !== 'warmup') return;
    setExportingTavernId(wf.id);
    try {
      const res = await exportNativeWorkflowTavern(wf.source, wf.path, true);
      const blob = new Blob([JSON.stringify(res.template, null, 2)], { type: 'application/json' });
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = res.filename || `${nativeWorkflowTitle(wf)}.tavern.json`;
      document.body.appendChild(a);
      a.click();
      a.remove();
      window.setTimeout(() => URL.revokeObjectURL(url), 1000);
      const replacedNote = res.replaced.length > 0
        ? `（已注入占位符：${res.replaced.join('、')}）`
        : '（未检测到可自动替换的提示词/尺寸字段，已导出原 API 图）';
      onToast(`已导出酒馆模板「${a.download}」${replacedNote}`, 'success');
    } catch (cause) {
      onToast(apiMessage(cause), 'error');
    } finally {
      setExportingTavernId('');
    }
  }

  async function handleWorkspaceAction(wf: WorkspaceWorkflowItem, action: 'archive' | 'restore' | 'trash') {
    setBusyKey(`act:${wf.id}`);
    try {
      await runNativeWorkspaceWorkflowAction({
        action,
        items: [{ source: wf.source, path: wf.path }],
      });
      await loadOverview(true);
      const verb = action === 'archive' ? '已归档' : action === 'restore' ? '已恢复至活跃画布' : '已移至 Drive 回收站';
      onToast(`${verb}「${nativeWorkflowTitle(wf)}」`, 'success');
      if (drawerTarget?.id === wf.id) setDrawerTarget(null);
    } catch (cause) {
      onToast(apiMessage(cause), 'error');
    } finally {
      setBusyKey('');
    }
  }

  const loadGraphPreview = useCallback(async (): Promise<WorkflowGraphPreviewData> => {
    if (!previewTarget || previewTarget.source === 'studio_db') {
      throw new Error('不支持预览该工作流');
    }
    const res = await getNativeWorkflowContent(previewTarget.source, previewTarget.path);
    return {
      workflow_key: nativeWorkflowTitle(previewTarget),
      workflow_version: res.source_origin === 'live_comfy' ? '在线' : previewTarget.source,
      description: previewTarget.description || `${previewTarget.path} · ${previewTarget.node_count} 个节点`,
      published: true,
      ui_graph: res.is_ui_graph ? res.workflow : undefined,
      api_graph: res.is_api_graph ? res.workflow : undefined,
    };
  }, [previewTarget]);

  const offlineWritable = Boolean(overview?.offline_writable);
  const driveConnected = Boolean(overview?.drive_connected);

  async function handleBackfillCovers() {
    if (backfillingCovers || !driveConnected) return;
    setBackfillingCovers(true);
    try {
      const res = await backfillNativeOutputAttributions({ max_scan: 300 });
      await loadOverview(true);
      const parts: string[] = [];
      if (res.scanned > 0) parts.push(`扫描 ${res.scanned} 张历史作品`);
      if (res.matched > 0) parts.push(`匹配 ${res.matched} 张`);
      if (res.covers_assigned > 0) parts.push(`自动补全 ${res.covers_assigned} 个工作流封面`);
      if (!parts.length) {
        parts.push(
          res.skipped_already_scanned > 0
            ? `已扫描完所有 ${res.skipped_already_scanned} 张历史 PNG，暂无新的可补全封面`
            : '未发现可匹配的历史 PNG 作品',
        );
      }
      if (res.has_more) parts.push('仍有剩余历史作品，可再次点击继续扫描');
      onToast(parts.join('，'), res.covers_assigned > 0 || res.matched > 0 ? 'success' : 'info');
    } catch (cause) {
      onToast(apiMessage(cause), 'error');
    } finally {
      setBackfillingCovers(false);
    }
  }

  function renderWorkflowCard(wf: WorkspaceWorkflowItem) {
    const title = nativeWorkflowTitle(wf);
    const coverUrl = wf.cover_asset_id && !brokenCovers.has(wf.cover_asset_id)
      ? nativeWorkflowCoverUrl(wf.cover_asset_id, true)
      : null;
    const tone = nativeCoverTone(wf.category, wf.path);
    const initial = nativeCoverInitial(title, wf.category);
    const isSelected = drawerTarget?.id === wf.id;
    const prefKey = nativeWorkflowPrefKey(wf);
    const isRowBusy = busyKey === `fav:${prefKey}` || busyKey === `hide:${prefKey}` || busyKey === `act:${wf.id}`;
    const isRunnable = wf.source === 'warmup' || Boolean(wf.bound_api_exists) || Boolean(wf.api_runnable);
    const canBind = wf.source === 'comfy' && adminRole;
    const encBadge = describeEncryptionBadge(wf);

    return (
      <article
        key={wf.id}
        className={orgStyles.wfTile}
        data-on={isSelected}
        data-hidden={Boolean(wf.hidden)}
      >
        <div className={orgStyles.wfTileRow}>
          <div
            role="button"
            tabIndex={0}
            className={orgStyles.wfSelectBtn}
            aria-label={`打开工作流「${title}」详情与管理`}
            onClick={() => setDrawerTarget({ id: wf.id, tab: 'overview' })}
            onKeyDown={(e) => {
              if (e.target !== e.currentTarget) return;
              if (e.key === 'Enter' || e.key === ' ') {
                e.preventDefault();
                setDrawerTarget({ id: wf.id, tab: 'overview' });
              }
            }}
          >
            <div className={`${orgStyles.coverBox} ${viewMode === 'list' ? orgStyles.coverBoxSm : ''}`}>
              {coverUrl ? (
                <img
                  src={coverUrl}
                  alt=""
                  loading="lazy"
                  onError={() => {
                    if (wf.cover_asset_id) {
                      setBrokenCovers((prev) => new Set(prev).add(wf.cover_asset_id!));
                    }
                  }}
                />
              ) : (
                <div className={orgStyles.coverFallback} data-tone={tone}>{initial}</div>
              )}
            </div>

            <div className={orgStyles.wfInfo}>
              <div className={orgStyles.wfTitleRow}>
                <span className={orgStyles.wfTitle} title={title}>{title}</span>
              </div>

              {wf.description && viewMode === 'grid' && (
                <span className={orgStyles.wfSummary}>{wf.description}</span>
              )}

              <span className={orgStyles.wfKeyLine} title={wf.path}>{wf.path}</span>

              <div className={orgStyles.wfMetaLine}>
                {wf.category && (
                  <span className={orgStyles.miniBadge} data-tone="active">{wf.category}</span>
                )}

                {/* Direct high-frequency surface CTA */}
                {isRunnable && onOpenInCreate && (wf.source === 'warmup' || wf.source === 'comfy') && (
                  <button
                    type="button"
                    className={orgStyles.wfCardQuickCta}
                    data-tone="solid"
                    title="直接在创作页使用此工作流出图"
                    onClick={(e) => {
                      e.stopPropagation();
                      onOpenInCreate({ source: wf.source as 'comfy' | 'warmup', path: wf.path });
                    }}
                  >
                    <Sparkles size={10} aria-hidden />去创作
                  </button>
                )}

                {canBind && !wf.bound_api_exists ? (
                  <button
                    type="button"
                    className={orgStyles.wfCardQuickCta}
                    title="为此画布工作流绑定可执行 API（支持直接从历史出图 PNG 提取）"
                    onClick={(e) => {
                      e.stopPropagation();
                      setDrawerTarget({ id: wf.id, tab: 'api' });
                    }}
                  >
                    <Link2 size={10} aria-hidden />去绑定 API
                  </button>
                ) : wf.source === 'warmup' ? (
                  <span className={orgStyles.miniBadge} data-tone="active">纯 API</span>
                ) : wf.bound_api_exists ? (
                  <span className={orgStyles.miniBadge} title={`已绑定 API：warmup/${wf.bound_api_path}`}>
                    <Link2 size={10} aria-hidden />API 已就绪
                  </span>
                ) : wf.source === 'comfy' ? (
                  <span className={orgStyles.miniBadge}>仅画布</span>
                ) : null}

                {canBind && wf.bound_api_stale && (
                  <button
                    type="button"
                    className={orgStyles.wfCardQuickCta}
                    data-tone="warn"
                    title="画布修改时间或模型配方已变化，点击重新绑定 API"
                    onClick={(e) => {
                      e.stopPropagation();
                      setDrawerTarget({ id: wf.id, tab: 'api' });
                    }}
                  >
                    <AlertTriangle size={10} aria-hidden />API 可能过期
                  </button>
                )}
                {canBind && wf.canvas_captured_api_available && (
                  <button
                    type="button"
                    className={orgStyles.wfCardQuickCta}
                    title="原生 ComfyUI 画布最近运行已捕获 API，点击一键同步"
                    onClick={(e) => {
                      e.stopPropagation();
                      setDrawerTarget({ id: wf.id, tab: 'api' });
                    }}
                  >
                    <Sparkles size={10} aria-hidden />同步新 API
                  </button>
                )}

                {wf.source === 'archived' && (
                  <span className={orgStyles.miniBadge} data-tone="hidden">已归档</span>
                )}
                {wf.hidden && (
                  <span className={orgStyles.miniBadge} data-tone="hidden">已隐藏</span>
                )}
                {encBadge && (
                  <span
                    className={orgStyles.miniBadge}
                    data-tone={encBadge.tone}
                    title={encBadge.title}
                  >
                    {encBadge.kind === 'missing_key' ? (
                      <KeyRound size={10} aria-hidden />
                    ) : encBadge.kind === 'encrypted' ? (
                      <Lock size={10} aria-hidden />
                    ) : (
                      <AlertTriangle size={10} aria-hidden />
                    )}
                    {encBadge.label}
                  </span>
                )}
                <span className={orgStyles.miniBadge}>{wf.node_count} 节点</span>
                {wf.plugins.length > 0 && (
                  <span className={orgStyles.miniBadge}>
                    <Puzzle size={10} aria-hidden />
                    {wf.plugins.length} 插件
                  </span>
                )}
                {wf.unresolved_nodes.length > 0 && (
                  <span
                    className={orgStyles.miniBadge}
                    style={{ borderColor: 'var(--warn, #d97706)', color: 'var(--warn, #d97706)' }}
                    title={`发现 ${wf.unresolved_nodes.length} 个未归属自定义节点`}
                  >
                    <AlertTriangle size={10} aria-hidden />
                    {wf.unresolved_nodes.length} 未识别节点
                  </span>
                )}
                {wf.parse_error && (
                  <span
                    className={orgStyles.miniBadge}
                    style={{ borderColor: 'var(--danger, #dc2626)', color: 'var(--danger, #dc2626)' }}
                    title={wf.parse_error}
                  >
                    解析异常
                  </span>
                )}
                {wf.last_prepared_at ? (
                  <span className={orgStyles.miniBadge}>{formatRelativePreparedAt(wf.last_prepared_at)}</span>
                ) : null}
                {wf.llm_prompt_notes && (
                  <span className={orgStyles.miniBadge} title="已配置提示词写作笔记">
                    <Sparkles size={10} aria-hidden />笔记
                  </span>
                )}
              </div>
            </div>
          </div>

          <div className={`${orgStyles.wfTileActions} ${viewMode === 'list' ? orgStyles.wfTileActionsRow : ''}`}>
            <button
              type="button"
              className={orgStyles.iconBtn}
              data-on={Boolean(wf.favorite)}
              title={wf.favorite ? '取消收藏' : '收藏'}
              aria-label={wf.favorite ? '取消收藏' : '收藏'}
              disabled={isRowBusy}
              onClick={() => void toggleFavorite(wf)}
            >
              <Star size={15} fill={wf.favorite ? 'currentColor' : 'none'} aria-hidden />
            </button>
            <button
              type="button"
              className={orgStyles.iconBtn}
              title="查看详情与管理"
              aria-label="查看详情与管理"
              onClick={() => setDrawerTarget({ id: wf.id, tab: 'overview' })}
            >
              <ChevronRight size={16} aria-hidden />
            </button>
          </div>
        </div>
      </article>
    );
  }

  const activeSecondaryFilterCount =
    (bucket !== 'active' ? 1 : 0) +
    (bucket === 'active' && capFilter !== 'all' ? 1 : 0) +
    (sortMode !== 'recent_prep' ? 1 : 0);

  return (
    <div className={styles.stack}>
      <section className={styles.card}>
        <div className={orgStyles.managerHead}>
          <div className={orgStyles.managerHeadTitle}>
            <h2>原生工作流</h2>
            <div className={orgStyles.managerStatusLine}>
              {overview?.drive_account_alias && (
                <>
                  <span className={orgStyles.managerStatusItem} title="当前绑定的 Google Drive 工作区账号">
                    <Cloud size={12} aria-hidden />
                    {overview.drive_account_alias}
                  </span>
                  <span aria-hidden>·</span>
                </>
              )}
              <span
                className={orgStyles.managerStatusItem}
                title={onlineNativeReady ? '实时原生 ComfyUI 实例在线，导入将直接推送到画布' : '当前无运行中的原生实例，导入将离线写入 Google Drive'}
              >
                <span className={orgStyles.managerStatusDot} data-online={onlineNativeReady} aria-hidden />
                {onlineNativeReady ? '在线就绪' : '离线 Drive'}
              </span>
            </div>
          </div>
          <div className={orgStyles.managerHeadActions}>
            <button
              type="button"
              className={orgStyles.managerIconBtn}
              disabled={refreshing}
              aria-label={refreshing ? '刷新中' : bgSyncing ? '同步中' : '刷新工作流'}
              title={bgSyncing ? '已从本地缓存秒开，正在后台同步 Google Drive 最新变更' : '立即从 Google Drive 强制刷新'}
              onClick={() => void loadOverview(true)}
            >
              <RefreshCw size={15} className={refreshing || bgSyncing ? styles.spin : undefined} aria-hidden />
            </button>
            <div className={orgStyles.moreMenuWrap} ref={moreMenuRef}>
              <button
                type="button"
                className={orgStyles.managerIconBtn}
                data-active={moreMenuOpen}
                aria-haspopup="menu"
                aria-expanded={moreMenuOpen}
                aria-label="更多操作"
                title="预设工作流库、管理分类、补全封面"
                onClick={() => setMoreMenuOpen((v) => !v)}
              >
                {backfillingCovers ? (
                  <Loader2 size={15} className={styles.spin} aria-hidden />
                ) : (
                  <MoreHorizontal size={16} aria-hidden />
                )}
              </button>
              {moreMenuOpen && (
                <div className={orgStyles.moreMenuPopover} role="menu" aria-label="更多工作流操作">
                  <button
                    type="button"
                    role="menuitem"
                    className={orgStyles.moreMenuItem}
                    onClick={() => {
                      setMoreMenuOpen(false);
                      setShowPresetLibrary(true);
                    }}
                  >
                    <Sparkles size={14} aria-hidden />
                    预设工作流库
                  </button>
                  <button
                    type="button"
                    role="menuitem"
                    className={orgStyles.moreMenuItem}
                    onClick={() => {
                      setMoreMenuOpen(false);
                      setShowCategoryModal(true);
                    }}
                  >
                    <Tag size={14} aria-hidden />
                    管理分类
                  </button>
                  <button
                    type="button"
                    role="menuitem"
                    className={orgStyles.moreMenuItem}
                    disabled={backfillingCovers || !driveConnected}
                    title="扫描 Drive 历史 PNG 作品元数据，自动归属来源工作流并为无封面的工作流补全封面"
                    onClick={() => {
                      setMoreMenuOpen(false);
                      void handleBackfillCovers();
                    }}
                  >
                    {backfillingCovers ? (
                      <Loader2 size={14} className={styles.spin} aria-hidden />
                    ) : (
                      <Sparkles size={14} aria-hidden />
                    )}
                    {backfillingCovers ? '正在补全封面…' : '补全封面'}
                  </button>
                </div>
              )}
            </div>
            <button
              type="button"
              className="button small"
              disabled={!adminRole || (!onlineNativeReady && !driveConnected)}
              title={!adminRole ? '仅管理员可导入工作流' : '导入工作流 JSON / PNG / 链接'}
              onClick={() => {
                setActivePendingImport(null);
                setShowImportModal(true);
              }}
            >
              <Upload size={14} aria-hidden />
              <span className={orgStyles.importLabelShort}>导入</span>
              <span className={orgStyles.importLabelFull}>导入工作流</span>
            </button>
          </div>
        </div>

        {/* Compact search + filter + category toolbar */}
        <div className={orgStyles.managerToolbar} style={{ marginTop: 10 }}>
          <div className={orgStyles.managerSearchRow}>
            <div className={orgStyles.searchWrap}>
              <Search size={15} className={orgStyles.searchIcon} aria-hidden />
              <input
                type="text"
                className={orgStyles.searchInput}
                placeholder="搜索名称、路径、分类或笔记…"
                value={query}
                onChange={(e) => setQuery(e.target.value)}
              />
              {query && (
                <button
                  type="button"
                  className={orgStyles.searchClear}
                  aria-label="清空搜索"
                  onClick={() => setQuery('')}
                >
                  <X size={14} aria-hidden />
                </button>
              )}
            </div>
            <button
              type="button"
              className={orgStyles.managerFilterBtn}
              data-active={filtersOpen || activeSecondaryFilterCount > 0}
              aria-expanded={filtersOpen}
              aria-label="展开筛选与视图选项"
              onClick={() => setFiltersOpen((v) => !v)}
            >
              <SlidersHorizontal size={14} aria-hidden />
              <span>筛选</span>
              {activeSecondaryFilterCount > 0 && (
                <span className={orgStyles.managerFilterBadge}>{activeSecondaryFilterCount}</span>
              )}
            </button>
          </div>

          {!filtersOpen && activeSecondaryFilterCount > 0 && (
            <div className={orgStyles.activeFilterChips}>
              {bucket !== 'active' && (
                <button
                  type="button"
                  className={orgStyles.activeFilterChip}
                  onClick={() => { setBucket('active'); setCategoryFilter('__all__'); setCapFilter('all'); }}
                >
                  {bucket === 'archived' ? '已归档' : '已隐藏'}
                  <X size={12} aria-hidden />
                </button>
              )}
              {bucket === 'active' && capFilter !== 'all' && (
                <button
                  type="button"
                  className={orgStyles.activeFilterChip}
                  onClick={() => setCapFilter('all')}
                >
                  {capFilter === 'runnable' ? '可创作' : capFilter === 'canvas_only' ? '仅画布' : '纯 API'}
                  <X size={12} aria-hidden />
                </button>
              )}
              {sortMode !== 'recent_prep' && (
                <button
                  type="button"
                  className={orgStyles.activeFilterChip}
                  onClick={() => setSortMode('recent_prep')}
                >
                  {sortMode === 'modified' ? '最近修改' : '按名称排序'}
                  <X size={12} aria-hidden />
                </button>
              )}
            </div>
          )}

          {filtersOpen && (
            <div className={orgStyles.managerFilterDrawer}>
              <div className={orgStyles.managerFilterGroup}>
                <span className={orgStyles.managerFilterLabel}>目录</span>
                <div className={orgStyles.familyBar} role="tablist" aria-label="工作流目录" style={{ paddingBottom: 0 }}>
                  <button
                    type="button"
                    role="tab"
                    aria-selected={bucket === 'active'}
                    className={orgStyles.familyChip}
                    data-active={bucket === 'active'}
                    onClick={() => { setBucket('active'); setCategoryFilter('__all__'); setCapFilter('all'); }}
                  >
                    工作流 <span className={orgStyles.familyChipCount}>{unifiedActiveItems.length}</span>
                  </button>
                  <button
                    type="button"
                    role="tab"
                    aria-selected={bucket === 'archived'}
                    className={orgStyles.familyChip}
                    data-active={bucket === 'archived'}
                    onClick={() => { setBucket('archived'); setCategoryFilter('__all__'); setCapFilter('all'); }}
                  >
                    已归档 <span className={orgStyles.familyChipCount}>{archivedCount}</span>
                  </button>
                  {hiddenItems.length > 0 && (
                    <button
                      type="button"
                      role="tab"
                      aria-selected={bucket === 'hidden'}
                      className={orgStyles.familyChip}
                      data-active={bucket === 'hidden'}
                      onClick={() => { setBucket('hidden'); setCategoryFilter('__all__'); setCapFilter('all'); }}
                    >
                      已隐藏 <span className={orgStyles.familyChipCount}>{hiddenItems.length}</span>
                    </button>
                  )}
                </div>
              </div>

              {bucket === 'active' && (
                <div className={orgStyles.managerFilterGroup}>
                  <span className={orgStyles.managerFilterLabel}>形态</span>
                  <div className={orgStyles.viewToggle} role="group" aria-label="API 形态筛选">
                    <button type="button" data-active={capFilter === 'all'} onClick={() => setCapFilter('all')}>
                      全部 ({bucketItems.length})
                    </button>
                    <button type="button" data-active={capFilter === 'runnable'} onClick={() => setCapFilter('runnable')}>
                      可创作 ({capCounts.runnable})
                    </button>
                    <button type="button" data-active={capFilter === 'canvas_only'} onClick={() => setCapFilter('canvas_only')}>
                      仅画布 ({capCounts.canvasOnly})
                    </button>
                    {capCounts.pureApi > 0 && (
                      <button type="button" data-active={capFilter === 'pure_api'} onClick={() => setCapFilter('pure_api')}>
                        纯 API ({capCounts.pureApi})
                      </button>
                    )}
                  </div>
                </div>
              )}

              <div className={orgStyles.managerFilterGroup}>
                <span className={orgStyles.managerFilterLabel}>排序与视图</span>
                <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
                  <select
                    aria-label="排序方式"
                    className={orgStyles.sortSelect}
                    value={sortMode}
                    onChange={(e) => setSortMode(e.target.value as WorkflowSortMode)}
                  >
                    <option value="recent_prep">收藏与最近预热</option>
                    <option value="modified">最近修改</option>
                    <option value="name">按名称排序</option>
                  </select>
                  <div className={orgStyles.viewToggle} role="group" aria-label="视图切换">
                    <button
                      type="button"
                      data-active={viewMode === 'grid'}
                      onClick={() => handleChangeViewMode('grid')}
                    >
                      <LayoutGrid size={13} aria-hidden />卡片
                    </button>
                    <button
                      type="button"
                      data-active={viewMode === 'list'}
                      onClick={() => handleChangeViewMode('list')}
                    >
                      <List size={13} aria-hidden />列表
                    </button>
                  </div>
                </div>
              </div>
            </div>
          )}

          {/* Architecture / Category pills */}
          <div className={orgStyles.familyBar} aria-label="分类筛选">
            <button
              type="button"
              className={orgStyles.familyChip}
              data-active={categoryFilter === '__all__'}
              onClick={() => setCategoryFilter('__all__')}
            >
              全部 <span className={orgStyles.familyChipCount}>{counts.total}</span>
            </button>
            <button
              type="button"
              className={orgStyles.familyChip}
              data-active={categoryFilter === '__favorites__'}
              onClick={() => setCategoryFilter('__favorites__')}
            >
              <Star size={12} aria-hidden />收藏 <span className={orgStyles.familyChipCount}>{counts.favorites}</span>
            </button>
            {categories.length > 0 && <span className={orgStyles.familyDivider} aria-hidden />}
            {categories.map((cat) => (
              <button
                key={cat}
                type="button"
                className={orgStyles.familyChip}
                data-active={categoryFilter === cat}
                onClick={() => setCategoryFilter(cat)}
              >
                {cat} <span className={orgStyles.familyChipCount}>{counts.byCategory[cat] || 0}</span>
              </button>
            ))}
            {counts.uncategorized > 0 && (
              <button
                type="button"
                className={orgStyles.familyChip}
                data-active={categoryFilter === '__uncategorized__'}
                onClick={() => setCategoryFilter('__uncategorized__')}
              >
                未分类 <span className={orgStyles.familyChipCount}>{counts.uncategorized}</span>
              </button>
            )}
          </div>
        </div>

        {error && <p className="status error" role="alert" style={{ marginTop: 12 }}>{error}</p>}

        {(() => {
          const encSummary = overview?.workflows?.encryption_summary;
          if (!encSummary) return null;
          const hasIssues =
            encSummary.missing_key_count > 0
            || encSummary.corrupt_count > 0
            || encSummary.conflict_count > 0
            || encSummary.reserved_conflict_count > 0
            || encSummary.isolated_count > 0;
          if (!hasIssues) return null;
          const parts: string[] = [];
          if (encSummary.missing_key_count > 0) {
            const kids = (encSummary.missing_key_ids || []).map((k) => k.slice(0, 12)).join(', ');
            parts.push(`${encSummary.missing_key_count} 个加密工作流缺钥${kids ? `（指纹：${kids}）` : ''}`);
          }
          if (encSummary.corrupt_count > 0) {
            parts.push(`${encSummary.corrupt_count} 个加密工作流损坏或不兼容`);
          }
          if (encSummary.conflict_count > 0) {
            parts.push(`${encSummary.conflict_count} 个工作流存在明密文冲突`);
          }
          if (encSummary.reserved_conflict_count > 0) {
            parts.push(`${encSummary.reserved_conflict_count} 个保留目录重名冲突`);
          }
          const isolatedList = overview?.workflows?.isolated || [];
          return (
            <div className="status warn" role="status" style={{ marginTop: 12, display: 'grid', gap: 6 }}>
              <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
                <AlertTriangle size={15} aria-hidden />
                <strong>检测到受保护工作流异常（已隔离）：{parts.join('；')}</strong>
              </div>
              {isolatedList.length > 0 && (
                <ul style={{ margin: 0, paddingLeft: 18, fontSize: 12 }}>
                  {isolatedList.slice(0, 5).map((iso) => (
                    <li key={iso.file_id}>
                      <code>{iso.name || iso.file_id}</code>（{iso.encryption_status}
                      {iso.key_id ? ` · 指纹 ${iso.key_id.slice(0, 12)}` : ''}
                      {iso.reason ? ` · ${iso.reason}` : ''}）
                    </li>
                  ))}
                  {isolatedList.length > 5 && <li>… 共 {isolatedList.length} 个已隔离加密对象</li>}
                </ul>
              )}
            </div>
          );
        })()}

        {!loading && overview && !driveConnected && (
          <div className="status" style={{ marginTop: 12 }}>
            {overview.message || '尚未连接可用的 Google Drive 工作区账号，请先在「设置 → 账号」完成授权。'}
          </div>
        )}

        {loading && !overview ? (
          <div style={{ padding: '32px 0', textAlign: 'center' }}>
            <p className="muted small"><Loader2 size={15} className={styles.spin} aria-hidden /> 正在加载原生工作流…</p>
          </div>
        ) : filteredItems.length === 0 ? (
          <div style={{ padding: '32px 12px', textAlign: 'center', display: 'grid', gap: 10, justifyItems: 'center' }}>
            <FolderOpen size={28} strokeWidth={1.4} className="muted" aria-hidden />
            <p className="muted small" style={{ margin: 0 }}>
              {query || categoryFilter !== '__all__' || capFilter !== 'all'
                ? '没有符合当前筛选条件的工作流。'
                : bucket === 'active'
                  ? 'Google Drive 画布目录中还没有工作流，可点击右上角「导入」上传 JSON / PNG / 链接。'
                  : '当前目录下暂无工作流。'}
            </p>
            {(query || categoryFilter !== '__all__' || capFilter !== 'all') && (
              <button
                type="button"
                className="button secondary small"
                onClick={() => { setQuery(''); setCategoryFilter('__all__'); setCapFilter('all'); }}
              >
                清除筛选
              </button>
            )}
          </div>
        ) : (
          <>
            <div ref={listTopRef} />
            <div
              className={viewMode === 'grid' ? orgStyles.cardGrid : orgStyles.listStack}
              style={{ marginTop: 12 }}
            >
              {pagedItems.map(renderWorkflowCard)}
            </div>

            {(filteredItems.length > PAGE_SIZE_OPTIONS[0] || totalPages > 1) && (
              <nav className={orgStyles.paginationBar} aria-label="工作流分页导航">
                <div className={orgStyles.paginationInfo}>
                  <span>
                    共 {filteredItems.length} 个 · 显示 {pageStartIdx + 1}–{Math.min(pageStartIdx + pageSize, filteredItems.length)}
                  </span>
                  <select
                    aria-label="每页显示条数"
                    className={orgStyles.paginationSizeSelect}
                    value={pageSize}
                    onChange={(e) => handleChangePageSize(Number(e.target.value))}
                  >
                    {PAGE_SIZE_OPTIONS.map((size) => (
                      <option key={size} value={size}>每页 {size} 条</option>
                    ))}
                  </select>
                </div>

                {totalPages > 1 && (
                  <div className={orgStyles.paginationControls}>
                    <button
                      type="button"
                      className={orgStyles.paginationPageBtn}
                      disabled={safePage <= 1}
                      aria-label="上一页"
                      onClick={() => handleGoToPage(safePage - 1)}
                    >
                      <ChevronLeft size={14} aria-hidden />
                      上一页
                    </button>
                    {pageNumbers.map((entry, idx) =>
                      entry === 'ellipsis' ? (
                        <span key={`e-${idx}`} className={orgStyles.paginationEllipsis} aria-hidden>…</span>
                      ) : (
                        <button
                          key={entry}
                          type="button"
                          className={orgStyles.paginationPageBtn}
                          data-active={entry === safePage}
                          aria-current={entry === safePage ? 'page' : undefined}
                          onClick={() => handleGoToPage(entry)}
                        >
                          {entry}
                        </button>
                      ),
                    )}
                    <button
                      type="button"
                      className={orgStyles.paginationPageBtn}
                      disabled={safePage >= totalPages}
                      aria-label="下一页"
                      onClick={() => handleGoToPage(safePage + 1)}
                    >
                      下一页
                      <ChevronRight size={14} aria-hidden />
                    </button>
                  </div>
                )}
              </nav>
            )}
          </>
        )}
      </section>

      {activeDrawerWorkflow && drawerTarget && (
        <NativeWorkflowDetailDrawer
          workflow={activeDrawerWorkflow}
          initialTab={drawerTarget.tab}
          categories={categories}
          standaloneWarmups={standaloneWarmups}
          adminRole={adminRole}
          onlineAvailable={onlineNativeReady}
          offlineWritable={offlineWritable}
          lockReason={overview?.lock_reason}
          isBusy={
            busyKey === `fav:${nativeWorkflowPrefKey(activeDrawerWorkflow)}`
            || busyKey === `hide:${nativeWorkflowPrefKey(activeDrawerWorkflow)}`
            || busyKey === `act:${activeDrawerWorkflow.id}`
          }
          isInspecting={inspectingId === activeDrawerWorkflow.id}
          isExporting={exportingId === activeDrawerWorkflow.id}
          isExportingTavern={exportingTavernId === activeDrawerWorkflow.id}
          onClose={() => setDrawerTarget(null)}
          onToggleFavorite={(wf) => void toggleFavorite(wf)}
          onToggleHidden={(wf) => void toggleHidden(wf)}
          onOpenInCreate={onOpenInCreate}
          onOpenNative={onOpenNative}
          onPreviewGraph={(wf) => setPreviewTarget(wf)}
          onInspectModels={(wf) => void handleInspectModels(wf)}
          onExportJson={(wf) => void handleExportJson(wf)}
          onExportTavern={(wf) => void handleExportTavern(wf)}
          onArchive={(wf) => void handleWorkspaceAction(wf, 'archive')}
          onRestore={(wf) => void handleWorkspaceAction(wf, 'restore')}
          onRequestTrash={(wf) => setConfirmTrash(wf)}
          onApiChanged={(msg) => {
            onToast(msg, 'success');
            void loadOverview(true);
          }}
          onMetadataSaved={(msg) => {
            onToast(msg, 'success');
            void loadOverview(false);
          }}
        />
      )}

      {showCategoryModal && (
        <NativeWorkflowCategoryModal
          categories={categories}
          countsByCategory={allCountsByCategory}
          onClose={() => setShowCategoryModal(false)}
          onChanged={(msg) => {
            onToast(msg, 'success');
            void loadOverview(false);
          }}
        />
      )}

      {showPresetLibrary && (
        <NativePresetLibraryModal
          adminRole={adminRole}
          canWrite={onlineNativeReady || (driveConnected && offlineWritable)}
          onClose={() => setShowPresetLibrary(false)}
          onImported={() => {
            setBucket('active');
            setCapFilter('all');
            void loadOverview(true);
          }}
          onOpenInCreate={(ref) => onOpenInCreate?.(ref)}
          onToast={onToast}
        />
      )}

      {showImportModal && (
        <NativeWorkflowImportModal
          categories={categories}
          onlineAvailable={onlineNativeReady}
          offlineWritable={offlineWritable}
          lockReason={overview?.lock_reason}
          initialImport={activePendingImport}
          onInspectModels={onInspectWorkflowModels}
          onClose={() => {
            setShowImportModal(false);
            setActivePendingImport(null);
          }}
          onImported={(res: NativeWorkflowImportResponse) => {
            setShowImportModal(false);
            setActivePendingImport(null);
            const targetDesc = res.mode === 'online' ? '在线 ComfyUI' : 'Google Drive 工作区';
            const convNote = res.converted_to_canvas ? '（已自动转为画布格式）' : '';
            const bindNote = res.bound_api_path ? '，并已自动绑定 API 工作流' : '';
            onToast(`已将「${res.path}」导入至${targetDesc}${convNote}${bindNote}`, 'success');
            setBucket('active');
            setCapFilter('all');
            void loadOverview(true);
          }}
        />
      )}

      {previewTarget && (
        <Suspense fallback={null}>
          <WorkflowGraphPreview
            workflow={{
              workflow_key: nativeWorkflowTitle(previewTarget),
              workflow_version: previewTarget.source,
            }}
            loadPreview={loadGraphPreview}
            onClose={() => setPreviewTarget(null)}
          />
        </Suspense>
      )}

      <ConfirmDialog
        open={Boolean(confirmTrash)}
        title="移入 Google Drive 回收站？"
        description={
          confirmTrash
            ? `将把工作流「${nativeWorkflowTitle(confirmTrash)}」（${confirmTrash.path}）移入 Google Drive 回收站。`
            : ''
        }
        confirmLabel="移至回收站"
        danger
        onCancel={() => setConfirmTrash(null)}
        onConfirm={() => {
          const target = confirmTrash;
          setConfirmTrash(null);
          if (target) void handleWorkspaceAction(target, 'trash');
        }}
      />
    </div>
  );
}
