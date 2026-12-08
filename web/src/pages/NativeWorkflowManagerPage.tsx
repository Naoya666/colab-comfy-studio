import { Suspense, lazy, useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  AlertTriangle,
  Archive,
  ArchiveRestore,
  Cloud,
  Download,
  ExternalLink,
  Eye,
  EyeOff,
  FileSearch,
  FolderOpen,
  LayoutGrid,
  List,
  Loader2,
  Network,
  Pencil,
  Puzzle,
  RefreshCw,
  Search,
  Sparkles,
  Star,
  Tag,
  Trash2,
  Upload,
  Wifi,
  X,
} from 'lucide-react';
import { apiMessage } from '../lib/gpu-api';
import {
  formatRelativePreparedAt,
  type WorkflowFilterCategory,
  type WorkflowSortMode,
} from '../lib/native-model-prep';
import type { WorkspaceOverview, WorkspaceWorkflowItem } from '../lib/native-workspace';
import { formatWorkspaceBytes } from '../lib/native-workspace';
import type { PendingWorkflowDependencyInspect } from '../lib/model-library';
import {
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
import {
  NativeWorkflowCategoryModal,
  NativeWorkflowImportModal,
  NativeWorkflowMetadataModal,
} from '../components/NativeWorkflowModals';
import type { WorkflowGraphPreviewData } from '../components/WorkflowGraphPreview';
import orgStyles from '../components/WorkflowOrganizer.module.css';
import styles from '../gpu.module.css';

const WorkflowGraphPreview = lazy(() =>
  import('../components/WorkflowGraphPreview').then((m) => ({ default: m.WorkflowGraphPreview })),
);

type BucketFilter = 'active' | 'warmup' | 'archived' | 'hidden';
type ViewMode = 'grid' | 'list';

function formatModifiedAt(ts?: number | null): string {
  if (typeof ts !== 'number' || !Number.isFinite(ts) || ts <= 0) return '';
  const d = new Date(ts * 1000);
  if (Number.isNaN(d.getTime())) return '';
  const yyyy = d.getFullYear();
  const mm = String(d.getMonth() + 1).padStart(2, '0');
  const dd = String(d.getDate()).padStart(2, '0');
  return `${yyyy}-${mm}-${dd}`;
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
  const [categoryFilter, setCategoryFilter] = useState<WorkflowFilterCategory>('__all__');
  const [query, setQuery] = useState('');
  const [sortMode, setSortMode] = useState<WorkflowSortMode>('recent_prep');
  const [viewMode, setViewMode] = useState<ViewMode>('grid');
  const [expandedId, setExpandedId] = useState<string | null>(null);

  const [editingWorkflow, setEditingWorkflow] = useState<WorkspaceWorkflowItem | null>(null);
  const [showCategoryModal, setShowCategoryModal] = useState(false);
  const [showImportModal, setShowImportModal] = useState(false);
  const [activePendingImport, setActivePendingImport] = useState<PendingNativeWorkflowImport | null>(null);
  const [previewTarget, setPreviewTarget] = useState<WorkspaceWorkflowItem | null>(null);
  const [confirmTrash, setConfirmTrash] = useState<WorkspaceWorkflowItem | null>(null);

  const [busyKey, setBusyKey] = useState('');
  const [inspectingId, setInspectingId] = useState('');
  const [exportingId, setExportingId] = useState('');

  const loadOverview = useCallback(async (forceRefresh = false, silentFollowUp = false) => {
    if (swrTimerRef.current != null) {
      window.clearTimeout(swrTimerRef.current);
      swrTimerRef.current = null;
    }
    if (forceRefresh) setRefreshing(true);
    else if (!silentFollowUp) setLoading((curr) => curr);
    setError('');
    try {
      const data = await getNativeWorkspaceOverview(forceRefresh);
      setOverview(data);
      if (data.cache_refreshing && !forceRefresh && !silentFollowUp) {
        setBgSyncing(true);
        swrTimerRef.current = window.setTimeout(() => {
          swrTimerRef.current = null;
          void loadOverview(false, true);
        }, 1800);
      } else {
        setBgSyncing(false);
      }
    } catch (cause) {
      setBgSyncing(false);
      if (!silentFollowUp) setError(apiMessage(cause));
    } finally {
      setLoading(false);
      setRefreshing(false);
    }
  }, []);

  useEffect(() => {
    void loadOverview(false);
    return () => {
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

  const allNonHiddenCount = useMemo(
    () => activeItems.filter((w) => !w.hidden).length,
    [activeItems],
  );
  const warmupVisibleCount = useMemo(
    () => warmupItems.filter((w) => !w.hidden).length,
    [warmupItems],
  );
  const archivedCount = archivedItems.length;
  const hiddenItems = useMemo(
    () => [...activeItems, ...warmupItems].filter((w) => w.hidden),
    [activeItems, warmupItems],
  );

  const bucketItems = useMemo<WorkspaceWorkflowItem[]>(() => {
    if (bucket === 'active') return activeItems.filter((w) => !w.hidden);
    if (bucket === 'warmup') return warmupItems.filter((w) => !w.hidden);
    if (bucket === 'archived') return archivedItems;
    return hiddenItems;
  }, [bucket, activeItems, warmupItems, archivedItems, hiddenItems]);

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
    for (const item of [...activeItems, ...warmupItems, ...archivedItems]) {
      if (item.category) map[item.category] = (map[item.category] || 0) + 1;
    }
    return map;
  }, [categories, activeItems, warmupItems, archivedItems]);

  const filteredItems = useMemo(() => {
    const q = query.trim().toLowerCase();
    const list = bucketItems.filter((item) => {
      if (categoryFilter === '__favorites__') {
        if (!item.favorite) return false;
      } else if (categoryFilter === '__uncategorized__') {
        if (item.category) return false;
      } else if (categoryFilter !== '__all__') {
        if (item.category !== categoryFilter) return false;
      }
      if (q) {
        const hay = `${nativeWorkflowTitle(item)} ${item.path} ${item.description || ''} ${item.category || ''} ${item.llm_prompt_notes || ''}`.toLowerCase();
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
  }, [bucketItems, categoryFilter, query, sortMode]);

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

  async function handleWorkspaceAction(wf: WorkspaceWorkflowItem, action: 'archive' | 'restore' | 'trash') {
    setBusyKey(`act:${wf.id}`);
    try {
      await runNativeWorkspaceWorkflowAction({
        action,
        workflows: [{ source: wf.source, path: wf.path }],
      });
      await loadOverview(true);
      const verb = action === 'archive' ? '已归档' : action === 'restore' ? '已恢复至活跃画布' : '已移至 Drive 回收站';
      onToast(`${verb}「${nativeWorkflowTitle(wf)}」`, 'success');
      if (expandedId === wf.id) setExpandedId(null);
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

  function renderWorkflowCard(wf: WorkspaceWorkflowItem) {
    const title = nativeWorkflowTitle(wf);
    const coverUrl = wf.cover_asset_id && !brokenCovers.has(wf.cover_asset_id)
      ? nativeWorkflowCoverUrl(wf.cover_asset_id, true)
      : null;
    const tone = nativeCoverTone(wf.category, wf.path);
    const initial = nativeCoverInitial(title, wf.category);
    const isExpanded = expandedId === wf.id;
    const prefKey = nativeWorkflowPrefKey(wf);
    const isRowBusy = busyKey === `fav:${prefKey}` || busyKey === `hide:${prefKey}` || busyKey === `act:${wf.id}`;
    const canDriveMutate = adminRole && offlineWritable && wf.source !== 'studio_db' && !wf.readonly;
    const lockHint = !adminRole
      ? '仅管理员可执行文件归档与回收操作'
      : (overview?.lock_reason || '原生实例运行中，文件归档/删除已锁定以防并发冲突');

    return (
      <article
        key={wf.id}
        className={orgStyles.wfTile}
        data-on={isExpanded}
        data-hidden={Boolean(wf.hidden)}
      >
        <div className={orgStyles.wfTileRow}>
          <button
            type="button"
            className={orgStyles.wfSelectBtn}
            aria-expanded={isExpanded}
            onClick={() => setExpandedId(isExpanded ? null : wf.id)}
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
                {wf.source === 'warmup' && (
                  <span className={orgStyles.miniBadge}>预热 API</span>
                )}
                {wf.source === 'archived' && (
                  <span className={orgStyles.miniBadge} data-tone="hidden">已归档</span>
                )}
                {wf.hidden && (
                  <span className={orgStyles.miniBadge} data-tone="hidden">已隐藏</span>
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
          </button>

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
              title="编辑信息与封面"
              aria-label="编辑信息与封面"
              disabled={isRowBusy}
              onClick={() => setEditingWorkflow(wf)}
            >
              <Pencil size={14} aria-hidden />
            </button>
            {wf.source !== 'archived' && (
              <button
                type="button"
                className={orgStyles.iconBtn}
                title={wf.hidden ? '恢复显示' : '隐藏此工作流'}
                aria-label={wf.hidden ? '恢复显示' : '隐藏此工作流'}
                disabled={isRowBusy}
                onClick={() => void toggleHidden(wf)}
              >
                {wf.hidden ? <Eye size={14} aria-hidden /> : <EyeOff size={14} aria-hidden />}
              </button>
            )}
          </div>
        </div>

        {isExpanded && (
          <div className={orgStyles.detailBox}>
            {wf.description && <p className={orgStyles.detailDesc}>{wf.description}</p>}

            {wf.llm_prompt_notes && (
              <div>
                <strong style={{ fontSize: '0.73rem', color: 'var(--text-2)' }}>AI 提示词写作笔记：</strong>
                <p className={orgStyles.detailDesc} style={{ marginTop: 2 }}>{wf.llm_prompt_notes}</p>
              </div>
            )}

            <div className={orgStyles.wfMetaLine}>
              <span className="muted small">文件大小：{formatWorkspaceBytes(wf.size_bytes)}</span>
              {wf.modified_at ? <span className="muted small">· 修改于 {formatModifiedAt(wf.modified_at)}</span> : null}
            </div>

            {wf.plugins.length > 0 && (
              <div className={orgStyles.wfMetaLine}>
                <span className="muted small">依赖插件：</span>
                {wf.plugins.map((plugin) => (
                  <span key={plugin} className={orgStyles.miniBadge}>{plugin}</span>
                ))}
              </div>
            )}

            {wf.unresolved_nodes.length > 0 && (
              <div className={orgStyles.wfMetaLine}>
                <span className="muted small" style={{ color: 'var(--warn, #d97706)' }}>未识别节点：</span>
                {wf.unresolved_nodes.slice(0, 8).map((u) => (
                  <span key={u.type} className={orgStyles.miniBadge}>{u.type}</span>
                ))}
                {wf.unresolved_nodes.length > 8 && (
                  <span className="muted small">等 {wf.unresolved_nodes.length} 个</span>
                )}
              </div>
            )}

            <div className="actions" style={{ gap: 6, flexWrap: 'wrap', paddingTop: 2 }}>
              {onOpenInCreate && (wf.source === 'warmup' || wf.source === 'comfy') && (
                <button
                  type="button"
                  className="button small"
                  onClick={() => onOpenInCreate({ source: wf.source as 'comfy' | 'warmup', path: wf.path })}
                >
                  <Sparkles size={13} aria-hidden />在创作页打开
                </button>
              )}
              <button
                type="button"
                className={onOpenInCreate && (wf.source === 'warmup' || wf.source === 'comfy') ? 'button secondary small' : 'button small'}
                onClick={() => setPreviewTarget(wf)}
              >
                <Network size={13} aria-hidden />查看节点图
              </button>
              <button
                type="button"
                className="button secondary small"
                disabled={inspectingId === wf.id}
                onClick={() => void handleInspectModels(wf)}
              >
                {inspectingId === wf.id
                  ? <><Loader2 size={13} className={styles.spin} aria-hidden />读取中…</>
                  : <><FileSearch size={13} aria-hidden />检测缺失模型</>}
              </button>
              <button
                type="button"
                className="button secondary small"
                disabled={exportingId === wf.id}
                onClick={() => void handleExportJson(wf)}
              >
                {exportingId === wf.id
                  ? <><Loader2 size={13} className={styles.spin} aria-hidden />导出中…</>
                  : <><Download size={13} aria-hidden />导出 JSON</>}
              </button>
              <button
                type="button"
                className="button secondary small"
                onClick={() => setEditingWorkflow(wf)}
              >
                <Pencil size={13} aria-hidden />编辑信息/封面
              </button>
              <button
                type="button"
                className="button ghost small"
                onClick={onOpenNative}
              >
                <ExternalLink size={13} aria-hidden />打开原生 ComfyUI
              </button>

              {wf.source === 'comfy' && (
                <button
                  type="button"
                  className="button secondary small"
                  disabled={!canDriveMutate || isRowBusy}
                  title={canDriveMutate ? '移入归档目录（保留文件，开机不自动加载）' : lockHint}
                  onClick={() => void handleWorkspaceAction(wf, 'archive')}
                >
                  <Archive size={13} aria-hidden />归档
                </button>
              )}
              {wf.source === 'archived' && (
                <button
                  type="button"
                  className="button secondary small"
                  disabled={!canDriveMutate || isRowBusy}
                  title={canDriveMutate ? '恢复至 ComfyUI 活跃画布目录' : lockHint}
                  onClick={() => void handleWorkspaceAction(wf, 'restore')}
                >
                  <ArchiveRestore size={13} aria-hidden />恢复至活跃
                </button>
              )}
              {(wf.source === 'comfy' || wf.source === 'archived' || wf.source === 'warmup') && (
                <button
                  type="button"
                  className="button danger small"
                  disabled={!canDriveMutate || isRowBusy}
                  title={canDriveMutate ? '移入 Google Drive 回收站' : lockHint}
                  onClick={() => setConfirmTrash(wf)}
                >
                  <Trash2 size={13} aria-hidden />移至回收站
                </button>
              )}
            </div>
          </div>
        )}
      </article>
    );
  }

  return (
    <div className={styles.stack}>
      <section className={styles.card}>
        <div className={styles.cardHead}>
          <div>
            <h2>原生工作流</h2>
            <p className="muted small" style={{ margin: '4px 0 0' }}>
              统一管理 Google Drive 与在线 ComfyUI 画布工作流，支持封面图、架构分类、离线/在线导入、节点图预览与模型依赖检测。
            </p>
          </div>
          <div className="actions" style={{ gap: 8, flexWrap: 'wrap' }}>
            {overview?.drive_account_alias && (
              <span className="pill" title="当前绑定的 Google Drive 工作区账号">
                <Cloud size={13} aria-hidden />
                {overview.drive_account_alias}
              </span>
            )}
            <span
              className="pill"
              title={onlineNativeReady ? '实时原生 ComfyUI 实例在线，导入将直接推送到画布' : '当前无运行中的原生实例，导入将离线写入 Google Drive'}
            >
              {onlineNativeReady ? <Wifi size={13} aria-hidden /> : <Cloud size={13} aria-hidden />}
              {onlineNativeReady ? '在线实例就绪' : '离线 Drive 模式'}
            </span>
            <button
              type="button"
              className="button secondary small"
              disabled={refreshing}
              title={bgSyncing ? '已从本地缓存秒开，正在后台同步 Google Drive 最新变更' : '立即从 Google Drive 强制刷新'}
              onClick={() => void loadOverview(true)}
            >
              <RefreshCw size={14} className={refreshing || bgSyncing ? styles.spin : undefined} aria-hidden />
              {refreshing ? '刷新中…' : bgSyncing ? '同步中…' : '刷新'}
            </button>
            <button
              type="button"
              className="button secondary small"
              onClick={() => setShowCategoryModal(true)}
            >
              <Tag size={14} aria-hidden />管理分类
            </button>
            <button
              type="button"
              className="button small"
              disabled={!adminRole || (!onlineNativeReady && !driveConnected)}
              title={!adminRole ? '仅管理员可导入工作流' : undefined}
              onClick={() => {
                setActivePendingImport(null);
                setShowImportModal(true);
              }}
            >
              <Upload size={14} aria-hidden />导入工作流
            </button>
          </div>
        </div>

        {/* Status bucket tabs */}
        <div className={orgStyles.managerToolbar} style={{ marginTop: 12 }}>
          <div className={orgStyles.familyBar} role="tablist" aria-label="工作流目录">
            <button
              type="button"
              role="tab"
              aria-selected={bucket === 'active'}
              className={orgStyles.familyChip}
              data-active={bucket === 'active'}
              onClick={() => { setBucket('active'); setCategoryFilter('__all__'); }}
            >
              活跃画布 <span className={orgStyles.familyChipCount}>{allNonHiddenCount}</span>
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={bucket === 'warmup'}
              className={orgStyles.familyChip}
              data-active={bucket === 'warmup'}
              onClick={() => { setBucket('warmup'); setCategoryFilter('__all__'); }}
            >
              预热 API <span className={orgStyles.familyChipCount}>{warmupVisibleCount}</span>
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={bucket === 'archived'}
              className={orgStyles.familyChip}
              data-active={bucket === 'archived'}
              onClick={() => { setBucket('archived'); setCategoryFilter('__all__'); }}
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
                onClick={() => { setBucket('hidden'); setCategoryFilter('__all__'); }}
              >
                已隐藏 <span className={orgStyles.familyChipCount}>{hiddenItems.length}</span>
              </button>
            )}
          </div>

          {/* Search + Sort + View toggle */}
          <div className={orgStyles.toolbar}>
            <div className={orgStyles.searchWrap}>
              <Search size={15} className={orgStyles.searchIcon} aria-hidden />
              <input
                type="text"
                className={orgStyles.searchInput}
                placeholder="搜索名称、路径、分类、简介或提示词笔记…"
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
                onClick={() => setViewMode('grid')}
              >
                <LayoutGrid size={13} aria-hidden />卡片
              </button>
              <button
                type="button"
                data-active={viewMode === 'list'}
                onClick={() => setViewMode('list')}
              >
                <List size={13} aria-hidden />列表
              </button>
            </div>
          </div>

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
              {query || categoryFilter !== '__all__'
                ? '没有符合当前筛选条件的工作流。'
                : bucket === 'active'
                  ? 'Google Drive 画布目录中还没有工作流，可点击右上角「导入工作流」上传 JSON / PNG / 链接。'
                  : '当前目录下暂无工作流。'}
            </p>
            {(query || categoryFilter !== '__all__') && (
              <button
                type="button"
                className="button secondary small"
                onClick={() => { setQuery(''); setCategoryFilter('__all__'); }}
              >
                清除筛选
              </button>
            )}
          </div>
        ) : (
          <div
            className={viewMode === 'grid' ? orgStyles.cardGrid : orgStyles.listStack}
            style={{ marginTop: 12 }}
          >
            {filteredItems.map(renderWorkflowCard)}
          </div>
        )}
      </section>

      {editingWorkflow && (
        <NativeWorkflowMetadataModal
          workflow={editingWorkflow}
          categories={categories}
          onClose={() => setEditingWorkflow(null)}
          onSaved={(msg) => {
            setEditingWorkflow(null);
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

      {showImportModal && (
        <NativeWorkflowImportModal
          categories={categories}
          onlineAvailable={onlineNativeReady}
          offlineWritable={offlineWritable}
          lockReason={overview?.lock_reason}
          initialImport={activePendingImport}
          onClose={() => {
            setShowImportModal(false);
            setActivePendingImport(null);
          }}
          onImported={(res: NativeWorkflowImportResponse) => {
            setShowImportModal(false);
            setActivePendingImport(null);
            const targetDesc = res.mode === 'online' ? '在线 ComfyUI' : 'Google Drive 工作区';
            const convNote = res.converted_to_canvas ? '（已自动转为画布格式）' : '';
            onToast(`已将「${res.path}」导入至${targetDesc}${convNote}`, 'success');
            if (res.source === 'warmup') setBucket('warmup');
            else setBucket('active');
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
