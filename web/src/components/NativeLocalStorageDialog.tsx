import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  AlertTriangle,
  HardDrive,
  Loader2,
  RefreshCw,
  ShieldAlert,
  Sparkles,
  Trash2,
  X,
} from 'lucide-react';
import {
  apiMessage,
  cleanupNativeLocalStorage,
  getNativeLocalStorage,
  type NativeLocalModelItem,
  type NativeLocalStorageCleanupRequest,
  type NativeLocalStorageOverview,
} from '../lib/gpu-api';
import { formatModelCategoryBadge, formatRelativePreparedAt } from '../lib/native-model-prep';
import { formatBytes } from '../lib/native-resource-metrics';
import styles from './NativeLocalStorageDialog.module.css';

type ModelTab = 'all' | 'recoverable' | 'wild';
type SortMode = 'lru' | 'size_desc' | 'name';

type DisplayModel = NativeLocalModelItem & {
  key: string;
  wild: boolean;
};

function modelKey(category: string, name: string, relPath?: string): string {
  return relPath || `${category}/${name}`;
}

export function NativeLocalStorageDialog({
  open,
  onClose,
  onCleaned,
}: {
  open: boolean;
  onClose: () => void;
  onCleaned?: () => void;
}) {
  const dialogRef = useRef<HTMLDialogElement>(null);
  const loadAbortRef = useRef<AbortController | null>(null);
  const requestSeqRef = useRef(0);
  const [overview, setOverview] = useState<NativeLocalStorageOverview | null>(null);
  const [loading, setLoading] = useState(false);
  const [cleaning, setCleaning] = useState(false);
  const [error, setError] = useState('');
  const [notice, setNotice] = useState('');
  const [warnings, setWarnings] = useState<string[]>([]);
  const [tab, setTab] = useState<ModelTab>('all');
  const [sortMode, setSortMode] = useState<SortMode>('lru');
  const [query, setQuery] = useState('');
  const [selectedKeys, setSelectedKeys] = useState<Record<string, boolean>>({});
  const [confirmWild, setConfirmWild] = useState(false);
  const [unloadAfter, setUnloadAfter] = useState(true);

  const loadStorage = useCallback(async () => {
    loadAbortRef.current?.abort();
    const controller = new AbortController();
    loadAbortRef.current = controller;
    const seq = ++requestSeqRef.current;
    setLoading(true);
    setError('');
    try {
      const data = await getNativeLocalStorage(controller.signal);
      if (controller.signal.aborted || seq !== requestSeqRef.current) return;
      setOverview(data);
      setSelectedKeys({});
      setConfirmWild(false);
    } catch (cause) {
      if (controller.signal.aborted || seq !== requestSeqRef.current) return;
      setError(apiMessage(cause));
    } finally {
      if (loadAbortRef.current === controller) {
        loadAbortRef.current = null;
      }
      if (seq === requestSeqRef.current) {
        setLoading(false);
      }
    }
  }, []);

  useEffect(() => {
    const el = dialogRef.current;
    if (!el) return;
    if (open) {
      if (!el.open) el.showModal();
      setOverview(null);
      setSelectedKeys({});
      setNotice('');
      setWarnings([]);
      setError('');
      setConfirmWild(false);
      void loadStorage();
    } else {
      loadAbortRef.current?.abort();
      loadAbortRef.current = null;
      requestSeqRef.current += 1;
      setLoading(false);
      setOverview(null);
      setSelectedKeys({});
      setConfirmWild(false);
      if (el.open) el.close();
    }
    return () => {
      loadAbortRef.current?.abort();
      loadAbortRef.current = null;
    };
  }, [open, loadStorage]);

  const allModels = useMemo<DisplayModel[]>(() => {
    if (!overview) return [];
    const rec = (overview.recoverable_models || []).map((item) => ({
      ...item,
      key: modelKey(item.category, item.name, item.rel_path),
      wild: false,
    }));
    const wild = (overview.wild_models || []).map((item) => ({
      ...item,
      key: modelKey(item.category, item.name, item.rel_path),
      wild: true,
    }));
    return [...rec, ...wild];
  }, [overview]);

  const filteredModels = useMemo(() => {
    const q = query.trim().toLowerCase();
    const list = allModels.filter((item) => {
      if (tab === 'recoverable' && item.wild) return false;
      if (tab === 'wild' && !item.wild) return false;
      if (!q) return true;
      return item.key.toLowerCase().includes(q) || item.category.toLowerCase().includes(q);
    });
    const sorted = [...list];
    if (sortMode === 'lru') {
      sorted.sort((a, b) => (a.last_used_at ?? 0) - (b.last_used_at ?? 0) || b.size - a.size || a.key.localeCompare(b.key));
    } else if (sortMode === 'size_desc') {
      sorted.sort((a, b) => b.size - a.size || a.key.localeCompare(b.key));
    } else {
      sorted.sort((a, b) => a.key.localeCompare(b.key));
    }
    return sorted;
  }, [allModels, tab, query, sortMode]);

  const selectedModels = useMemo(
    () => allModels.filter((item) => selectedKeys[item.key] && !item.active),
    [allModels, selectedKeys],
  );
  const selectedWildCount = useMemo(
    () => selectedModels.filter((item) => item.wild).length,
    [selectedModels],
  );
  const selectedTotalBytes = useMemo(
    () => selectedModels.reduce((acc, item) => acc + item.size, 0),
    [selectedModels],
  );

  const selectableRecoverableInView = useMemo(
    () => filteredModels.filter((item) => !item.wild && !item.active),
    [filteredModels],
  );

  async function runCleanup(payload: NativeLocalStorageCleanupRequest, actionLabel: string) {
    loadAbortRef.current?.abort();
    loadAbortRef.current = null;
    const seq = ++requestSeqRef.current;
    setLoading(false);
    setCleaning(true);
    setError('');
    setNotice('');
    setWarnings([]);
    try {
      const res = await cleanupNativeLocalStorage(payload);
      if (seq !== requestSeqRef.current) return;
      setOverview(res.storage);
      setSelectedKeys({});
      setConfirmWild(false);
      const parts: string[] = [];
      if (res.deleted_models_count > 0) parts.push(`删除模型 ${res.deleted_models_count} 个`);
      if (res.partials_deleted > 0) parts.push(`清理残留 ${res.partials_deleted} 个`);
      if (res.temp_files_deleted > 0) parts.push(`清理临时文件 ${res.temp_files_deleted} 个`);
      if (res.hf_cache_files_deleted > 0) parts.push(`清理 HF 缓存 ${res.hf_cache_files_deleted} 个`);
      const detail = parts.length > 0
        ? `${parts.join('，')}，预计释放 ${formatBytes(res.freed_bytes_estimated)}`
        : '没有可清理的项目';
      const delta = res.disk_free_after - res.disk_free_before;
      const freeNote = delta > 0
        ? `（当前剩余 ${formatBytes(res.disk_free_after)}，较之前增加 ${formatBytes(delta)}）`
        : `（当前剩余 ${formatBytes(res.disk_free_after)}）`;
      const unloadNote = res.unloaded_models ? '，已同步卸载显存缓存释放文件句柄' : '';
      setNotice(`${actionLabel}完成：${detail}${freeNote}${unloadNote}。`);
      if (res.warnings?.length) setWarnings(res.warnings);
      else if (res.skipped_active?.length) {
        setWarnings([`已跳过 ${res.skipped_active.length} 个正在下载或被任务占用的活跃模型`]);
      }
      onCleaned?.();
    } catch (cause) {
      if (seq !== requestSeqRef.current) return;
      setError(apiMessage(cause));
    } finally {
      if (seq === requestSeqRef.current) {
        setCleaning(false);
      }
    }
  }

  function toggleModel(item: DisplayModel) {
    if (item.active || loading || cleaning) return;
    if (item.wild) {
      setConfirmWild(false);
    }
    setSelectedKeys((prev) => {
      const next = { ...prev };
      if (next[item.key]) delete next[item.key];
      else next[item.key] = true;
      return next;
    });
  }

  function selectAllRecoverableInView() {
    setSelectedKeys((prev) => {
      const next = { ...prev };
      for (const item of selectableRecoverableInView) {
        next[item.key] = true;
      }
      return next;
    });
  }

  function clearSelection() {
    setSelectedKeys({});
    setConfirmWild(false);
  }

  const disk = overview?.disk;
  const summary = overview?.summary;
  const usedPct = disk && disk.total_bytes > 0
    ? Math.min(100, Math.max(0, (disk.used_bytes / disk.total_bytes) * 100))
    : 0;
  const diskTone = disk
    ? (disk.free_bytes < disk.reserve_bytes ? 'danger' : disk.free_bytes < disk.min_free_bytes ? 'warn' : 'normal')
    : 'normal';
  const queueRunning = (overview?.comfy_queue_running ?? 0) > 0;
  const queueUnknown = overview?.comfy_queue_known === false;
  const canUnload = !queueRunning && !queueUnknown;
  const busy = loading || cleaning;

  return (
    <dialog
      ref={dialogRef}
      className={styles.dialog}
      aria-labelledby="native-local-storage-title"
      onCancel={(e) => {
        e.preventDefault();
        if (!cleaning) onClose();
      }}
      onClick={(e) => {
        if (e.target === dialogRef.current && !cleaning) onClose();
      }}
    >
      <div className={styles.shell}>
        <div className={styles.header}>
          <div className={styles.titleGroup}>
            <h3 id="native-local-storage-title" className={styles.title}>
              <HardDrive size={17} aria-hidden />
              Colab 本地磁盘管理与清理
            </h3>
            <p className={styles.subtitle}>
              查看并释放当前 Colab 实例 SSD 上的模型缓存、下载残留、ComfyUI 临时文件与 HuggingFace 缓存（不影响 Google Drive 模型库）。
            </p>
          </div>
          <div className={styles.headerActions}>
            <button
              type="button"
              className={styles.iconBtn}
              title="刷新磁盘占用"
              aria-label="刷新磁盘占用"
              disabled={loading || cleaning}
              onClick={() => void loadStorage()}
            >
              <RefreshCw size={14} className={loading ? styles.spin : undefined} aria-hidden />
            </button>
            <button
              type="button"
              className={styles.iconBtn}
              title="关闭"
              aria-label="关闭"
              disabled={cleaning}
              onClick={onClose}
            >
              <X size={15} aria-hidden />
            </button>
          </div>
        </div>

        <div className={styles.body}>
          {(error || notice || warnings.length > 0) && (
            <div className={styles.alerts}>
              {error && <p className="error" role="alert" style={{ margin: 0 }}>{error}</p>}
              {notice && <p className="status" role="status" style={{ margin: 0 }}>{notice}</p>}
              {warnings.length > 0 && (
                <div className={styles.wildConfirmBox} role="status">
                  <AlertTriangle size={16} aria-hidden style={{ flex: 'none', marginTop: 2 }} />
                  <div>{warnings.join('；')}</div>
                </div>
              )}
            </div>
          )}

          {loading && !overview ? (
            <div className={styles.emptyState}>
              <Loader2 size={16} className={styles.spin} aria-hidden /> 正在扫描 Colab 本地磁盘…
            </div>
          ) : overview && disk && summary ? (
            <div className={styles.workspace}>
              <aside className={styles.sidebar} aria-label="磁盘概览与快捷清理">
                <div className={styles.diskCard}>
                  <div className={styles.diskHead}>
                    <span className={styles.diskHeadline}>
                      已用 {formatBytes(disk.used_bytes)} / {formatBytes(disk.total_bytes)}
                    </span>
                    <span className={styles.diskPct} data-tone={diskTone}>
                      {usedPct.toFixed(1)}%
                    </span>
                  </div>
                  <div className={styles.meterTrack} aria-hidden="true">
                    <span className={styles.meterFill} data-tone={diskTone} style={{ width: `${usedPct}%` }} />
                  </div>
                  <div className={styles.diskMetaRow}>
                    <span className={styles.diskFreeLabel} data-tone={diskTone}>
                      剩余可用 {formatBytes(disk.free_bytes)}
                    </span>
                  </div>
                  <div className={styles.policyRow}>
                    <span
                      className={styles.policyBadge}
                      title="由服务端环境变量 NATIVE_COMFY_LOCAL_AUTO_CLEANUP / NATIVE_COMFY_LOCAL_MIN_FREE_GB 控制"
                    >
                      <Sparkles size={12} aria-hidden />
                      {disk.auto_cleanup_enabled
                        ? `下载前自动 LRU 清理 · 保留 ${disk.min_free_gb} GiB`
                        : '自动 LRU 清理已关闭（仅 5 GiB 硬保护）'}
                    </span>
                    {overview.comfy_queue_busy && (
                      <span className={styles.policyBadge} data-tone="warn">
                        队列繁忙（运行 {overview.comfy_queue_running} / 排队 {overview.comfy_queue_pending}）
                      </span>
                    )}
                  </div>
                </div>

                <div className={styles.quickStack}>
                  <div className={styles.quickCard}>
                    <div className={styles.quickCardHead}>
                      <span className={styles.quickTitle}>可恢复本地模型</span>
                      <span className={styles.quickSize}>{formatBytes(summary.recoverable_models_bytes)}</span>
                    </div>
                    <p className={styles.quickDesc}>
                      共 {summary.recoverable_models_count} 个已登记模型；删除后下次运行自动回拉。
                    </p>
                    <div className={styles.quickActions}>
                      <button
                        type="button"
                        className="button secondary small"
                        disabled={busy || summary.recoverable_models_count === 0}
                        onClick={() => void runCleanup({
                          evict_recoverable_lru: { target_free_gb: disk.min_free_gb },
                          unload_models_after: unloadAfter && canUnload,
                        }, `按 LRU 释放至 ${disk.min_free_gb} GiB`)}
                      >
                        释放至 {disk.min_free_gb} GiB
                      </button>
                      <button
                        type="button"
                        className="button secondary small"
                        disabled={busy || summary.recoverable_models_count === 0}
                        onClick={() => void runCleanup({
                          evict_recoverable_lru: { all: true },
                          unload_models_after: unloadAfter && canUnload,
                        }, '清空全部可恢复模型')}
                      >
                        全部清空
                      </button>
                    </div>
                  </div>

                  <div className={styles.quickCardCompact}>
                    <div className={styles.quickCompactInfo}>
                      <div className={styles.quickCardHead}>
                        <span className={styles.quickTitle}>下载残留（.partial）</span>
                        <span className={styles.quickSize}>{formatBytes(summary.partial_transfers_bytes)}</span>
                      </div>
                      <p className={styles.quickDesc}>
                        {summary.partial_transfers_count} 个孤立未完成文件（跳过下载中）
                      </p>
                    </div>
                    <button
                      type="button"
                      className="button secondary small"
                      disabled={busy || summary.partial_transfers_count === 0}
                      onClick={() => void runCleanup({ clean_partials: true }, '清理下载残留')}
                    >
                      清理
                    </button>
                  </div>

                  <div className={styles.quickCardCompact}>
                    <div className={styles.quickCompactInfo}>
                      <div className={styles.quickCardHead}>
                        <span className={styles.quickTitle}>ComfyUI temp/</span>
                        <span className={styles.quickSize}>{formatBytes(summary.comfy_temp_bytes)}</span>
                      </div>
                      <p className={styles.quickDesc}>
                        {summary.comfy_temp_count} 个预览/中间文件{queueRunning ? '（运行中禁止）' : queueUnknown ? '（队列状态未知，暂不可清理）' : ''}
                      </p>
                    </div>
                    <button
                      type="button"
                      className="button secondary small"
                      disabled={busy || summary.comfy_temp_count === 0 || queueRunning || queueUnknown}
                      onClick={() => void runCleanup({ clean_comfy_temp: true }, '清理 ComfyUI 临时文件')}
                    >
                      清空
                    </button>
                  </div>

                  <div className={styles.quickCardCompact}>
                    <div className={styles.quickCompactInfo}>
                      <div className={styles.quickCardHead}>
                        <span className={styles.quickTitle}>HuggingFace 缓存</span>
                        <span className={styles.quickSize}>{formatBytes(summary.hf_cache_bytes)}</span>
                      </div>
                      <p className={styles.quickDesc}>
                        {summary.hf_cache_count} 个 hub/xet 文件（保留登录 token）
                      </p>
                    </div>
                    <button
                      type="button"
                      className="button secondary small"
                      disabled={busy || summary.hf_cache_count === 0}
                      onClick={() => void runCleanup({ clean_hf_cache: true }, '清理 HuggingFace 缓存')}
                    >
                      清理
                    </button>
                  </div>
                </div>

                <div className={styles.optionRow}>
                  <label className={styles.checkboxLabel}>
                    <input
                      type="checkbox"
                      checked={unloadAfter && canUnload}
                      disabled={!canUnload || busy}
                      onChange={(e) => setUnloadAfter(e.target.checked)}
                    />
                    <span>
                      删除模型后自动卸载 ComfyUI 显存驻留模型
                      <small className={styles.optionHint}>避免 Linux mmap 句柄占用导致空间延迟释放</small>
                    </span>
                  </label>
                  {!canUnload && (
                    <span className="muted small">
                      {queueUnknown ? '当前队列状态未知，清理时将跳过显存卸载' : '当前有任务运行中，清理时将跳过显存卸载'}
                    </span>
                  )}
                </div>
              </aside>

              <section className={styles.mainPane} aria-label="本地模型列表">
                <div className={styles.toolbar}>
                  <div className={styles.tabs} role="tablist" aria-label="本地模型分类">
                    <button
                      type="button"
                      role="tab"
                      aria-selected={tab === 'all'}
                      className={styles.tabBtn}
                      data-active={tab === 'all'}
                      onClick={() => setTab('all')}
                    >
                      全部 ({allModels.length})
                    </button>
                    <button
                      type="button"
                      role="tab"
                      aria-selected={tab === 'recoverable'}
                      className={styles.tabBtn}
                      data-active={tab === 'recoverable'}
                      onClick={() => setTab('recoverable')}
                    >
                      可恢复 ({summary.recoverable_models_count})
                    </button>
                    <button
                      type="button"
                      role="tab"
                      aria-selected={tab === 'wild'}
                      className={styles.tabBtn}
                      data-active={tab === 'wild'}
                      onClick={() => setTab('wild')}
                    >
                      未登记 ({summary.wild_models_count})
                    </button>
                  </div>

                  <div className={styles.filterGroup}>
                    <input
                      type="search"
                      className={styles.searchInput}
                      placeholder="按路径或类别筛选…"
                      aria-label="按路径或类别筛选本地模型"
                      value={query}
                      onChange={(e) => setQuery(e.target.value)}
                    />
                    <select
                      className={styles.sortSelect}
                      aria-label="排序方式"
                      value={sortMode}
                      onChange={(e) => setSortMode(e.target.value as SortMode)}
                    >
                      <option value="lru">最久未使用</option>
                      <option value="size_desc">体积从大到小</option>
                      <option value="name">路径名称</option>
                    </select>
                  </div>
                </div>

                <div className={styles.listBox}>
                  <div className={styles.listHead}>
                    <span>
                      显示 {filteredModels.length} 项 · 可恢复 {formatBytes(summary.recoverable_models_bytes)} · 野模型 {formatBytes(summary.wild_models_bytes)}
                    </span>
                    <div className={styles.quickActions}>
                      {tab !== 'wild' && (
                        <button
                          type="button"
                          className="button secondary small"
                          disabled={busy || selectableRecoverableInView.length === 0}
                          onClick={selectAllRecoverableInView}
                        >
                          全选当前可恢复
                        </button>
                      )}
                      {selectedModels.length > 0 && (
                        <button
                          type="button"
                          className="button secondary small"
                          disabled={busy}
                          onClick={clearSelection}
                        >
                          清空选择
                        </button>
                      )}
                    </div>
                  </div>

                  {filteredModels.length === 0 ? (
                    <div className={styles.emptyState}>当前筛选条件下没有本地模型文件。</div>
                  ) : (
                    <ul className={styles.modelList}>
                      {filteredModels.map((item) => {
                        const catBadge = formatModelCategoryBadge(item.category);
                        const checked = Boolean(selectedKeys[item.key]);
                        return (
                          <li key={item.key} className={styles.modelItem}>
                            <label
                              className={styles.modelRow}
                              data-active={item.active}
                              data-selected={checked}
                            >
                              <input
                                type="checkbox"
                                checked={checked}
                                disabled={item.active || busy}
                                aria-label={`选择 ${item.key}`}
                                onChange={() => toggleModel(item)}
                              />
                              <div className={styles.modelInfo}>
                                <div className={styles.modelNameLine}>
                                  <span className={styles.badge}>{catBadge.short}</span>
                                  <span className={styles.modelPath}>{item.name}</span>
                                </div>
                                <div className={styles.modelSub}>
                                  {item.wild ? (
                                    <span className={styles.badge} data-tone="warn">
                                      <ShieldAlert size={11} aria-hidden />
                                      未登记（不可自动回拉）
                                    </span>
                                  ) : (
                                    <span className={styles.badge} data-tone="ok">
                                      可恢复{item.drive_backed && item.source_backed
                                        ? ' · Drive + 外链'
                                        : item.drive_backed
                                          ? ' · Drive'
                                          : ' · 外链'}
                                    </span>
                                  )}
                                  {item.active && (
                                    <span className={styles.badge} data-tone="busy">使用中 / 已保护</span>
                                  )}
                                  <span>
                                    最近使用：{item.last_used_at ? formatRelativePreparedAt(item.last_used_at) : '未知'}
                                  </span>
                                </div>
                              </div>
                              <span className={styles.modelSize}>{formatBytes(item.size)}</span>
                            </label>
                          </li>
                        );
                      })}
                    </ul>
                  )}
                </div>

                {selectedWildCount > 0 && (
                  <label className={styles.wildConfirmBox}>
                    <input
                      type="checkbox"
                      checked={confirmWild}
                      disabled={busy}
                      onChange={(e) => setConfirmWild(e.target.checked)}
                      style={{ marginTop: 2 }}
                    />
                    <span>
                      已勾选 <b>{selectedWildCount}</b> 个未登记在模型库的野模型。我确认这些文件删除后<strong>无法自动从 Drive 或外链恢复</strong>。
                    </span>
                  </label>
                )}
              </section>
            </div>
          ) : null}
        </div>

        <div className={styles.footer}>
          <span className={styles.footerSummary}>
            {selectedModels.length > 0
              ? `已选 ${selectedModels.length} 个模型，预计释放 ${formatBytes(selectedTotalBytes)}`
              : '勾选右侧模型可批量删除，或使用左侧快捷清理'}
          </span>
          <div className={styles.footerActions}>
            <button
              type="button"
              className="button secondary"
              disabled={cleaning}
              onClick={onClose}
            >
              关闭
            </button>
            <button
              type="button"
              className="button"
              disabled={
                busy ||
                selectedModels.length === 0 ||
                (selectedWildCount > 0 && !confirmWild)
              }
              onClick={() => void runCleanup({
                models: selectedModels.map((item) => ({
                  category: item.category,
                  name: item.name,
                  ...(item.rel_path ? { rel_path: item.rel_path } : {}),
                  wild: item.wild,
                })),
                allow_wild: selectedWildCount > 0 ? confirmWild : false,
                unload_models_after: unloadAfter && canUnload,
              }, '删除所选本地模型')}
            >
              {cleaning ? <Loader2 size={14} className={styles.spin} aria-hidden /> : <Trash2 size={14} aria-hidden />}
              {cleaning ? '正在清理…' : `删除所选 (${selectedModels.length})`}
            </button>
          </div>
        </div>
      </div>
    </dialog>
  );
}
