import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  AlertCircle,
  Check,
  CheckCircle2,
  ChevronRight,
  Clock,
  Cloud,
  Copy,
  Download,
  Eye,
  EyeOff,
  FolderKanban,
  Globe,
  HardDrive,
  History,
  Loader2,
  PackageCheck,
  RefreshCw,
  Search,
  SlidersHorizontal,
  Square,
  Star,
  X,
} from 'lucide-react';
import {
  ApiError,
  apiFetch,
  apiMessage,
  getModelDownloadPriority,
  MODEL_DOWNLOAD_PRIORITY_EVENT,
  saveModelDownloadPriority,
  type ModelDownloadPriority,
} from '../lib/gpu-api';
import {
  applyPrefsToWorkflows,
  countExplicitDeclarations,
  filterDriveWorkflows,
  formatDuration,
  formatKiB,
  formatMiB,
  formatModelCategoryBadge,
  formatRelativePreparedAt,
  sortDriveWorkflows,
  sortPreparedModels,
  splitModelName,
  summarizePreparation,
  summarizeWorkflowCounts,
  workflowItemKey,
  type DriveWorkflowItem,
  type Preparation,
  type PreparedModel,
  type WorkflowFilterCategory,
  type WorkflowPrefsResponse,
  type WorkflowSortMode,
} from '../lib/native-model-prep';
import { NativeWorkflowManageDialog } from './NativeWorkflowManageDialog';
import { Segmented } from './ui';
import styles from './NativeModelPreparation.module.css';

export type { DriveWorkflowItem } from '../lib/native-model-prep';

type InputMode = 'drive' | 'manual';

const PREP_PATH = '/api/gpu/native/model-preparation';
const WORKFLOWS_PATH = '/api/gpu/native/workflows';
const WORKFLOW_PREFS_PATH = '/api/gpu/native/workflow-prefs';
const SAVED_WORKFLOW_PREF_KEY = 'studio-native-prep-workflow';

const phases: Record<PreparedModel['state'], string> = {
  pending: '等待中',
  downloading: '下载中',
  ready: '已就绪',
  failed: '准备失败',
};

const sources: Record<NonNullable<PreparedModel['source']>, string> = {
  external: '外部来源',
  drive: 'Drive',
  local: '本地命中',
};

function workflowKey(item: Pick<DriveWorkflowItem, 'source' | 'path'>): string {
  return workflowItemKey(item);
}

function parseWorkflowKey(key: string): { source: 'comfy' | 'warmup'; path: string } | null {
  const idx = key.indexOf(':');
  if (idx <= 0) return null;
  const source = key.slice(0, idx);
  const path = key.slice(idx + 1);
  if ((source !== 'comfy' && source !== 'warmup') || !path) return null;
  return { source, path };
}

function loadSavedWorkflowKey(): string {
  try { return localStorage.getItem(SAVED_WORKFLOW_PREF_KEY) || ''; } catch { return ''; }
}

function persistWorkflowKey(key: string) {
  try {
    if (key) localStorage.setItem(SAVED_WORKFLOW_PREF_KEY, key);
    else localStorage.removeItem(SAVED_WORKFLOW_PREF_KEY);
  } catch { /* browser storage unavailable */ }
}

function StateIcon({ state }: { state: PreparedModel['state'] }) {
  if (state === 'ready') {
    return <CheckCircle2 size={15} strokeWidth={2} className={styles.stateIcon} data-state={state} aria-hidden />;
  }
  if (state === 'downloading') {
    return <Loader2 size={15} strokeWidth={2} className={styles.stateIcon} data-state={state} aria-hidden />;
  }
  if (state === 'failed') {
    return <AlertCircle size={15} strokeWidth={2} className={styles.stateIcon} data-state={state} aria-hidden />;
  }
  return <Clock size={15} strokeWidth={1.9} className={styles.stateIcon} data-state={state} aria-hidden />;
}

function SourceIcon({ source }: { source: NonNullable<PreparedModel['source']> }) {
  if (source === 'local') return <HardDrive size={11} strokeWidth={2} aria-hidden />;
  if (source === 'drive') return <Cloud size={11} strokeWidth={2} aria-hidden />;
  return <Globe size={11} strokeWidth={2} aria-hidden />;
}

export function NativeModelPreparation() {
  const [mode, setMode] = useState<InputMode>('drive');
  const [driveWorkflows, setDriveWorkflows] = useState<DriveWorkflowItem[]>([]);
  const [categories, setCategories] = useState<string[]>([]);
  const [driveAccountId, setDriveAccountId] = useState<string | null>(null);
  const [workflowsLoaded, setWorkflowsLoaded] = useState(false);
  const [loadingWorkflows, setLoadingWorkflows] = useState(false);
  const [selectedKey, setSelectedKey] = useState<string>(() => loadSavedWorkflowKey());
  const [searchQuery, setSearchQuery] = useState('');
  const [activeCategory, setActiveCategory] = useState<WorkflowFilterCategory>('__all__');
  const [sortMode, setSortMode] = useState<WorkflowSortMode>('recent_prep');
  const [showHidden, setShowHidden] = useState(false);
  const [manageOpen, setManageOpen] = useState(false);
  const [updatingPrefKey, setUpdatingPrefKey] = useState('');
  const [workflow, setWorkflow] = useState('');
  const [saveName, setSaveName] = useState('');
  const [savingWorkflow, setSavingWorkflow] = useState(false);
  const [confirmOverwrite, setConfirmOverwrite] = useState(false);
  const [confirmDelete, setConfirmDelete] = useState(false);
  const [deletingWorkflow, setDeletingWorkflow] = useState(false);
  const [declarations, setDeclarations] = useState('');
  const [id, setId] = useState('');
  const [result, setResult] = useState<Preparation>();
  const [notice, setNotice] = useState('');
  const [error, setError] = useState('');
  const [sending, setSending] = useState(false);
  const [downloadPriority, setDownloadPriority] = useState<ModelDownloadPriority>('drive_first');
  const [priorityBusy, setPriorityBusy] = useState(false);
  const [copiedPath, setCopiedPath] = useState('');
  const initialFetched = useRef(false);
  const copyTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const pendingPrepRef = useRef<{ jobId: string; workflowKey: string } | null>(null);

  useEffect(() => () => {
    if (copyTimerRef.current) clearTimeout(copyTimerRef.current);
  }, []);

  const loadDownloadPriority = useCallback(async () => {
    try {
      const data = await getModelDownloadPriority();
      setDownloadPriority(data.priority === 'external_first' ? 'external_first' : 'drive_first');
    } catch {
      /* keep default priority if read fails */
    }
  }, []);

  useEffect(() => {
    const onChanged = (event: Event) => {
      const detail = (event as CustomEvent<ModelDownloadPriority>).detail;
      if (detail === 'drive_first' || detail === 'external_first') {
        setDownloadPriority(detail);
      }
    };
    window.addEventListener(MODEL_DOWNLOAD_PRIORITY_EVENT, onChanged);
    return () => window.removeEventListener(MODEL_DOWNLOAD_PRIORITY_EVENT, onChanged);
  }, []);

  async function switchDownloadPriority(next: ModelDownloadPriority) {
    if (priorityBusy || next === downloadPriority) return;
    setPriorityBusy(true);
    setError('');
    setNotice('');
    try {
      const saved = await saveModelDownloadPriority(next);
      const resolved = saved.priority === 'external_first' ? 'external_first' : 'drive_first';
      setDownloadPriority(resolved);
      const label = resolved === 'external_first' ? '外链优先' : '云盘优先';
      setNotice(
        saved.live_synced
          ? `下载优先级已热切换为「${label}」（对新任务与排队中模型立即生效，不中断正在下载的文件）`
          : `下载优先级已切换为「${label}」（对新任务立即生效）`,
      );
    } catch (cause) {
      setError(apiMessage(cause));
    } finally {
      setPriorityBusy(false);
    }
  }

  const pickFallbackKey = useCallback((list: DriveWorkflowItem[], allowHidden: boolean): string => {
    const visible = allowHidden ? list : list.filter(item => !item.hidden);
    const pool = visible.length > 0 ? visible : list;
    const ordered = sortDriveWorkflows(pool, 'recent_prep');
    return ordered[0] ? workflowKey(ordered[0]) : '';
  }, []);

  const loadWorkflows = useCallback(async (refresh = false, preferredKey?: string) => {
    setLoadingWorkflows(true);
    if (refresh) {
      setError('');
      setNotice('');
    }
    try {
      const suffix = refresh ? '?refresh=true' : '';
      const data = await apiFetch<{
        workflows: DriveWorkflowItem[];
        categories?: string[];
        drive_account_id?: string | null;
      }>(WORKFLOWS_PATH + suffix, undefined, 25_000);
      const list = Array.isArray(data.workflows) ? data.workflows : [];
      setDriveWorkflows(list);
      setCategories(Array.isArray(data.categories) ? data.categories : []);
      setDriveAccountId(typeof data.drive_account_id === 'string' ? data.drive_account_id : null);
      setWorkflowsLoaded(true);
      setSelectedKey(current => {
        const target = preferredKey || current || loadSavedWorkflowKey();
        const found = target ? list.find(item => workflowKey(item) === target) : undefined;
        if (found && (!found.hidden || preferredKey)) {
          persistWorkflowKey(target);
          return target;
        }
        const fallback = pickFallbackKey(list, false);
        persistWorkflowKey(fallback);
        return fallback;
      });
    } catch (cause) {
      setError(apiMessage(cause));
    } finally {
      setLoadingWorkflows(false);
    }
  }, [pickFallbackKey]);

  useEffect(() => {
    if (!id) return;
    let active = true;
    let timer: ReturnType<typeof setTimeout>;
    async function poll() {
      try {
        const status = await apiFetch<Preparation>(`${PREP_PATH}/${id}`);
        if (!active) return;
        setResult(status);
        setError('');
        if (status.state === 'preparing') {
          timer = setTimeout(() => void poll(), 1200);
        } else if (pendingPrepRef.current && pendingPrepRef.current.jobId === id) {
          const targetKey = pendingPrepRef.current.workflowKey;
          pendingPrepRef.current = null;
          if (status.state === 'ready') {
            const nowEpoch = Math.round(Date.now() / 1000);
            setDriveWorkflows(current =>
              current.map(item =>
                workflowKey(item) === targetKey ? { ...item, last_prepared_at: nowEpoch } : item,
              ),
            );
          }
        }
      } catch (cause) {
        if (active) setError(apiMessage(cause));
      }
    }
    void poll();
    return () => { active = false; clearTimeout(timer); };
  }, [id]);

  useEffect(() => {
    if (
      activeCategory !== '__all__' &&
      activeCategory !== '__favorites__' &&
      activeCategory !== '__uncategorized__' &&
      !categories.includes(activeCategory)
    ) {
      setActiveCategory('__all__');
    }
  }, [categories, activeCategory]);

  const workflowCounts = useMemo(
    () => summarizeWorkflowCounts(driveWorkflows, categories, { includeHiddenInBuckets: showHidden }),
    [driveWorkflows, categories, showHidden],
  );

  const visibleWorkflows = useMemo(() => {
    const filtered = filterDriveWorkflows(driveWorkflows, {
      query: searchQuery,
      category: activeCategory,
      showHidden,
    });
    return sortDriveWorkflows(filtered, sortMode);
  }, [driveWorkflows, searchQuery, activeCategory, showHidden, sortMode]);

  const selectedRef = parseWorkflowKey(selectedKey);
  const selectedItem = driveWorkflows.find(item => workflowKey(item) === selectedKey);
  const canSubmit = mode === 'drive' ? Boolean(selectedRef && selectedItem) : Boolean(workflow.trim());

  const explicitCount = useMemo(() => countExplicitDeclarations(declarations), [declarations]);
  const summary = useMemo(() => (result ? summarizePreparation(result) : null), [result]);
  const orderedModels = useMemo(
    () => (result?.models ? sortPreparedModels(result.models) : []),
    [result],
  );

  const handlePrefsUpdated = useCallback((prefs: WorkflowPrefsResponse) => {
    const nextCategories = Array.isArray(prefs.categories) ? prefs.categories : [];
    setCategories(nextCategories);
    setDriveWorkflows(current => {
      const merged = applyPrefsToWorkflows(current, prefs);
      setSelectedKey(sel => {
        const matched = merged.find(item => workflowKey(item) === sel);
        if (matched && (!matched.hidden || showHidden)) {
          return sel;
        }
        const fallback = pickFallbackKey(merged, showHidden);
        persistWorkflowKey(fallback);
        return fallback;
      });
      return merged;
    });
  }, [pickFallbackKey, showHidden]);

  async function quickPatchWorkflow(
    item: DriveWorkflowItem,
    patch: { favorite?: boolean; hidden?: boolean },
  ) {
    const key = workflowKey(item);
    if (updatingPrefKey) return;
    setUpdatingPrefKey(key);
    setError('');
    try {
      const body: Record<string, unknown> = {
        items: [{ source: item.source, path: item.path, ...patch }],
      };
      if (driveAccountId) body.account_id = driveAccountId;
      const updated = await apiFetch<WorkflowPrefsResponse>(
        WORKFLOW_PREFS_PATH,
        { method: 'PATCH', body: JSON.stringify(body) },
        15_000,
      );
      handlePrefsUpdated(updated);
      if (patch.hidden === true) {
        setNotice(`已从预热列表隐藏：${item.path}（可在「管理工作流」或勾选「显示已隐藏」中随时恢复）`);
      } else if (patch.hidden === false) {
        setNotice(`已恢复显示：${item.path}`);
      }
    } catch (cause) {
      setError(apiMessage(cause));
    } finally {
      setUpdatingPrefKey('');
    }
  }

  function copyModelPath(fullPath: string) {
    void navigator.clipboard?.writeText(fullPath).then(() => {
      setCopiedPath(fullPath);
      if (copyTimerRef.current) clearTimeout(copyTimerRef.current);
      copyTimerRef.current = setTimeout(() => {
        setCopiedPath(curr => (curr === fullPath ? '' : curr));
      }, 1500);
    }).catch(() => {});
  }

  async function prepare() {
    setSending(true); setError(''); setNotice(''); setId(''); setResult(undefined);
    pendingPrepRef.current = null;
    try {
      const dependencies = declarations.trim() ? JSON.parse(declarations) : [];
      const body = mode === 'drive'
        ? { workflow_ref: selectedRef, dependencies }
        : { workflow: JSON.parse(workflow), dependencies };
      const job = await apiFetch<{ id: string }>(PREP_PATH, { method: 'POST', body: JSON.stringify(body) }, 25_000);
      if (mode === 'drive' && selectedRef) {
        pendingPrepRef.current = { jobId: job.id, workflowKey: workflowKey(selectedRef) };
      }
      setResult({ state: 'preparing', models: [] });
      setId(job.id);
    } catch (cause) {
      setError(cause instanceof SyntaxError ? '请检查工作流或显式依赖的 JSON 格式。' : apiMessage(cause));
    } finally {
      setSending(false);
    }
  }

  async function saveToDrive(overwrite: boolean) {
    if (!workflow.trim() || !saveName.trim() || savingWorkflow) return;
    setSavingWorkflow(true);
    setError('');
    setNotice('');
    try {
      const parsed = JSON.parse(workflow);
      const data = await apiFetch<{ workflow: DriveWorkflowItem }>(WORKFLOWS_PATH, {
        method: 'POST',
        body: JSON.stringify({ name: saveName.trim(), workflow: parsed, overwrite }),
      }, 25_000);
      const savedKey = workflowKey(data.workflow);
      setConfirmOverwrite(false);
      persistWorkflowKey(savedKey);
      await loadWorkflows(false, savedKey);
      setMode('drive');
      setNotice(`已保存到 Drive：${data.workflow.source === 'warmup' ? '[API] ' : ''}${data.workflow.path}`);
    } catch (cause) {
      if (cause instanceof SyntaxError) {
        setError('请先填写有效的 ComfyUI 工作流 JSON。');
      } else if (cause instanceof ApiError && (cause.code === 'NATIVE_WORKFLOW_EXISTS' || cause.status === 409)) {
        setConfirmOverwrite(true);
      } else {
        setError(apiMessage(cause));
      }
    } finally {
      setSavingWorkflow(false);
    }
  }

  async function removeWarmupWorkflow() {
    if (!selectedItem || selectedItem.source !== 'warmup' || deletingWorkflow) return;
    setDeletingWorkflow(true);
    setError('');
    setNotice('');
    try {
      const query = new URLSearchParams({ source: selectedItem.source, path: selectedItem.path });
      await apiFetch(`${WORKFLOWS_PATH}?${query.toString()}`, { method: 'DELETE' }, 20_000);
      setConfirmDelete(false);
      persistWorkflowKey('');
      await loadWorkflows(false);
      setNotice(`已从预热列表移除：${selectedItem.path}`);
    } catch (cause) {
      setError(apiMessage(cause));
    } finally {
      setDeletingWorkflow(false);
    }
  }

  async function latest() {
    setError('');
    setNotice('');
    try {
      const status = await apiFetch<Preparation & { id: string }>(`${PREP_PATH}/latest`);
      setResult(status);
      setId(status.id);
    } catch (cause) {
      setError(apiMessage(cause));
    }
  }

  const isPreparing = result?.state === 'preparing';

  return <details className="foldable" onToggle={event => {
    if ((event.currentTarget as HTMLDetailsElement).open && !initialFetched.current) {
      initialFetched.current = true;
      void loadWorkflows(false);
      void loadDownloadPriority();
    }
  }}>
    <summary>
      <span className={styles.summaryTrigger}>
        <PackageCheck size={16} strokeWidth={1.8} aria-hidden />
        <span className={styles.summaryTitle}>检查并下载此工作流所需模型</span>
        {summary && summary.total > 0 && (
          <span className={styles.summaryPill} data-state={result?.state}>
            {result?.state === 'ready'
              ? `${summary.ready} / ${summary.total} 就绪`
              : result?.state === 'failed'
                ? `${summary.failed} 失败`
                : `${summary.ready} / ${summary.total} 准备中`}
          </span>
        )}
      </span>
    </summary>
    <div className="foldContent">
      <p className={styles.intro}>首次用酒馆等客户端调用前，可以先在这里把模型下载到当前实例。冷下载仍受客户端自身的请求超时限制。</p>

      <div className={styles.priorityBar} role="region" aria-label="模型下载优先级快捷切换">
        <div className={styles.priorityMeta}>
          <span className={styles.priorityTitle}>下载优先级</span>
          <span className={styles.priorityHint}>支持热切换，对新任务与排队中模型生效</span>
        </div>
        <div className={styles.priorityToggle} role="group" aria-label="下载优先级">
          <button
            type="button"
            className={styles.priorityBtn}
            aria-pressed={downloadPriority === 'drive_first'}
            data-active={downloadPriority === 'drive_first' ? 'true' : undefined}
            disabled={priorityBusy}
            onClick={() => void switchDownloadPriority('drive_first')}
          >
            <Cloud size={12} strokeWidth={2} aria-hidden />
            云盘优先
          </button>
          <button
            type="button"
            className={styles.priorityBtn}
            aria-pressed={downloadPriority === 'external_first'}
            data-active={downloadPriority === 'external_first' ? 'true' : undefined}
            disabled={priorityBusy}
            onClick={() => void switchDownloadPriority('external_first')}
          >
            <Globe size={12} strokeWidth={2} aria-hidden />
            外链优先
          </button>
        </div>
      </div>

      <Segmented<InputMode>
        ariaLabel="工作流来源"
        value={mode}
        onChange={next => {
          setMode(next);
          setError('');
          setConfirmOverwrite(false);
          setConfirmDelete(false);
          if (next === 'drive' && !workflowsLoaded && !loadingWorkflows) {
            void loadWorkflows(false);
          }
        }}
        options={[
          { value: 'drive', label: '从 Drive 选择' },
          { value: 'manual', label: '手动粘贴 / 上传' },
        ]}
      />

      {mode === 'drive' ? (
        <div className="field">
          <div className="actions nativeApiHeading">
            <label htmlFor="native-drive-workflow-search">Drive 工作流</label>
            <div className="actions">
              {driveWorkflows.length > 0 && (
                <button
                  type="button"
                  className="button ghost small"
                  disabled={loadingWorkflows || sending}
                  onClick={() => setManageOpen(true)}
                >
                  <FolderKanban size={14} strokeWidth={1.8} aria-hidden />
                  管理工作流
                </button>
              )}
              <button
                type="button"
                className="button ghost small"
                disabled={loadingWorkflows || sending}
                onClick={() => void loadWorkflows(true)}
              >
                <RefreshCw size={14} strokeWidth={1.8} className={loadingWorkflows ? styles.spinIcon : undefined} aria-hidden />
                {loadingWorkflows ? '刷新中…' : '刷新列表'}
              </button>
            </div>
          </div>
          {driveWorkflows.length > 0 ? (
            <>
              <div className={styles.wfToolbar}>
                <div className={styles.wfSearchWrap}>
                  <Search size={14} className={styles.wfSearchIcon} aria-hidden />
                  <input
                    id="native-drive-workflow-search"
                    type="text"
                    className={styles.wfSearchInput}
                    value={searchQuery}
                    placeholder="搜索工作流名称或架构…"
                    onChange={event => setSearchQuery(event.target.value)}
                  />
                  {searchQuery && (
                    <button
                      type="button"
                      className={styles.wfClearBtn}
                      aria-label="清空搜索"
                      onClick={() => setSearchQuery('')}
                    >
                      <X size={13} aria-hidden />
                    </button>
                  )}
                </div>
                <select
                  className={styles.wfSortSelect}
                  aria-label="工作流排序方式"
                  value={sortMode}
                  onChange={event => setSortMode(event.target.value as WorkflowSortMode)}
                >
                  <option value="recent_prep">常用 + 上次预热</option>
                  <option value="modified">最近修改</option>
                  <option value="name">名称</option>
                </select>
              </div>

              <div className={styles.wfFilterRow}>
                <div className={styles.wfChipGroup} role="tablist" aria-label="按模型架构筛选工作流">
                  <button
                    type="button"
                    role="tab"
                    aria-selected={activeCategory === '__all__'}
                    className={styles.wfChip}
                    data-active={activeCategory === '__all__' ? 'true' : undefined}
                    onClick={() => setActiveCategory('__all__')}
                  >
                    全部 <span className={styles.wfChipCount}>{showHidden ? workflowCounts.totalAll : workflowCounts.totalVisible}</span>
                  </button>
                  {(workflowCounts.favoriteCount > 0 || activeCategory === '__favorites__') && (
                    <button
                      type="button"
                      role="tab"
                      aria-selected={activeCategory === '__favorites__'}
                      className={styles.wfChip}
                      data-active={activeCategory === '__favorites__' ? 'true' : undefined}
                      onClick={() => setActiveCategory('__favorites__')}
                    >
                      ★ 常用 <span className={styles.wfChipCount}>{workflowCounts.favoriteCount}</span>
                    </button>
                  )}
                  {categories.map(cat => (
                    <button
                      key={cat}
                      type="button"
                      role="tab"
                      aria-selected={activeCategory === cat}
                      className={styles.wfChip}
                      data-active={activeCategory === cat ? 'true' : undefined}
                      onClick={() => setActiveCategory(cat)}
                    >
                      {cat} <span className={styles.wfChipCount}>{workflowCounts.byCategory[cat] || 0}</span>
                    </button>
                  ))}
                  {categories.length > 0 && (workflowCounts.uncategorizedCount > 0 || activeCategory === '__uncategorized__') && (
                    <button
                      type="button"
                      role="tab"
                      aria-selected={activeCategory === '__uncategorized__'}
                      className={styles.wfChip}
                      data-active={activeCategory === '__uncategorized__' ? 'true' : undefined}
                      onClick={() => setActiveCategory('__uncategorized__')}
                    >
                      未分类 <span className={styles.wfChipCount}>{workflowCounts.uncategorizedCount}</span>
                    </button>
                  )}
                </div>

                {workflowCounts.hiddenCount > 0 && (
                  <label className={styles.wfHiddenToggle}>
                    <input
                      type="checkbox"
                      checked={showHidden}
                      onChange={event => setShowHidden(event.target.checked)}
                    />
                    <span>显示已隐藏 ({workflowCounts.hiddenCount})</span>
                  </label>
                )}
              </div>

              <div className={styles.wfList} role="listbox" aria-label="可预热的 Drive 工作流">
                {visibleWorkflows.length > 0 ? (
                  visibleWorkflows.map(item => {
                    const key = workflowKey(item);
                    const isSelected = key === selectedKey;
                    const busyRow = updatingPrefKey === key;
                    return (
                      <div
                        key={key}
                        role="option"
                        tabIndex={0}
                        aria-selected={isSelected}
                        className={styles.wfRow}
                        data-selected={isSelected ? 'true' : undefined}
                        data-hidden={item.hidden ? 'true' : undefined}
                        onClick={() => {
                          setSelectedKey(key);
                          setConfirmDelete(false);
                          persistWorkflowKey(key);
                        }}
                        onKeyDown={event => {
                          if (event.key === 'Enter' || event.key === ' ') {
                            event.preventDefault();
                            setSelectedKey(key);
                            setConfirmDelete(false);
                            persistWorkflowKey(key);
                          }
                        }}
                      >
                        <span className={styles.wfRadio} aria-hidden>
                          {isSelected && <Check size={10} strokeWidth={3} />}
                        </span>
                        <div className={styles.wfRowMain}>
                          <div className={styles.wfRowTop}>
                            {item.source === 'warmup' && <span className={styles.wfApiTag}>API</span>}
                            <span className={styles.wfRowTitle}>{item.path}</span>
                            {item.category && <span className={styles.wfCatTag}>{item.category}</span>}
                            {item.hidden && <span className={styles.wfHiddenTag}>已隐藏</span>}
                          </div>
                          <div className={styles.wfRowMeta}>
                            <span>{formatRelativePreparedAt(item.last_prepared_at)}</span>
                            <span>·</span>
                            <span>{formatKiB(item.size)}</span>
                          </div>
                        </div>
                        <div className={styles.wfRowActions}>
                          <button
                            type="button"
                            className={styles.wfIconBtn}
                            data-active={item.favorite ? 'true' : undefined}
                            disabled={busyRow}
                            title={item.favorite ? '取消常用' : '标为常用'}
                            aria-label={item.favorite ? `取消常用 ${item.path}` : `标为常用 ${item.path}`}
                            onClick={event => {
                              event.stopPropagation();
                              void quickPatchWorkflow(item, { favorite: !item.favorite });
                            }}
                          >
                            <Star size={14} fill={item.favorite ? 'currentColor' : 'none'} aria-hidden />
                          </button>
                          <button
                            type="button"
                            className={styles.wfIconBtn}
                            data-hidden={item.hidden ? 'true' : undefined}
                            disabled={busyRow}
                            title={item.hidden ? '在预热列表中恢复显示' : '在预热列表中隐藏'}
                            aria-label={item.hidden ? `恢复显示 ${item.path}` : `隐藏 ${item.path}`}
                            onClick={event => {
                              event.stopPropagation();
                              void quickPatchWorkflow(item, { hidden: !item.hidden });
                            }}
                          >
                            {item.hidden ? <EyeOff size={14} aria-hidden /> : <Eye size={14} aria-hidden />}
                          </button>
                        </div>
                      </div>
                    );
                  })
                ) : (
                  <div className={styles.wfEmpty}>
                    <span>
                      {workflowCounts.totalVisible === 0 && !showHidden && workflowCounts.hiddenCount > 0
                        ? `当前全部 ${workflowCounts.hiddenCount} 个工作流均已隐藏。`
                        : '当前筛选条件下没有匹配的工作流。'}
                    </span>
                    <div className="actions">
                      {(searchQuery || activeCategory !== '__all__') && (
                        <button
                          type="button"
                          className="button ghost small"
                          onClick={() => {
                            setSearchQuery('');
                            setActiveCategory('__all__');
                          }}
                        >
                          重置筛选
                        </button>
                      )}
                      {!showHidden && workflowCounts.hiddenCount > 0 && (
                        <button
                          type="button"
                          className="button ghost small"
                          onClick={() => setShowHidden(true)}
                        >
                          显示已隐藏 ({workflowCounts.hiddenCount})
                        </button>
                      )}
                    </div>
                  </div>
                )}
              </div>

              {selectedItem && (
                <div className={styles.wfSelectedSummary}>
                  <span>
                    当前选中：
                    <span className={styles.wfSelectedPath}>
                      {selectedItem.source === 'warmup' ? '[API] ' : ''}{selectedItem.path}
                    </span>
                  </span>
                  {selectedItem.category && <span className={styles.wfCatTag}>{selectedItem.category}</span>}
                </div>
              )}

              <div className="actions nativeApiHeading">
                <span className="muted small">
                  {selectedItem?.source === 'warmup'
                    ? '自定义保存的 API 预热工作流（独立存放，不影响原生 ComfyUI 侧边栏）。'
                    : '读取原生 ComfyUI 保存在 Drive 的工作流，自动识别所需模型；隐藏仅作用于预热列表。'}
                </span>
                {selectedItem?.source === 'warmup' && (
                  confirmDelete ? (
                    <span className="actions">
                      <button
                        type="button"
                        className="button danger small"
                        disabled={deletingWorkflow}
                        onClick={() => void removeWarmupWorkflow()}
                      >
                        {deletingWorkflow ? '移除中…' : '确认移除'}
                      </button>
                      <button
                        type="button"
                        className="button ghost small"
                        disabled={deletingWorkflow}
                        onClick={() => setConfirmDelete(false)}
                      >
                        取消
                      </button>
                    </span>
                  ) : (
                    <button
                      type="button"
                      className="button ghost small"
                      onClick={() => setConfirmDelete(true)}
                    >
                      从列表移除
                    </button>
                  )
                )}
              </div>
            </>
          ) : (
            <p className="status">
              {loadingWorkflows
                ? '正在读取 Drive 工作流列表…'
                : 'Drive 中暂无已保存的工作流。可在原生 ComfyUI 中保存工作流后点击「刷新列表」，或切换到「手动粘贴 / 上传」保存到 Drive。'}
            </p>
          )}
        </div>
      ) : (
        <>
          <label className="field">ComfyUI 工作流 JSON
            <input type="file" accept=".json,application/json" onChange={async e => {
              const file = e.target.files?.[0];
              if (file) {
                try {
                  setWorkflow(await file.text());
                  setSaveName(curr => curr.trim() || file.name);
                  setConfirmOverwrite(false);
                } catch (cause) {
                  setError(apiMessage(cause));
                }
              }
            }} />
            <textarea
              rows={5}
              value={workflow}
              onChange={e => { setWorkflow(e.target.value); setConfirmOverwrite(false); }}
              placeholder="粘贴 API 格式或原生工作流 JSON"
            />
          </label>
          <div className="field">
            <label htmlFor="native-save-workflow-name">保存到 Drive 下拉列表（可选）</label>
            <div className="actions">
              <input
                id="native-save-workflow-name"
                style={{ flex: '1 1 200px' }}
                value={saveName}
                maxLength={200}
                onChange={e => { setSaveName(e.target.value); setConfirmOverwrite(false); }}
                placeholder="例如：anima-v1.json"
              />
              <button
                type="button"
                className="button secondary"
                disabled={savingWorkflow || !workflow.trim() || !saveName.trim()}
                onClick={() => void saveToDrive(false)}
              >
                {savingWorkflow ? '保存中…' : '保存到 Drive'}
              </button>
            </div>
            {confirmOverwrite && (
              <div className="actions status" role="alert">
                <span>同名工作流已存在，是否覆盖保存？</span>
                <button
                  type="button"
                  className="button danger small"
                  disabled={savingWorkflow}
                  onClick={() => void saveToDrive(true)}
                >
                  确认覆盖
                </button>
                <button
                  type="button"
                  className="button ghost small"
                  disabled={savingWorkflow}
                  onClick={() => setConfirmOverwrite(false)}
                >
                  取消
                </button>
              </div>
            )}
            <span className="muted small">原生工作流自动存入 ComfyUI 工作流目录；纯 API 工作流独立存入预热目录并标记 [API]。</span>
          </div>
        </>
      )}

      <details className={styles.explicitDetails}>
        <summary className={styles.explicitSummary}>
          <ChevronRight size={14} strokeWidth={2} className={styles.explicitChevron} aria-hidden />
          <SlidersHorizontal size={13} strokeWidth={1.8} aria-hidden />
          <span>显式模型依赖（可选）</span>
          {declarations.trim() && (
            <span
              className={styles.explicitBadge}
              data-invalid={explicitCount === null ? 'true' : undefined}
            >
              {explicitCount === null ? 'JSON 格式有误' : `已填 ${explicitCount} 项`}
            </span>
          )}
        </summary>
        <div className={styles.explicitBody}>
          <label className="field">自定义模型依赖声明
            <textarea
              rows={3}
              value={declarations}
              onChange={e => setDeclarations(e.target.value)}
              placeholder={'[{"category":"loras","name":"styles/example.safetensors"}]'}
            />
            <span className="muted small">自定义节点或动态模型名可填类别及相对路径。详细来源可在模型库绑定，也可在这里填写 url、sha256 和 size（字节）。</span>
          </label>
        </div>
      </details>

      <div className={styles.actionBar}>
        <button
          type="button"
          className="button"
          disabled={sending || !canSubmit || isPreparing}
          onClick={() => void prepare()}
        >
          {sending || isPreparing
            ? <Loader2 size={15} strokeWidth={2} className={styles.spinIcon} aria-hidden />
            : <Download size={15} strokeWidth={2} aria-hidden />}
          {isPreparing ? '检查下载中…' : '检查并下载'}
        </button>
        <button
          type="button"
          className="button secondary"
          disabled={sending}
          onClick={() => void latest()}
        >
          <History size={15} strokeWidth={1.8} aria-hidden />
          查看最近一次准备
        </button>
        {isPreparing && (
          <button
            type="button"
            className={`button ghost small ${styles.stopButton}`}
            onClick={() => { setId(''); setResult(undefined); setError(''); }}
          >
            <Square size={12} strokeWidth={2} aria-hidden />
            停止查看
          </button>
        )}
      </div>

      {notice && <p className="status" role="status">{notice}</p>}
      {error && <p className="status error" role="alert">{error}</p>}

      {result && summary && (
        <div className={styles.resultPanel}>
          <div
            className={styles.summaryBanner}
            data-state={result.state}
            data-empty={orderedModels.length === 0 ? 'true' : undefined}
            role="status"
          >
            <div className={styles.bannerLead}>
              {result.state === 'ready' && (
                <CheckCircle2 size={16} strokeWidth={2} className={styles.stateIcon} data-state="ready" aria-hidden />
              )}
              {result.state === 'preparing' && (
                <Loader2 size={16} strokeWidth={2} className={styles.stateIcon} data-state="downloading" aria-hidden />
              )}
              {result.state === 'failed' && (
                <AlertCircle size={16} strokeWidth={2} className={styles.stateIcon} data-state="failed" aria-hidden />
              )}
              <span className={styles.bannerLeadText}>{summary.headline}</span>
            </div>

            <div className={styles.bannerMeta}>
              {summary.sources.local > 0 && (
                <span className={styles.bannerChip}>
                  <HardDrive size={11} strokeWidth={2} aria-hidden />
                  本地命中 {summary.sources.local}
                </span>
              )}
              {summary.sources.drive > 0 && (
                <span className={styles.bannerChip}>
                  <Cloud size={11} strokeWidth={2} aria-hidden />
                  Drive {summary.sources.drive}
                </span>
              )}
              {summary.sources.external > 0 && (
                <span className={styles.bannerChip}>
                  <Globe size={11} strokeWidth={2} aria-hidden />
                  外部 {summary.sources.external}
                </span>
              )}
              {summary.totalBytes > 0 && isPreparing && (
                <span>{formatMiB(summary.bytes)} / {formatMiB(summary.totalBytes)}</span>
              )}
              {summary.elapsedSeconds !== null && (
                <span>{formatDuration(summary.elapsedSeconds)}</span>
              )}
            </div>

            {isPreparing && (
              <div
                className={styles.bannerProgress}
                data-indeterminate={summary.percent === null ? 'true' : undefined}
                role="progressbar"
                aria-label="模型准备总进度"
                aria-valuemin={0}
                aria-valuemax={100}
                aria-valuenow={summary.percent ?? undefined}
              >
                <span
                  className={styles.bannerProgressFill}
                  style={summary.percent !== null ? { width: `${summary.percent}%` } : undefined}
                />
              </div>
            )}
          </div>

          {result.evicted && result.evicted.length > 0 && (() => {
            const totalEvictedBytes = result.evicted.reduce((acc, item) => acc + (item.size || 0), 0);
            return (
              <p className="status" role="status">
                下载前已自动清理 {result.evicted.length} 个最久未用本地模型（释放 {formatMiB(totalEvictedBytes)}），保障磁盘保留水位。
              </p>
            );
          })()}

          {orderedModels.length > 0 && (
            <div className={styles.modelList} role="list" aria-label="模型准备清单">
              {orderedModels.map(model => {
                const fullPath = `${model.category}/${model.name}`;
                const badge = formatModelCategoryBadge(model.category);
                const { dir, file } = splitModelName(model.name);
                const pct = model.state === 'downloading' && model.total
                  ? Math.min(100, Math.max(0, Math.round(((model.bytes || 0) / model.total) * 100)))
                  : null;
                const copied = copiedPath === fullPath;

                return (
                  <div
                    key={fullPath}
                    className={styles.modelRow}
                    data-state={model.state}
                    role="listitem"
                  >
                    <div className={styles.modelMain}>
                      <StateIcon state={model.state} />
                      <span
                        className={styles.catBadge}
                        data-tone={badge.tone}
                        title={badge.raw}
                      >
                        {badge.short}
                      </span>
                      <span className={styles.modelName} title={fullPath}>
                        {dir && <span className={styles.modelDir}>{dir}</span>}
                        {file}
                      </span>
                      <div className={styles.modelMeta}>
                        {model.source && (
                          <span className={styles.sourceTag} title={model.host || undefined}>
                            <SourceIcon source={model.source} />
                            {sources[model.source]}
                            {model.host ? ` · ${model.host}` : ''}
                          </span>
                        )}
                        {model.state !== 'ready' && (
                          <span className={styles.stateTag} data-state={model.state}>
                            {pct !== null ? `${pct}%` : phases[model.state]}
                          </span>
                        )}
                        {model.attempt && model.attempt > 1 ? (
                          <span>第 {model.attempt} 次</span>
                        ) : null}
                        {model.seconds !== undefined && (
                          <span className={styles.durationText}>{formatDuration(model.seconds)}</span>
                        )}
                        <button
                          type="button"
                          className={styles.copyBtn}
                          data-copied={copied ? 'true' : undefined}
                          title={copied ? '已复制路径' : `复制路径 ${fullPath}`}
                          aria-label={copied ? `已复制 ${fullPath}` : `复制模型路径 ${fullPath}`}
                          onClick={() => copyModelPath(fullPath)}
                        >
                          {copied
                            ? <Check size={13} strokeWidth={2.2} aria-hidden />
                            : <Copy size={13} strokeWidth={1.8} aria-hidden />}
                        </button>
                      </div>
                    </div>

                    {((model.state === 'downloading' && model.total)
                      || model.fallback
                      || model.integrity === 'transport'
                      || model.error) && (
                      <div className={styles.modelSub}>
                        {model.state === 'downloading' && model.total ? (
                          <div className={styles.progressRow}>
                            <div
                              className={styles.progressTrack}
                              role="progressbar"
                              aria-label={`${model.name} 下载进度`}
                              aria-valuemin={0}
                              aria-valuemax={model.total}
                              aria-valuenow={model.bytes || 0}
                            >
                              <span
                                className={styles.progressFill}
                                style={{ width: `${pct ?? 0}%` }}
                              />
                            </div>
                            <span className={styles.progressStats}>
                              {formatMiB(model.bytes || 0)} / {formatMiB(model.total)}
                            </span>
                          </div>
                        ) : null}
                        {model.integrity === 'transport' && (
                          <span className={styles.subNote}>下载长度已校验，来源 SHA-256 未提供</span>
                        )}
                        {model.fallback && (
                          <span className={styles.fallbackNote}>
                            {model.source === 'external'
                              ? `Drive 失败，已尝试外部来源 · ${model.fallback}`
                              : model.source === 'drive'
                                ? `外部来源失败，已尝试 Drive · ${model.fallback}`
                                : `已回退下载 · ${model.fallback}`}
                          </span>
                        )}
                        {model.error && (
                          <p className={styles.errorNote}>{model.error}</p>
                        )}
                      </div>
                    )}
                  </div>
                );
              })}
            </div>
          )}
        </div>
      )}
    </div>
    <NativeWorkflowManageDialog
      open={manageOpen}
      workflows={driveWorkflows}
      categories={categories}
      accountId={driveAccountId}
      onClose={() => setManageOpen(false)}
      onPrefsUpdated={handlePrefsUpdated}
    />
  </details>;
}
