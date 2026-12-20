import { useCallback, useEffect, useMemo, useRef, useState, type MouseEvent } from 'react';
import {
  Zap, Search, RefreshCw, Image as ImageIcon, Film, Loader, ChevronRight, ChevronDown,
  Square, RotateCcw, Trash2, Layers, Eraser, Terminal, ScanText,
  SlidersHorizontal, X, Workflow, Cpu, ArrowLeftRight, Sparkles, Copy,
} from 'lucide-react';
import { apiMessage } from '../lib/api-client';
import {
  listGpuHistoryJobs,
  type GpuJobSummary,
  type GpuWorkflow,
} from '../lib/gpu-api';
import {
  formatReverseModelLabel,
  formatReverseStyleLabel,
  reverseJobThumbnailUrl,
} from '../lib/reverse-api';
import {
  clearLlmGenerations,
  deleteLlmGeneration,
  getLlmGeneration,
  listLlmGenerations,
  type LlmGeneration,
} from '../lib/llm-api';
import styles from '../gpu.module.css';
import { formatDateTime, progressPercent, readableState, terminalStates } from '../lib/ui-helpers';
import { jobStageLabel, jobStateLabel } from '../lib/job-stage-rows';
import { formatAllocationRetryHeadline } from '../lib/allocation-retry-copy';
import { canRetainJobInstance, gpuLabel } from '../lib/gpu-label';
import {
  groupJobsByBatch,
  partitionTimelineEntries,
  toTimestamp,
  type DateBucketKey,
  type JobBatchEntry,
  type JobDisplayEntry,
} from '../lib/history-grouping';
import {
  isActiveJobSummary,
  jobFilterToHistoryParams,
  jobSummaryId,
  matchesJobHistoryFilter,
  mergeCursorPage,
  overlayLiveSummaries,
  refreshHistoryRows,
} from '../lib/history-pagination';
import { isSystemJob } from '../lib/project-label';
import { workflowTitle } from '../lib/workflow-copy';
import { ConfirmDialog } from '../components/Feedback';

// 与后端 scheduler.ACTIVE_STATES 对应：前四个算排队，后面算运行。
const WAITING = ['queued', 'validating', 'waiting_for_capacity', 'allocating'];
const RUNNING = ['preparing', 'loading', 'running', 'uploading', 'cleaning_up', 'cleanup_pending'];
const DONE = ['completed', 'succeeded'];
const FAILED = ['failed', 'failed_final', 'cancelled', 'cancelled_local', 'blocked'];

type Filter = 'all' | 'running' | 'completed' | 'failed' | string;
export type JobClearRequest = { scope?: 'all_terminal' | 'failed_cancelled' | 'mock'; jobIds?: string[]; includeSystem?: boolean };

type LlmDisplayEntry = {
  kind: 'llm';
  key: string;
  item: LlmGeneration;
  latestCreatedAt: string;
  allTerminal: boolean;
};

type TimelineDisplayEntry = JobDisplayEntry | LlmDisplayEntry;

type PendingClearAction =
  | { kind: 'gpu'; title: string; description: string; request: JobClearRequest }
  | { kind: 'llm'; title: string; description: string; ids: string[] };

export function TasksPanel({
  jobs,
  active = true,
  activeJobsCount,
  historyRefreshSeq = 0,
  embedded = false,
  showSystemJobs = false,
  onShowSystemJobsChange,
  workflows = [],
  error,
  refreshing,
  clearingHistory = false,
  onRefresh,
  onCancel,
  onRetry,
  onDetail,
  onLlmDetail,
  onLlmDeleted,
  onLlmCleared,
  removedLlmEvent,
  onRetain,
  onInstance,
  onClearHistory,
  selectedId,
  selectedLlmId,
}: {
  jobs: GpuJobSummary[];
  active?: boolean;
  activeJobsCount?: number;
  historyRefreshSeq?: number;
  embedded?: boolean;
  showSystemJobs?: boolean;
  onShowSystemJobsChange?: (show: boolean) => void;
  workflows?: GpuWorkflow[];
  error: string;
  refreshing: boolean;
  clearingHistory?: boolean;
  onRefresh: () => void;
  onCancel: (id: string) => void;
  onRetry?: (id: string) => void;
  onDetail: (job: GpuJobSummary) => void;
  onLlmDetail?: (item: LlmGeneration) => void;
  onLlmDeleted?: (id: string) => void;
  onLlmCleared?: () => void;
  removedLlmEvent?: { id: string; seq: number } | null;
  selectedId?: string;
  selectedLlmId?: string;
  onRetain?: (job: GpuJobSummary) => void;
  onInstance?: (job: GpuJobSummary) => void;
  onClearHistory?: (request: JobClearRequest) => Promise<void> | void;
}) {
  const [filter, setFilter] = useState<Filter>('all');
  const [jobKind, setJobKind] = useState<'all' | 'reverse' | 'caption' | 'lora_train' | 'fizgig_native' | 'prompts'>('all');
  const [query, setQuery] = useState('');
  const [historyItems, setHistoryItems] = useState<GpuJobSummary[]>([]);
  const [historyNextCursor, setHistoryNextCursor] = useState<string | null>(null);
  const [historyLoaded, setHistoryLoaded] = useState(false);
  const [historyLoading, setHistoryLoading] = useState(false);
  const [historyLoadingMore, setHistoryLoadingMore] = useState(false);
  const [historyError, setHistoryError] = useState('');
  const historyRequestRef = useRef<AbortController | null>(null);
  const historySeqRef = useRef(0);
  useEffect(() => {
    const updated = refreshHistoryRows(historyItems, jobs, jobSummaryId);
    if (updated !== historyItems) setHistoryItems((prev) => prev === historyItems ? updated : prev);
  }, [historyItems, jobs]);
  const [llmPage, setLlmPage] = useState<Awaited<ReturnType<typeof listLlmGenerations>> | null>(null);
  const llmItems = llmPage?.items || [];
  const llmRequest = useRef<AbortController | null>(null);
  const [llmRevision, setLlmRevision] = useState(0);
  const [llmLoading, setLlmLoading] = useState(false);
  const [llmError, setLlmError] = useState('');
  const [llmNotice, setLlmNotice] = useState('');
  const [llmClearing, setLlmClearing] = useState(false);
  const [expandedLlmId, setExpandedLlmId] = useState<string>('');
  const [expandedLlmDetail, setExpandedLlmDetail] = useState<LlmGeneration | null>(null);
  const [limit, setLimit] = useState(30);
  const [stackBatches, setStackBatches] = useState(true);
  const [expandedBatches, setExpandedBatches] = useState<Set<string>>(() => new Set());
  const [collapsedBuckets, setCollapsedBuckets] = useState<Record<DateBucketKey, boolean>>({
    today: false,
    yesterday: false,
    older: true,
  });
  const [cleanupMenuOpen, setCleanupMenuOpen] = useState(false);
  const [mobileFiltersOpen, setMobileFiltersOpen] = useState(false);
  const [pendingClear, setPendingClear] = useState<PendingClearAction | null>(null);
  const [failedReverseThumbs, setFailedReverseThumbs] = useState<Set<string>>(() => new Set());
  const [failedThumbs, setFailedThumbs] = useState<Set<string>>(() => new Set());
  const [failedLlmThumbs, setFailedLlmThumbs] = useState<Set<string>>(() => new Set());
  const llmDetailReqIdRef = useRef<string>('');
  const lastHandledRemovedLlmSeqRef = useRef<number>(0);

  const markLlmThumbFailed = useCallback((key: string) => {
    setFailedLlmThumbs((curr) => {
      if (curr.has(key)) return curr;
      const next = new Set(curr);
      next.add(key);
      return next;
    });
  }, []);

  const markThumbFailed = useCallback((key: string) => {
    setFailedThumbs((curr) => {
      if (curr.has(key)) return curr;
      const next = new Set(curr);
      next.add(key);
      return next;
    });
  }, []);

  const loadLlmHistory = useCallback(async (offset = 0) => {
    llmRequest.current?.abort();
    const controller = new AbortController();
    llmRequest.current = controller;
    setLlmLoading(true);
    setLlmError('');
    try {
      const res = await listLlmGenerations({
        q: query.trim(),
        state: filter === 'all' ? null : filter === 'failed' ? 'failed_cancelled' : filter,
        limit: 100,
        offset,
        include_summary: true,
      }, controller.signal);
      if (controller.signal.aborted) return;
      setLlmPage((prev) => {
        if (!offset || !prev) return res;
        const items = new Map(prev.items.map((item) => [item.id, item]));
        for (const item of res.items) items.set(item.id, item);
        return { ...res, items: [...items.values()] };
      });
    } catch (cause) {
      if (!controller.signal.aborted) setLlmError(apiMessage(cause));
    } finally {
      if (!controller.signal.aborted) setLlmLoading(false);
    }
  }, [query, filter]);

  useEffect(() => {
    setLlmPage(null);
    setLlmLoading(true);
    const timer = window.setTimeout(() => void loadLlmHistory(), query.trim() ? 200 : 0);
    return () => {
      window.clearTimeout(timer);
      llmRequest.current?.abort();
    };
  }, [loadLlmHistory, query, llmRevision]);

  useEffect(() => {
    if (!removedLlmEvent?.id || removedLlmEvent.seq <= lastHandledRemovedLlmSeqRef.current) return;
    lastHandledRemovedLlmSeqRef.current = removedLlmEvent.seq;
    setLlmRevision((revision) => revision + 1);
    setExpandedLlmId((curr) => {
      if (curr === removedLlmEvent.id) {
        setExpandedLlmDetail(null);
        return '';
      }
      return curr;
    });
    setLlmNotice('已删除该条提示词记录及其缩略图。');
  }, [removedLlmEvent]);

  async function toggleLlmDetail(item: LlmGeneration) {
    if (onLlmDetail) {
      onLlmDetail(item);
      return;
    }
    if (expandedLlmId === item.id) {
      llmDetailReqIdRef.current = '';
      setExpandedLlmId('');
      setExpandedLlmDetail(null);
      return;
    }
    llmDetailReqIdRef.current = item.id;
    setExpandedLlmId(item.id);
    setExpandedLlmDetail(item);
    try {
      const detail = await getLlmGeneration(item.id);
      if (llmDetailReqIdRef.current === item.id) {
        setExpandedLlmDetail(detail);
      }
    } catch (cause) {
      if (llmDetailReqIdRef.current === item.id) {
        setLlmError(apiMessage(cause));
      }
    }
  }

  async function handleDeleteLlmItem(id: string) {
    setLlmError('');
    try {
      await deleteLlmGeneration(id);
      setLlmRevision((revision) => revision + 1);
      if (expandedLlmId === id) {
        setExpandedLlmId('');
        setExpandedLlmDetail(null);
      }
      onLlmDeleted?.(id);
      setLlmNotice('已删除该条提示词记录及其缩略图。');
    } catch (cause) {
      setLlmError(apiMessage(cause));
    }
  }

  async function executeClearLlmHistory(ids: string[]) {
    if (llmClearing) return;
    setLlmClearing(true);
    setLlmError('');
    setLlmNotice('');
    try {
      const res = await clearLlmGenerations({ generation_ids: ids });
      onLlmCleared?.();
      setLlmNotice(`已清理 ${res.deleted} 条提示词历史（同步删除 ${res.thumbs_deleted} 张缩略图）。`);
      setLlmRevision((revision) => revision + 1);
    } catch (cause) {
      setLlmError(apiMessage(cause));
    } finally {
      setLlmClearing(false);
    }
  }

  function requestClearLlmHistory() {
    const ids = llmPage?.terminal_ids;
    if (llmClearing || llmLoading || !ids?.length) return;
    setPendingClear({
      kind: 'llm',
      ids,
      title: '清理已结束提示词历史？',
      description: `将永久删除当前搜索和状态筛选下全部 ${ids.length} 条已结束的提示词记录及缩略图，包括尚未展开的记录。运行中的记录和 GPU 任务不受影响。`,
    });
  }

  const loadGpuHistory = useCallback(async (cursor: string | null = null) => {
    const isLoadMore = Boolean(cursor);
    historyRequestRef.current?.abort();
    const controller = new AbortController();
    historyRequestRef.current = controller;
    const seq = ++historySeqRef.current;
    if (isLoadMore) {
      setHistoryLoadingMore(true);
    } else {
      setHistoryLoading(true);
    }
    setHistoryError('');
    try {
      const params = jobFilterToHistoryParams(filter, showSystemJobs);
      const page = await listGpuHistoryJobs({ limit: 20, cursor, ...params }, controller.signal);
      if (controller.signal.aborted || seq !== historySeqRef.current) return;
      setHistoryItems((prev) => (isLoadMore ? mergeCursorPage(prev, page.items, jobSummaryId) : mergeCursorPage([], page.items, jobSummaryId)));
      setHistoryNextCursor(page.next_cursor);
      setHistoryLoaded(true);
    } catch (cause) {
      if (!controller.signal.aborted && seq === historySeqRef.current) {
        setHistoryError(apiMessage(cause));
      }
    } finally {
      if (!controller.signal.aborted && seq === historySeqRef.current) {
        setHistoryLoading(false);
        setHistoryLoadingMore(false);
      }
    }
  }, [filter, showSystemJobs]);

  useEffect(() => {
    if (!active || jobKind === 'prompts') return;
    setHistoryNextCursor(null);
    setLimit(30);
    void loadGpuHistory(null);
    return () => {
      historyRequestRef.current?.abort();
    };
  }, [active, jobKind, loadGpuHistory, historyRefreshSeq]);

  const stateOf = (job: GpuJobSummary) => String(job.state || 'queued').toLowerCase();
  const isActive = (job: GpuJobSummary) => !terminalStates.has(stateOf(job));

  const mergedGpuJobs = useMemo(() => {
    if (!historyLoaded) return jobs;
    return overlayLiveSummaries(
      historyItems,
      jobs,
      jobSummaryId,
      (item) => matchesJobHistoryFilter(item, filter, showSystemJobs),
      isActiveJobSummary,
    );
  }, [historyLoaded, historyItems, jobs, filter, showSystemJobs]);

  const allUniqueJobs = useMemo(() => {
    const seen = new Set<string>();
    return mergedGpuJobs.filter((job, index) => {
      const key = String(job.id || job.job_id || `job-${index}`);
      if (seen.has(key)) return false;
      seen.add(key);
      return true;
    });
  }, [mergedGpuJobs]);

  const systemJobsCount = useMemo(() => {
    const seen = new Set<string>();
    let total = 0;
    for (const job of [...jobs, ...historyItems]) {
      const key = jobSummaryId(job);
      if (!key || seen.has(key)) continue;
      seen.add(key);
      if (isSystemJob(job)) total += 1;
    }
    return total;
  }, [jobs, historyItems]);

  const uniqueJobs = useMemo(
    () => (showSystemJobs ? allUniqueJobs : allUniqueJobs.filter((job) => !isSystemJob(job))),
    [allUniqueJobs, showSystemJobs],
  );

  const counts = useMemo(() => {
    const loadedRunning = uniqueJobs.filter(isActive).length;
    const serverRunning = !showSystemJobs && typeof activeJobsCount === 'number'
      ? Math.max(activeJobsCount, loadedRunning)
      : loadedRunning;
    return {
      running: serverRunning,
      completed: uniqueJobs.filter((j) => DONE.includes(stateOf(j))).length,
      failed: uniqueJobs.filter((j) => FAILED.includes(stateOf(j))).length,
      terminal: uniqueJobs.filter((j) => terminalStates.has(stateOf(j))).length,
      mockTerminal: uniqueJobs.filter((j) => j.provider === 'mock' && terminalStates.has(stateOf(j))).length,
    };
  }, [uniqueJobs, showSystemJobs, activeJobsCount]);

  const llmCounts = useMemo(() => {
    const counts = llmPage?.state_counts || {};
    return {
      total: Object.values(counts).reduce((a, b) => a + b, 0),
      running: counts.running || 0,
      completed: counts.completed || 0,
      failed: (counts.failed || 0) + (counts.cancelled || 0),
      terminal: llmPage?.terminal_ids?.length || 0,
    };
  }, [llmPage]);

  const kindScopedJobs = useMemo(() => {
    if (jobKind === 'all' || jobKind === 'prompts') return uniqueJobs;
    return uniqueJobs.filter((job) => {
      if (jobKind === 'reverse') return job.job_kind === 'image_reverse';
      if (jobKind === 'caption') return job.job_kind === 'dataset_caption';
      if (jobKind === 'lora_train') return job.job_kind === 'lora_train' || job.lora_train === true || job.workflow_key === 'tool/lora-train';
      if (jobKind === 'fizgig_native') return job.job_kind === 'fizgig_native' || job.fizgig_native === true || job.workflow_key === 'tool/fizgig-native';
      return true;
    });
  }, [uniqueJobs, jobKind]);

  const kindScopedCounts = useMemo(() => ({
    total: kindScopedJobs.length,
    running: kindScopedJobs.filter(isActive).length,
    completed: kindScopedJobs.filter((j) => DONE.includes(stateOf(j))).length,
    failed: kindScopedJobs.filter((j) => FAILED.includes(stateOf(j))).length,
  }), [kindScopedJobs]);

  const headerCounts = useMemo(() => {
    if (jobKind === 'prompts') {
      return {
        total: llmCounts.total,
        running: llmCounts.running,
        completed: llmCounts.completed,
        failed: llmCounts.failed,
      };
    }
    if (jobKind === 'all') {
      return {
        total: uniqueJobs.length + llmCounts.total,
        running: counts.running + llmCounts.running,
        completed: counts.completed + llmCounts.completed,
        failed: counts.failed + llmCounts.failed,
      };
    }
    return kindScopedCounts;
  }, [jobKind, uniqueJobs.length, counts, kindScopedCounts, llmCounts]);

  const workflowByKey = useMemo(() => {
    const map = new Map<string, GpuWorkflow>();
    for (const wf of workflows) {
      if (!map.has(wf.workflow_key) || wf.active) map.set(wf.workflow_key, wf);
    }
    return map;
  }, [workflows]);

  const wfName = useCallback((key?: string) => {
    if (!key) return '';
    return workflowTitle(workflowByKey.get(key) || { workflow_key: key });
  }, [workflowByKey]);

  const filtered = useMemo(() => uniqueJobs.filter((job) => {
    const s = stateOf(job);
    const reverse = job.job_kind === 'image_reverse';
    const caption = job.job_kind === 'dataset_caption';
    const loraTrain = job.job_kind === 'lora_train' || job.lora_train === true || job.workflow_key === 'tool/lora-train';
    const fizgigNative = job.job_kind === 'fizgig_native' || job.fizgig_native === true || job.workflow_key === 'tool/fizgig-native';
    if (jobKind === 'reverse' && !reverse) return false;
    if (jobKind === 'caption' && !caption) return false;
    if (jobKind === 'lora_train' && !loraTrain) return false;
    if (jobKind === 'fizgig_native' && !fizgigNative) return false;
    if (filter === 'running' && !isActive(job)) return false;
    if (filter === 'completed' && !DONE.includes(s)) return false;
    if (filter === 'failed' && !FAILED.includes(s)) return false;
    if (!['all', 'running', 'completed', 'failed'].includes(filter) && job.state !== filter) return false;
    return `${job.workflow_key || ''} ${wfName(job.workflow_key)} ${job.id} ${job.batch_id || ''} ${job.reverse_request?.model_label || ''} ${job.reverse_request?.tag_model_label || ''} ${job.caption_request?.dataset_name || ''} ${job.caption_request?.engine_label || ''} ${job.caption_request?.engine || ''} ${job.train_summary?.run_name || ''} ${job.train_summary?.arch || ''}`.toLowerCase().includes(query.toLowerCase());
  }), [uniqueJobs, filter, jobKind, query, wfName]);

  const gpuEntries = useMemo<JobDisplayEntry[]>(() => {
    if (jobKind === 'prompts') return [];
    if (!stackBatches) {
      return filtered.map((job, index) => ({
        kind: 'single' as const,
        key: String(job.id || job.job_id || `job-${index}`),
        job,
        latestCreatedAt: job.created_at || '',
        allTerminal: terminalStates.has(stateOf(job)),
      }));
    }
    return groupJobsByBatch(filtered);
  }, [filtered, stackBatches, jobKind]);

  const llmEntries = useMemo<LlmDisplayEntry[]>(() => {
    if (jobKind !== 'all' && jobKind !== 'prompts') return [];
    return llmItems.map((item) => ({
      kind: 'llm' as const,
      key: `llm:${item.id}`,
      item,
      latestCreatedAt: item.created_at || '',
      allTerminal: item.state !== 'running',
    }));
  }, [llmItems, jobKind]);

  const entries = useMemo<TimelineDisplayEntry[]>(() => {
    if (jobKind === 'prompts') return llmEntries;
    if (jobKind !== 'all' || llmEntries.length === 0) return gpuEntries;
    return [...gpuEntries, ...llmEntries].sort(
      (a, b) => toTimestamp(b.latestCreatedAt) - toTimestamp(a.latestCreatedAt),
    );
  }, [jobKind, gpuEntries, llmEntries]);

  const { active: activeEntries, buckets } = partitionTimelineEntries(entries, Date.now(), limit);
  const availableStates = useMemo(() => {
    const set = new Set<string>();
    if (jobKind !== 'prompts') {
      for (const job of uniqueJobs) set.add(job.state || 'queued');
    }
    if (jobKind === 'all' || jobKind === 'prompts') {
      for (const state of Object.keys(llmPage?.state_counts || {})) set.add(state);
    }
    return [...set];
  }, [jobKind, uniqueJobs, llmPage]);
  const hasMultiBatches = useMemo(() => {
    const seen = new Map<string, number>();
    for (const job of filtered) {
      if (!job.batch_id) continue;
      const next = (seen.get(job.batch_id) || 0) + 1;
      if (next >= 2) return true;
      seen.set(job.batch_id, next);
    }
    return false;
  }, [filtered]);

  const singleBucketOnly = activeEntries.length === 0 && buckets.length === 1;
  const isCustomStateFilter = !['all', 'running', 'completed', 'failed'].includes(filter);
  const activeSecondaryFilterCount =
    (jobKind !== 'all' ? 1 : 0)
    + (showSystemJobs ? 1 : 0)
    + (hasMultiBatches && !stackBatches ? 1 : 0)
    + (isCustomStateFilter ? 1 : 0);

  function resetSecondaryFilters() {
    setJobKind('all');
    if (showSystemJobs && onShowSystemJobsChange) onShowSystemJobsChange(false);
    if (!stackBatches) setStackBatches(true);
    if (isCustomStateFilter) setFilter('all');
    setLimit(30);
  }

  function toggleBatch(batchId: string) {
    setExpandedBatches((curr) => {
      const next = new Set(curr);
      if (next.has(batchId)) next.delete(batchId);
      else next.add(batchId);
      return next;
    });
  }

  function toggleBucket(key: DateBucketKey) {
    setCollapsedBuckets((curr) => ({ ...curr, [key]: !curr[key] }));
  }

  async function confirmClear() {
    if (!pendingClear) return;
    const action = pendingClear;
    setPendingClear(null);
    setCleanupMenuOpen(false);
    if (action.kind === 'llm') {
      await executeClearLlmHistory(action.ids);
      return;
    }
    if (!onClearHistory) return;
    await onClearHistory(action.request);
  }

  const chip = (value: Filter, label: string) => (
    <button type="button" className={styles.chip} data-active={filter === value} onClick={() => setFilter(value)}>{label}</button>
  );

  function renderJobThumbContent(job: GpuJobSummary, opts: {
    reverse: boolean;
    systemJob: boolean;
    video: boolean;
    done: boolean;
    running: boolean;
    waiting: boolean;
    failed: boolean;
    cancelled: boolean;
    thumb: string;
    showReverseThumb: boolean;
  }) {
    const { reverse, systemJob, video, done, running, waiting, failed, cancelled, thumb, showReverseThumb } = opts;
    if (reverse) {
      if (showReverseThumb) {
        return (
          <img
            src={reverseJobThumbnailUrl(job.id)}
            alt=""
            loading="lazy"
            onError={() => {
              setFailedReverseThumbs((curr) => {
                if (curr.has(job.id)) return curr;
                const next = new Set(curr);
                next.add(job.id);
                return next;
              });
            }}
          />
        );
      }
      return (
        <div className={styles.jobThumbPlaceholder} data-tone={running || waiting ? 'active' : failed ? 'danger' : 'muted'}>
          {running || waiting ? <Loader size={18} strokeWidth={1.7} className={styles.spin} aria-hidden /> : <ScanText size={19} strokeWidth={1.6} aria-hidden />}
          <span>反推</span>
        </div>
      );
    }

    if (systemJob) {
      const wf = String(job.workflow_key || '');
      const isNative = wf === 'system/native-comfy' || wf.startsWith('system/native') || String(job.project_id || '').startsWith('native-comfy-');
      const isTransfer = wf === 'system/model-transfer' || wf.startsWith('system/model');
      const tone = running || waiting ? 'active' : done ? 'done' : cancelled ? 'muted' : failed ? 'danger' : 'muted';
      const Icon = isNative ? Workflow : isTransfer ? ArrowLeftRight : Terminal;
      const badge = isNative ? '原生' : isTransfer ? '传输' : '系统';
      return (
        <div className={styles.jobThumbSystem} data-tone={tone}>
          <span className={styles.jobThumbDot} aria-hidden />
          {running || waiting ? <Loader size={19} strokeWidth={1.8} className={styles.spin} aria-hidden /> : <Icon size={20} strokeWidth={1.65} aria-hidden />}
          <span>{badge}</span>
        </div>
      );
    }

    if (thumb) {
      const thumbAssetId = job.output_asset_ids?.[0] || job.id;
      return (
        <img
          src={thumb}
          alt=""
          loading="lazy"
          onError={() => markThumbFailed(thumbAssetId)}
        />
      );
    }

    const tone = running || waiting ? 'active' : cancelled ? 'muted' : failed ? 'danger' : 'muted';
    const label = running ? '运行中' : waiting ? '排队' : video ? '视频' : cancelled ? '已取消' : failed ? '失败' : '无预览';
    return (
      <div className={styles.jobThumbPlaceholder} data-tone={tone}>
        {running || waiting ? (
          <Loader size={18} strokeWidth={1.7} className={styles.spin} aria-hidden />
        ) : video ? (
          <Film size={19} strokeWidth={1.6} aria-hidden />
        ) : (
          <ImageIcon size={19} strokeWidth={1.6} aria-hidden />
        )}
        <span>{label}</span>
      </div>
    );
  }

  function handleJobCardClick(event: MouseEvent<HTMLElement>, job: GpuJobSummary) {
    const target = event.target as HTMLElement | null;
    if (target?.closest('button, a, input, select, summary')) return;
    if (typeof window !== 'undefined' && window.getSelection()?.toString().trim()) return;
    onDetail(job);
  }

  function renderJobCard(job: GpuJobSummary, index: number, nested = false) {
    const jobKey = String(job.id || job.job_id || `job-${index}`);
    const s = stateOf(job);
    const reverse = job.job_kind === 'image_reverse';
    const caption = job.job_kind === 'dataset_caption';
    const loraTrain = job.job_kind === 'lora_train' || job.lora_train === true || job.workflow_key === 'tool/lora-train';
    const fizgigNative = job.job_kind === 'fizgig_native' || job.fizgig_native === true || job.workflow_key === 'tool/fizgig-native';
    const systemJob = isSystemJob(job);
    const stagePct = typeof job.stage_progress === 'number' && Number.isFinite(job.stage_progress)
      ? Math.max(0, Math.min(100, Math.round(job.stage_progress)))
      : null;
    const captionPct = caption && job.caption_summary?.total_count
      ? Math.min(100, Math.round(((job.caption_summary.acked_seq || 0) / job.caption_summary.total_count) * 100))
      : null;
    const pct = caption ? (captionPct ?? stagePct ?? 0) : reverse && stagePct !== null ? stagePct : progressPercent(job.progress);
    const done = DONE.includes(s);
    const running = RUNNING.includes(s);
    const failed = FAILED.includes(s);
    const cancelled = s === 'cancelled' || s === 'cancelled_local';
    const waiting = WAITING.includes(s);
    const video = /i2v|video|ref2v|t2v/i.test(job.workflow_key || '');
    const firstAssetId = job.output_asset_ids?.[0];
    const thumb = !systemJob && done && firstAssetId && !video && !failedThumbs.has(firstAssetId)
      ? `/api/assets/${firstAssetId}/thumbnail`
      : '';
    const showReverseThumb = Boolean(
      reverse
      && job.reverse_request?.source_summary?.has_thumbnail
      && !failedReverseThumbs.has(job.id),
    );
    const err = job.error_message;
    const instanceId = String(job.instance_id || '');
    const accountSnapshot = String(job.account_alias_snapshot || job.account_id || '');
    const isHfSpace = job.provider === 'hf_space' || job.reverse_request?.target_mode === 'hf_space';
    const machineInfo = isHfSpace
      ? `Hugging Face Space 云端 · 0 CU${job.reverse_request?.hf_space_custom ? ' · 自定义 Space' : ''}`
      : [
        accountSnapshot ? `账号 ${accountSnapshot}` : '',
        String(job.instance_label || instanceId.slice(0, 8)),
        (job.reverse_request?.effective_spec?.variant === 'VARIANT_CPU' || job.caption_request?.effective_spec?.variant === 'VARIANT_CPU') ? 'CPU' : gpuLabel(job),
        instanceId ? job.instance_deleted_reason === 'provider_runtime_missing' ? '已回收' : readableState(job.instance_state || '未知')
          : terminalStates.has(s) ? '未分配机器' : '等待分配机器',
      ].filter(Boolean).join(' · ');
    const liveInstance = !job.reverse_request?.borrowed_native && !job.caption_request?.borrowed_native && canRetainJobInstance(job);
    const retained = liveInstance && Boolean(job.retained_until || job.instance_state === 'retained_idle');
    const isTerminal = terminalStates.has(s);

    const metaSummary = [
      loraTrain
        ? `轻炼丹 · ${(job.train_summary?.arch || 'anima').toUpperCase()}${job.train_summary?.resume_from_epoch != null ? ` · 续训自 Ep ${job.train_summary.resume_from_epoch}` : ''}`
        : fizgigNative
          ? `原生 Fizgig · ${(job.train_summary?.arch_list || [job.train_summary?.arch || 'anima']).join('/').toUpperCase()}`
          : caption
            ? `${job.caption_request?.dataset_name || '炼丹数据集'}${job.caption_summary?.total_count ? ` (${job.caption_summary.acked_seq ?? 0}/${job.caption_summary.total_count} 张)` : ''}`
            : reverse && job.reverse_request ? formatReverseStyleLabel(job.reverse_request)
              : systemJob ? '系统任务' : video ? '视频' : '图片',
      caption && job.caption_request?.borrowed_native ? '借用原生实例'
        : reverse && isHfSpace ? '云端免费' : reverse && job.reverse_request?.borrowed_native ? '复用原生实例' : reverse ? '独立 Colab 实例' : '',
      job.provider === 'mock' ? '模拟' : job.provider === 'colab' ? 'Colab' : isHfSpace ? 'HF Space' : '',
      `创建于 ${formatDateTime(job.created_at)}`,
    ].filter(Boolean).join(' · ');

    return (
      <article
        className={`${styles.jobCard} ${nested ? styles.nestedJobCard : ''}`}
        key={jobKey}
        data-inspected={selectedId === job.id}
        onClick={(event) => handleJobCardClick(event, job)}
      >
        <div className={styles.jobTop}>
          <div className={styles.jobThumb}>
            {renderJobThumbContent(job, {
              reverse,
              systemJob,
              video,
              done,
              running,
              waiting,
              failed,
              cancelled,
              thumb,
              showReverseThumb,
            })}
          </div>
          <div className={styles.jobInfo}>
            <div className={styles.jobTitleRow}>
              <div className={styles.jobTitleMain}>
                <strong title={job.workflow_key ? `${wfName(job.workflow_key)} (${job.workflow_key})` : job.id}>
                  {loraTrain
                    ? `${job.train_summary?.run_name || '轻炼丹任务'}`
                    : fizgigNative
                      ? `${job.train_summary?.run_name || '原生 Fizgig 会话'}`
                      : caption
                        ? `${job.caption_request?.engine_label || job.caption_request?.engine || '批量打标'}`
                        : reverse ? formatReverseModelLabel(job.reverse_request) : job.workflow_key ? wfName(job.workflow_key) : `任务 ${job.id.slice(0, 8)}`}
                </strong>
                <span className={styles.jobBadges}>
                  {loraTrain && <span className="pill">轻炼丹</span>}
                  {fizgigNative && <span className="pill">原生 Fizgig</span>}
                  {caption && <span className="pill">批量打标</span>}
                  {reverse && <span className="pill">图片反推</span>}
                  {retained && <span className="pill">已保留</span>}
                  <span className={`pill ${done ? 'solid' : failed ? 'danger' : ''}`}>{jobStateLabel(job.state)}</span>
                </span>
              </div>
              <div className={styles.jobCardActions}>
                {liveInstance && !retained && onRetain && (
                  <button className="button secondary small" type="button" onClick={() => onRetain(job)}>保留这台机器</button>
                )}
                {!isTerminal ? (
                  <button className="button secondary small" type="button" onClick={() => onCancel(job.id)}>
                    <Square size={13} strokeWidth={1.8} aria-hidden />取消
                  </button>
                ) : (
                  <>
                    {!reverse && !caption && !loraTrain && !fizgigNative && onRetry && (
                      <button className="button secondary small" type="button" onClick={() => onRetry(job.id)}>
                        <RotateCcw size={13} strokeWidth={1.8} aria-hidden />{failed ? '重试' : '再来一次'}
                      </button>
                    )}
                    {onClearHistory && (
                      <button
                        className={styles.iconGhost}
                        type="button"
                        disabled={clearingHistory}
                        title="隐藏此任务历史"
                        aria-label="隐藏此任务历史"
                        onClick={() => void onClearHistory({ jobIds: [job.id] })}
                      >
                        <Trash2 size={15} strokeWidth={1.6} aria-hidden />
                      </button>
                    )}
                  </>
                )}
                <button
                  className={styles.jobDetailTrigger}
                  type="button"
                  aria-pressed={selectedId === job.id}
                  onClick={() => onDetail(job)}
                >
                  <span>详情</span>
                  <ChevronRight size={14} strokeWidth={1.8} aria-hidden />
                </button>
              </div>
            </div>
            <p className={`muted small ${styles.jobMetaLine}`}>{metaSummary}</p>
            {instanceId ? <button type="button" className={styles.jobMachineBtn} onClick={() => onInstance?.(job)}>{machineInfo}</button>
              : <p className="muted small">{machineInfo}</p>}
          </div>
        </div>

        {(running || waiting) && (
          <div className={styles.progressBlock}>
            <div className={styles.progressText}>
              <span>
                {job.allocation_retry?.active
                  ? formatAllocationRetryHeadline(job.allocation_retry)
                  : running ? (job.stage_detail || (job.stage ? jobStageLabel(job.stage) : reverse ? '反推中…' : pct !== null ? `生成中 ${pct}%` : '生成中…')) : '排队等待中'}
              </span>
            </div>
            <div className={styles.progress} data-indeterminate={pct === null}><span style={pct !== null ? { width: `${pct}%` } : undefined} /></div>
          </div>
        )}

        {err && <p className="status error" role="alert">{err}</p>}
      </article>
    );
  }

  function renderBatchCard(entry: JobBatchEntry) {
    const isOpen = expandedBatches.has(entry.batchId) || entry.jobs.some((j) => j.id === selectedId);
    const total = entry.jobs.length;
    const video = /i2v|video|ref2v|t2v/i.test(entry.workflowKey);
    const thumbs = entry.jobs
      .filter((j) => !isSystemJob(j) && DONE.includes(stateOf(j)) && j.output_asset_ids?.[0] && !video && !failedThumbs.has(j.output_asset_ids[0]))
      .slice(0, 4)
      .map((j) => ({ id: j.output_asset_ids![0], src: `/api/assets/${j.output_asset_ids![0]}/thumbnail` }));
    const summaryParts = [
      entry.activeCount > 0 ? `${entry.activeCount} 进行中` : '',
      entry.doneCount > 0 ? `${entry.doneCount} 完成` : '',
      entry.failedCount > 0 ? `${entry.failedCount} 失败/取消` : '',
    ].filter(Boolean).join(' · ');

    const activeJobs = entry.jobs.filter((j) => !terminalStates.has(stateOf(j)));
    const failedJobs = entry.jobs.filter((j) => FAILED.includes(stateOf(j)));
    const terminalJobIds = entry.jobs.filter((j) => terminalStates.has(stateOf(j))).map((j) => j.id);

    return (
      <article className={styles.batchCard} key={entry.key} data-open={isOpen}>
        <div className={styles.batchHead}>
          <button
            type="button"
            className={styles.batchToggle}
            aria-expanded={isOpen}
            onClick={() => toggleBatch(entry.batchId)}
          >
            <span className={styles.batchIcon}><Layers size={18} strokeWidth={1.6} aria-hidden /></span>
            <span className={styles.batchMeta}>
              <span className={styles.jobTitleRow}>
                <strong title={entry.workflowKey}>{wfName(entry.workflowKey) || entry.workflowKey}</strong>
                <span className={`pill ${entry.activeCount > 0 ? '' : entry.failedCount === total ? 'danger' : 'solid'}`}>
                  批次 ×{total}
                </span>
              </span>
              <small className="muted">
                {[
                  summaryParts,
                  entry.provider === 'mock' ? '模拟' : entry.provider === 'colab' ? 'Colab' : '任务',
                  formatDateTime(entry.latestCreatedAt),
                ].filter(Boolean).join(' · ')}
              </small>
            </span>
            <ChevronDown size={16} strokeWidth={1.6} aria-hidden className={styles.chev} />
          </button>

          {thumbs.length > 0 && !isOpen && (
            <div className={styles.batchThumbs} aria-label="本批次缩略图预览">
              {thumbs.map((t) => (
                <img key={t.id} src={t.src} alt="" loading="lazy" onError={() => markThumbFailed(t.id)} />
              ))}
              {entry.doneCount > thumbs.length && <span className={styles.batchMore}>+{entry.doneCount - thumbs.length}</span>}
            </div>
          )}

          <div className={styles.cardActions}>
            <button type="button" className="button secondary small" onClick={() => toggleBatch(entry.batchId)}>
              {isOpen ? '收起子任务' : `展开 ${total} 个子任务`}
            </button>
            {activeJobs.length > 0 && (
              <button
                type="button"
                className="button secondary small"
                onClick={() => { activeJobs.forEach((j) => onCancel(j.id)); }}
              >
                <Square size={13} strokeWidth={1.8} aria-hidden />取消本批 ({activeJobs.length})
              </button>
            )}
            {failedJobs.length > 0 && onRetry && (
              <button
                type="button"
                className="button secondary small"
                onClick={() => { failedJobs.forEach((j) => onRetry(j.id)); }}
              >
                <RotateCcw size={13} strokeWidth={1.8} aria-hidden />重试失败 ({failedJobs.length})
              </button>
            )}
            {entry.allTerminal && onClearHistory && (
              <button
                type="button"
                className="button ghost small"
                disabled={clearingHistory}
                onClick={() => setPendingClear({
                  kind: 'gpu',
                  title: '清理本批次记录？',
                  description: `将从任务列表隐藏这 ${terminalJobIds.length} 条已结束记录；已生成的作品和 CU 账单不受影响。`,
                  request: { jobIds: terminalJobIds },
                })}
              >
                <Trash2 size={13} strokeWidth={1.6} aria-hidden />清理此批
              </button>
            )}
          </div>
        </div>

        {isOpen && (
          <div className={styles.batchChildren}>
            {entry.jobs.map((job, idx) => renderJobCard(job, idx, true))}
          </div>
        )}
      </article>
    );
  }

  function handleLlmCardClick(event: MouseEvent<HTMLElement>, item: LlmGeneration) {
    const target = event.target as HTMLElement | null;
    if (target?.closest('button, a, input, select, summary')) return;
    if (typeof window !== 'undefined' && window.getSelection()?.toString().trim()) return;
    void toggleLlmDetail(item);
  }

  function renderLlmCard(item: LlmGeneration) {
    const isInspected = onLlmDetail ? selectedLlmId === item.id : expandedLlmId === item.id;
    const isInlineOpen = !onLlmDetail && expandedLlmId === item.id;
    const detail = isInlineOpen && expandedLlmDetail?.id === item.id ? expandedLlmDetail : item;
    const done = item.state === 'completed';
    const running = item.state === 'running';
    const failed = item.state === 'failed' || item.state === 'cancelled';
    const stateLabel = done ? '已完成' : running ? '生成中' : item.state === 'cancelled' ? '已停止' : '失败';
    const isJson = item.output_mode === 'workflow_json' || item.parsed?.json_output != null;
    const validThumbs = item.attached_images.filter((img) => Boolean(img.thumb_url));
    const firstThumb = validThumbs[0];
    const firstThumbKey = firstThumb ? `${item.id}:${firstThumb.index}` : '';
    const showThumb = Boolean(firstThumb?.thumb_url && !failedLlmThumbs.has(firstThumbKey));
    const durationText = typeof item.duration_ms === 'number' && Number.isFinite(item.duration_ms) && item.duration_ms > 0
      ? (item.duration_ms < 1000 ? `${Math.round(item.duration_ms)}ms` : `${(item.duration_ms / 1000).toFixed(1)}秒`)
      : '';
    const metaSummary = [
      item.provider_name && item.model ? `${item.provider_name} · ${item.model}` : (item.provider_name || item.model),
      item.usage?.total_tokens != null ? `${item.usage.total_tokens} tok` : '',
      durationText,
      item.attached_images.length > 0 ? `附图 ${item.attached_images.length} 张` : '',
      `创建于 ${formatDateTime(item.created_at ?? undefined)}`,
    ].filter(Boolean).join(' · ');
    const positiveText = item.parsed?.positive || '';
    const positivePreview = positiveText.replace(/\s+/g, ' ').trim();
    const previewMetaParts = [
      positiveText ? `${positiveText.length} 字` : '',
      item.parsed?.negative ? '含负向' : '',
      item.truncated ? '已截断' : '',
    ].filter(Boolean);

    return (
      <article
        key={`llm:${item.id}`}
        className={styles.jobCard}
        data-inspected={isInspected}
        onClick={(event) => handleLlmCardClick(event, item)}
      >
        <div className={styles.jobTop}>
          <div className={`${styles.jobThumb} ${styles.llmThumb}`}>
            {showThumb && firstThumb?.thumb_url ? (
              <>
                <img
                  src={firstThumb.thumb_url}
                  alt={firstThumb.label || '附图缩略图'}
                  loading="lazy"
                  onError={() => markLlmThumbFailed(firstThumbKey)}
                />
                {validThumbs.length > 1 && (
                  <span className={styles.llmThumbCount} aria-label={`共 ${validThumbs.length} 张附图`}>
                    +{validThumbs.length - 1}
                  </span>
                )}
              </>
            ) : (
              <div className={styles.jobThumbPlaceholder} data-tone={running ? 'active' : failed ? 'danger' : 'muted'}>
                {running ? (
                  <Loader size={18} strokeWidth={1.7} className={styles.spin} aria-hidden />
                ) : (
                  <Sparkles size={19} strokeWidth={1.6} aria-hidden />
                )}
                <span>提示词</span>
              </div>
            )}
          </div>
          <div className={styles.jobInfo}>
            <div className={styles.jobTitleRow}>
              <div className={styles.jobTitleMain}>
                <strong title={item.preset_name || item.id}>{item.preset_name || 'AI 提示词'}</strong>
                <span className={styles.jobBadges}>
                  <span className="pill">AI 提示词</span>
                  {item.workflow_key && <span className="pill">{item.workflow_title || item.workflow_key}</span>}
                  {isJson && <span className="pill">JSON</span>}
                  <span className={`pill ${done ? 'solid' : failed ? 'danger' : ''}`}>{stateLabel}</span>
                </span>
              </div>
              <div className={styles.jobCardActions}>
                {positiveText && (
                  <button
                    type="button"
                    className="button secondary small"
                    onClick={() => {
                      void navigator.clipboard.writeText(positiveText)
                        .then(() => setLlmNotice('已复制正向提示词。'))
                        .catch(() => setLlmError('复制失败'));
                    }}
                  >
                    <Copy size={13} aria-hidden />复制正向
                  </button>
                )}
                {!running && (
                  <button
                    type="button"
                    className={styles.iconGhost}
                    title="删除此提示词记录"
                    aria-label="删除此提示词记录"
                    onClick={() => void handleDeleteLlmItem(item.id)}
                  >
                    <Trash2 size={15} strokeWidth={1.6} aria-hidden />
                  </button>
                )}
                <button
                  className={styles.jobDetailTrigger}
                  type="button"
                  aria-pressed={isInspected}
                  onClick={() => void toggleLlmDetail(item)}
                >
                  <span>详情</span>
                  <ChevronRight size={14} strokeWidth={1.8} aria-hidden />
                </button>
              </div>
            </div>
            <p className={`muted small ${styles.jobMetaLine}`}>{metaSummary}</p>
            {item.user_input && (
              <p className={`muted small ${styles.llmInstructionLine}`} title={item.user_input}>
                指令：{item.user_input}
              </p>
            )}
          </div>
        </div>

        {positivePreview ? (
          <div className={styles.llmPromptSummary}>
            <p className={styles.llmPromptPreview}>{positivePreview}</p>
            {previewMetaParts.length > 0 && (
              <span className={styles.llmPromptMeta}>{previewMetaParts.join(' · ')}</span>
            )}
          </div>
        ) : !item.error_message && !running ? (
          <p className="muted small">（无输出）</p>
        ) : null}

        {item.error_message && (
          <p className="status error" role="alert">{item.error_message}</p>
        )}

        {isInlineOpen && (
          <div style={{ display: 'grid', gap: 8, paddingTop: 6, borderTop: '1px solid var(--line)' }}>
            {detail.parsed?.positive && (
              <div>
                <div className="muted small">正向提示词：</div>
                <pre className={styles.reverseResultText}>{detail.parsed.positive}</pre>
              </div>
            )}
            {detail.parsed?.negative && (
              <div>
                <div className="muted small">负向提示词：</div>
                <pre className={styles.reverseResultText}>{detail.parsed.negative}</pre>
              </div>
            )}
            {detail.thinking && (
              <details className="foldable">
                <summary className="small">思考过程（{detail.thinking.length} 字）</summary>
                <pre className={styles.llmDetailPre}>{detail.thinking}</pre>
              </details>
            )}
            {detail.raw_output && (
              <details className="foldable">
                <summary className="small muted">原始输出（{detail.raw_output.length} 字）</summary>
                <pre className={styles.llmDetailPre}>{detail.raw_output}</pre>
              </details>
            )}
          </div>
        )}
      </article>
    );
  }

  function renderEntry(entry: TimelineDisplayEntry, index: number) {
    if (entry.kind === 'llm') return renderLlmCard(entry.item);
    return entry.kind === 'batch' ? renderBatchCard(entry) : renderJobCard(entry.job, index);
  }

  const hasMoreGpuHistory = jobKind !== 'prompts' && Boolean(historyNextCursor);
  const canClearGpu = Boolean(onClearHistory && (counts.terminal > 0 || (hasMoreGpuHistory && filter !== 'running')));
  const showingLlm = jobKind === 'all' || jobKind === 'prompts';
  const canClearLlm = showingLlm && llmCounts.terminal > 0 && !llmLoading;
  const nextOffset = llmPage ? llmPage.offset + llmPage.limit : 0;
  const moreLlm = showingLlm && nextOffset < (llmPage?.total || 0);
  const canOpenCleanup = canClearGpu || canClearLlm;
  const cleanupScope = `包含尚未加载的记录，不受搜索和列表筛选限制。${showSystemJobs ? '包含' : '不包含'}系统任务。相关反推缩略图会被删除，作品和账单会保留。`;

  return (
    <div className={styles.stack}>
      <div className={styles.pageTitle}>
        {embedded ? (
          <h3><Zap size={17} strokeWidth={1.7} aria-hidden />任务记录</h3>
        ) : (
          <h2><Zap size={20} strokeWidth={1.6} aria-hidden />任务记录</h2>
        )}
        <div className={styles.titleActions}>
          {canOpenCleanup && (
            <button
              className="button secondary small"
              type="button"
              disabled={clearingHistory || llmClearing}
              aria-expanded={cleanupMenuOpen}
              onClick={() => setCleanupMenuOpen((open) => !open)}
            >
              <Eraser size={14} strokeWidth={1.7} aria-hidden />清理历史
            </button>
          )}
          <button
            className="button secondary small"
            type="button"
            onClick={() => {
              onRefresh();
              if (jobKind !== 'prompts') void loadGpuHistory(null);
              void loadLlmHistory();
            }}
          >
            <RefreshCw size={14} strokeWidth={1.8} aria-hidden className={refreshing || historyLoading || llmLoading ? styles.spin : undefined} />{refreshing || historyLoading || llmLoading ? '刷新中' : '刷新'}
          </button>
        </div>
      </div>

      {cleanupMenuOpen && canOpenCleanup && (
        <div className={styles.cleanupBar} role="region" aria-label="历史清理选项">
          <span className="muted small">GPU 任务与提示词助手历史分开清理，作品库和 CU 账单会保留：</span>
          <div className="actions">
            {canClearGpu && counts.failed > 0 && (
              <button
                type="button"
                className="button secondary small"
                disabled={clearingHistory}
                onClick={() => setPendingClear({
                  kind: 'gpu',
                  title: '清理失败和已取消任务？',
                  description: `将隐藏全部失败和已取消的 GPU 任务。${cleanupScope}`,
                  request: { scope: 'failed_cancelled', includeSystem: showSystemJobs },
                })}
              >
                清理全部失败/取消任务
              </button>
            )}
            {canClearGpu && counts.mockTerminal > 0 && (
              <button
                type="button"
                className="button secondary small"
                disabled={clearingHistory}
                onClick={() => setPendingClear({
                  kind: 'gpu',
                  title: '清理离线模拟任务？',
                  description: `将隐藏全部已结束的模拟任务。${cleanupScope}`,
                  request: { scope: 'mock', includeSystem: showSystemJobs },
                })}
              >
                清理全部已结束模拟任务
              </button>
            )}
            {canClearGpu && (
              <button
                type="button"
                className="button danger small"
                disabled={clearingHistory}
                onClick={() => setPendingClear({
                  kind: 'gpu',
                  title: '清理全部已结束任务？',
                  description: `将隐藏全部已结束的 GPU 任务，进行中的任务和提示词记录不受影响。${cleanupScope}`,
                  request: { scope: 'all_terminal', includeSystem: showSystemJobs },
                })}
              >
                清理全部已结束任务
              </button>
            )}
            {canClearLlm && (
              <button
                type="button"
                className="button secondary small"
                disabled={llmClearing}
                onClick={requestClearLlmHistory}
              >
                清理已结束提示词历史 ({llmCounts.terminal})
              </button>
            )}
          </div>
        </div>
      )}

      {error && <p className="status error" role="alert">{error}</p>}
      {historyError && historyError !== error && <p className="status error" role="alert">{historyError}</p>}
      {llmError && <p className="status error" role="alert">{llmError}</p>}
      {llmNotice && <p className="status ok" role="status">{llmNotice}</p>}

      <div className={styles.tasksToolbarRow}>
        <div className={`${styles.chipRow} ${styles.desktopFilterKindRow}`} role="group" aria-label="任务类型">
          {([['all', '全部'], ['reverse', '反推'], ['caption', '打标'], ['lora_train', '轻炼丹'], ['fizgig_native', '原生 Fizgig'], ['prompts', '提示词']] as const).map(([key, label]) =>
            <button key={key} type="button" className={styles.chip} data-active={jobKind === key}
              aria-pressed={jobKind === key} onClick={() => { setJobKind(key); setLimit(30); }}>{label}</button>)}
        </div>
        <div className={styles.mobileSearchRow}>
          <label className={styles.searchBox}>
            <Search size={17} strokeWidth={1.6} aria-hidden />
            <input aria-label="搜索任务" placeholder="搜索任务（名称、编号、批次）" value={query} onChange={(e) => { setQuery(e.target.value); setLimit(30); }} />
            {query && (
              <button
                type="button"
                className={styles.searchClear}
                aria-label="清空搜索"
                onClick={() => { setQuery(''); setLimit(30); }}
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
      </div>

      <div className={styles.filterBar}>
        <div className={`${styles.chipRow} ${styles.mobileChipScroll}`}>
          {chip('all', hasMoreGpuHistory && filter === 'all' ? `全部 ${headerCounts.total}+` : `全部 ${headerCounts.total}`)}
          {chip('running', `进行中 ${headerCounts.running}`)}
          {chip('completed', headerCounts.completed > 0 ? `已完成 ${headerCounts.completed}` : '已完成')}
          {(headerCounts.failed > 0 || historyLoaded) && chip('failed', headerCounts.failed > 0 ? `失败/取消 ${headerCounts.failed}` : '失败/取消')}
        </div>
        <div className={`${styles.filterRight} ${styles.mobileCollapsibleFilters}`} data-open={mobileFiltersOpen}>
          <div className={styles.mobileOnlyFilterBlock}>
            <span className={styles.mobileFilterLabel}>任务类型</span>
            <div className={styles.chipRow} role="group" aria-label="任务类型">
              {([['all', '全部'], ['reverse', '反推'], ['caption', '打标'], ['lora_train', '轻炼丹'], ['fizgig_native', '原生 Fizgig'], ['prompts', '提示词']] as const).map(([key, label]) => (
                <button
                  key={key}
                  type="button"
                  className={styles.chip}
                  data-active={jobKind === key}
                  aria-pressed={jobKind === key}
                  onClick={() => { setJobKind(key); setLimit(30); }}
                >
                  {label}
                </button>
              ))}
            </div>
          </div>

          {onShowSystemJobsChange && (
            <button
              type="button"
              className={styles.chip}
              data-active={showSystemJobs}
              aria-pressed={showSystemJobs}
              onClick={() => onShowSystemJobsChange(!showSystemJobs)}
              title="显示或隐藏原生 ComfyUI 开机、GPU 可行性检查等系统后台任务"
            >
              <Terminal size={13} strokeWidth={1.7} aria-hidden />{systemJobsCount > 0 ? `显示系统任务 (${systemJobsCount})` : '显示系统任务'}
            </button>
          )}
          {hasMultiBatches && (
            <button
              type="button"
              className={styles.chip}
              data-active={stackBatches}
              onClick={() => setStackBatches((v) => !v)}
              title="把同批次提交的任务折叠为一组"
            >
              <Layers size={13} strokeWidth={1.7} aria-hidden />{stackBatches ? '批次已堆叠' : '按批次堆叠'}
            </button>
          )}
          <select aria-label="按状态筛选" className={styles.miniSelect} value={isCustomStateFilter ? filter : ''} onChange={(e) => setFilter(e.target.value || 'all')}>
            <option value="">更多状态</option>
            {availableStates.map((state) => <option value={state} key={state}>{jobStateLabel(state)}</option>)}
          </select>
        </div>
      </div>

      {activeSecondaryFilterCount > 0 && !mobileFiltersOpen && (
        <div className={styles.mobileActiveFilters}>
          {jobKind !== 'all' && (
            <button type="button" className={styles.activeFilterPill} onClick={() => setJobKind('all')}>
              <span>类型: {jobKind === 'reverse' ? '反推' : jobKind === 'caption' ? '打标' : jobKind === 'lora_train' ? '轻炼丹' : jobKind === 'fizgig_native' ? '原生 Fizgig' : '提示词'}</span>
              <X size={11} aria-hidden />
            </button>
          )}
          {showSystemJobs && onShowSystemJobsChange && (
            <button type="button" className={styles.activeFilterPill} onClick={() => onShowSystemJobsChange(false)}>
              <span>含系统任务</span>
              <X size={11} aria-hidden />
            </button>
          )}
          {hasMultiBatches && !stackBatches && (
            <button type="button" className={styles.activeFilterPill} onClick={() => setStackBatches(true)}>
              <span>批次已展开</span>
              <X size={11} aria-hidden />
            </button>
          )}
          {isCustomStateFilter && (
            <button type="button" className={styles.activeFilterPill} onClick={() => setFilter('all')}>
              <span>状态: {jobStateLabel(filter)}</span>
              <X size={11} aria-hidden />
            </button>
          )}
          <button type="button" className={styles.activeFilterReset} onClick={resetSecondaryFilters}>
            重置
          </button>
        </div>
      )}

      {jobKind === 'prompts' && (
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
          <span className="muted small">
            共 {llmPage?.total ?? 0} 条 AI 提示词助手记录（独立于 GPU 任务队列，不消耗 CU）
          </span>
          <div style={{ display: 'flex', gap: 6 }}>
            <button
              type="button"
              className="button secondary small"
              disabled={llmLoading}
              onClick={() => void loadLlmHistory()}
            >
              <RefreshCw size={13} className={llmLoading ? styles.spin : undefined} aria-hidden />刷新
            </button>
            {canClearLlm && (
              <button
                type="button"
                className="button secondary small"
                disabled={llmClearing}
                onClick={requestClearLlmHistory}
              >
                <Eraser size={13} aria-hidden />
                {llmClearing ? '清理中…' : '批量清理已结束'}
              </button>
            )}
          </div>
        </div>
      )}

      {headerCounts.running > 0 && filter !== 'running' && (
        <button type="button" className={styles.banner} onClick={() => setFilter('running')}>
          <Loader size={16} strokeWidth={1.6} aria-hidden className={styles.spin} />
          <span><strong>{headerCounts.running} 个任务</strong>正在排队或运行</span>
          <ChevronRight size={16} strokeWidth={1.6} aria-hidden />
        </button>
      )}

      {jobKind === 'prompts' && llmLoading && llmItems.length === 0 ? (
        <p className="muted small">正在加载提示词历史…</p>
      ) : entries.length ? (
        <div className={styles.list}>
          {activeEntries.length > 0 && (
            <div className={styles.list}>
              {activeEntries.map((entry, idx) => renderEntry(entry, idx))}
            </div>
          )}

          {buckets.map((bucket) => {
            const forceExpanded = singleBucketOnly && bucket.entries.length <= 5;
            const collapsed = !forceExpanded && collapsedBuckets[bucket.key];
            const showHeader = buckets.length > 1 || activeEntries.length > 0 || bucket.entries.length > 3;
            return (
              <section key={bucket.key} className={styles.bucketSection}>
                {showHeader && (
                  <button
                    type="button"
                    className={styles.bucketHead}
                    aria-expanded={!collapsed}
                    onClick={() => toggleBucket(bucket.key)}
                  >
                    <span>{bucket.label}</span>
                    <span className="pill">{bucket.entries.length}</span>
                    <ChevronDown size={15} strokeWidth={1.6} aria-hidden className={collapsed ? styles.chevCollapsed : styles.chev} />
                  </button>
                )}
                {!collapsed && (
                  <div className={styles.list}>
                    {bucket.entries.map((entry, idx) => renderEntry(entry, idx))}
                  </div>
                )}
              </section>
            );
          })}
        </div>
      ) : (
        <div className="empty">
          <strong>{jobKind === 'prompts' ? '暂无提示词助手历史' : '还没有任务记录'}</strong>
          <span>
            {jobKind === 'prompts'
              ? '在「创作」页点击「AI 助手」生成提示词后，历史记录会保存在这里。'
              : jobKind === 'reverse'
                ? '在图片预览或「创作」页发起反推后，记录会显示在这里。'
                : '图片反推、AI 提示词助手及系统运维任务记录会显示在这里。'}
          </span>
        </div>
      )}

      {(entries.length - activeEntries.length > limit || hasMoreGpuHistory || moreLlm) && (
        <button
          className="button secondary block"
          type="button"
          disabled={(hasMoreGpuHistory && historyLoadingMore) || (moreLlm && llmLoading)}
          onClick={() => {
            if (hasMoreGpuHistory && historyNextCursor) {
              void loadGpuHistory(historyNextCursor);
            }
            if (moreLlm && limit + 30 + activeEntries.length > llmItems.length) void loadLlmHistory(nextOffset);
            setLimit(limit + 30);
          }}
        >
          {historyLoadingMore ? '正在加载更多任务…' : '加载更多任务'}
        </button>
      )}

      <ConfirmDialog
        open={Boolean(pendingClear)}
        title={pendingClear?.title || ''}
        description={pendingClear?.description}
        confirmLabel="确认清理"
        danger
        busy={clearingHistory || llmClearing}
        onCancel={() => setPendingClear(null)}
        onConfirm={() => void confirmClear()}
      />
    </div>
  );
}
