import type {
  GpuInstanceSummary,
  GpuJobSummary,
  HistoryInstancesParams,
  HistoryJobsParams,
} from './gpu-api';
import { isSystemJob } from './project-label';
import { terminalStates } from './ui-helpers';

export const OVERVIEW_ACTIVE_INSTANCE_STATES = new Set([
  'requested',
  'allocating',
  'preparing',
  'ready',
  'busy',
  'retained_idle',
  'transferring',
  'releasing',
  'quarantined',
  'cleanup_pending',
  'unknown',
]);

export const JOB_DONE_STATES = ['completed', 'succeeded'] as const;
export const JOB_FAILED_STATES = ['failed', 'failed_final', 'cancelled', 'cancelled_local', 'blocked'] as const;
export const INSTANCE_CENTER_ACTIVE_STATES = [
  'requested',
  'allocating',
  'preparing',
  'ready',
  'busy',
  'retained_idle',
  'transferring',
  'releasing',
] as const;
export const INSTANCE_CENTER_HISTORY_STATES = [
  'deleted',
  'unknown',
  'cleanup_pending',
  'quarantined',
] as const;

export type InstanceCenterFilter = 'all' | 'active' | 'retained' | 'history';

export function isActiveJobSummary(job: Pick<GpuJobSummary, 'state'>): boolean {
  const state = String(job.state || '').toLowerCase();
  return !state || !terminalStates.has(state);
}

export function isActiveInstanceSummary(instance: Pick<GpuInstanceSummary, 'state' | 'runtime_deleted'>): boolean {
  if (instance.runtime_deleted) return false;
  return OVERVIEW_ACTIVE_INSTANCE_STATES.has(String(instance.state || '').toLowerCase());
}

export function jobSummaryId(job: Pick<GpuJobSummary, 'id' | 'job_id'>): string {
  return String(job.id || job.job_id || '');
}

export function instanceSummaryId(instance: Pick<GpuInstanceSummary, 'id' | 'instance_id'>): string {
  return String(instance.id || instance.instance_id || '');
}

export function jobFilterToHistoryParams(
  filter: string,
  showSystemJobs: boolean,
): Pick<HistoryJobsParams, 'state' | 'active_only' | 'system'> {
  const system: HistoryJobsParams['system'] = showSystemJobs ? 'all' : 'exclude';
  if (filter === 'all') return { system };
  if (filter === 'running') return { active_only: true, system };
  if (filter === 'completed') return { state: JOB_DONE_STATES.join(','), system };
  if (filter === 'failed') return { state: JOB_FAILED_STATES.join(','), system };
  return { state: filter, system };
}

export function matchesJobHistoryFilter(
  job: GpuJobSummary,
  filter: string,
  showSystemJobs: boolean,
): boolean {
  if (!showSystemJobs && isSystemJob(job)) return false;
  const state = String(job.state || 'queued').toLowerCase();
  if (filter === 'all') return true;
  if (filter === 'running') return !terminalStates.has(state);
  if (filter === 'completed') return (JOB_DONE_STATES as readonly string[]).includes(state);
  if (filter === 'failed') return (JOB_FAILED_STATES as readonly string[]).includes(state);
  return job.state === filter;
}

export function instanceFilterToHistoryParams(
  filter: InstanceCenterFilter,
): Pick<HistoryInstancesParams, 'state' | 'active_only'> {
  if (filter === 'all') return {};
  if (filter === 'active') return { state: INSTANCE_CENTER_ACTIVE_STATES.join(',') };
  if (filter === 'retained') return { state: 'retained_idle' };
  return { state: INSTANCE_CENTER_HISTORY_STATES.join(',') };
}

export function matchesInstanceHistoryFilter(
  instance: GpuInstanceSummary,
  filter: InstanceCenterFilter,
): boolean {
  const state = String(instance.state || '').toLowerCase();
  if (filter === 'all') return true;
  if (filter === 'active') return (INSTANCE_CENTER_ACTIVE_STATES as readonly string[]).includes(state);
  if (filter === 'retained') return state === 'retained_idle' && !instance.runtime_deleted;
  return (INSTANCE_CENTER_HISTORY_STATES as readonly string[]).includes(state);
}

/** Merge full active set + recent overview summaries, deduplicated by key with active items first. */
export function mergeActiveWithRecent<T>(
  activeItems: T[],
  recentItems: T[],
  keyOf: (item: T) => string,
): T[] {
  const result: T[] = [];
  const seen = new Set<string>();
  for (const item of activeItems) {
    const key = keyOf(item);
    if (!key || seen.has(key)) continue;
    seen.add(key);
    result.push(item);
  }
  for (const item of recentItems) {
    const key = keyOf(item);
    if (!key || seen.has(key)) continue;
    seen.add(key);
    result.push(item);
  }
  return result;
}

/** Append next cursor page items while preserving order and deduplicating by ID. */
export function mergeCursorPage<T>(
  existing: T[],
  incoming: T[],
  keyOf: (item: T) => string,
): T[] {
  const indexByKey = new Map<string, number>();
  const merged: T[] = [];
  for (const item of existing) {
    const key = keyOf(item);
    if (!key || indexByKey.has(key)) continue;
    indexByKey.set(key, merged.length);
    merged.push(item);
  }
  for (const item of incoming) {
    const key = keyOf(item);
    if (!key) continue;
    const existingIdx = indexByKey.get(key);
    if (existingIdx !== undefined) {
      merged[existingIdx] = item;
    } else {
      indexByKey.set(key, merged.length);
      merged.push(item);
    }
  }
  return merged;
}

/**
 * Overlay real-time overview summaries onto cursor-paginated history rows:
 * - Updates already-loaded history items in place with fresher overview data.
 * - Prepends newly-arrived active items matching the current filter.
 * - Keeps items strictly deduplicated by ID.
 */
export function overlayLiveSummaries<T>(
  historyItems: T[],
  liveItems: T[],
  keyOf: (item: T) => string,
  matchesFilter: (item: T) => boolean,
  isLiveCandidate: (item: T) => boolean,
): T[] {
  const liveByKey = new Map<string, T>();
  for (const item of liveItems) {
    const key = keyOf(item);
    if (key && !liveByKey.has(key)) liveByKey.set(key, item);
  }

  const seen = new Set<string>();
  const updatedHistory: T[] = [];
  for (const item of historyItems) {
    const key = keyOf(item);
    if (!key || seen.has(key)) continue;
    seen.add(key);
    const fresher = liveByKey.get(key);
    const resolved = fresher ?? item;
    if (matchesFilter(resolved)) {
      updatedHistory.push(resolved);
    }
  }

  const prepended: T[] = [];
  for (const item of liveItems) {
    const key = keyOf(item);
    if (!key || seen.has(key)) continue;
    if (!isLiveCandidate(item) || !matchesFilter(item)) continue;
    seen.add(key);
    prepended.push(item);
  }

  return prepended.length ? [...prepended, ...updatedHistory] : updatedHistory;
}

export interface StaleGuard {
  next: () => number;
  isCurrent: (seq: number) => boolean;
  invalidate: () => number;
  current: () => number;
}

export function createStaleGuard(): StaleGuard {
  let seq = 0;
  return {
    next() {
      seq += 1;
      return seq;
    },
    isCurrent(candidate: number) {
      return candidate === seq;
    },
    invalidate() {
      seq += 1;
      return seq;
    },
    current() {
      return seq;
    },
  };
}
