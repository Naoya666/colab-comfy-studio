import { useCallback, useEffect, useRef, useState } from 'react';
import type { GpuAccount } from '../components/AccountDirectory';
import { apiFetch, apiMessage } from '../lib/api-client';
import {
  getGpuOverview,
  getGpuUsageOverview,
  getRecoveryStatus,
  listAllActiveGpuInstances,
  listAllActiveGpuJobs,
  type GpuInstanceSummary,
  type GpuOverview,
  type GpuJobSummary,
  type GpuUsageOverview,
  type RecoveryPlan,
} from '../lib/gpu-api';
import { instanceIdOf, record, uniqueBy } from '../lib/create-runtime-prefs';
import {
  isActiveInstanceSummary,
  isActiveJobSummary,
  mergeActiveWithRecent,
} from '../lib/history-pagination';
import type { ComputeSubTab, MainTab } from '../lib/route-state';
import { useSmartPoll } from '../lib/smart-poll';

export interface UseMonitorOverviewOptions {
  loggedIn: boolean;
  tab: MainTab;
  computeSubTab: ComputeSubTab;
}

export function useMonitorOverview({
  loggedIn,
  tab,
  computeSubTab,
}: UseMonitorOverviewOptions) {
  const [overview, setOverview] = useState<GpuOverview | null>(null);
  const [jobs, setJobs] = useState<GpuJobSummary[]>([]);
  const [instances, setInstances] = useState<GpuInstanceSummary[]>([]);
  const [accounts, setAccounts] = useState<GpuAccount[]>([]);
  const [accountsLoaded, setAccountsLoaded] = useState(false);
  const [recoveryPlans, setRecoveryPlans] = useState<RecoveryPlan[]>([]);
  const [usage, setUsage] = useState<GpuUsageOverview | null>(null);
  const [jobError, setJobError] = useState('');
  const [refreshingJobs, setRefreshingJobs] = useState(false);
  const [historyRefreshSeq, setHistoryRefreshSeq] = useState(0);

  const loggedInRef = useRef(loggedIn);
  loggedInRef.current = loggedIn;

  const overviewSequenceRef = useRef(0);
  const appliedOverviewSequenceRef = useRef(0);
  const usageSequenceRef = useRef(0);
  const appliedUsageSequenceRef = useRef(0);
  const resourceSequenceRef = useRef(0);
  const appliedResourceSequenceRef = useRef(0);

  const manualOverviewAbortRef = useRef<AbortController | null>(null);
  const manualUsageAbortRef = useRef<AbortController | null>(null);
  const manualResourceAbortRef = useRef<AbortController | null>(null);

  const cancelManualRequests = useCallback(() => {
    manualOverviewAbortRef.current?.abort();
    manualOverviewAbortRef.current = null;
    manualUsageAbortRef.current?.abort();
    manualUsageAbortRef.current = null;
    manualResourceAbortRef.current?.abort();
    manualResourceAbortRef.current = null;
  }, []);

  // Session-switch & logout cleanup: abort any in-flight manual requests, advance sequence guards,
  // and clear cached overview/account/usage state so old-session responses can never overwrite a new session.
  useEffect(() => {
    if (loggedIn) return;
    cancelManualRequests();
    overviewSequenceRef.current += 1;
    appliedOverviewSequenceRef.current = overviewSequenceRef.current;
    usageSequenceRef.current += 1;
    appliedUsageSequenceRef.current = usageSequenceRef.current;
    resourceSequenceRef.current += 1;
    appliedResourceSequenceRef.current = resourceSequenceRef.current;
    setOverview(null);
    setJobs([]);
    setInstances([]);
    setAccounts([]);
    setAccountsLoaded(false);
    setRecoveryPlans([]);
    setUsage(null);
    setJobError('');
    setRefreshingJobs(false);
  }, [loggedIn, cancelManualRequests]);

  useEffect(() => () => cancelManualRequests(), [cancelManualRequests]);

  const refreshUsage = useCallback(async (signal?: AbortSignal) => {
    if (!loggedInRef.current) return;
    let manualController: AbortController | null = null;
    let effectiveSignal = signal;
    if (!effectiveSignal) {
      manualUsageAbortRef.current?.abort();
      manualController = new AbortController();
      manualUsageAbortRef.current = manualController;
      effectiveSignal = manualController.signal;
    }
    const sequence = ++usageSequenceRef.current;
    try {
      const value = await getGpuUsageOverview(effectiveSignal);
      if (!effectiveSignal.aborted && loggedInRef.current && sequence >= appliedUsageSequenceRef.current) {
        appliedUsageSequenceRef.current = sequence;
        setUsage(value);
      }
    } finally {
      if (manualController && manualUsageAbortRef.current === manualController) {
        manualUsageAbortRef.current = null;
      }
    }
  }, []);

  const refreshOverview = useCallback(async (signal?: AbortSignal, options?: { bumpHistory?: boolean }) => {
    if (!loggedInRef.current) return;
    let manualController: AbortController | null = null;
    let effectiveSignal = signal;
    if (!effectiveSignal) {
      manualOverviewAbortRef.current?.abort();
      manualController = new AbortController();
      manualOverviewAbortRef.current = manualController;
      effectiveSignal = manualController.signal;
      setRefreshingJobs(true);
    }
    const seq = ++overviewSequenceRef.current;
    try {
      const nextOverview = await getGpuOverview(20, effectiveSignal);
      if (effectiveSignal.aborted || !loggedInRef.current || seq < appliedOverviewSequenceRef.current) return;

      const recentJobs = nextOverview.recent_jobs || [];
      const recentInstances = nextOverview.recent_instances || [];
      const recentActiveJobsCount = recentJobs.filter(isActiveJobSummary).length;
      const recentActiveInstancesCount = recentInstances.filter(isActiveInstanceSummary).length;

      const [overflowActiveJobs, overflowActiveInstances] = await Promise.all([
        nextOverview.active_jobs_total > recentActiveJobsCount
          ? listAllActiveGpuJobs(effectiveSignal).catch(() => null)
          : Promise.resolve(null),
        nextOverview.active_instances_count > recentActiveInstancesCount
          ? listAllActiveGpuInstances(effectiveSignal).catch(() => null)
          : Promise.resolve(null),
      ]);
      if (effectiveSignal.aborted || !loggedInRef.current || seq < appliedOverviewSequenceRef.current) return;

      appliedOverviewSequenceRef.current = seq;
      setOverview(nextOverview);
      setJobs(
        overflowActiveJobs
          ? mergeActiveWithRecent(overflowActiveJobs, recentJobs, (item) => item.id)
          : uniqueBy(recentJobs, (item) => item.id),
      );
      setInstances(
        overflowActiveInstances
          ? mergeActiveWithRecent(overflowActiveInstances, recentInstances, (item) => instanceIdOf(item))
          : uniqueBy(recentInstances, (item) => instanceIdOf(item)),
      );
      setJobError('');
      if (options?.bumpHistory) {
        setHistoryRefreshSeq((value) => value + 1);
      }
    } catch (cause) {
      if (!effectiveSignal.aborted && loggedInRef.current && seq >= appliedOverviewSequenceRef.current) {
        setJobError(apiMessage(cause));
      }
    } finally {
      if (manualController && manualOverviewAbortRef.current === manualController) {
        manualOverviewAbortRef.current = null;
        setRefreshingJobs(false);
      }
    }
  }, []);

  const refreshResources = useCallback(async (signal?: AbortSignal) => {
    if (!loggedInRef.current) return;
    let manualController: AbortController | null = null;
    let effectiveSignal = signal;
    if (!effectiveSignal) {
      manualResourceAbortRef.current?.abort();
      manualController = new AbortController();
      manualResourceAbortRef.current = manualController;
      effectiveSignal = manualController.signal;
    }
    const seq = ++resourceSequenceRef.current;
    try {
      const [accountResult, recoveryResult] = await Promise.all([
        apiFetch<unknown>('/api/gpu/accounts', { signal: effectiveSignal }),
        getRecoveryStatus(effectiveSignal).catch(() => null),
      ]);
      if (effectiveSignal.aborted || !loggedInRef.current || seq < appliedResourceSequenceRef.current) return;
      appliedResourceSequenceRef.current = seq;
      const nextAccounts = (
        Array.isArray(accountResult)
          ? accountResult
          : record(accountResult) && Array.isArray(accountResult.data)
            ? accountResult.data
            : []
      ) as GpuAccount[];
      setAccounts(uniqueBy(nextAccounts, (account) => account.account_id));
      setAccountsLoaded(true);
      if (recoveryResult && Array.isArray(recoveryResult.active_plans)) {
        setRecoveryPlans(recoveryResult.active_plans);
      }
    } catch {
      /* retry on next poll */
    } finally {
      if (manualController && manualResourceAbortRef.current === manualController) {
        manualResourceAbortRef.current = null;
      }
    }
  }, []);

  const refreshAllMonitorState = useCallback((options?: { bumpHistory?: boolean }) => {
    void refreshResources();
    void refreshOverview(undefined, options);
  }, [refreshOverview, refreshResources]);

  const refreshJobs = useCallback(async (signal?: AbortSignal) => {
    await refreshOverview(signal, signal ? undefined : { bumpHistory: true });
  }, [refreshOverview]);

  // Server-aggregated counts & readiness flags drive polling cadence and badges (never infer from 20-item summaries).
  const activeJobsCount = overview ? overview.active_jobs_count : 0;
  const hasAnyActiveJob = overview ? overview.has_active_jobs : false;
  const activeInstancesCount = overview ? overview.active_instances_count : 0;
  const hasActiveInstances = overview ? overview.has_active_instances : false;
  const onlineNativeReady = overview ? overview.native_ready : false;
  const hasActiveRecoveryPlans = recoveryPlans.length > 0;

  useSmartPoll(async (signal) => {
    try { await refreshUsage(signal); } catch { /* Retry on the next refresh. */ }
  }, {
    enabled: loggedIn,
    active: tab === '监控' || tab === '设置' || tab === '原生 ComfyUI' || hasActiveInstances,
    activeMs: 10000,
    idleMs: 25000,
  });

  useSmartPoll(refreshResources, {
    enabled: loggedIn,
    active: hasActiveInstances || hasAnyActiveJob || hasActiveRecoveryPlans || tab === '监控',
    activeMs: 5000,
    idleMs: 25000,
  });

  useSmartPoll(refreshOverview, {
    enabled: loggedIn,
    active: hasAnyActiveJob || hasActiveInstances || hasActiveRecoveryPlans || (tab === '监控' && (computeSubTab === 'tasks' || computeSubTab === 'instances')),
    activeMs: 4000,
    idleMs: 20000,
  });

  return {
    overview,
    jobs,
    setJobs,
    instances,
    setInstances,
    accounts,
    setAccounts,
    accountsLoaded,
    recoveryPlans,
    usage,
    jobError,
    setJobError,
    refreshingJobs,
    historyRefreshSeq,
    activeJobsCount,
    hasAnyActiveJob,
    activeInstancesCount,
    hasActiveInstances,
    onlineNativeReady,
    hasActiveRecoveryPlans,
    refreshUsage,
    refreshOverview,
    refreshResources,
    refreshJobs,
    refreshAllMonitorState,
  };
}
