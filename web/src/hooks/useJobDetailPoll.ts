import { useCallback, useEffect, useRef, useState } from 'react';
import { apiMessage } from '../lib/api-client';
import { getGpuJob, type GpuJob } from '../lib/gpu-api';
import { useSmartPoll } from '../lib/smart-poll';

const TERMINAL_JOB_STATES = new Set([
  'completed',
  'succeeded',
  'failed',
  'failed_final',
  'cancelled',
  'cancelled_local',
  'blocked',
]);

export interface UseJobDetailPollOptions {
  detailId: string;
  loggedIn: boolean;
  active: boolean;
}

export function useJobDetailPoll({
  detailId,
  loggedIn,
  active,
}: UseJobDetailPollOptions) {
  const [detail, setDetail] = useState<GpuJob | null>(null);
  const [detailError, setDetailError] = useState('');
  const [detailRefresh, setDetailRefresh] = useState(0);
  const detailSequenceRef = useRef(0);

  const triggerDetailRefresh = useCallback(() => {
    setDetailRefresh((value) => value + 1);
  }, []);

  const fetchDetailJob = useCallback(async (targetId: string, signal?: AbortSignal) => {
    const seq = ++detailSequenceRef.current;
    try {
      const job = await getGpuJob(targetId, signal);
      if (!signal?.aborted && seq === detailSequenceRef.current && job.id === targetId) {
        setDetail(job);
        setDetailError('');
      }
    } catch (cause) {
      if (!signal?.aborted && seq === detailSequenceRef.current) {
        setDetailError(apiMessage(cause));
      }
    }
  }, []);

  useEffect(() => {
    if (!detailId || !loggedIn) {
      detailSequenceRef.current += 1;
      setDetail(null);
      setDetailError('');
      return;
    }
    const controller = new AbortController();
    setDetailError('');
    void fetchDetailJob(detailId, controller.signal);
    return () => {
      detailSequenceRef.current += 1;
      controller.abort();
    };
  }, [detailId, detailRefresh, loggedIn, fetchDetailJob]);

  const detailIsNonTerminal = Boolean(
    detailId
    && loggedIn
    && active
    && detail?.id === detailId
    && !TERMINAL_JOB_STATES.has(String(detail.state || '').toLowerCase()),
  );

  useSmartPoll(
    useCallback(async (signal) => {
      if (!detailId) return;
      await fetchDetailJob(detailId, signal);
    }, [detailId, fetchDetailJob]),
    {
      enabled: detailIsNonTerminal,
      active: detailIsNonTerminal,
      activeMs: 4000,
      idleMs: 12000,
      immediate: false,
    },
  );

  const inspectedJob = detail?.id === detailId ? detail : null;

  return {
    detail,
    inspectedJob,
    detailError,
    setDetailError,
    detailIsNonTerminal,
    triggerDetailRefresh,
  };
}
