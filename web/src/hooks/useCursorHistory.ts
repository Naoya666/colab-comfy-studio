import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { apiMessage } from '../lib/api-client';
import type { CursorPage } from '../lib/gpu-api';
import {
  mergeCursorPage,
  overlayLiveSummaries,
  refreshHistoryRows,
  type HistorySummary,
} from '../lib/history-pagination';

export interface UseCursorHistoryOptions<T extends HistorySummary> {
  active: boolean;
  liveItems: T[];
  refreshSeq?: number;
  keyOf: (item: T) => string;
  matchesFilter: (item: T) => boolean;
  isActiveItem: (item: T) => boolean;
  fetchPage: (cursor: string | null, signal: AbortSignal) => Promise<CursorPage<T>>;
  onReset?: () => void;
}

/**
 * Shared cursor-paginated history state machine with:
 * - AbortController cancellation on filter/tab switch and unmount
 * - Monotonic sequence guard discarding out-of-order stale responses
 * - Live overview overlay preserving terminal rows after overview eviction
 */
export function useCursorHistory<T extends HistorySummary>({
  active,
  liveItems,
  refreshSeq = 0,
  keyOf,
  matchesFilter,
  isActiveItem,
  fetchPage,
  onReset,
}: UseCursorHistoryOptions<T>) {
  const [historyItems, setHistoryItems] = useState<T[]>([]);
  const [historyNextCursor, setHistoryNextCursor] = useState<string | null>(null);
  const [historyLoaded, setHistoryLoaded] = useState(false);
  const [historyLoading, setHistoryLoading] = useState(false);
  const [historyLoadingMore, setHistoryLoadingMore] = useState(false);
  const [historyError, setHistoryError] = useState('');
  const historyRequestRef = useRef<AbortController | null>(null);
  const historySeqRef = useRef(0);
  const onResetRef = useRef(onReset);
  onResetRef.current = onReset;

  useEffect(() => {
    const updated = refreshHistoryRows(historyItems, liveItems, keyOf);
    if (updated !== historyItems) {
      setHistoryItems((prev) => (prev === historyItems ? updated : prev));
    }
  }, [historyItems, liveItems, keyOf]);

  const loadPage = useCallback(async (cursor: string | null = null) => {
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
      const page = await fetchPage(cursor, controller.signal);
      if (controller.signal.aborted || seq !== historySeqRef.current) return;
      setHistoryItems((prev) => (
        isLoadMore
          ? mergeCursorPage(prev, page.items, keyOf)
          : mergeCursorPage([], page.items, keyOf)
      ));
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
  }, [fetchPage, keyOf]);

  useEffect(() => {
    if (!active) {
      historySeqRef.current += 1;
      historyRequestRef.current?.abort();
      historyRequestRef.current = null;
      return;
    }
    setHistoryNextCursor(null);
    onResetRef.current?.();
    void loadPage(null);
    return () => {
      historySeqRef.current += 1;
      historyRequestRef.current?.abort();
    };
  }, [active, loadPage, refreshSeq]);

  const mergedItems = useMemo(() => {
    if (!historyLoaded) return liveItems;
    return overlayLiveSummaries(
      historyItems,
      liveItems,
      keyOf,
      matchesFilter,
      isActiveItem,
    );
  }, [historyLoaded, historyItems, liveItems, keyOf, matchesFilter, isActiveItem]);

  return {
    historyItems,
    mergedItems,
    historyNextCursor,
    historyLoaded,
    historyLoading,
    historyLoadingMore,
    historyError,
    loadPage,
  };
}
