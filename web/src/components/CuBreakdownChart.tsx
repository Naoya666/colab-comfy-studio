import { useEffect, useId, useMemo, useRef, useState } from 'react';
import type { CuBreakdownGroupBy, CuBreakdownSeries } from '../lib/gpu-api';
import {
  buildSmoothLinePath,
  buildStackedBandPath,
  computeYAxisScale,
  type ChartCoord,
} from '../lib/cu-chart';
import { cuNumber } from '../lib/ui-helpers';
import styles from '../gpu.module.css';

export const BREAKDOWN_PALETTE = [
  '#7c6ee6', // Indigo violet (reference primary)
  'var(--text)', // Ink / contrast foreground (reference secondary)
  '#10b981', // Emerald
  '#f59e0b', // Amber
  '#0ea5e9', // Sky
  '#f43f5e', // Rose
] as const;

export const OTHER_SERIES_COLOR = '#94a3b8';
export const MAX_CHART_SERIES = 6;

export function getBreakdownSeriesColor(index: number): string {
  if (index < MAX_CHART_SERIES) return BREAKDOWN_PALETTE[index];
  return OTHER_SERIES_COLOR;
}

type ChartMode = 'compare' | 'stacked';

interface ChartSeriesItem {
  key: string;
  label: string;
  color: string;
  actual_cu: number;
  values: number[];
}

function formatAxisTick(value: number): string {
  if (value === 0) return '0';
  if (value >= 100) return value.toFixed(0);
  if (Number.isInteger(value)) return String(value);
  return value >= 10 ? value.toFixed(1) : value.toFixed(2).replace(/0$/, '');
}

function formatBucketAxisLabel(bucket: string, granularity: 'hour' | 'day'): string {
  if (granularity === 'hour') return `${bucket}时`;
  return bucket.length >= 10 ? bucket.slice(5) : bucket;
}

function formatBucketTooltipTitle(bucket: string, granularity: 'hour' | 'day', rangeDate?: string): string {
  if (granularity === 'hour') {
    const hour = Number(bucket.slice(0, 2));
    const nextHour = String((hour + 1) % 24).padStart(2, '0');
    const prefix = rangeDate ? `${rangeDate} ` : '';
    return `${prefix}${bucket} – ${nextHour}:00`;
  }
  return bucket;
}

export function CuBreakdownChart({
  groupBy,
  granularity,
  buckets,
  series,
  rangeStart,
  clipped,
  loading,
}: {
  groupBy: CuBreakdownGroupBy;
  granularity: 'hour' | 'day';
  buckets: string[];
  series: CuBreakdownSeries[];
  rangeStart?: string;
  clipped?: boolean;
  loading?: boolean;
}) {
  const [mode, setMode] = useState<ChartMode>('compare');
  const [hiddenKeys, setHiddenKeys] = useState<Set<string>>(() => new Set());
  const [focusedKey, setFocusedKey] = useState<string | null>(null);
  const stageRef = useRef<HTMLDivElement | null>(null);
  const stageLeftRef = useRef<number | null>(null);
  const [stageWidth, setStageWidth] = useState(560);
  const [hoveredIdx, setHoveredIdx] = useState<number | null>(null);
  const [touchPinnedIdx, setTouchPinnedIdx] = useState<number | null>(null);
  const uid = useId().replace(/:/g, '');

  // Collapse tail series beyond MAX_CHART_SERIES into an aggregated "其他" line for legibility.
  const chartSeries = useMemo<ChartSeriesItem[]>(() => {
    const withData = series.filter(s => s.actual_cu > 0 || s.values.some(v => v > 0));
    if (withData.length <= MAX_CHART_SERIES) {
      return withData.map((s, idx) => ({
        key: s.key,
        label: s.label,
        color: getBreakdownSeriesColor(idx),
        actual_cu: s.actual_cu,
        values: s.values,
      }));
    }
    const head = withData.slice(0, MAX_CHART_SERIES - 1).map((s, idx) => ({
      key: s.key,
      label: s.label,
      color: getBreakdownSeriesColor(idx),
      actual_cu: s.actual_cu,
      values: s.values,
    }));
    const tail = withData.slice(MAX_CHART_SERIES - 1);
    const otherValues = buckets.map((_, bIdx) =>
      tail.reduce((sum, item) => sum + (item.values[bIdx] || 0), 0),
    );
    const otherTotal = tail.reduce((sum, item) => sum + item.actual_cu, 0);
    return [
      ...head,
      {
        key: '__other__',
        label: `其他 (${tail.length})`,
        color: OTHER_SERIES_COLOR,
        actual_cu: otherTotal,
        values: otherValues,
      },
    ];
  }, [series, buckets]);

  // Clear hidden/focus/hover state when switching dimension or series keys completely change.
  const seriesSig = useMemo(() => chartSeries.map(s => s.key).join('|'), [chartSeries]);
  useEffect(() => {
    setHiddenKeys(new Set());
    setFocusedKey(null);
    setHoveredIdx(null);
    setTouchPinnedIdx(null);
  }, [groupBy, seriesSig, buckets.length]);

  useEffect(() => {
    const el = stageRef.current;
    if (!el) return;
    const update = () => {
      const rect = el.getBoundingClientRect();
      stageLeftRef.current = rect.left;
      const w = Math.floor(rect.width);
      if (w >= 200) setStageWidth(w);
    };
    update();
    if (typeof ResizeObserver === 'undefined') return;
    const observer = new ResizeObserver(update);
    observer.observe(el);
    return () => observer.disconnect();
  }, []);

  useEffect(() => {
    if (touchPinnedIdx === null) return;
    const onOutside = (event: PointerEvent) => {
      if (stageRef.current && !stageRef.current.contains(event.target as Node)) {
        setTouchPinnedIdx(null);
      }
    };
    document.addEventListener('pointerdown', onOutside);
    return () => document.removeEventListener('pointerdown', onOutside);
  }, [touchPinnedIdx]);

  const visibleSeries = useMemo(
    () => chartSeries.filter(s => !hiddenKeys.has(s.key)),
    [chartSeries, hiddenKeys],
  );

  // Compute peak value and bucket summary across currently visible series.
  const stats = useMemo(() => {
    let totalVisible = 0;
    for (const s of visibleSeries) totalVisible += s.actual_cu;

    let peakVal = 0;
    let peakBucket = '';
    let yPeak = 0;

    for (let i = 0; i < buckets.length; i++) {
      let bucketSum = 0;
      let bucketMax = 0;
      for (const s of visibleSeries) {
        const v = Math.max(0, s.values[i] || 0);
        bucketSum += v;
        if (v > bucketMax) bucketMax = v;
      }
      const modeVal = mode === 'stacked' ? bucketSum : bucketMax;
      if (modeVal > yPeak) yPeak = modeVal;
      if (bucketSum > peakVal) {
        peakVal = bucketSum;
        peakBucket = buckets[i];
      }
    }
    return { totalVisible, peakVal, peakBucket, yPeak };
  }, [visibleSeries, buckets, mode]);

  const scale = useMemo(
    () => computeYAxisScale(stats.yPeak, null, null),
    [stats.yPeak],
  );

  const isNarrow = stageWidth < 430;
  const chartW = stageWidth;
  const chartH = isNarrow ? 172 : 208;
  const padL = scale.yMax >= 100 ? 40 : 34;
  const padR = 14;
  const padT = 16;
  const padB = 28;
  const plotW = Math.max(120, chartW - padL - padR);
  const plotH = Math.max(68, chartH - padT - padB);
  const baselineY = padT + plotH;

  const xAt = (idx: number) =>
    buckets.length <= 1
      ? padL + plotW / 2
      : padL + (plotW * idx) / (buckets.length - 1);

  const yAt = (value: number) => {
    const ratio = scale.yMax > 0 ? Math.min(1, Math.max(0, value / scale.yMax)) : 0;
    return baselineY - ratio * plotH;
  };

  // Precompute geometry for each visible series (both compare and stacked modes).
  const plottedLayers = useMemo(() => {
    if (!buckets.length || !visibleSeries.length) return [];

    if (mode === 'compare') {
      // Draw larger/primary series first so smaller foreground series remain legible on top.
      return visibleSeries.map((s) => {
        const coords: ChartCoord[] = buckets.map((_, idx) => ({
          x: xAt(idx),
          y: yAt(Math.max(0, s.values[idx] || 0)),
        }));
        const { linePath, areaPath } = buildSmoothLinePath(coords, baselineY);
        return { series: s, topCoords: coords, linePath, areaPath };
      });
    }

    // Stacked mode: stack from largest at bottom to smallest on top for visual stability.
    const cumulative = new Array<number>(buckets.length).fill(0);
    return visibleSeries.map((s) => {
      const bottomCoords: ChartCoord[] = buckets.map((_, idx) => ({
        x: xAt(idx),
        y: yAt(cumulative[idx]),
      }));
      const topCoords: ChartCoord[] = buckets.map((_, idx) => {
        cumulative[idx] += Math.max(0, s.values[idx] || 0);
        return { x: xAt(idx), y: yAt(cumulative[idx]) };
      });
      const { linePath, areaPath } = buildStackedBandPath(topCoords, bottomCoords, baselineY);
      return { series: s, topCoords, linePath, areaPath };
    });
  }, [buckets, visibleSeries, mode, padL, plotW, plotH, baselineY, scale.yMax]);

  const activeIdx = hoveredIdx ?? touchPinnedIdx;

  const activeRows = useMemo(() => {
    if (activeIdx === null || !buckets.length) return [];
    const items = visibleSeries
      .map(s => ({
        key: s.key,
        label: s.label,
        color: s.color,
        value: Math.max(0, s.values[activeIdx] || 0),
      }))
      .filter(item => item.value > 0)
      .sort((a, b) => b.value - a.value);
    const total = items.reduce((acc, item) => acc + item.value, 0);
    return items.map(item => ({
      ...item,
      pct: total > 0 ? (item.value / total) * 100 : 0,
    }));
  }, [activeIdx, buckets.length, visibleSeries]);

  // X-axis tick selection: crisp reference-style ticks for 24h view, adaptive spacing for multi-day.
  const xTickIndices = useMemo(() => {
    const n = buckets.length;
    if (n === 0) return [];
    if (n === 1) return [0];
    if (granularity === 'hour' && n === 24) {
      return isNarrow ? [0, 12, 23] : [0, 6, 12, 18, 23];
    }
    const maxLabels = Math.max(2, Math.floor(plotW / 64));
    const step = n <= maxLabels ? 1 : Math.max(1, Math.ceil((n - 1) / (maxLabels - 1)));
    const indices: number[] = [];
    for (let i = 0; i < n; i++) {
      const isFirst = i === 0;
      const isLast = i === n - 1;
      const nearLast = !isLast && n - 1 - i < step * 0.6;
      if (isFirst || isLast || (!nearLast && i % step === 0)) {
        indices.push(i);
      }
    }
    return indices;
  }, [buckets.length, granularity, isNarrow, plotW]);

  if (!buckets.length) return null;

  const activeBucket = activeIdx !== null ? buckets[activeIdx] ?? null : null;
  const activeX = activeIdx !== null ? xAt(activeIdx) : null;
  const activeBucketTotal = activeRows.reduce((acc, item) => acc + item.value, 0);

  function toggleSeries(key: string) {
    setHiddenKeys((prev) => {
      const next = new Set(prev);
      if (next.has(key)) {
        next.delete(key);
        return next;
      }
      // Keep at least one series visible; clicking the last remaining one restores all.
      if (chartSeries.length - next.size <= 1) {
        return new Set();
      }
      next.add(key);
      return next;
    });
  }

  function refreshStageLeft() {
    const el = stageRef.current;
    if (el) stageLeftRef.current = el.getBoundingClientRect().left;
  }

  function resolveIndexFromClientX(clientX: number, refresh = false): number {
    const el = stageRef.current;
    if (!el || buckets.length <= 1) return 0;
    if (refresh || stageLeftRef.current === null) {
      stageLeftRef.current = el.getBoundingClientRect().left;
    }
    const relX = clientX - stageLeftRef.current;
    const ratio = (relX - padL) / plotW;
    const clamped = Math.max(0, Math.min(1, ratio));
    return Math.round(clamped * (buckets.length - 1));
  }

  function handlePointerEnter() {
    refreshStageLeft();
  }

  function handlePointerMove(event: React.PointerEvent<SVGSVGElement>) {
    if (event.pointerType === 'touch') return;
    const nextIdx = resolveIndexFromClientX(event.clientX);
    setHoveredIdx((curr) => (curr === nextIdx ? curr : nextIdx));
  }

  function handlePointerLeave(event: React.PointerEvent<SVGSVGElement>) {
    if (event.pointerType === 'touch') return;
    setHoveredIdx(null);
  }

  function handlePointerUp(event: React.PointerEvent<SVGSVGElement>) {
    if (event.pointerType !== 'touch') return;
    const idx = resolveIndexFromClientX(event.clientX, true);
    setTouchPinnedIdx((curr) => (curr === idx ? null : idx));
  }

  // Tooltip placement without clipping viewport edges.
  const tooltipEstW = Math.min(220, Math.max(150, chartW - 12));
  const tooltipPlaceLeft = activeX !== null ? chartW - activeX < tooltipEstW + 18 : false;
  const rawTooltipLeft = activeX !== null
    ? (tooltipPlaceLeft ? activeX - 12 - tooltipEstW : activeX + 12)
    : 4;
  const tooltipLeftPx = Math.max(4, Math.min(Math.max(4, chartW - tooltipEstW - 4), rawTooltipLeft));
  const tooltipTopPx = 10;

  return (
    <div
      className={styles.chartCard}
      aria-label={groupBy === 'account' ? '按账号 CU 消耗面积图' : '按 GPU CU 消耗面积图'}
    >
      <div className={styles.chartHead}>
        <div className={styles.chartSummary} aria-label="区间维度概览">
          <span className={styles.chartStat}>
            <small>合计</small>
            <strong>{cuNumber(stats.totalVisible)}</strong>
            <small>CU</small>
          </span>
          <span className={styles.chartStatSep} aria-hidden />
          <span className={styles.chartStat}>
            <small>{groupBy === 'account' ? '账号' : '规格'}</small>
            <strong>{series.length}</strong>
          </span>
          {stats.peakVal > 0 && stats.peakBucket && (
            <>
              <span className={styles.chartStatSep} aria-hidden />
              <span className={styles.chartStat}>
                <small>{granularity === 'hour' ? '时峰' : '日峰'}</small>
                <strong>{cuNumber(stats.peakVal)}</strong>
                <small>（{formatBucketAxisLabel(stats.peakBucket, granularity)}）</small>
              </span>
            </>
          )}
        </div>

        <div className={styles.chartHeadActions}>
          {loading && <span className="muted small">更新中…</span>}
          <div className={styles.chartModeSwitch} role="group" aria-label="面积图模式">
            <button
              type="button"
              className={styles.chartModeBtn}
              data-active={mode === 'compare'}
              aria-pressed={mode === 'compare'}
              onClick={() => setMode('compare')}
            >
              对比
            </button>
            <button
              type="button"
              className={styles.chartModeBtn}
              data-active={mode === 'stacked'}
              aria-pressed={mode === 'stacked'}
              onClick={() => setMode('stacked')}
            >
              堆叠
            </button>
          </div>
        </div>
      </div>

      {chartSeries.length > 0 && (
        <div className={styles.chartLegend} role="group" aria-label="图例筛选">
          {chartSeries.map((item) => {
            const hidden = hiddenKeys.has(item.key);
            const focused = focusedKey === item.key;
            return (
              <button
                key={item.key}
                type="button"
                className={styles.chartLegendChip}
                data-hidden={hidden}
                data-focused={focused}
                aria-pressed={!hidden}
                title={hidden ? `显示 ${item.label}` : `点击隐藏 ${item.label}`}
                onClick={() => toggleSeries(item.key)}
                onMouseEnter={() => { if (!hidden) setFocusedKey(item.key); }}
                onMouseLeave={() => setFocusedKey((curr) => (curr === item.key ? null : curr))}
              >
                <span className={styles.chartLegendDot} style={{ background: item.color }} aria-hidden />
                <span className={styles.chartLegendLabel}>{item.label}</span>
                <span className={styles.chartLegendVal}>{cuNumber(item.actual_cu)}</span>
              </button>
            );
          })}
        </div>
      )}

      <div ref={stageRef} className={styles.chartStage}>
        <svg
          className={styles.chartSvg}
          width={chartW}
          height={chartH}
          viewBox={`0 0 ${chartW} ${chartH}`}
          role="img"
          aria-label={`${groupBy === 'account' ? '按账号' : '按 GPU'} CU 消耗${mode === 'stacked' ? '堆叠' : '对比'}面积图`}
          style={{ cursor: 'crosshair' }}
          onPointerEnter={handlePointerEnter}
          onPointerMove={handlePointerMove}
          onPointerLeave={handlePointerLeave}
          onPointerUp={handlePointerUp}
        >
          <defs>
            {plottedLayers.map(({ series: s }, layerIdx) => (
              <linearGradient key={s.key} id={`${uid}-g-${layerIdx}`} x1="0" y1="0" x2="0" y2="1">
                <stop
                  offset="0%"
                  stopColor={s.color}
                  stopOpacity={mode === 'stacked' ? 0.34 : 0.18}
                />
                <stop
                  offset="78%"
                  stopColor={s.color}
                  stopOpacity={mode === 'stacked' ? 0.16 : 0.05}
                />
                <stop
                  offset="100%"
                  stopColor={s.color}
                  stopOpacity={mode === 'stacked' ? 0.08 : 0.01}
                />
              </linearGradient>
            ))}
          </defs>

          {/* Horizontal grid & Y ticks */}
          {scale.ticks.map((tick) => {
            const ratio = scale.yMax > 0 ? tick / scale.yMax : 0;
            const y = baselineY - ratio * plotH;
            const isBase = tick === 0;
            return (
              <g key={tick}>
                <line
                  x1={padL}
                  x2={chartW - padR}
                  y1={y}
                  y2={y}
                  className={isBase ? styles.chartBaseLine : styles.chartGridLine}
                />
                <text
                  x={padL - 8}
                  y={y + 3.5}
                  textAnchor="end"
                  className={styles.chartAxisText}
                >
                  {formatAxisTick(tick)}
                </text>
              </g>
            );
          })}

          {/* Multi-series smooth areas & strokes */}
          {buckets.length >= 2 && plottedLayers.map(({ series: s, linePath, areaPath }, layerIdx) => {
            const dimmed = focusedKey !== null && focusedKey !== s.key;
            const highlighted = focusedKey === s.key;
            return (
              <g
                key={s.key}
                className={styles.chartSeriesGroup}
                style={{ opacity: dimmed ? 0.18 : 1 }}
              >
                <path
                  d={areaPath}
                  fill={`url(#${uid}-g-${layerIdx})`}
                  className={styles.chartAreaPath}
                />
                <path
                  d={linePath}
                  fill="none"
                  stroke={s.color}
                  strokeWidth={highlighted ? 2.4 : 1.85}
                  strokeLinecap="round"
                  strokeLinejoin="round"
                  className={styles.chartMultiLinePath}
                />
              </g>
            );
          })}

          {/* Single-bucket graceful fallback */}
          {buckets.length === 1 && plottedLayers.map(({ series: s, topCoords }) => {
            const c = topCoords[0];
            if (!c || (s.values[0] || 0) <= 0) return null;
            return (
              <g key={s.key}>
                <line
                  x1={c.x}
                  x2={c.x}
                  y1={baselineY}
                  y2={c.y}
                  stroke={s.color}
                  strokeWidth={1.5}
                  strokeDasharray="2 3"
                  opacity={0.45}
                />
                <circle cx={c.x} cy={c.y} r={4} fill={s.color} stroke="var(--bg)" strokeWidth={1.8} />
              </g>
            );
          })}

          {/* Vertical hover / pinned crosshair & active series markers */}
          {activeIdx !== null && activeX !== null && (
            <g className={styles.chartCrosshairGroup}>
              <line
                x1={activeX}
                x2={activeX}
                y1={padT}
                y2={baselineY}
                className={styles.chartCrosshair}
              />
              {plottedLayers.map(({ series: s, topCoords }) => {
                const val = s.values[activeIdx] || 0;
                const c = topCoords[activeIdx];
                if (!c || val <= 0) return null;
                const dimmed = focusedKey !== null && focusedKey !== s.key;
                return (
                  <g key={s.key} style={{ opacity: dimmed ? 0.25 : 1 }}>
                    <circle cx={c.x} cy={c.y} r={7.5} fill={s.color} opacity={0.16} />
                    <circle cx={c.x} cy={c.y} r={3.6} fill={s.color} stroke="var(--bg)" strokeWidth={1.8} />
                  </g>
                );
              })}
            </g>
          )}

          {/* X-axis ticks */}
          {xTickIndices.map((idx) => {
            const bucket = buckets[idx];
            const isFirst = idx === 0;
            const isLast = idx === buckets.length - 1;
            const anchor = buckets.length === 1
              ? 'middle'
              : isFirst ? 'start' : isLast ? 'end' : 'middle';
            return (
              <text
                key={bucket}
                x={xAt(idx)}
                y={chartH - 7}
                textAnchor={anchor}
                className={styles.chartAxisText}
                data-active={activeIdx === idx}
              >
                {formatBucketAxisLabel(bucket, granularity)}
              </text>
            );
          })}
        </svg>

        {activeBucket && activeX !== null && (
          <div
            className={`${styles.chartTooltip} ${styles.chartMultiTooltip}`}
            data-side={tooltipPlaceLeft ? 'left' : 'right'}
            data-interactive={touchPinnedIdx !== null}
            style={{
              width: `${tooltipEstW}px`,
              transform: `translate3d(${tooltipLeftPx}px, ${tooltipTopPx}px, 0)`,
            }}
            role="status"
            aria-live="polite"
          >
            <div className={styles.chartTooltipDate}>
              <strong>{formatBucketTooltipTitle(activeBucket, granularity, granularity === 'hour' ? rangeStart : undefined)}</strong>
            </div>

            {activeRows.length > 0 ? (
              <div className={styles.chartMultiTooltipList}>
                {activeRows.map((row) => (
                  <div key={row.key} className={styles.chartMultiTooltipRow}>
                    <span className={styles.chartMultiTooltipName}>
                      <span className={styles.chartLegendDot} style={{ background: row.color }} aria-hidden />
                      <span>{row.label}</span>
                    </span>
                    <span className={styles.chartMultiTooltipNum}>
                      <strong>{cuNumber(row.value)}</strong>
                      <small>{row.pct >= 1 ? `${Math.round(row.pct)}%` : '<1%'}</small>
                    </span>
                  </div>
                ))}
                {activeRows.length > 1 && (
                  <div className={styles.chartMultiTooltipTotal}>
                    <span>合计</span>
                    <strong>{cuNumber(activeBucketTotal)} CU</strong>
                  </div>
                )}
              </div>
            ) : (
              <div className="muted small">无消耗</div>
            )}
          </div>
        )}
      </div>

      {clipped && (
        <p className="muted small">
          面积图最多展示区间内最近 45 天，下方排行统计完整所选范围。
        </p>
      )}
    </div>
  );
}
