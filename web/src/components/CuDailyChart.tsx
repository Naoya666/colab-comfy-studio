import { useEffect, useId, useMemo, useRef, useState } from 'react';
import { ArrowUpRight } from 'lucide-react';
import type { CuDailyEntry } from '../lib/gpu-api';
import {
  buildDailySeries,
  buildSmoothLinePath,
  computeIntYAxisScale,
  computeYAxisScale,
} from '../lib/cu-chart';
import { cuNumber } from '../lib/ui-helpers';
import styles from '../gpu.module.css';

const IMAGE_SERIES_COLOR = '#7c6ee6';

function shortDayLabel(iso: string): string {
  return iso.slice(5);
}

function formatAxisTick(value: number): string {
  if (value === 0) return '0';
  if (value >= 100) return value.toFixed(0);
  if (Number.isInteger(value)) return String(value);
  return value >= 10 ? value.toFixed(1) : value.toFixed(2).replace(/0$/, '');
}

export function CuDailyChart({
  days,
  today,
  startDate,
  endDate,
  dailyLimitCu,
  loading,
  onSelectDate,
}: {
  days: CuDailyEntry[];
  today: string;
  startDate: string;
  endDate: string;
  dailyLimitCu?: number | null;
  loading?: boolean;
  onSelectDate?: (date: string) => void;
}) {
  const { points, clipped } = useMemo(
    () => buildDailySeries(days, { today, startDate, endDate, maxPoints: 45 }),
    [days, today, startDate, endDate],
  );

  const stageRef = useRef<HTMLDivElement | null>(null);
  const stageLeftRef = useRef<number | null>(null);
  const [stageWidth, setStageWidth] = useState(560);
  const [hoveredIdx, setHoveredIdx] = useState<number | null>(null);
  const [touchPinnedIdx, setTouchPinnedIdx] = useState<number | null>(null);
  const [limitOverride, setLimitOverride] = useState<boolean | null>(null);
  const [showCu, setShowCu] = useState(true);
  const [showImages, setShowImages] = useState(true);
  const [focusedMetric, setFocusedMetric] = useState<'cu' | 'images' | null>(null);
  const uid = useId().replace(/:/g, '');
  const cuGradId = `${uid}-cu`;
  const imgGradId = `${uid}-img`;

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

  // Reset pinned index when the series changes length/bounds.
  useEffect(() => {
    setHoveredIdx(null);
    setTouchPinnedIdx(null);
  }, [startDate, endDate, points.length]);

  // Dismiss pinned touch tooltip when tapping outside the chart stage.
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

  const summary = useMemo(() => {
    let totalCu = 0;
    let totalImages = 0;
    let peakPoint = points[0] ?? null;
    let peakImagePoint = points[0] ?? null;
    for (const p of points) {
      totalCu += p.actual_cu;
      totalImages += p.images;
      if (!peakPoint || p.actual_cu > peakPoint.actual_cu) {
        peakPoint = p;
      }
      if (!peakImagePoint || p.images > peakImagePoint.images) {
        peakImagePoint = p;
      }
    }
    const avgCu = points.length > 0 ? totalCu / points.length : 0;
    const peakCu = peakPoint?.actual_cu ?? 0;
    const peakImages = peakImagePoint?.images ?? 0;
    const cuPerImage = totalImages > 0 && totalCu > 0 ? totalCu / totalImages : null;
    return { totalCu, avgCu, peakCu, peakPoint, totalImages, peakImages, peakImagePoint, cuPerImage };
  }, [points]);

  const scale = useMemo(
    () => computeYAxisScale(summary.peakCu, dailyLimitCu, limitOverride),
    [summary.peakCu, dailyLimitCu, limitOverride],
  );

  const gridIntervals = Math.max(1, scale.ticks.length - 1);
  const imageScale = useMemo(
    () => computeIntYAxisScale(summary.peakImages, gridIntervals),
    [summary.peakImages, gridIntervals],
  );

  const isNarrow = stageWidth < 430;
  const chartW = stageWidth;
  const chartH = isNarrow ? 168 : 204;
  const padL = showCu ? (scale.yMax >= 100 ? 40 : 34) : 14;
  const padR = showImages ? (imageScale.yMax >= 100 ? 38 : 30) : 14;
  const padT = 22;
  const padB = 26;
  const plotW = Math.max(120, chartW - padL - padR);
  const plotH = Math.max(64, chartH - padT - padB);
  const baselineY = padT + plotH;

  const { cuCoords, cuLinePath, cuAreaPath, imgCoords, imgLinePath, imgAreaPath } = useMemo(() => {
    const xAt = (index: number) =>
      points.length === 1
        ? padL + plotW / 2
        : padL + (plotW * index) / (points.length - 1);

    const nextCuCoords = points.map((point, index) => {
      const ratio = scale.yMax > 0 ? Math.min(1, Math.max(0, point.actual_cu / scale.yMax)) : 0;
      return { x: xAt(index), y: baselineY - ratio * plotH };
    });
    const nextImgCoords = points.map((point, index) => {
      const ratio = imageScale.yMax > 0 ? Math.min(1, Math.max(0, point.images / imageScale.yMax)) : 0;
      return { x: xAt(index), y: baselineY - ratio * plotH };
    });

    const cuPaths = buildSmoothLinePath(nextCuCoords, baselineY);
    const imgPaths = buildSmoothLinePath(nextImgCoords, baselineY);
    return {
      cuCoords: nextCuCoords,
      cuLinePath: cuPaths.linePath,
      cuAreaPath: cuPaths.areaPath,
      imgCoords: nextImgCoords,
      imgLinePath: imgPaths.linePath,
      imgAreaPath: imgPaths.areaPath,
    };
  }, [points, padL, plotW, plotH, baselineY, scale.yMax, imageScale.yMax]);

  if (!points.length) return null;

  const activeIdx = hoveredIdx ?? touchPinnedIdx;
  const activePoint = activeIdx !== null ? points[activeIdx] ?? null : null;
  const activeCuCoord = activeIdx !== null ? cuCoords[activeIdx] ?? null : null;
  const activeImgCoord = activeIdx !== null ? imgCoords[activeIdx] ?? null : null;
  const activeX = activeCuCoord?.x ?? activeImgCoord?.x ?? null;

  const maxXLabels = Math.max(2, Math.floor(plotW / 64));
  const labelStep = points.length <= maxXLabels
    ? 1
    : Math.max(1, Math.ceil((points.length - 1) / (maxXLabels - 1)));

  const limitY = showCu && scale.showLimitInPlot && dailyLimitCu != null
    ? baselineY - Math.min(1, dailyLimitCu / scale.yMax) * plotH
    : null;

  const peakLimitPct = scale.hasLimit && dailyLimitCu
    ? (summary.peakCu / dailyLimitCu) * 100
    : null;

  function toggleMetric(metric: 'cu' | 'images') {
    if (metric === 'cu') {
      if (showCu && !showImages) {
        setShowCu(true);
        setShowImages(true);
      } else {
        setShowCu(v => !v);
      }
      return;
    }
    if (showImages && !showCu) {
      setShowCu(true);
      setShowImages(true);
    } else {
      setShowImages(v => !v);
    }
  }

  function refreshStageLeft() {
    const el = stageRef.current;
    if (el) stageLeftRef.current = el.getBoundingClientRect().left;
  }

  function resolveIndexFromClientX(clientX: number, refresh = false): number {
    const el = stageRef.current;
    if (!el || points.length <= 1) return 0;
    if (refresh || stageLeftRef.current === null) {
      stageLeftRef.current = el.getBoundingClientRect().left;
    }
    const relX = clientX - stageLeftRef.current;
    const ratio = (relX - padL) / plotW;
    const clamped = Math.max(0, Math.min(1, ratio));
    return Math.round(clamped * (points.length - 1));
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
    const idx = resolveIndexFromClientX(event.clientX, true);
    const point = points[idx];
    if (!point) return;
    if (event.pointerType === 'touch') {
      if (touchPinnedIdx === idx) {
        if (onSelectDate && point.sessions > 0) {
          onSelectDate(point.date);
        } else {
          setTouchPinnedIdx(null);
        }
      } else {
        setTouchPinnedIdx(idx);
      }
      return;
    }
    if (onSelectDate && point.sessions > 0) {
      onSelectDate(point.date);
    }
  }

  // Position tooltip neatly left or right of active X without overflowing narrow viewports.
  const tooltipEstW = Math.min(212, Math.max(144, chartW - 8));
  const tooltipPlaceLeft = activeX !== null ? chartW - activeX < tooltipEstW + 16 : false;
  const rawTooltipLeft = activeX !== null
    ? (tooltipPlaceLeft ? activeX - 12 - tooltipEstW : activeX + 12)
    : 4;
  const tooltipLeftPx = Math.max(4, Math.min(Math.max(4, chartW - tooltipEstW - 4), rawTooltipLeft));
  const anchorY = showCu && activeCuCoord
    ? (showImages && activeImgCoord ? Math.min(activeCuCoord.y, activeImgCoord.y) : activeCuCoord.y)
    : (activeImgCoord?.y ?? padT);
  const tooltipTopPx = Math.max(4, Math.min(baselineY - 96, anchorY - 24));

  const showRestingDots = points.length <= 16;
  const cuDimmed = focusedMetric === 'images';
  const imgDimmed = focusedMetric === 'cu';

  return (
    <div className={styles.chartCard} aria-label="每日 CU 消耗与生图张数趋势图">
      <div className={styles.chartHead}>
        <div className={styles.chartSummary} aria-label="区间消耗与生图概览">
          <span className={styles.chartStat}>
            <small>合计</small>
            <strong>{cuNumber(summary.totalCu)}</strong>
            <small>CU</small>
          </span>
          <span className={styles.chartStatSep} aria-hidden />
          <span className={styles.chartStat}>
            <small>日均</small>
            <strong>{cuNumber(summary.avgCu)}</strong>
          </span>
          <span className={styles.chartStatSep} aria-hidden />
          <span className={styles.chartStat}>
            <small>生图</small>
            <strong>{summary.totalImages}</strong>
            <small>张</small>
          </span>
          {summary.cuPerImage !== null && !isNarrow && (
            <>
              <span className={styles.chartStatSep} aria-hidden />
              <span className={styles.chartStat} title="所选区间平均每张图消耗的 CU">
                <small>均耗</small>
                <strong>{cuNumber(summary.cuPerImage)}</strong>
                <small>CU/张</small>
              </span>
            </>
          )}
        </div>

        <div className={styles.chartHeadActions}>
          {loading && <span className="muted small">更新中…</span>}
          {scale.hasLimit && dailyLimitCu != null && showCu && (
            <>
              {peakLimitPct !== null && !isNarrow && (
                <span className={styles.chartLimitHint} title={`日上限 ${cuNumber(dailyLimitCu)} CU`}>
                  上限 {cuNumber(dailyLimitCu)} CU · 峰值占 {peakLimitPct < 0.1 && peakLimitPct > 0 ? '<0.1' : peakLimitPct.toFixed(1)}%
                </span>
              )}
              <button
                type="button"
                className={styles.chartToggleBtn}
                data-active={scale.showLimitInPlot}
                aria-pressed={scale.showLimitInPlot}
                onClick={() => setLimitOverride(!scale.showLimitInPlot)}
                title={scale.showLimitInPlot ? '隐藏日上限参考线，按实际消耗自适应缩放' : `在图中显示日上限参考线（${cuNumber(dailyLimitCu)} CU）`}
              >
                <span className={styles.chartToggleDash} aria-hidden />
                显示上限线
              </button>
            </>
          )}
        </div>
      </div>

      <div className={styles.chartLegend} role="group" aria-label="切换趋势曲线">
        <button
          type="button"
          className={styles.chartLegendChip}
          data-hidden={!showCu}
          data-focused={focusedMetric === 'cu'}
          aria-pressed={showCu}
          onClick={() => toggleMetric('cu')}
          onMouseEnter={() => { if (showCu) setFocusedMetric('cu'); }}
          onMouseLeave={() => setFocusedMetric(curr => (curr === 'cu' ? null : curr))}
        >
          <span className={styles.chartLegendDot} style={{ background: 'var(--text)' }} aria-hidden />
          <span className={styles.chartLegendLabel}>CU 消耗</span>
          <span className={styles.chartLegendVal}>
            {summary.peakCu > 0 && summary.peakPoint
              ? (isNarrow
                ? `峰 ${cuNumber(summary.peakCu)}`
                : `峰 ${cuNumber(summary.peakCu)}（${shortDayLabel(summary.peakPoint.date)}）`)
              : `${cuNumber(summary.totalCu)} CU`}
          </span>
        </button>

        <button
          type="button"
          className={styles.chartLegendChip}
          data-hidden={!showImages}
          data-focused={focusedMetric === 'images'}
          aria-pressed={showImages}
          onClick={() => toggleMetric('images')}
          onMouseEnter={() => { if (showImages) setFocusedMetric('images'); }}
          onMouseLeave={() => setFocusedMetric(curr => (curr === 'images' ? null : curr))}
        >
          <span className={styles.chartLegendDot} style={{ background: IMAGE_SERIES_COLOR }} aria-hidden />
          <span className={styles.chartLegendLabel}>生图张数</span>
          <span className={styles.chartLegendVal}>
            {summary.peakImages > 0 && summary.peakImagePoint
              ? (isNarrow
                ? `峰 ${summary.peakImages} 张`
                : `峰 ${summary.peakImages} 张（${shortDayLabel(summary.peakImagePoint.date)}）`)
              : `${summary.totalImages} 张`}
          </span>
        </button>
      </div>

      <div ref={stageRef} className={styles.chartStage}>
        <svg
          className={styles.chartSvg}
          width={chartW}
          height={chartH}
          viewBox={`0 0 ${chartW} ${chartH}`}
          role="img"
          aria-label={`每日 CU 消耗与生图张数面积折线图，共 ${points.length} 天`}
          style={{ cursor: activePoint && activePoint.sessions > 0 && onSelectDate ? 'pointer' : 'crosshair' }}
          onPointerEnter={handlePointerEnter}
          onPointerMove={handlePointerMove}
          onPointerLeave={handlePointerLeave}
          onPointerUp={handlePointerUp}
        >
          <defs>
            <linearGradient id={cuGradId} x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stopColor="currentColor" stopOpacity="0.15" />
              <stop offset="72%" stopColor="currentColor" stopOpacity="0.03" />
              <stop offset="100%" stopColor="currentColor" stopOpacity="0" />
            </linearGradient>
            <linearGradient id={imgGradId} x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stopColor={IMAGE_SERIES_COLOR} stopOpacity="0.2" />
              <stop offset="74%" stopColor={IMAGE_SERIES_COLOR} stopOpacity="0.04" />
              <stop offset="100%" stopColor={IMAGE_SERIES_COLOR} stopOpacity="0" />
            </linearGradient>
          </defs>

          {/* Axis unit headers */}
          {showCu && (
            <text x={padL - 8} y={10} textAnchor="end" className={styles.chartAxisUnit}>
              CU
            </text>
          )}
          {showImages && (
            <text
              x={chartW - padR + 8}
              y={10}
              textAnchor="start"
              className={styles.chartAxisUnitRight}
            >
              张
            </text>
          )}

          {/* Shared horizontal grid & aligned dual Y ticks */}
          {scale.ticks.map((tick, idx) => {
            const ratio = scale.yMax > 0 ? tick / scale.yMax : 0;
            const y = baselineY - ratio * plotH;
            const isBase = tick === 0;
            const imgTick = imageScale.ticks[idx];
            return (
              <g key={tick}>
                <line
                  x1={padL}
                  x2={chartW - padR}
                  y1={y}
                  y2={y}
                  className={isBase ? styles.chartBaseLine : styles.chartGridLine}
                />
                {showCu && (
                  <text
                    x={padL - 8}
                    y={y + 3.5}
                    textAnchor="end"
                    className={styles.chartAxisText}
                  >
                    {formatAxisTick(tick)}
                  </text>
                )}
                {showImages && imgTick !== undefined && (
                  <text
                    x={chartW - padR + 8}
                    y={y + 3.5}
                    textAnchor="start"
                    className={styles.chartAxisTextRight}
                  >
                    {imgTick}
                  </text>
                )}
              </g>
            );
          })}

          {/* Optional daily limit reference line */}
          {limitY !== null && dailyLimitCu != null && (
            <g>
              <line
                x1={padL}
                x2={chartW - padR}
                y1={limitY}
                y2={limitY}
                className={styles.chartLimitLine}
              />
              <text
                x={chartW - padR - 4}
                y={Math.max(13, limitY - 5)}
                textAnchor="end"
                className={styles.chartLimitText}
              >
                日上限 {cuNumber(dailyLimitCu)} CU
              </text>
            </g>
          )}

          {/* Secondary series: daily generated images (violet smooth area) */}
          {showImages && points.length >= 2 && (
            <g className={styles.chartSeriesGroup} style={{ opacity: imgDimmed ? 0.18 : 1 }}>
              <path d={imgAreaPath} fill={`url(#${imgGradId})`} className={styles.chartAreaPath} />
              <path
                d={imgLinePath}
                fill="none"
                stroke={IMAGE_SERIES_COLOR}
                strokeWidth={focusedMetric === 'images' ? 2.35 : 1.8}
                strokeLinecap="round"
                strokeLinejoin="round"
                className={styles.chartMultiLinePath}
              />
            </g>
          )}

          {/* Primary series: daily CU spend (ink smooth area) */}
          {showCu && points.length >= 2 && (
            <g className={styles.chartSeriesGroup} style={{ opacity: cuDimmed ? 0.18 : 1 }}>
              <path d={cuAreaPath} fill={`url(#${cuGradId})`} className={styles.chartAreaPath} />
              <path
                d={cuLinePath}
                fill="none"
                className={styles.chartLinePath}
                style={{ strokeWidth: focusedMetric === 'cu' ? 2.35 : undefined }}
              />
            </g>
          )}

          {/* Single-day graceful stems */}
          {points.length === 1 && showImages && imgCoords[0] && points[0].images > 0 && (
            <line
              x1={imgCoords[0].x}
              x2={imgCoords[0].x}
              y1={baselineY}
              y2={imgCoords[0].y}
              stroke={IMAGE_SERIES_COLOR}
              strokeWidth={1.5}
              strokeDasharray="2 3"
              opacity={0.45}
            />
          )}
          {points.length === 1 && showCu && cuCoords[0] && (
            <line
              x1={cuCoords[0].x}
              x2={cuCoords[0].x}
              y1={baselineY}
              y2={cuCoords[0].y}
              className={styles.chartSingleStem}
            />
          )}

          {/* Resting subtle markers on sparse timelines */}
          {showRestingDots && showImages && points.map((point, index) => {
            if (points.length > 1 && point.images <= 0) return null;
            if (activeIdx === index) return null;
            const c = imgCoords[index];
            return (
              <circle
                key={`img-${point.date}`}
                cx={c.x}
                cy={c.y}
                r={points.length === 1 ? 4 : 2.3}
                fill="var(--bg)"
                stroke={IMAGE_SERIES_COLOR}
                strokeWidth={1.5}
                style={{ pointerEvents: 'none', opacity: imgDimmed ? 0.2 : 1 }}
              />
            );
          })}
          {showRestingDots && showCu && points.map((point, index) => {
            if (points.length > 1 && point.actual_cu <= 0) return null;
            if (activeIdx === index) return null;
            const c = cuCoords[index];
            const overLimit = scale.hasLimit && dailyLimitCu != null && point.actual_cu >= dailyLimitCu;
            return (
              <circle
                key={`cu-${point.date}`}
                cx={c.x}
                cy={c.y}
                r={points.length === 1 ? 4 : 2.5}
                className={styles.chartDot}
                data-over={overLimit}
                style={{ opacity: cuDimmed ? 0.2 : 1 }}
              />
            );
          })}

          {/* Hover / pinned vertical crosshair & glowing double-ring nodes */}
          {activeX !== null && activePoint && (
            <g className={styles.chartCrosshairGroup}>
              <line
                x1={activeX}
                x2={activeX}
                y1={padT}
                y2={baselineY}
                className={styles.chartCrosshair}
              />
              {showImages && activeImgCoord && (
                <g style={{ opacity: imgDimmed ? 0.25 : 1 }}>
                  <circle cx={activeImgCoord.x} cy={activeImgCoord.y} r={8} fill={IMAGE_SERIES_COLOR} opacity={0.18} />
                  <circle
                    cx={activeImgCoord.x}
                    cy={activeImgCoord.y}
                    r={3.8}
                    fill={IMAGE_SERIES_COLOR}
                    stroke="var(--bg)"
                    strokeWidth={1.8}
                  />
                </g>
              )}
              {showCu && activeCuCoord && (
                <g style={{ opacity: cuDimmed ? 0.25 : 1 }}>
                  <circle
                    cx={activeCuCoord.x}
                    cy={activeCuCoord.y}
                    r={9}
                    className={styles.chartFocusHalo}
                    data-over={scale.hasLimit && dailyLimitCu != null && activePoint.actual_cu >= dailyLimitCu}
                  />
                  <circle
                    cx={activeCuCoord.x}
                    cy={activeCuCoord.y}
                    r={4}
                    className={styles.chartFocusDot}
                    data-over={scale.hasLimit && dailyLimitCu != null && activePoint.actual_cu >= dailyLimitCu}
                  />
                </g>
              )}
            </g>
          )}

          {/* Crisp X-axis date ticks */}
          {points.map((point, index) => {
            const isFirst = index === 0;
            const isLast = index === points.length - 1;
            const nearLast = !isLast && points.length - 1 - index < labelStep * 0.6;
            const showLabel = isFirst || isLast || (!nearLast && index % labelStep === 0);
            if (!showLabel) return null;
            const c = cuCoords[index];
            const anchor = points.length === 1
              ? 'middle'
              : isFirst ? 'start' : isLast ? 'end' : 'middle';
            return (
              <text
                key={point.date}
                x={c.x}
                y={chartH - 7}
                textAnchor={anchor}
                className={styles.chartAxisText}
                data-active={activeIdx === index}
              >
                {shortDayLabel(point.date)}
              </text>
            );
          })}
        </svg>

        {/* Floating crosshair tooltip */}
        {activePoint && activeX !== null && (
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
              <strong>{activePoint.date}</strong>
              {scale.hasLimit && dailyLimitCu != null && activePoint.actual_cu >= dailyLimitCu && (
                <span className={styles.chartTooltipWarn}>超上限</span>
              )}
            </div>

            <div className={styles.chartMultiTooltipList}>
              {showCu && (
                <div className={styles.chartMultiTooltipRow}>
                  <span className={styles.chartMultiTooltipName}>
                    <span className={styles.chartLegendDot} style={{ background: 'var(--text)' }} aria-hidden />
                    <span>CU 消耗</span>
                  </span>
                  <span className={styles.chartMultiTooltipNum}>
                    <strong>{cuNumber(activePoint.actual_cu)}</strong>
                    <small>{activePoint.sessions} 场</small>
                  </span>
                </div>
              )}
              {showImages && (
                <div className={styles.chartMultiTooltipRow}>
                  <span className={styles.chartMultiTooltipName}>
                    <span className={styles.chartLegendDot} style={{ background: IMAGE_SERIES_COLOR }} aria-hidden />
                    <span>生图张数</span>
                  </span>
                  <span className={styles.chartMultiTooltipNum}>
                    <strong>{activePoint.images} 张</strong>
                    {activePoint.images > 0 && activePoint.actual_cu > 0 && (
                      <small>{cuNumber(activePoint.actual_cu / activePoint.images)}/张</small>
                    )}
                  </span>
                </div>
              )}
            </div>

            {onSelectDate && activePoint.sessions > 0 && (
              touchPinnedIdx !== null ? (
                <button
                  type="button"
                  className={styles.chartTooltipLink}
                  onClick={() => onSelectDate(activePoint.date)}
                >
                  查看当日会话<ArrowUpRight size={12} aria-hidden />
                </button>
              ) : (
                <span className={styles.chartTooltipHint}>点击查看当日会话 ↗</span>
              )
            )}
          </div>
        )}
      </div>

      {clipped && (
        <p className="muted small">趋势图最多展示区间内最近 45 天；可通过上方日期范围缩小查看。</p>
      )}
    </div>
  );
}
