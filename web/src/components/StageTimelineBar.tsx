import { useEffect, useMemo, useState } from 'react';
import { AlertCircle, ChevronDown, Loader2 } from 'lucide-react';
import { formatDuration } from '../lib/job-history';
import { computeTimelineSegments, type StageTimelineItem } from '../lib/stage-timeline';
import styles from '../gpu.module.css';

export function formatStageDuration(seg: Pick<StageTimelineItem, 'seconds' | 'status'>): string {
  if (seg.seconds !== null && Number.isFinite(seg.seconds)) {
    return formatDuration(seg.seconds);
  }
  if (seg.status === 'in_progress') return '进行中';
  if (seg.status === 'failed') return '失败';
  return '未记录';
}

export function StageTimelineBar({
  title,
  items,
  ariaLabel = '阶段耗时统计',
  fallbackTotalSeconds,
  activeDetail,
  activeProgress,
  defaultDetailsCollapsed = false,
}: {
  title: string;
  items: StageTimelineItem[];
  ariaLabel?: string;
  fallbackTotalSeconds?: number | null;
  activeDetail?: string | null;
  activeProgress?: number | null;
  defaultDetailsCollapsed?: boolean;
}) {
  const [hoveredKey, setHoveredKey] = useState<string | null>(null);
  const [detailsExpanded, setDetailsExpanded] = useState(!defaultDetailsCollapsed);
  const { segments, totalSeconds, hasInProgress, hasMeasuredDuration } = useMemo(
    () => computeTimelineSegments(items),
    [items],
  );

  useEffect(() => {
    setDetailsExpanded(!defaultDetailsCollapsed);
  }, [defaultDetailsCollapsed]);

  const slowestSegment = useMemo(() => {
    let best: (typeof segments)[number] | null = null;
    for (const seg of segments) {
      if (seg.seconds === null || !Number.isFinite(seg.seconds) || seg.seconds <= 0) continue;
      if (!best || (best.seconds ?? 0) < seg.seconds) best = seg;
    }
    return best;
  }, [segments]);

  if (!segments.length) return null;

  const activeSegment = hoveredKey ? segments.find((seg) => seg.key === hoveredKey) ?? null : null;
  const formatShare = (seg: { seconds: number | null; displaySeconds: number; percent: number }) => {
    if (!hasMeasuredDuration || totalSeconds <= 0 || seg.seconds === null) return '';
    const rounded = Math.round(seg.percent);
    if (rounded === 0 && seg.displaySeconds > 0) return '<1%';
    return `${rounded}%`;
  };

  const validFallback = typeof fallbackTotalSeconds === 'number'
    && Number.isFinite(fallbackTotalSeconds)
    && fallbackTotalSeconds >= 0
    ? fallbackTotalSeconds
    : null;

  let totalPrefix = '';
  let totalValue = '';
  if (hasInProgress) {
    totalPrefix = '已耗时 ';
    totalValue = hasMeasuredDuration ? formatDuration(totalSeconds) : '统计中';
  } else if (hasMeasuredDuration) {
    totalPrefix = '总耗时 ';
    totalValue = formatDuration(totalSeconds);
  } else if (validFallback !== null) {
    totalPrefix = '约 ';
    totalValue = formatDuration(validFallback);
  } else {
    totalPrefix = '';
    totalValue = '暂无计时';
  }

  const normalizedProgress = typeof activeProgress === 'number' && Number.isFinite(activeProgress)
    ? Math.max(0, Math.min(100, activeProgress))
    : null;

  return (
    <div className={styles.stageTimeline} role="group" aria-label={ariaLabel}>
      <div className={styles.stageTimelineHead}>
        <span className={styles.stageTimelineTitle}>{title}</span>
        <span className={styles.stageTimelineTotal}>
          {totalPrefix}
          <strong>{totalValue}</strong>
        </span>
      </div>

      <div
        className={styles.stageBarTrack}
        role="img"
        aria-label={`${title}，共 ${segments.length} 个阶段，${totalPrefix}${totalValue}`}
      >
        {segments.map((seg) => {
          const isHighlighted = hoveredKey === seg.key;
          const isDimmed = hoveredKey !== null && !isHighlighted;
          const shareLabel = formatShare(seg);
          const durationText = formatStageDuration(seg);
          const tooltip = shareLabel ? `${seg.label} · ${durationText}（${shareLabel}）` : `${seg.label} · ${durationText}`;
          return (
            <button
              key={seg.key}
              type="button"
              className={styles.stageBarSegment}
              data-status={seg.status}
              data-highlighted={isHighlighted ? 'true' : undefined}
              data-dimmed={isDimmed ? 'true' : undefined}
              style={{
                flexGrow: Math.max(seg.percent, 0.5),
                backgroundColor: seg.color,
              }}
              title={tooltip}
              aria-label={tooltip}
              onMouseEnter={() => setHoveredKey(seg.key)}
              onMouseLeave={() => setHoveredKey((cur) => (cur === seg.key ? null : cur))}
              onFocus={() => setHoveredKey(seg.key)}
              onBlur={() => setHoveredKey((cur) => (cur === seg.key ? null : cur))}
              onClick={() => setHoveredKey((cur) => (cur === seg.key ? null : seg.key))}
            />
          );
        })}
      </div>

      {hasInProgress && (activeDetail || normalizedProgress !== null) && (
        <div className={styles.stageSubProgress}>
          {activeDetail && (
            <div className={styles.stageSubProgressText}>
              <span>{activeDetail}</span>
              {normalizedProgress !== null && <strong>{normalizedProgress.toFixed(0)}%</strong>}
            </div>
          )}
          {normalizedProgress !== null && (
            <div className={styles.progress} data-indeterminate="false">
              <span style={{ width: `${normalizedProgress}%` }} />
            </div>
          )}
        </div>
      )}

      <div className={styles.stageLegendRow}>
        <span className={styles.stageLegendHint}>
          {activeSegment
            ? `${activeSegment.label} · ${formatStageDuration(activeSegment)}${formatShare(activeSegment) ? ` (${formatShare(activeSegment)})` : ''}`
            : '颜色越红代表该阶段耗时越久'}
        </span>
        <span className={styles.stageHeatScale} aria-hidden="true">
          <span>快</span>
          <i className={styles.stageHeatGradient} />
          <span>慢</span>
        </span>
      </div>

      {defaultDetailsCollapsed && (
        <button
          type="button"
          className={styles.stageDetailsToggle}
          aria-expanded={detailsExpanded}
          onClick={() => setDetailsExpanded((open) => !open)}
        >
          <span className={styles.stageDetailsToggleMain}>
            <span>{detailsExpanded ? `收起阶段明细（${segments.length} 个阶段）` : `展开阶段明细（${segments.length} 个阶段）`}</span>
            {!detailsExpanded && slowestSegment && (
              <span className={styles.stageDetailsSlowest}>
                最慢：{slowestSegment.label} {formatStageDuration(slowestSegment)}
              </span>
            )}
          </span>
          <ChevronDown
            size={14}
            strokeWidth={1.8}
            aria-hidden="true"
            className={detailsExpanded ? styles.stageDetailsChevOpen : styles.stageDetailsChev}
          />
        </button>
      )}

      {(!defaultDetailsCollapsed || detailsExpanded) && (
        <ul className={styles.stageList} aria-label={`${title}明细`}>
          {segments.map((seg) => {
            const isHighlighted = hoveredKey === seg.key;
            const isDimmed = hoveredKey !== null && !isHighlighted;
            const durationText = formatStageDuration(seg);
            const shareText = formatShare(seg);
            return (
              <li
                key={seg.key}
                className={styles.stageListItem}
                data-status={seg.status}
                data-highlighted={isHighlighted ? 'true' : undefined}
                data-dimmed={isDimmed ? 'true' : undefined}
                onMouseEnter={() => setHoveredKey(seg.key)}
                onMouseLeave={() => setHoveredKey((cur) => (cur === seg.key ? null : cur))}
              >
                <span className={styles.stageItemMain}>
                  <span className={styles.stageMarker} style={{ color: seg.color }} aria-hidden="true">
                    {seg.status === 'in_progress' ? (
                      <Loader2 size={13} className={styles.spin} />
                    ) : seg.status === 'failed' ? (
                      <AlertCircle size={13} />
                    ) : (
                      '●'
                    )}
                  </span>
                  <span className={styles.stageItemLabel}>{seg.label}</span>
                </span>
                <span className={styles.stageItemMeta}>
                  <span className={styles.stageItemDuration}>{durationText}</span>
                  {shareText && <span className={styles.stageItemShare}>{shareText}</span>}
                </span>
              </li>
            );
          })}
        </ul>
      )}
    </div>
  );
}
