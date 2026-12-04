import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react';
import { createPortal } from 'react-dom';
import { ChevronDown, Cpu, X } from 'lucide-react';
import type { GpuAccount, GpuInstance } from './AccountDirectory';
import type { GpuJob, GpuSettings, GpuUsage, GpuWorkflow, RecoveryPlan } from '../lib/gpu-api';
import {
  buildGpuStatusSummary,
  type GpuStatusActionTarget,
  type GpuStatusTrack,
} from '../lib/gpu-status-summary';
import { useBodyScrollLock } from '../lib/modal-scroll-lock';
import styles from './GpuStatusPopover.module.css';

export interface GpuStatusPopoverProps {
  open: boolean;
  desktop: boolean;
  settings: GpuSettings | null;
  instances: GpuInstance[];
  jobs: GpuJob[];
  usage: GpuUsage | null;
  workflows: GpuWorkflow[];
  recoveryPlans?: RecoveryPlan[];
  accounts?: GpuAccount[];
  onOpenAccounts?: () => void;
  onToggle: () => void;
  onClose: () => void;
  onAction: (action: GpuStatusActionTarget) => void;
}

function summarizeTrackComposition(tracks: GpuStatusTrack[]): string {
  let gpuActive = 0;
  let cpuActive = 0;
  let pendingRetry = 0;
  for (const track of tracks) {
    if (track.kind === 'instance') {
      if (track.resourceType === 'cpu') cpuActive += 1;
      else gpuActive += 1;
    } else {
      pendingRetry += 1;
    }
  }
  const parts: string[] = [];
  if (gpuActive > 0) parts.push(`${gpuActive} GPU`);
  if (cpuActive > 0) parts.push(`${cpuActive} CPU`);
  if (pendingRetry > 0) parts.push(`${pendingRetry} 排队/恢复`);
  return parts.join(' · ') || `${tracks.length} 项活动`;
}

export function GpuStatusPopover({
  open,
  desktop,
  settings,
  instances,
  jobs,
  usage,
  workflows,
  recoveryPlans = [],
  accounts = [],
  onOpenAccounts,
  onToggle,
  onClose,
  onAction,
}: GpuStatusPopoverProps) {
  const triggerRef = useRef<HTMLButtonElement>(null);
  const popoverRef = useRef<HTMLElement>(null);
  const [nowSec, setNowSec] = useState(() => Math.floor(Date.now() / 1000));
  const [anchorPos, setAnchorPos] = useState<{ top: number; right: number }>({ top: 64, right: 24 });
  // undefined = auto-expand highest priority track; null = user collapsed all; string = user-selected track id
  const [expandedTrackId, setExpandedTrackId] = useState<string | null | undefined>(undefined);

  const summary = useMemo(
    () => buildGpuStatusSummary({ settings, instances, jobs, usage, workflows, recoveryPlans, nowSec }),
    [settings, instances, jobs, usage, workflows, recoveryPlans, nowSec],
  );

  const isMultiTrack = summary.tracks.length >= 2;
  const activeExpandedId = useMemo(() => {
    if (!isMultiTrack) return null;
    if (expandedTrackId === null) return null;
    if (expandedTrackId && summary.tracks.some((t) => t.id === expandedTrackId)) {
      return expandedTrackId;
    }
    return summary.tracks[0]?.id ?? null;
  }, [isMultiTrack, expandedTrackId, summary.tracks]);

  useEffect(() => {
    if (open) {
      setExpandedTrackId(undefined);
    }
  }, [open]);

  useBodyScrollLock(open && !desktop);

  const syncAnchorPosition = useCallback(() => {
    const el = triggerRef.current;
    if (!el || typeof window === 'undefined') return;
    const rect = el.getBoundingClientRect();
    setAnchorPos({
      top: Math.round(rect.bottom + 8),
      right: Math.max(12, Math.round(window.innerWidth - rect.right)),
    });
  }, []);

  useLayoutEffect(() => {
    if (!open || !desktop) return;
    syncAnchorPosition();
    window.addEventListener('resize', syncAnchorPosition);
    window.addEventListener('scroll', syncAnchorPosition, true);
    return () => {
      window.removeEventListener('resize', syncAnchorPosition);
      window.removeEventListener('scroll', syncAnchorPosition, true);
    };
  }, [open, desktop, syncAnchorPosition, summary.pillLabel]);

  // Tick local countdowns every second while open, or every 15s while closed so retention minutes stay current.
  useEffect(() => {
    if (!summary.needsCountdownTick) return;
    setNowSec(Math.floor(Date.now() / 1000));
    const intervalMs = open ? 1000 : 15000;
    const timer = window.setInterval(() => {
      setNowSec(Math.floor(Date.now() / 1000));
    }, intervalMs);
    return () => window.clearInterval(timer);
  }, [open, summary.needsCountdownTick]);

  // Close desktop popover on outside pointer interaction.
  useEffect(() => {
    if (!open || !desktop) return;
    function onPointerDown(event: PointerEvent) {
      const target = event.target as Node | null;
      if (!target) return;
      if (triggerRef.current?.contains(target)) return;
      if (popoverRef.current?.contains(target)) return;
      onClose();
    }
    document.addEventListener('pointerdown', onPointerDown);
    return () => document.removeEventListener('pointerdown', onPointerDown);
  }, [open, desktop, onClose]);

  function handleAction(action: GpuStatusActionTarget) {
    onClose();
    onAction(action);
  }

  function toggleTrack(trackId: string) {
    setExpandedTrackId((curr) => {
      const resolved = curr === undefined ? (summary.tracks[0]?.id ?? null) : curr;
      return resolved === trackId ? null : trackId;
    });
  }

  const affected = accounts.filter(account => !account.archived).flatMap(account =>
    (['colab', 'drive'] as const).flatMap(purpose => {
      const auth = account.authorization?.[purpose];
      if (!auth?.auth_state || !['reauth_required', 'client_misconfigured'].includes(auth.auth_state)) return [];
      if (purpose === 'drive' && account.authorization?.drive?.delegated_to) return [];
      return [{ label: `${account.alias} · ${purpose === 'colab' ? 'Colab' : 'Drive'}`, key: `${account.account_id}:${purpose}` }];
    })
  );
  const hasAuthAlert = affected.length > 0;

  const panelContent = (
    <div className={styles.panelBody}>
      <div className={styles.panelHead}>
        <div className={styles.panelTitle}>
          <span
            className={styles.dot}
            data-tone={summary.tone}
            data-pulsing={summary.pulsing || undefined}
            aria-hidden
          />
          <span>{summary.panelTitle}</span>
          {isMultiTrack && (
            <span className={styles.countBadge}>{summary.tracks.length} 项活动</span>
          )}
        </div>
        <button
          type="button"
          className={styles.closeBtn}
          aria-label="关闭实时状态"
          onClick={onClose}
        >
          <X size={16} strokeWidth={1.7} aria-hidden />
        </button>
      </div>

      {hasAuthAlert && <div className={styles.banner} data-tone="warning" role="status">
        <strong>Google 授权需要处理</strong>
        <ul>{affected.map(item => <li key={item.key}>{item.label}</li>)}</ul>
        {onOpenAccounts && <button type="button" className="button secondary" onClick={() => { onClose(); onOpenAccounts(); }}>查看账号</button>}
      </div>}

      {isMultiTrack ? (
        <>
          <div className={styles.globalStrip} role="status" aria-live="polite">
            <span className={styles.globalComposition}>{summarizeTrackComposition(summary.tracks)}</span>
            {summary.globalRows.map((row) => (
              <span
                key={row.key}
                className={styles.globalMetric}
                data-tone={row.tone || 'default'}
                title={row.title || `${row.label}：${row.value}`}
              >
                {row.value}
              </span>
            ))}
          </div>

          <div className={styles.trackList} role="list" aria-label="并发实例与任务状态">
            {summary.tracks.map((track) => {
              const isExpanded = activeExpandedId === track.id;
              return (
                <article
                  key={track.id}
                  role="listitem"
                  className={styles.trackCard}
                  data-tone={track.tone}
                  data-resource={track.resourceType}
                  data-expanded={isExpanded || undefined}
                >
                  <button
                    type="button"
                    className={styles.trackHeader}
                    aria-expanded={isExpanded}
                    onClick={() => toggleTrack(track.id)}
                  >
                    <div className={styles.trackHeaderTop}>
                      <div className={styles.trackIdentity}>
                        <span
                          className={styles.dot}
                          data-tone={track.tone}
                          data-pulsing={track.pulsing || undefined}
                          aria-hidden
                        />
                        <strong className={styles.trackDomain}>{track.domainLabel}</strong>
                        <span
                          className={styles.specChip}
                          data-resource={track.resourceType}
                        >
                          {track.specShort}
                        </span>
                        {track.account && (
                          <span className={styles.trackAccount} title={track.account}>
                            {track.account}
                          </span>
                        )}
                      </div>
                      <div className={styles.trackMeta}>
                        {track.countdownLabel && (
                          <span
                            className={styles.trackCountdown}
                            data-tone={track.countdownTone || 'default'}
                          >
                            {track.countdownLabel}
                          </span>
                        )}
                        <ChevronDown
                          size={14}
                          strokeWidth={1.75}
                          className={styles.trackChevron}
                          aria-hidden
                        />
                      </div>
                    </div>

                    <div className={styles.trackHeaderSub}>
                      <span className={styles.trackStatus} data-tone={track.tone}>
                        {track.statusText}
                      </span>
                      <span className={styles.trackSep} aria-hidden>·</span>
                      <span className={styles.trackHeadline} title={track.headline}>
                        {track.headline}
                      </span>
                    </div>

                    {track.progress.active && (
                      <div
                        className={styles.trackProgress}
                        data-indeterminate={track.progress.indeterminate || undefined}
                        aria-hidden="true"
                      >
                        <span
                          className={styles.progressFill}
                          data-tone={track.tone}
                          style={
                            track.progress.indeterminate
                              ? undefined
                              : { width: `${Math.max(0, Math.min(100, track.progress.percent ?? 0))}%` }
                          }
                        />
                      </div>
                    )}
                  </button>

                  {isExpanded && (
                    <div className={styles.trackDetail}>
                      <div className={styles.trackDetailBanner} data-tone={track.tone}>
                        <span className={styles.bannerText}>{track.detailBanner}</span>
                        {track.detailSub && <span className={styles.bannerSub}>{track.detailSub}</span>}
                      </div>

                      {track.rows.length > 0 && (
                        <dl className={styles.trackKvList}>
                          {track.rows.map((row) => (
                            <div key={row.key} className={styles.kvRow}>
                              <dt>{row.label}</dt>
                              <dd data-tone={row.tone || 'default'} title={row.title || row.value}>
                                {row.value}
                              </dd>
                            </div>
                          ))}
                        </dl>
                      )}

                      <div className={styles.trackActionRow}>
                        <button
                          type="button"
                          className="button"
                          onClick={() => handleAction(track.primaryAction)}
                        >
                          {track.primaryAction.label}
                        </button>
                        {track.secondaryAction && (
                          <button
                            type="button"
                            className="button secondary"
                            onClick={() => handleAction(track.secondaryAction!)}
                          >
                            {track.secondaryAction.label}
                          </button>
                        )}
                      </div>
                    </div>
                  )}
                </article>
              );
            })}
          </div>

          <div className={styles.actionRow}>
            <button
              type="button"
              className="button secondary"
              onClick={() => handleAction({ kind: 'compute', label: '算力中心' })}
            >
              算力中心
            </button>
            <button
              type="button"
              className="button secondary"
              onClick={() => handleAction({ kind: 'jobs', label: '查看任务队列' })}
            >
              查看任务队列
            </button>
          </div>
        </>
      ) : (
        <>
          <div className={styles.banner} data-tone={summary.tone} role="status" aria-live="polite">
            <span className={styles.bannerText}>{summary.bannerText}</span>
            {summary.bannerSub && <span className={styles.bannerSub}>{summary.bannerSub}</span>}
          </div>

          <div
            className={styles.progressTrack}
            data-indeterminate={summary.progress.indeterminate || undefined}
            aria-hidden="true"
          >
            {summary.progress.active && (
              <span
                className={styles.progressFill}
                data-tone={summary.tone}
                style={
                  summary.progress.indeterminate
                    ? undefined
                    : { width: `${Math.max(0, Math.min(100, summary.progress.percent ?? 0))}%` }
                }
              />
            )}
          </div>

          <dl className={styles.kvList}>
            {summary.rows.map((row) => (
              <div key={row.key} className={styles.kvRow}>
                <dt>{row.label}</dt>
                <dd data-tone={row.tone || 'default'} title={row.title || row.value}>
                  {row.value}
                </dd>
              </div>
            ))}
          </dl>

          <div className={styles.actionRow}>
            <button
              type="button"
              className="button"
              onClick={() => handleAction(summary.primaryAction)}
            >
              {summary.primaryAction.label}
            </button>
            <button
              type="button"
              className="button secondary"
              onClick={() => handleAction(summary.secondaryAction)}
            >
              {summary.secondaryAction.label}
            </button>
          </div>
        </>
      )}

      <p className={styles.footerNote}>{summary.footerNote}</p>
    </div>
  );

  const portalRoot = typeof document !== 'undefined' ? document.body : null;

  return (
    <div className={styles.wrapper}>
      <button
        ref={triggerRef}
        type="button"
        className={styles.trigger}
        data-tone={summary.tone}
        data-phase={summary.phase}
        aria-haspopup="dialog"
        aria-expanded={open}
        aria-controls={open ? 'gpu-status-popover' : undefined}
        aria-label={`GPU 实时状态：${summary.pillLabel}${hasAuthAlert ? "，Google 授权告警" : ""}`}
        title={summary.pillTitle}
        onClick={onToggle}
      >
        <span
          className={`${styles.dot} ${styles.triggerInlineDot}`}
          data-tone={hasAuthAlert ? "warning" : summary.tone}
          data-pulsing={summary.pulsing || undefined}
          aria-hidden
        />
        <Cpu size={15} strokeWidth={1.65} className={styles.triggerIcon} aria-hidden />
        <span className={styles.triggerText}>{summary.pillLabel}</span>
        <ChevronDown size={13} strokeWidth={1.7} className={styles.triggerChevron} aria-hidden />
        <span
          className={`${styles.dot} ${styles.mobileCornerDot}`}
          data-tone={hasAuthAlert ? "warning" : summary.tone}
          data-pulsing={summary.pulsing || undefined}
          aria-hidden
        />
      </button>

      {open && desktop && portalRoot && createPortal(
        <section
          ref={popoverRef}
          id="gpu-status-popover"
          className={styles.popover}
          style={{ top: anchorPos.top, right: anchorPos.right }}
          role="dialog"
          aria-modal="false"
          aria-label="算力与任务实时状态"
        >
          {panelContent}
        </section>,
        portalRoot,
      )}

      {open && !desktop && portalRoot && createPortal(
        <div
          className={styles.sheetBackdrop}
          role="presentation"
          onClick={onClose}
        >
          <section
            ref={popoverRef}
            id="gpu-status-popover"
            className={styles.sheet}
            role="dialog"
            aria-modal="true"
            aria-label="算力与任务实时状态"
            onClick={(event) => event.stopPropagation()}
          >
            {panelContent}
          </section>
        </div>,
        portalRoot,
      )}
    </div>
  );
}
