import { memo, useMemo, useState, type CSSProperties, type RefObject } from 'react';
import {
  AlertCircle,
  ArrowUpRight,
  Download,
  Film,
  Grid2x2,
  ImagePlus,
  Loader2,
  Maximize2,
  RotateCcw,
  ScanText,
  Sparkles,
  Trash2,
  Volume2,
} from 'lucide-react';
import { isMossLayoutPrompt } from '../lib/moss-layout';
import type { NativeCreateOutputItem } from '../lib/native-create-api';
import styles from '../gpu.module.css';

function gcd(a: number, b: number): number {
  let x = Math.abs(Math.round(a));
  let y = Math.abs(Math.round(b));
  while (y !== 0) {
    const t = x % y;
    x = y;
    y = t;
  }
  return x || 1;
}

function resolveViewfinderMetrics(
  targetWidth?: number | null,
  targetHeight?: number | null,
  ratioLabel?: string | null,
): {
  visualRatio: number;
  ratioText: string | null;
  sizeText: string | null;
} {
  const w = Number(targetWidth);
  const h = Number(targetHeight);
  const hasDims = Number.isFinite(w) && Number.isFinite(h) && w > 0 && h > 0;
  if (!hasDims) {
    return {
      visualRatio: 4 / 3,
      ratioText: ratioLabel || null,
      sizeText: null,
    };
  }
  const rawRatio = w / h;
  const visualRatio = Math.min(1.95, Math.max(0.52, rawRatio));
  let ratioText = ratioLabel || null;
  if (!ratioText) {
    const g = gcd(w, h);
    const rw = Math.round(w / g);
    const rh = Math.round(h / g);
    if (rw <= 21 && rh <= 21) {
      ratioText = `${rw}:${rh}`;
    }
  }
  return {
    visualRatio,
    ratioText,
    sizeText: `${Math.round(w)} × ${Math.round(h)}`,
  };
}

export type NativeSessionRun = {
  id: string;
  promptId: string;
  workflowTitle: string;
  batchLabel?: string;
  workflowSource: 'comfy' | 'warmup';
  workflowPath: string;
  createdAt: number;
  usedSeed: number | null;
  resolvedValues: Record<string, unknown>;
  state: 'queued' | 'running' | 'completed' | 'failed' | 'offline' | 'unknown';
  queuePosition: number | null;
  error: string | null;
  outputs: NativeCreateOutputItem[];
};

export type NativeOutputEntry = {
  key: string;
  run: NativeSessionRun;
  output: NativeCreateOutputItem;
};

export const NativeCreateResults = memo(function NativeCreateResults({
  runs,
  hasImageField,
  workflowTitle,
  targetWidth,
  targetHeight,
  ratioLabel,
  batchCount,
  mediaKind = 'image',
  runtimeState,
  gpuLabel,
  onOpenNative,
  onOpenNativeGallery,
  onClearRuns,
  onOpenLightbox,
  onReuseRun,
  onEditMossLayout,
  onReverseOutput,
  onUseOutputAsReference,
  containerRef,
}: {
  runs: NativeSessionRun[];
  hasImageField: boolean;
  workflowTitle?: string;
  targetWidth?: number | null;
  targetHeight?: number | null;
  ratioLabel?: string | null;
  batchCount?: number;
  mediaKind?: 'image' | 'video';
  runtimeState?: 'ready' | 'starting' | 'offline';
  gpuLabel?: string | null;
  onOpenNative?: () => void;
  onOpenNativeGallery: () => void;
  onClearRuns: () => void;
  onOpenLightbox: (entry: NativeOutputEntry) => void;
  onReuseRun: (run: NativeSessionRun) => void;
  onEditMossLayout?: (entry: NativeOutputEntry) => void;
  onReverseOutput: (output: NativeCreateOutputItem) => void;
  onUseOutputAsReference?: (output: NativeCreateOutputItem) => void;
  containerRef?: RefObject<HTMLElement | null>;
}) {
  const [selectedKey, setSelectedKey] = useState('');

  const allOutputs = useMemo<NativeOutputEntry[]>(() => {
    const items: NativeOutputEntry[] = [];
    for (const run of runs) {
      for (const output of run.outputs) {
        items.push({
          key: `${run.id}:${output.node_id}:${output.filename}`,
          run,
          output,
        });
      }
    }
    return items;
  }, [runs]);

  const activeEntry = useMemo(
    () => allOutputs.find((o) => o.key === selectedKey) ?? allOutputs[0] ?? null,
    [allOutputs, selectedKey],
  );

  const activeRun = runs.find((r) => r.state === 'running' || r.state === 'queued' || r.state === 'unknown') || null;
  const failedRun = !activeRun ? runs.find((r) => r.state === 'failed') || null : null;
  const completedCount = runs.filter((r) => r.state === 'completed').length;

  const activeTitle = activeRun?.batchLabel
    ? `${activeRun.batchLabel} · ${activeRun.workflowTitle}`
    : activeRun?.workflowTitle || '';

  const statusLine = activeRun
    ? activeRun.state === 'running'
      ? `正在生成 · ${activeTitle}`
      : activeRun.queuePosition
        ? `排队第 ${activeRun.queuePosition} 位 · ${activeTitle}`
        : `已入队等待执行 · ${activeTitle}`
    : failedRun
      ? failedRun.error
        ? ''
        : '执行失败：原生 ComfyUI 报错'
      : runs.length > 0 && activeEntry
        ? `本次会话已完成 ${completedCount}/${runs.length} 个任务 · 自动同步至 Drive 原生作品`
        : '';

  const showTopStatusLine = Boolean(statusLine) && (Boolean(activeEntry) || !activeRun);

  const viewfinder = useMemo(
    () => resolveViewfinderMetrics(targetWidth, targetHeight, ratioLabel),
    [targetWidth, targetHeight, ratioLabel],
  );

  const emptyState: 'active' | 'error' | 'idle' = activeRun
    ? 'active'
    : failedRun
      ? 'error'
      : 'idle';

  const emptyTitle = activeRun
    ? activeRun.state === 'running'
      ? mediaKind === 'video'
        ? '正在生成视频'
        : '正在生成'
      : activeRun.queuePosition
        ? `排队第 ${activeRun.queuePosition} 位`
        : '已入队等待'
    : failedRun
      ? '生成未完成'
      : '等待生成';

  const emptySubtitle = activeRun
    ? activeRun.workflowTitle || '完成后实时展示'
    : failedRun
      ? '可调整参数后重试'
      : '完成后实时预览';

  const cornerRatioBadge = viewfinder.ratioText
    ? mediaKind === 'video'
      ? `视频 · ${viewfinder.ratioText}`
      : viewfinder.ratioText
    : mediaKind === 'video'
      ? '视频画幅'
      : null;

  const effectiveBatch = typeof batchCount === 'number' && batchCount > 0 ? batchCount : null;
  const metaParts: string[] = [];
  if (activeRun?.workflowTitle && emptyState !== 'active') {
    metaParts.push(activeRun.workflowTitle);
  } else if (workflowTitle && emptyState !== 'active') {
    metaParts.push(workflowTitle);
  }
  if (effectiveBatch && effectiveBatch > 1) {
    metaParts.push(`${effectiveBatch} 张`);
  } else if (mediaKind === 'video') {
    metaParts.push('视频输出');
  } else if (effectiveBatch === 1) {
    metaParts.push('1 张');
  }
  if (allOutputs.length === 0 && runs.length > 0 && !activeRun && !failedRun) {
    metaParts.push(`最近 ${runs.length} 次提交暂无可预览输出`);
  } else {
    metaParts.push('自动同步 Drive');
  }

  return (
    <section
      ref={containerRef}
      className={`${styles.card} ${styles.createResults}`}
      style={{ scrollMarginTop: 72 }}
      aria-label="结果预览"
    >
      <div className={styles.cardHead}>
        <h2>结果预览</h2>
        <div className="actions" style={{ gap: 8 }}>
          {runs.length > 0 && (
            <button type="button" className="button ghost small" onClick={onClearRuns}>
              <Trash2 size={13} aria-hidden />清空
            </button>
          )}
          <button type="button" className={styles.linkButton} onClick={onOpenNativeGallery}>
            原生作品库<ArrowUpRight size={15} aria-hidden />
          </button>
        </div>
      </div>

      {failedRun?.error && (
        <p className="status error" role="alert" style={{ margin: 0 }}>
          {failedRun.error}
        </p>
      )}

      {showTopStatusLine && (
        <div className={styles.resultStatus} role="status">
          <span style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}>
            {activeRun && <Loader2 size={13} className={styles.spin} aria-hidden />}
            {statusLine}
          </span>
          <div style={{ display: 'inline-flex', alignItems: 'center', gap: 6, flexWrap: 'wrap' }}>
            {activeEntry?.run.batchLabel && (
              <span className="pill solid">{activeEntry.run.batchLabel}</span>
            )}
            {activeEntry?.run.usedSeed != null && (
              <span className="pill">Seed {activeEntry.run.usedSeed}</span>
            )}
          </div>
        </div>
      )}

      <div className={styles.resultCanvas}>
        {activeEntry ? (
          activeEntry.output.media_kind === 'video' ? (
            <video
              key={activeEntry.key}
              src={activeEntry.output.view_url}
              controls
              playsInline
              preload="metadata"
              aria-label={activeEntry.output.filename}
            />
          ) : activeEntry.output.media_kind === 'audio' ? (
            <audio
              key={activeEntry.key}
              src={activeEntry.output.view_url}
              controls
              preload="metadata"
              style={{ width: '100%', maxWidth: 420 }}
              aria-label={activeEntry.output.filename}
            />
          ) : (
            <button
              type="button"
              onClick={() => onOpenLightbox(activeEntry)}
              aria-label={`放大查看 ${activeEntry.output.filename}`}
            >
              <img
                src={activeEntry.output.view_url}
                decoding="async"
                alt={activeEntry.output.filename}
              />
            </button>
          )
        ) : (
          <div
            className={styles.resultEmptyStage}
            data-state={emptyState}
            role={activeRun ? 'status' : undefined}
          >
            <div className={styles.resultViewfinderSlot}>
              <div
                className={styles.resultViewfinder}
                style={{ '--vf-ratio': String(viewfinder.visualRatio) } as CSSProperties}
              >
                <span className={`${styles.vfCorner} ${styles.vfCornerTL}`} aria-hidden />
                <span className={`${styles.vfCorner} ${styles.vfCornerTR}`} aria-hidden />
                <span className={`${styles.vfCorner} ${styles.vfCornerBL}`} aria-hidden />
                <span className={`${styles.vfCorner} ${styles.vfCornerBR}`} aria-hidden />

                {cornerRatioBadge && (
                  <span className={`${styles.vfTag} ${styles.vfTagTop}`}>{cornerRatioBadge}</span>
                )}
                {viewfinder.sizeText && (
                  <span className={`${styles.vfTag} ${styles.vfTagBottom}`}>{viewfinder.sizeText}</span>
                )}

                <div className={styles.vfCenter}>
                  <span className={styles.vfIcon} aria-hidden>
                    {activeRun ? (
                      <Loader2 size={18} strokeWidth={1.7} className={styles.spin} />
                    ) : failedRun ? (
                      <AlertCircle size={18} strokeWidth={1.6} />
                    ) : mediaKind === 'video' ? (
                      <Film size={18} strokeWidth={1.5} />
                    ) : (
                      <Sparkles size={18} strokeWidth={1.5} />
                    )}
                  </span>
                  <strong className={styles.vfTitle}>{emptyTitle}</strong>
                  <span className={styles.vfSub}>{emptySubtitle}</span>
                </div>
              </div>
            </div>

            <div className={styles.resultEmptyMeta}>
              <span className={styles.resultEmptyMetaText}>
                {metaParts.join(' · ')}
              </span>
              {!activeRun && runtimeState === 'ready' && (
                <span className={styles.resultRuntimePill} data-tone="ready">
                  <i aria-hidden />
                  {gpuLabel ? `${gpuLabel} 就绪` : '原生就绪'}
                </span>
              )}
              {!activeRun && runtimeState === 'starting' && onOpenNative && (
                <button
                  type="button"
                  className={styles.resultRuntimeAction}
                  onClick={onOpenNative}
                >
                  <Loader2 size={11} className={styles.spin} aria-hidden />
                  原生启动中
                </button>
              )}
              {!activeRun && runtimeState === 'offline' && onOpenNative && (
                <button
                  type="button"
                  className={styles.resultRuntimeAction}
                  onClick={onOpenNative}
                >
                  原生未启动 · 去启动
                  <ArrowUpRight size={12} aria-hidden />
                </button>
              )}
            </div>
          </div>
        )}
      </div>

      {activeEntry && (
        <>
          <div className={styles.resultStatus}>
            <span style={{ overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
              {activeEntry.output.filename}
            </span>
            <button
              type="button"
              className={styles.linkButton}
              onClick={() => onOpenLightbox(activeEntry)}
            >
              <Maximize2 size={14} aria-hidden />查看大图
            </button>
          </div>
          <div className={styles.viewerActions}>
            {activeEntry.output.media_kind === 'image'
              && onEditMossLayout
              && isMossLayoutPrompt(activeEntry.run.resolvedValues?.positive_prompt) && (
              <button
                type="button"
                className="button small"
                title="回填本次坐标提示词并以此图为对照原图打开坐标编排器"
                onClick={() => onEditMossLayout(activeEntry)}
              >
                <Grid2x2 size={14} strokeWidth={1.6} aria-hidden />对照调坐标
              </button>
            )}
            <button
              type="button"
              className="button secondary small"
              title="将本次生成的提示词、种子与参数回填到左侧表单"
              onClick={() => onReuseRun(activeEntry.run)}
            >
              <RotateCcw size={14} strokeWidth={1.6} aria-hidden />复用参数
            </button>
            {activeEntry.output.media_kind === 'image' && hasImageField && onUseOutputAsReference && (
              <button
                type="button"
                className="button secondary small"
                title="将此结果图填入参考图槽位继续图生图"
                onClick={() => onUseOutputAsReference(activeEntry.output)}
              >
                <ImagePlus size={14} strokeWidth={1.6} aria-hidden />用作参考图
              </button>
            )}
            {activeEntry.output.media_kind === 'image' && (
              <button
                type="button"
                className="button secondary small"
                onClick={() => onReverseOutput(activeEntry.output)}
              >
                <ScanText size={14} strokeWidth={1.6} aria-hidden />反推提示词
              </button>
            )}
            <a
              className="button secondary small"
              href={`${activeEntry.output.view_url}&download=true`}
              download={activeEntry.output.filename}
            >
              <Download size={14} strokeWidth={1.6} aria-hidden />下载
            </a>
          </div>
        </>
      )}

      {allOutputs.length > 1 && (
        <div className={styles.resultStrip} aria-label="本次出图缩略图">
          {allOutputs.map((entry, idx) => (
            <button
              key={entry.key}
              type="button"
              aria-pressed={activeEntry?.key === entry.key}
              aria-label={`结果 ${idx + 1} · ${entry.output.filename}`}
              onClick={() => setSelectedKey(entry.key)}
            >
              {entry.output.media_kind === 'video' ? (
                <Film size={18} aria-hidden />
              ) : entry.output.media_kind === 'audio' ? (
                <Volume2 size={18} aria-hidden />
              ) : (
                <img src={entry.output.view_url} alt="" loading="lazy" decoding="async" />
              )}
            </button>
          ))}
        </div>
      )}
    </section>
  );
});
