import { memo, useMemo, useState } from 'react';
import {
  ArrowUpRight,
  Download,
  Film,
  Grid2x2,
  Image as ImageIcon,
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

export type NativeSessionRun = {
  id: string;
  promptId: string;
  workflowTitle: string;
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
  onOpenNativeGallery,
  onClearRuns,
  onOpenLightbox,
  onReuseRun,
  onEditMossLayout,
  onReverseOutput,
  onUseOutputAsReference,
}: {
  runs: NativeSessionRun[];
  hasImageField: boolean;
  onOpenNativeGallery: () => void;
  onClearRuns: () => void;
  onOpenLightbox: (entry: NativeOutputEntry) => void;
  onReuseRun: (run: NativeSessionRun) => void;
  onEditMossLayout?: (entry: NativeOutputEntry) => void;
  onReverseOutput: (output: NativeCreateOutputItem) => void;
  onUseOutputAsReference?: (output: NativeCreateOutputItem) => void;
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

  const statusLine = activeRun
    ? activeRun.state === 'running'
      ? `正在生成 · ${activeRun.workflowTitle}`
      : activeRun.queuePosition
        ? `排队第 ${activeRun.queuePosition} 位 · ${activeRun.workflowTitle}`
        : `已入队等待执行 · ${activeRun.workflowTitle}`
    : failedRun
      ? `执行失败：${failedRun.error || '原生 ComfyUI 报错'}`
      : runs.length > 0
        ? `本次会话已完成 ${completedCount}/${runs.length} 个任务 · 自动同步至 Drive 原生作品`
        : '';

  return (
    <section className={`${styles.card} ${styles.createResults}`} aria-label="结果预览">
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

      {statusLine && (
        <div className={styles.resultStatus} role="status">
          <span style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}>
            {activeRun && <Loader2 size={13} className={styles.spin} aria-hidden />}
            {statusLine}
          </span>
          {activeEntry?.run.usedSeed != null && (
            <span className="pill">Seed {activeEntry.run.usedSeed}</span>
          )}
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
          <div className={styles.resultEmpty}>
            {activeRun ? (
              <Loader2 size={28} strokeWidth={1.5} className={styles.spin} aria-hidden />
            ) : (
              <Sparkles size={26} strokeWidth={1.4} aria-hidden />
            )}
            <span>
              {activeRun
                ? '原生 ComfyUI 正在出图，完成后实时展示'
                : '生成后在这里实时预览（输出自动同步 Google Drive）'}
            </span>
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

      {allOutputs.length === 0 && runs.length > 0 && !activeRun && (
        <div className="muted small" style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
          <ImageIcon size={14} aria-hidden />
          <span>最近 {runs.length} 次提交暂无可预览图片输出</span>
        </div>
      )}
    </section>
  );
});
