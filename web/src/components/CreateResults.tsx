import { memo, useState } from 'react';
import { ArrowUpRight, Download, Film, Image as ImageIcon, Maximize2, Sparkles, Star, Trash2 } from 'lucide-react';
import { assetUrl, type GalleryAsset, type GpuJob } from '../lib/gpu-api';
import { formatAllocationRetryHeadline } from '../lib/allocation-retry-copy';
import { jobStageLabel, jobStateLabel } from '../lib/job-stage-rows';
import type { ImageActionMode } from '../lib/reference-action-prefs';
import { progressPercent, terminalStates } from '../lib/ui-helpers';
import { ConfirmDialog } from './Feedback';
import { ImageActionSplitButton } from './ImageActionSplitButton';
import styles from '../gpu.module.css';

function isMedia(asset: GalleryAsset) {
  return asset.mime.startsWith('image/') || asset.mime.startsWith('video/');
}

export const CreateResults = memo(function CreateResults({
  jobs, count, gallery, error, onOpen, onJobs, onFavorite, onDelete,
  onUseAsReference, onUseForUpscale, onUseForReverse, onSendToLlmAssistant, imageActionMode = 'reference', onImageActionModeChange,
  referenceSupported = true, upscaleAvailable = false,
  activePresetName, onSetPresetCover, activeWorkflowName, onSetWorkflowCover,
}: {
  jobs: GpuJob[];
  count: number;
  gallery: GalleryAsset[];
  error: string;
  onOpen: (asset: GalleryAsset) => void;
  onJobs: () => void;
  onFavorite?: (asset: GalleryAsset) => void;
  onDelete?: (asset: GalleryAsset) => void;
  onUseAsReference?: (asset: GalleryAsset) => void;
  onUseForUpscale?: (asset: GalleryAsset) => void;
  onUseForReverse?: (asset: GalleryAsset) => void;
  onSendToLlmAssistant?: (asset: GalleryAsset) => void;
  imageActionMode?: ImageActionMode;
  onImageActionModeChange?: (next: ImageActionMode) => void;
  referenceSupported?: boolean;
  upscaleAvailable?: boolean;
  activePresetName?: string;
  onSetPresetCover?: (asset: GalleryAsset) => void;
  activeWorkflowName?: string;
  onSetWorkflowCover?: (asset: GalleryAsset) => void;
}) {
  const [selectedId, setSelectedId] = useState('');
  const [confirmDelete, setConfirmDelete] = useState<GalleryAsset | null>(null);
  const jobIds = new Set(jobs.map(job => job.id));
  const outputIds = new Set(jobs.flatMap(job => job.output_asset_ids || []));
  const outputs = gallery.filter(asset => isMedia(asset) && (
    outputIds.has(asset.id) || jobIds.has(asset.source_job_id || asset.gpu_job_id || '')
  ));
  const latest = outputs.find(asset => asset.id === selectedId) ?? outputs[0];
  const previous = !latest ? gallery.find(isMedia) : undefined;
  const preview = latest ?? previous;
  const running = jobs.find(job => !terminalStates.has(String(job.state).toLowerCase()));
  const finished = jobs.filter(job => terminalStates.has(String(job.state).toLowerCase())).length;
  const progress = progressPercent(running?.progress);
  const status = running
    ? running.allocation_retry?.active
      ? formatAllocationRetryHeadline(running.allocation_retry)
      : `${running.stage ? jobStageLabel(running.stage) : jobStateLabel(running.state)}${progress === null ? '' : ` · ${progress}%`}`
    : finished === count
      ? count === 1 ? jobStateLabel(jobs[0]?.state) : `${finished}/${count} 个任务已结束`
      : '等待任务状态更新';

  return (
    <section className={`${styles.card} ${styles.createResults}`} aria-label="结果预览">
      <div className={styles.cardHead}>
        <h2>结果预览</h2>
        <button type="button" className={styles.linkButton} onClick={onJobs}>查看任务<ArrowUpRight size={15} aria-hidden /></button>
      </div>
      {error && <p className="status error" role="alert">{error}</p>}
      {count > 0 && <div className={styles.resultStatus} role="status">
        <span>{status}</span>
        {count > 1 && finished < count && <span>已结束 {finished}/{count}</span>}
      </div>}
      <div className={styles.resultCanvas}>
        {preview ? preview.mime.startsWith('video/') ? (
          <video key={preview.id} src={assetUrl(preview)} controls playsInline preload="metadata" aria-label={preview.filename || '结果视频'} />
        ) : (
          <button type="button" onClick={() => onOpen(preview)} aria-label={`查看 ${preview.filename || '结果图片'}`}>
            <img src={assetUrl(preview)} decoding="async" alt={preview.filename || '结果图片'} />
          </button>
        ) : (
          <div className={styles.resultEmpty}>
            <ImageIcon size={28} strokeWidth={1.4} aria-hidden />
            <span>{!count ? '生成后在这里预览' : finished === count ? '本次没有可预览的作品' : '等待首个结果'}</span>
          </div>
        )}
      </div>
      {preview && (
        <>
          <div className={styles.resultStatus}>
            <span>{previous && count > 0 ? '此前的作品' : preview.filename || '生成作品'}</span>
            <button type="button" className={styles.linkButton} onClick={() => onOpen(preview)}><Maximize2 size={14} aria-hidden />查看作品</button>
          </div>
          <div className={styles.viewerActions}>
            {onFavorite && (
              <button type="button" className="button secondary small" onClick={() => onFavorite(preview)}>
                <Star size={14} strokeWidth={1.6} fill={preview.favorite ? 'currentColor' : 'none'} aria-hidden />
                {preview.favorite ? '已收藏' : '收藏'}
              </button>
            )}
            {(onUseAsReference || onUseForUpscale || onUseForReverse) && (
              <ImageActionSplitButton
                itemKey={`result:${preview.id}`}
                mime={preview.mime}
                mode={imageActionMode}
                onModeChange={(next) => onImageActionModeChange?.(next)}
                onUseReference={() => onUseAsReference?.(preview)}
                onUseUpscale={onUseForUpscale ? () => onUseForUpscale(preview) : undefined}
                onUseReverse={onUseForReverse ? () => onUseForReverse(preview) : undefined}
                disabled={preview.local_file_present === false}
                disabledTitle="本地原图已清理，请先从图床拉回本地后再用作参考图或反推图"
                referenceSupported={referenceSupported}
                upscaleAvailable={upscaleAvailable}
              />
            )}
            {onSendToLlmAssistant && preview.mime.startsWith('image/') && (
              <button
                type="button"
                className="button secondary small"
                disabled={preview.local_file_present === false}
                title={preview.local_file_present === false ? '本地原图已清理，请先从图床拉回本地' : '附带此图打开 AI 提示词助手（不修改工作流参考槽）'}
                onClick={() => onSendToLlmAssistant(preview)}
              >
                <Sparkles size={14} strokeWidth={1.6} aria-hidden />
                发给提示词助手
              </button>
            )}
            {onSetPresetCover && preview.mime.startsWith('image/') && (
              <button
                type="button"
                className="button secondary small"
                title={activePresetName ? `设为预设「${activePresetName}」的封面图` : '设为当前选中预设的封面图'}
                onClick={() => onSetPresetCover(preview)}
              >
                <ImageIcon size={14} strokeWidth={1.6} aria-hidden />设为预设封面
              </button>
            )}
            {onSetWorkflowCover && preview.mime.startsWith('image/') && (
              <button
                type="button"
                className="button secondary small"
                title={activeWorkflowName ? `设为工作流「${activeWorkflowName}」的封面图` : '设为该工作流的封面图'}
                onClick={() => onSetWorkflowCover(preview)}
              >
                <ImageIcon size={14} strokeWidth={1.6} aria-hidden />设为工作流封面
              </button>
            )}
            <a className="button secondary small" href={assetUrl(preview)} download={preview.filename || preview.id} target="_blank" rel="noreferrer">
              <Download size={14} strokeWidth={1.6} aria-hidden />下载
            </a>
            {onDelete && (
              <button type="button" className="button danger small" onClick={() => setConfirmDelete(preview)}>
                <Trash2 size={14} strokeWidth={1.6} aria-hidden />删除
              </button>
            )}
          </div>
        </>
      )}
      {outputs.length > 1 && <div className={styles.resultStrip} aria-label="本批次作品">
        {outputs.map((asset, index) => (
          <button key={asset.id} type="button" aria-pressed={preview?.id === asset.id}
            aria-label={`结果 ${index + 1}${asset.filename ? ` · ${asset.filename}` : ''}`} onClick={() => setSelectedId(asset.id)}>
            {asset.mime.startsWith('video/') ? <Film size={18} aria-hidden /> : <img src={assetUrl(asset, true)} alt="" loading="lazy" decoding="async" />}
          </button>
        ))}
      </div>}

      <ConfirmDialog
        open={Boolean(confirmDelete)}
        title="删除此作品？"
        description={confirmDelete ? `将永久删除「${confirmDelete.filename || confirmDelete.id}」，删除后无法恢复。` : ''}
        confirmLabel="确认删除"
        danger
        onCancel={() => setConfirmDelete(null)}
        onConfirm={() => {
          if (confirmDelete && onDelete) onDelete(confirmDelete);
          setConfirmDelete(null);
        }}
      />
    </section>
  );
});
