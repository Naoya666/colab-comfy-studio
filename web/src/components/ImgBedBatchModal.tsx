import { useEffect, useMemo, useState } from 'react';
import {
  AlertTriangle,
  CheckCircle2,
  Cloud,
  CloudUpload,
  Copy,
  Trash2,
  X,
} from 'lucide-react';
import {
  apiMessage,
  batchDeleteAssetsFromImgBed,
  batchDeleteNativeOutputsFromImgBed,
  batchUploadAssetsToImgBed,
  batchUploadNativeOutputsToImgBed,
  getImgBedSettings,
  type GalleryAsset,
  type ImgBedBatchDeleteResponse,
  type ImgBedBatchUploadResponse,
  type ImgBedSettings,
  type ImgBedUploadMode,
  type NativeOutputAsset,
  type Project,
} from '../lib/gpu-api';
import { isStrippableImageMime } from '../lib/download-prefs';
import {
  formatImgBedFullPath,
  formatRootPrefix,
  formatShareLink,
  sanitizeProjectFolderSegment,
} from '../lib/imgbed';
import { projectTitleById } from '../lib/project-label';
import { useBodyScrollLock } from '../lib/modal-scroll-lock';
import styles from '../gpu.module.css';

export type ImgBedBatchAction = 'upload' | 'delete';

const EMPTY_PROJECTS: Project[] = [];

type ImgBedBatchModalProps =
  | {
      kind?: 'studio';
      open: boolean;
      action: ImgBedBatchAction;
      assets: GalleryAsset[];
      projects: Project[];
      onClose: () => void;
      onAssetsUpdated: (updated: GalleryAsset[]) => void;
      onToast: (message: string, tone?: 'info' | 'success' | 'error') => void;
    }
  | {
      kind: 'native';
      open: boolean;
      action: ImgBedBatchAction;
      assets: NativeOutputAsset[];
      projects?: Project[];
      onClose: () => void;
      onAssetsUpdated: (updated: NativeOutputAsset[]) => void;
      onToast: (message: string, tone?: 'info' | 'success' | 'error') => void;
    };

export function ImgBedBatchModal(props: ImgBedBatchModalProps) {
  const { open, action, assets, onClose, onToast } = props;
  const isNative = props.kind === 'native';
  const projects = props.projects ?? EMPTY_PROJECTS;
  useBodyScrollLock(open);

  const [config, setConfig] = useState<ImgBedSettings | null>(null);
  const [loadingConfig, setLoadingConfig] = useState(false);

  const [uploadMode, setUploadMode] = useState<ImgBedUploadMode>('original');
  const [folderMode, setFolderMode] = useState<'custom' | 'by_project' | 'by_subfolder'>('custom');
  const [subFolder, setSubFolder] = useState('');

  const [confirmDataLoss, setConfirmDataLoss] = useState(false);
  const [forceUnlink, setForceUnlink] = useState(false);

  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const [uploadResult, setUploadResult] = useState<ImgBedBatchUploadResponse<GalleryAsset | NativeOutputAsset> | null>(null);
  const [deleteResult, setDeleteResult] = useState<ImgBedBatchDeleteResponse<GalleryAsset | NativeOutputAsset> | null>(null);

  const stats = useMemo(() => {
    const uploadable: Array<GalleryAsset | NativeOutputAsset> = [];
    const alreadyUploaded: Array<GalleryAsset | NativeOutputAsset> = [];
    const nonUploadable: Array<GalleryAsset | NativeOutputAsset> = [];
    const offloadedUploaded: GalleryAsset[] = [];

    for (const a of assets) {
      const offloaded = !isNative && Boolean((a as GalleryAsset).local_offloaded);
      if (a.imgbed?.remote_id) {
        alreadyUploaded.push(a);
        if (offloaded) offloadedUploaded.push(a as GalleryAsset);
      } else if (!a.mime.startsWith('image/') || offloaded) {
        nonUploadable.push(a);
      } else {
        uploadable.push(a);
      }
    }
    const projectIds = isNative
      ? new Set<string>()
      : new Set(uploadable.map((a) => (a as GalleryAsset).project_id).filter(Boolean));
    const singleProjectId = projectIds.size === 1 ? [...projectIds][0] : '';
    const hasDriveSubfolders = isNative
      && uploadable.some((a) => Boolean((a as NativeOutputAsset).subfolder));
    const hasStrippable = uploadable.some((a) => isStrippableImageMime(a.mime));
    return {
      uploadable,
      alreadyUploaded,
      nonUploadable,
      offloadedUploaded,
      singleProjectId,
      multiProject: projectIds.size > 1,
      hasDriveSubfolders,
      hasStrippable,
    };
  }, [assets, isNative]);

  useEffect(() => {
    if (!open) return;
    let alive = true;
    setLoadingConfig(true);
    setError('');
    setUploadResult(null);
    setDeleteResult(null);
    setConfirmDataLoss(false);
    setForceUnlink(false);
    setUploadMode('original');

    if (isNative) {
      setFolderMode('custom');
      setSubFolder('native');
    } else if (stats.singleProjectId) {
      setFolderMode('custom');
      setSubFolder(sanitizeProjectFolderSegment(projectTitleById(stats.singleProjectId, projects)));
    } else if (stats.multiProject) {
      setFolderMode('by_project');
      setSubFolder('');
    } else {
      setFolderMode('custom');
      setSubFolder('');
    }

    getImgBedSettings()
      .then((cfg) => { if (alive) setConfig(cfg); })
      .catch((cause) => { if (alive) setError(apiMessage(cause)); })
      .finally(() => { if (alive) setLoadingConfig(false); });

    return () => { alive = false; };
  }, [open, action, isNative, stats.singleProjectId, stats.multiProject, projects]);

  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape' && !busy) {
        e.stopPropagation();
        onClose();
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [open, busy, onClose]);

  if (!open) return null;

  const rootFolder = config?.default_root_folder ?? 'colab-studio';
  const rootPrefix = formatRootPrefix(rootFolder);

  async function handleBatchUpload() {
    if (busy || !stats.uploadable.length) return;
    setBusy(true);
    setError('');
    try {
      if (props.kind === 'native') {
        const nativeFolderMode = folderMode === 'by_subfolder' ? 'by_subfolder' : 'custom';
        const res = await batchUploadNativeOutputsToImgBed({
          file_ids: props.assets.map((a) => a.id),
          mode: uploadMode,
          folder_mode: nativeFolderMode,
          sub_folder: nativeFolderMode === 'custom' ? subFolder.trim() : undefined,
        });
        setUploadResult(res);
        if (res.assets.length > 0) props.onAssetsUpdated(res.assets);
        onToast(
          `批量上传完成：成功 ${res.uploaded_count}，跳过 ${res.skipped_count}，失败 ${res.failed_count}`,
          res.failed_count > 0 ? 'info' : 'success',
        );
      } else {
        const studioFolderMode = folderMode === 'by_project' ? 'by_project' : 'custom';
        const res = await batchUploadAssetsToImgBed({
          asset_ids: props.assets.map((a) => a.id),
          mode: uploadMode,
          folder_mode: studioFolderMode,
          sub_folder: studioFolderMode === 'custom' ? subFolder.trim() : undefined,
        });
        setUploadResult(res);
        if (res.assets.length > 0) props.onAssetsUpdated(res.assets);
        onToast(
          `批量上传完成：成功 ${res.uploaded_count}，跳过 ${res.skipped_count}，失败 ${res.failed_count}`,
          res.failed_count > 0 ? 'info' : 'success',
        );
      }
    } catch (cause) {
      setError(apiMessage(cause));
    } finally {
      setBusy(false);
    }
  }

  async function handleBatchDelete() {
    if (busy || !stats.alreadyUploaded.length) return;
    if (stats.offloadedUploaded.length > 0 && !confirmDataLoss) {
      setError('请先勾选确认框后再执行批量删除。');
      return;
    }
    setBusy(true);
    setError('');
    try {
      if (props.kind === 'native') {
        const res = await batchDeleteNativeOutputsFromImgBed({
          file_ids: props.assets.map((a) => a.id),
          force_unlink: forceUnlink,
        });
        setDeleteResult(res);
        if (res.assets.length > 0) props.onAssetsUpdated(res.assets);
        onToast(
          `批量从图床删除完成：已删除 ${res.deleted_count}，跳过 ${res.skipped_count}，失败 ${res.failed_count}`,
          res.failed_count > 0 ? 'info' : 'success',
        );
      } else {
        const res = await batchDeleteAssetsFromImgBed({
          asset_ids: props.assets.map((a) => a.id),
          confirm_data_loss: Boolean(stats.offloadedUploaded.length > 0 && confirmDataLoss),
          force_unlink: forceUnlink,
        });
        setDeleteResult(res);
        if (res.assets.length > 0) props.onAssetsUpdated(res.assets);
        onToast(
          `批量从图床删除完成：已删除 ${res.deleted_count}，跳过 ${res.skipped_count}，失败 ${res.failed_count}`,
          res.failed_count > 0 ? 'info' : 'success',
        );
      }
    } catch (cause) {
      setError(apiMessage(cause));
    } finally {
      setBusy(false);
    }
  }

  async function copyBatchLinks(format: 'url' | 'markdown') {
    if (!uploadResult) return;
    const lines = uploadResult.results
      .filter((r) => r.status === 'uploaded' && r.url)
      .map((r) => formatShareLink(r.url!, r.filename, format));
    if (!lines.length) return;
    try {
      await navigator.clipboard.writeText(lines.join('\n'));
      onToast(`已复制 ${lines.length} 条${format === 'markdown' ? ' Markdown ' : '直链'}链接`, 'success');
    } catch {
      onToast('无法访问剪贴板', 'error');
    }
  }

  const title = action === 'upload' ? `批量上传到图床（共选 ${assets.length} 件）` : `批量从图床删除（共选 ${assets.length} 件）`;

  return (
    <div
      className={styles.dialogBackdrop}
      role="presentation"
      onClick={(e) => { e.stopPropagation(); if (!busy) onClose(); }}
    >
      <section
        className={`${styles.dialog} ${styles.imgbedDialog}`}
        role="dialog"
        aria-modal="true"
        aria-label={title}
        onClick={(e) => e.stopPropagation()}
      >
        <div className={styles.cardHead}>
          <h2 style={{ display: 'inline-flex', alignItems: 'center', gap: 8 }}>
            <Cloud size={18} strokeWidth={1.7} aria-hidden />
            {title}
          </h2>
          <button
            type="button"
            className={styles.iconGhost}
            disabled={busy}
            aria-label="关闭"
            onClick={onClose}
          >
            <X size={18} aria-hidden />
          </button>
        </div>

        {loadingConfig && !config ? (
          <p className="muted small" role="status">正在读取图床配置…</p>
        ) : action === 'upload' ? (
          /* -------------------- Batch Upload -------------------- */
          uploadResult ? (
            <div className={styles.stack}>
              <p className="status" role="status" style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                <CheckCircle2 size={16} aria-hidden />
                <span>
                  上传完成：成功 <strong>{uploadResult.uploaded_count}</strong> 张
                  {uploadResult.skipped_count > 0 ? ` · 跳过 ${uploadResult.skipped_count} 张` : ''}
                  {uploadResult.failed_count > 0 ? ` · 失败 ${uploadResult.failed_count} 张` : ''}
                </span>
              </p>

              {uploadResult.uploaded_count > 0 && (
                <div className="actions">
                  <button type="button" className="button small" onClick={() => void copyBatchLinks('url')}>
                    <Copy size={13} aria-hidden />复制全部直链 ({uploadResult.uploaded_count})
                  </button>
                  <button type="button" className="button secondary small" onClick={() => void copyBatchLinks('markdown')}>
                    <Copy size={13} aria-hidden />复制全部 Markdown
                  </button>
                </div>
              )}

              <ul className={styles.imgbedResultList}>
                {uploadResult.results.map((r) => (
                  <li key={r.asset_id} className={styles.imgbedResultRow} data-status={r.status}>
                    <span className="small" title={r.filename}>{r.filename}</span>
                    <small className="muted">
                      {r.status === 'uploaded'
                        ? `已上传 → /${r.folder || ''}`
                        : r.status === 'skipped'
                          ? `跳过（${r.reason || ''}）`
                          : `失败（${r.reason || ''}）`}
                    </small>
                  </li>
                ))}
              </ul>

              <div className="actions">
                <button type="button" className="button" onClick={onClose}>完成</button>
              </div>
            </div>
          ) : (
            <div className={styles.stack}>
              {!config?.configured && (
                <p className="status error" role="alert">
                  尚未配置 CloudFlare-ImgBed 图床，请先前往「设置 → CloudFlare-ImgBed 图床」完成配置。
                </p>
              )}

              <div className={styles.chipRow}>
                <span className="pill solid">待上传 {stats.uploadable.length} 张</span>
                {stats.alreadyUploaded.length > 0 && (
                  <span className="pill">已在图床（自动跳过）{stats.alreadyUploaded.length} 张</span>
                )}
                {stats.nonUploadable.length > 0 && (
                  <span className="pill">
                    {isNative ? '非图片（跳过）' : '非图片/已清理原图（跳过）'}
                    {stats.nonUploadable.length} 件
                  </span>
                )}
              </div>

              {stats.uploadable.length === 0 ? (
                <p className="muted small">
                  {isNative ? '当前选中项中没有可上传的原生图片。' : '当前选中项中没有可上传的本地图片。'}
                </p>
              ) : (
                <>
                  <div className={styles.inlinePanel}>
                    <strong className="small">上传版本</strong>
                    <div className={styles.imgbedModeChoices}>
                      <label className={styles.imgbedRadioCard} data-active={uploadMode === 'original'}>
                        <input
                          type="radio"
                          name="batch-imgbed-mode"
                          value="original"
                          checked={uploadMode === 'original'}
                          disabled={busy}
                          onChange={() => setUploadMode('original')}
                        />
                        <span>
                          <strong>上传原图</strong>
                          <small className="muted">保留画质与 PNG 工作流元数据</small>
                        </span>
                      </label>
                      <label
                        className={styles.imgbedRadioCard}
                        data-active={uploadMode === 'stripped'}
                        data-disabled={!stats.hasStrippable}
                      >
                        <input
                          type="radio"
                          name="batch-imgbed-mode"
                          value="stripped"
                          checked={uploadMode === 'stripped'}
                          disabled={busy || !stats.hasStrippable}
                          onChange={() => setUploadMode('stripped')}
                        />
                        <span>
                          <strong>去除元数据后上传</strong>
                          <small className="muted">移除工作流与 EXIF 元数据，便于社交分享</small>
                        </span>
                      </label>
                    </div>
                  </div>

                  <div className={styles.inlinePanel}>
                    <strong className="small">上传目录</strong>
                    {!isNative && stats.multiProject && (
                      <div className={styles.imgbedModeChoices} style={{ marginBottom: 8 }}>
                        <label className={styles.imgbedRadioCard} data-active={folderMode === 'by_project'}>
                          <input
                            type="radio"
                            name="batch-folder-mode"
                            value="by_project"
                            checked={folderMode === 'by_project'}
                            disabled={busy}
                            onChange={() => setFolderMode('by_project')}
                          />
                          <span>
                            <strong>按各自项目名分目录</strong>
                            <small className="muted">路径：<code>{formatImgBedFullPath(rootFolder, '各自项目名')}</code></small>
                          </span>
                        </label>
                        <label className={styles.imgbedRadioCard} data-active={folderMode === 'custom'}>
                          <input
                            type="radio"
                            name="batch-folder-mode"
                            value="custom"
                            checked={folderMode === 'custom'}
                            disabled={busy}
                            onChange={() => setFolderMode('custom')}
                          />
                          <span>
                            <strong>统一指定目录</strong>
                            <small className="muted">将所有选中图片传到同一路径</small>
                          </span>
                        </label>
                      </div>
                    )}

                    {isNative && stats.hasDriveSubfolders && (
                      <div className={styles.imgbedModeChoices} style={{ marginBottom: 8 }}>
                        <label className={styles.imgbedRadioCard} data-active={folderMode === 'custom'}>
                          <input
                            type="radio"
                            name="batch-folder-mode"
                            value="custom"
                            checked={folderMode === 'custom'}
                            disabled={busy}
                            onChange={() => setFolderMode('custom')}
                          />
                          <span>
                            <strong>统一指定目录</strong>
                            <small className="muted">默认 <code>{formatImgBedFullPath(rootFolder, 'native')}</code>，可自由修改</small>
                          </span>
                        </label>
                        <label className={styles.imgbedRadioCard} data-active={folderMode === 'by_subfolder'}>
                          <input
                            type="radio"
                            name="batch-folder-mode"
                            value="by_subfolder"
                            checked={folderMode === 'by_subfolder'}
                            disabled={busy}
                            onChange={() => setFolderMode('by_subfolder')}
                          />
                          <span>
                            <strong>按 Drive 子目录归类</strong>
                            <small className="muted">路径：<code>{formatImgBedFullPath(rootFolder, 'native/<Drive子目录>')}</code></small>
                          </span>
                        </label>
                      </div>
                    )}

                    {folderMode === 'custom' ? (
                      <>
                        <div className={styles.imgbedPathGroup}>
                          <span
                            className={styles.imgbedRootPrefix}
                            title="默认根目录仅可在「设置 → CloudFlare-ImgBed 图床」中修改"
                          >
                            {rootPrefix}
                          </span>
                          <input
                            type="text"
                            aria-label="批量上传子目录"
                            placeholder={
                              isNative
                                ? '留空则传到根目录，默认：native，如 native/精选'
                                : '留空则传到根目录，如：项目名 或 自定义路径'
                            }
                            value={subFolder}
                            disabled={busy}
                            onChange={(e) => setSubFolder(e.target.value)}
                          />
                        </div>
                        <p className="muted small">
                          最终目录：<code>{formatImgBedFullPath(rootFolder, subFolder)}</code>（左侧根目录不可编辑）
                        </p>
                      </>
                    ) : folderMode === 'by_subfolder' ? (
                      <p className="muted small">
                        每张图片将自动上传至 <code>{formatImgBedFullPath(rootFolder, 'native/<Drive子目录>')}</code>（无子目录则落入 <code>{formatImgBedFullPath(rootFolder, 'native')}</code>）。
                      </p>
                    ) : (
                      <p className="muted small">
                        每张图片将自动上传至 <code>{formatImgBedFullPath(rootFolder, '<所属项目名>')}</code>。
                      </p>
                    )}
                  </div>
                </>
              )}

              {error && <p className="status error" role="alert">{error}</p>}

              <div className="actions">
                <button type="button" className="button secondary" disabled={busy} onClick={onClose}>
                  取消
                </button>
                <button
                  type="button"
                  className="button"
                  disabled={busy || !config?.configured || stats.uploadable.length === 0}
                  onClick={() => void handleBatchUpload()}
                >
                  <CloudUpload size={15} aria-hidden />
                  {busy ? '批量上传中…' : `开始上传 (${stats.uploadable.length})`}
                </button>
              </div>
            </div>
          )
        ) : (
          /* -------------------- Batch Delete from ImgBed -------------------- */
          deleteResult ? (
            <div className={styles.stack}>
              <p className="status" role="status" style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                <CheckCircle2 size={16} aria-hidden />
                <span>
                  删除完成：已从图床删除 <strong>{deleteResult.deleted_count}</strong> 张
                  {deleteResult.skipped_count > 0 ? ` · 跳过 ${deleteResult.skipped_count} 件` : ''}
                  {deleteResult.failed_count > 0 ? ` · 失败 ${deleteResult.failed_count} 张` : ''}
                </span>
              </p>

              <ul className={styles.imgbedResultList}>
                {deleteResult.results.map((r) => (
                  <li key={r.asset_id} className={styles.imgbedResultRow} data-status={r.status}>
                    <span className="small" title={r.filename}>{r.filename}</span>
                    <small className="muted">
                      {r.status === 'deleted'
                        ? '已从图床移除'
                        : r.status === 'skipped'
                          ? `跳过（${r.reason || ''}）`
                          : `失败（${r.reason || ''}）`}
                    </small>
                  </li>
                ))}
              </ul>

              <div className="actions">
                <button type="button" className="button" onClick={onClose}>完成</button>
              </div>
            </div>
          ) : (
            <div className={styles.stack}>
              <div className={styles.chipRow}>
                <span className="pill solid">将从图床删除 {stats.alreadyUploaded.length} 张</span>
                {assets.length - stats.alreadyUploaded.length > 0 && (
                  <span className="pill">未上传图床（跳过）{assets.length - stats.alreadyUploaded.length} 件</span>
                )}
              </div>

              {stats.alreadyUploaded.length === 0 ? (
                <p className="muted small">当前选中项中没有已上传到图床的图片。</p>
              ) : (
                <>
                  {stats.offloadedUploaded.length > 0 ? (
                    <p className="status error" role="alert" style={{ display: 'flex', gap: 8, alignItems: 'flex-start' }}>
                      <AlertTriangle size={16} style={{ flexShrink: 0, marginTop: 2 }} aria-hidden />
                      <span>
                        <strong>高危提醒：</strong>其中 <strong>{stats.offloadedUploaded.length}</strong> 张图片已清理本地原图。从图床删除后原图将永久丢失（本地仅保留缩略图）。
                      </span>
                    </p>
                  ) : (
                    <p className="muted small">
                      {isNative
                        ? '仅从 CloudFlare-ImgBed 删除远端图片并清除本地外链记录，不影响 Google Drive 中的原图。'
                        : '仅从 CloudFlare-ImgBed 删除远端图片并清除本地外链记录，不影响本地作品库原图。'}
                    </p>
                  )}

                  {stats.offloadedUploaded.length > 0 && (
                    <label className={styles.checkboxRow}>
                      <input
                        type="checkbox"
                        checked={confirmDataLoss}
                        disabled={busy}
                        onChange={(e) => setConfirmDataLoss(e.target.checked)}
                      />
                      <span className="small">我已知晓这 {stats.offloadedUploaded.length} 张图片的本地原图已清理，确认永久删除</span>
                    </label>
                  )}

                  <label className={styles.checkboxRow}>
                    <input
                      type="checkbox"
                      checked={forceUnlink}
                      disabled={busy}
                      onChange={(e) => setForceUnlink(e.target.checked)}
                    />
                    <span className="small muted">仅解除本地图床关联（不请求远端删除）</span>
                  </label>
                </>
              )}

              {error && <p className="status error" role="alert">{error}</p>}

              <div className="actions">
                <button type="button" className="button secondary" disabled={busy} onClick={onClose}>
                  取消
                </button>
                <button
                  type="button"
                  className="button danger"
                  disabled={
                    busy
                    || stats.alreadyUploaded.length === 0
                    || (stats.offloadedUploaded.length > 0 && !confirmDataLoss)
                    || (!forceUnlink && !config?.configured)
                  }
                  onClick={() => void handleBatchDelete()}
                >
                  <Trash2 size={15} aria-hidden />
                  {busy ? '删除中…' : `确认从图床删除 (${stats.alreadyUploaded.length})`}
                </button>
              </div>
            </div>
          )
        )}
      </section>
    </div>
  );
}
