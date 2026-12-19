import { useEffect, useState } from 'react';
import { createPortal } from 'react-dom';
import {
  AlertTriangle,
  Cloud,
  CloudUpload,
  Copy,
  ExternalLink,
  FolderSync,
  Link2,
  Lock,
  Trash2,
  X,
} from 'lucide-react';
import {
  apiMessage,
  deleteAssetFromImgBed,
  deleteNativeOutputFromImgBed,
  getImgBedSettings,
  moveAssetInImgBed,
  moveNativeOutputInImgBed,
  uploadAssetToImgBed,
  uploadNativeOutputToImgBed,
  type GalleryAsset,
  type ImgBedSettings,
  type ImgBedUploadMode,
  type NativeOutputAsset,
} from '../lib/gpu-api';
import { isStrippableImageMime } from '../lib/download-prefs';
import {
  deriveSubFolder,
  formatImgBedFullPath,
  formatRootPrefix,
  formatShareLink,
  sanitizeDriveSubfolder,
  type ShareLinkFormat,
} from '../lib/imgbed';
import { formatInstanceTime } from '../lib/instance-time';
import { useBodyScrollLock } from '../lib/modal-scroll-lock';
import styles from '../gpu.module.css';

type ImgBedAssetModalProps =
  | {
      kind?: 'studio';
      open: boolean;
      asset: GalleryAsset;
      onClose: () => void;
      onAssetUpdated: (updated: GalleryAsset) => void;
      onToast: (message: string, tone?: 'info' | 'success' | 'error') => void;
    }
  | {
      kind: 'native';
      open: boolean;
      asset: NativeOutputAsset;
      onClose: () => void;
      onAssetUpdated: (updated: NativeOutputAsset) => void;
      onToast: (message: string, tone?: 'info' | 'success' | 'error') => void;
    };

export function ImgBedAssetModal(props: ImgBedAssetModalProps) {
  const { open, asset, onClose, onToast } = props;
  const isNative = props.kind === 'native';
  const nativeSubfolder = props.kind === 'native' ? sanitizeDriveSubfolder(props.asset.subfolder) : '';
  const localOffloaded = !isNative && Boolean(props.asset.local_offloaded);
  const nativeEncrypted = isNative && Boolean(props.asset.encrypted);
  const nativeUnreadable = isNative && Boolean(props.asset.encrypted) && props.asset.readable === false;
  useBodyScrollLock(open);

  const [config, setConfig] = useState<ImgBedSettings | null>(null);
  const [loadingConfig, setLoadingConfig] = useState(false);
  const [uploadMode, setUploadMode] = useState<ImgBedUploadMode>('original');
  const [subFolder, setSubFolder] = useState('');
  const [moveSubFolder, setMoveSubFolder] = useState('');

  const [busy, setBusy] = useState<'upload' | 'move' | 'delete' | null>(null);
  const [error, setError] = useState('');
  const [confirmDeleteOpen, setConfirmDeleteOpen] = useState(false);
  const [confirmDataLoss, setConfirmDataLoss] = useState(false);
  const [confirmPlaintextExport, setConfirmPlaintextExport] = useState(false);
  const [forceUnlink, setForceUnlink] = useState(false);

  const imgbed = asset.imgbed || null;
  const strippable = isStrippableImageMime(asset.mime);
  const rootFolder = config?.default_root_folder ?? imgbed?.root_folder ?? 'colab-studio';

  useEffect(() => {
    if (!open) return;
    let alive = true;
    setLoadingConfig(true);
    setError('');
    setConfirmDeleteOpen(false);
    setConfirmDataLoss(false);
    setConfirmPlaintextExport(false);
    setForceUnlink(false);
    setUploadMode('original');

    getImgBedSettings()
      .then((cfg) => {
        if (!alive) return;
        setConfig(cfg);
        const defaultSub = isNative ? nativeSubfolder : '';
        setSubFolder(defaultSub);
        if (asset.imgbed) {
          setMoveSubFolder(
            asset.imgbed.sub_folder !== undefined
              ? asset.imgbed.sub_folder
              : deriveSubFolder(asset.imgbed.folder, cfg.default_root_folder || ''),
          );
        }
      })
      .catch((cause) => {
        if (alive) setError(apiMessage(cause));
      })
      .finally(() => {
        if (alive) setLoadingConfig(false);
      });

    return () => { alive = false; };
  }, [open, asset.id, asset.imgbed, isNative, nativeSubfolder]);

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

  async function copyShare(format: ShareLinkFormat) {
    if (!imgbed?.url) return;
    const text = formatShareLink(imgbed.url, asset.filename || asset.id, format);
    try {
      await navigator.clipboard.writeText(text);
      const label = format === 'markdown' ? 'Markdown 链接' : format === 'html' ? 'HTML 代码' : '图片直链';
      onToast(`已复制${label}`, 'success');
    } catch {
      onToast('无法访问剪贴板，请手动选中复制', 'error');
    }
  }

  async function handleUpload() {
    if (busy) return;
    if (nativeUnreadable) {
      setError('该加密作品当前不可读（缺钥或损坏），无法解密上传到图床。');
      return;
    }
    if (nativeEncrypted && !confirmPlaintextExport) {
      setError('该作品为客户端加密文件，请先勾选下方明文外发二次确认后再上传外部图床。');
      return;
    }
    setBusy('upload');
    setError('');
    try {
      if (props.kind === 'native') {
        const res = await uploadNativeOutputToImgBed(props.asset.id, {
          mode: uploadMode,
          sub_folder: subFolder.trim(),
          ...(nativeEncrypted ? { confirm_plaintext_export: true } : {}),
        });
        props.onAssetUpdated(res.asset);
        setMoveSubFolder(
          res.asset.imgbed?.sub_folder ?? deriveSubFolder(res.asset.imgbed?.folder, rootFolder),
        );
      } else {
        const res = await uploadAssetToImgBed(props.asset.id, {
          mode: uploadMode,
          sub_folder: subFolder.trim(),
        });
        props.onAssetUpdated(res.asset);
        setMoveSubFolder(
          res.asset.imgbed?.sub_folder ?? deriveSubFolder(res.asset.imgbed?.folder, rootFolder),
        );
      }
      onToast('已上传到 CloudFlare-ImgBed 图床', 'success');
    } catch (cause) {
      setError(apiMessage(cause));
    } finally {
      setBusy(null);
    }
  }

  async function handleMove() {
    if (busy) return;
    setBusy('move');
    setError('');
    try {
      if (props.kind === 'native') {
        const res = await moveNativeOutputInImgBed(props.asset.id, { sub_folder: moveSubFolder.trim() });
        props.onAssetUpdated(res.asset);
        onToast(res.moved ? '图床目录已修改，分享外链已更新' : '目录未变化', res.moved ? 'success' : 'info');
      } else {
        const res = await moveAssetInImgBed(props.asset.id, { sub_folder: moveSubFolder.trim() });
        props.onAssetUpdated(res.asset);
        onToast(res.moved ? '图床目录已修改，分享外链已更新' : '目录未变化', res.moved ? 'success' : 'info');
      }
    } catch (cause) {
      setError(apiMessage(cause));
    } finally {
      setBusy(null);
    }
  }

  async function handleDelete() {
    if (busy) return;
    if (localOffloaded && !confirmDataLoss) {
      setError('请先勾选确认框，知晓本地原图已清理的风险后再删除。');
      return;
    }
    setBusy('delete');
    setError('');
    try {
      let existed = true;
      if (props.kind === 'native') {
        const res = await deleteNativeOutputFromImgBed(props.asset.id, {
          force_unlink: forceUnlink,
        });
        existed = res.existed;
        props.onAssetUpdated(res.asset);
      } else {
        const res = await deleteAssetFromImgBed(props.asset.id, {
          confirm_data_loss: Boolean(localOffloaded && confirmDataLoss),
          force_unlink: forceUnlink,
        });
        existed = res.existed;
        props.onAssetUpdated(res.asset);
      }
      setConfirmDeleteOpen(false);
      setConfirmDataLoss(false);
      setForceUnlink(false);
      setSubFolder(isNative ? nativeSubfolder : '');
      onToast(
        forceUnlink
          ? '已解除本地图床关联'
          : existed
            ? '已从 CloudFlare-ImgBed 图床删除该图片'
            : '远端文件已不存在，已清理本地图床关联',
        'success',
      );
    } catch (cause) {
      setError(apiMessage(cause));
    } finally {
      setBusy(null);
    }
  }

  const rootPrefix = formatRootPrefix(rootFolder);
  const uploadFullPreview = formatImgBedFullPath(rootFolder, subFolder);
  const moveFullPreview = formatImgBedFullPath(rootFolder, moveSubFolder);

  const modalNode = (
    <div
      className={styles.dialogBackdrop}
      role="presentation"
      onClick={(e) => { e.stopPropagation(); if (!busy) onClose(); }}
    >
      <section
        className={`${styles.dialog} ${styles.imgbedDialog}`}
        role="dialog"
        aria-modal="true"
        aria-label="图床管理"
        onClick={(e) => e.stopPropagation()}
      >
        <div className={styles.cardHead}>
          <h2 style={{ display: 'inline-flex', alignItems: 'center', gap: 8 }}>
            <Cloud size={18} strokeWidth={1.7} aria-hidden />
            图床管理
          </h2>
          <button
            type="button"
            className={styles.iconGhost}
            disabled={Boolean(busy)}
            aria-label="关闭"
            onClick={onClose}
          >
            <X size={18} aria-hidden />
          </button>
        </div>

        <p className="muted small" style={{ marginTop: -4 }}>
          {isNative ? '原生作品：' : '作品：'}<strong>{asset.filename || asset.id}</strong>
          {imgbed ? (
            <span className="pill solid" style={{ marginLeft: 8 }}>已上云</span>
          ) : (
            <span className="pill" style={{ marginLeft: 8 }}>未上传</span>
          )}
          {localOffloaded && (
            <span className="pill" style={{ marginLeft: 6 }}>本地原图已清理</span>
          )}
        </p>

        {loadingConfig && !config ? (
          <p className="muted small" role="status">正在读取图床配置…</p>
        ) : !imgbed ? (
          /* -------------------- Not uploaded yet -------------------- */
          <div className={styles.stack}>
            {!config?.configured ? (
              <p className="status error" role="alert">
                尚未配置 CloudFlare-ImgBed 图床，请先前往「设置 → CloudFlare-ImgBed 图床」填写站点地址与 API Token。
              </p>
            ) : localOffloaded ? (
              <p className="status error" role="alert">
                该图片本地原图已清理且无图床记录，无法上传。
              </p>
            ) : nativeUnreadable ? (
              <p className="status error" role="alert">
                该客户端加密作品当前处于缺钥、损坏或冲突隔离态，无法解密上传到外部图床。
              </p>
            ) : (
              <>
                <div className={styles.inlinePanel}>
                  <strong className="small">上传版本</strong>
                  <div className={styles.imgbedModeChoices}>
                    <label className={styles.imgbedRadioCard} data-active={uploadMode === 'original'}>
                      <input
                        type="radio"
                        name="imgbed-upload-mode"
                        value="original"
                        checked={uploadMode === 'original'}
                        disabled={Boolean(busy)}
                        onChange={() => setUploadMode('original')}
                      />
                      <span>
                        <strong>上传原图</strong>
                        <small className="muted">保留原始文件与 PNG 工作流元数据，适合云端备份</small>
                      </span>
                    </label>
                    <label
                      className={styles.imgbedRadioCard}
                      data-active={uploadMode === 'stripped'}
                      data-disabled={!strippable}
                    >
                      <input
                        type="radio"
                        name="imgbed-upload-mode"
                        value="stripped"
                        checked={uploadMode === 'stripped'}
                        disabled={Boolean(busy) || !strippable}
                        onChange={() => setUploadMode('stripped')}
                      />
                      <span>
                        <strong>去除元数据后上传</strong>
                        <small className="muted">
                          {strippable
                            ? '移除 ComfyUI 工作流与 EXIF 元数据，适合社交平台分享'
                            : `当前格式（${asset.mime}）不支持去除元数据`}
                        </small>
                      </span>
                    </label>
                  </div>
                </div>

                <div className={styles.inlinePanel}>
                  <strong className="small">上传目录</strong>
                  <div className={styles.imgbedPathGroup}>
                    <span
                      className={styles.imgbedRootPrefix}
                      title="默认根目录仅可在「设置 → CloudFlare-ImgBed 图床」中修改"
                    >
                      {rootPrefix}
                    </span>
                    <input
                      type="text"
                      aria-label="图床上传子目录"
                      placeholder={
                        isNative
                          ? '留空则直接传到根目录，默认与 Drive 子目录一致'
                          : '留空则直接传到根目录，如：精选'
                      }
                      value={subFolder}
                      disabled={Boolean(busy)}
                      onChange={(e) => setSubFolder(e.target.value)}
                    />
                  </div>
                  <p className="muted small">
                    最终路径：<code>{uploadFullPreview}</code>（左侧根目录不可编辑，如需更改请前往设置页）
                  </p>
                </div>

                {nativeEncrypted && (
                  <div className={styles.inlinePanel} role="note" style={{ borderColor: 'var(--warn, #d97706)' }}>
                    <strong className="small" style={{ display: 'inline-flex', alignItems: 'center', gap: 6, color: 'var(--warn, #d97706)' }}>
                      <Lock size={14} aria-hidden />
                      客户端加密作品 · 明文外发二次确认
                    </strong>
                    <p className="muted small" style={{ margin: '4px 0 6px' }}>
                      该作品在 Google Drive 中以客户端加密（<code>.cgsenc</code>）存储。上传到外部图床将在 VPS 解密并以明文图片外发至第三方图床，且加密作品禁止自动 offload 释放 Drive 密文原件。
                    </p>
                    <label style={{ display: 'flex', alignItems: 'flex-start', gap: 8, fontSize: 13, cursor: 'pointer' }}>
                      <input
                        type="checkbox"
                        checked={confirmPlaintextExport}
                        disabled={Boolean(busy)}
                        onChange={(e) => setConfirmPlaintextExport(e.target.checked)}
                      />
                      <span>我已知晓并确认将此加密作品解密后以明文外发至外部图床</span>
                    </label>
                  </div>
                )}

                {error && <p className="status error" role="alert">{error}</p>}

                <div className="actions">
                  <button type="button" className="button secondary" disabled={Boolean(busy)} onClick={onClose}>
                    取消
                  </button>
                  <button
                    type="button"
                    className="button"
                    disabled={Boolean(busy) || (nativeEncrypted && !confirmPlaintextExport)}
                    onClick={() => void handleUpload()}
                  >
                    <CloudUpload size={15} aria-hidden />
                    {busy === 'upload' ? '上传中…' : '上传到图床'}
                  </button>
                </div>
              </>
            )}
          </div>
        ) : (
          /* -------------------- Already uploaded -------------------- */
          <div className={styles.stack}>
            <div className={styles.inlinePanel}>
              <div className={styles.storageRowHead}>
                <strong className="small" style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}>
                  <Link2 size={14} aria-hidden />分享外链
                </strong>
                <span className="muted small">
                  {imgbed.upload_mode === 'stripped' ? '去元数据版' : '原图'}
                  {imgbed.uploaded_at ? ` · ${formatInstanceTime(imgbed.uploaded_at)}` : ''}
                </span>
              </div>
              <input
                type="text"
                readOnly
                aria-label="图床外链地址"
                value={imgbed.url}
                onFocus={(e) => e.currentTarget.select()}
              />
              <div className="actions">
                <button type="button" className="button small" onClick={() => void copyShare('url')}>
                  <Copy size={13} aria-hidden />复制直链
                </button>
                <button type="button" className="button secondary small" onClick={() => void copyShare('markdown')}>
                  <Copy size={13} aria-hidden />复制 Markdown
                </button>
                <button type="button" className="button secondary small" onClick={() => void copyShare('html')}>
                  <Copy size={13} aria-hidden />复制 HTML
                </button>
                <a
                  className="button secondary small"
                  href={imgbed.url}
                  target="_blank"
                  rel="noreferrer"
                >
                  <ExternalLink size={13} aria-hidden />打开原图
                </a>
              </div>
            </div>

            <div className={styles.inlinePanel}>
              <strong className="small" style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}>
                <FolderSync size={14} aria-hidden />修改图床目录
              </strong>
              <p className="muted small">
                当前目录：<code>{formatImgBedFullPath(imgbed.folder || '', '')}</code>
              </p>
              <div className={styles.imgbedPathGroup}>
                <span
                  className={styles.imgbedRootPrefix}
                  title="默认根目录仅可在「设置 → CloudFlare-ImgBed 图床」中修改"
                >
                  {rootPrefix}
                </span>
                <input
                  type="text"
                  aria-label="新的图床子目录"
                  placeholder="留空则移至根目录"
                  value={moveSubFolder}
                  disabled={Boolean(busy) || !config?.configured}
                  onChange={(e) => setMoveSubFolder(e.target.value)}
                />
              </div>
              <p className="muted small">
                目标目录：<code>{moveFullPreview}</code> · 注意：修改目录后外链路径会随之变更，旧分享链接将失效。
              </p>
              <div className="actions">
                <button
                  type="button"
                  className="button secondary small"
                  disabled={Boolean(busy) || !config?.configured}
                  onClick={() => void handleMove()}
                >
                  <FolderSync size={13} aria-hidden />
                  {busy === 'move' ? '移动中…' : '保存新目录'}
                </button>
              </div>
            </div>

            <div className={styles.inlinePanel}>
              <div className={styles.storageRowHead}>
                <strong className="small" style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}>
                  <Trash2 size={14} aria-hidden />从图床删除
                </strong>
                {!confirmDeleteOpen && (
                  <button
                    type="button"
                    className="button danger small"
                    disabled={Boolean(busy)}
                    onClick={() => { setError(''); setConfirmDeleteOpen(true); }}
                  >
                    <Trash2 size={13} aria-hidden />从图床删除
                  </button>
                )}
              </div>
              {!confirmDeleteOpen ? (
                <p className="muted small">
                  {isNative
                    ? '仅删除 CloudFlare-ImgBed 中的远端文件并清除外链记录，不影响 Google Drive 中的原图。'
                    : '仅删除 CloudFlare-ImgBed 中的远端文件并清除本作品外链记录，不影响本地作品库文件。'}
                </p>
              ) : (
                <div className={styles.stack}>
                  {localOffloaded ? (
                    <p className="status error" role="alert" style={{ display: 'flex', gap: 8, alignItems: 'flex-start' }}>
                      <AlertTriangle size={16} style={{ flexShrink: 0, marginTop: 2 }} aria-hidden />
                      <span>
                        <strong>高危提醒：</strong>该作品的本地原图已清理。从图床删除后原图将永久丢失（本地仅剩缩略图与生成参数）。如需保留，请先在详情页点击「从图床拉回本地」。
                      </span>
                    </p>
                  ) : (
                    <p className="muted small">
                      {isNative
                        ? '确认从 CloudFlare-ImgBed 删除该文件吗？旧分享链接会立即失效，Google Drive 中的原图不受影响。'
                        : '确认从 CloudFlare-ImgBed 删除该文件吗？旧分享链接会立即失效，本地原图不受影响。'}
                    </p>
                  )}

                  {localOffloaded && (
                    <label className={styles.checkboxRow}>
                      <input
                        type="checkbox"
                        checked={confirmDataLoss}
                        disabled={Boolean(busy)}
                        onChange={(e) => setConfirmDataLoss(e.target.checked)}
                      />
                      <span className="small">我已知晓本地原图已清理，确认永久删除图床上的唯一原图</span>
                    </label>
                  )}

                  <label className={styles.checkboxRow}>
                    <input
                      type="checkbox"
                      checked={forceUnlink}
                      disabled={Boolean(busy)}
                      onChange={(e) => setForceUnlink(e.target.checked)}
                    />
                    <span className="small muted">仅解除本地图床关联（不请求远端删除，适用于远端已被手动删除或更换图床实例时）</span>
                  </label>

                  <div className="actions">
                    <button
                      type="button"
                      className="button secondary small"
                      disabled={Boolean(busy)}
                      onClick={() => { setConfirmDeleteOpen(false); setConfirmDataLoss(false); setForceUnlink(false); }}
                    >
                      取消
                    </button>
                    <button
                      type="button"
                      className="button danger small"
                      disabled={Boolean(busy) || (localOffloaded && !confirmDataLoss) || (!forceUnlink && !config?.configured)}
                      onClick={() => void handleDelete()}
                    >
                      <Trash2 size={13} aria-hidden />
                      {busy === 'delete' ? '删除中…' : forceUnlink ? '确认解除关联' : '确认从图床删除'}
                    </button>
                  </div>
                </div>
              )}
            </div>

            {error && <p className="status error" role="alert">{error}</p>}

            <div className="actions">
              <button type="button" className="button secondary" disabled={Boolean(busy)} onClick={onClose}>
                关闭
              </button>
            </div>
          </div>
        )}
      </section>
    </div>
  );

  return typeof document !== 'undefined' ? createPortal(modalNode, document.body) : modalNode;
}
