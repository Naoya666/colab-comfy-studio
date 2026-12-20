import { useEffect, useRef, useState } from 'react';
import { FolderOpen, Image as ImageIcon, ImageUp, Link2, Loader2, RefreshCw, Sparkles, X } from 'lucide-react';
import {
  isCoveredByOtherModal,
  isEditableTarget,
  resolveImageClipboardPaste,
  type FileDropSource,
} from '../lib/clipboard-paste';
import { assetUrl, type GalleryAsset } from '../lib/gpu-api';
import type { ReverseStage } from '../lib/reverse-api';
import styles from '../gpu.module.css';

type SecondaryMode = 'none' | 'url' | 'gallery';

export interface ImageSourceMeta {
  kind: 'upload' | 'url' | 'asset' | 'reference';
  label: string;
}

export interface ImageSourceDropzoneProps {
  stage: ReverseStage | null;
  sourceMeta: ImageSourceMeta | null;
  busy?: boolean;
  busyLabel?: string;
  assetsLoading?: boolean;
  assets: GalleryAsset[] | null;
  referenceId?: string;
  pasteEnabled?: boolean;
  onSelectFile: (file: File, meta?: { source?: FileDropSource }) => void | Promise<void>;
  onSubmitUrl: (url: string) => boolean | void | Promise<boolean | void>;
  onOpenGallery: () => void | Promise<void>;
  onSelectAsset: (assetId: string, label?: string) => void | Promise<void>;
  onSelectReference?: () => void | Promise<void>;
  onReadEmbedded?: () => void;
  onClearError?: () => void;
}

export function ImageSourceDropzone({
  stage,
  sourceMeta,
  busy = false,
  busyLabel = '正在加载图片…',
  assetsLoading = false,
  assets,
  referenceId,
  pasteEnabled = true,
  onSelectFile,
  onSubmitUrl,
  onOpenGallery,
  onSelectAsset,
  onSelectReference,
  onReadEmbedded,
  onClearError,
}: ImageSourceDropzoneProps) {
  const containerRef = useRef<HTMLDivElement>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);
  const urlInputRef = useRef<HTMLInputElement>(null);
  const [dragActive, setDragActive] = useState(false);
  const [mode, setMode] = useState<SecondaryMode>('none');
  const [urlText, setUrlText] = useState('');
  const [replacing, setReplacing] = useState(false);

  const showDropzone = !stage || replacing;

  async function handleFile(file: File, source: FileDropSource = 'picker') {
    await onSelectFile(file, { source });
    setReplacing(false);
    setMode('none');
  }

  async function handleUrlValue(rawUrl: string) {
    const trimmed = rawUrl.trim();
    if (busy || !trimmed) return;
    const ok = await onSubmitUrl(trimmed);
    if (ok !== false) {
      setUrlText('');
      setMode('none');
      setReplacing(false);
    }
  }

  async function handleUrlSubmit(event: React.FormEvent) {
    event.preventDefault();
    await handleUrlValue(urlText);
  }

  function clearUrl() {
    if (busy) return;
    setUrlText('');
    onClearError?.();
    urlInputRef.current?.focus();
  }

  const handlersRef = useRef({ busy, handleFile, handleUrlValue });
  handlersRef.current = { busy, handleFile, handleUrlValue };

  useEffect(() => {
    if (!pasteEnabled) return;
    const handleWindowPaste = (event: ClipboardEvent) => {
      const current = handlersRef.current;
      if (current.busy) return;
      if (isCoveredByOtherModal(containerRef.current)) return;

      const target = event.target || (typeof document !== 'undefined' ? document.activeElement : null);
      const host = containerRef.current?.closest('dialog[open], [aria-modal="true"]') || containerRef.current;
      const insideHost = Boolean(
        host
        && typeof Node !== 'undefined'
        && target instanceof Node
        && host.contains(target),
      );
      const action = resolveImageClipboardPaste(event.clipboardData, {
        targetIsEditable: isEditableTarget(target),
        allowFileWhenEditable: insideHost,
      });
      if (action.kind === 'ignore') return;

      event.preventDefault();
      event.stopPropagation();
      if (action.kind === 'image') {
        void current.handleFile(action.file, 'paste');
      } else if (action.kind === 'url') {
        void current.handleUrlValue(action.url);
      }
    };

    window.addEventListener('paste', handleWindowPaste, true);
    return () => window.removeEventListener('paste', handleWindowPaste, true);
  }, [pasteEnabled]);

  async function toggleGallery() {
    if (mode === 'gallery') {
      setMode('none');
      return;
    }
    setMode('gallery');
    await onOpenGallery();
  }

  return (
    <div ref={containerRef} className={styles.stack}>
      <input
        ref={fileInputRef}
        type="file"
        hidden
        accept="image/png,image/jpeg,image/webp,image/gif,image/bmp"
        onChange={(event) => {
          const file = event.currentTarget.files?.[0];
          event.currentTarget.value = '';
          if (file) void handleFile(file, 'picker');
        }}
      />

      {stage && !replacing && (
        <section
          className={`${styles.reverseCompactPreview} ${dragActive ? styles.dropActive : ''}`}
          aria-label="已选反推图片"
          onDragEnter={(event) => {
            event.preventDefault();
            setDragActive(true);
          }}
          onDragOver={(event) => {
            event.preventDefault();
            setDragActive(true);
          }}
          onDragLeave={(event) => {
            if (!event.currentTarget.contains(event.relatedTarget as Node | null)) {
              setDragActive(false);
            }
          }}
          onDrop={(event) => {
            event.preventDefault();
            setDragActive(false);
            const file = event.dataTransfer.files?.[0];
            if (file) void handleFile(file, 'drop');
          }}
        >
          <img className={styles.reverseCompactThumb} src={stage.thumbnail} alt="反推图片预览" />
          <div className={styles.reverseCompactInfo}>
            <div className={styles.reverseCompactMeta}>
              <span className="pill">{sourceMeta?.label || '已选图片'}</span>
              <span className="muted small">{stage.orig_width} × {stage.orig_height}</span>
            </div>
            {stage.embedded_prompt.detected ? (
              <div className={styles.reverseEmbeddedInline}>
                <span className="small"><Sparkles size={13} aria-hidden /> 检测到 PNG 内嵌提示词</span>
                {onReadEmbedded && (
                  <button
                    type="button"
                    className="button secondary small"
                    disabled={busy}
                    onClick={onReadEmbedded}
                  >
                    免费直读
                  </button>
                )}
              </div>
            ) : (
              <span className="muted small">可直接拖入新图片或 Ctrl+V 粘贴替换</span>
            )}
          </div>
          <div className={styles.reverseCompactActions}>
            <button
              type="button"
              className="button secondary small"
              disabled={busy}
              onClick={() => setReplacing(true)}
            >
              <RefreshCw size={13} aria-hidden />
              更换图片
            </button>
          </div>
        </section>
      )}

      {showDropzone && (
        <>
          <div
            className={`${styles.depDropzone} ${dragActive ? styles.dropActive : ''}`}
            onDragEnter={(event) => {
              event.preventDefault();
              setDragActive(true);
            }}
            onDragOver={(event) => {
              event.preventDefault();
              setDragActive(true);
            }}
            onDragLeave={(event) => {
              if (!event.currentTarget.contains(event.relatedTarget as Node | null)) {
                setDragActive(false);
              }
            }}
            onDrop={(event) => {
              event.preventDefault();
              setDragActive(false);
              const file = event.dataTransfer.files?.[0];
              if (file) void handleFile(file, 'drop');
            }}
          >
            <ImageUp size={20} strokeWidth={1.6} aria-hidden />
            <strong>拖入、粘贴或选择需要反推的图片</strong>
            <span className="muted small">支持 PNG / JPG / WebP / GIF / BMP · 最大 20 MiB · 支持 Ctrl+V / ⌘V 直接粘贴</span>
            <div className="actions">
              <button
                type="button"
                className="button small"
                disabled={busy}
                onClick={() => fileInputRef.current?.click()}
              >
                {busy ? <><Loader2 size={13} className={styles.spin} aria-hidden /> {busyLabel}</> : '选择本地图片'}
              </button>
              <button
                type="button"
                className="button secondary small"
                disabled={busy}
                aria-expanded={mode === 'url'}
                onClick={() => setMode((curr) => (curr === 'url' ? 'none' : 'url'))}
              >
                <Link2 size={13} aria-hidden />
                {mode === 'url' ? '收起 URL 输入' : '从 URL 导入'}
              </button>
              <button
                type="button"
                className="button secondary small"
                disabled={busy}
                aria-expanded={mode === 'gallery'}
                onClick={() => void toggleGallery()}
              >
                <FolderOpen size={13} aria-hidden />
                {mode === 'gallery' ? '收起作品库' : '从作品库选图'}
              </button>
              {referenceId && onSelectReference && (
                <button
                  type="button"
                  className="button secondary small"
                  disabled={busy}
                  onClick={async () => {
                    await onSelectReference();
                    setReplacing(false);
                    setMode('none');
                  }}
                >
                  <ImageIcon size={13} aria-hidden />
                  使用当前参考图
                </button>
              )}
              {stage && replacing && (
                <button
                  type="button"
                  className="button ghost small"
                  disabled={busy}
                  onClick={() => {
                    setReplacing(false);
                    setMode('none');
                  }}
                >
                  取消更换
                </button>
              )}
            </div>
          </div>

          {mode === 'url' && (
            <div className={styles.depSubPanel}>
              <form className={`${styles.depInlineUrlForm} ${styles.wfImportUrlRow}`} onSubmit={(e) => void handleUrlSubmit(e)}>
                <div className={styles.depInlineUrlField} data-disabled={busy ? 'true' : undefined}>
                  <input
                    ref={urlInputRef}
                    type="url"
                    inputMode="url"
                    autoFocus
                    aria-label="图片 URL"
                    placeholder="https:// 图片直链地址"
                    value={urlText}
                    disabled={busy}
                    onChange={(e) => setUrlText(e.target.value)}
                    onKeyDown={(e) => {
                      if (e.key === 'Escape' && urlText && !busy) {
                        e.preventDefault();
                        e.stopPropagation();
                        clearUrl();
                      }
                    }}
                  />
                  {urlText.length > 0 && !busy && (
                    <button
                      type="button"
                      className={styles.depInlineUrlClear}
                      aria-label="清空链接"
                      title="清空链接"
                      onClick={clearUrl}
                    >
                      <X size={14} aria-hidden />
                    </button>
                  )}
                </div>
                <button
                  type="submit"
                  className="button small"
                  disabled={busy || !urlText.trim()}
                >
                  {busy ? <><Loader2 size={13} className={styles.spin} aria-hidden /> 加载中…</> : '加载 URL'}
                </button>
              </form>
              <span className="muted small">
                由服务端安全拉取并剥离元数据，原图用完即销毁且不进入作品库。
              </span>
            </div>
          )}

          {mode === 'gallery' && (
            <div className={styles.depSubPanel}>
              <div className={styles.reverseAssets}>
                {assetsLoading && <p role="status" className="small muted">正在读取作品库…</p>}
                {!assetsLoading && assets?.length === 0 && <p className="muted small">作品库暂无图片</p>}
                {assets?.map((asset) => (
                  <button
                    type="button"
                    key={asset.id}
                    disabled={busy}
                    className="button secondary small"
                    onClick={async () => {
                      await onSelectAsset(asset.id, asset.filename || asset.id);
                      setReplacing(false);
                      setMode('none');
                    }}
                  >
                    <img src={assetUrl(asset, true)} alt="" loading="lazy" />
                    <span>{asset.filename || asset.id}</span>
                  </button>
                ))}
              </div>
            </div>
          )}
        </>
      )}

      {busy && <p role="status" className="muted small">{busyLabel}</p>}
      <p className="muted small">原图用完即销毁且不进入作品库，任务仅保留反推结果与低清缩略图（清理任务记录时同步删除）。</p>
    </div>
  );
}
