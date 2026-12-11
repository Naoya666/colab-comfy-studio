import { useEffect, useState } from 'react';
import { createPortal } from 'react-dom';
import { X } from 'lucide-react';
import { nativeWorkflowCoverUrl } from '../lib/native-workflows-api';
import { useBodyScrollLock } from '../lib/modal-scroll-lock';
import styles from '../gpu.module.css';

export interface WorkflowCoverLightboxProps {
  coverAssetId: string | null | undefined;
  title?: string;
  onClose: () => void;
}

export function WorkflowCoverLightbox({
  coverAssetId,
  title,
  onClose,
}: WorkflowCoverLightboxProps) {
  const [fallbackThumb, setFallbackThumb] = useState(false);

  useEffect(() => {
    setFallbackThumb(false);
  }, [coverAssetId]);

  useBodyScrollLock(Boolean(coverAssetId));

  useEffect(() => {
    if (!coverAssetId) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        e.stopPropagation();
        onClose();
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [coverAssetId, onClose]);

  if (!coverAssetId) return null;

  const fullUrl = nativeWorkflowCoverUrl(coverAssetId, false);
  const thumbUrl = nativeWorkflowCoverUrl(coverAssetId, true);
  const src = (fallbackThumb ? thumbUrl : fullUrl) || thumbUrl;
  if (!src) return null;

  const heading = title ? `${title} · 封面预览` : '工作流封面预览';

  const node = (
    <div
      className={styles.dialogBackdrop}
      style={{ zIndex: 85, alignItems: 'center', padding: 16 }}
      role="presentation"
      onClick={onClose}
    >
      <div
        className={styles.dialog}
        style={{
          maxWidth: 'min(760px, 100%)',
          borderRadius: 16,
          borderBottom: '1px solid var(--line-strong)',
          gap: 10,
        }}
        role="dialog"
        aria-modal="true"
        aria-label={heading}
        onClick={(e) => e.stopPropagation()}
      >
        <div className={styles.cardHead}>
          <h2 style={{ overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
            {heading}
          </h2>
          <button type="button" className="iconButton" aria-label="关闭" onClick={onClose}>
            <X size={16} aria-hidden />
          </button>
        </div>
        <img
          src={src}
          alt={heading}
          style={{
            width: '100%',
            maxHeight: '78dvh',
            objectFit: 'contain',
            borderRadius: 10,
            display: 'block',
            background: 'var(--bg)',
          }}
          onError={() => {
            if (!fallbackThumb && thumbUrl && src !== thumbUrl) {
              setFallbackThumb(true);
            }
          }}
        />
      </div>
    </div>
  );

  return typeof document !== 'undefined' ? createPortal(node, document.body) : node;
}
