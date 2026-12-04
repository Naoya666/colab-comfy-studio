import { useEffect, useRef, useState } from 'react';
import { Check, ChevronDown, ImagePlus, ScanText } from 'lucide-react';
import {
  imageActionButtonLabel,
  isReversibleImageMime,
  type ImageActionMode,
} from '../lib/reference-action-prefs';
import styles from '../gpu.module.css';

const MENU_ESTIMATED_HEIGHT = 136;
const MENU_ESTIMATED_WIDTH = 260;

export function ImageActionSplitButton({
  itemKey,
  mime,
  mode,
  onModeChange,
  onUseReference,
  onUseReverse,
  disabled = false,
  disabledTitle,
  busy = false,
  busyMode,
  referenceSupported = true,
  placement = 'auto',
}: {
  itemKey: string;
  mime?: string | null;
  mode: ImageActionMode;
  onModeChange: (next: ImageActionMode) => void;
  onUseReference: () => void | Promise<void>;
  onUseReverse?: () => void | Promise<void>;
  disabled?: boolean;
  disabledTitle?: string;
  busy?: boolean;
  busyMode?: ImageActionMode | null;
  referenceSupported?: boolean;
  placement?: 'down' | 'auto';
}) {
  const [open, setOpen] = useState(false);
  const [openUp, setOpenUp] = useState(false);
  const [alignRight, setAlignRight] = useState(false);
  const wrapRef = useRef<HTMLDivElement>(null);

  const canReverse = Boolean(onUseReverse) && isReversibleImageMime(mime);
  const effectiveMode: ImageActionMode = canReverse ? mode : 'reference';
  const effectiveDisabled = disabled || busy;

  useEffect(() => {
    setOpen(false);
  }, [itemKey, placement, effectiveDisabled]);

  useEffect(() => {
    if (!open) return;
    function onPointerDown(event: PointerEvent) {
      if (wrapRef.current && !wrapRef.current.contains(event.target as Node)) {
        setOpen(false);
      }
    }
    function onKeyDown(event: KeyboardEvent) {
      if (event.key === 'Escape') {
        event.preventDefault();
        event.stopPropagation();
        setOpen(false);
      }
    }
    document.addEventListener('pointerdown', onPointerDown);
    window.addEventListener('keydown', onKeyDown, true);
    return () => {
      document.removeEventListener('pointerdown', onPointerDown);
      window.removeEventListener('keydown', onKeyDown, true);
    };
  }, [open]);

  if (!canReverse) {
    return (
      <button
        type="button"
        className="button secondary small"
        disabled={effectiveDisabled}
        title={disabled ? disabledTitle : (referenceSupported ? '填入当前创作工作流的参考素材槽位' : '当前工作流不支持图片输入，点击查看提示')}
        onClick={() => void onUseReference()}
      >
        <ImagePlus size={14} strokeWidth={1.6} aria-hidden />
        {imageActionButtonLabel('reference', { busy })}
      </button>
    );
  }

  function toggleMenu() {
    if (effectiveDisabled) return;
    if (!open && wrapRef.current) {
      const rect = wrapRef.current.getBoundingClientRect();
      const boundsEl = wrapRef.current.closest('section, [role="dialog"]');
      const bounds = boundsEl?.getBoundingClientRect();
      const containerTop = bounds ? Math.max(0, bounds.top) : 0;
      const containerBottom = bounds ? Math.min(window.innerHeight, bounds.bottom) : window.innerHeight;
      const containerLeft = bounds ? Math.max(0, bounds.left) : 0;
      const containerRight = bounds ? Math.min(window.innerWidth, bounds.right) : window.innerWidth;

      const spaceBelow = containerBottom - rect.bottom;
      const spaceAbove = rect.top - containerTop;
      setOpenUp(placement === 'auto' && spaceBelow < MENU_ESTIMATED_HEIGHT && spaceAbove > spaceBelow);

      const overflowsRight = rect.left + MENU_ESTIMATED_WIDTH > containerRight - 8;
      const fitsRightAligned = rect.right - MENU_ESTIMATED_WIDTH >= containerLeft + 8;
      setAlignRight(overflowsRight && fitsRightAligned);
    }
    setOpen((curr) => !curr);
  }

  function trigger(next: ImageActionMode, persist: boolean) {
    if (effectiveDisabled) return;
    if (persist) onModeChange(next);
    setOpen(false);
    if (next === 'reverse' && onUseReverse) {
      void onUseReverse();
    } else {
      void onUseReference();
    }
  }

  const labelMode = busy && busyMode ? busyMode : effectiveMode;
  const primaryTitle = disabled
    ? disabledTitle
    : effectiveMode === 'reverse'
      ? '直接打开图片反推界面并自动载入此图'
      : referenceSupported
        ? '填入当前创作工作流的参考素材槽位'
        : '当前工作流不支持图片输入，点击查看提示（可点右侧箭头切换为「用作反推图」）';

  return (
    <div ref={wrapRef} className={styles.splitDownload} data-open={open}>
      <button
        type="button"
        className={`button secondary small ${styles.splitDownloadMain}`}
        disabled={effectiveDisabled}
        title={primaryTitle}
        onClick={() => trigger(effectiveMode, false)}
      >
        {labelMode === 'reverse'
          ? <ScanText size={14} strokeWidth={1.6} aria-hidden />
          : <ImagePlus size={14} strokeWidth={1.6} aria-hidden />}
        {imageActionButtonLabel(labelMode, { busy })}
      </button>
      <button
        type="button"
        className={`button secondary small ${styles.splitDownloadToggle}`}
        disabled={effectiveDisabled}
        aria-label="选择图片用途"
        aria-haspopup="menu"
        aria-expanded={open}
        title={disabled ? disabledTitle : '切换为用作参考图或用作反推图（记住本次选择）'}
        onClick={toggleMenu}
      >
        <ChevronDown size={14} strokeWidth={1.8} aria-hidden />
      </button>

      {open && (
        <div
          className={styles.splitDownloadMenu}
          role="menu"
          aria-label="图片用途"
          data-up={openUp ? 'true' : 'false'}
          data-align={alignRight ? 'right' : 'left'}
        >
          <button
            type="button"
            role="menuitemradio"
            aria-checked={effectiveMode === 'reference'}
            className={styles.splitDownloadOption}
            data-active={effectiveMode === 'reference'}
            onClick={() => trigger('reference', true)}
          >
            <span className={styles.splitDownloadOptionBody}>
              <strong>用作参考图</strong>
              <small>
                {referenceSupported
                  ? '填入当前创作工作流的参考素材槽位'
                  : '当前工作流不支持图片输入'}
              </small>
            </span>
            <span className={styles.splitDownloadCheck} aria-hidden>
              {effectiveMode === 'reference' && <Check size={14} strokeWidth={2.2} />}
            </span>
          </button>
          <button
            type="button"
            role="menuitemradio"
            aria-checked={effectiveMode === 'reverse'}
            className={styles.splitDownloadOption}
            data-active={effectiveMode === 'reverse'}
            onClick={() => trigger('reverse', true)}
          >
            <span className={styles.splitDownloadOptionBody}>
              <strong>用作反推图</strong>
              <small>直接进入图片反推界面并载入此图</small>
            </span>
            <span className={styles.splitDownloadCheck} aria-hidden>
              {effectiveMode === 'reverse' && <Check size={14} strokeWidth={2.2} />}
            </span>
          </button>
        </div>
      )}
    </div>
  );
}
