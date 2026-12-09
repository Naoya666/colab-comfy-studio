import { useCallback, useEffect, useRef, useState } from 'react';
import { createPortal } from 'react-dom';
import {
  Brush,
  Check,
  Contrast,
  Eraser,
  Eye,
  EyeOff,
  Loader2,
  Redo2,
  RotateCcw,
  Undo2,
  X,
} from 'lucide-react';
import { apiMessage } from '../lib/gpu-api';
import { useBodyScrollLock } from '../lib/modal-scroll-lock';
import modalStyles from './MaskEditorModal.module.css';

export type MaskExportMode = 'bw_image' | 'alpha';

export interface MaskEditorModalProps {
  title?: string;
  imageUrl: string;
  existingMaskUrl?: string | null;
  exportMode?: MaskExportMode;
  onClose: () => void;
  onSave: (file: File) => Promise<void> | void;
}

const MAX_UNDO_STEPS = 25;

const PNG_CRC_TABLE = (() => {
  const table = new Uint32Array(256);
  for (let n = 0; n < 256; n += 1) {
    let c = n;
    for (let k = 0; k < 8; k += 1) {
      c = (c & 1) !== 0 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    }
    table[n] = c >>> 0;
  }
  return table;
})();

function pngCrc32(bytes: Uint8Array): number {
  let crc = 0xffffffff;
  for (let i = 0; i < bytes.length; i += 1) {
    crc = PNG_CRC_TABLE[(crc ^ bytes[i]) & 0xff] ^ (crc >>> 8);
  }
  return (crc ^ 0xffffffff) >>> 0;
}

function pngAdler32(bytes: Uint8Array): number {
  let a = 1;
  let b = 0;
  for (let i = 0; i < bytes.length; i += 1) {
    a = (a + bytes[i]) % 65521;
    b = (b + a) % 65521;
  }
  return ((b << 16) | a) >>> 0;
}

function zlibStore(raw: Uint8Array): Uint8Array {
  const maxBlock = 65535;
  const blockCount = Math.max(1, Math.ceil(raw.length / maxBlock));
  const out = new Uint8Array(2 + raw.length + blockCount * 5 + 4);
  out[0] = 0x78;
  out[1] = 0x01;
  let dst = 2;
  let src = 0;
  for (let b = 0; b < blockCount; b += 1) {
    const len = Math.min(maxBlock, raw.length - src);
    const isFinal = b === blockCount - 1 ? 1 : 0;
    out[dst++] = isFinal;
    out[dst++] = len & 0xff;
    out[dst++] = (len >>> 8) & 0xff;
    const nlen = ~len & 0xffff;
    out[dst++] = nlen & 0xff;
    out[dst++] = (nlen >>> 8) & 0xff;
    out.set(raw.subarray(src, src + len), dst);
    dst += len;
    src += len;
  }
  const adler = pngAdler32(raw);
  out[dst++] = (adler >>> 24) & 0xff;
  out[dst++] = (adler >>> 16) & 0xff;
  out[dst++] = (adler >>> 8) & 0xff;
  out[dst++] = adler & 0xff;
  return out;
}

async function zlibDeflate(raw: Uint8Array): Promise<Uint8Array> {
  if (typeof CompressionStream !== 'undefined') {
    try {
      const cs = new CompressionStream('deflate');
      const writer = cs.writable.getWriter();
      const copy = new Uint8Array(raw.byteLength);
      copy.set(raw);
      void writer.write(copy);
      void writer.close();
      const buf = await new Response(cs.readable).arrayBuffer();
      return new Uint8Array(buf);
    } catch {
      /* fallback to stored zlib stream */
    }
  }
  return zlibStore(raw);
}

function makePngChunk(type: string, data: Uint8Array): Uint8Array {
  const out = new Uint8Array(12 + data.length);
  const view = new DataView(out.buffer);
  view.setUint32(0, data.length, false);
  for (let i = 0; i < 4; i += 1) {
    out[4 + i] = type.charCodeAt(i);
  }
  out.set(data, 8);
  const crc = pngCrc32(out.subarray(4, 8 + data.length));
  view.setUint32(8 + data.length, crc, false);
  return out;
}

/**
 * Lossless non-premultiplied RGBA PNG encoder so alpha=0 masked pixels preserve
 * the exact underlying RGB pixels (Canvas 2D toBlob premultiplies RGB to black).
 */
async function encodeRgbaPng(rgba: Uint8ClampedArray, width: number, height: number): Promise<Blob> {
  const rowBytes = width * 4;
  const raw = new Uint8Array((rowBytes + 1) * height);
  for (let y = 0; y < height; y += 1) {
    const dstOff = y * (rowBytes + 1);
    raw[dstOff] = 0; // filter type None
    raw.set(rgba.subarray(y * rowBytes, (y + 1) * rowBytes), dstOff + 1);
  }
  const compressed = await zlibDeflate(raw);
  const ihdr = new Uint8Array(13);
  const ihdrView = new DataView(ihdr.buffer);
  ihdrView.setUint32(0, width, false);
  ihdrView.setUint32(4, height, false);
  ihdr[8] = 8; // bit depth
  ihdr[9] = 6; // color type RGBA
  ihdr[10] = 0;
  ihdr[11] = 0;
  ihdr[12] = 0;

  const sig = new Uint8Array([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]);
  const cIhdr = makePngChunk('IHDR', ihdr);
  const cIdat = makePngChunk('IDAT', compressed);
  const cIend = makePngChunk('IEND', new Uint8Array(0));
  return new Blob([sig.buffer as ArrayBuffer, cIhdr.buffer as ArrayBuffer, cIdat.buffer as ArrayBuffer, cIend.buffer as ArrayBuffer], { type: 'image/png' });
}

function canvasHasPaintedPixels(canvas: HTMLCanvasElement): boolean {
  const ctx = canvas.getContext('2d');
  if (!ctx || canvas.width <= 0 || canvas.height <= 0) return false;
  const data = ctx.getImageData(0, 0, canvas.width, canvas.height).data;
  for (let i = 3; i < data.length; i += 4) {
    if (data[i] > 10) return true;
  }
  return false;
}

export function MaskEditorModal({
  title = '涂抹局部重绘蒙版',
  imageUrl,
  existingMaskUrl = null,
  exportMode = 'bw_image',
  onClose,
  onSave,
}: MaskEditorModalProps) {
  const imgRef = useRef<HTMLImageElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const activePointerIdRef = useRef<number | null>(null);
  const lastPointRef = useRef<{ x: number; y: number } | null>(null);
  const historyRef = useRef<ImageData[]>([]);
  const historyIdxRef = useRef<number>(-1);

  const [tool, setTool] = useState<'brush' | 'eraser'>('brush');
  const [brushSize, setBrushSize] = useState(38);
  const [overlayOpacity, setOverlayOpacity] = useState(0.62);
  const [showOverlay, setShowOverlay] = useState(true);
  const [imgLoaded, setImgLoaded] = useState(false);
  const [maskInitializing, setMaskInitializing] = useState(false);
  const [imgDims, setImgDims] = useState<{ w: number; h: number } | null>(null);
  const [hasPainted, setHasPainted] = useState(false);
  const [canUndo, setCanUndo] = useState(false);
  const [canRedo, setCanRedo] = useState(false);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState('');
  const [cursorPos, setCursorPos] = useState<{ x: number; y: number; visible: boolean }>({
    x: 0,
    y: 0,
    visible: false,
  });

  useBodyScrollLock(true);

  const syncHistoryFlags = useCallback(() => {
    setCanUndo(historyIdxRef.current > 0);
    setCanRedo(historyIdxRef.current >= 0 && historyIdxRef.current < historyRef.current.length - 1);
  }, []);

  const pushSnapshot = useCallback(
    (canvas: HTMLCanvasElement) => {
      const ctx = canvas.getContext('2d');
      if (!ctx || canvas.width <= 0 || canvas.height <= 0) return;
      const snap = ctx.getImageData(0, 0, canvas.width, canvas.height);
      const nextStack = historyRef.current.slice(0, historyIdxRef.current + 1);
      nextStack.push(snap);
      if (nextStack.length > MAX_UNDO_STEPS) {
        nextStack.shift();
      }
      historyRef.current = nextStack;
      historyIdxRef.current = nextStack.length - 1;
      setHasPainted(canvasHasPaintedPixels(canvas));
      syncHistoryFlags();
    },
    [syncHistoryFlags],
  );

  const handleUndo = useCallback(() => {
    const canvas = canvasRef.current;
    const ctx = canvas?.getContext('2d');
    if (!canvas || !ctx || historyIdxRef.current <= 0) return;
    historyIdxRef.current -= 1;
    const snap = historyRef.current[historyIdxRef.current];
    if (snap) {
      ctx.putImageData(snap, 0, 0);
      setHasPainted(canvasHasPaintedPixels(canvas));
    }
    syncHistoryFlags();
  }, [syncHistoryFlags]);

  const handleRedo = useCallback(() => {
    const canvas = canvasRef.current;
    const ctx = canvas?.getContext('2d');
    if (!canvas || !ctx || historyIdxRef.current >= historyRef.current.length - 1) return;
    historyIdxRef.current += 1;
    const snap = historyRef.current[historyIdxRef.current];
    if (snap) {
      ctx.putImageData(snap, 0, 0);
      setHasPainted(canvasHasPaintedPixels(canvas));
    }
    syncHistoryFlags();
  }, [syncHistoryFlags]);

  // Keyboard shortcuts (Esc, Ctrl+Z, Ctrl+Shift+Z, B/E, [/])
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        e.preventDefault();
        if (!saving) onClose();
        return;
      }
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'z') {
        e.preventDefault();
        if (e.shiftKey) handleRedo();
        else handleUndo();
        return;
      }
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'y') {
        e.preventDefault();
        handleRedo();
        return;
      }
      if (e.key === '[') {
        e.preventDefault();
        setBrushSize((s) => Math.max(6, s - 6));
      } else if (e.key === ']') {
        e.preventDefault();
        setBrushSize((s) => Math.min(140, s + 6));
      } else if (e.key.toLowerCase() === 'b' && !e.metaKey && !e.ctrlKey) {
        setTool('brush');
      } else if (e.key.toLowerCase() === 'e' && !e.metaKey && !e.ctrlKey) {
        setTool('eraser');
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [saving, onClose, handleUndo, handleRedo]);

  // Initialize drawing canvas to natural image dimensions + optionally re-load existing mask
  useEffect(() => {
    if (!imgLoaded || !imgRef.current || !canvasRef.current) return;
    const img = imgRef.current;
    const canvas = canvasRef.current;
    const natW = img.naturalWidth || img.width;
    const natH = img.naturalHeight || img.height;
    if (natW <= 0 || natH <= 0) return;

    canvas.width = natW;
    canvas.height = natH;
    setImgDims({ w: natW, h: natH });

    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    ctx.clearRect(0, 0, natW, natH);
    historyRef.current = [];
    historyIdxRef.current = -1;

    let cancelled = false;
    setMaskInitializing(Boolean(existingMaskUrl));

    const finalizeInitial = () => {
      if (cancelled) return;
      setMaskInitializing(false);
      pushSnapshot(canvas);
    };

    if (exportMode === 'alpha' && !existingMaskUrl) {
      // Restore existing alpha mask (alpha < 250 => painted region) from the base image itself
      try {
        const tmp = document.createElement('canvas');
        tmp.width = natW;
        tmp.height = natH;
        const tctx = tmp.getContext('2d');
        if (tctx) {
          tctx.drawImage(img, 0, 0, natW, natH);
          const src = tctx.getImageData(0, 0, natW, natH).data;
          const out = ctx.createImageData(natW, natH);
          let foundAlpha = false;
          for (let i = 0; i < src.length; i += 4) {
            if (src[i + 3] < 250) {
              out.data[i] = 255;
              out.data[i + 1] = 60;
              out.data[i + 2] = 60;
              out.data[i + 3] = 255;
              foundAlpha = true;
            }
          }
          if (foundAlpha) {
            ctx.putImageData(out, 0, 0);
          }
        }
      } catch {
        /* ignore if image lacks alpha or tainted */
      }
      finalizeInitial();
    } else if (existingMaskUrl) {
      // Re-load existing mask PNG (alpha channel in alpha mode, or bright luma in BW mode)
      const maskImg = new Image();
      maskImg.crossOrigin = 'anonymous';
      maskImg.onload = () => {
        if (cancelled) return;
        try {
          const tmp = document.createElement('canvas');
          tmp.width = natW;
          tmp.height = natH;
          const tctx = tmp.getContext('2d');
          if (tctx) {
            tctx.drawImage(maskImg, 0, 0, natW, natH);
            const src = tctx.getImageData(0, 0, natW, natH).data;
            const out = ctx.createImageData(natW, natH);
            for (let i = 0; i < src.length; i += 4) {
              const isMasked =
                exportMode === 'alpha'
                  ? src[i + 3] < 250
                  : ((src[i] + src[i + 1] + src[i + 2]) / 3) > 127 && src[i + 3] > 10;
              if (isMasked) {
                out.data[i] = 255;
                out.data[i + 1] = 60;
                out.data[i + 2] = 60;
                out.data[i + 3] = 255;
              }
            }
            ctx.putImageData(out, 0, 0);
          }
        } catch {
          /* ignore if unreadable */
        }
        finalizeInitial();
      };
      maskImg.onerror = () => finalizeInitial();
      maskImg.src = existingMaskUrl;
    } else {
      finalizeInitial();
    }

    return () => {
      cancelled = true;
    };
  }, [imgLoaded, existingMaskUrl, exportMode, pushSnapshot]);

  const getCoords = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const canvas = canvasRef.current;
    if (!canvas) return { x: 0, y: 0, cssX: 0, cssY: 0, scaleRatio: 1 };
    const rect = canvas.getBoundingClientRect();
    const cssX = e.clientX - rect.left;
    const cssY = e.clientY - rect.top;
    const scaleX = canvas.width / Math.max(1, rect.width);
    const scaleY = canvas.height / Math.max(1, rect.height);
    return {
      x: cssX * scaleX,
      y: cssY * scaleY,
      cssX,
      cssY,
      scaleRatio: (scaleX + scaleY) / 2,
    };
  };

  const paintStroke = (
    ctx: CanvasRenderingContext2D,
    from: { x: number; y: number },
    to: { x: number; y: number },
    radiusPx: number,
    activeTool: 'brush' | 'eraser',
  ) => {
    ctx.save();
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';
    ctx.lineWidth = radiusPx * 2;
    if (activeTool === 'brush') {
      ctx.globalCompositeOperation = 'source-over';
      // Paint solid red on canvas; CSS opacity keeps overlapping strokes completely uniform!
      ctx.strokeStyle = '#ff3c3c';
      ctx.fillStyle = '#ff3c3c';
    } else {
      ctx.globalCompositeOperation = 'destination-out';
      ctx.strokeStyle = '#000000';
      ctx.fillStyle = '#000000';
    }
    ctx.beginPath();
    if (from.x === to.x && from.y === to.y) {
      ctx.arc(to.x, to.y, radiusPx, 0, Math.PI * 2);
      ctx.fill();
    } else {
      ctx.moveTo(from.x, from.y);
      ctx.lineTo(to.x, to.y);
      ctx.stroke();
    }
    ctx.restore();
  };

  const handlePointerDown = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (maskInitializing || saving) return;
    if (e.button !== 0 && e.pointerType === 'mouse') return;
    if (activePointerIdRef.current !== null) return;
    const canvas = canvasRef.current;
    const ctx = canvas?.getContext('2d');
    if (!canvas || !ctx) return;

    e.preventDefault();
    activePointerIdRef.current = e.pointerId;
    e.currentTarget.setPointerCapture?.(e.pointerId);

    const { x, y, cssX, cssY, scaleRatio } = getCoords(e);
    setCursorPos({ x: cssX, y: cssY, visible: true });
    lastPointRef.current = { x, y };
    paintStroke(ctx, { x, y }, { x, y }, (brushSize * scaleRatio) / 2, tool);
    if (tool === 'brush') setHasPainted(true);
  };

  const handlePointerMove = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const { x, y, cssX, cssY, scaleRatio } = getCoords(e);
    setCursorPos({ x: cssX, y: cssY, visible: true });

    if (activePointerIdRef.current !== e.pointerId) return;
    const canvas = canvasRef.current;
    const ctx = canvas?.getContext('2d');
    if (!canvas || !ctx) return;

    e.preventDefault();
    const prev = lastPointRef.current || { x, y };
    paintStroke(ctx, prev, { x, y }, (brushSize * scaleRatio) / 2, tool);
    lastPointRef.current = { x, y };
  };

  const finalizePointerStroke = (pointerId: number, target?: HTMLCanvasElement | null) => {
    if (activePointerIdRef.current !== pointerId) return;
    if (target?.hasPointerCapture?.(pointerId)) {
      target.releasePointerCapture(pointerId);
    }
    activePointerIdRef.current = null;
    lastPointRef.current = null;
    const canvas = canvasRef.current;
    if (canvas) pushSnapshot(canvas);
  };

  const handlePointerUpOrCancel = (e: React.PointerEvent<HTMLCanvasElement>) => {
    finalizePointerStroke(e.pointerId, e.currentTarget);
  };

  const handleLostPointerCapture = (e: React.PointerEvent<HTMLCanvasElement>) => {
    finalizePointerStroke(e.pointerId);
  };

  const handleClear = () => {
    const canvas = canvasRef.current;
    const ctx = canvas?.getContext('2d');
    if (!canvas || !ctx) return;
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    pushSnapshot(canvas);
  };

  const handleInvert = () => {
    const canvas = canvasRef.current;
    const ctx = canvas?.getContext('2d');
    if (!canvas || !ctx || canvas.width <= 0 || canvas.height <= 0) return;
    const imgData = ctx.getImageData(0, 0, canvas.width, canvas.height);
    const data = imgData.data;
    for (let i = 0; i < data.length; i += 4) {
      if (data[i + 3] > 10) {
        data[i] = 0;
        data[i + 1] = 0;
        data[i + 2] = 0;
        data[i + 3] = 0;
      } else {
        data[i] = 255;
        data[i + 1] = 60;
        data[i + 2] = 60;
        data[i + 3] = 255;
      }
    }
    ctx.putImageData(imgData, 0, 0);
    pushSnapshot(canvas);
  };

  const handleExportAndSave = async () => {
    const canvas = canvasRef.current;
    const img = imgRef.current;
    if (!canvas || !img || canvas.width <= 0 || canvas.height <= 0) return;

    setSaving(true);
    setError('');
    try {
      const w = canvas.width;
      const h = canvas.height;
      const drawCtx = canvas.getContext('2d');
      if (!drawCtx) throw new Error('画布上下文不可用');
      const drawData = drawCtx.getImageData(0, 0, w, h).data;

      const exportCanvas = document.createElement('canvas');
      exportCanvas.width = w;
      exportCanvas.height = h;
      const expCtx = exportCanvas.getContext('2d');
      if (!expCtx) throw new Error('导出画布不可用');

      let blob: Blob | null = null;
      if (exportMode === 'alpha') {
        // ComfyUI LoadImage MASK output = 1 - alpha: painted region -> alpha=0, untouched -> alpha=255.
        // Encode directly from non-premultiplied RGBA pixels so RGB under alpha=0 stays lossless!
        expCtx.drawImage(img, 0, 0, w, h);
        const outImg = expCtx.getImageData(0, 0, w, h);
        const out = outImg.data;
        for (let i = 0; i < drawData.length; i += 4) {
          out[i + 3] = drawData[i + 3] > 10 ? 0 : 255;
        }
        blob = await encodeRgbaPng(out, w, h);
      } else {
        // Standard BW mask PNG: painted region -> #FFFFFF, untouched -> #000000
        const outImg = expCtx.createImageData(w, h);
        const out = outImg.data;
        for (let i = 0; i < drawData.length; i += 4) {
          const painted = drawData[i + 3] > 10;
          const v = painted ? 255 : 0;
          out[i] = v;
          out[i + 1] = v;
          out[i + 2] = v;
          out[i + 3] = 255;
        }
        expCtx.putImageData(outImg, 0, 0);
        blob = await new Promise<Blob | null>((resolve) => exportCanvas.toBlob(resolve, 'image/png'));
      }

      if (!blob) throw new Error('导出蒙版 PNG 失败');
      const filename = exportMode === 'alpha' ? `inpaint_alpha_${Date.now()}.png` : `mask_${Date.now()}.png`;
      const file = new File([blob], filename, { type: 'image/png' });
      await onSave(file);
      onClose();
    } catch (cause) {
      setError(apiMessage(cause));
    } finally {
      setSaving(false);
    }
  };

  const modalNode = (
    <div className={modalStyles.backdrop} role="presentation" onClick={() => !saving && onClose()}>
      <section
        className={modalStyles.dialog}
        role="dialog"
        aria-modal="true"
        aria-label={title}
        onClick={(e) => e.stopPropagation()}
      >
        <div className={modalStyles.header}>
          <div className={modalStyles.headerTitle}>
            <Brush size={17} strokeWidth={1.7} aria-hidden />
            <h2>{title}</h2>
            {imgDims && (
              <span className="pill">
                {imgDims.w} × {imgDims.h}
              </span>
            )}
          </div>
          <button
            type="button"
            className="iconButton"
            aria-label="关闭"
            disabled={saving}
            onClick={onClose}
          >
            <X size={17} aria-hidden />
          </button>
        </div>

        <div className={modalStyles.body}>
          <div className={modalStyles.toolbar}>
            <div className={modalStyles.toolGroup}>
              <button
                type="button"
                className={`button small ${tool === 'brush' ? '' : 'secondary'}`}
                title="画笔（快捷键 B）"
                onClick={() => setTool('brush')}
              >
                <Brush size={14} aria-hidden />
                画笔
              </button>
              <button
                type="button"
                className={`button small ${tool === 'eraser' ? '' : 'secondary'}`}
                title="橡皮擦（快捷键 E）"
                onClick={() => setTool('eraser')}
              >
                <Eraser size={14} aria-hidden />
                橡皮
              </button>
              <button
                type="button"
                className="button secondary small"
                disabled={!canUndo}
                title="撤销（Ctrl+Z）"
                onClick={handleUndo}
              >
                <Undo2 size={14} aria-hidden />
                撤销
              </button>
              <button
                type="button"
                className="button secondary small"
                disabled={!canRedo}
                title="重做（Ctrl+Shift+Z）"
                onClick={handleRedo}
              >
                <Redo2 size={14} aria-hidden />
                重做
              </button>
              <button
                type="button"
                className="button secondary small"
                disabled={!imgLoaded}
                title="反选涂抹区与未涂抹区（如涂主体重绘背景）"
                onClick={handleInvert}
              >
                <Contrast size={14} aria-hidden />
                反选
              </button>
              <button
                type="button"
                className="button secondary small"
                disabled={!hasPainted}
                title="清空全部涂抹"
                onClick={handleClear}
              >
                <RotateCcw size={14} aria-hidden />
                清空
              </button>
              <button
                type="button"
                className="button ghost small"
                title={showOverlay ? '隐藏红色蒙版预览' : '显示红色蒙版预览'}
                onClick={() => setShowOverlay((v) => !v)}
              >
                {showOverlay ? <Eye size={14} aria-hidden /> : <EyeOff size={14} aria-hidden />}
              </button>
            </div>

            <div className={modalStyles.toolGroup}>
              <label className={modalStyles.sliderGroup}>
                <span>粗细 {brushSize}px</span>
                <input
                  type="range"
                  min={6}
                  max={140}
                  value={brushSize}
                  onChange={(e) => setBrushSize(Number(e.target.value))}
                />
              </label>
              <label className={modalStyles.sliderGroup} style={{ minWidth: 140 }}>
                <span>透明 {Math.round(overlayOpacity * 100)}%</span>
                <input
                  type="range"
                  min={20}
                  max={95}
                  value={Math.round(overlayOpacity * 100)}
                  onChange={(e) => setOverlayOpacity(Number(e.target.value) / 100)}
                />
              </label>
            </div>
          </div>

          <div className={modalStyles.stageContainer}>
            <div className={modalStyles.canvasWrap}>
              <img
                ref={imgRef}
                src={imageUrl}
                alt="待重绘原图"
                crossOrigin="anonymous"
                className={modalStyles.baseImage}
                onLoad={() => {
                  setError('');
                  setImgLoaded(true);
                }}
                onError={() => setError('无法加载底图，请确认原生 ComfyUI 实例在线或重新上传原图。')}
              />
              <canvas
                ref={canvasRef}
                className={modalStyles.drawCanvas}
                style={{ opacity: showOverlay ? overlayOpacity : 0 }}
                onPointerDown={handlePointerDown}
                onPointerMove={handlePointerMove}
                onPointerUp={handlePointerUpOrCancel}
                onPointerCancel={handlePointerUpOrCancel}
                onLostPointerCapture={handleLostPointerCapture}
                onPointerLeave={() => setCursorPos((prev) => ({ ...prev, visible: false }))}
              />
              {cursorPos.visible && (
                <span
                  className={modalStyles.brushCursor}
                  data-mode={tool}
                  style={{
                    left: cursorPos.x,
                    top: cursorPos.y,
                    width: brushSize,
                    height: brushSize,
                  }}
                />
              )}
            </div>
          </div>

          <p className="muted small" style={{ margin: 0 }}>
            {exportMode === 'alpha'
              ? '用红色画笔涂抹需要重绘的区域；保存后将自动写入原图 Alpha 通道（ComfyUI 原生 MASK 端口）并上传。快捷键：B 画笔 / E 橡皮 / [ ] 调粗细 / Ctrl+Z 撤销。'
              : '用红色画笔涂抹需要局部修复或重绘的区域；保存后自动导出黑白蒙版 PNG（白=重绘，黑=保留）并上传至当前蒙版槽位。快捷键：B 画笔 / E 橡皮 / [ ] 调粗细 / Ctrl+Z 撤销。'}
          </p>

          {error && (
            <p className="status error" role="alert" style={{ margin: 0 }}>
              {error}
            </p>
          )}
        </div>

        <div className={modalStyles.footer}>
          <span className="muted small">
            {hasPainted ? '已涂抹重绘区域，可随时反选或撤销' : '尚未涂抹任何区域'}
          </span>
          <div className="actions" style={{ gap: 8 }}>
            <button type="button" className="button secondary" disabled={saving} onClick={onClose}>
              取消
            </button>
            <button
              type="button"
              className="button"
              disabled={saving || !imgLoaded || !hasPainted}
              onClick={() => void handleExportAndSave()}
            >
              {saving ? (
                <>
                  <Loader2 size={14} className={modalStyles.spin} aria-hidden />
                  正在生成并上传…
                </>
              ) : (
                <>
                  <Check size={15} aria-hidden />
                  完成并应用蒙版
                </>
              )}
            </button>
          </div>
        </div>
      </section>
    </div>
  );

  return createPortal(modalNode, document.body);
}
