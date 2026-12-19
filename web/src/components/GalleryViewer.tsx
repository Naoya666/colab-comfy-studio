import { Fragment, useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  ArrowUpRight, ChevronLeft, ChevronRight, Cloud, CloudDownload, Copy, Download, FileCode2, FolderInput, Grid2x2, Image as ImageIcon, Maximize2, Minimize2, RotateCcw, Sparkles, Star, Trash2, ZoomIn, ZoomOut,
} from 'lucide-react';
import {
  apiMessage, assetUrl, fetchNativeOutputBytes, pullAssetFromImgBedToLocal,
  type GalleryAsset, type GpuJob, type GpuWorkflow, type NativeOutputAsset,
} from '../lib/gpu-api';
import {
  DEFAULT_DRIVE_DELETE_MODE,
  offloadSingleNativeOutput,
  restoreNativeOutputToDrive,
  type DriveDeleteMode,
} from '../lib/drive-storage';
import { extractPromptText } from '../lib/create-runtime-prefs';
import {
  loadImageDownloadMode,
  saveImageDownloadMode,
  type ImageDownloadMode,
} from '../lib/download-prefs';
import type { ImageActionMode } from '../lib/reference-action-prefs';
import { describeEncryptionBadge } from '../lib/drive-encryption-api';
import { formatImgBedFullPath } from '../lib/imgbed';
import { formatInstanceTime } from '../lib/instance-time';
import { paramRows, promptCompositionRows } from '../lib/job-detail-copy';
import { useBodyScrollLock } from '../lib/modal-scroll-lock';
import { bytesLabel } from '../lib/model-library';
import { extractPng, MAX_IMAGE, type ExtractedWorkflow } from '../lib/png-workflow';
import {
  extractMossLayoutFromExtractedPng,
  isMossWorkflowMeta,
  type MossLayoutLaunchRequest,
} from '../lib/moss-layout';
import type { PendingWorkflowDependencyInspect } from '../lib/model-library';
import type { PendingNativeWorkflowImport } from '../lib/native-workflows-api';
import { WorkflowInspectModal } from './WorkflowInspectModal';
import { GalleryDownloadButton } from './GalleryDownloadButton';
import { ImageActionSplitButton } from './ImageActionSplitButton';
import { ConfirmDialog, type ToastItem } from './Feedback';
import { JsonCodeBlock } from './JsonCodeBlock';
import { ImgBedAssetModal } from './ImgBedAssetModal';
import {
  computeNativeScale,
  IDENTITY_TRANSFORM,
  MAX_ZOOM,
  MIN_ZOOM,
  panBy,
  toggleDoubleClickZoom,
  zoomAtPoint,
  ZOOM_STEP_FACTOR,
  type Size2D,
  type ViewTransform,
} from '../lib/viewer-zoom';
import { workflowTitle } from '../lib/workflow-copy';
import styles from '../gpu.module.css';

export type ViewerItem =
  | { kind: 'studio'; asset: GalleryAsset }
  | { kind: 'native'; asset: NativeOutputAsset };

export function GalleryViewer({
  item,
  workflows = [],
  navCount,
  navIndex,
  nextPreviewUrl = null,
  navBusy = false,
  inlineViewer,
  viewerJob,
  viewerJobError,
  error,
  importingRef,
  nativeActionBusyMode,
  imageActionMode = 'reference',
  onImageActionModeChange,
  referenceSupported = true,
  upscaleAvailable = false,
  onStep,
  onClose,
  onError,
  onToast,
  onOpenJob,
  onFavoriteStudio,
  onReuseStudio,
  onUseStudioAsReference,
  onUseStudioForUpscale,
  onUseStudioForReverse,
  onSendStudioToLlmAssistant,
  activePresetName,
  onSetStudioAsPresetCover,
  onSetStudioAsWorkflowCover,
  onPickNativeWorkflowCover,
  onQuickSetNativeWorkflowCover,
  onFilterNativeByWorkflow,
  onMoveStudio,
  onDeleteStudio,
  onStudioAssetUpdated,
  onFavoriteNative,
  onNativeAssetUpdated,
  onImportNativeReference,
  onUpscaleNativeOutput,
  onReverseNativeOutput,
  onImportWorkflowBundle,
  onImportNativeWorkflow,
  onBindNativeWorkflowApi,
  onInspectWorkflowModels,
  onEditMossLayout,
  onDeleteNative,
}: {
  item: ViewerItem;
  workflows?: GpuWorkflow[];
  navCount: number;
  navIndex: number;
  nextPreviewUrl?: string | null;
  navBusy?: boolean;
  inlineViewer: boolean;
  viewerJob: GpuJob | null;
  viewerJobError: string;
  error: string;
  importingRef?: boolean;
  nativeActionBusyMode?: ImageActionMode | null;
  imageActionMode?: ImageActionMode;
  onImageActionModeChange?: (next: ImageActionMode) => void;
  referenceSupported?: boolean;
  upscaleAvailable?: boolean;
  onStep: (delta: number) => void;
  onClose: () => void;
  onError: (msg: string) => void;
  onToast: (message: string, tone?: ToastItem['tone']) => void;
  onOpenJob?: (jobId: string) => void;
  onFavoriteStudio?: (asset: GalleryAsset) => void;
  onReuseStudio?: (asset: GalleryAsset) => void;
  onUseStudioAsReference?: (asset: GalleryAsset) => void;
  onUseStudioForUpscale?: (asset: GalleryAsset) => void;
  onUseStudioForReverse?: (asset: GalleryAsset) => void;
  onSendStudioToLlmAssistant?: (asset: GalleryAsset) => void;
  activePresetName?: string;
  onSetStudioAsPresetCover?: (asset: GalleryAsset) => void;
  onSetStudioAsWorkflowCover?: (asset: GalleryAsset, workflowKey: string) => void;
  onPickNativeWorkflowCover?: (asset: NativeOutputAsset) => void;
  onQuickSetNativeWorkflowCover?: (asset: NativeOutputAsset, workflowKey: string, workflowTitle?: string | null) => void;
  onFilterNativeByWorkflow?: (workflowKey: string) => void;
  onMoveStudio?: (asset: GalleryAsset) => void;
  onDeleteStudio?: (asset: GalleryAsset) => void;
  onStudioAssetUpdated?: (asset: GalleryAsset) => void;
  onFavoriteNative?: (asset: NativeOutputAsset) => void;
  onNativeAssetUpdated?: (
    asset: NativeOutputAsset,
    opts?: { previousId?: string; refreshGallery?: boolean },
  ) => void;
  onImportNativeReference?: (asset: NativeOutputAsset) => Promise<void>;
  onUpscaleNativeOutput?: (asset: NativeOutputAsset) => Promise<void>;
  onReverseNativeOutput?: (asset: NativeOutputAsset) => Promise<void>;
  onImportWorkflowBundle?: (bundleJson: string) => Promise<void>;
  onImportNativeWorkflow?: (payload: PendingNativeWorkflowImport) => void;
  onBindNativeWorkflowApi?: (payload: {
    asset: NativeOutputAsset;
    apiGraph: Record<string, unknown>;
    label: string;
  }) => void;
  onInspectWorkflowModels?: (handoff: PendingWorkflowDependencyInspect) => void;
  onEditMossLayout?: (payload: MossLayoutLaunchRequest) => void;
  onDeleteNative?: (asset: NativeOutputAsset) => void;
}) {
  const [extracting, setExtracting] = useState(false);
  const [openingMossLayout, setOpeningMossLayout] = useState(false);
  const [extracted, setExtracted] = useState<ExtractedWorkflow | null>(null);
  const [extractError, setExtractError] = useState('');
  const [importingDraft, setImportingDraft] = useState(false);
  const [imgbedModalOpen, setImgbedModalOpen] = useState(false);
  const [pullingLocal, setPullingLocal] = useState(false);
  const [restoringDrive, setRestoringDrive] = useState(false);
  const [offloadModalOpen, setOffloadModalOpen] = useState(false);
  const [offloadDeleteMode, setOffloadDeleteMode] = useState<DriveDeleteMode>(DEFAULT_DRIVE_DELETE_MODE);
  const [offloadAllowStripped, setOffloadAllowStripped] = useState(false);
  const [offloadingDrive, setOffloadingDrive] = useState(false);
  const [downloadMode, setDownloadMode] = useState<ImageDownloadMode>(() => loadImageDownloadMode());
  const [showOriginal, setShowOriginal] = useState(false);
  const [previewFailed, setPreviewFailed] = useState(false);
  const [loadingOriginal, setLoadingOriginal] = useState(false);
  const [isFullscreen, setIsFullscreen] = useState(false);
  const [lightbox, setLightbox] = useState(false);
  const [view, setView] = useState<ViewTransform>(IDENTITY_TRANSFORM);
  const [dragging, setDragging] = useState(false);
  const [smoothTransform, setSmoothTransform] = useState(false);
  const [naturalSize, setNaturalSize] = useState<Size2D>({ width: 0, height: 0 });
  const [stageSize, setStageSize] = useState<Size2D>({ width: 0, height: 0 });
  const headRef = useRef<HTMLDivElement>(null);
  const stageRef = useRef<HTMLDivElement>(null);
  const imgRef = useRef<HTMLImageElement>(null);
  const pointersRef = useRef<Map<number, { x: number; y: number }>>(new Map());
  const pinchRef = useRef<{ dist: number; scale: number; midX: number; midY: number } | null>(null);
  const pointerStartRef = useRef<{ id: number; x: number; y: number; moved: boolean } | null>(null);
  const lastTapRef = useRef<{ time: number; x: number; y: number } | null>(null);
  const moveRafRef = useRef<number | null>(null);
  const pendingPanRef = useRef<{ dx: number; dy: number }>({ dx: 0, dy: 0 });
  const pendingPinchRef = useRef<{ dx: number; dy: number; targetScale: number; anchorX: number; anchorY: number } | null>(null);

  useEffect(() => () => {
    if (moveRafRef.current !== null) {
      window.cancelAnimationFrame(moveRafRef.current);
      moveRafRef.current = null;
    }
  }, []);

  const assetId = item.asset.id;
  const mime = item.asset.mime || '';
  const isImage = mime.startsWith('image/');
  const isExpanded = isFullscreen || lightbox;
  const canZoom = isExpanded && isImage;

  useBodyScrollLock(lightbox);

  useEffect(() => {
    const panel = headRef.current?.closest('section') ?? null;
    if (!panel) return;
    if (lightbox) {
      panel.dataset.lightbox = 'true';
    } else {
      delete panel.dataset.lightbox;
    }
    return () => {
      delete panel.dataset.lightbox;
    };
  }, [lightbox]);

  useEffect(() => {
    function syncFullscreen() {
      const panel = headRef.current?.closest('section') ?? null;
      const active = Boolean(panel && document.fullscreenElement === panel);
      setIsFullscreen(active);
      if (!active) {
        setView(IDENTITY_TRANSFORM);
        setDragging(false);
        setSmoothTransform(false);
        pointersRef.current.clear();
        pinchRef.current = null;
        pointerStartRef.current = null;
        lastTapRef.current = null;
      }
    }
    syncFullscreen();
    document.addEventListener('fullscreenchange', syncFullscreen);
    return () => document.removeEventListener('fullscreenchange', syncFullscreen);
  }, []);

  useEffect(() => {
    if (isExpanded) return;
    setView(IDENTITY_TRANSFORM);
    setDragging(false);
    setSmoothTransform(false);
    pointersRef.current.clear();
    pinchRef.current = null;
    pointerStartRef.current = null;
    lastTapRef.current = null;
  }, [isExpanded]);

  useEffect(() => {
    if (!lightbox) return;
    function onKeyDown(event: KeyboardEvent) {
      if (event.key === 'Escape') {
        event.preventDefault();
        event.stopPropagation();
        setLightbox(false);
      }
    }
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [lightbox]);

  const extractSeqRef = useRef(0);
  const mossLaunchSeqRef = useRef(0);
  const viewerMountedRef = useRef(true);

  useEffect(() => {
    viewerMountedRef.current = true;
    return () => {
      viewerMountedRef.current = false;
      extractSeqRef.current += 1;
      mossLaunchSeqRef.current += 1;
    };
  }, []);

  useEffect(() => {
    extractSeqRef.current += 1;
    mossLaunchSeqRef.current += 1;
    setExtracted(null);
    setExtractError('');
    setExtracting(false);
    setOpeningMossLayout(false);
    setOffloadModalOpen(false);
    setOffloadAllowStripped(false);
    setOffloadDeleteMode(DEFAULT_DRIVE_DELETE_MODE);
    setImgbedModalOpen(false);
    setShowOriginal(false);
    setPreviewFailed(false);
    setLoadingOriginal(false);
    setView(IDENTITY_TRANSFORM);
    setDragging(false);
    setSmoothTransform(false);
    pointersRef.current.clear();
    pinchRef.current = null;
    pointerStartRef.current = null;
    lastTapRef.current = null;
    if (imgRef.current?.complete && imgRef.current.naturalWidth > 0) {
      setNaturalSize({ width: imgRef.current.naturalWidth, height: imgRef.current.naturalHeight });
    } else {
      setNaturalSize({ width: 0, height: 0 });
    }
  }, [assetId, item.kind]);

  useEffect(() => {
    const el = stageRef.current;
    if (!el || !isExpanded) return;
    if (imgRef.current?.complete && imgRef.current.naturalWidth > 0) {
      setNaturalSize({ width: imgRef.current.naturalWidth, height: imgRef.current.naturalHeight });
    }
    const measure = () => {
      const rect = el.getBoundingClientRect();
      if (rect.width > 0 && rect.height > 0) {
        setStageSize({ width: rect.width, height: rect.height });
      }
    };
    measure();
    if (typeof ResizeObserver === 'undefined') return;
    const ro = new ResizeObserver(measure);
    ro.observe(el);
    return () => ro.disconnect();
  }, [isExpanded]);

  const baseImageSize = useMemo<Size2D>(() => {
    if (naturalSize.width > 0 && naturalSize.height > 0 && stageSize.width > 0 && stageSize.height > 0) {
      const fit = Math.min(stageSize.width / naturalSize.width, stageSize.height / naturalSize.height);
      return { width: naturalSize.width * fit, height: naturalSize.height * fit };
    }
    return stageSize;
  }, [naturalSize, stageSize]);

  const getBaseImageSize = useCallback((): Size2D => {
    if (baseImageSize.width > 0 && baseImageSize.height > 0) {
      return baseImageSize;
    }
    const img = imgRef.current;
    if (img && img.offsetWidth > 0 && img.offsetHeight > 0) {
      return { width: img.offsetWidth, height: img.offsetHeight };
    }
    return stageSize;
  }, [baseImageSize, stageSize]);

  const nativeScale = useMemo(
    () => (canZoom ? computeNativeScale(naturalSize, baseImageSize) : null),
    [canZoom, naturalSize, baseImageSize],
  );

  const zoomCenterBy = useCallback((factor: number) => {
    setSmoothTransform(true);
    setView((curr) => zoomAtPoint(curr, curr.scale * factor, 0, 0, getBaseImageSize()));
  }, [getBaseImageSize]);

  const zoomToScale = useCallback((target: number) => {
    setSmoothTransform(true);
    setView((curr) => zoomAtPoint(curr, target, 0, 0, getBaseImageSize()));
  }, [getBaseImageSize]);

  const resetZoom = useCallback(() => {
    setSmoothTransform(true);
    setView(IDENTITY_TRANSFORM);
  }, []);

  // Non-passive wheel zoom anchored at cursor position in fullscreen image mode.
  useEffect(() => {
    const el = stageRef.current;
    if (!el || !canZoom) return;
    function onWheel(event: WheelEvent) {
      event.preventDefault();
      const rect = el!.getBoundingClientRect();
      const cx = event.clientX - (rect.left + rect.width / 2);
      const cy = event.clientY - (rect.top + rect.height / 2);
      const clampedDelta = Math.max(-240, Math.min(240, event.deltaY));
      const factor = Math.exp(-clampedDelta * 0.0022);
      setSmoothTransform(false);
      setView((curr) => zoomAtPoint(curr, curr.scale * factor, cx, cy, getBaseImageSize()));
    }
    el.addEventListener('wheel', onWheel, { passive: false });
    return () => el.removeEventListener('wheel', onWheel);
  }, [canZoom, getBaseImageSize]);

  // Keyboard zoom shortcuts (+, -, 0) in fullscreen image mode.
  useEffect(() => {
    if (!canZoom) return;
    function onKeyDown(event: KeyboardEvent) {
      if (event.metaKey || event.ctrlKey || event.altKey) return;
      if (event.key === '+' || event.key === '=') {
        event.preventDefault();
        zoomCenterBy(ZOOM_STEP_FACTOR);
      } else if (event.key === '-' || event.key === '_') {
        event.preventDefault();
        zoomCenterBy(1 / ZOOM_STEP_FACTOR);
      } else if (event.key === '0') {
        event.preventDefault();
        resetZoom();
      }
    }
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [canZoom, zoomCenterBy, resetZoom]);

  function handleStagePointerDown(event: React.PointerEvent<HTMLDivElement>) {
    if (!canZoom) return;
    if (event.pointerType === 'mouse' && event.button !== 0) return;
    const el = stageRef.current;
    if (!el) return;
    el.setPointerCapture(event.pointerId);
    pointersRef.current.set(event.pointerId, { x: event.clientX, y: event.clientY });
    setSmoothTransform(false);
    if (pointersRef.current.size === 2) {
      pointerStartRef.current = null;
      lastTapRef.current = null;
      const [a, b] = [...pointersRef.current.values()];
      pinchRef.current = {
        dist: Math.hypot(b.x - a.x, b.y - a.y) || 1,
        scale: view.scale,
        midX: (a.x + b.x) / 2,
        midY: (a.y + b.y) / 2,
      };
      setDragging(true);
    } else if (pointersRef.current.size === 1) {
      if (event.pointerType === 'touch') {
        pointerStartRef.current = { id: event.pointerId, x: event.clientX, y: event.clientY, moved: false };
      } else {
        pointerStartRef.current = null;
      }
      if (view.scale > MIN_ZOOM + 0.01) {
        setDragging(true);
      }
    }
  }

  function schedulePointerFlush() {
    if (moveRafRef.current !== null) return;
    moveRafRef.current = window.requestAnimationFrame(() => {
      moveRafRef.current = null;
      const pinch = pendingPinchRef.current;
      if (pinch) {
        pendingPinchRef.current = null;
        pendingPanRef.current = { dx: 0, dy: 0 };
        const baseSize = getBaseImageSize();
        setView((curr) => {
          const shifted = panBy(curr, pinch.dx, pinch.dy, baseSize);
          return zoomAtPoint(shifted, pinch.targetScale, pinch.anchorX, pinch.anchorY, baseSize);
        });
        return;
      }
      const { dx, dy } = pendingPanRef.current;
      if (dx !== 0 || dy !== 0) {
        pendingPanRef.current = { dx: 0, dy: 0 };
        setView((curr) => panBy(curr, dx, dy, getBaseImageSize()));
      }
    });
  }

  function handleStagePointerMove(event: React.PointerEvent<HTMLDivElement>) {
    if (!canZoom || !pointersRef.current.has(event.pointerId)) return;
    const prev = pointersRef.current.get(event.pointerId)!;
    const currPt = { x: event.clientX, y: event.clientY };
    pointersRef.current.set(event.pointerId, currPt);

    if (pointersRef.current.size === 2 && pinchRef.current && stageRef.current) {
      const [a, b] = [...pointersRef.current.values()];
      const dist = Math.hypot(b.x - a.x, b.y - a.y) || 1;
      const midX = (a.x + b.x) / 2;
      const midY = (a.y + b.y) / 2;
      const rect = stageRef.current.getBoundingClientRect();
      const anchorX = midX - (rect.left + rect.width / 2);
      const anchorY = midY - (rect.top + rect.height / 2);
      const dx = midX - pinchRef.current.midX;
      const dy = midY - pinchRef.current.midY;
      const targetScale = pinchRef.current.scale * (dist / pinchRef.current.dist);
      pinchRef.current.midX = midX;
      pinchRef.current.midY = midY;
      const prevPinch = pendingPinchRef.current;
      pendingPinchRef.current = {
        dx: (prevPinch?.dx || 0) + dx,
        dy: (prevPinch?.dy || 0) + dy,
        targetScale,
        anchorX,
        anchorY,
      };
      schedulePointerFlush();
      return;
    }

    if (pointersRef.current.size === 1) {
      if (
        pointerStartRef.current
        && pointerStartRef.current.id === event.pointerId
        && Math.hypot(currPt.x - pointerStartRef.current.x, currPt.y - pointerStartRef.current.y) > 10
      ) {
        pointerStartRef.current.moved = true;
      }
      const dx = currPt.x - prev.x;
      const dy = currPt.y - prev.y;
      if (dx !== 0 || dy !== 0) {
        pendingPanRef.current.dx += dx;
        pendingPanRef.current.dy += dy;
        schedulePointerFlush();
      }
    }
  }

  function handleStagePointerUp(event: React.PointerEvent<HTMLDivElement>) {
    const tapStart = pointerStartRef.current;
    pointersRef.current.delete(event.pointerId);
    if (pointersRef.current.size < 2) {
      pinchRef.current = null;
      pendingPinchRef.current = null;
    }
    if (pointersRef.current.size === 0) {
      pendingPanRef.current = { dx: 0, dy: 0 };
      if (moveRafRef.current !== null) {
        window.cancelAnimationFrame(moveRafRef.current);
        moveRafRef.current = null;
      }
      setDragging(false);
      pointerStartRef.current = null;
      if (
        event.type === 'pointerup'
        && event.pointerType === 'touch'
        && canZoom
        && stageRef.current
        && tapStart
        && tapStart.id === event.pointerId
        && !tapStart.moved
      ) {
        const now = Date.now();
        const prevTap = lastTapRef.current;
        if (prevTap && now - prevTap.time < 300 && Math.hypot(event.clientX - prevTap.x, event.clientY - prevTap.y) < 28) {
          lastTapRef.current = null;
          const rect = stageRef.current.getBoundingClientRect();
          const tapX = event.clientX - (rect.left + rect.width / 2);
          const tapY = event.clientY - (rect.top + rect.height / 2);
          setSmoothTransform(true);
          setView((curr) => toggleDoubleClickZoom(curr, tapX, tapY, getBaseImageSize()));
        } else {
          lastTapRef.current = { time: now, x: event.clientX, y: event.clientY };
        }
      }
    }
  }

  function handleStageDoubleClick(event: React.MouseEvent<HTMLDivElement>) {
    if (!canZoom || !stageRef.current) return;
    const rect = stageRef.current.getBoundingClientRect();
    const clickX = event.clientX - (rect.left + rect.width / 2);
    const clickY = event.clientY - (rect.top + rect.height / 2);
    setSmoothTransform(true);
    setView((curr) => toggleDoubleClickZoom(curr, clickX, clickY, getBaseImageSize()));
  }

  useEffect(() => {
    if (!nextPreviewUrl || typeof Image === 'undefined') return;
    const timer = window.setTimeout(() => {
      const preloader = new Image();
      preloader.decoding = 'async';
      preloader.src = nextPreviewUrl;
    }, 180);
    return () => window.clearTimeout(timer);
  }, [nextPreviewUrl]);

  const title = item.asset.filename || item.asset.id;
  const studioOffloaded = item.kind === 'studio' && Boolean(item.asset.local_offloaded);
  const nativeOffloaded = item.kind === 'native' && item.asset.storage_state === 'drive_offloaded';
  const nativeOffloadStripped = nativeOffloaded && item.asset.offload_upload_mode === 'stripped';
  const studioImgBed = item.kind === 'studio' ? (item.asset.imgbed || null) : null;
  const nativeImgBed = item.kind === 'native' ? (item.asset.imgbed || null) : null;
  const nativeImgBedIsStripped = nativeImgBed?.upload_mode === 'stripped';
  const nativePreviewUrl = item.kind === 'native' && isImage && mime !== 'image/gif'
    ? (item.asset.preview_url || null)
    : null;
  const usingNativePreview = Boolean(nativePreviewUrl && !showOriginal && !previewFailed);
  const mediaSrc = item.kind === 'studio'
    ? (studioOffloaded ? (studioImgBed?.url || assetUrl(item.asset, true)) : assetUrl(item.asset))
    : (usingNativePreview ? nativePreviewUrl! : item.asset.content_url);

  async function handlePullFromImgBed() {
    if (item.kind !== 'studio' || pullingLocal) return;
    setPullingLocal(true);
    onError('');
    try {
      const res = await pullAssetFromImgBedToLocal(item.asset.id);
      onStudioAssetUpdated?.(res.asset);
      onToast(
        res.already_local ? '本地原图已存在' : '已从图床拉回本地原图',
        'success',
      );
    } catch (cause) {
      const msg = apiMessage(cause);
      onError(msg);
      onToast(`拉回本地失败：${msg}`, 'error');
    } finally {
      setPullingLocal(false);
    }
  }

  async function handleRestoreNativeToDrive() {
    if (item.kind !== 'native' || restoringDrive) return;
    const snapAsset = item.asset;
    const oldId = snapAsset.id;
    setRestoringDrive(true);
    onError('');
    try {
      const res = await restoreNativeOutputToDrive(oldId);
      if (!viewerMountedRef.current) return;
      const nextId = res.new_file_id || oldId;
      const encodedNextId = encodeURIComponent(nextId);
      onNativeAssetUpdated?.(
        {
          ...snapAsset,
          id: nextId,
          content_url: `/api/gpu/native/outputs/${encodedNextId}/content`,
          preview_url: isImage && mime !== 'image/gif'
            ? `/api/gpu/native/outputs/${encodedNextId}/preview?v=${encodeURIComponent(nextId.slice(0, 16))}`
            : null,
          thumbnail_url: `/api/gpu/native/outputs/${encodedNextId}/thumbnail?v=${encodeURIComponent(nextId.slice(0, 16))}`,
          storage_state: 'on_drive',
          offloaded_at: null,
          offload_upload_mode: null,
        },
        { previousId: oldId, refreshGallery: true },
      );
      onToast(
        res.already_restored ? '作品已在 Google Drive 中' : '已从图床拉回 Google Drive',
        'success',
      );
    } catch (cause) {
      if (!viewerMountedRef.current) return;
      const msg = apiMessage(cause);
      onError(msg);
      onToast(`拉回 Google Drive 失败：${msg}`, 'error');
    } finally {
      if (viewerMountedRef.current) {
        setRestoringDrive(false);
      }
    }
  }

  async function handleConfirmOffloadNativeDrive() {
    if (item.kind !== 'native' || offloadingDrive) return;
    if (nativeImgBedIsStripped && !offloadAllowStripped) return;
    const snapAsset = item.asset;
    const snapImgBedIsStripped = nativeImgBedIsStripped;
    setOffloadingDrive(true);
    onError('');
    try {
      const job = await offloadSingleNativeOutput(snapAsset.id, {
        expected_account_id: snapAsset.account_id || undefined,
        expected_drive_file_id: snapAsset.id,
        delete_mode: offloadDeleteMode,
        allow_stripped: snapImgBedIsStripped ? offloadAllowStripped : false,
        confirmed: true,
      });
      if (!viewerMountedRef.current) return;
      if (job.state === 'needs_reconcile') {
        throw new Error('远端删除状态待对账，请前往「设置 → 存储与维护 → Google Drive」执行对账');
      }
      if (job.succeeded_count === 0) {
        const reason = job.items[0]?.skip_reason || job.error_summary || '远端图床校验未通过，已保留 Drive 原图';
        throw new Error(reason);
      }
      setOffloadModalOpen(false);
      onNativeAssetUpdated?.(
        {
          ...snapAsset,
          storage_state: 'drive_offloaded',
          offloaded_at: new Date().toISOString(),
          offload_upload_mode: snapImgBedIsStripped ? 'stripped' : 'original',
        },
        { previousId: snapAsset.id, refreshGallery: true },
      );
      onToast('已释放 Drive 原图，当前保留图床托管态', 'success');
    } catch (cause) {
      if (!viewerMountedRef.current) return;
      const msg = apiMessage(cause);
      onError(msg);
      onToast(`释放 Drive 原图失败：${msg}`, 'error');
    } finally {
      if (viewerMountedRef.current) {
        setOffloadingDrive(false);
      }
    }
  }

  const handleDownloadModeChange = useCallback((next: ImageDownloadMode) => {
    setDownloadMode(next);
    saveImageDownloadMode(next);
  }, []);

  const viewerJobId = item.kind === 'studio' ? (item.asset.source_job_id || item.asset.gpu_job_id) : undefined;
  const matchedViewerJob = item.kind === 'studio' && viewerJob && viewerJob.id === viewerJobId ? viewerJob : null;
  const viewerPrompt = matchedViewerJob
    ? extractPromptText(matchedViewerJob.resolved_params || matchedViewerJob.params)
    : '';
  const studioWfKey = item.kind === 'studio' ? (matchedViewerJob?.workflow_key || item.asset.workflow_key || '') : '';
  const studioWfVersion = item.kind === 'studio' ? (matchedViewerJob?.workflow_version ?? item.asset.workflow_version) : undefined;
  const studioWfObj = studioWfKey
    ? (workflows.find((w) => w.workflow_key === studioWfKey && w.active) || workflows.find((w) => w.workflow_key === studioWfKey))
    : undefined;
  const studioWfName = studioWfKey ? workflowTitle(studioWfObj || { workflow_key: studioWfKey }) : '';
  const studioMeta = item.kind === 'studio' ? ((item.asset.metadata || {}) as Record<string, unknown>) : {};
  const studioWidth = Number(studioMeta.width ?? (item.kind === 'studio' ? item.asset.width : 0));
  const studioHeight = Number(studioMeta.height ?? (item.kind === 'studio' ? item.asset.height : 0));
  const studioGpu = item.kind === 'studio'
    ? (matchedViewerJob?.provider === 'mock' || item.asset.mock
      ? '离线模拟'
      : (matchedViewerJob?.gpu_reported || item.asset.gpu_reported || ''))
    : '';
  const studioCreatedAt = item.kind === 'studio' ? (item.asset.created_at || matchedViewerJob?.created_at || '') : '';
  const hasStudioInfo = Boolean(studioWfName || (studioWidth > 0 && studioHeight > 0) || studioGpu || studioCreatedAt || viewerJobId);

  async function handleExtractPng() {
    if (item.kind !== 'native' || extracting) return;
    const seq = ++extractSeqRef.current;
    const targetAssetId = assetId;
    setExtracting(true);
    setExtractError('');
    setExtracted(null);
    try {
      if (item.asset.size > MAX_IMAGE) {
        throw new Error('图片超过 32 MiB，暂不支持在线解析工作流');
      }
      const bytes = await fetchNativeOutputBytes(item.asset.content_url);
      if (!viewerMountedRef.current || seq !== extractSeqRef.current) return;
      const parsed = await extractPng(bytes, { allowParametersOnly: true });
      if (!viewerMountedRef.current || seq !== extractSeqRef.current) return;
      if (targetAssetId !== assetId) return;
      setExtracted(parsed);
    } catch (cause) {
      if (!viewerMountedRef.current || seq !== extractSeqRef.current) return;
      setExtractError(apiMessage(cause));
    } finally {
      if (viewerMountedRef.current && seq === extractSeqRef.current) {
        setExtracting(false);
      }
    }
  }

  async function handleEditMossLayout() {
    if (item.kind !== 'native' || !isImage || !onEditMossLayout || openingMossLayout) return;
    const seq = ++mossLaunchSeqRef.current;
    const snapAsset = item.asset;
    const snapMediaSrc = mediaSrc;
    const snapTitle = title;
    const snapNatural = { ...naturalSize };
    setOpeningMossLayout(true);
    setExtractError('');
    try {
      let parsedPng = extracted;
      if (!parsedPng && mime === 'image/png' && snapAsset.size <= MAX_IMAGE) {
        try {
          const bytes = await fetchNativeOutputBytes(snapAsset.content_url);
          if (!viewerMountedRef.current || seq !== mossLaunchSeqRef.current) return;
          parsedPng = await extractPng(bytes, { allowParametersOnly: true });
        } catch {
          // Non-ComfyUI PNG: still allow opening editor with this image as reference background
        }
      }
      if (!viewerMountedRef.current || seq !== mossLaunchSeqRef.current) return;
      const moss = extractMossLayoutFromExtractedPng(parsedPng);
      const token = typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function'
        ? crypto.randomUUID()
        : `${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 8)}`;
      const fallbackW = snapAsset.width || snapNatural.width || undefined;
      const fallbackH = snapAsset.height || snapNatural.height || undefined;
      onEditMossLayout({
        token,
        imageUrl: snapMediaSrc,
        label: snapTitle,
        ...(moss.found ? { prompt: moss.prompt } : {}),
        width: moss.width || fallbackW,
        height: moss.height || fallbackH,
        seed: moss.seed ?? null,
        workflowKey: snapAsset.workflow_key || null,
      });
      onToast(
        moss.found
          ? '已从作品 PNG 提取 MOSS 坐标并打开对照编排器'
          : '未在图片元数据中检出 MOSS 坐标，已将该图载入为对照底图',
        moss.found ? 'success' : 'info',
      );
    } catch (cause) {
      if (!viewerMountedRef.current || seq !== mossLaunchSeqRef.current) return;
      setExtractError(apiMessage(cause));
    } finally {
      if (viewerMountedRef.current && seq === mossLaunchSeqRef.current) {
        setOpeningMossLayout(false);
      }
    }
  }

  async function importExtractedDraft() {
    if (!extracted || importingDraft) return;
    if (onImportNativeWorkflow) {
      const chosen = extracted.workflow || extracted.prompt;
      if (!chosen) return;
      const safeStem = title.replace(/\.[^.]+$/, '').replace(/[^\w\u4e00-\u9fa5-]+/g, '-').replace(/^-+|-+$/g, '').slice(0, 48) || 'native-workflow';
      const token = typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function'
        ? crypto.randomUUID()
        : `${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 8)}`;
      onImportNativeWorkflow({
        token,
        filename: `${safeStem}.json`,
        workflow: chosen,
        apiWorkflow: extracted.workflow && extracted.prompt ? extracted.prompt : undefined,
        extracted,
        isApiOnly: !extracted.workflow && Boolean(extracted.prompt),
        sourceHint: `原生作品 PNG · ${title}`,
        thumbUrl: isImage ? mediaSrc : undefined,
        suggestedTitle: safeStem,
      });
      setExtracted(null);
      return;
    }
    if (!onImportWorkflowBundle) return;
    setImportingDraft(true);
    try {
      const safeStem = title.replace(/\.[^.]+$/, '').replace(/[^\w-]+/g, '-').replace(/^-+|-+$/g, '').slice(0, 32) || 'native';
      const suffix = typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function'
        ? crypto.randomUUID().slice(0, 8)
        : Date.now().toString(36);
      const payload = JSON.stringify({
        workflow_key: `native-${safeStem}-${suffix}`,
        image_extraction: {
          workflow: extracted.workflow,
          prompt: extracted.prompt,
          metadata: extracted.metadata,
        },
      });
      await onImportWorkflowBundle(payload);
      setExtracted(null);
    } finally {
      setImportingDraft(false);
    }
  }

  return (
    <>
      <div ref={headRef} className={`${styles.cardHead} ${styles.viewerHead}`}>
        <h2>{title}</h2>
        <div className={styles.viewerHeadActions}>
          {navCount > 1 && navIndex >= 0 && (
            <div className={styles.viewerNavGroup}>
              <button
                type="button"
                className="button secondary small"
                aria-label="上一张"
                title="上一张 (←)"
                disabled={navBusy || navIndex <= 0}
                onClick={() => onStep(-1)}
              >
                <ChevronLeft size={14} aria-hidden />
              </button>
              <span className="muted small">{navIndex + 1}/{navCount}</span>
              <button
                type="button"
                className="button secondary small"
                aria-label="下一张"
                title="下一张 (→)"
                disabled={navBusy || navIndex >= navCount - 1}
                onClick={() => onStep(1)}
              >
                <ChevronRight size={14} aria-hidden />
              </button>
            </div>
          )}
          {canZoom && (
            <div className={styles.viewerZoomGroup} role="group" aria-label="图片缩放控制">
              <button
                type="button"
                className="button secondary small"
                aria-label="缩小"
                title="缩小 (-)"
                disabled={view.scale <= MIN_ZOOM + 0.01}
                onClick={() => zoomCenterBy(1 / ZOOM_STEP_FACTOR)}
              >
                <ZoomOut size={14} strokeWidth={1.7} aria-hidden />
              </button>
              <button
                type="button"
                className={`button secondary small ${styles.viewerZoomPct}`}
                aria-label="重置缩放为适应屏幕"
                title="点击复位适应屏幕 (0)"
                onClick={resetZoom}
              >
                {Math.round(view.scale * 100)}%
              </button>
              <button
                type="button"
                className="button secondary small"
                aria-label="放大"
                title="以屏幕中心放大 (+)"
                disabled={view.scale >= MAX_ZOOM - 0.01}
                onClick={() => zoomCenterBy(ZOOM_STEP_FACTOR)}
              >
                <ZoomIn size={14} strokeWidth={1.7} aria-hidden />
              </button>
              {nativeScale !== null && (
                <button
                  type="button"
                  className="button secondary small"
                  title={
                    Math.abs(view.scale - nativeScale) < 0.08
                      ? '恢复适应屏幕'
                      : usingNativePreview
                        ? '按当前 1600px 预览图 1:1 像素尺寸查看（点击「查看原图」可载入完整原图）'
                        : '查看 1:1 原始像素尺寸'
                  }
                  onClick={() => (Math.abs(view.scale - nativeScale) < 0.08 ? resetZoom() : zoomToScale(nativeScale))}
                >
                  {Math.abs(view.scale - nativeScale) < 0.08 ? '适应' : '1:1'}
                </button>
              )}
            </div>
          )}
          {item.kind === 'native' && nativePreviewUrl && (
            usingNativePreview ? (
              <button
                type="button"
                className="button secondary small"
                title={
                  item.asset.size > 0
                    ? `当前为 1600px 高清 WebP 预览；点击加载完整原图（${bytesLabel(item.asset.size)}）`
                    : '当前为 1600px 高清 WebP 预览；点击加载完整原图'
                }
                onClick={() => {
                  setLoadingOriginal(true);
                  setShowOriginal(true);
                }}
              >
                <ImageIcon size={14} strokeWidth={1.6} aria-hidden />
                {item.asset.size > 0 ? `查看原图 (${bytesLabel(item.asset.size)})` : '查看原图'}
              </button>
            ) : loadingOriginal ? (
              <button type="button" className="button secondary small" disabled>
                <ImageIcon size={14} strokeWidth={1.6} aria-hidden />
                加载原图中…
              </button>
            ) : showOriginal && !previewFailed ? (
              <span className="pill" title="当前已显示完整原图">原图</span>
            ) : null
          )}
          {isExpanded && (
            <>
              {item.kind === 'studio' ? (
                <button className="button secondary small" type="button" onClick={() => onFavoriteStudio?.(item.asset)}>
                  <Star size={14} strokeWidth={1.6} fill={item.asset.favorite ? 'currentColor' : 'none'} aria-hidden />
                  {item.asset.favorite ? '已收藏' : '收藏'}
                </button>
              ) : onFavoriteNative ? (
                <button className="button secondary small" type="button" onClick={() => onFavoriteNative(item.asset)}>
                  <Star size={14} strokeWidth={1.6} fill={item.asset.favorite ? 'currentColor' : 'none'} aria-hidden />
                  {item.asset.favorite ? '已收藏' : '收藏'}
                </button>
              ) : null}
              {studioOffloaded ? (
                studioImgBed?.url ? (
                  <a
                    className="button secondary small"
                    href={studioImgBed.url}
                    target="_blank"
                    rel="noreferrer"
                  >
                    <Download size={14} strokeWidth={1.6} aria-hidden />打开图床原图
                  </a>
                ) : null
              ) : (
                <GalleryDownloadButton
                  item={item}
                  mode={downloadMode}
                  onModeChange={handleDownloadModeChange}
                  placement="down"
                />
              )}
            </>
          )}
          <button
            className="button secondary small"
            type="button"
            onClick={async (event) => {
              const panel = event.currentTarget.closest('section');
              if (document.fullscreenElement) {
                try {
                  await document.exitFullscreen();
                } catch (cause) {
                  onError(apiMessage(cause));
                }
                return;
              }
              if (lightbox) {
                setLightbox(false);
                return;
              }
              if (panel?.requestFullscreen) {
                try {
                  await panel.requestFullscreen();
                  return;
                } catch {
                  // Fall back to CSS lightbox when Fullscreen API is unavailable or rejected (e.g. iOS Safari).
                }
              }
              setLightbox(true);
            }}
          >
            {isExpanded ? (
              <><Minimize2 size={14} strokeWidth={1.6} aria-hidden />退出全屏</>
            ) : (
              <><Maximize2 size={14} strokeWidth={1.6} aria-hidden />全屏查看</>
            )}
          </button>
          <button
            className="button secondary small"
            type="button"
            onClick={() => {
              if (document.fullscreenElement) void document.exitFullscreen().catch(() => {});
              setLightbox(false);
              onClose();
            }}
          >
            关闭
          </button>
        </div>
      </div>

      <div
        ref={stageRef}
        className={styles.viewerStage}
        data-zoomable={canZoom}
        data-zoomed={canZoom && view.scale > MIN_ZOOM + 0.01}
        data-dragging={canZoom && dragging}
        onPointerDown={handleStagePointerDown}
        onPointerMove={handleStagePointerMove}
        onPointerUp={handleStagePointerUp}
        onPointerCancel={handleStagePointerUp}
        onDoubleClick={handleStageDoubleClick}
      >
        <div className={styles.viewerViewport}>
          {mime.startsWith('video/') ? (
            <video className={styles.viewerVideo} src={mediaSrc} controls autoPlay playsInline />
          ) : isImage ? (
            <img
              ref={imgRef}
              className={styles.viewerImage}
              src={mediaSrc}
              alt=""
              draggable={false}
              data-smooth={canZoom && smoothTransform}
              style={canZoom ? { transform: `translate3d(${view.x}px, ${view.y}px, 0) scale(${view.scale})` } : undefined}
              onLoad={(event) => {
                const target = event.currentTarget;
                setNaturalSize({ width: target.naturalWidth, height: target.naturalHeight });
                if (loadingOriginal) {
                  setLoadingOriginal(false);
                }
              }}
              onError={() => {
                if (usingNativePreview) {
                  setPreviewFailed(true);
                } else if (loadingOriginal) {
                  setLoadingOriginal(false);
                }
              }}
            />
          ) : (
            <p className="muted">这是诊断文件，不能直接预览，请下载查看。</p>
          )}
        </div>
      </div>

      {!isExpanded && studioOffloaded && (
        <div className={styles.offloadedBanner} role="status">
          <div className={styles.offloadedBannerText}>
            <Cloud size={15} strokeWidth={1.7} aria-hidden />
            <span className="small">
              {studioImgBed?.url
                ? '本地原图已清理（仅保留本地缩略图），当前预览来自 CloudFlare-ImgBed 图床。'
                : '本地原图已清理，且图床外链已移除，当前仅保留本地缩略图与生成参数。'}
            </span>
          </div>
          {studioImgBed?.url && (
            <button
              type="button"
              className="button small"
              disabled={pullingLocal}
              onClick={() => void handlePullFromImgBed()}
            >
              <CloudDownload size={14} strokeWidth={1.7} aria-hidden />
              {pullingLocal ? '拉回中…' : '从图床拉回本地'}
            </button>
          )}
        </div>
      )}

      {!isExpanded && item.kind === 'studio' && hasStudioInfo && (
        <details className="foldable" open={inlineViewer}>
          <summary>作品信息</summary>
          <div className="foldContent">
            <dl className={styles.kv}>
              {studioWfName && (
                <>
                  <dt>工作流</dt>
                  <dd title={studioWfKey}>
                    {studioWfName}
                    {studioWfVersion != null && ` · v${studioWfVersion}`}
                    {studioWfKey && studioWfName !== studioWfKey && <span className="muted small"> ({studioWfKey})</span>}
                  </dd>
                </>
              )}
              {studioWidth > 0 && studioHeight > 0 && (
                <><dt>分辨率</dt><dd>{studioWidth} × {studioHeight}</dd></>
              )}
              {studioGpu && (
                <><dt>运行环境</dt><dd>{studioGpu}</dd></>
              )}
              {studioCreatedAt && (
                <><dt>生成时间</dt><dd>{formatInstanceTime(studioCreatedAt)}</dd></>
              )}
              {studioImgBed && (
                <>
                  <dt>图床状态</dt>
                  <dd>
                    已上传（{studioImgBed.upload_mode === 'stripped' ? '去元数据版' : '原图'}）
                    · <code>{formatImgBedFullPath(studioImgBed.folder || '', '')}</code>
                  </dd>
                </>
              )}
              {viewerJobId && (
                <>
                  <dt>来源任务</dt>
                  <dd>
                    {onOpenJob ? (
                      <button type="button" className={styles.inlineLinkBtn} onClick={() => onOpenJob(viewerJobId)}>
                        #{viewerJobId.slice(0, 8)}<ArrowUpRight size={13} aria-hidden />
                      </button>
                    ) : `#${viewerJobId.slice(0, 8)}`}
                  </dd>
                </>
              )}
            </dl>
          </div>
        </details>
      )}

      {!isExpanded && item.kind === 'studio' && viewerJobId && (
        matchedViewerJob ? (
          <details className="foldable" open={inlineViewer}>
            <summary>生成参数</summary>
            <div className="foldContent">
              {viewerPrompt && (
                <button
                  type="button"
                  className="button secondary small"
                  onClick={async () => {
                    try {
                      await navigator.clipboard.writeText(viewerPrompt);
                      onToast('已复制提示词', 'success');
                    } catch {
                      onToast('无法访问剪贴板，请手动复制', 'error');
                    }
                  }}
                >
                  <Copy size={13} aria-hidden />复制提示词
                </button>
              )}
              <dl className={styles.kv}>
                {promptCompositionRows(matchedViewerJob.prompt_composition).map((row) => (
                  <Fragment key={row.key}>
                    <dt>{row.label}</dt>
                    <dd>
                      {row.isJson && row.prettyJson
                        ? <JsonCodeBlock pretty={row.prettyJson} compact={row.compactJson} summary="展开 JSON" onCopied={(msg) => onToast(msg, 'success')} />
                        : row.value}
                    </dd>
                  </Fragment>
                ))}
                {paramRows(matchedViewerJob.resolved_params || matchedViewerJob.params || {}).map((row) => (
                  <Fragment key={row.key}>
                    <dt>{row.label}</dt>
                    <dd>
                      {row.isJson && row.prettyJson
                        ? <JsonCodeBlock pretty={row.prettyJson} compact={row.compactJson} summary="展开 JSON" onCopied={(msg) => onToast(msg, 'success')} />
                        : row.value}
                    </dd>
                  </Fragment>
                ))}
              </dl>
            </div>
          </details>
        ) : (
          <p className="muted small">{viewerJobError || '正在读取生成参数…'}</p>
        )
      )}

      {!isExpanded && item.kind === 'native' && (
        <details className="foldable" open={inlineViewer}>
          <summary>原生作品信息（Drive）</summary>
          <div className="foldContent">
            <dl className={styles.kv}>
              {item.asset.workflow_key && (
                <>
                  <dt>来源工作流</dt>
                  <dd title={item.asset.workflow_key}>
                    {onFilterNativeByWorkflow ? (
                      <button
                        type="button"
                        className={styles.inlineLinkBtn}
                        onClick={() => onFilterNativeByWorkflow(item.asset.workflow_key!)}
                      >
                        {item.asset.workflow_title || item.asset.workflow_key}
                      </button>
                    ) : (
                      item.asset.workflow_title || item.asset.workflow_key
                    )}
                  </dd>
                </>
              )}
              {item.asset.origin && (
                <>
                  <dt>生成渠道</dt>
                  <dd>
                    {item.asset.origin === 'create'
                      ? 'Studio 创作页'
                      : item.asset.origin === 'canvas'
                        ? '原生 ComfyUI 画布'
                        : item.asset.api_key_name
                          ? `外部 API（${item.asset.api_key_name}）`
                          : '外部 API'}
                  </dd>
                </>
              )}
              <dt>来源目录</dt><dd>{item.asset.subfolder ? `output/${item.asset.subfolder}` : 'output/'}</dd>
              {item.asset.width && item.asset.height && <><dt>分辨率</dt><dd>{item.asset.width} × {item.asset.height}</dd></>}
              <dt>文件大小</dt><dd>{bytesLabel(item.asset.size)}</dd>
              {item.asset.modified_at && <><dt>修改时间</dt><dd>{formatInstanceTime(item.asset.modified_at)}</dd></>}
              {item.asset.account_alias && <><dt>Drive 账号</dt><dd>{item.asset.account_alias}</dd></>}
              {(() => {
                const badge = describeEncryptionBadge(item.asset);
                if (!badge) return null;
                return (
                  <>
                    <dt>加密状态</dt>
                    <dd title={badge.title}>
                      {badge.label}
                      {badge.keyId ? <> · <code>{badge.keyId.slice(0, 12)}</code></> : null}
                    </dd>
                  </>
                );
              })()}
              {nativeImgBed && (
                <>
                  <dt>图床状态</dt>
                  <dd>
                    已上传（{nativeImgBed.upload_mode === 'stripped' ? '去元数据版' : '原图'}）
                    · <code>{formatImgBedFullPath(nativeImgBed.folder || '', '')}</code>
                  </dd>
                </>
              )}
            </dl>
          </div>
        </details>
      )}

      {!isExpanded && <div className={styles.viewerActions}>
        {item.kind === 'studio' ? (
          <>
            {onFavoriteStudio && (
              <button className="button secondary small" type="button" onClick={() => onFavoriteStudio(item.asset)}>
                <Star size={14} strokeWidth={1.6} fill={item.asset.favorite ? 'currentColor' : 'none'} aria-hidden />
                {item.asset.favorite ? '取消收藏' : '收藏'}
              </button>
            )}
            {onReuseStudio && (
              <button className="button secondary small" type="button" disabled={!viewerJobId} onClick={() => onReuseStudio(item.asset)}>
                <RotateCcw size={14} strokeWidth={1.6} aria-hidden />用同样参数再来一次
              </button>
            )}
            {(mime.startsWith('image/') || mime.startsWith('video/')) && onUseStudioAsReference ? (
              <ImageActionSplitButton
                itemKey={`studio:${item.asset.id}`}
                mime={mime}
                mode={imageActionMode}
                onModeChange={(next) => onImageActionModeChange?.(next)}
                onUseReference={() => onUseStudioAsReference(item.asset)}
                onUseUpscale={onUseStudioForUpscale ? () => onUseStudioForUpscale(item.asset) : undefined}
                onUseReverse={onUseStudioForReverse ? () => onUseStudioForReverse(item.asset) : undefined}
                disabled={studioOffloaded}
                disabledTitle="本地原图已清理，请先从图床拉回本地后再用作参考图或反推图"
                referenceSupported={referenceSupported}
                upscaleAvailable={upscaleAvailable}
              />
            ) : (
              isImage && onUseStudioForReverse && (
                <button
                  className="button secondary small"
                  type="button"
                  disabled={studioOffloaded}
                  title={studioOffloaded ? '本地原图已清理，请先从图床拉回本地后再反推' : '用图像反推提取提示词'}
                  onClick={() => onUseStudioForReverse(item.asset)}
                >
                  <Sparkles size={14} strokeWidth={1.6} aria-hidden />
                  反推提示词
                </button>
              )
            )}
            {isImage && onSetStudioAsPresetCover && (
              <button
                className="button secondary small"
                type="button"
                title={activePresetName ? `设为预设「${activePresetName}」的封面图` : '设为当前预设封面'}
                onClick={() => onSetStudioAsPresetCover(item.asset)}
              >
                <ImageIcon size={14} strokeWidth={1.6} aria-hidden />
                {activePresetName ? `设为「${activePresetName}」封面` : '设为预设封面'}
              </button>
            )}
            {isImage && onSetStudioAsWorkflowCover && (item.asset.workflow_key || viewerJob?.workflow_key) && (
              <button
                className="button secondary small"
                type="button"
                title="设为该工作流的封面图"
                onClick={() => onSetStudioAsWorkflowCover(item.asset, String(item.asset.workflow_key || viewerJob?.workflow_key || ''))}
              >
                <ImageIcon size={14} strokeWidth={1.6} aria-hidden />
                设为工作流封面
              </button>
            )}
            {isImage && onSendStudioToLlmAssistant && (
              <button
                className="button secondary small"
                type="button"
                disabled={studioOffloaded}
                title={studioOffloaded ? '本地原图已清理，请先从图床拉回本地' : '附带此图打开 AI 提示词助手'}
                onClick={() => onSendStudioToLlmAssistant(item.asset)}
              >
                <Sparkles size={14} strokeWidth={1.6} aria-hidden />
                发给提示词助手
              </button>
            )}
            {isImage && (
              <button
                className={`button small ${studioImgBed ? '' : 'secondary'}`}
                type="button"
                onClick={() => setImgbedModalOpen(true)}
              >
                <Cloud size={14} strokeWidth={1.6} aria-hidden />
                {studioImgBed ? '图床管理（已上云）' : '图床管理'}
              </button>
            )}
            {studioOffloaded && studioImgBed?.url && (
              <button
                className="button secondary small"
                type="button"
                disabled={pullingLocal}
                onClick={() => void handlePullFromImgBed()}
              >
                <CloudDownload size={14} strokeWidth={1.6} aria-hidden />
                {pullingLocal ? '拉回中…' : '从图床拉回本地'}
              </button>
            )}
            {onMoveStudio && (
              <button className="button secondary small" type="button" onClick={() => onMoveStudio(item.asset)}>
                <FolderInput size={14} strokeWidth={1.6} aria-hidden />移动到项目
              </button>
            )}
            {studioOffloaded ? (
              studioImgBed?.url ? (
                <a
                  className="button secondary small"
                  href={studioImgBed.url}
                  target="_blank"
                  rel="noreferrer"
                >
                  <Download size={14} strokeWidth={1.6} aria-hidden />打开图床原图
                </a>
              ) : null
            ) : (
              <GalleryDownloadButton
                item={item}
                mode={downloadMode}
                onModeChange={handleDownloadModeChange}
              />
            )}
            {onDeleteStudio && (
              <button className="button danger small" type="button" onClick={() => onDeleteStudio(item.asset)}>
                <Trash2 size={14} strokeWidth={1.6} aria-hidden />删除
              </button>
            )}
          </>
        ) : (
          <>
            {onFavoriteNative && (
              <button className="button secondary small" type="button" onClick={() => onFavoriteNative(item.asset)}>
                <Star size={14} strokeWidth={1.6} fill={item.asset.favorite ? 'currentColor' : 'none'} aria-hidden />
                {item.asset.favorite ? '取消收藏' : '收藏'}
              </button>
            )}
            {isImage && (
              <button
                className={`button small ${nativeImgBed ? '' : 'secondary'}`}
                type="button"
                onClick={() => setImgbedModalOpen(true)}
              >
                <Cloud size={14} strokeWidth={1.6} aria-hidden />
                {nativeImgBed ? '图床管理（已上云）' : '图床管理'}
              </button>
            )}
            {nativeOffloaded && (
              <button
                className="button small"
                type="button"
                disabled={restoringDrive}
                title={nativeOffloadStripped ? '拉回无工作流元数据的图床副本到 Google Drive' : '将图床托管的原图幂等拉回 Google Drive'}
                onClick={() => void handleRestoreNativeToDrive()}
              >
                <CloudDownload size={14} strokeWidth={1.6} aria-hidden />
                {restoringDrive ? '拉回中…' : '拉回 Google Drive'}
              </button>
            )}
            {isImage && !nativeOffloaded && nativeImgBed?.remote_id && !item.asset.encrypted && (
              <button
                className="button secondary small"
                type="button"
                onClick={() => {
                  setOffloadDeleteMode(DEFAULT_DRIVE_DELETE_MODE);
                  setOffloadAllowStripped(false);
                  setOffloadModalOpen(true);
                }}
              >
                <Cloud size={14} strokeWidth={1.6} aria-hidden />
                释放 Drive 原图
              </button>
            )}
            {(onImportNativeReference || onUpscaleNativeOutput) && (mime.startsWith('image/') || mime.startsWith('video/')) ? (
              <ImageActionSplitButton
                itemKey={`native:${item.asset.id}`}
                mime={mime}
                mode={imageActionMode}
                onModeChange={(next) => onImageActionModeChange?.(next)}
                onUseReference={() => (onImportNativeReference ? onImportNativeReference(item.asset) : undefined)}
                onUseUpscale={onUpscaleNativeOutput ? () => onUpscaleNativeOutput(item.asset) : undefined}
                onUseReverse={onReverseNativeOutput ? () => onReverseNativeOutput(item.asset) : undefined}
                busy={Boolean(importingRef)}
                busyMode={nativeActionBusyMode}
                referenceSupported={referenceSupported}
                upscaleAvailable={upscaleAvailable}
              />
            ) : (
              isImage && onReverseNativeOutput && (
                <button
                  className="button secondary small"
                  type="button"
                  disabled={Boolean(importingRef)}
                  onClick={() => void onReverseNativeOutput(item.asset)}
                >
                  <Sparkles size={14} strokeWidth={1.6} aria-hidden />
                  {importingRef ? '准备反推…' : '反推提示词'}
                </button>
              )
            )}
            {isImage && item.asset.workflow_key && onQuickSetNativeWorkflowCover && (
              <button
                className="button small"
                type="button"
                title={`将此图一键设为来源工作流「${item.asset.workflow_title || item.asset.workflow_key}」的封面`}
                onClick={() => onQuickSetNativeWorkflowCover(item.asset, item.asset.workflow_key!, item.asset.workflow_title)}
              >
                <ImageIcon size={14} strokeWidth={1.6} aria-hidden />
                设为「{item.asset.workflow_title || '来源工作流'}」封面
              </button>
            )}
            {isImage && onPickNativeWorkflowCover && (
              <button
                className="button secondary small"
                type="button"
                title="选择任意原生工作流并将此图设为封面"
                onClick={() => onPickNativeWorkflowCover(item.asset)}
              >
                <ImageIcon size={14} strokeWidth={1.6} aria-hidden />
                {item.asset.workflow_key && onQuickSetNativeWorkflowCover ? '设为其他工作流封面' : '设为工作流封面'}
              </button>
            )}
            {isImage && onEditMossLayout && (
              <button
                className={`button small ${isMossWorkflowMeta(item.asset.workflow_key, null, item.asset.workflow_title) ? '' : 'secondary'}`}
                type="button"
                disabled={openingMossLayout}
                title="提取图片内的 MOSS 坐标提示词（如有），并以此图为对照原图在坐标编排器中微调"
                onClick={() => void handleEditMossLayout()}
              >
                <Grid2x2 size={14} strokeWidth={1.6} aria-hidden />
                {openingMossLayout ? '解析坐标中…' : '对照调坐标'}
              </button>
            )}
            {mime === 'image/png' && (
              <button
                className="button secondary small"
                type="button"
                disabled={extracting}
                onClick={() => void handleExtractPng()}
              >
                <FileCode2 size={14} strokeWidth={1.6} aria-hidden />
                {extracting ? '解析中…' : '提取 PNG 工作流'}
              </button>
            )}
            <GalleryDownloadButton
              item={item}
              mode={downloadMode}
              onModeChange={handleDownloadModeChange}
            />
            {onDeleteNative && (
              <button className="button danger small" type="button" onClick={() => onDeleteNative(item.asset)}>
                <Trash2 size={14} strokeWidth={1.6} aria-hidden />移至回收站
              </button>
            )}
          </>
        )}
      </div>}

      {!isExpanded && extractError && <p className="status error" role="alert">{extractError}</p>}

      <WorkflowInspectModal
        open={Boolean(extracted)}
        label={title}
        extracted={extracted}
        thumbUrl={isImage ? mediaSrc : undefined}
        canImportDraft={Boolean(extracted && (extracted.workflow || extracted.prompt) && (onImportNativeWorkflow || onImportWorkflowBundle))}
        importLabel="导入至原生工作流"
        canBindToWorkflow={Boolean(item.kind === 'native' && extracted?.prompt && onBindNativeWorkflowApi)}
        draftUnavailableReason={
          extracted && !extracted.workflow && !extracted.prompt
            ? '检测到 A1111 / Forge 参数图（不含 ComfyUI 节点图），仅供查看与复制提示词和生成参数。'
            : undefined
        }
        importing={importingDraft}
        onClose={() => setExtracted(null)}
        onImportDraft={(onImportNativeWorkflow || onImportWorkflowBundle) ? () => void importExtractedDraft() : undefined}
        onBindToWorkflow={
          item.kind === 'native' && extracted?.prompt && onBindNativeWorkflowApi
            ? () => {
                const promptGraph = extracted.prompt!;
                setExtracted(null);
                onBindNativeWorkflowApi({ asset: item.asset, apiGraph: promptGraph, label: title });
              }
            : undefined
        }
        onInspectModels={onInspectWorkflowModels}
      />

      {error && <p className="status error" role="alert">{error}</p>}

      {item.kind === 'studio' && isImage && (
        <ImgBedAssetModal
          kind="studio"
          open={imgbedModalOpen}
          asset={item.asset}
          onClose={() => setImgbedModalOpen(false)}
          onAssetUpdated={(updated) => onStudioAssetUpdated?.(updated)}
          onToast={onToast}
        />
      )}

      {item.kind === 'native' && isImage && (
        <ConfirmDialog
          open={offloadModalOpen}
          title="释放 Drive 原图并转为仅图床托管？"
          description="系统将先实际下载并校验图床远端图片完整性，通过后再释放 Google Drive 原图，作品页将继续保留缩略图、收藏与浏览能力。"
          confirmLabel={offloadDeleteMode === 'permanent' ? '确认永久释放原图' : '确认移入回收站并托管'}
          danger={offloadDeleteMode === 'permanent'}
          busy={offloadingDrive}
          confirmDisabled={nativeImgBedIsStripped && !offloadAllowStripped}
          onCancel={() => { if (!offloadingDrive) setOffloadModalOpen(false); }}
          onConfirm={() => void handleConfirmOffloadNativeDrive()}
        >
          <div style={{ display: 'grid', gap: 8 }}>
            {nativeImgBedIsStripped && (
              <label style={{ display: 'flex', gap: 8, fontSize: 13, cursor: 'pointer' }}>
                <input
                  type="checkbox"
                  checked={offloadAllowStripped}
                  onChange={(e) => setOffloadAllowStripped(e.target.checked)}
                />
                <span>
                  <strong>独立确认（去元数据副本）</strong>：该图以 stripped 模式上传到图床，释放 Drive 原图后拉回仅能恢复不含 ComfyUI 工作流元数据的副本。
                </span>
              </label>
            )}
            <fieldset style={{ border: '1px solid var(--border)', borderRadius: 8, padding: '8px 10px', margin: 0, display: 'grid', gap: 6 }}>
              <legend className="small muted">删除方式（默认移入回收站）</legend>
              <label style={{ display: 'flex', gap: 8, fontSize: 13, cursor: 'pointer' }}>
                <input
                  type="radio"
                  name="native-offload-mode"
                  checked={offloadDeleteMode === 'trash'}
                  onChange={() => setOffloadDeleteMode('trash')}
                />
                <span>移入回收站（默认，30 天可恢复，暂不释放配额）</span>
              </label>
              <label style={{ display: 'flex', gap: 8, fontSize: 13, cursor: 'pointer' }}>
                <input
                  type="radio"
                  name="native-offload-mode"
                  checked={offloadDeleteMode === 'permanent'}
                  onChange={() => setOffloadDeleteMode('permanent')}
                />
                <span>永久删除（立即释放 Drive 配额，不可恢复）</span>
              </label>
            </fieldset>
          </div>
        </ConfirmDialog>
      )}
      {item.kind === 'native' && isImage && (
        <ImgBedAssetModal
          kind="native"
          open={imgbedModalOpen}
          asset={item.asset}
          onClose={() => setImgbedModalOpen(false)}
          onAssetUpdated={(updated) => onNativeAssetUpdated?.(updated)}
          onToast={onToast}
        />
      )}
    </>
  );
}
