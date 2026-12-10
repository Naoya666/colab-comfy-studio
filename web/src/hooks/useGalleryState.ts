import { useCallback, useMemo, useState } from 'react';
import {
  apiMessage,
  NATIVE_BATCH_DOWNLOAD_LIMIT,
  createNativeBatchDownload,
  deleteNativeOutput,
  favoriteNativeOutput,
  fetchNativeOutputBytes,
  triggerFileDownload,
  type ImgBedAssetInfo,
  type NativeOutputAsset,
} from '../lib/gpu-api';
import type { ImageDownloadMode } from '../lib/download-prefs';
import {
  isReversibleImageMime,
  type ImageActionMode,
} from '../lib/reference-action-prefs';
import type { ToastItem } from '../components/Feedback';
import type { ViewerItem } from '../components/GalleryViewer';
import type { MainTab } from '../lib/route-state';

export interface NativePageMeta {
  page: number;
  pageSize: number;
  total: number;
  totalPages: number;
}

export interface PendingNativePageTurn {
  targetPage: number;
  edge: 'first' | 'last';
}

export interface PatchNativeOutputsOptions {
  previousId?: string;
  refresh?: boolean;
}

export function applyNativeOutputPatches(
  currentList: NativeOutputAsset[],
  updatedList: NativeOutputAsset[],
  previousId?: string,
): NativeOutputAsset[] {
  if (!updatedList.length) return currentList;
  const map = new Map<string, NativeOutputAsset>();
  for (const item of updatedList) {
    map.set(item.id, item);
  }
  if (previousId && updatedList.length === 1) {
    map.set(previousId, updatedList[0]);
  }
  return currentList.map((item) => {
    const next = map.get(item.id);
    return next ? { ...item, ...next } : item;
  });
}

export function applyNativeOutputPatchSingle(
  current: NativeOutputAsset | null,
  updatedList: NativeOutputAsset[],
  previousId?: string,
): NativeOutputAsset | null {
  if (!current || !updatedList.length) return current;
  const matched = updatedList.find(
    (item) =>
      item.id === current.id
      || (Boolean(previousId) && updatedList.length === 1 && current.id === previousId),
  );
  return matched ? { ...current, ...matched } : current;
}

const DEFAULT_PAGE_META: NativePageMeta = {
  page: 1,
  pageSize: 48,
  total: 0,
  totalPages: 1,
};

export function useGalleryState({
  tab,
  desktop,
  pushToast,
  onUseReverseFile,
  onRequestPageTurn,
  navBusy = false,
}: {
  tab: MainTab;
  desktop: boolean;
  pushToast: (message: string, tone?: ToastItem['tone']) => void;
  onUseReverseFile?: (file: File, label?: string) => void;
  onRequestPageTurn?: (targetPage: number, edge: 'first' | 'last') => void;
  navBusy?: boolean;
}) {
  const [galleryError, setGalleryError] = useState('');
  const [nativeViewerSelection, setNativeViewer] = useState<NativeOutputAsset | null>(null);
  const [nativeViewerList, setNativeViewerList] = useState<NativeOutputAsset[]>([]);
  const [nativePageMeta, setNativePageMeta] = useState<NativePageMeta>(DEFAULT_PAGE_META);
  const [nativeFavOverrides, setNativeFavOverrides] = useState<Record<string, boolean>>({});
  const [nativeImgBedOverrides, setNativeImgBedOverrides] = useState<Record<string, ImgBedAssetInfo | null>>({});
  const [nativeDeletedIds, setNativeDeletedIds] = useState<Set<string>>(() => new Set());
  const [nativeRefreshToken, setNativeRefreshToken] = useState(0);
  const [nativeImageAction, setNativeImageAction] = useState<ImageActionMode | null>(null);
  const importingNativeRef = nativeImageAction !== null;
  const [confirmDeleteNative, setConfirmDeleteNative] = useState<NativeOutputAsset | null>(null);

  const nativeViewer = useMemo(() => {
    if (!nativeViewerSelection || nativeDeletedIds.has(nativeViewerSelection.id)) return null;
    const hasFav = Object.prototype.hasOwnProperty.call(nativeFavOverrides, nativeViewerSelection.id);
    const hasImgBed = Object.prototype.hasOwnProperty.call(nativeImgBedOverrides, nativeViewerSelection.id);
    if (!hasFav && !hasImgBed) return nativeViewerSelection;
    return {
      ...nativeViewerSelection,
      ...(hasFav ? { favorite: nativeFavOverrides[nativeViewerSelection.id] } : {}),
      ...(hasImgBed ? { imgbed: nativeImgBedOverrides[nativeViewerSelection.id] } : {}),
    };
  }, [nativeViewerSelection, nativeFavOverrides, nativeImgBedOverrides, nativeDeletedIds]);

  const activeViewerItem: ViewerItem | null = tab === '作品' && nativeViewer
    ? { kind: 'native', asset: nativeViewer }
    : null;

  const inlineViewer = desktop && tab === '作品';

  const nativeNavList = useMemo(
    () => nativeViewerList
      .filter((a) => !nativeDeletedIds.has(a.id))
      .map((a) => {
        const hasFav = Object.prototype.hasOwnProperty.call(nativeFavOverrides, a.id);
        const hasImgBed = Object.prototype.hasOwnProperty.call(nativeImgBedOverrides, a.id);
        if (!hasFav && !hasImgBed) return a;
        return {
          ...a,
          ...(hasFav ? { favorite: nativeFavOverrides[a.id] } : {}),
          ...(hasImgBed ? { imgbed: nativeImgBedOverrides[a.id] } : {}),
        };
      }),
    [nativeViewerList, nativeDeletedIds, nativeFavOverrides, nativeImgBedOverrides],
  );

  const syncNativePageData = useCallback((ordered: NativeOutputAsset[], meta: NativePageMeta) => {
    setNativeViewerList(ordered);
    setNativePageMeta(meta);
  }, []);

  const pageLocalIndex = activeViewerItem
    ? nativeNavList.findIndex((a) => a.id === activeViewerItem.asset.id)
    : -1;
  const globalPageOffset = Math.max(0, (nativePageMeta.page - 1) * nativePageMeta.pageSize);
  const activeNavCount = activeViewerItem && pageLocalIndex >= 0
    ? Math.max(nativePageMeta.total, globalPageOffset + nativeNavList.length)
    : 0;
  const activeNavIndex = activeViewerItem && pageLocalIndex >= 0
    ? globalPageOffset + pageLocalIndex
    : -1;
  const nextPreviewUrl = activeViewerItem && pageLocalIndex >= 0 && pageLocalIndex + 1 < nativeNavList.length
    ? (nativeNavList[pageLocalIndex + 1].preview_url || null)
    : null;

  const closeViewers = useCallback(() => {
    setNativeViewer(null);
  }, []);

  const stepActiveViewer = useCallback((delta: number) => {
    if (!activeViewerItem || pageLocalIndex < 0 || navBusy || delta === 0) return;
    const nextLocal = pageLocalIndex + delta;
    if (nextLocal >= 0 && nextLocal < nativeNavList.length) {
      setNativeViewer(nativeNavList[nextLocal]);
      return;
    }
    if (delta > 0 && nativePageMeta.page < nativePageMeta.totalPages) {
      onRequestPageTurn?.(nativePageMeta.page + 1, 'first');
      return;
    }
    if (delta < 0 && nativePageMeta.page > 1) {
      onRequestPageTurn?.(nativePageMeta.page - 1, 'last');
    }
  }, [activeViewerItem, pageLocalIndex, navBusy, nativeNavList, nativePageMeta, onRequestPageTurn]);

  async function favoriteNative(asset: NativeOutputAsset) {
    setGalleryError('');
    const nextVal = !asset.favorite;
    setNativeFavOverrides((curr) => ({ ...curr, [asset.id]: nextVal }));
    try {
      const updated = await favoriteNativeOutput(asset.id, nextVal);
      setNativeFavOverrides((curr) => ({ ...curr, [updated.id]: updated.favorite }));
      setNativeViewer((curr) => (curr?.id === updated.id ? { ...curr, favorite: updated.favorite } : curr));
      pushToast(updated.favorite ? '已收藏原生作品' : '已取消收藏', 'info');
    } catch (cause) {
      setNativeFavOverrides((curr) => ({ ...curr, [asset.id]: asset.favorite }));
      const msg = apiMessage(cause);
      setGalleryError(msg);
      pushToast(msg, 'error');
    }
  }

  async function reverseNativeOutput(asset: NativeOutputAsset) {
    if (nativeImageAction) return;
    if (!isReversibleImageMime(asset.mime)) {
      pushToast('当前原生作品不是可反推的图片格式', 'warning');
      return;
    }
    if (!onUseReverseFile) return;
    setNativeImageAction('reverse');
    setGalleryError('');
    try {
      const bytes = await fetchNativeOutputBytes(asset.content_url);
      const copy = new Uint8Array(bytes.byteLength);
      copy.set(bytes);
      const file = new File([copy.buffer], asset.filename || 'native-image.png', {
        type: asset.mime || 'image/png',
      });
      closeViewers();
      onUseReverseFile(file, asset.filename ? `原生作品 · ${asset.filename}` : '原生作品');
    } catch (cause) {
      const msg = `准备反推图片失败：${apiMessage(cause)}`;
      setGalleryError(msg);
      pushToast(msg, 'error');
    } finally {
      setNativeImageAction(null);
    }
  }

  async function removeNative(asset: NativeOutputAsset) {
    setGalleryError('');
    try {
      await deleteNativeOutput(asset.id);
      setNativeDeletedIds((curr) => new Set([...curr, asset.id]));
      setNativeViewer((curr) => (curr?.id === asset.id ? null : curr));
      setNativeRefreshToken((n) => n + 1);
      pushToast('已将原生作品移入 Google Drive 回收站', 'success');
    } catch (cause) {
      const msg = `删除失败：${apiMessage(cause)}`;
      setGalleryError(msg);
      pushToast(msg, 'error');
    }
  }

  async function batchRemoveNative(ids: string[]) {
    const removedIds = new Set<string>();
    let batchError = '';
    setGalleryError('');
    for (const id of ids) {
      try {
        await deleteNativeOutput(id);
        removedIds.add(id);
      } catch (cause) {
        batchError = `批量移至回收站失败：${apiMessage(cause)}`;
        break;
      }
    }
    if (removedIds.size > 0) {
      setNativeDeletedIds((curr) => new Set([...curr, ...removedIds]));
      setNativeViewer((curr) => (curr && removedIds.has(curr.id) ? null : curr));
      setNativeRefreshToken((n) => n + 1);
    }
    if (!batchError) pushToast(`已将 ${removedIds.size} 件原生作品移入 Google Drive 回收站`, 'success');
    return { removedIds: [...removedIds], error: batchError };
  }

  async function batchDownloadNative(ids: string[], mode: ImageDownloadMode) {
    if (!ids.length) return { error: '' };
    if (ids.length > NATIVE_BATCH_DOWNLOAD_LIMIT) {
      const msg = `原生 Drive 作品单次最多打包 ${NATIVE_BATCH_DOWNLOAD_LIMIT} 件，当前已选 ${ids.length} 件，请分批选择`;
      setGalleryError(msg);
      pushToast(msg, 'error');
      return { error: msg };
    }
    setGalleryError('');
    try {
      const ticket = await createNativeBatchDownload(ids, mode === 'clean');
      triggerFileDownload(ticket.download_url, ticket.filename);
      const modeHint = mode === 'clean' && ticket.strippable_count > 0
        ? (ticket.skipped_strip_count > 0
          ? `（${ticket.strippable_count} 张图片已去元数据，${ticket.skipped_strip_count} 个非图片保留原文件）`
          : '（已去除图片元数据）')
        : '';
      pushToast(`正在从 Drive 打包下载 ${ticket.item_count} 件原生作品${modeHint}`, 'success');
      return { error: '' };
    } catch (cause) {
      const msg = `批量打包下载失败：${apiMessage(cause)}`;
      setGalleryError(msg);
      pushToast(msg, 'error');
      return { error: msg };
    }
  }

  const patchNativeOutputs = useCallback((updatedList: NativeOutputAsset[], opts?: PatchNativeOutputsOptions) => {
    if (!updatedList.length) return;
    const previousId = opts?.previousId;
    const renamedSingle = Boolean(previousId && updatedList.length === 1 && previousId !== updatedList[0].id);
    if (renamedSingle && previousId) {
      const nextId = updatedList[0].id;
      setNativeFavOverrides((curr) => {
        if (!Object.prototype.hasOwnProperty.call(curr, previousId)) return curr;
        const next = { ...curr, [nextId]: curr[previousId] };
        delete next[previousId];
        return next;
      });
    }
    setNativeImgBedOverrides((curr) => {
      const next = { ...curr };
      if (renamedSingle && previousId) {
        delete next[previousId];
      }
      for (const item of updatedList) {
        next[item.id] = item.imgbed ?? null;
      }
      return next;
    });
    setNativeViewer((curr) => applyNativeOutputPatchSingle(curr, updatedList, previousId));
    setNativeViewerList((curr) => applyNativeOutputPatches(curr, updatedList, previousId));
    if (opts?.refresh) {
      setNativeRefreshToken((n) => n + 1);
    }
  }, []);

  return {
    galleryError,
    setGalleryError,
    patchNativeOutputs,
    nativeViewer,
    setNativeViewer,
    setNativeViewerList,
    syncNativePageData,
    nativePageMeta,
    nativeFavOverrides,
    nativeImgBedOverrides,
    nativeDeletedIds,
    nativeRefreshToken,
    importingNativeRef,
    nativeImageAction,
    activeViewerItem,
    activeNavCount,
    activeNavIndex,
    nextPreviewUrl,
    inlineViewer,
    confirmDeleteNative,
    setConfirmDeleteNative,
    closeViewers,
    stepActiveViewer,
    favoriteNative,
    reverseNativeOutput,
    removeNative,
    batchRemoveNative,
    batchDownloadNative,
  };
}
