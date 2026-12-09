import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { createPortal } from 'react-dom';
import {
  ArrowDown,
  ArrowLeftRight,
  ArrowUp,
  Bot,
  Check,
  ChevronDown,
  ChevronRight,
  Columns2,
  Copy,
  Eye,
  EyeOff,
  Grid2x2,
  Image as ImageIcon,
  Layers,
  ListPlus,
  Loader2,
  Lock,
  Maximize2,
  Plus,
  RotateCcw,
  Send,
  Sparkles,
  Square,
  SquareDashed,
  Trash2,
  Unlock,
  Upload,
  X,
} from 'lucide-react';
import { apiMessage, type GpuWorkflow } from '../lib/gpu-api';
import {
  cancelLlmGeneration,
  getLlmConfig,
  getLlmGeneration,
  listLlmPresets,
  resolveEffectiveTargetProvider,
  startLlmGeneration,
  subscribeLlmGenerationStream,
  type LlmConfig,
  type LlmGeneration,
  type LlmPreset,
  type LlmStreamSnapshot,
} from '../lib/llm-api';
import {
  MOSS_AI_LAYOUT_PRESET_ID,
  MOSS_CANVAS_TYPES,
  MOSS_ITEM_LABELS,
  MOSS_LABEL_SHORT,
  MOSS_LAYOUT_PRESETS,
  applyLlmMossLayoutToDraft,
  buildBlankMossLayoutDraft,
  buildMossLayoutDraftSnapshotForLlm,
  buildMossLayoutPreset,
  buildNumberedBoxInstructionTemplate,
  compileMossLayout,
  extractMossLayoutFromExtractedPng,
  fitMossLayoutToCanvas,
  parseMossLayoutPrompt,
  snap16,
  type MossBBox,
  type MossCanvasType,
  type MossItemLabel,
  type MossLayoutDraft,
  type MossLayoutItem,
  type MossLayoutReferenceImage,
} from '../lib/moss-layout';
import { extractPng, MAX_IMAGE } from '../lib/png-workflow';
import { useBodyScrollLock } from '../lib/modal-scroll-lock';
import { keyId } from '../lib/ui-helpers';
import modalStyles from './MossLayoutModal.module.css';

const QUICK_SIZES: ReadonlyArray<readonly [string, number, number]> = [
  ['SFT 1K 竖', 832, 1248],
  ['Base 1K 竖', 896, 1344],
  ['2K 竖版精排', 1664, 2496],
  ['2K 横版展开', 2496, 1664],
];

type DragMode = 'move' | 'nw' | 'ne' | 'sw' | 'se';

interface DragState {
  idx: number;
  mode: DragMode;
  startX: number;
  startY: number;
  rectW: number;
  rectH: number;
  orig: MossBBox;
}

export interface MossLayoutApplyPayload {
  prompt: string;
  width: number;
  height: number;
  hasTextItems: boolean;
}

export interface MossLayoutModalProps {
  width: number;
  height: number;
  currentPrompt: string;
  currentNegativePrompt?: string;
  workflow?: GpuWorkflow | null;
  paramsSnapshot?: Record<string, unknown>;
  defaultTrigger?: string;
  initialTab?: 'inspector' | 'ai';
  initialReference?: MossLayoutReferenceImage | null;
  recentReferences?: MossLayoutReferenceImage[];
  onOpenLlmSettings?: () => void;
  onClose: () => void;
  onApply: (payload: MossLayoutApplyPayload) => void;
}

function buildBlankFourPanelDraft(width: number, height: number): MossLayoutDraft {
  const W = snap16(width, 832);
  const H = snap16(height, 1248);
  const padX = Math.max(16, Math.round(W * 0.04));
  const padY = Math.max(16, Math.round(H * 0.04));
  const gapX = Math.max(16, Math.round(W * 0.03));
  const gapY = Math.max(16, Math.round(H * 0.03));
  const midX = Math.round(W / 2);
  const midY = Math.round(H / 2);
  const halfGapX = Math.round(gapX / 2);
  const halfGapY = Math.round(gapY / 2);

  return {
    width: W,
    height: H,
    bbox_coord_space: 'abs',
    bbox_format: 'xyxy',
    summary: {
      canvas: 'multi_panel',
      meta: ['comic', 'storyboard'],
      caption: 'A crisp four-panel illustrated visual layout with cohesive lighting, clean framing, and distinct focal composition.',
    },
    items: [
      {
        label: 'character',
        caption: 'Top-left focal panel #1.',
        bbox: [padX, padY, midX - halfGapX, midY - halfGapY],
      },
      {
        label: 'object',
        caption: 'Top-right focal panel #2.',
        bbox: [midX + halfGapX, padY, W - padX, midY - halfGapY],
      },
      {
        label: 'character',
        caption: 'Bottom-left focal panel #3.',
        bbox: [padX, midY + halfGapY, midX - halfGapX, H - padY],
      },
      {
        label: 'text',
        caption: 'Bottom-right headline or dialogue box #4.',
        text: '标题 / 台词',
        bbox: [midX + halfGapX, midY + halfGapY, W - padX, H - padY],
      },
    ],
  };
}

export function MossLayoutModal({
  width,
  height,
  currentPrompt,
  currentNegativePrompt = '',
  workflow = null,
  paramsSnapshot = {},
  defaultTrigger = '',
  initialTab = 'inspector',
  initialReference = null,
  recentReferences = [],
  onOpenLlmSettings,
  onClose,
  onApply,
}: MossLayoutModalProps) {
  const [draft, setDraft] = useState<MossLayoutDraft>(() => {
    const parsed = parseMossLayoutPrompt(currentPrompt, width, height);
    if (parsed.ok && parsed.draft) {
      return parsed.outOfBounds
        ? fitMossLayoutToCanvas(parsed.draft, snap16(width, 832), snap16(height, 1248))
        : parsed.draft;
    }
    if (initialReference?.prompt) {
      const refW = snap16(initialReference.width ?? width, 832);
      const refH = snap16(initialReference.height ?? height, 1248);
      const parsedRef = parseMossLayoutPrompt(initialReference.prompt, refW, refH);
      if (parsedRef.ok && parsedRef.draft) {
        return parsedRef.outOfBounds ? fitMossLayoutToCanvas(parsedRef.draft, refW, refH) : parsedRef.draft;
      }
    }
    return buildMossLayoutPreset('poster-guochao', snap16(width, 832), snap16(height, 1248), {
      triggerPrefix: defaultTrigger,
    });
  });

  const [selectedIdx, setSelectedIdx] = useState(0);
  const [presetId, setPresetId] = useState<string>(() => {
    const parsed = parseMossLayoutPrompt(currentPrompt, width, height);
    if (parsed.ok) return '';
    if (initialReference?.prompt && parseMossLayoutPrompt(initialReference.prompt, width, height).ok) return '';
    return 'poster-guochao';
  });
  const [customWidthText, setCustomWidthText] = useState(() => String(draft.width));
  const [customHeightText, setCustomHeightText] = useState(() => String(draft.height));
  const [metaText, setMetaText] = useState(() => (draft.summary.meta || []).join(', '));
  const [rightTab, setRightTab] = useState<'inspector' | 'ai'>(initialTab);
  const [jsonOpen, setJsonOpen] = useState(false);
  const [importText, setImportText] = useState('');
  const [error, setError] = useState('');
  const [notice, setNotice] = useState('');

  // Reference image comparison & PNG backfill state
  const [uploadedRefs, setUploadedRefs] = useState<MossLayoutReferenceImage[]>([]);
  const [activeRefId, setActiveRefId] = useState<string>(() => initialReference?.id || '');
  const [refViewMode, setRefViewMode] = useState<'overlay' | 'side'>('overlay');
  const [overlayVisible, setOverlayVisible] = useState(true);
  const [overlayOpacity, setOverlayOpacity] = useState(55);
  const [peekOriginal, setPeekOriginal] = useState(false);
  const [syncSideHighlight, setSyncSideHighlight] = useState(true);
  const [refNaturalSize, setRefNaturalSize] = useState<{ width: number; height: number } | null>(null);
  const [stageDragOver, setStageDragOver] = useState(false);
  const [importingRefFile, setImportingRefFile] = useState(false);

  // AI layout fill linkage state
  const [llmConfig, setLlmConfig] = useState<LlmConfig | null>(null);
  const [llmPresets, setLlmPresets] = useState<LlmPreset[]>([]);
  const [llmLoaded, setLlmLoaded] = useState(false);
  const [selectedLlmPresetId, setSelectedLlmPresetId] = useState<string>(MOSS_AI_LAYOUT_PRESET_ID);
  const [overrideProviderId, setOverrideProviderId] = useState<string>('');
  const [lockCoordinates, setLockCoordinates] = useState(true);
  const [autoBackfill, setAutoBackfill] = useState(false);
  const [aiInput, setAiInput] = useState('');
  const [aiFollowup, setAiFollowup] = useState('');
  const [aiSubmitting, setAiSubmitting] = useState(false);
  const [aiGen, setAiGen] = useState<LlmGeneration | null>(null);
  const [aiStreamState, setAiStreamState] = useState<'idle' | 'running' | 'completed' | 'cancelled' | 'failed'>('idle');
  const [aiThinking, setAiThinking] = useState('');
  const [aiRaw, setAiRaw] = useState('');
  const [aiResultJson, setAiResultJson] = useState<unknown>(null);
  const [aiError, setAiError] = useState('');

  const stageRef = useRef<HTMLDivElement | null>(null);
  const dragRef = useRef<DragState | null>(null);
  const refFileInputRef = useRef<HTMLInputElement | null>(null);
  const createdBlobUrlsRef = useRef<string[]>([]);
  const mountedRef = useRef(true);
  const aiSubmitSeqRef = useRef(0);
  const aiUnsubRef = useRef<(() => void) | null>(null);
  const metaEditingRef = useRef(false);
  const aiTextareaRef = useRef<HTMLTextAreaElement | null>(null);
  const draftRef = useRef<MossLayoutDraft>(draft);
  draftRef.current = draft;
  const lockCoordinatesRef = useRef<boolean>(lockCoordinates);
  lockCoordinatesRef.current = lockCoordinates;
  const autoBackfillRef = useRef<boolean>(autoBackfill);
  autoBackfillRef.current = autoBackfill;

  const allReferences = useMemo<MossLayoutReferenceImage[]>(() => {
    const out: MossLayoutReferenceImage[] = [];
    const seenIds = new Set<string>();
    const seenUrls = new Set<string>();
    const pushUnique = (item: MossLayoutReferenceImage | null | undefined) => {
      if (!item || !item.imageUrl) return;
      if (seenIds.has(item.id) || seenUrls.has(item.imageUrl)) return;
      seenIds.add(item.id);
      seenUrls.add(item.imageUrl);
      out.push(item);
    };
    pushUnique(initialReference);
    uploadedRefs.forEach(pushUnique);
    recentReferences.forEach(pushUnique);
    return out;
  }, [initialReference, uploadedRefs, recentReferences]);

  const activeRef = useMemo(
    () => (activeRefId ? allReferences.find((r) => r.id === activeRefId) || null : null),
    [activeRefId, allReferences],
  );

  useEffect(() => {
    setCustomWidthText(String(draft.width));
    setCustomHeightText(String(draft.height));
  }, [draft.width, draft.height]);

  useEffect(() => {
    setRefNaturalSize(null);
    setPeekOriginal(false);
  }, [activeRef?.imageUrl]);

  useBodyScrollLock(true);

  useEffect(() => {
    const isTypingTarget = (target: EventTarget | null) => {
      const el = target as HTMLElement | null;
      if (!el) return false;
      return (
        el.tagName === 'INPUT'
        || el.tagName === 'TEXTAREA'
        || el.tagName === 'SELECT'
        || el.isContentEditable
      );
    };
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        e.preventDefault();
        onClose();
        return;
      }
      if (e.code === 'Space' && !e.repeat && activeRef && refViewMode === 'overlay' && !isTypingTarget(e.target)) {
        e.preventDefault();
        setPeekOriginal(true);
      }
    };
    const onKeyUp = (e: KeyboardEvent) => {
      if (e.code === 'Space') {
        setPeekOriginal(false);
      }
    };
    const onBlur = () => setPeekOriginal(false);
    window.addEventListener('keydown', onKeyDown);
    window.addEventListener('keyup', onKeyUp);
    window.addEventListener('blur', onBlur);
    return () => {
      window.removeEventListener('keydown', onKeyDown);
      window.removeEventListener('keyup', onKeyUp);
      window.removeEventListener('blur', onBlur);
    };
  }, [onClose, activeRef, refViewMode]);

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
      aiSubmitSeqRef.current += 1;
      aiUnsubRef.current?.();
      aiUnsubRef.current = null;
      createdBlobUrlsRef.current.forEach((url) => URL.revokeObjectURL(url));
      createdBlobUrlsRef.current = [];
    };
  }, []);

  const draftMetaJoined = (draft.summary.meta || []).join(', ');
  useEffect(() => {
    if (!metaEditingRef.current) {
      setMetaText(draftMetaJoined);
    }
  }, [draftMetaJoined]);

  // Load LLM config & presets lazily when switching to AI tab
  useEffect(() => {
    if (rightTab !== 'ai' || llmLoaded) return;
    let alive = true;
    void Promise.all([getLlmConfig(), listLlmPresets('creation')])
      .then(([cfg, list]) => {
        if (!alive) return;
        setLlmConfig(cfg);
        setLlmPresets(list);
        if (list.some((p) => p.id === MOSS_AI_LAYOUT_PRESET_ID)) {
          setSelectedLlmPresetId(MOSS_AI_LAYOUT_PRESET_ID);
        } else if (list[0]) {
          setSelectedLlmPresetId(list[0].id);
        }
        setLlmLoaded(true);
      })
      .catch((cause) => {
        if (alive) setAiError(apiMessage(cause));
      });
    return () => {
      alive = false;
    };
  }, [rightTab, llmLoaded]);

  const safeIdx = Math.min(selectedIdx, Math.max(0, draft.items.length - 1));
  const selectedItem = draft.items[safeIdx] || null;

  const compiledPreview = useMemo(() => {
    try {
      return { ok: true, json: compileMossLayout(draft), error: '' };
    } catch (e) {
      return { ok: false, json: '', error: e instanceof Error ? e.message : String(e) };
    }
  }, [draft]);

  const centeredPreview = useMemo(() => {
    if (!selectedItem) return null;
    const [x1, y1, x2, y2] = selectedItem.bbox;
    const hw = Math.trunc(draft.width / 2);
    const hh = Math.trunc(draft.height / 2);
    return [y1 - hh, x1 - hw, y2 - hh, x2 - hw];
  }, [selectedItem, draft.width, draft.height]);

  const selectedLlmPreset = useMemo(
    () => llmPresets.find((p) => p.id === selectedLlmPresetId) || null,
    [llmPresets, selectedLlmPresetId],
  );

  const llmTarget = useMemo(
    () =>
      resolveEffectiveTargetProvider(llmConfig, {
        overrideProviderId: overrideProviderId || null,
        preset: selectedLlmPreset,
        hasAttachedImages: false,
      }),
    [llmConfig, overrideProviderId, selectedLlmPreset],
  );

  const aiParsedPreview = useMemo(() => {
    if (!aiResultJson && !aiRaw.trim()) return null;
    const source = aiResultJson ?? aiRaw;
    const res = applyLlmMossLayoutToDraft(draft, source, { preserveCoordinates: lockCoordinates });
    return res.ok ? res : null;
  }, [aiResultJson, aiRaw, draft, lockCoordinates]);

  const applyPreset = (id: string) => {
    setPresetId(id);
    if (id === '__empty__') {
      setDraft(buildBlankMossLayoutDraft(draft.width, draft.height, { triggerPrefix: defaultTrigger }));
      setLockCoordinates(false);
      setSelectedIdx(0);
      setError('');
      setNotice(`已切换为空白画布（${draft.width}×${draft.height}），可自由设定尺寸并添加画框或交给 AI 规划`);
      return;
    }
    if (id === '__blank4__') {
      setDraft(buildBlankFourPanelDraft(draft.width, draft.height));
    } else {
      setDraft(buildMossLayoutPreset(id, draft.width, draft.height, { triggerPrefix: defaultTrigger }));
    }
    setSelectedIdx(0);
    setError('');
    setNotice('');
  };

  const changeCanvasSize = useCallback((nextW: number, nextH: number) => {
    const clampedW = Math.min(4096, snap16(nextW, 832));
    const clampedH = Math.min(4096, snap16(nextH, 1248));
    setDraft((old) => fitMossLayoutToCanvas(old, clampedW, clampedH));
    setCustomWidthText(String(clampedW));
    setCustomHeightText(String(clampedH));
    setError('');
  }, []);

  const commitCustomSize = useCallback(
    (rawW = customWidthText, rawH = customHeightText) => {
      const parsedW = Number(rawW);
      const parsedH = Number(rawH);
      const nextW = Number.isFinite(parsedW) && parsedW > 0 ? parsedW : draft.width;
      const nextH = Number.isFinite(parsedH) && parsedH > 0 ? parsedH : draft.height;
      changeCanvasSize(nextW, nextH);
    },
    [customWidthText, customHeightText, draft.width, draft.height, changeCanvasSize],
  );

  const applyReferencePromptToDraft = useCallback(
    (ref: MossLayoutReferenceImage, silent = false) => {
      if (!ref.prompt) {
        if (!silent) setError('该参照图未携带可解析的 MOSS 坐标提示词');
        return false;
      }
      const targetW = snap16(ref.width || refNaturalSize?.width || draftRef.current.width, 832);
      const targetH = snap16(ref.height || refNaturalSize?.height || draftRef.current.height, 1248);
      const parsed = parseMossLayoutPrompt(ref.prompt, targetW, targetH);
      if (!parsed.ok || !parsed.draft) {
        if (!silent) setError(parsed.error || '参照图中的提示词不是有效的 MOSS 坐标 JSON');
        return false;
      }
      const nextDraft = parsed.outOfBounds
        ? fitMossLayoutToCanvas(parsed.draft, targetW, targetH)
        : parsed.draft;
      setDraft(nextDraft);
      setPresetId('');
      setSelectedIdx(0);
      setError('');
      if (!silent) {
        setNotice(`已从「${ref.label}」回填 ${nextDraft.items.length} 个画框与提示词（${nextDraft.width}×${nextDraft.height}）`);
      }
      return true;
    },
    [refNaturalSize],
  );

  const handleImportReferenceFile = useCallback(
    async (file: File) => {
      if (!file.type.startsWith('image/') && !/\.(png|jpe?g|webp)$/i.test(file.name)) {
        setError('请拖入或选择 PNG / WebP / JPG 图片文件');
        return;
      }
      setImportingRefFile(true);
      setError('');
      try {
        const blobUrl = URL.createObjectURL(file);
        createdBlobUrlsRef.current.push(blobUrl);

        let extractedPrompt = '';
        let extractedW: number | undefined;
        let extractedH: number | undefined;
        let extractedSeed: number | null = null;

        const isPng = file.type === 'image/png' || /\.png$/i.test(file.name);
        if (isPng && file.size <= MAX_IMAGE) {
          try {
            const bytes = new Uint8Array(await file.arrayBuffer());
            const extracted = await extractPng(bytes, { allowParametersOnly: true });
            const moss = extractMossLayoutFromExtractedPng(extracted);
            if (moss.found) extractedPrompt = moss.prompt;
            extractedW = moss.width;
            extractedH = moss.height;
            extractedSeed = moss.seed ?? null;
          } catch {
            // Non-ComfyUI PNG or unreadable chunks: still load as reference image
          }
        }

        const refItem: MossLayoutReferenceImage = {
          id: `upload:${Date.now()}:${file.name}`,
          label: file.name,
          imageUrl: blobUrl,
          ...(extractedPrompt ? { prompt: extractedPrompt } : {}),
          ...(extractedW ? { width: extractedW } : {}),
          ...(extractedH ? { height: extractedH } : {}),
          ...(extractedSeed !== null ? { seed: extractedSeed } : {}),
          source: 'upload',
        };
        setUploadedRefs((prev) => [refItem, ...prev]);
        setActiveRefId(refItem.id);
        setOverlayVisible(true);

        if (extractedPrompt) {
          const targetW = snap16(extractedW || draftRef.current.width, 832);
          const targetH = snap16(extractedH || draftRef.current.height, 1248);
          const parsed = parseMossLayoutPrompt(extractedPrompt, targetW, targetH);
          if (parsed.ok && parsed.draft) {
            const nextDraft = parsed.outOfBounds
              ? fitMossLayoutToCanvas(parsed.draft, targetW, targetH)
              : parsed.draft;
            setDraft(nextDraft);
            setPresetId('');
            setSelectedIdx(0);
            setNotice(`已导入「${file.name}」为对照原图，并自动回填 ${nextDraft.items.length} 个坐标框与提示词（${nextDraft.width}×${nextDraft.height}）`);
          } else {
            setNotice(`已载入「${file.name}」为对照原图（内嵌坐标解析失败，可手动微调）`);
          }
        } else {
          setNotice(`已载入「${file.name}」为对照原图（未检出内嵌 MOSS 坐标，仅铺底对照）`);
        }
      } catch (cause) {
        setError(`导入对照图失败：${apiMessage(cause)}`);
      } finally {
        setImportingRefFile(false);
      }
    },
    [],
  );

  const updateItem = useCallback((idx: number, patch: Partial<MossLayoutItem>) => {
    setDraft((old) => ({
      ...old,
      items: old.items.map((it, i) => (i === idx ? { ...it, ...patch } : it)),
    }));
  }, []);

  const updateItemBox = (idx: number, edgeIdx: 0 | 1 | 2 | 3, rawVal: string) => {
    const val = Math.round(Number(rawVal) || 0);
    setDraft((old) => ({
      ...old,
      items: old.items.map((it, i) => {
        if (i !== idx) return it;
        const box: MossBBox = [...it.bbox];
        box[edgeIdx] = val;
        return { ...it, bbox: box };
      }),
    }));
  };

  const addItem = (label: MossItemLabel) => {
    const W = draft.width;
    const H = draft.height;
    const w = Math.max(64, Math.round(W * 0.36));
    const h = Math.max(64, Math.round(H * (label === 'text' ? 0.14 : 0.34)));
    // Slight cascading offset so newly added boxes don't stack completely invisibly
    const offsetStep = (draft.items.length % 5) * 24;
    const x1 = Math.max(0, Math.min(W - w, Math.round((W - w) / 2) + offsetStep - 48));
    const y1 = Math.max(0, Math.min(H - h, Math.round((H - h) / 2) + offsetStep - 48));
    const newItem: MossLayoutItem = {
      label,
      caption:
        label === 'text'
          ? 'Crisp bold headline typography centered in box.'
          : label === 'character'
            ? 'Hero character focal figure positioned cleanly within frame.'
            : 'Focused detail inset or scene prop inside this region.',
      ...(label === 'text' ? { text: '主视觉标题' } : {}),
      bbox: [x1, y1, Math.min(W, x1 + w), Math.min(H, y1 + h)],
    };
    const nextIndex = draftRef.current.items.length;
    setDraft((old) => ({ ...old, items: [...old.items, newItem] }));
    setSelectedIdx(nextIndex);
    setError('');
  };

  const removeItem = (idx: number) => {
    const remaining = draftRef.current.items.length - 1;
    setDraft((old) => ({
      ...old,
      items: old.items.filter((_, i) => i !== idx),
    }));
    if (remaining <= 0) {
      setLockCoordinates(false);
    }
    setSelectedIdx((i) => Math.max(0, i >= idx ? i - 1 : i));
    setError('');
  };

  const moveItemLayer = (idx: number, delta: -1 | 1) => {
    const target = idx + delta;
    if (target < 0 || target >= draft.items.length) return;
    setDraft((old) => {
      const items = [...old.items];
      const [moved] = items.splice(idx, 1);
      items.splice(target, 0, moved);
      return { ...old, items };
    });
    setSelectedIdx(target);
  };

  const startDrag = (e: React.PointerEvent<HTMLElement>, idx: number, mode: DragMode) => {
    e.preventDefault();
    e.stopPropagation();
    setSelectedIdx(idx);
    const stageEl = stageRef.current;
    if (!stageEl) return;
    const rect = stageEl.getBoundingClientRect();
    const box = draft.items[idx]?.bbox;
    if (!box || rect.width <= 0 || rect.height <= 0) return;
    dragRef.current = {
      idx,
      mode,
      startX: e.clientX,
      startY: e.clientY,
      rectW: rect.width,
      rectH: rect.height,
      orig: [...box],
    };
    e.currentTarget.setPointerCapture?.(e.pointerId);
  };

  const onDragMove = (e: React.PointerEvent<HTMLElement>) => {
    const d = dragRef.current;
    if (!d) return;
    e.stopPropagation();
    const dxPx = ((e.clientX - d.startX) / d.rectW) * draft.width;
    const dyPx = ((e.clientY - d.startY) / d.rectH) * draft.height;
    const [ox1, oy1, ox2, oy2] = d.orig;
    const minSize = 24;
    let next: MossBBox;
    if (d.mode === 'move') {
      const bw = ox2 - ox1;
      const bh = oy2 - oy1;
      const x1 = Math.max(0, Math.min(draft.width - bw, Math.round(ox1 + dxPx)));
      const y1 = Math.max(0, Math.min(draft.height - bh, Math.round(oy1 + dyPx)));
      next = [x1, y1, x1 + bw, y1 + bh];
    } else {
      let x1 = ox1;
      let y1 = oy1;
      let x2 = ox2;
      let y2 = oy2;
      if (d.mode === 'nw' || d.mode === 'sw') {
        x1 = Math.max(0, Math.min(ox2 - minSize, Math.round(ox1 + dxPx)));
      }
      if (d.mode === 'ne' || d.mode === 'se') {
        x2 = Math.max(ox1 + minSize, Math.min(draft.width, Math.round(ox2 + dxPx)));
      }
      if (d.mode === 'nw' || d.mode === 'ne') {
        y1 = Math.max(0, Math.min(oy2 - minSize, Math.round(oy1 + dyPx)));
      }
      if (d.mode === 'sw' || d.mode === 'se') {
        y2 = Math.max(oy1 + minSize, Math.min(draft.height, Math.round(oy2 + dyPx)));
      }
      next = [x1, y1, x2, y2];
    }
    updateItem(d.idx, { bbox: next });
  };

  const endDrag = (e: React.PointerEvent<HTMLElement>) => {
    if (!dragRef.current) return;
    e.stopPropagation();
    if (e.currentTarget.hasPointerCapture?.(e.pointerId)) {
      e.currentTarget.releasePointerCapture(e.pointerId);
    }
    dragRef.current = null;
  };

  const handleBoxKeyDown = (e: React.KeyboardEvent<HTMLDivElement>, idx: number) => {
    const step = e.shiftKey ? 16 : 4;
    const box = draft.items[idx]?.bbox;
    if (!box) return;
    let dx = 0;
    let dy = 0;
    if (e.key === 'ArrowLeft') dx = -step;
    else if (e.key === 'ArrowRight') dx = step;
    else if (e.key === 'ArrowUp') dy = -step;
    else if (e.key === 'ArrowDown') dy = step;
    else return;
    e.preventDefault();
    const [x1, y1, x2, y2] = box;
    const bw = x2 - x1;
    const bh = y2 - y1;
    const nx1 = Math.max(0, Math.min(draft.width - bw, x1 + dx));
    const ny1 = Math.max(0, Math.min(draft.height - bh, y1 + dy));
    updateItem(idx, { bbox: [nx1, ny1, nx1 + bw, ny1 + bh] });
  };

  const importJsonDraft = () => {
    const res = parseMossLayoutPrompt(importText, draft.width, draft.height);
    if (!res.ok || !res.draft) {
      setError(res.error || 'JSON 格式无法识别');
      return;
    }
    const nextDraft = res.outOfBounds
      ? fitMossLayoutToCanvas(res.draft, draft.width, draft.height)
      : res.draft;
    setDraft(nextDraft);
    setSelectedIdx(0);
    setImportText('');
    setError('');
    setNotice(
      res.outOfBounds
        ? `已导入外部 MOSS 坐标布局，并将越界画框自动缩放适配至当前画布（${draft.width}×${draft.height}）`
        : '已导入外部 MOSS 坐标布局',
    );
  };

  const applyAiOutputToCanvas = useCallback((source: unknown, preserveCoords: boolean) => {
    const merged = applyLlmMossLayoutToDraft(draftRef.current, source, {
      preserveCoordinates: preserveCoords,
    });
    if (!merged.ok || !merged.draft) {
      setAiError(merged.error || '回填画框失败');
      return false;
    }
    setDraft(merged.draft);
    setSelectedIdx((cur) => Math.min(cur, Math.max(0, merged.draft!.items.length - 1)));
    setAiError('');
    setError('');
    setNotice(
      merged.preservedCoords
        ? `已将 AI 生成的提示词回填进 ${merged.updatedBoxes}/${merged.totalBoxes} 个画框（画框坐标已锁定保留）`
        : `已应用 AI 规划的 ${merged.totalBoxes} 个画框与提示词`,
    );
    return true;
  }, []);

  const handleInsertBoxNumber = (oneBasedIdx: number, label: MossItemLabel) => {
    const token = `#${oneBasedIdx}（${MOSS_LABEL_SHORT[label] || label}）：`;
    setAiInput((prev) => {
      if (!prev.trim()) return token;
      return prev.endsWith('\n') ? `${prev}${token}` : `${prev}\n${token}`;
    });
    window.requestAnimationFrame(() => {
      const el = aiTextareaRef.current;
      if (el) {
        el.focus();
        el.setSelectionRange(el.value.length, el.value.length);
      }
    });
  };

  const handleInsertNumberedTemplate = () => {
    const template = buildNumberedBoxInstructionTemplate(draft);
    setAiInput((prev) => (prev.trim() ? `${prev.trim()}\n\n${template}` : template));
    window.requestAnimationFrame(() => aiTextareaRef.current?.focus());
  };

  const applyAiSnapshot = useCallback(
    (snap: LlmStreamSnapshot, baseGen?: LlmGeneration | null, isTerminal = false) => {
      setAiStreamState(snap.state);
      setAiThinking(snap.thinking || '');
      setAiRaw(snap.raw_output || '');
      const nextJson = snap.parsed?.json_output ?? null;
      if (nextJson) {
        setAiResultJson(nextJson);
      } else if (snap.parsed?.positive) {
        setAiResultJson(snap.parsed.positive);
      }
      if (snap.state === 'failed' && snap.error_message) {
        setAiError(snap.error_message);
      }
      setAiGen((prev) => {
        const base = baseGen ?? prev;
        if (!base) return prev;
        return {
          ...base,
          state: snap.state,
          thinking: snap.thinking,
          raw_output: snap.raw_output,
          parsed: snap.parsed || base.parsed,
          usage: snap.usage ?? base.usage,
          truncated: snap.truncated,
          duration_ms: snap.duration_ms || base.duration_ms,
          error_code: snap.error_code,
          error_message: snap.error_message,
          warnings: snap.warnings || base.warnings,
        };
      });
      if (isTerminal && snap.state === 'completed' && autoBackfillRef.current) {
        const candidate = snap.parsed?.json_output ?? snap.parsed?.positive ?? snap.raw_output;
        if (candidate) {
          applyAiOutputToCanvas(candidate, lockCoordinatesRef.current);
        }
      }
    },
    [applyAiOutputToCanvas],
  );

  const submitAiLayout = async (isFollowup: boolean) => {
    if (aiSubmitting || aiStreamState === 'running') return;
    const promptText = (isFollowup ? aiFollowup : aiInput).trim();
    if (!promptText) {
      setAiError('请先描述整体画面或各个编号画框（#1、#2…）想生成的内容。');
      return;
    }
    if (!llmTarget.provider || !llmTarget.model || llmTarget.reason) {
      setAiError(llmTarget.reason || '请先前往设置配置可用的 LLM 渠道。');
      return;
    }

    setAiSubmitting(true);
    setAiError('');
    setNotice('');
    aiUnsubRef.current?.();
    aiUnsubRef.current = null;

    const draftSnapshot = buildMossLayoutDraftSnapshotForLlm(draft, lockCoordinates && draft.items.length > 0);
    const mergedSnapshot: Record<string, unknown> = {
      ...paramsSnapshot,
      width: draft.width,
      height: draft.height,
      moss_layout_draft: draftSnapshot,
    };

    const seq = ++aiSubmitSeqRef.current;
    try {
      const res = await startLlmGeneration(
        {
          workflow_id: workflow?.id || null,
          params_snapshot: mergedSnapshot,
          preset_id: selectedLlmPresetId,
          provider_id: llmTarget.provider.id,
          model_override: selectedLlmPreset?.model_override || null,
          expected_provider_id: llmTarget.provider.id,
          expected_provider_version: llmTarget.provider.version,
          expected_target: llmTarget.provider.canonical_target,
          expected_model: llmTarget.model,
          user_input: promptText,
          current_prompt: JSON.stringify(draftSnapshot),
          current_negative_prompt: currentNegativePrompt,
          ...(isFollowup && aiGen
            ? {
                parent_generation_id: aiGen.id,
                draft_json: aiResultJson
                  ? typeof aiResultJson === 'string'
                    ? aiResultJson
                    : JSON.stringify(aiResultJson)
                  : JSON.stringify(draftSnapshot),
              }
            : {}),
        },
        keyId(),
      );

      if (!mountedRef.current || seq !== aiSubmitSeqRef.current) return;

      if (isFollowup) setAiFollowup('');
      setAiGen(res.generation);
      setAiStreamState(res.state);
      setAiThinking(res.generation.thinking || '');
      setAiRaw(res.generation.raw_output || '');
      setAiResultJson(res.generation.parsed?.json_output ?? (res.generation.parsed?.positive || null));

      if (res.state === 'completed' || res.state === 'failed' || res.state === 'cancelled') {
        if (res.state === 'completed' && autoBackfillRef.current) {
          const candidate =
            res.generation.parsed?.json_output ?? res.generation.parsed?.positive ?? res.generation.raw_output;
          if (candidate) {
            applyAiOutputToCanvas(candidate, lockCoordinatesRef.current);
          }
        }
        return;
      }

      aiUnsubRef.current = subscribeLlmGenerationStream(res.generation_id, {
        onSnapshot: (snap) => {
          if (!mountedRef.current || seq !== aiSubmitSeqRef.current) return;
          const isDone = snap.state === 'completed' || snap.state === 'failed' || snap.state === 'cancelled';
          applyAiSnapshot(snap, res.generation, isDone);
          if (isDone) {
            aiUnsubRef.current?.();
            aiUnsubRef.current = null;
          }
        },
        onThinkingDelta: (delta) => {
          if (!mountedRef.current || seq !== aiSubmitSeqRef.current) return;
          setAiThinking((prev) => prev + delta);
        },
        onContentDelta: (delta) => {
          if (!mountedRef.current || seq !== aiSubmitSeqRef.current) return;
          setAiRaw((prev) => prev + delta);
        },
        onTerminal: (_ev, snap) => {
          if (!mountedRef.current || seq !== aiSubmitSeqRef.current) return;
          applyAiSnapshot(snap, res.generation, true);
          aiUnsubRef.current = null;
        },
        onConnectionError: (err) => {
          if (!mountedRef.current || seq !== aiSubmitSeqRef.current) return;
          setAiError(`流式连接中断：${err.message}`);
          void getLlmGeneration(res.generation_id)
            .then((fresh) => {
              if (!mountedRef.current || seq !== aiSubmitSeqRef.current) return;
              setAiGen(fresh);
              setAiStreamState(fresh.state);
              setAiThinking(fresh.thinking || '');
              setAiRaw(fresh.raw_output || '');
              setAiResultJson(fresh.parsed?.json_output ?? (fresh.parsed?.positive || null));
            })
            .catch(() => undefined);
        },
      });
    } catch (cause) {
      if (mountedRef.current && seq === aiSubmitSeqRef.current) {
        setAiError(apiMessage(cause));
      }
    } finally {
      if (mountedRef.current && seq === aiSubmitSeqRef.current) {
        setAiSubmitting(false);
      }
    }
  };

  const handleStopAi = async () => {
    if (!aiGen) return;
    try {
      const stopped = await cancelLlmGeneration(aiGen.id);
      aiUnsubRef.current?.();
      aiUnsubRef.current = null;
      setAiGen(stopped);
      setAiStreamState(stopped.state);
      setAiThinking(stopped.thinking || '');
      setAiRaw(stopped.raw_output || '');
      setAiResultJson(stopped.parsed?.json_output ?? (stopped.parsed?.positive || null));
      setNotice('已停止 AI 生成');
    } catch (cause) {
      setAiError(apiMessage(cause));
    }
  };

  const handleApply = () => {
    try {
      const compiled = compileMossLayout(draft);
      onApply({
        prompt: compiled,
        width: draft.width,
        height: draft.height,
        hasTextItems: draft.items.some((it) => it.label === 'text'),
      });
      onClose();
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    }
  };

  const handleCopyCompiled = async () => {
    if (!compiledPreview.ok) return;
    try {
      await navigator.clipboard.writeText(compiledPreview.json);
      setNotice('已复制编译后的 MOSS 单行 JSON');
    } catch {
      setError('复制失败，请展开下方预览手动复制');
    }
  };

  const stageAspect = draft.width / Math.max(1, draft.height);
  const stageMaxWidth = draft.height > draft.width ? `${Math.round(440 * stageAspect)}px` : '100%';
  const isSideBySide = Boolean(activeRef && refViewMode === 'side');
  const showOverlayRef = Boolean(activeRef && refViewMode === 'overlay' && (overlayVisible || peekOriginal));
  const refKnownW = refNaturalSize?.width || activeRef?.width || 0;
  const refKnownH = refNaturalSize?.height || activeRef?.height || 0;
  const refRatioMismatch = Boolean(
    activeRef
      && refKnownW > 0
      && refKnownH > 0
      && Math.abs(refKnownW / refKnownH - draft.width / Math.max(1, draft.height)) > 0.02,
  );
  const refAspect = refKnownW > 0 && refKnownH > 0 ? refKnownW / refKnownH : stageAspect;
  const refMaxWidth = refAspect < 1 ? `${Math.round(440 * refAspect)}px` : '100%';

  const modalNode = (
    <div className={modalStyles.backdrop} role="presentation" onClick={onClose}>
      <section
        className={modalStyles.dialog}
        data-side-by-side={isSideBySide}
        role="dialog"
        aria-modal="true"
        aria-label="MOSS 可视化坐标排版编辑器"
        onClick={(e) => e.stopPropagation()}
      >
        <div className={modalStyles.header}>
          <div className={modalStyles.headerTitle}>
            <Grid2x2 size={18} strokeWidth={1.7} aria-hidden />
            <h2>MOSS 原生 JSON 坐标排版（海报 / 漫画分镜）</h2>
          </div>
          <button type="button" className="iconButton" aria-label="关闭" onClick={onClose}>
            <X size={17} aria-hidden />
          </button>
        </div>

        <div className={modalStyles.body}>
          {error && (
            <p className="status error" role="alert" style={{ margin: 0 }}>
              {error}
            </p>
          )}
          {notice && (
            <p className="status ok" role="status" style={{ margin: 0 }}>
              {notice}
            </p>
          )}

          {/* Template presets + quick/custom canvas sizes */}
          <div className={modalStyles.topControls}>
            <div className={modalStyles.chipRow}>
              {MOSS_LAYOUT_PRESETS.map((p) => (
                <button
                  type="button"
                  key={p.id}
                  className={modalStyles.chipBtn}
                  data-active={presetId === p.id}
                  onClick={() => applyPreset(p.id)}
                >
                  <Sparkles size={12} aria-hidden />
                  {p.label}
                </button>
              ))}
              <button
                type="button"
                className={modalStyles.chipBtn}
                data-active={presetId === '__blank4__'}
                onClick={() => applyPreset('__blank4__')}
                title="生成 4 个等分布局框，便于拖拽排版后交给 AI 按编号填词"
              >
                <Grid2x2 size={12} aria-hidden />
                四格起步框架
              </button>
              <button
                type="button"
                className={modalStyles.chipBtn}
                data-active={presetId === '__empty__' || draft.items.length === 0}
                onClick={() => applyPreset('__empty__')}
                title="清空画布内全部画框，自由自定义尺寸后从零排版或交给 AI 规划"
              >
                <SquareDashed size={12} aria-hidden />
                空白画布
              </button>
            </div>
            <div className={modalStyles.chipRowBetween}>
              <div className={modalStyles.chipRow}>
                {QUICK_SIZES.map(([label, w, h]) => (
                  <button
                    type="button"
                    key={label}
                    className={modalStyles.chipBtn}
                    data-active={draft.width === w && draft.height === h}
                    onClick={() => changeCanvasSize(w, h)}
                  >
                    {label} ({w}×{h})
                  </button>
                ))}
              </div>
              <div className={modalStyles.sizeEditor} aria-label="自定义画布尺寸">
                <span className="muted small">画布</span>
                <input
                  type="number"
                  className={modalStyles.sizeInput}
                  aria-label="自定义画布宽度"
                  min={256}
                  max={4096}
                  step={16}
                  value={customWidthText}
                  onChange={(e) => setCustomWidthText(e.target.value)}
                  onBlur={() => commitCustomSize()}
                  onKeyDown={(e) => {
                    if (e.key === 'Enter') {
                      e.preventDefault();
                      commitCustomSize();
                    }
                  }}
                />
                <button
                  type="button"
                  className={modalStyles.sizeSwapBtn}
                  title="交换画布宽高（横竖切换）"
                  aria-label="交换画布宽高"
                  onClick={() => changeCanvasSize(draft.height, draft.width)}
                >
                  <ArrowLeftRight size={13} aria-hidden />
                </button>
                <input
                  type="number"
                  className={modalStyles.sizeInput}
                  aria-label="自定义画布高度"
                  min={256}
                  max={4096}
                  step={16}
                  value={customHeightText}
                  onChange={(e) => setCustomHeightText(e.target.value)}
                  onBlur={() => commitCustomSize()}
                  onKeyDown={(e) => {
                    if (e.key === 'Enter') {
                      e.preventDefault();
                      commitCustomSize();
                    }
                  }}
                />
                <span className="muted small" title="MOSS 要求宽高须为 16 的倍数，失焦或回车自动对齐">
                  ×16
                </span>
              </div>
            </div>
          </div>

          {/* Reference image bar: select recent output or import local PNG, switch overlay/side-by-side */}
          <div className={modalStyles.refBar}>
            <div className={modalStyles.refBarRow}>
              <div style={{ display: 'flex', alignItems: 'center', gap: 6, flex: 1, minWidth: 180 }}>
                <ImageIcon size={14} className="muted" aria-hidden />
                <select
                  className={modalStyles.refSelect}
                  aria-label="选择对照原图"
                  value={activeRefId}
                  onChange={(e) => {
                    setActiveRefId(e.target.value);
                    if (e.target.value) setOverlayVisible(true);
                  }}
                >
                  <option value="">
                    {allReferences.length > 0 ? '对照原图：未启用（选择最近生成或导入 PNG）' : '对照原图：未加载（可导入 PNG 自动提取坐标）'}
                  </option>
                  {allReferences.map((ref) => (
                    <option key={ref.id} value={ref.id}>
                      {ref.label}
                      {ref.width && ref.height ? ` (${ref.width}×${ref.height})` : ''}
                      {ref.prompt ? ' · 含坐标' : ''}
                    </option>
                  ))}
                </select>
              </div>
              <div className="actions" style={{ gap: 6 }}>
                <input
                  ref={refFileInputRef}
                  type="file"
                  accept="image/png,image/webp,image/jpeg"
                  style={{ display: 'none' }}
                  onChange={(e) => {
                    const file = e.target.files?.[0];
                    e.target.value = '';
                    if (file) void handleImportReferenceFile(file);
                  }}
                />
                <button
                  type="button"
                  className="button secondary small"
                  disabled={importingRefFile}
                  title="导入本地成图作为对照原图；若为 ComfyUI PNG 则自动提取 MOSS 坐标并回填"
                  onClick={() => refFileInputRef.current?.click()}
                >
                  {importingRefFile ? (
                    <Loader2 size={12} className={modalStyles.spin} aria-hidden />
                  ) : (
                    <Upload size={12} aria-hidden />
                  )}
                  导入原图 / PNG回填
                </button>
                {activeRef?.prompt && (
                  <button
                    type="button"
                    className="button secondary small"
                    title="将当前对照原图对应的 MOSS 坐标、提示词与画布尺寸回填到编辑器"
                    onClick={() => applyReferencePromptToDraft(activeRef)}
                  >
                    <RotateCcw size={12} aria-hidden />
                    回填此图坐标
                  </button>
                )}
                {activeRef && (
                  <button
                    type="button"
                    className="button ghost small"
                    title="移除对照原图"
                    onClick={() => setActiveRefId('')}
                  >
                    <X size={13} aria-hidden />
                    关闭对照
                  </button>
                )}
              </div>
            </div>

            {activeRef && (
              <div className={modalStyles.refBarRow}>
                <div className={modalStyles.refModeTabs} role="group" aria-label="原图对照模式">
                  <button
                    type="button"
                    className={modalStyles.refModeBtn}
                    data-active={refViewMode === 'overlay'}
                    onClick={() => setRefViewMode('overlay')}
                  >
                    <Layers size={12} aria-hidden />
                    透写台叠加
                  </button>
                  <button
                    type="button"
                    className={modalStyles.refModeBtn}
                    data-active={refViewMode === 'side'}
                    onClick={() => setRefViewMode('side')}
                  >
                    <Columns2 size={12} aria-hidden />
                    并排对照
                  </button>
                </div>

                {refViewMode === 'overlay' ? (
                  <div className="actions" style={{ gap: 8, flexWrap: 'wrap' }}>
                    <button
                      type="button"
                      className="button secondary small"
                      onClick={() => setOverlayVisible((v) => !v)}
                    >
                      {overlayVisible ? <Eye size={12} aria-hidden /> : <EyeOff size={12} aria-hidden />}
                      {overlayVisible ? '隐藏底图' : '显示底图'}
                    </button>
                    <label className={modalStyles.refSliderWrap}>
                      <span>透明度 {overlayOpacity}%</span>
                      <input
                        type="range"
                        className={modalStyles.refSlider}
                        min={10}
                        max={100}
                        step={5}
                        value={overlayOpacity}
                        disabled={!overlayVisible}
                        onChange={(e) => setOverlayOpacity(Number(e.target.value))}
                      />
                    </label>
                    <button
                      type="button"
                      className="button secondary small"
                      title="按住此按钮或按住键盘空格键，临时隐藏全部画框查看纯净原图"
                      onPointerDown={() => setPeekOriginal(true)}
                      onPointerUp={() => setPeekOriginal(false)}
                      onPointerLeave={() => setPeekOriginal(false)}
                      onPointerCancel={() => setPeekOriginal(false)}
                    >
                      <Eye size={12} aria-hidden />
                      按住看原图 (Space)
                    </button>
                  </div>
                ) : (
                  <label className={modalStyles.checkLabel}>
                    <input
                      type="checkbox"
                      checked={syncSideHighlight}
                      onChange={(e) => setSyncSideHighlight(e.target.checked)}
                    />
                    在原图同步标出当前选中区块位置
                  </label>
                )}
              </div>
            )}
          </div>

          {/* Visual stage (+ optional side-by-side original image) + Right inspector / AI tabs */}
          <div className={modalStyles.mainGrid} data-side-by-side={isSideBySide}>
            {isSideBySide && activeRef && (
              <div className={modalStyles.refCompareCol} aria-label="对照原图面板">
                <div className={modalStyles.stageWrap}>
                  <div
                    className={modalStyles.refCompareFrame}
                    style={{
                      aspectRatio: `${refKnownW || draft.width} / ${refKnownH || draft.height}`,
                      maxWidth: refMaxWidth,
                    }}
                  >
                    <img
                      className={modalStyles.refCompareImg}
                      src={activeRef.imageUrl}
                      alt={activeRef.label}
                      onLoad={(e) => {
                        const img = e.currentTarget;
                        if (img.naturalWidth > 0 && img.naturalHeight > 0) {
                          setRefNaturalSize({ width: img.naturalWidth, height: img.naturalHeight });
                        }
                      }}
                    />
                    {syncSideHighlight && selectedItem && (
                      <div
                        className={modalStyles.refCompareHighlight}
                        style={{
                          left: `${(selectedItem.bbox[0] / draft.width) * 100}%`,
                          top: `${(selectedItem.bbox[1] / draft.height) * 100}%`,
                          width: `${((selectedItem.bbox[2] - selectedItem.bbox[0]) / draft.width) * 100}%`,
                          height: `${((selectedItem.bbox[3] - selectedItem.bbox[1]) / draft.height) * 100}%`,
                        }}
                      >
                        <span className={modalStyles.refCompareHighlightTag}>#{safeIdx + 1}</span>
                      </div>
                    )}
                    {refRatioMismatch && (
                      <span className={modalStyles.stageRatioWarn}>
                        原图 {refKnownW}×{refKnownH} 与当前画布比例不同
                      </span>
                    )}
                  </div>
                </div>
                <span className="muted small" style={{ overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
                  对照原图：{activeRef.label}
                  {refKnownW > 0 && refKnownH > 0 ? ` · ${refKnownW}×${refKnownH}` : ''}
                  {activeRef.seed != null ? ` · Seed ${activeRef.seed}` : ''}
                </span>
              </div>
            )}

            {/* Interactive visual stage */}
            <div className={modalStyles.stageCol}>
              <div
                className={modalStyles.stageWrap}
                data-drag-over={stageDragOver}
                onDragOver={(e) => {
                  if (e.dataTransfer.types.includes('Files')) {
                    e.preventDefault();
                    setStageDragOver(true);
                  }
                }}
                onDragLeave={() => setStageDragOver(false)}
                onDrop={(e) => {
                  e.preventDefault();
                  setStageDragOver(false);
                  const file = e.dataTransfer.files?.[0];
                  if (file) void handleImportReferenceFile(file);
                }}
              >
                <div
                  ref={stageRef}
                  className={modalStyles.stage}
                  data-has-ref={showOverlayRef}
                  data-peek={peekOriginal}
                  style={{
                    aspectRatio: `${draft.width} / ${draft.height}`,
                    maxWidth: stageMaxWidth,
                  }}
                >
                  {showOverlayRef && activeRef && (
                    <img
                      className={modalStyles.stageRefImg}
                      data-fit={refRatioMismatch ? 'contain' : 'fill'}
                      src={activeRef.imageUrl}
                      alt=""
                      style={{ opacity: peekOriginal ? 1 : overlayOpacity / 100 }}
                      onLoad={(e) => {
                        const img = e.currentTarget;
                        if (img.naturalWidth > 0 && img.naturalHeight > 0) {
                          setRefNaturalSize({ width: img.naturalWidth, height: img.naturalHeight });
                        }
                      }}
                    />
                  )}
                  <div className={modalStyles.crosshair} aria-hidden="true" />
                  {draft.items.length === 0 && (
                    <div className={modalStyles.stageEmptyHint}>
                      <strong>空白画布（{draft.width}×{draft.height}）</strong>
                      <span>点击下方「+ 角色 / + 分格 / + 文字」新增画框，或切到右侧「AI 按编号填词」自动规划布局</span>
                    </div>
                  )}
                  {draft.items.map((item, idx) => {
                    const [x1, y1, x2, y2] = item.bbox;
                    const left = `${(x1 / draft.width) * 100}%`;
                    const top = `${(y1 / draft.height) * 100}%`;
                    const boxW = `${((x2 - x1) / draft.width) * 100}%`;
                    const boxH = `${((y2 - y1) / draft.height) * 100}%`;
                    const isSelected = idx === safeIdx;
                    return (
                      <div
                        key={idx}
                        role="button"
                        tabIndex={0}
                        aria-label={`区块 #${idx + 1} ${MOSS_LABEL_SHORT[item.label] || item.label}`}
                        className={modalStyles.box}
                        data-label={item.label}
                        data-selected={isSelected}
                        style={{ left, top, width: boxW, height: boxH }}
                        onClick={() => setSelectedIdx(idx)}
                        onKeyDown={(e) => handleBoxKeyDown(e, idx)}
                        onPointerDown={(e) => startDrag(e, idx, 'move')}
                        onPointerMove={onDragMove}
                        onPointerUp={endDrag}
                        onPointerCancel={endDrag}
                        onLostPointerCapture={endDrag}
                      >
                        <div className={modalStyles.boxHeader}>
                          <span className={modalStyles.boxIndex}>#{idx + 1}</span>
                          <span className={modalStyles.boxTag}>
                            {MOSS_LABEL_SHORT[item.label] || item.label}
                          </span>
                        </div>
                        <span className={modalStyles.boxPreviewText}>
                          {item.label === 'text' ? item.text : item.caption}
                        </span>
                        {isSelected && (
                          <>
                            <span
                              className={`${modalStyles.handle} ${modalStyles.handleNw}`}
                              title="拖动左上角调整大小"
                              onPointerDown={(e) => startDrag(e, idx, 'nw')}
                              onPointerMove={onDragMove}
                              onPointerUp={endDrag}
                              onPointerCancel={endDrag}
                              onLostPointerCapture={endDrag}
                            />
                            <span
                              className={`${modalStyles.handle} ${modalStyles.handleNe}`}
                              title="拖动右上角调整大小"
                              onPointerDown={(e) => startDrag(e, idx, 'ne')}
                              onPointerMove={onDragMove}
                              onPointerUp={endDrag}
                              onPointerCancel={endDrag}
                              onLostPointerCapture={endDrag}
                            />
                            <span
                              className={`${modalStyles.handle} ${modalStyles.handleSw}`}
                              title="拖动左下角调整大小"
                              onPointerDown={(e) => startDrag(e, idx, 'sw')}
                              onPointerMove={onDragMove}
                              onPointerUp={endDrag}
                              onPointerCancel={endDrag}
                              onLostPointerCapture={endDrag}
                            />
                          </>
                        )}
                        <span
                          className={`${modalStyles.handle} ${modalStyles.handleSe}`}
                          title="拖动右下角调整大小"
                          onPointerDown={(e) => startDrag(e, idx, 'se')}
                          onPointerMove={onDragMove}
                          onPointerUp={endDrag}
                          onPointerCancel={endDrag}
                          onLostPointerCapture={endDrag}
                        />
                      </div>
                    );
                  })}
                  {showOverlayRef && refRatioMismatch && !peekOriginal && (
                    <span className={modalStyles.stageRatioWarn}>
                      底图 {refKnownW}×{refKnownH} 与画布比例不同
                    </span>
                  )}
                </div>
              </div>

              <div className={modalStyles.stageQuickAdd}>
                <span className="muted small">新增画框：</span>
                <div className="actions" style={{ gap: 5 }}>
                  <button type="button" className="button secondary small" onClick={() => addItem('character')}>
                    <Plus size={12} aria-hidden />
                    角色
                  </button>
                  <button type="button" className="button secondary small" onClick={() => addItem('object')}>
                    <Plus size={12} aria-hidden />
                    分格/物体
                  </button>
                  <button type="button" className="button secondary small" onClick={() => addItem('text')}>
                    <Plus size={12} aria-hidden />
                    文字
                  </button>
                </div>
              </div>

              <p className="muted small" style={{ margin: 0 }}>
                拖动方框移动位置，拖动四角白点缩放（方向键微调，Shift 步进 16px；可将本地 PNG 拖入画布自动回填坐标）；导出时自动换算为 MOSS 官方中心坐标{' '}
                <code>abs_centralized / yxyx</code>。
              </p>
            </div>

            {/* RIGHT: Inspector vs AI Box-Fill Linkage */}
            <div className={modalStyles.rightCol}>
              <div className={modalStyles.rightTabs} role="tablist" aria-label="编辑模式">
                <button
                  type="button"
                  role="tab"
                  aria-selected={rightTab === 'inspector'}
                  className={modalStyles.rightTabBtn}
                  data-active={rightTab === 'inspector'}
                  onClick={() => setRightTab('inspector')}
                >
                  区块与属性（{draft.items.length}）
                </button>
                <button
                  type="button"
                  role="tab"
                  aria-selected={rightTab === 'ai'}
                  className={modalStyles.rightTabBtn}
                  data-active={rightTab === 'ai'}
                  onClick={() => setRightTab('ai')}
                >
                  <Bot size={14} aria-hidden />
                  AI 按编号填词联动
                </button>
              </div>

              {rightTab === 'inspector' ? (
                <>
                  <div className={modalStyles.panelCard}>
                    <div className={modalStyles.gridTwo}>
                      <div className={modalStyles.field}>
                        <label htmlFor="moss-canvas-type">画布模式</label>
                        <select
                          id="moss-canvas-type"
                          value={draft.summary.canvas || 'single'}
                          onChange={(e) =>
                            setDraft((old) => ({
                              ...old,
                              summary: { ...old.summary, canvas: e.target.value as MossCanvasType },
                            }))
                          }
                        >
                          {MOSS_CANVAS_TYPES.map(([val, name]) => (
                            <option key={val} value={val}>
                              {name}
                            </option>
                          ))}
                        </select>
                      </div>
                      <div className={modalStyles.field}>
                        <label htmlFor="moss-meta-tags">风格标签 meta</label>
                        <input
                          id="moss-meta-tags"
                          value={metaText}
                          placeholder="poster, editorial, comic"
                          onFocus={() => {
                            metaEditingRef.current = true;
                          }}
                          onChange={(e) => {
                            const raw = e.target.value;
                            setMetaText(raw);
                            setDraft((old) => ({
                              ...old,
                              summary: {
                                ...old.summary,
                                meta: raw
                                  .split(/[,，]/)
                                  .map((s) => s.trim())
                                  .filter(Boolean),
                              },
                            }));
                          }}
                          onBlur={() => {
                            metaEditingRef.current = false;
                            setMetaText((draftRef.current.summary.meta || []).join(', '));
                          }}
                        />
                      </div>
                    </div>

                    <div className={modalStyles.field}>
                      <label htmlFor="moss-summary-caption">全局画面基调 summary.caption</label>
                      <textarea
                        id="moss-summary-caption"
                        rows={3}
                        value={draft.summary.caption}
                        placeholder="全局画风、光影、质感描述（英文自然语言效果最佳；可切换右侧「AI 按编号填词联动」自动生成）"
                        onChange={(e) =>
                          setDraft((old) => ({
                            ...old,
                            summary: { ...old.summary, caption: e.target.value },
                          }))
                        }
                      />
                    </div>
                  </div>

                  {/* Item selector pills */}
                  {draft.items.length > 0 ? (
                    <div className={modalStyles.chipRow}>
                      {draft.items.map((it, idx) => (
                        <button
                          type="button"
                          key={idx}
                          className={modalStyles.chipBtn}
                          data-active={idx === safeIdx}
                          onClick={() => setSelectedIdx(idx)}
                        >
                          #{idx + 1}{' '}
                          {it.label === 'text'
                            ? `字:${(it.text || '').replace(/\s+/g, ' ').slice(0, 6)}`
                            : MOSS_LABEL_SHORT[it.label]}
                        </button>
                      ))}
                    </div>
                  ) : (
                    <div className={modalStyles.panelCard}>
                      <span className="muted small">
                        当前画布暂无排版区块，请先添加画框或切换到「AI 按编号填词联动」让 AI 自动规划布局。
                      </span>
                      <div className="actions" style={{ gap: 6 }}>
                        <button type="button" className="button secondary small" onClick={() => addItem('character')}>
                          <Plus size={12} aria-hidden />
                          添加角色框
                        </button>
                        <button type="button" className="button secondary small" onClick={() => addItem('object')}>
                          <Plus size={12} aria-hidden />
                          添加分格/物体框
                        </button>
                        <button type="button" className="button secondary small" onClick={() => addItem('text')}>
                          <Plus size={12} aria-hidden />
                          添加文字框
                        </button>
                      </div>
                    </div>
                  )}

                  {selectedItem && (
                    <div className={modalStyles.panelCard}>
                      <div className={modalStyles.chipRowBetween}>
                        <strong style={{ fontSize: '0.9rem' }}>编辑区块 #{safeIdx + 1}</strong>
                        <div className="actions" style={{ gap: 5 }}>
                          <button
                            type="button"
                            className="button secondary small"
                            title="上移层级（减小编号）"
                            disabled={safeIdx === 0}
                            onClick={() => moveItemLayer(safeIdx, -1)}
                          >
                            <ArrowUp size={12} aria-hidden />
                          </button>
                          <button
                            type="button"
                            className="button secondary small"
                            title="下移层级（增大编号）"
                            disabled={safeIdx >= draft.items.length - 1}
                            onClick={() => moveItemLayer(safeIdx, 1)}
                          >
                            <ArrowDown size={12} aria-hidden />
                          </button>
                          <button
                            type="button"
                            className="button danger small"
                            onClick={() => removeItem(safeIdx)}
                          >
                            <Trash2 size={12} aria-hidden />
                            删除
                          </button>
                        </div>
                      </div>

                      <div className={modalStyles.field}>
                        <label htmlFor="moss-item-label">区块类别 label</label>
                        <select
                          id="moss-item-label"
                          value={selectedItem.label}
                          onChange={(e) => {
                            const nextLabel = e.target.value as MossItemLabel;
                            updateItem(safeIdx, {
                              label: nextLabel,
                              text: nextLabel === 'text' ? (selectedItem.text || '主视觉标题') : undefined,
                            });
                          }}
                        >
                          {MOSS_ITEM_LABELS.map(([v, n]) => (
                            <option key={v} value={v}>
                              {n}
                            </option>
                          ))}
                        </select>
                      </div>

                      {selectedItem.label === 'text' && (
                        <div className={modalStyles.field}>
                          <label htmlFor="moss-item-text">渲染文字内容 text（支持换行）</label>
                          <textarea
                            id="moss-item-text"
                            rows={2}
                            value={selectedItem.text || ''}
                            placeholder="精确要画出的中英文文字，换行即代表排版换行"
                            onChange={(e) => updateItem(safeIdx, { text: e.target.value })}
                          />
                        </div>
                      )}

                      <div className={modalStyles.field}>
                        <label htmlFor="moss-item-caption">区块视觉 / 字体样式说明 caption</label>
                        <textarea
                          id="moss-item-caption"
                          rows={3}
                          value={selectedItem.caption}
                          placeholder="描述这一区域的角色姿势、前景遮挡关系或字体质感/颜色"
                          onChange={(e) => updateItem(safeIdx, { caption: e.target.value })}
                        />
                      </div>

                      <div className={modalStyles.gridFour}>
                        <div className={modalStyles.field}>
                          <label htmlFor="moss-box-x1">左 x1</label>
                          <input
                            id="moss-box-x1"
                            type="number"
                            min={0}
                            max={draft.width}
                            value={selectedItem.bbox[0]}
                            onChange={(e) => updateItemBox(safeIdx, 0, e.target.value)}
                          />
                        </div>
                        <div className={modalStyles.field}>
                          <label htmlFor="moss-box-y1">上 y1</label>
                          <input
                            id="moss-box-y1"
                            type="number"
                            min={0}
                            max={draft.height}
                            value={selectedItem.bbox[1]}
                            onChange={(e) => updateItemBox(safeIdx, 1, e.target.value)}
                          />
                        </div>
                        <div className={modalStyles.field}>
                          <label htmlFor="moss-box-x2">右 x2</label>
                          <input
                            id="moss-box-x2"
                            type="number"
                            min={0}
                            max={draft.width}
                            value={selectedItem.bbox[2]}
                            onChange={(e) => updateItemBox(safeIdx, 2, e.target.value)}
                          />
                        </div>
                        <div className={modalStyles.field}>
                          <label htmlFor="moss-box-y2">下 y2</label>
                          <input
                            id="moss-box-y2"
                            type="number"
                            min={0}
                            max={draft.height}
                            value={selectedItem.bbox[3]}
                            onChange={(e) => updateItemBox(safeIdx, 3, e.target.value)}
                          />
                        </div>
                      </div>

                      {centeredPreview && (
                        <small className={`muted ${modalStyles.mono}`}>
                          MOSS 中心坐标 yxyx: [{centeredPreview.join(', ')}]
                        </small>
                      )}
                    </div>
                  )}
                </>
              ) : (
                /* AI NUMBERED BOX LINKAGE TAB */
                <div className={modalStyles.panelCard}>
                  {aiError && (
                    <p className="status error" role="alert" style={{ margin: 0 }}>
                      {aiError}
                    </p>
                  )}

                  <div className={modalStyles.gridTwo}>
                    <div className={modalStyles.field}>
                      <label htmlFor="moss-ai-preset">AI 排版预设</label>
                      <select
                        id="moss-ai-preset"
                        value={selectedLlmPresetId}
                        onChange={(e) => setSelectedLlmPresetId(e.target.value)}
                      >
                        {llmPresets.map((p) => (
                          <option key={p.id} value={p.id}>
                            {p.readonly ? '★ ' : ''}
                            {p.name}
                          </option>
                        ))}
                      </select>
                    </div>
                    <div className={modalStyles.field}>
                      <label htmlFor="moss-ai-provider">LLM 渠道</label>
                      <select
                        id="moss-ai-provider"
                        value={overrideProviderId}
                        onChange={(e) => setOverrideProviderId(e.target.value)}
                      >
                        <option value="">
                          自动（{llmTarget.provider ? `${llmTarget.provider.name} · ${llmTarget.model}` : '未配置'}）
                        </option>
                        {(llmConfig?.providers || [])
                          .filter((p) => p.state === 'enabled')
                          .map((p) => (
                            <option key={p.id} value={p.id}>
                              {p.name} · {p.model}
                            </option>
                          ))}
                      </select>
                    </div>
                  </div>

                  {llmLoaded && !llmTarget.provider && (
                    <div className="status" style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 8, flexWrap: 'wrap' }}>
                      <span className="small">{llmTarget.reason || '尚未配置可用 LLM 渠道'}</span>
                      {onOpenLlmSettings && (
                        <button
                          type="button"
                          className="button secondary small"
                          onClick={() => {
                            onClose();
                            onOpenLlmSettings();
                          }}
                        >
                          前往配置 LLM
                        </button>
                      )}
                    </div>
                  )}

                  <div className={modalStyles.chipRowBetween}>
                    <label className={modalStyles.checkLabel}>
                      <input
                        type="checkbox"
                        checked={lockCoordinates && draft.items.length > 0}
                        disabled={draft.items.length === 0}
                        onChange={(e) => setLockCoordinates(e.target.checked)}
                      />
                      {lockCoordinates && draft.items.length > 0 ? (
                        <Lock size={13} aria-hidden />
                      ) : (
                        <Unlock size={13} aria-hidden />
                      )}
                      {draft.items.length > 0
                        ? `锁定当前画框坐标与数量（按 #1~#${draft.items.length} 填词）`
                        : '空白画布：将由 AI 自动规划画框坐标与数量'}
                    </label>
                    <label className={modalStyles.checkLabel}>
                      <input
                        type="checkbox"
                        checked={autoBackfill}
                        onChange={(e) => setAutoBackfill(e.target.checked)}
                      />
                      生成完自动回填画框
                    </label>
                  </div>

                  {/* Quick numbered box insertion strip */}
                  <div className={modalStyles.field}>
                    <div className={modalStyles.chipRowBetween}>
                      <label htmlFor="moss-ai-input">描述整体画面与各编号画框内容</label>
                      {draft.items.length > 0 && (
                        <button
                          type="button"
                          className="button secondary small"
                          onClick={handleInsertNumberedTemplate}
                          title="按当前画布的 #1..#N 编号生成填词模板"
                        >
                          <ListPlus size={13} aria-hidden />
                          插入 #1~#{draft.items.length} 模板
                        </button>
                      )}
                    </div>

                    <div className={modalStyles.aiBoxChips}>
                      {draft.items.map((it, idx) => (
                        <button
                          type="button"
                          key={idx}
                          className={modalStyles.chipBtn}
                          data-active={idx === safeIdx}
                          title={`点击选中画框 #${idx + 1} 并在下方插入编号`}
                          onClick={() => {
                            setSelectedIdx(idx);
                            handleInsertBoxNumber(idx + 1, it.label);
                          }}
                        >
                          +#{idx + 1} {MOSS_LABEL_SHORT[it.label]}
                        </button>
                      ))}
                    </div>

                    <textarea
                      ref={aiTextareaRef}
                      id="moss-ai-input"
                      rows={6}
                      value={aiInput}
                      disabled={aiSubmitting || aiStreamState === 'running'}
                      placeholder={
                        lockCoordinates
                          ? `对照左侧画布编号描述每个框要画什么，例如：\n整体画风：暗黑赛博国风漫画，霓虹雨夜\n#1：雨中持伞的白发女剑客背影回眸\n#2：主标题「夜雨长安」竖排朱红毛笔字\n#3：特写一只握紧青铜灯笼的手\n#4：底部小字「第一卷 · 雨落」`
                          : '描述你想要的海报或漫画分镜创意，AI 会自动规划画框数量、坐标位置与全部中英文提示词…'
                      }
                      onChange={(e) => setAiInput(e.target.value)}
                      onKeyDown={(e) => {
                        if ((e.metaKey || e.ctrlKey) && e.key === 'Enter') {
                          e.preventDefault();
                          void submitAiLayout(false);
                        }
                      }}
                    />
                  </div>

                  <div className={modalStyles.chipRowBetween}>
                    <span className="muted small">
                      {lockCoordinates
                        ? `将把左侧 ${draft.items.length} 个画框的编号、类别与精确坐标发给 LLM，回填时坐标 100% 保持不变。`
                        : '未锁定坐标：AI 可自由增删或调整画框位置，回填后仍可在左侧继续拖拽微调。'}
                    </span>
                    <div className="actions" style={{ gap: 6 }}>
                      {aiStreamState === 'running' ? (
                        <button type="button" className="button danger small" onClick={() => void handleStopAi()}>
                          <Square size={13} aria-hidden />
                          停止
                        </button>
                      ) : (
                        <button
                          type="button"
                          className="button small"
                          disabled={aiSubmitting || !aiInput.trim() || !llmTarget.provider}
                          onClick={() => void submitAiLayout(false)}
                        >
                          {aiSubmitting ? (
                            <Loader2 size={13} className={modalStyles.spin} aria-hidden />
                          ) : (
                            <Send size={13} aria-hidden />
                          )}
                          生成画框提示词
                        </button>
                      )}
                    </div>
                  </div>

                  {/* Streaming thinking / raw output */}
                  {aiThinking && (
                    <details>
                      <summary className="muted small" style={{ cursor: 'pointer' }}>
                        思考过程（{aiThinking.length} 字）
                      </summary>
                      <pre className={modalStyles.jsonPre} style={{ marginTop: 6 }}>
                        {aiThinking}
                      </pre>
                    </details>
                  )}

                  {aiStreamState === 'running' && (
                    <div className={modalStyles.aiResultCard}>
                      <div className={modalStyles.chipRowBetween}>
                        <span className="small" style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}>
                          <Loader2 size={13} className={modalStyles.spin} aria-hidden />
                          AI 正在按画框编号生成 MOSS 排版 JSON…
                        </span>
                      </div>
                      {aiRaw && <pre className={modalStyles.jsonPre}>{aiRaw}</pre>}
                    </div>
                  )}

                  {/* Parsed structured preview + 1-click backfill into boxes */}
                  {aiStreamState !== 'running' && aiParsedPreview?.draft && (
                    <div className={modalStyles.aiResultCard}>
                      <div className={modalStyles.chipRowBetween}>
                        <strong style={{ fontSize: '0.84rem' }}>
                          AI 生成结果预览（{aiParsedPreview.draft.items.length} 个画框
                          {aiParsedPreview.preservedCoords ? ' · 坐标已锁定' : ' · 新布局'}）
                        </strong>
                        <button
                          type="button"
                          className="button small"
                          onClick={() => {
                            const source = aiResultJson ?? aiRaw;
                            const ok = applyAiOutputToCanvas(source, lockCoordinates);
                            if (ok) setRightTab('inspector');
                          }}
                        >
                          <Check size={13} aria-hidden />
                          回填到画框
                        </button>
                      </div>

                      <div className={modalStyles.aiPreviewItem}>
                        <div className={modalStyles.aiPreviewItemHead}>
                          <span>全局基调 summary.caption</span>
                          <span className="muted small">{aiParsedPreview.draft.summary.canvas}</span>
                        </div>
                        <span className="small" style={{ color: 'var(--text-2)' }}>
                          {aiParsedPreview.draft.summary.caption}
                        </span>
                      </div>

                      {aiParsedPreview.draft.items.map((it, idx) => (
                        <div
                          key={idx}
                          className={modalStyles.aiPreviewItem}
                          style={{ cursor: 'pointer' }}
                          onClick={() => setSelectedIdx(idx)}
                        >
                          <div className={modalStyles.aiPreviewItemHead}>
                            <span>
                              #{idx + 1} · {MOSS_LABEL_SHORT[it.label]}
                              {it.label === 'text' && it.text ? ` 「${it.text.replace(/\n/g, ' / ')}」` : ''}
                            </span>
                            <span className={`muted ${modalStyles.mono}`}>[{it.bbox.join(', ')}]</span>
                          </div>
                          <span className="small" style={{ color: 'var(--text-2)' }}>
                            {it.caption}
                          </span>
                        </div>
                      ))}

                      {/* Follow-up iterative refinement */}
                      {aiGen && (
                        <div className="actions" style={{ gap: 6, marginTop: 4 }}>
                          <input
                            style={{ flex: 1, minWidth: 160 }}
                            value={aiFollowup}
                            placeholder="继续微调，例如：把 #2 改成金色浮雕字，#1 增加雨滴反光…"
                            onChange={(e) => setAiFollowup(e.target.value)}
                            onKeyDown={(e) => {
                              if (e.key === 'Enter' && aiFollowup.trim()) {
                                e.preventDefault();
                                void submitAiLayout(true);
                              }
                            }}
                          />
                          <button
                            type="button"
                            className="button secondary small"
                            disabled={!aiFollowup.trim() || aiSubmitting}
                            onClick={() => void submitAiLayout(true)}
                          >
                            <Send size={12} aria-hidden />
                            追问微调
                          </button>
                        </div>
                      )}
                    </div>
                  )}

                  {aiStreamState !== 'running' && !aiParsedPreview && aiRaw.trim() && (
                    <div className={modalStyles.aiResultCard}>
                      <span className="small" style={{ color: 'var(--warning)' }}>
                        AI 原始输出未能直接识别为 MOSS Layout JSON，请检查或追问让其仅输出纯 JSON：
                      </span>
                      <pre className={modalStyles.jsonPre}>{aiRaw}</pre>
                    </div>
                  )}
                </div>
              )}
            </div>
          </div>

          {/* Collapsible raw JSON preview & external paste import */}
          <button
            type="button"
            className={modalStyles.jsonToggle}
            aria-expanded={jsonOpen}
            onClick={() => setJsonOpen((v) => !v)}
          >
            {jsonOpen ? <ChevronDown size={14} aria-hidden /> : <ChevronRight size={14} aria-hidden />}
            查看编译后单行 JSON / 导入外部 Layout JSON
          </button>

          {jsonOpen && (
            <div className={modalStyles.panelCard}>
              <div className={modalStyles.chipRowBetween}>
                <span className="muted small">官方 MOSS 单行坐标格式（abs_centralized / yxyx）</span>
                <button
                  type="button"
                  className="button secondary small"
                  disabled={!compiledPreview.ok}
                  onClick={() => void handleCopyCompiled()}
                >
                  <Copy size={12} aria-hidden />
                  复制 JSON
                </button>
              </div>
              <pre className={modalStyles.jsonPre}>
                {compiledPreview.ok ? compiledPreview.json : `校验未通过：${compiledPreview.error}`}
              </pre>
              <div className="actions" style={{ gap: 8 }}>
                <input
                  style={{ flex: 1, minWidth: 200 }}
                  placeholder="粘贴外部 abs/xyxy 或 abs_centralized/yxyx JSON 以导入画框…"
                  value={importText}
                  onChange={(e) => setImportText(e.target.value)}
                />
                <button
                  type="button"
                  className="button secondary small"
                  disabled={!importText.trim()}
                  onClick={importJsonDraft}
                >
                  <Maximize2 size={13} aria-hidden />
                  导入画框
                </button>
              </div>
            </div>
          )}
        </div>

        <div className={modalStyles.footer}>
          <span className="muted small">
            {draft.items.length} 个区块 · {draft.width}×{draft.height}
            {compiledPreview.ok ? '' : ` · ⚠ ${compiledPreview.error}`}
          </span>
          <div className="actions" style={{ gap: 8 }}>
            <button type="button" className="button secondary" onClick={onClose}>
              取消
            </button>
            <button type="button" className="button" disabled={!compiledPreview.ok} onClick={handleApply}>
              <Check size={15} aria-hidden />
              套用到提示词与尺寸
            </button>
          </div>
        </div>
      </section>
    </div>
  );

  return createPortal(modalNode, document.body);
}
