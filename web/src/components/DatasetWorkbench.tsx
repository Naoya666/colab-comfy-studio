import { useCallback, useEffect, useRef, useState } from 'react';
import {
  AlertTriangle,
  ArrowLeft,
  Check,
  ChevronDown,
  ChevronUp,
  Download,
  FileArchive,
  FolderPlus,
  Image as ImageIcon,
  Loader2,
  Plus,
  RefreshCw,
  RotateCcw,
  Search,
  Sparkles,
  Square,
  Tag,
  Terminal,
  Trash2,
  Upload,
  X,
} from 'lucide-react';
import { ApiError, apiMessage } from '../lib/gpu-api';
import { bytesLabel } from '../lib/model-library';
import {
  batchEditDatasetCaptions,
  cancelCaptionJob,
  cancelZipDatasetImport,
  createTrainDataset,
  deleteTrainDataset,
  deleteTrainDatasetItem,
  exportTrainDatasetZip,
  getCaptionRun,
  getTrainDatasetDetail,
  getZipDatasetImport,
  listDatasetCaptionRuns,
  listTrainDatasets,
  listZipDatasetImports,
  resolveCaptionConflicts,
  updateTrainDataset,
  updateTrainDatasetItem,
  uploadTrainDatasetFiles,
  uploadZipWithResume,
  type CaptionConflictItem,
  type CaptionRunRecord,
  type TrainConceptType,
  type TrainDataset,
  type TrainDatasetDetail,
  type TrainDatasetImport,
  type TrainDatasetItem,
  type TrainTargetArch,
  type ZipUploadProgress,
} from '../lib/train-api';
import { DatasetCaptionModal } from './DatasetCaptionModal';
import { ConfirmDialog } from './Feedback';
import styles from './TrainStudio.module.css';

const ARCH_LABELS: Record<TrainTargetArch, string> = {
  anima: 'Anima',
  krea2: 'Krea-2',
  moss: 'MOSS-Image',
  other: '通用',
};

const CONCEPT_LABELS: Record<TrainConceptType, string> = {
  style: '画风',
  character: '角色',
  concept: '概念',
  general: '综合',
};

const WARNING_LABELS: Record<string, string> = {
  low_resolution: '低分辨率 (<512px)',
  extreme_aspect_ratio: '极端长宽比 (>3:1)',
  has_alpha: '含透明通道',
};

type ItemFilterMode = 'all' | 'uncaptioned' | 'excluded' | 'low_resolution' | 'has_alpha';

export function DatasetWorkbench({
  selectedDatasetId,
  onSelectDataset,
  onOpenGallery,
  onToast,
}: {
  selectedDatasetId: string;
  onSelectDataset: (datasetId: string) => void;
  onOpenGallery?: () => void;
  onToast?: (message: string, tone?: 'info' | 'success' | 'warning' | 'error') => void;
}) {
  const [datasets, setDatasets] = useState<TrainDataset[]>([]);
  const [loadingList, setLoadingList] = useState(false);
  const [listError, setListError] = useState('');

  // Create modal state
  const [createOpen, setCreateOpen] = useState(false);
  const [createName, setCreateName] = useState('');
  const [createDesc, setCreateDesc] = useState('');
  const [createArch, setCreateArch] = useState<TrainTargetArch>('anima');
  const [createConcept, setCreateConcept] = useState<TrainConceptType>('style');
  const [createTrigger, setCreateTrigger] = useState('');
  const [createKeepTokens, setCreateKeepTokens] = useState(1);
  const [createBg, setCreateBg] = useState<'#FFFFFF' | '#000000'>('#FFFFFF');
  const [creating, setCreating] = useState(false);

  // Detail state
  const [detail, setDetail] = useState<TrainDatasetDetail | null>(null);
  const [loadingDetail, setLoadingDetail] = useState(false);
  const [detailError, setDetailError] = useState('');
  const [page, setPage] = useState(1);
  const [filterMode, setFilterMode] = useState<ItemFilterMode>('all');
  const [searchQuery, setSearchQuery] = useState('');
  const [selectedTag, setSelectedTag] = useState('');

  // Trigger / dataset inline meta edit
  const [draftTrigger, setDraftTrigger] = useState('');
  const [draftKeepTokens, setDraftKeepTokens] = useState(1);
  const [savingMeta, setSavingMeta] = useState(false);

  // Selected item inspector
  const [selectedItemId, setSelectedItemId] = useState('');
  const [draftCaption, setDraftCaption] = useState('');
  const [draftIncluded, setDraftIncluded] = useState(true);
  const [savingItem, setSavingItem] = useState(false);
  const [versionConflict, setVersionConflict] = useState<string>('');

  // Local upload
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const [uploading, setUploading] = useState(false);
  const [inheritPromptOnUpload, setInheritPromptOnUpload] = useState(true);

  // Chunked ZIP import + Standard ZIP export
  const zipInputRef = useRef<HTMLInputElement | null>(null);
  const zipAbortRef = useRef<AbortController | null>(null);
  const [zipFileRef, setZipFileRef] = useState<File | null>(null);
  const [zipImport, setZipImport] = useState<TrainDatasetImport | null>(null);
  const [zipUploadProgress, setZipUploadProgress] = useState<ZipUploadProgress | null>(null);
  const [zipUploading, setZipUploading] = useState(false);
  const [zipError, setZipError] = useState('');
  const [exportingZip, setExportingZip] = useState(false);

  // Batch edit state
  const [batchFind, setBatchFind] = useState('');
  const [batchReplace, setBatchReplace] = useState('');
  const [batchBusy, setBatchBusy] = useState(false);

  // Delete confirmations
  const [confirmDeleteDataset, setConfirmDeleteDataset] = useState<TrainDataset | null>(null);
  const [confirmDeleteItem, setConfirmDeleteItem] = useState<TrainDatasetItem | null>(null);

  // Batch dataset captioning (Stage 1.3)
  const [captionModalOpen, setCaptionModalOpen] = useState(false);
  const [captionResumeTarget, setCaptionResumeTarget] = useState<CaptionRunRecord | null>(null);
  const [captionRun, setCaptionRun] = useState<CaptionRunRecord | null>(null);
  const [captionLogOpen, setCaptionLogOpen] = useState(false);
  const [conflictPanelOpen, setConflictPanelOpen] = useState(false);
  const [resolvingConflictId, setResolvingConflictId] = useState('');
  const [conflictError, setConflictError] = useState('');
  const [cancellingCaption, setCancellingCaption] = useState(false);
  const lastAckedSeqRef = useRef<number>(0);

  const fetchList = useCallback(async () => {
    setLoadingList(true);
    setListError('');
    try {
      const rows = await listTrainDatasets();
      setDatasets(rows);
    } catch (err) {
      setListError(apiMessage(err));
    } finally {
      setLoadingList(false);
    }
  }, []);

  const fetchDetail = useCallback(async (datasetId: string) => {
    if (!datasetId) return;
    setLoadingDetail(true);
    setDetailError('');
    try {
      const params: Parameters<typeof getTrainDatasetDetail>[1] = {
        page,
        page_size: 48,
        q: searchQuery.trim() || undefined,
        tag: selectedTag || undefined,
      };
      if (filterMode === 'uncaptioned') params.captioned = false;
      else if (filterMode === 'excluded') params.included = false;
      else if (filterMode === 'low_resolution') params.warning = 'low_resolution';
      else if (filterMode === 'has_alpha') params.warning = 'has_alpha';

      const res = await getTrainDatasetDetail(datasetId, params);
      setDetail(res);
      setDraftTrigger(res.dataset.trigger_word || '');
      setDraftKeepTokens(res.dataset.keep_tokens ?? 1);
      setSelectedItemId((curr) => {
        if (curr && res.items.some((i) => i.id === curr)) return curr;
        return res.items[0]?.id || '';
      });
    } catch (err) {
      setDetailError(apiMessage(err));
    } finally {
      setLoadingDetail(false);
    }
  }, [page, filterMode, searchQuery, selectedTag]);

  useEffect(() => {
    if (!selectedDatasetId) {
      void fetchList();
    }
  }, [selectedDatasetId, fetchList]);

  useEffect(() => {
    if (selectedDatasetId) {
      void fetchDetail(selectedDatasetId);
      void listZipDatasetImports(selectedDatasetId)
        .then((rows) => {
          const active = rows.find((r) => r.state === 'uploading_chunks' || r.state === 'queued' || r.state === 'processing');
          setZipImport(active || null);
          setZipError('');
        })
        .catch(() => {});
      void listDatasetCaptionRuns(selectedDatasetId, 5)
        .then((runs) => {
          const relevant = runs.find(
            (r) => r.state === 'queued' || r.state === 'running' || r.conflict_count > 0 || r.can_resume,
          ) || runs[0] || null;
          setCaptionRun(relevant);
          lastAckedSeqRef.current = relevant?.acked_seq ?? 0;
          if (relevant && relevant.conflict_count > 0) {
            void getCaptionRun(relevant.id).then(setCaptionRun).catch(() => {});
          }
        })
        .catch(() => {});
    } else {
      zipAbortRef.current?.abort();
      setDetail(null);
      setSelectedItemId('');
      setZipImport(null);
      setZipFileRef(null);
      setZipUploadProgress(null);
      setZipError('');
      setCaptionRun(null);
      setCaptionModalOpen(false);
      setCaptionResumeTarget(null);
      setConflictPanelOpen(false);
      setConflictError('');
    }
  }, [selectedDatasetId, fetchDetail]);

  // Poll active batch caption run status
  useEffect(() => {
    if (!selectedDatasetId || !captionRun) return;
    if (captionRun.state !== 'queued' && captionRun.state !== 'running') return;
    let cancelled = false;
    const timer = window.setInterval(() => {
      void getCaptionRun(captionRun.id)
        .then((fresh) => {
          if (cancelled) return;
          setCaptionRun(fresh);
          if (fresh.acked_seq > lastAckedSeqRef.current) {
            lastAckedSeqRef.current = fresh.acked_seq;
            void fetchDetail(selectedDatasetId);
          }
          if (fresh.state === 'completed') {
            const msg = fresh.conflict_count > 0
              ? `批量打标完成：落库 ${fresh.completed_count} 张，另有 ${fresh.conflict_count} 张存在人工编辑冲突待确认`
              : `批量打标完成：已落库 ${fresh.completed_count} 张`;
            onToast?.(msg, fresh.conflict_count > 0 ? 'warning' : 'success');
            if (fresh.conflict_count > 0) setConflictPanelOpen(true);
            void fetchDetail(selectedDatasetId);
          } else if (fresh.state === 'partial_interrupted' || fresh.state === 'failed') {
            onToast?.(
              `批量打标中断：已安全落库 ${fresh.completed_count} 张，可点击「续跑未完成项」继续`,
              'warning',
            );
            void fetchDetail(selectedDatasetId);
          } else if (fresh.state === 'cancelled') {
            onToast?.(`批量打标已取消（已保留 ${fresh.completed_count} 张已落库标注）`, 'info');
            void fetchDetail(selectedDatasetId);
          }
        })
        .catch(() => {});
    }, 2500);
    return () => {
      cancelled = true;
      window.clearInterval(timer);
    };
  }, [selectedDatasetId, captionRun?.id, captionRun?.state, fetchDetail, onToast]);

  async function handleCancelCaptionRun() {
    if (!captionRun?.job_id || cancellingCaption) return;
    setCancellingCaption(true);
    try {
      const updated = await cancelCaptionJob(captionRun.job_id);
      setCaptionRun(updated);
      onToast?.('已请求取消批量打标，等待远端安全收口…', 'info');
    } catch (err) {
      onToast?.(apiMessage(err), 'error');
    } finally {
      setCancellingCaption(false);
    }
  }

  async function handleResolveConflicts(
    items: Array<{ item_id: string; decision: 'accept_new' | 'keep_manual'; expected_version?: number }>,
    label: string,
  ) {
    if (!captionRun || !items.length) return;
    setResolvingConflictId(items.length === 1 ? items[0].item_id : '__bulk__');
    setConflictError('');
    try {
      const updated = await resolveCaptionConflicts(captionRun.id, items);
      setCaptionRun(updated);
      onToast?.(`${label}成功（采用新标 ${updated.accepted_count}，保留人工 ${updated.kept_count}）`, 'success');
      if (selectedDatasetId) void fetchDetail(selectedDatasetId);
    } catch (err) {
      if (err instanceof ApiError && err.code === 'VERSION_CONFLICT') {
        setConflictError('检测到该条目在冲突产生后又被手工修改，已拒绝静默覆盖。已为您刷新最新版本，请再次确认。');
        void getCaptionRun(captionRun.id).then(setCaptionRun).catch(() => {});
        if (selectedDatasetId) void fetchDetail(selectedDatasetId);
      } else {
        setConflictError(apiMessage(err));
      }
    } finally {
      setResolvingConflictId('');
    }
  }

  // Poll async ZIP extraction status while queued / processing
  useEffect(() => {
    if (!selectedDatasetId || !zipImport) return;
    if (zipImport.state !== 'queued' && zipImport.state !== 'processing') return;
    let cancelled = false;
    const timer = window.setInterval(() => {
      void getZipDatasetImport(selectedDatasetId, zipImport.id)
        .then((fresh) => {
          if (cancelled) return;
          setZipImport(fresh);
          if (fresh.state === 'completed') {
            const parts = [`ZIP 导入完成：入库 ${fresh.imported_count} 张`];
            if (fresh.deduped_count > 0) parts.push(`去重 ${fresh.deduped_count} 张`);
            if (fresh.error_count > 0) parts.push(`跳过异常 ${fresh.error_count} 项`);
            onToast?.(parts.join('，'), fresh.error_count > 0 ? 'warning' : 'success');
            setZipFileRef(null);
            void fetchDetail(selectedDatasetId);
          } else if (fresh.state === 'failed' || fresh.state === 'expired') {
            setZipError(fresh.error_message || 'ZIP 异步解包失败');
            onToast?.(`ZIP 导入失败：${fresh.error_message || fresh.state}`, 'error');
          }
        })
        .catch(() => {});
    }, 2000);
    return () => {
      cancelled = true;
      window.clearInterval(timer);
    };
  }, [selectedDatasetId, zipImport?.id, zipImport?.state, fetchDetail, onToast]);

  const selectedItem = detail?.items.find((i) => i.id === selectedItemId) || null;

  useEffect(() => {
    if (selectedItem) {
      setDraftCaption(selectedItem.caption || '');
      setDraftIncluded(selectedItem.included !== false);
      setVersionConflict('');
    }
  }, [selectedItem?.id, selectedItem?.version]);

  async function handleCreateDataset(e: React.FormEvent) {
    e.preventDefault();
    const cleanName = createName.trim();
    if (!cleanName) return;
    setCreating(true);
    try {
      const created = await createTrainDataset({
        name: cleanName,
        description: createDesc.trim(),
        target_arch: createArch,
        concept_type: createConcept,
        trigger_word: createTrigger.trim(),
        keep_tokens: createKeepTokens,
        rgba_bg_color: createBg,
      });
      setCreateOpen(false);
      setCreateName('');
      setCreateDesc('');
      setCreateTrigger('');
      onToast?.(`已创建数据集「${created.name}」`, 'success');
      onSelectDataset(created.id);
    } catch (err) {
      onToast?.(`创建失败：${apiMessage(err)}`, 'error');
    } finally {
      setCreating(false);
    }
  }

  async function handleSaveDatasetMeta() {
    if (!detail) return;
    setSavingMeta(true);
    try {
      const updated = await updateTrainDataset(detail.dataset.id, {
        trigger_word: draftTrigger.trim(),
        keep_tokens: draftKeepTokens,
      });
      setDetail((curr) => (curr ? { ...curr, dataset: updated } : curr));
      onToast?.('已更新数据集触发词设置', 'success');
    } catch (err) {
      onToast?.(`保存失败：${apiMessage(err)}`, 'error');
    } finally {
      setSavingMeta(false);
    }
  }

  async function handleUploadFiles(fileList: FileList | null) {
    if (!detail || !fileList || fileList.length === 0) return;
    const files = Array.from(fileList);
    setUploading(true);
    try {
      const res = await uploadTrainDatasetFiles(detail.dataset.id, files, inheritPromptOnUpload);
      const parts = [`已上传 ${res.imported_count} 张`];
      if (res.deduped_count > 0) parts.push(`去重 ${res.deduped_count} 张`);
      if (res.error_count > 0) parts.push(`失败 ${res.error_count} 张`);
      onToast?.(parts.join('，'), res.error_count > 0 ? 'warning' : 'success');
      if (res.errors.length > 0) {
        onToast?.(res.errors.slice(0, 2).map((e) => `${e.filename}: ${e.message}`).join('；'), 'warning');
      }
      await fetchDetail(detail.dataset.id);
    } catch (err) {
      onToast?.(`上传失败：${apiMessage(err)}`, 'error');
    } finally {
      setUploading(false);
      if (fileInputRef.current) fileInputRef.current.value = '';
    }
  }

  async function startZipUpload(file: File, existing: TrainDatasetImport | null = null) {
    if (!detail) return;
    zipAbortRef.current?.abort();
    const controller = new AbortController();
    zipAbortRef.current = controller;
    setZipFileRef(file);
    setZipUploading(true);
    setZipError('');
    try {
      const queued = await uploadZipWithResume({
        datasetId: detail.dataset.id,
        file,
        inheritPrompt: inheritPromptOnUpload,
        existingImport: existing,
        signal: controller.signal,
        onProgress: (prog) => {
          setZipUploadProgress(prog);
          if (prog.importRecord) setZipImport(prog.importRecord);
        },
      });
      setZipImport(queued);
      setZipUploadProgress(null);
      onToast?.('ZIP 分片上传完毕，已提交后台异步解包与入库', 'info');
    } catch (err) {
      if (err instanceof ApiError && err.code === 'ABORTED') {
        setZipError('分片上传已暂停，可点击「断点续传」或取消作业。');
      } else {
        const msg = apiMessage(err);
        setZipError(msg);
        onToast?.(`ZIP 分片上传中断：${msg}`, 'error');
      }
    } finally {
      setZipUploading(false);
      if (zipInputRef.current) zipInputRef.current.value = '';
    }
  }

  function handleSelectZipFile(fileList: FileList | null) {
    if (!fileList || fileList.length === 0) return;
    const file = fileList[0];
    if (!file) return;
    void startZipUpload(file, null);
  }

  function handleResumeZipUpload() {
    if (!zipFileRef || !zipImport || zipImport.state !== 'uploading_chunks') return;
    void startZipUpload(zipFileRef, zipImport);
  }

  async function handleCancelZipImport() {
    if (!detail || !zipImport) return;
    zipAbortRef.current?.abort();
    try {
      const cancelled = await cancelZipDatasetImport(detail.dataset.id, zipImport.id);
      setZipImport(cancelled);
      setZipUploadProgress(null);
      setZipFileRef(null);
      setZipError('');
      onToast?.('已取消 ZIP 导入作业并清理临时分片', 'info');
    } catch (err) {
      onToast?.(`取消失败：${apiMessage(err)}`, 'error');
    }
  }

  async function handleExportZip() {
    if (!detail) return;
    setExportingZip(true);
    try {
      const res = await exportTrainDatasetZip(detail.dataset.id, {
        fallbackFilename: `${detail.dataset.name || detail.dataset.id}.zip`,
      });
      onToast?.(`已导出标准数据集 ZIP：${res.filename}（${bytesLabel(res.size)}）`, 'success');
    } catch (err) {
      onToast?.(`导出 ZIP 失败：${apiMessage(err)}`, 'error');
    } finally {
      setExportingZip(false);
    }
  }

  async function handleSaveItem() {
    if (!detail || !selectedItem) return;
    setSavingItem(true);
    setVersionConflict('');
    try {
      const updated = await updateTrainDatasetItem(detail.dataset.id, selectedItem.id, {
        expected_version: selectedItem.version,
        caption: draftCaption,
        included: draftIncluded,
      });
      setDetail((curr) => {
        if (!curr) return curr;
        return {
          ...curr,
          items: curr.items.map((it) => (it.id === updated.id ? updated : it)),
        };
      });
      onToast?.('已保存条目标注', 'success');
      void fetchDetail(detail.dataset.id);
    } catch (err) {
      if (err instanceof ApiError && (err.status === 409 || err.code === 'VERSION_CONFLICT')) {
        setVersionConflict(err.message || '该条目已被并发修改，请刷新后重试。');
      } else {
        onToast?.(`保存失败：${apiMessage(err)}`, 'error');
      }
    } finally {
      setSavingItem(false);
    }
  }

  async function handleBatchAction(
    payload: Parameters<typeof batchEditDatasetCaptions>[1],
    label: string,
  ) {
    if (!detail) return;
    setBatchBusy(true);
    try {
      const res = await batchEditDatasetCaptions(detail.dataset.id, payload);
      onToast?.(`${label}：已更新 ${res.updated_count} 张（跳过 ${res.skipped_count} 张）`, 'success');
      await fetchDetail(detail.dataset.id);
    } catch (err) {
      onToast?.(`${label}失败：${apiMessage(err)}`, 'error');
    } finally {
      setBatchBusy(false);
    }
  }

  async function executeDeleteDataset(ds: TrainDataset) {
    try {
      await deleteTrainDataset(ds.id);
      onToast?.(`已删除数据集「${ds.name}」`, 'success');
      setConfirmDeleteDataset(null);
      if (selectedDatasetId === ds.id) {
        onSelectDataset('');
      } else {
        await fetchList();
      }
    } catch (err) {
      onToast?.(`删除失败：${apiMessage(err)}`, 'error');
    }
  }

  async function executeDeleteItem(item: TrainDatasetItem) {
    if (!detail) return;
    try {
      await deleteTrainDatasetItem(detail.dataset.id, item.id);
      onToast?.(`已移除图片「${item.filename}」`, 'success');
      setConfirmDeleteItem(null);
      await fetchDetail(detail.dataset.id);
    } catch (err) {
      onToast?.(`删除失败：${apiMessage(err)}`, 'error');
    }
  }

  // ── List View ─────────────────────────────────────────────────────────────

  if (!selectedDatasetId) {
    return (
      <div className={styles.trainShell}>
        <div className={styles.sectionHeader}>
          <div>
            <h2>数据集工作台</h2>
            <p className="muted small" style={{ margin: '2px 0 0' }}>
              原图直存 Google Drive（datasets/），宿主机仅保留 400px 去 EXIF WebP 缩略图。
            </p>
          </div>
          <div className={styles.headerActions}>
            <button
              type="button"
              className="button secondary small"
              disabled={loadingList}
              onClick={() => void fetchList()}
            >
              <RefreshCw size={14} aria-hidden /> 刷新
            </button>
            <button
              type="button"
              className="button primary small"
              onClick={() => setCreateOpen(true)}
            >
              <Plus size={14} aria-hidden /> 新建数据集
            </button>
          </div>
        </div>

        {listError && <p className="small" style={{ color: 'var(--danger)' }}>{listError}</p>}

        {loadingList && datasets.length === 0 ? (
          <p className="muted small"><Loader2 size={14} className="spin" aria-hidden /> 正在加载数据集…</p>
        ) : datasets.length === 0 ? (
          <div className={styles.placeholderCard}>
            <FolderPlus size={28} strokeWidth={1.5} className="muted" aria-hidden />
            <strong>尚未创建炼丹数据集</strong>
            <p className="muted small" style={{ maxWidth: 420, margin: 0 }}>
              新建数据集后，可从本地上传多张静态图片，或在「作品」页多选原生 ComfyUI 作品直接导入，并在线精修触发词与标签。
            </p>
            <button type="button" className="button primary small" onClick={() => setCreateOpen(true)}>
              <Plus size={14} aria-hidden /> 创建第一个数据集
            </button>
          </div>
        ) : (
          <div className={styles.datasetGrid}>
            {datasets.map((ds) => {
              const thumbs = ds.cover_thumb_urls || [];
              const capRatio = ds.image_count > 0 ? Math.round((ds.captioned_count / ds.image_count) * 100) : 0;
              return (
                <article
                  key={ds.id}
                  className={styles.datasetCard}
                  onClick={() => onSelectDataset(ds.id)}
                >
                  <div className={`${styles.collageBox} ${thumbs.length === 1 ? styles.collageSingle : ''}`}>
                    {thumbs.length === 0 ? (
                      <div className={styles.collageEmpty}>
                        <ImageIcon size={20} strokeWidth={1.5} aria-hidden />
                      </div>
                    ) : (
                      thumbs.slice(0, 4).map((url, idx) => (
                        <img key={`${ds.id}-${idx}`} src={url} alt="" className={styles.collageImg} loading="lazy" />
                      ))
                    )}
                    <span className={styles.archBadge}>{ARCH_LABELS[ds.target_arch] || ds.target_arch}</span>
                  </div>
                  <div className={styles.datasetCardBody}>
                    <div className={styles.datasetTitleRow}>
                      <span className={styles.datasetName}>{ds.name}</span>
                      <button
                        type="button"
                        className="iconButton"
                        aria-label={`删除数据集 ${ds.name}`}
                        title="删除数据集"
                        onClick={(e) => {
                          e.stopPropagation();
                          setConfirmDeleteDataset(ds);
                        }}
                      >
                        <Trash2 size={14} aria-hidden />
                      </button>
                    </div>
                    <div className={styles.datasetMeta}>
                      <span>{CONCEPT_LABELS[ds.concept_type] || ds.concept_type}</span>
                      <span>{ds.image_count} 张图（启用 {ds.included_count}）</span>
                      <span>已标 {ds.captioned_count}/{ds.image_count}</span>
                      <span>{bytesLabel(ds.total_bytes)}</span>
                    </div>
                    <div className={styles.progressTrack} title={`标注完成率 ${capRatio}%`}>
                      <div className={styles.progressFill} style={{ width: `${capRatio}%` }} />
                    </div>
                  </div>
                </article>
              );
            })}
          </div>
        )}

        {createOpen && (
          <div className={styles.modalBackdrop} role="presentation" onClick={() => setCreateOpen(false)}>
            <section
              className={styles.modalCard}
              role="dialog"
              aria-modal="true"
              aria-label="新建炼丹数据集"
              onClick={(e) => e.stopPropagation()}
            >
              <div className={styles.sectionHeader}>
                <h2>新建炼丹数据集</h2>
                <button type="button" className="iconButton" aria-label="关闭" onClick={() => setCreateOpen(false)}>
                  <X size={16} aria-hidden />
                </button>
              </div>
              <form onSubmit={(e) => void handleCreateDataset(e)} className={styles.trainShell}>
                <label className={styles.fieldLabel}>
                  <span>名称 *</span>
                  <input
                    className={styles.fieldInput}
                    required
                    maxLength={120}
                    placeholder="例如：画师A-水彩风 / 角色B-立绘"
                    value={createName}
                    onChange={(e) => setCreateName(e.target.value)}
                  />
                </label>
                <div className={styles.formGrid}>
                  <label className={styles.fieldLabel}>
                    <span>目标底模架构</span>
                    <select
                      className={styles.fieldSelect}
                      value={createArch}
                      onChange={(e) => setCreateArch(e.target.value as TrainTargetArch)}
                    >
                      <option value="anima">Anima</option>
                      <option value="krea2">Krea-2</option>
                      <option value="moss">MOSS-Image</option>
                      <option value="other">其他 / 通用</option>
                    </select>
                  </label>
                  <label className={styles.fieldLabel}>
                    <span>概念类型</span>
                    <select
                      className={styles.fieldSelect}
                      value={createConcept}
                      onChange={(e) => setCreateConcept(e.target.value as TrainConceptType)}
                    >
                      <option value="style">画风 (Style)</option>
                      <option value="character">角色 (Character)</option>
                      <option value="concept">概念 (Concept)</option>
                      <option value="general">综合 (General)</option>
                    </select>
                  </label>
                  <label className={styles.fieldLabel}>
                    <span>触发词 (Trigger Word)</span>
                    <input
                      className={styles.fieldInput}
                      maxLength={120}
                      placeholder="例如：artist_alpha_style"
                      value={createTrigger}
                      onChange={(e) => setCreateTrigger(e.target.value)}
                    />
                  </label>
                  <label className={styles.fieldLabel}>
                    <span>Keep Tokens</span>
                    <input
                      type="number"
                      min={0}
                      max={20}
                      className={styles.fieldInput}
                      value={createKeepTokens}
                      onChange={(e) => setCreateKeepTokens(Math.max(0, Math.min(20, Number(e.target.value) || 0)))}
                    />
                  </label>
                </div>
                <label className={styles.fieldLabel}>
                  <span>透明 PNG 预览/合成底色</span>
                  <select
                    className={styles.fieldSelect}
                    value={createBg}
                    onChange={(e) => setCreateBg(e.target.value as '#FFFFFF' | '#000000')}
                  >
                    <option value="#FFFFFF">白色 (#FFFFFF，默认)</option>
                    <option value="#000000">黑色 (#000000)</option>
                  </select>
                </label>
                <label className={styles.fieldLabel}>
                  <span>备注说明</span>
                  <input
                    className={styles.fieldInput}
                    maxLength={1000}
                    placeholder="可选：记录筛选标准、训练目标或备注"
                    value={createDesc}
                    onChange={(e) => setCreateDesc(e.target.value)}
                  />
                </label>
                <div className="actions" style={{ justifyContent: 'flex-end' }}>
                  <button type="button" className="button secondary small" onClick={() => setCreateOpen(false)}>
                    取消
                  </button>
                  <button type="submit" className="button primary small" disabled={creating || !createName.trim()}>
                    {creating ? '创建中…' : '创建数据集'}
                  </button>
                </div>
              </form>
            </section>
          </div>
        )}

        <ConfirmDialog
          open={Boolean(confirmDeleteDataset)}
          title="删除炼丹数据集？"
          description={
            confirmDeleteDataset
              ? `将删除数据集「${confirmDeleteDataset.name}」及其未被活跃训练引用的图片文件，此操作不可撤销。`
              : ''
          }
          confirmLabel="确认删除"
          danger
          onCancel={() => setConfirmDeleteDataset(null)}
          onConfirm={() => { if (confirmDeleteDataset) void executeDeleteDataset(confirmDeleteDataset); }}
        />
      </div>
    );
  }

  // ── Detail View ───────────────────────────────────────────────────────────

  const ds = detail?.dataset;
  const health = detail?.health_summary;

  return (
    <div className={styles.trainShell}>
      <div className={styles.detailTopCard}>
        <div className={styles.detailMetaBar}>
          <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
            <button
              type="button"
              className="button secondary small"
              onClick={() => {
                setPage(1);
                setSelectedTag('');
                setSearchQuery('');
                setFilterMode('all');
                onSelectDataset('');
              }}
            >
              <ArrowLeft size={14} aria-hidden /> 返回列表
            </button>
            <div>
              <strong style={{ fontSize: 16 }}>{ds?.name || '加载中…'}</strong>
              {ds && (
                <div className="muted small">
                  {ARCH_LABELS[ds.target_arch]} · {CONCEPT_LABELS[ds.concept_type]} · {ds.image_count} 张 · {bytesLabel(ds.total_bytes)}
                </div>
              )}
            </div>
          </div>

          <div className={styles.headerActions}>
            <input
              ref={fileInputRef}
              type="file"
              accept="image/png,image/jpeg,image/webp"
              multiple
              hidden
              onChange={(e) => void handleUploadFiles(e.target.files)}
            />
            <input
              ref={zipInputRef}
              type="file"
              accept=".zip,application/zip,application/x-zip-compressed"
              hidden
              onChange={(e) => handleSelectZipFile(e.target.files)}
            />
            <label className={styles.toggleSwitch} title="上传 PNG 时自动提取正向提示词作为初始标注">
              <input
                type="checkbox"
                checked={inheritPromptOnUpload}
                onChange={(e) => setInheritPromptOnUpload(e.target.checked)}
              />
              <span className="small muted">继承 PNG 提示词</span>
            </label>
            {ds && (
              <button
                type="button"
                className="button primary small"
                disabled={ds.included_count === 0}
                onClick={() => {
                  setCaptionResumeTarget(null);
                  setCaptionModalOpen(true);
                }}
              >
                <Sparkles size={14} aria-hidden /> Colab 批量打标
              </button>
            )}
            <button
              type="button"
              className="button secondary small"
              disabled={uploading}
              onClick={() => fileInputRef.current?.click()}
            >
              <Upload size={14} aria-hidden /> {uploading ? '上传中…' : '上传本地多图'}
            </button>
            <button
              type="button"
              className="button secondary small"
              disabled={zipUploading || zipImport?.state === 'queued' || zipImport?.state === 'processing'}
              onClick={() => zipInputRef.current?.click()}
            >
              <FileArchive size={14} aria-hidden /> {zipUploading ? 'ZIP 分片上传中…' : '上传 ZIP 压缩包'}
            </button>
            {onOpenGallery && (
              <button type="button" className="button secondary small" onClick={onOpenGallery}>
                <ImageIcon size={14} aria-hidden /> 从作品库导入
              </button>
            )}
            {ds && (
              <button
                type="button"
                className="button secondary small"
                disabled={exportingZip || ds.included_count === 0}
                title="导出图片与同名 .txt 同目录 + Fizgig/Kohya 标准 dataset.toml"
                onClick={() => void handleExportZip()}
              >
                {exportingZip ? <Loader2 size={14} className="spin" aria-hidden /> : <Download size={14} aria-hidden />}
                {' '}{exportingZip ? '打包导出中…' : '导出标准 ZIP'}
              </button>
            )}
            {ds && (
              <button
                type="button"
                className="button danger small"
                onClick={() => setConfirmDeleteDataset(ds)}
              >
                <Trash2 size={14} aria-hidden /> 删除
              </button>
            )}
          </div>
        </div>

        {ds && (
          <div className={styles.triggerBar}>
            <label className={styles.inlineField}>
              <span>触发词</span>
              <input
                className={styles.inlineInput}
                value={draftTrigger}
                placeholder="例如：artist_alpha"
                onChange={(e) => setDraftTrigger(e.target.value)}
              />
            </label>
            <label className={styles.inlineField}>
              <span>Keep Tokens</span>
              <input
                type="number"
                min={0}
                max={20}
                className={`${styles.inlineInput} ${styles.inlineInputSmall}`}
                value={draftKeepTokens}
                onChange={(e) => setDraftKeepTokens(Math.max(0, Math.min(20, Number(e.target.value) || 0)))}
              />
            </label>
            <button
              type="button"
              className="button secondary small"
              disabled={savingMeta}
              onClick={() => void handleSaveDatasetMeta()}
            >
              <Check size={14} aria-hidden /> 保存触发词
            </button>
            <button
              type="button"
              className="button secondary small"
              disabled={batchBusy || !draftTrigger.trim()}
              onClick={() => void handleBatchAction({ action: 'prepend_trigger', trigger_word: draftTrigger.trim() }, '全集前置触发词')}
            >
              <Sparkles size={14} aria-hidden /> 一键幂等前置触发词
            </button>
          </div>
        )}

        {health && (
          <div className={styles.healthRow}>
            <span className={styles.healthPill}>启用 {health.included_count} / {health.total_images}</span>
            <span className={styles.healthPill}>已标注 {health.captioned_count} / {health.total_images}</span>
            {health.uncaptioned_count > 0 && (
              <span className={`${styles.healthPill} ${styles.healthPillWarn}`}>
                未标注 {health.uncaptioned_count}
              </span>
            )}
            {health.low_resolution_count > 0 && (
              <span className={`${styles.healthPill} ${styles.healthPillWarn}`}>
                <AlertTriangle size={12} aria-hidden /> 低分辨率 {health.low_resolution_count}
              </span>
            )}
            {health.extreme_aspect_ratio_count > 0 && (
              <span className={`${styles.healthPill} ${styles.healthPillWarn}`}>
                极端长宽比 {health.extreme_aspect_ratio_count}
              </span>
            )}
            {health.has_alpha_count > 0 && (
              <span className={styles.healthPill}>
                含透明通道 {health.has_alpha_count}（底色 {ds?.rgba_bg_color || '#FFFFFF'}）
              </span>
            )}
          </div>
        )}
      </div>

      {/* Live Batch Caption Progress Banner */}
      {captionRun && (() => {
        const isActive = captionRun.state === 'queued' || captionRun.state === 'running';
        const pct = captionRun.total_count > 0
          ? Math.min(100, Math.round((captionRun.acked_seq / captionRun.total_count) * 100))
          : 0;
        const captionStateLabels: Record<string, string> = {
          queued: '排队等待算力',
          running: '批量打标运行中',
          completed: '批量打标已完成',
          partial_interrupted: '部分中断（可续跑）',
          cancelled: '已取消',
          failed: '执行失败',
        };
        const unresolvedConflicts: CaptionConflictItem[] = (captionRun.conflict_items || []).filter((c) => !c.resolved);
        return (
          <section className={styles.importBanner} aria-label="批量打标进度与状态">
            <div className={styles.importBannerHeader}>
              <div className={styles.importBannerTitle}>
                {isActive
                  ? <Loader2 size={14} className={styles.spin} aria-hidden />
                  : <Sparkles size={14} aria-hidden />}
                <span>批量打标：{captionRun.engine_label || captionRun.engine}</span>
                <span className={styles.healthPill}>
                  {captionStateLabels[captionRun.state] || captionRun.state}
                </span>
                {captionRun.borrowed_native && (
                  <span className={styles.badge}>借用原生实例</span>
                )}
              </div>
              <div className={styles.headerActions}>
                {unresolvedConflicts.length > 0 && (
                  <button
                    type="button"
                    className="button secondary small"
                    onClick={() => {
                      const next = !conflictPanelOpen;
                      setConflictPanelOpen(next);
                      if (next) void getCaptionRun(captionRun.id).then(setCaptionRun).catch(() => {});
                    }}
                  >
                    <AlertTriangle size={13} aria-hidden /> 处理人工冲突 ({unresolvedConflicts.length})
                  </button>
                )}
                {captionRun.can_resume && ds && (
                  <button
                    type="button"
                    className="button primary small"
                    onClick={() => {
                      setCaptionResumeTarget(captionRun);
                      setCaptionModalOpen(true);
                    }}
                  >
                    <RotateCcw size={13} aria-hidden /> 续跑未完成项
                  </button>
                )}
                {isActive && captionRun.job_id && (
                  <button
                    type="button"
                    className="button danger small"
                    disabled={cancellingCaption || captionRun.cancel_requested}
                    onClick={() => void handleCancelCaptionRun()}
                  >
                    <Square size={13} aria-hidden /> {captionRun.cancel_requested ? '正在安全收口…' : '取消打标'}
                  </button>
                )}
                {(captionRun.tail_log || []).length > 0 && (
                  <button
                    type="button"
                    className="button ghost small"
                    onClick={() => setCaptionLogOpen((v) => !v)}
                  >
                    <Terminal size={13} aria-hidden /> 日志
                    {captionLogOpen ? <ChevronUp size={13} aria-hidden /> : <ChevronDown size={13} aria-hidden />}
                  </button>
                )}
                {!isActive && unresolvedConflicts.length === 0 && (
                  <button
                    type="button"
                    className="button ghost small"
                    onClick={() => setCaptionRun(null)}
                    aria-label="收起打标状态栏"
                  >
                    <X size={13} aria-hidden />
                  </button>
                )}
              </div>
            </div>

            <div className={styles.progressTrack}>
              <div className={styles.progressFill} style={{ width: `${pct}%` }} />
            </div>

            <div className={styles.importBannerMeta}>
              <span>已确认 {captionRun.acked_seq} / {captionRun.total_count} 张 ({pct}%)</span>
              <span>已落库 {captionRun.completed_count}</span>
              {captionRun.conflict_count > 0 && (
                <span style={{ color: 'var(--warning)' }}>冲突待确认 {captionRun.conflict_count}</span>
              )}
              {captionRun.failed_count > 0 && (
                <span style={{ color: 'var(--danger)' }}>失败 {captionRun.failed_count}</span>
              )}
              {captionRun.unacked_count > 0 && <span>未确认 {captionRun.unacked_count}</span>}
              {captionRun.job_stage_detail && <span>{captionRun.job_stage_detail}</span>}
            </div>

            {captionRun.job_error_message && (
              <div className={styles.importBannerError}>{captionRun.job_error_message}</div>
            )}

            {captionLogOpen && (captionRun.tail_log || []).length > 0 && (
              <pre className={styles.captionTailLog}>
                {(captionRun.tail_log || []).join('\n')}
              </pre>
            )}

            {conflictPanelOpen && unresolvedConflicts.length > 0 && (
              <div className={styles.conflictPanel} role="region" aria-label="批量打标人工编辑冲突解决面板">
                <div className={styles.importBannerHeader}>
                  <div className={styles.importBannerTitle}>
                    <AlertTriangle size={14} aria-hidden />
                    <span>检测到 {unresolvedConflicts.length} 张图片在打标期间被人工或批处理修改（未静默覆盖）</span>
                  </div>
                  <div className={styles.headerActions}>
                    <button
                      type="button"
                      className="button secondary small"
                      disabled={Boolean(resolvingConflictId)}
                      onClick={() => void handleResolveConflicts(
                        unresolvedConflicts.map((c) => ({
                          item_id: c.item_id,
                          decision: 'keep_manual',
                        })),
                        '全部保留人工版',
                      )}
                    >
                      全部保留人工版
                    </button>
                    <button
                      type="button"
                      className="button primary small"
                      disabled={Boolean(resolvingConflictId)}
                      onClick={() => void handleResolveConflicts(
                        unresolvedConflicts.map((c) => ({
                          item_id: c.item_id,
                          decision: 'accept_new',
                          expected_version: c.live_version ?? c.conflict_version,
                        })),
                        '全部采用新标',
                      )}
                    >
                      全部采用新标
                    </button>
                  </div>
                </div>

                {conflictError && (
                  <div className="status error" role="alert">{conflictError}</div>
                )}

                {unresolvedConflicts.map((c) => {
                  const busy = resolvingConflictId === c.item_id || resolvingConflictId === '__bulk__';
                  const ver = c.live_version ?? c.conflict_version;
                  return (
                    <div key={c.item_id} className={styles.conflictItemCard}>
                      <div className={styles.importBannerHeader}>
                        <strong>{c.filename}</strong>
                        <span className="muted small">
                          快照 v{c.expected_version} → 当前 v{ver}
                          {c.stale_since_conflict ? '（冲突后再次被修改）' : ''}
                        </span>
                      </div>
                      <div className={styles.conflictCompareGrid}>
                        <div>
                          <div className="muted small" style={{ marginBottom: 4 }}>当前人工版本（v{ver}）</div>
                          <div className={styles.conflictCaptionBox}>
                            {(c.live_caption ?? c.current_caption) || '（空白）'}
                          </div>
                        </div>
                        <div>
                          <div className="muted small" style={{ marginBottom: 4 }}>批量打标新版本</div>
                          <div className={styles.conflictCaptionBox}>
                            {c.proposed_caption || '（空白）'}
                          </div>
                        </div>
                      </div>
                      <div className="actions" style={{ justifyContent: 'flex-end' }}>
                        <button
                          type="button"
                          className="button secondary small"
                          disabled={busy}
                          onClick={() => void handleResolveConflicts(
                            [{ item_id: c.item_id, decision: 'keep_manual' }],
                            '保留人工版',
                          )}
                        >
                          保留人工版
                        </button>
                        <button
                          type="button"
                          className="button primary small"
                          disabled={busy}
                          onClick={() => void handleResolveConflicts(
                            [{ item_id: c.item_id, decision: 'accept_new', expected_version: ver }],
                            '采用新标',
                          )}
                        >
                          采用新标
                        </button>
                      </div>
                    </div>
                  );
                })}
              </div>
            )}
          </section>
        );
      })()}

      {/* Chunked ZIP Import Progress Banner */}
      {(zipImport || zipUploading) && (() => {
        const state = zipImport?.state || 'uploading_chunks';
        const isActive = state === 'uploading_chunks' || state === 'queued' || state === 'processing';
        const chunkPct = zipUploadProgress && zipUploadProgress.totalBytes > 0
          ? Math.min(100, Math.round((zipUploadProgress.uploadedBytes / zipUploadProgress.totalBytes) * 100))
          : zipImport && zipImport.total_bytes > 0
            ? Math.min(100, Math.round((zipImport.received_bytes / zipImport.total_bytes) * 100))
            : 0;
        const procPct = zipImport && zipImport.total_entries > 0
          ? Math.min(100, Math.round((zipImport.processed_count / zipImport.total_entries) * 100))
          : 0;
        const barPct = state === 'uploading_chunks' ? chunkPct : state === 'completed' ? 100 : procPct;
        const stateLabel: Record<string, string> = {
          uploading_chunks: zipUploading ? '分片上传中' : '上传已暂停（可断点续传）',
          queued: '排队等待后台解包',
          processing: '后台安全解包并上传 Drive 中',
          completed: 'ZIP 导入完成',
          failed: 'ZIP 导入失败',
          cancelled: '已取消导入',
          expired: '分片上传会话已过期',
        };
        const canResume = !zipUploading && state === 'uploading_chunks' && Boolean(zipFileRef);
        return (
          <section className={styles.importBanner} aria-label="大 ZIP 分片导入进度">
            <div className={styles.importBannerHeader}>
              <div className={styles.importBannerTitle}>
                {(zipUploading || state === 'queued' || state === 'processing')
                  ? <Loader2 size={14} className="spin" aria-hidden />
                  : <FileArchive size={14} aria-hidden />}
                <span>{zipImport?.filename || zipFileRef?.name || 'dataset.zip'}</span>
                <span className={styles.healthPill}>{stateLabel[state] || state}</span>
              </div>
              <div className={styles.headerActions}>
                {canResume && (
                  <button
                    type="button"
                    className="button primary small"
                    onClick={handleResumeZipUpload}
                  >
                    <RotateCcw size={13} aria-hidden /> 断点续传
                  </button>
                )}
                {isActive && zipImport && (
                  <button
                    type="button"
                    className="button danger small"
                    onClick={() => void handleCancelZipImport()}
                  >
                    取消导入
                  </button>
                )}
                {!isActive && (
                  <button
                    type="button"
                    className="button secondary small"
                    onClick={() => {
                      setZipImport(null);
                      setZipUploadProgress(null);
                      setZipFileRef(null);
                      setZipError('');
                    }}
                  >
                    关闭
                  </button>
                )}
              </div>
            </div>
            <div className={styles.progressTrack}>
              <div className={styles.progressFill} style={{ width: `${barPct}%` }} />
            </div>
            <div className={styles.importBannerMeta}>
              {state === 'uploading_chunks' ? (
                <>
                  <span>
                    已上传分片 {Object.keys(zipImport?.received_chunks || {}).length} / {zipImport?.expected_chunk_count || zipUploadProgress?.totalChunks || 1}
                  </span>
                  <span>
                    {bytesLabel(zipImport?.received_bytes || zipUploadProgress?.uploadedBytes || 0)} / {bytesLabel(zipImport?.total_bytes || zipUploadProgress?.totalBytes || 0)} ({chunkPct}%)
                  </span>
                  {zipUploadProgress?.attempt && zipUploadProgress.attempt > 1 && (
                    <span>第 {zipUploadProgress.attempt} 次重试…</span>
                  )}
                </>
              ) : (
                <>
                  <span>已处理 {zipImport?.processed_count ?? 0} / {zipImport?.total_entries ?? 0}</span>
                  <span>入库 {zipImport?.imported_count ?? 0} 张</span>
                  <span>去重 {zipImport?.deduped_count ?? 0}</span>
                  <span>跳过 {zipImport?.skipped_count ?? 0}</span>
                  {(zipImport?.error_count ?? 0) > 0 && <span>异常 {zipImport?.error_count}</span>}
                </>
              )}
            </div>
            {(zipError || zipImport?.error_message) && (
              <div className={styles.importBannerError}>
                {zipError || zipImport?.error_message}
              </div>
            )}
          </section>
        );
      })()}

      {/* Collapsible Tag Frequency Cloud */}
      {detail && detail.tag_frequencies.length > 0 && (
        <details className={styles.tagCloudDetails}>
          <summary>
            <Tag size={13} style={{ verticalAlign: 'middle', marginRight: 6 }} aria-hidden />
            词频 TOP 标签（{detail.tag_frequencies.length} 个 — 点击筛选，点 × 全集一键移除）
          </summary>
          <div className={styles.tagCloudWrap}>
            {detail.tag_frequencies.map((tf) => {
              const active = selectedTag.toLowerCase() === tf.tag.toLowerCase();
              return (
                <span key={tf.tag} className={`${styles.tagCapsule} ${active ? styles.tagCapsuleActive : ''}`}>
                  <button
                    type="button"
                    className={styles.tagCapsuleBtn}
                    onClick={() => {
                      setSelectedTag(active ? '' : tf.tag);
                      setPage(1);
                    }}
                  >
                    <span>{tf.tag}</span>
                    <span className="muted">({tf.count})</span>
                  </button>
                  <button
                    type="button"
                    className={styles.tagCapsuleRemove}
                    title={`全集移除标签「${tf.tag}」`}
                    aria-label={`全集移除标签 ${tf.tag}`}
                    disabled={batchBusy}
                    onClick={() => void handleBatchAction({ action: 'remove_tags', tags: [tf.tag] }, `移除标签「${tf.tag}」`)}
                  >
                    <X size={12} aria-hidden />
                  </button>
                </span>
              );
            })}
          </div>
        </details>
      )}

      {/* Batch Find & Replace */}
      {detail && detail.dataset.image_count > 0 && (
        <div className={styles.batchToolsBar}>
          <span className="small muted">批量查找替换：</span>
          <input
            className={styles.inlineInput}
            placeholder="查找文本…"
            value={batchFind}
            onChange={(e) => setBatchFind(e.target.value)}
          />
          <input
            className={styles.inlineInput}
            placeholder="替换为（留空即删除）…"
            value={batchReplace}
            onChange={(e) => setBatchReplace(e.target.value)}
          />
          <button
            type="button"
            className="button secondary small"
            disabled={batchBusy || !batchFind}
            onClick={() => void handleBatchAction({ action: 'find_replace', find: batchFind, replace: batchReplace }, '批量查找替换')}
          >
            执行替换
          </button>
        </div>
      )}

      {/* Filter & Search Row */}
      <div className={styles.filterRow}>
        <div className={styles.chipGroup}>
          {([
            ['all', '全部'],
            ['uncaptioned', '未标注'],
            ['excluded', '已排除'],
            ['low_resolution', '低分辨率'],
            ['has_alpha', '含透明通道'],
          ] as [ItemFilterMode, string][]).map(([key, label]) => (
            <button
              key={key}
              type="button"
              className={`${styles.chip} ${filterMode === key ? styles.chipActive : ''}`}
              onClick={() => {
                setFilterMode(key);
                setPage(1);
              }}
            >
              {label}
            </button>
          ))}
          {selectedTag && (
            <button
              type="button"
              className={`${styles.chip} ${styles.chipActive}`}
              onClick={() => setSelectedTag('')}
            >
              标签: {selectedTag} ×
            </button>
          )}
        </div>

        <label className={styles.inlineField}>
          <Search size={14} aria-hidden />
          <input
            className={styles.inlineInput}
            placeholder="搜索文件名或标注…"
            value={searchQuery}
            onChange={(e) => {
              setSearchQuery(e.target.value);
              setPage(1);
            }}
          />
        </label>
      </div>

      {detailError && <p className="small" style={{ color: 'var(--danger)' }}>{detailError}</p>}

      {loadingDetail && !detail ? (
        <p className="muted small"><Loader2 size={14} className="spin" aria-hidden /> 正在加载数据集详情…</p>
      ) : detail && detail.items.length === 0 ? (
        <div className={styles.placeholderCard}>
          <ImageIcon size={24} strokeWidth={1.5} className="muted" aria-hidden />
          <strong>暂无符合条件的图片</strong>
          <p className="muted small" style={{ margin: 0 }}>
            点击上方「上传本地多图」添加静态 PNG / JPEG / WebP，或在作品库批量导入。
          </p>
        </div>
      ) : detail && (
        <div className={styles.detailSplit}>
          <div>
            <div className={styles.itemGrid}>
              {detail.items.map((item) => {
                const isSelected = item.id === selectedItemId;
                return (
                  <button
                    key={item.id}
                    type="button"
                    className={`${styles.itemTile} ${isSelected ? styles.itemTileSelected : ''} ${!item.included ? styles.itemTileExcluded : ''}`}
                    onClick={() => setSelectedItemId(item.id)}
                  >
                    <div className={styles.itemThumbWrap}>
                      <img src={item.thumb_url} alt={item.filename} className={styles.itemThumb} loading="lazy" />
                      {item.quality_warnings.length > 0 && (
                        <span className={styles.itemWarnBadge}>!</span>
                      )}
                    </div>
                    <div className={styles.itemCaptionPreview}>
                      {item.caption ? item.caption : <span className="muted">（未标注）</span>}
                    </div>
                  </button>
                );
              })}
            </div>

            {detail.pagination.total_pages > 1 && (
              <div className={styles.paginationBar}>
                <button
                  type="button"
                  className="button secondary small"
                  disabled={page <= 1}
                  onClick={() => setPage((p) => Math.max(1, p - 1))}
                >
                  上一页
                </button>
                <span className="small muted">
                  第 {detail.pagination.page} / {detail.pagination.total_pages} 页（共 {detail.pagination.total} 张）
                </span>
                <button
                  type="button"
                  className="button secondary small"
                  disabled={page >= detail.pagination.total_pages}
                  onClick={() => setPage((p) => p + 1)}
                >
                  下一页
                </button>
              </div>
            )}
          </div>

          {/* Right Inspector */}
          <aside className={styles.inspectorCard} aria-label="单图标注检查器">
            {selectedItem ? (
              <>
                <img src={selectedItem.thumb_url} alt={selectedItem.filename} className={styles.inspectorPreview} />
                <div>
                  <strong className="small" style={{ wordBreak: 'break-all' }}>{selectedItem.filename}</strong>
                  <div className="muted small">
                    {selectedItem.width} × {selectedItem.height} · {bytesLabel(selectedItem.size_bytes)} · v{selectedItem.version}
                  </div>
                </div>
                {selectedItem.quality_warnings.length > 0 && (
                  <div className={styles.healthRow}>
                    {selectedItem.quality_warnings.map((w) => (
                      <span key={w} className={`${styles.healthPill} ${styles.healthPillWarn}`}>
                        {WARNING_LABELS[w] || w}
                      </span>
                    ))}
                  </div>
                )}

                <label className={styles.toggleSwitch}>
                  <input
                    type="checkbox"
                    checked={draftIncluded}
                    onChange={(e) => setDraftIncluded(e.target.checked)}
                  />
                  <span>参与训练（included）</span>
                </label>

                <label className={styles.fieldLabel}>
                  <span>标注文本 (Caption)</span>
                  <textarea
                    className={styles.captionTextarea}
                    value={draftCaption}
                    placeholder="输入英文逗号分隔标签或自然语言描述…"
                    onChange={(e) => setDraftCaption(e.target.value)}
                  />
                </label>

                {versionConflict && (
                  <div className={styles.conflictNotice}>
                    <span>{versionConflict}</span>
                    <button
                      type="button"
                      className="button secondary small"
                      onClick={() => {
                        setVersionConflict('');
                        if (detail) void fetchDetail(detail.dataset.id);
                      }}
                    >
                      <RefreshCw size={13} aria-hidden /> 刷新最新标注
                    </button>
                  </div>
                )}

                <div className="actions" style={{ justifyContent: 'space-between' }}>
                  <button
                    type="button"
                    className="button danger small"
                    onClick={() => setConfirmDeleteItem(selectedItem)}
                  >
                    <Trash2 size={14} aria-hidden /> 移除
                  </button>
                  <button
                    type="button"
                    className="button primary small"
                    disabled={savingItem}
                    onClick={() => void handleSaveItem()}
                  >
                    <Check size={14} aria-hidden /> {savingItem ? '保存中…' : '保存标注'}
                  </button>
                </div>
              </>
            ) : (
              <p className="muted small">点击左侧图片查看和精修标注。</p>
            )}
          </aside>
        </div>
      )}

      {ds && (
        <DatasetCaptionModal
          open={captionModalOpen}
          dataset={ds}
          resumeRun={captionResumeTarget}
          onClose={() => {
            setCaptionModalOpen(false);
            setCaptionResumeTarget(null);
          }}
          onSubmitted={(run) => {
            setCaptionRun(run);
            lastAckedSeqRef.current = run.acked_seq ?? 0;
            setCaptionLogOpen(false);
          }}
          onToast={onToast}
        />
      )}

      <ConfirmDialog
        open={Boolean(confirmDeleteDataset)}
        title="删除炼丹数据集？"
        description={
          confirmDeleteDataset
            ? `将删除数据集「${confirmDeleteDataset.name}」及其未被活跃训练引用的图片文件，此操作不可撤销。`
            : ''
        }
        confirmLabel="确认删除"
        danger
        onCancel={() => setConfirmDeleteDataset(null)}
        onConfirm={() => { if (confirmDeleteDataset) void executeDeleteDataset(confirmDeleteDataset); }}
      />

      <ConfirmDialog
        open={Boolean(confirmDeleteItem)}
        title="移除数据集图片？"
        description={confirmDeleteItem ? `将移除图片「${confirmDeleteItem.filename}」并清理未被引用的 Drive 文件。` : ''}
        confirmLabel="确认移除"
        danger
        onCancel={() => setConfirmDeleteItem(null)}
        onConfirm={() => { if (confirmDeleteItem) void executeDeleteItem(confirmDeleteItem); }}
      />
    </div>
  );
}
