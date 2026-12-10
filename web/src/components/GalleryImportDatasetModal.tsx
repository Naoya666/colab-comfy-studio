import { useEffect, useState } from 'react';
import { AlertTriangle, CheckCircle2, FolderPlus, Loader2, X } from 'lucide-react';
import { apiMessage } from '../lib/gpu-api';
import { bytesLabel } from '../lib/model-library';
import {
  createTrainDataset,
  importGalleryToDataset,
  listTrainDatasets,
  previewGalleryDatasetImport,
  type GalleryImportPreview,
  type TrainDataset,
} from '../lib/train-api';
import styles from './TrainStudio.module.css';

export function GalleryImportDatasetModal({
  open,
  fileIds,
  onClose,
  onImported,
}: {
  open: boolean;
  fileIds: string[];
  onClose: () => void;
  onImported: (summary: string) => void;
}) {
  const [datasets, setDatasets] = useState<TrainDataset[]>([]);
  const [loadingList, setLoadingList] = useState(false);
  const [selectedDatasetId, setSelectedDatasetId] = useState('');
  const [creatingNew, setCreatingNew] = useState(false);
  const [newName, setNewName] = useState('');
  const [inheritPrompt, setInheritPrompt] = useState(true);
  const [preview, setPreview] = useState<GalleryImportPreview | null>(null);
  const [loadingPreview, setLoadingPreview] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState('');

  useEffect(() => {
    if (!open) return;
    let active = true;
    setLoadingList(true);
    setError('');
    setPreview(null);
    listTrainDatasets()
      .then((list) => {
        if (!active) return;
        setDatasets(list);
        if (list.length > 0) {
          setSelectedDatasetId((curr) => (curr && list.some((d) => d.id === curr) ? curr : list[0].id));
          setCreatingNew(false);
        } else {
          setSelectedDatasetId('');
          setCreatingNew(true);
        }
      })
      .catch((err) => {
        if (active) setError(apiMessage(err));
      })
      .finally(() => {
        if (active) setLoadingList(false);
      });
    return () => { active = false; };
  }, [open]);

  useEffect(() => {
    if (!open || !selectedDatasetId || creatingNew || fileIds.length === 0) {
      setPreview(null);
      return;
    }
    let active = true;
    setLoadingPreview(true);
    setError('');
    previewGalleryDatasetImport(selectedDatasetId, fileIds)
      .then((res) => {
        if (active) setPreview(res);
      })
      .catch((err) => {
        if (active) {
          setPreview(null);
          setError(apiMessage(err));
        }
      })
      .finally(() => {
        if (active) setLoadingPreview(false);
      });
    return () => { active = false; };
  }, [open, selectedDatasetId, creatingNew, fileIds]);

  if (!open) return null;

  async function handleCreateQuickDataset() {
    const clean = newName.trim();
    if (!clean) {
      setError('请输入新数据集名称');
      return;
    }
    setSubmitting(true);
    setError('');
    try {
      const created = await createTrainDataset({ name: clean });
      setDatasets((prev) => [created, ...prev]);
      setSelectedDatasetId(created.id);
      setCreatingNew(false);
      setNewName('');
    } catch (err) {
      setError(apiMessage(err));
    } finally {
      setSubmitting(false);
    }
  }

  async function handleConfirmImport() {
    if (!selectedDatasetId) return;
    setSubmitting(true);
    setError('');
    try {
      const result = await importGalleryToDataset(selectedDatasetId, fileIds, inheritPrompt);
      const parts = [`已导入 ${result.imported_count} 张`];
      if (result.deduped_count > 0) parts.push(`去重 ${result.deduped_count} 张`);
      if (result.cross_account_streamed > 0) parts.push(`跨账号流式转发 ${result.cross_account_streamed} 张`);
      if (result.error_count > 0) parts.push(`跳过/失败 ${result.error_count} 张`);
      onImported(parts.join('，'));
      onClose();
    } catch (err) {
      setError(apiMessage(err));
    } finally {
      setSubmitting(false);
    }
  }

  return (
    <div className={styles.modalBackdrop} role="presentation" onClick={onClose}>
      <section
        className={styles.modalCard}
        role="dialog"
        aria-modal="true"
        aria-label="导入原生作品到炼丹数据集"
        onClick={(e) => e.stopPropagation()}
      >
        <div className={styles.sectionHeader}>
          <h2>加入炼丹数据集（已选 {fileIds.length} 项）</h2>
          <button type="button" className="iconButton" aria-label="关闭" onClick={onClose}>
            <X size={16} aria-hidden />
          </button>
        </div>

        {loadingList ? (
          <p className="muted small"><Loader2 size={14} className="spin" aria-hidden /> 正在加载数据集…</p>
        ) : (
          <>
            <div className={styles.fieldLabel}>
              <span>目标数据集</span>
              <div style={{ display: 'flex', gap: 8 }}>
                <select
                  className={styles.fieldSelect}
                  value={creatingNew ? '__new__' : selectedDatasetId}
                  onChange={(e) => {
                    if (e.target.value === '__new__') {
                      setCreatingNew(true);
                    } else {
                      setCreatingNew(false);
                      setSelectedDatasetId(e.target.value);
                    }
                  }}
                >
                  {datasets.map((ds) => (
                    <option key={ds.id} value={ds.id}>
                      {ds.name}（{ds.image_count} 张 · {ds.target_arch}）
                    </option>
                  ))}
                  <option value="__new__">+ 新建数据集…</option>
                </select>
              </div>
            </div>

            {creatingNew && (
              <div style={{ display: 'flex', gap: 8, alignItems: 'center' }}>
                <input
                  className={styles.fieldInput}
                  placeholder="输入新数据集名称，例如：画师A-水彩风"
                  value={newName}
                  onChange={(e) => setNewName(e.target.value)}
                />
                <button
                  type="button"
                  className="button secondary small"
                  disabled={submitting || !newName.trim()}
                  onClick={() => void handleCreateQuickDataset()}
                >
                  <FolderPlus size={14} aria-hidden /> 创建
                </button>
              </div>
            )}

            <label className={styles.toggleSwitch}>
              <input
                type="checkbox"
                checked={inheritPrompt}
                onChange={(e) => setInheritPrompt(e.target.checked)}
              />
              <span>继承 PNG 元数据中的正向提示词作为初始标注草稿</span>
            </label>

            {loadingPreview && (
              <p className="muted small"><Loader2 size={14} className="spin" aria-hidden /> 正在预检 Drive 账号归属与文件类型…</p>
            )}

            {preview && !loadingPreview && (
              <div className={styles.detailTopCard}>
                <div className={styles.healthRow}>
                  <span className={styles.healthPill}>
                    <CheckCircle2 size={12} aria-hidden /> 可导入 {preview.eligible_count} 张
                  </span>
                  {preview.same_account_count > 0 && (
                    <span className={styles.healthPill}>同号零流量复制 {preview.same_account_count} 张</span>
                  )}
                  {preview.cross_account_count > 0 && (
                    <span className={`${styles.healthPill} ${styles.healthPillWarn}`}>
                      <AlertTriangle size={12} aria-hidden />
                      跨 Drive 账号 {preview.cross_account_count} 张（{bytesLabel(preview.cross_account_bytes)}）
                    </span>
                  )}
                  {preview.unsupported_count > 0 && (
                    <span className={styles.healthPill}>跳过非静态图 {preview.unsupported_count} 项</span>
                  )}
                </div>
                {preview.blocked_cross_account_count > 0 && (
                  <p className="small" style={{ color: 'var(--danger)', margin: 0 }}>
                    当前服务端已禁止跨 Google Drive 账号导入（LORA_DATASET_ALLOW_CROSS_ACCOUNT_IMPORT=0），无法导入这 {preview.blocked_cross_account_count} 张跨账号作品。
                  </p>
                )}
                {preview.cross_account_count > 0 && preview.blocked_cross_account_count === 0 && (
                  <p className="muted small" style={{ margin: 0 }}>
                    跨账号条目将由控制面按 16 MiB 分块流式转发至目标 Drive（零 VPS 落盘）。
                  </p>
                )}
              </div>
            )}
          </>
        )}

        {error && <p className="small" style={{ color: 'var(--danger)', margin: 0 }}>{error}</p>}

        <div className="actions" style={{ justifyContent: 'flex-end' }}>
          <button type="button" className="button secondary small" onClick={onClose}>
            取消
          </button>
          <button
            type="button"
            className="button primary small"
            disabled={submitting || creatingNew || !selectedDatasetId || !preview?.can_import}
            onClick={() => void handleConfirmImport()}
          >
            {submitting ? '导入中…' : `确认导入 (${preview?.eligible_count ?? 0})`}
          </button>
        </div>
      </section>
    </div>
  );
}
