import { useEffect, useMemo, useState } from 'react';
import { Eye, EyeOff, ImageOff, RotateCcw, Star, X } from 'lucide-react';
import type { CreationWorkflowPrefs, CreationWorkflowPrefsPatch, GalleryAsset, GpuWorkflow } from '../lib/gpu-api';
import { assetUrl } from '../lib/gpu-api';
import {
  familyBadgeInitial,
  familyBadgeTone,
  getPrefItem,
  inferWorkflowFamily,
  resolveWorkflowCover,
  resolveWorkflowFamily,
} from '../lib/creation-workflow-prefs';
import { workflowTitle, workflowUsage } from '../lib/workflow-copy';
import styles from '../gpu.module.css';
import orgStyles from './WorkflowOrganizer.module.css';

export interface WorkflowMetadataEditorProps {
  open: boolean;
  workflow: GpuWorkflow | null;
  prefs: CreationWorkflowPrefs;
  gallery: GalleryAsset[];
  onPatchPrefs: (patch: CreationWorkflowPrefsPatch, successMsg?: string) => Promise<void>;
  onClose: () => void;
}

export function WorkflowMetadataEditor({
  open,
  workflow,
  prefs,
  gallery,
  onPatchPrefs,
  onClose,
}: WorkflowMetadataEditorProps) {
  const wfKey = workflow?.workflow_key || '';
  const item = getPrefItem(prefs, wfKey);
  const originalTitle = workflow ? workflowTitle(workflow) : '';
  const originalDesc = workflow ? workflowUsage(workflow) : '';

  const [displayTitle, setDisplayTitle] = useState('');
  const [shortNote, setShortNote] = useState('');
  const [llmPromptNotes, setLlmPromptNotes] = useState('');
  const [familyValue, setFamilyValue] = useState('');
  const [favorite, setFavorite] = useState(false);
  const [hidden, setHidden] = useState(false);
  const [showAllGallery, setShowAllGallery] = useState(false);
  const [busy, setBusy] = useState(false);
  const [brokenCover, setBrokenCover] = useState(false);

  useEffect(() => {
    if (!open || !workflow) return;
    const current = getPrefItem(prefs, workflow.workflow_key);
    setDisplayTitle(current?.display_title || '');
    setShortNote(current?.short_note || '');
    setLlmPromptNotes(current?.llm_prompt_notes || '');
    setFamilyValue(current?.family || '');
    setFavorite(Boolean(current?.favorite));
    setHidden(Boolean(current?.hidden));
    setShowAllGallery(false);
    setBrokenCover(false);
  }, [open, workflow?.workflow_key]);

  const inferredFamily = useMemo(
    () => (workflow ? inferWorkflowFamily(workflow, prefs.families) : null),
    [workflow, prefs.families],
  );
  const resolvedFam = useMemo(
    () => (workflow ? resolveWorkflowFamily(workflow, prefs).family : null),
    [workflow, prefs],
  );
  const cover = useMemo(
    () => (wfKey ? resolveWorkflowCover(wfKey, prefs, gallery, true) : { assetId: null, url: null, source: 'none' as const }),
    [wfKey, prefs, gallery],
  );

  const imageAssets = useMemo(
    () => gallery.filter((a) => a.mime.startsWith('image/') && a.local_offloaded !== true),
    [gallery],
  );
  const matchingAssets = useMemo(
    () => imageAssets.filter((a) => a.workflow_key === wfKey),
    [imageAssets, wfKey],
  );
  const pickableAssets = showAllGallery || !matchingAssets.length ? imageAssets.slice(0, 36) : matchingAssets.slice(0, 36);

  if (!open || !workflow) return null;

  async function saveFields() {
    if (busy || !workflow) return;
    setBusy(true);
    try {
      await onPatchPrefs(
        {
          items: [
            {
              workflow_key: workflow.workflow_key,
              display_title: displayTitle.trim() || null,
              short_note: shortNote.trim() || null,
              llm_prompt_notes: llmPromptNotes.trim() || null,
              family: familyValue || null,
              favorite,
              hidden,
            },
          ],
        },
        '已保存工作流整理信息',
      );
      onClose();
    } finally {
      setBusy(false);
    }
  }

  async function updateCover(patch: { cover_asset_id?: string | null; cover_disabled?: boolean }, msg: string) {
    if (busy || !workflow) return;
    setBusy(true);
    try {
      setBrokenCover(false);
      await onPatchPrefs(
        {
          items: [{ workflow_key: workflow.workflow_key, ...patch }],
        },
        msg,
      );
    } finally {
      setBusy(false);
    }
  }

  const coverLabel =
    cover.source === 'manual'
      ? '手动指定封面（已锁定）'
      : cover.source === 'auto'
        ? '自动封面（优先取收藏/最新出图）'
        : cover.source === 'disabled'
          ? '已清除封面（纯色标）'
          : '暂无出图（纯色标）';

  return (
    <div className={styles.dialogBackdrop} role="presentation" onClick={onClose}>
      <section
        className={orgStyles.subDialog}
        role="dialog"
        aria-modal="true"
        aria-label="编辑工作流信息"
        onClick={(e) => e.stopPropagation()}
      >
        <div className={styles.cardHead}>
          <h2>编辑工作流信息</h2>
          <button className={styles.iconGhost} type="button" aria-label="关闭" onClick={onClose}>
            <X size={18} strokeWidth={1.6} aria-hidden />
          </button>
        </div>

        <p className="muted small" style={{ margin: 0 }}>
          <code>{workflow.workflow_key}</code>（修改只影响展示与分类，不改动工作流 JSON 或 API）
        </p>

        <div className={orgStyles.formStack}>
          <div className="field">
            <label htmlFor="wf-meta-title">自定义展示标题</label>
            <input
              id="wf-meta-title"
              value={displayTitle}
              maxLength={120}
              placeholder={originalTitle}
              onChange={(e) => setDisplayTitle(e.target.value)}
            />
            <span className={styles.hint}>留空则使用默认标题「{originalTitle}」。</span>
          </div>

          <div className="field">
            <label htmlFor="wf-meta-note">一句话备注（显示在卡片上）</label>
            <input
              id="wf-meta-note"
              value={shortNote}
              maxLength={240}
              placeholder="例如：日系柔和光影插画 · 适合角色半身立绘"
              onChange={(e) => setShortNote(e.target.value)}
            />
          </div>

          <div className="field">
            <label htmlFor="wf-meta-llm-notes">LLM 提示词备注（可选，自动注入 AI 助手上下文）</label>
            <textarea
              id="wf-meta-llm-notes"
              rows={3}
              value={llmPromptNotes}
              maxLength={2000}
              placeholder="例如：本工作流默认开启某画风 LoRA，提示词尽量避免写 XXX，多描述光影与材质…"
              onChange={(e) => setLlmPromptNotes(e.target.value)}
            />
            <span className={styles.hint}>最多 2000 字符，会自动注入 {'{{workflow_context}}'} 与 {'{{workflow_notes}}'}。</span>
          </div>

          <div className="field">
            <label htmlFor="wf-meta-family">主底模家族</label>
            <select
              id="wf-meta-family"
              value={familyValue}
              onChange={(e) => setFamilyValue(e.target.value)}
            >
              <option value="">
                自动识别（当前：{inferredFamily || '未分类'}）
              </option>
              {prefs.families.map((fam) => (
                <option key={fam} value={fam}>
                  {fam}
                </option>
              ))}
            </select>
          </div>

          <div className={orgStyles.toolbar}>
            <button
              type="button"
              className={orgStyles.toggleChip}
              data-active={favorite}
              onClick={() => setFavorite((v) => !v)}
            >
              <Star size={14} fill={favorite ? 'currentColor' : 'none'} aria-hidden />
              {favorite ? '已收藏置顶' : '收藏置顶'}
            </button>
            <button
              type="button"
              className={orgStyles.toggleChip}
              data-active={hidden}
              onClick={() => setHidden((v) => !v)}
            >
              {hidden ? <EyeOff size={14} aria-hidden /> : <Eye size={14} aria-hidden />}
              {hidden ? '已从创作页隐藏（API 照常可用）' : '在创作页显示'}
            </button>
          </div>

          {/* 封面设置 */}
          <div className="field">
            <label>工作流封面</label>
            <div className={orgStyles.coverPreviewRow}>
              <div className={orgStyles.coverBox}>
                {cover.url && !brokenCover ? (
                  <img src={cover.url} alt="" onError={() => setBrokenCover(true)} />
                ) : (
                  <span
                    className={orgStyles.coverFallback}
                    data-tone={familyBadgeTone(familyValue || resolvedFam)}
                  >
                    {familyBadgeInitial(familyValue || resolvedFam, displayTitle || originalTitle)}
                  </span>
                )}
              </div>
              <div style={{ display: 'grid', gap: 6, flex: 1, minWidth: 0 }}>
                <span className="small">{coverLabel}</span>
                <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
                  {cover.source !== 'disabled' && (cover.source === 'manual' || cover.source === 'auto') && (
                    <button
                      type="button"
                      className="button secondary small"
                      disabled={busy}
                      onClick={() =>
                        void updateCover(
                          { cover_asset_id: null, cover_disabled: true },
                          '已清除封面，改用底模纯色标',
                        )
                      }
                    >
                      <ImageOff size={13} aria-hidden />
                      清除封面
                    </button>
                  )}
                  {(item?.cover_disabled || item?.cover_asset_id) && (
                    <button
                      type="button"
                      className="button secondary small"
                      disabled={busy}
                      onClick={() =>
                        void updateCover(
                          { cover_asset_id: null, cover_disabled: false },
                          '已恢复自动封面（优先取收藏/最新出图）',
                        )
                      }
                    >
                      <RotateCcw size={13} aria-hidden />
                      恢复自动封面
                    </button>
                  )}
                </div>
              </div>
            </div>

            {pickableAssets.length > 0 && (
              <div style={{ display: 'grid', gap: 6, marginTop: 6 }}>
                <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 8 }}>
                  <span className="muted small">
                    {showAllGallery || !matchingAssets.length
                      ? '从当前项目画廊任选一张作为封面'
                      : `该工作流的历史出图（${matchingAssets.length} 张）`}
                  </span>
                  {matchingAssets.length > 0 && imageAssets.length > matchingAssets.length && (
                    <button
                      type="button"
                      className={styles.linkButton}
                      onClick={() => setShowAllGallery((v) => !v)}
                    >
                      {showAllGallery ? '只看本工作流出图' : '从全部画廊选'}
                    </button>
                  )}
                </div>
                <div className={orgStyles.coverPickerGrid}>
                  {pickableAssets.map((asset) => {
                    const active = item?.cover_asset_id === asset.id && !item?.cover_disabled;
                    return (
                      <button
                        key={asset.id}
                        type="button"
                        className={orgStyles.coverPickThumb}
                        data-active={active}
                        title={asset.filename || asset.id}
                        disabled={busy}
                        onClick={() =>
                          void updateCover(
                            { cover_asset_id: asset.id, cover_disabled: false },
                            '已更新工作流封面图',
                          )
                        }
                      >
                        <img src={assetUrl(asset, true)} alt="" loading="lazy" decoding="async" />
                      </button>
                    );
                  })}
                </div>
              </div>
            )}
          </div>

          {originalDesc && (
            <details className="foldable">
              <summary className="small muted">查看原始技术说明</summary>
              <p className={orgStyles.detailDesc} style={{ padding: '8px 12px' }}>
                {originalDesc}
              </p>
            </details>
          )}

          <div style={{ display: 'flex', justifyContent: 'flex-end', gap: 8, paddingTop: 4 }}>
            <button type="button" className="button secondary small" onClick={onClose}>
              取消
            </button>
            <button
              type="button"
              className="button small"
              disabled={busy}
              onClick={() => void saveFields()}
            >
              {busy ? '保存中…' : '保存'}
            </button>
          </div>
        </div>
      </section>
    </div>
  );
}
