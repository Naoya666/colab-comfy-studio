import { useEffect, useRef, useState } from 'react';
import {
  AlertTriangle,
  Archive,
  ArchiveRestore,
  Download,
  ExternalLink,
  Eye,
  EyeOff,
  FileSearch,
  KeyRound,
  Link2,
  Loader2,
  Lock,
  Network,
  Pencil,
  Puzzle,
  SlidersHorizontal,
  Sparkles,
  Star,
  Trash2,
  X,
  ZoomIn,
} from 'lucide-react';
import { describeEncryptionBadge } from '../lib/drive-encryption-api';
import { isCoveredByOtherModal } from '../lib/clipboard-paste';
import { useBodyScrollLock } from '../lib/modal-scroll-lock';
import { formatRelativePreparedAt } from '../lib/native-model-prep';
import type { WorkspaceWorkflowItem } from '../lib/native-workspace';
import { formatWorkspaceBytes } from '../lib/native-workspace';
import {
  nativeCoverInitial,
  nativeCoverTone,
  nativeWorkflowCoverUrl,
  nativeWorkflowTitle,
} from '../lib/native-workflows-api';
import { NativeWorkflowApiBindPanel } from './NativeWorkflowApiBindPanel';
import { NativeWorkflowMetadataForm } from './NativeWorkflowModals';
import { WorkflowCoverLightbox } from './WorkflowCoverLightbox';
import orgStyles from './WorkflowOrganizer.module.css';
import styles from '../gpu.module.css';

export type WorkflowDetailDrawerTab = 'overview' | 'api' | 'edit';

function formatModifiedAt(ts?: number | null): string {
  if (typeof ts !== 'number' || !Number.isFinite(ts) || ts <= 0) return '';
  const d = new Date(ts * 1000);
  if (Number.isNaN(d.getTime())) return '';
  const yyyy = d.getFullYear();
  const mm = String(d.getMonth() + 1).padStart(2, '0');
  const dd = String(d.getDate()).padStart(2, '0');
  return `${yyyy}-${mm}-${dd}`;
}

export interface NativeWorkflowDetailDrawerProps {
  workflow: WorkspaceWorkflowItem;
  initialTab?: WorkflowDetailDrawerTab;
  categories: string[];
  standaloneWarmups: WorkspaceWorkflowItem[];
  adminRole: boolean;
  onlineAvailable: boolean;
  offlineWritable: boolean;
  lockReason?: string | null;
  isBusy: boolean;
  isInspecting: boolean;
  isExporting: boolean;
  isExportingTavern: boolean;
  onClose: () => void;
  onToggleFavorite: (wf: WorkspaceWorkflowItem) => void;
  onToggleHidden: (wf: WorkspaceWorkflowItem) => void;
  onOpenInCreate?: (ref: { source: 'comfy' | 'warmup'; path: string }) => void;
  onOpenNative: () => void;
  onPreviewGraph: (wf: WorkspaceWorkflowItem) => void;
  onInspectModels: (wf: WorkspaceWorkflowItem) => void;
  onExportJson: (wf: WorkspaceWorkflowItem) => void;
  onExportTavern: (wf: WorkspaceWorkflowItem) => void;
  onArchive: (wf: WorkspaceWorkflowItem) => void;
  onRestore: (wf: WorkspaceWorkflowItem) => void;
  onRequestTrash: (wf: WorkspaceWorkflowItem) => void;
  onApiChanged: (message: string) => void;
  onMetadataSaved: (message: string) => void;
}

export function NativeWorkflowDetailDrawer({
  workflow,
  initialTab = 'overview',
  categories,
  standaloneWarmups,
  adminRole,
  onlineAvailable,
  offlineWritable,
  lockReason,
  isBusy,
  isInspecting,
  isExporting,
  isExportingTavern,
  onClose,
  onToggleFavorite,
  onToggleHidden,
  onOpenInCreate,
  onOpenNative,
  onPreviewGraph,
  onInspectModels,
  onExportJson,
  onExportTavern,
  onArchive,
  onRestore,
  onRequestTrash,
  onApiChanged,
  onMetadataSaved,
}: NativeWorkflowDetailDrawerProps) {
  useBodyScrollLock(true);

  const canBindApi = workflow.source === 'comfy' && adminRole;
  const resolvedInitialTab: WorkflowDetailDrawerTab =
    initialTab === 'api' && !canBindApi ? 'overview' : initialTab;
  const [activeTab, setActiveTab] = useState<WorkflowDetailDrawerTab>(resolvedInitialTab);
  const [coverBroken, setCoverBroken] = useState(false);
  const [coverPreviewOpen, setCoverPreviewOpen] = useState(false);
  const drawerRef = useRef<HTMLElement | null>(null);

  useEffect(() => {
    setActiveTab(initialTab === 'api' && !canBindApi ? 'overview' : initialTab);
  }, [workflow.id, initialTab, canBindApi]);

  useEffect(() => {
    setCoverBroken(false);
  }, [workflow.cover_asset_id]);

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key !== 'Escape') return;
      if (drawerRef.current && isCoveredByOtherModal(drawerRef.current)) return;
      onClose();
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [onClose]);

  const title = nativeWorkflowTitle(workflow);
  const coverUrl = workflow.cover_asset_id && !coverBroken
    ? nativeWorkflowCoverUrl(workflow.cover_asset_id, true)
    : null;
  const tone = nativeCoverTone(workflow.category, workflow.path);
  const initial = nativeCoverInitial(title, workflow.category);
  const canDriveMutate = adminRole && offlineWritable && workflow.source !== 'studio_db' && !workflow.readonly;
  const lockHint = !adminRole
    ? '仅管理员可执行文件归档与回收操作'
    : (lockReason || '原生实例运行中，文件归档/删除已锁定以防并发冲突');
  const needsApiAttention = canBindApi && (
    !workflow.bound_api_exists
    || Boolean(workflow.bound_api_stale)
    || Boolean(workflow.canvas_captured_api_available)
  );

  return (
    <div className={orgStyles.detailDrawerBackdrop} role="presentation" onClick={onClose}>
      <aside
        ref={drawerRef}
        className={orgStyles.detailDrawer}
        role="dialog"
        aria-modal="true"
        aria-label={`管理工作流：${title}`}
        onClick={(e) => e.stopPropagation()}
      >
        {/* Header */}
        <header className={orgStyles.detailDrawerHead}>
          {coverUrl && workflow.cover_asset_id ? (
            <button
              type="button"
              className={`${orgStyles.coverBox} ${orgStyles.coverZoomBtn}`}
              title="点击放大查看封面"
              aria-label={`放大查看「${title}」封面`}
              onClick={() => setCoverPreviewOpen(true)}
            >
              <img src={coverUrl} alt="" onError={() => setCoverBroken(true)} />
              <span className={orgStyles.coverZoomHint} aria-hidden>
                <ZoomIn size={11} />
              </span>
            </button>
          ) : (
            <div className={orgStyles.coverBox}>
              <div className={orgStyles.coverFallback} data-tone={tone}>{initial}</div>
            </div>
          )}
          <div className={orgStyles.detailDrawerHeadInfo}>
            <h2 title={title}>{title}</h2>
            <span className={orgStyles.wfKeyLine} title={workflow.path}>{workflow.path}</span>
            <div className={orgStyles.wfMetaLine}>
              {workflow.category && (
                <span className={orgStyles.miniBadge} data-tone="active">{workflow.category}</span>
              )}
              {workflow.source === 'warmup' ? (
                <span className={orgStyles.miniBadge} data-tone="active">纯 API</span>
              ) : workflow.bound_api_exists ? (
                <span className={orgStyles.miniBadge} data-tone="active">
                  <Link2 size={10} aria-hidden />API 已就绪
                </span>
              ) : workflow.source === 'comfy' ? (
                <span className={orgStyles.miniBadge}>仅画布</span>
              ) : null}
              {workflow.bound_api_stale && (
                <span
                  className={orgStyles.miniBadge}
                  style={{ borderColor: 'var(--warn, #d97706)', color: 'var(--warn, #d97706)' }}
                >
                  <AlertTriangle size={10} aria-hidden />API 可能过期
                </span>
              )}
              {workflow.canvas_captured_api_available && (
                <span
                  className={orgStyles.miniBadge}
                  style={{ borderColor: 'var(--accent, #2563eb)', color: 'var(--accent, #2563eb)' }}
                >
                  <Sparkles size={10} aria-hidden />有画布新运行
                </span>
              )}
              {workflow.source === 'archived' && (
                <span className={orgStyles.miniBadge} data-tone="hidden">已归档</span>
              )}
              {workflow.hidden && (
                <span className={orgStyles.miniBadge} data-tone="hidden">已隐藏</span>
              )}
              {(() => {
                const encBadge = describeEncryptionBadge(workflow);
                if (!encBadge) return null;
                return (
                  <span
                    className={orgStyles.miniBadge}
                    data-tone={encBadge.tone}
                    title={encBadge.title}
                  >
                    {encBadge.kind === 'missing_key' ? (
                      <KeyRound size={10} aria-hidden />
                    ) : encBadge.kind === 'encrypted' ? (
                      <Lock size={10} aria-hidden />
                    ) : (
                      <AlertTriangle size={10} aria-hidden />
                    )}
                    {encBadge.label}
                  </span>
                );
              })()}
            </div>
          </div>
          <div style={{ display: 'flex', alignItems: 'center', gap: 4, flexShrink: 0 }}>
            <button
              type="button"
              className={orgStyles.iconBtn}
              data-on={Boolean(workflow.favorite)}
              title={workflow.favorite ? '取消收藏' : '收藏'}
              aria-label={workflow.favorite ? '取消收藏' : '收藏'}
              disabled={isBusy}
              onClick={() => onToggleFavorite(workflow)}
            >
              <Star size={16} fill={workflow.favorite ? 'currentColor' : 'none'} aria-hidden />
            </button>
            <button type="button" className="iconButton" aria-label="关闭" onClick={onClose}>
              <X size={16} aria-hidden />
            </button>
          </div>
        </header>

        {/* Tab bar */}
        <nav className={orgStyles.detailDrawerTabs} role="tablist" aria-label="工作流管理标签页">
          <button
            type="button"
            role="tab"
            aria-selected={activeTab === 'overview'}
            data-active={activeTab === 'overview'}
            className={orgStyles.detailDrawerTab}
            onClick={() => setActiveTab('overview')}
          >
            <SlidersHorizontal size={13} aria-hidden />
            概览与操作
          </button>
          {canBindApi && (
            <button
              type="button"
              role="tab"
              aria-selected={activeTab === 'api'}
              data-active={activeTab === 'api'}
              className={orgStyles.detailDrawerTab}
              onClick={() => setActiveTab('api')}
            >
              <Link2 size={13} aria-hidden />
              API 绑定
              {needsApiAttention && <span className={orgStyles.detailDrawerTabDot} aria-hidden />}
            </button>
          )}
          <button
            type="button"
            role="tab"
            aria-selected={activeTab === 'edit'}
            data-active={activeTab === 'edit'}
            className={orgStyles.detailDrawerTab}
            onClick={() => setActiveTab('edit')}
          >
            <Pencil size={13} aria-hidden />
            信息与封面
          </button>
        </nav>

        {/* Body */}
        <div className={orgStyles.detailDrawerBody}>
          {activeTab === 'overview' && (
            <>
              {/* Primary CTA section */}
              <div className={orgStyles.drawerSection}>
                <p className={orgStyles.drawerSectionTitle}>快速入口</p>
                <div className="actions" style={{ gap: 8, flexWrap: 'wrap' }}>
                  {onOpenInCreate && (workflow.source === 'warmup' || workflow.source === 'comfy') && (
                    <button
                      type="button"
                      className={workflow.source === 'warmup' || workflow.bound_api_exists ? 'button small' : 'button secondary small'}
                      onClick={() => {
                        onClose();
                        onOpenInCreate({ source: workflow.source as 'comfy' | 'warmup', path: workflow.path });
                      }}
                    >
                      <Sparkles size={13} aria-hidden />在创作页打开
                    </button>
                  )}
                  {canBindApi && (
                    <button
                      type="button"
                      className={needsApiAttention ? 'button small' : 'button secondary small'}
                      onClick={() => setActiveTab('api')}
                    >
                      <Link2 size={13} aria-hidden />
                      {workflow.bound_api_exists
                        ? (workflow.canvas_captured_api_available ? '同步新 API' : '管理 API 绑定')
                        : '绑定 API 工作流'}
                    </button>
                  )}
                  <button
                    type="button"
                    className="button secondary small"
                    onClick={() => {
                      onClose();
                      onOpenNative();
                    }}
                  >
                    <ExternalLink size={13} aria-hidden />打开原生 ComfyUI
                  </button>
                </div>
              </div>

              {/* Metadata & dependencies */}
              <div className={orgStyles.drawerSection}>
                <p className={orgStyles.drawerSectionTitle}>工作流信息</p>
                {workflow.description ? (
                  <p className={orgStyles.detailDesc}>{workflow.description}</p>
                ) : (
                  <p className="muted small" style={{ margin: 0 }}>
                    暂无简介；可切换到「信息与封面」补充说明或 AI 提示词笔记。
                  </p>
                )}

                {workflow.llm_prompt_notes && (
                  <div style={{ paddingTop: 4 }}>
                    <strong style={{ fontSize: '0.74rem', color: 'var(--text-2)' }}>AI 提示词写作笔记：</strong>
                    <p className={orgStyles.detailDesc} style={{ marginTop: 2 }}>{workflow.llm_prompt_notes}</p>
                  </div>
                )}

                <div className={orgStyles.wfMetaLine} style={{ paddingTop: 2 }}>
                  <span className={orgStyles.miniBadge}>{workflow.node_count} 节点</span>
                  {workflow.size_bytes > 0 && (
                    <span className={orgStyles.miniBadge}>{formatWorkspaceBytes(workflow.size_bytes)}</span>
                  )}
                  {workflow.modified_at ? (
                    <span className={orgStyles.miniBadge}>修改于 {formatModifiedAt(workflow.modified_at)}</span>
                  ) : null}
                  {workflow.last_prepared_at ? (
                    <span className={orgStyles.miniBadge}>预热于 {formatRelativePreparedAt(workflow.last_prepared_at)}</span>
                  ) : null}
                </div>

                {workflow.bound_api_path && (
                  <span className="muted small">
                    绑定 API：<code>warmup/{workflow.bound_api_path}</code>
                  </span>
                )}

                {workflow.parse_error && (
                  <p className="status error" style={{ margin: 0 }}>
                    解析异常：{workflow.parse_error}
                  </p>
                )}

                {workflow.plugins.length > 0 && (
                  <div className={orgStyles.wfMetaLine}>
                    <span className="muted small" style={{ display: 'inline-flex', alignItems: 'center', gap: 3 }}>
                      <Puzzle size={11} aria-hidden />依赖插件：
                    </span>
                    {workflow.plugins.map((plugin) => (
                      <span key={plugin} className={orgStyles.miniBadge}>{plugin}</span>
                    ))}
                  </div>
                )}

                {workflow.unresolved_nodes.length > 0 && (
                  <div className={orgStyles.wfMetaLine}>
                    <span className="muted small" style={{ color: 'var(--warn, #d97706)' }}>未识别节点：</span>
                    {workflow.unresolved_nodes.slice(0, 10).map((u) => (
                      <span key={u.type} className={orgStyles.miniBadge}>{u.type}</span>
                    ))}
                    {workflow.unresolved_nodes.length > 10 && (
                      <span className="muted small">等 {workflow.unresolved_nodes.length} 个</span>
                    )}
                  </div>
                )}
              </div>

              {/* Tools & Export */}
              <div className={orgStyles.drawerSection}>
                <p className={orgStyles.drawerSectionTitle}>检查与导出</p>
                <div className={orgStyles.drawerActionGrid}>
                  <button
                    type="button"
                    className="button secondary small"
                    onClick={() => onPreviewGraph(workflow)}
                  >
                    <Network size={13} aria-hidden />查看节点图
                  </button>
                  <button
                    type="button"
                    className="button secondary small"
                    disabled={isInspecting}
                    onClick={() => onInspectModels(workflow)}
                  >
                    {isInspecting
                      ? <><Loader2 size={13} className={styles.spin} aria-hidden />读取中…</>
                      : <><FileSearch size={13} aria-hidden />检测缺失模型</>}
                  </button>
                  {(workflow.source === 'warmup' || workflow.bound_api_exists) && (
                    <button
                      type="button"
                      className="button secondary small"
                      disabled={isExportingTavern}
                      onClick={() => onExportTavern(workflow)}
                    >
                      {isExportingTavern
                        ? <><Loader2 size={13} className={styles.spin} aria-hidden />生成中…</>
                        : <><Download size={13} aria-hidden />导出酒馆模板</>}
                    </button>
                  )}
                  <button
                    type="button"
                    className="button secondary small"
                    disabled={isExporting}
                    onClick={() => onExportJson(workflow)}
                  >
                    {isExporting
                      ? <><Loader2 size={13} className={styles.spin} aria-hidden />导出中…</>
                      : <><Download size={13} aria-hidden />导出 JSON</>}
                  </button>
                </div>
              </div>

              {/* Lifecycle / Management */}
              <div className={orgStyles.drawerSection}>
                <p className={orgStyles.drawerSectionTitle}>目录与状态管理</p>
                <div className="actions" style={{ gap: 8, flexWrap: 'wrap' }}>
                  {workflow.source !== 'archived' && (
                    <button
                      type="button"
                      className="button secondary small"
                      disabled={isBusy}
                      onClick={() => onToggleHidden(workflow)}
                    >
                      {workflow.hidden ? <Eye size={13} aria-hidden /> : <EyeOff size={13} aria-hidden />}
                      {workflow.hidden ? '恢复显示' : '隐藏此工作流'}
                    </button>
                  )}
                  {workflow.source === 'comfy' && (
                    <button
                      type="button"
                      className="button secondary small"
                      disabled={!canDriveMutate || isBusy}
                      title={canDriveMutate ? '移入归档目录（保留文件，开机不自动加载）' : lockHint}
                      onClick={() => onArchive(workflow)}
                    >
                      <Archive size={13} aria-hidden />归档
                    </button>
                  )}
                  {workflow.source === 'archived' && (
                    <button
                      type="button"
                      className="button secondary small"
                      disabled={!canDriveMutate || isBusy}
                      title={canDriveMutate ? '恢复至 ComfyUI 活跃画布目录' : lockHint}
                      onClick={() => onRestore(workflow)}
                    >
                      <ArchiveRestore size={13} aria-hidden />恢复至活跃
                    </button>
                  )}
                  {(workflow.source === 'comfy' || workflow.source === 'archived' || workflow.source === 'warmup') && (
                    <button
                      type="button"
                      className="button danger small"
                      disabled={!canDriveMutate || isBusy}
                      title={canDriveMutate ? '移入 Google Drive 回收站' : lockHint}
                      onClick={() => onRequestTrash(workflow)}
                    >
                      <Trash2 size={13} aria-hidden />移至回收站
                    </button>
                  )}
                </div>
              </div>
            </>
          )}

          {activeTab === 'api' && canBindApi && (
            <NativeWorkflowApiBindPanel
              workflow={workflow}
              standaloneWarmups={standaloneWarmups}
              onlineAvailable={onlineAvailable}
              offlineWritable={offlineWritable}
              lockReason={lockReason}
              onChanged={onApiChanged}
            />
          )}

          {activeTab === 'edit' && (
            <NativeWorkflowMetadataForm
              key={workflow.id}
              workflow={workflow}
              categories={categories}
              onSaved={onMetadataSaved}
            />
          )}
        </div>
      </aside>
      <WorkflowCoverLightbox
        coverAssetId={coverPreviewOpen ? workflow.cover_asset_id : null}
        title={title}
        onClose={() => setCoverPreviewOpen(false)}
      />
    </div>
  );
}
