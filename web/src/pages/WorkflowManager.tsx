import { ModelDependencies } from '../components/ModelDependencies';
import { WorkflowImportWorkspace, type WorkflowImportResult } from '../components/WorkflowImportWorkspace';
import { ImageDraftConfiguration } from '../components/ImageDraftConfiguration';
import { Fragment, Suspense, lazy, useCallback, useMemo, useState } from 'react';
import {
  CheckSquare,
  ChevronDown,
  Download,
  Eye,
  EyeOff,
  FolderCog,
  Pencil,
  Search,
  Star,
  Trash2,
  Upload,
  X,
} from 'lucide-react';
import type {
  CreationWorkflowPrefs,
  CreationWorkflowPrefsPatch,
  GalleryAsset,
  GpuWorkflow,
  WorkflowExportResponse,
} from '../lib/gpu-api';
import type { TransferFocusTarget } from '../lib/domain-transfer';
import { Pager } from '../components/ui';
import { WorkflowActivationPanel } from '../components/WorkflowActivation';
import { WorkflowFamilyManagerModal } from '../components/WorkflowFamilyManagerModal';
import { WorkflowMetadataEditor } from '../components/WorkflowMetadataEditor';
import type { WorkflowGraphPreviewData } from '../components/WorkflowGraphPreview';
const WorkflowGraphPreview = lazy(() => import('../components/WorkflowGraphPreview').then((m) => ({ default: m.WorkflowGraphPreview })));
import { ConfirmDialog } from '../components/Feedback';
import { readActivationWatch, writeActivationWatch, type ActivationWatch } from '../lib/activation-resume';
import { shortHash, type PendingWorkflowDependencyInspect } from '../lib/model-library';
import {
  ALL_FAMILY_FILTER,
  EMPTY_CREATION_WORKFLOW_PREFS,
  FAVORITE_FAMILY_FILTER,
  UNCATEGORIZED_FAMILY,
  buildWorkflowSearchText,
  familyBadgeInitial,
  familyBadgeTone,
  getPrefItem,
  resolveWorkflowCover,
  resolveWorkflowDisplayTitle,
  resolveWorkflowFamily,
  resolveWorkflowSummaryLine,
} from '../lib/creation-workflow-prefs';
import { workflowTitle } from '../lib/workflow-copy';
import styles from '../gpu.module.css';
import orgStyles from '../components/WorkflowOrganizer.module.css';
import { workflowState } from '../lib/ui-helpers';

const GROUPS_PER_PAGE = 30;
const VERSIONS_SHOWN = 4;

type StatusFilter = 'all' | 'active' | 'draft' | 'inactive' | 'hidden';

const cmp = (a: GpuWorkflow, b: GpuWorkflow) =>
  String(b.workflow_version).localeCompare(String(a.workflow_version), undefined, { numeric: true });

async function fetchWorkflowGraphPreview(workflow: Pick<GpuWorkflow, 'workflow_key' | 'workflow_version' | 'state'>): Promise<WorkflowGraphPreviewData> {
  const query = new URLSearchParams({ version: String(workflow.workflow_version) });
  if (workflow.state !== 'published') query.set('draft', 'true');
  const response = await fetch(`/api/gpu/workflows/${encodeURIComponent(workflow.workflow_key)}/preview?${query}`, { credentials: 'include' });
  const body = await response.json().catch(() => ({}));
  if (!response.ok) {
    const error = body && typeof body === 'object' && 'error' in body ? (body as { error?: { message?: string } }).error : undefined;
    throw new Error(error?.message || `预览请求失败（${response.status}）`);
  }
  return (body && typeof body === 'object' && 'data' in body ? body.data : body) as WorkflowGraphPreviewData;
}

export function WorkflowsPanel({
  workflows, workflowPrefs = EMPTY_CREATION_WORKFLOW_PREFS, gallery = [], onPatchWorkflowPrefs,
  projectId = '', projectTitle = '', onImport, onExport, onValidate, onPublish, onRollback, onDeactivate, onDelete, deleting = false, onActivated, onOpenJob, onUseProject, onOpenModelLibrary, onFocusTransfer,
}: {
  workflows: GpuWorkflow[];
  workflowPrefs?: CreationWorkflowPrefs;
  gallery?: GalleryAsset[];
  onPatchWorkflowPrefs?: (patch: CreationWorkflowPrefsPatch, successMsg?: string) => Promise<void>;
  projectId?: string;
  projectTitle?: string;
  onImport: (bundle: string) => Promise<boolean | WorkflowImportResult> | void;
  onExport?: (workflow: GpuWorkflow) => Promise<WorkflowExportResponse | null | void>;
  onValidate: (workflow: GpuWorkflow) => void;
  onPublish: (workflow: GpuWorkflow) => void;
  onRollback: (workflow: GpuWorkflow) => void;
  onDeactivate?: (workflow: GpuWorkflow) => void;
  onDelete?: (workflow: GpuWorkflow) => void;
  deleting?: boolean;
  onActivated: () => void;
  onOpenJob?: (jobId: string, projectId?: string) => void;
  onUseProject?: (projectId: string) => void;
  onOpenModelLibrary?: (handoff?: PendingWorkflowDependencyInspect) => void;
  onFocusTransfer?: (target: TransferFocusTarget) => void;
}) {
  const [importOpen, setImportOpen] = useState(false);
  const [query, setQuery] = useState('');
  const [statusFilter, setStatusFilter] = useState<StatusFilter>('all');
  const [familyFilter, setFamilyFilter] = useState<string>(ALL_FAMILY_FILTER);
  const [page, setPage] = useState(0);
  const [activating, setActivating] = useState<string | null>(null);
  const [exportingId, setExportingId] = useState<string | null>(null);
  const [exportReport, setExportReport] = useState<WorkflowExportResponse | null>(null);
  const [previewing, setPreviewing] = useState<GpuWorkflow | null>(null);
  const [deletingTarget, setDeletingTarget] = useState<GpuWorkflow | null>(null);
  const [openKeys, setOpenKeys] = useState<Set<string>>(new Set());
  const [showAll, setShowAll] = useState<Set<string>>(new Set());
  const [watch, setWatch] = useState<Record<string, ActivationWatch>>(() => readActivationWatch());
  const [familyMgrOpen, setFamilyMgrOpen] = useState(false);
  const [editingWf, setEditingWf] = useState<GpuWorkflow | null>(null);
  const [batchMode, setBatchMode] = useState(false);
  const [selectedKeys, setSelectedKeys] = useState<Set<string>>(new Set());
  const [batchFamily, setBatchFamily] = useState('');
  const [batchBusy, setBatchBusy] = useState(false);
  const [brokenCovers, setBrokenCovers] = useState<Set<string>>(() => new Set());

  async function handleExport(wf: GpuWorkflow) {
    if (!onExport || exportingId) return;
    setExportingId(wf.id);
    try {
      const res = await onExport(wf);
      if (res && (res.summary.warnings.length > 0 || res.summary.rebind_models.length > 0)) {
        setExportReport(res);
      } else if (res) {
        setExportReport(null);
      }
    } finally {
      setExportingId(null);
    }
  }
  const rememberWatch = useCallback((workflowId: string, next: ActivationWatch | null) => {
    setWatch((current) => {
      const copy = { ...current };
      if (!next) delete copy[workflowId];
      else copy[workflowId] = next;
      writeActivationWatch(copy);
      return copy;
    });
  }, []);

  // 同一个 workflow_key（同一个模型流程）的所有版本收成一组，最新版本排最前
  const groups = useMemo(() => {
    const map = new Map<string, { key: string; modelId: string; items: GpuWorkflow[] }>();
    workflows.forEach((wf) => {
      const g = map.get(wf.workflow_key) || { key: wf.workflow_key, modelId: wf.model_id, items: [] };
      g.items.push(wf);
      map.set(wf.workflow_key, g);
    });
    const list = [...map.values()];
    list.forEach((g) => g.items.sort(cmp));
    return list.map((g) => {
      const current = g.items.find((i) => i.active);
      const sample = current || g.items[0];
      const pref = getPrefItem(workflowPrefs, g.key);
      const { family } = resolveWorkflowFamily(sample, workflowPrefs);
      const title = resolveWorkflowDisplayTitle(sample, workflowPrefs);
      const summary = resolveWorkflowSummaryLine(sample, workflowPrefs);
      const hasDraft = g.items.some((i) => i.state !== 'published');
      const hasPublished = g.items.some((i) => i.state === 'published');
      return {
        ...g,
        current,
        sample,
        family,
        title,
        summary,
        favorite: Boolean(pref?.favorite),
        hidden: Boolean(pref?.hidden),
        hasDraft,
        hasPublished,
        searchText: g.items.map((item) => buildWorkflowSearchText(item, workflowPrefs, family)).join(' '),
      };
    }).sort((a, b) => {
      if (a.favorite !== b.favorite) return a.favorite ? -1 : 1;
      return a.title.localeCompare(b.title, 'zh-CN');
    });
  }, [workflows, workflowPrefs]);

  const statusCounts = useMemo(() => {
    let active = 0;
    let draft = 0;
    let inactive = 0;
    let hidden = 0;
    let favorites = 0;
    const byFamily = new Map<string, number>();
    let uncategorized = 0;
    for (const g of groups) {
      if (g.current) active += 1;
      if (g.hasDraft) draft += 1;
      if (!g.current && g.hasPublished) inactive += 1;
      if (g.hidden) hidden += 1;
      if (g.favorite) favorites += 1;
      if (g.family) byFamily.set(g.family, (byFamily.get(g.family) || 0) + 1);
      else uncategorized += 1;
    }
    return { total: groups.length, active, draft, inactive, hidden, favorites, byFamily, uncategorized };
  }, [groups]);

  const q = query.trim().toLowerCase();
  const visible = useMemo(() => {
    return groups.filter((g) => {
      if (statusFilter === 'active' && !g.current) return false;
      if (statusFilter === 'draft' && !g.hasDraft) return false;
      if (statusFilter === 'inactive' && (g.current || !g.hasPublished)) return false;
      if (statusFilter === 'hidden' && !g.hidden) return false;

      if (familyFilter === FAVORITE_FAMILY_FILTER && !g.favorite) return false;
      else if (familyFilter === UNCATEGORIZED_FAMILY && g.family) return false;
      else if (
        familyFilter !== ALL_FAMILY_FILTER &&
        familyFilter !== FAVORITE_FAMILY_FILTER &&
        familyFilter !== UNCATEGORIZED_FAMILY &&
        g.family !== familyFilter
      ) {
        return false;
      }

      if (q) {
        const tokens = q.split(/\s+/).filter(Boolean);
        if (!tokens.every((tok) => g.searchText.includes(tok))) return false;
      }
      return true;
    });
  }, [groups, statusFilter, familyFilter, q]);

  const pages = Math.max(1, Math.ceil(visible.length / GROUPS_PER_PAGE));
  const safePage = Math.min(page, pages - 1);
  const slice = visible.slice(safePage * GROUPS_PER_PAGE, (safePage + 1) * GROUPS_PER_PAGE);

  const toggle = (set: Set<string>, setter: (s: Set<string>) => void, key: string) => {
    const next = new Set(set);
    if (next.has(key)) next.delete(key); else next.add(key);
    setter(next);
  };

  async function runBatchPatch(
    makePatch: (workflowKey: string) => { workflow_key: string; family?: string | null; hidden?: boolean; favorite?: boolean },
    msg: string,
  ) {
    if (!onPatchWorkflowPrefs || !selectedKeys.size || batchBusy) return;
    setBatchBusy(true);
    try {
      await onPatchWorkflowPrefs(
        { items: [...selectedKeys].map(makePatch) },
        msg,
      );
      setSelectedKeys(new Set());
    } finally {
      setBatchBusy(false);
    }
  }

  return (
    <div className={styles.stack}>
      <div className={styles.pageTitle}>
        <h2>工作流管理</h2>
        <div className={styles.titleActions}>
          {onPatchWorkflowPrefs && (
            <>
              <button
                className="button secondary small"
                type="button"
                onClick={() => setFamilyMgrOpen(true)}
              >
                <FolderCog size={14} strokeWidth={1.8} aria-hidden />
                底模家族
              </button>
              <button
                className={`button ${batchMode ? '' : 'secondary'} small`}
                type="button"
                aria-pressed={batchMode}
                onClick={() => {
                  setBatchMode((v) => !v);
                  setSelectedKeys(new Set());
                }}
              >
                <CheckSquare size={14} strokeWidth={1.8} aria-hidden />
                {batchMode ? '退出批量' : '批量整理'}
              </button>
            </>
          )}
          <button
            className={`button ${importOpen ? '' : 'secondary'} small`}
            type="button"
            aria-expanded={importOpen}
            onClick={() => setImportOpen((v) => !v)}
          >
            <Upload size={14} strokeWidth={1.8} aria-hidden />
            导入工作流
          </button>
        </div>
      </div>

      <p className="muted small">
        共 {groups.length} 个工作流、{workflows.length} 个版本
        {statusCounts.hidden > 0 ? `（${statusCounts.hidden} 个仅 API / 已在创作页隐藏）` : ''}。同一个工作流的版本收在一起，点开可查看全部。
      </p>

      <WorkflowImportWorkspace
        open={importOpen}
        onClose={() => setImportOpen(false)}
        onImport={onImport}
        onOpenModelLibrary={onOpenModelLibrary}
      />

      {exportReport && (
        <div className={`${styles.depNoticeStrip} ${styles.wfExportSummary}`} role="status">
          <div className={styles.wfExportSummaryHead}>
            <strong>已导出分享包：{exportReport.filename}</strong>
            <button
              type="button"
              className={styles.iconGhost}
              aria-label="关闭导出提示"
              onClick={() => setExportReport(null)}
            >
              <X size={15} aria-hidden />
            </button>
          </div>
          {exportReport.summary.warnings.map((note) => (
            <p key={note} className="small">{note}</p>
          ))}
          {exportReport.summary.rebind_models.length > 0 && (
            <ul className={styles.wfRebindList}>
              {exportReport.summary.rebind_models.map((item) => (
                <li key={`${item.source}:${item.target}:${item.sha256 || item.filename}`} className="small">
                  <span className={styles.depTag}>{item.source === 'civitai' ? 'Civitai' : '需重绑'}</span>
                  <strong>{item.display_name || item.filename}</strong>
                  {item.filename && item.display_name && item.filename !== item.display_name ? (
                    <span className="muted">（{item.filename}）</span>
                  ) : null}
                  {item.sha256 ? <span className="muted"> · SHA {shortHash(item.sha256)}</span> : null}
                </li>
              ))}
            </ul>
          )}
        </div>
      )}

      <div className={orgStyles.managerToolbar}>
        <label className={styles.searchBox}>
          <Search size={17} strokeWidth={1.6} aria-hidden />
          <input
            aria-label="搜索工作流"
            placeholder="搜索标题、备注、底模家族或 workflow_key…"
            value={query}
            onChange={(e) => { setQuery(e.target.value); setPage(0); }}
          />
        </label>

        {/* 状态筛选 */}
        <div className={orgStyles.familyBar} role="tablist" aria-label="按状态筛选">
          {([
            ['all', '全部', statusCounts.total],
            ['active', '已启用', statusCounts.active],
            ['draft', '含草稿', statusCounts.draft],
            ['inactive', '未设为当前', statusCounts.inactive],
            ['hidden', '已隐藏（仅API）', statusCounts.hidden],
          ] as Array<[StatusFilter, string, number]>).map(([val, label, count]) => (
            <button
              key={val}
              type="button"
              role="tab"
              aria-selected={statusFilter === val}
              className={orgStyles.familyChip}
              data-active={statusFilter === val}
              onClick={() => { setStatusFilter(val); setPage(0); }}
            >
              {label}
              <span className={orgStyles.familyChipCount}>{count}</span>
            </button>
          ))}
        </div>

        {/* 底模家族筛选 */}
        <div className={orgStyles.familyBar} role="tablist" aria-label="按底模家族筛选">
          <button
            type="button"
            role="tab"
            aria-selected={familyFilter === ALL_FAMILY_FILTER}
            className={orgStyles.familyChip}
            data-active={familyFilter === ALL_FAMILY_FILTER}
            onClick={() => { setFamilyFilter(ALL_FAMILY_FILTER); setPage(0); }}
          >
            全部家族
            <span className={orgStyles.familyChipCount}>{statusCounts.total}</span>
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={familyFilter === FAVORITE_FAMILY_FILTER}
            className={orgStyles.familyChip}
            data-active={familyFilter === FAVORITE_FAMILY_FILTER}
            onClick={() => { setFamilyFilter(FAVORITE_FAMILY_FILTER); setPage(0); }}
          >
            <Star size={12} fill="currentColor" aria-hidden />
            收藏
            <span className={orgStyles.familyChipCount}>{statusCounts.favorites}</span>
          </button>
          {workflowPrefs.families
            .filter((fam) => (statusCounts.byFamily.get(fam) || 0) > 0)
            .map((fam) => (
              <button
                key={fam}
                type="button"
                role="tab"
                aria-selected={familyFilter === fam}
                className={orgStyles.familyChip}
                data-active={familyFilter === fam}
                onClick={() => { setFamilyFilter(fam); setPage(0); }}
              >
                {fam}
                <span className={orgStyles.familyChipCount}>{statusCounts.byFamily.get(fam) || 0}</span>
              </button>
            ))}
          {statusCounts.uncategorized > 0 && (
            <button
              type="button"
              role="tab"
              aria-selected={familyFilter === UNCATEGORIZED_FAMILY}
              className={orgStyles.familyChip}
              data-active={familyFilter === UNCATEGORIZED_FAMILY}
              onClick={() => { setFamilyFilter(UNCATEGORIZED_FAMILY); setPage(0); }}
            >
              未分类
              <span className={orgStyles.familyChipCount}>{statusCounts.uncategorized}</span>
            </button>
          )}
        </div>

        {/* 批量整理栏 */}
        {batchMode && onPatchWorkflowPrefs && (
          <div className={orgStyles.batchBar}>
            <div className={orgStyles.batchActions}>
              <strong className="small">已选 {selectedKeys.size} / {visible.length}</strong>
              <button
                type="button"
                className="button secondary small"
                onClick={() => setSelectedKeys(new Set(visible.map((g) => g.key)))}
              >
                全选当前筛选
              </button>
              {selectedKeys.size > 0 && (
                <button
                  type="button"
                  className="button ghost small"
                  onClick={() => setSelectedKeys(new Set())}
                >
                  清空
                </button>
              )}
            </div>
            <div className={orgStyles.batchActions}>
              <select
                className={orgStyles.sortSelect}
                aria-label="批量目标底模家族"
                value={batchFamily}
                onChange={(e) => setBatchFamily(e.target.value)}
              >
                <option value="">选择底模家族…</option>
                {workflowPrefs.families.map((fam) => (
                  <option key={fam} value={fam}>{fam}</option>
                ))}
                <option value="__clear__">恢复自动识别</option>
              </select>
              <button
                type="button"
                className="button secondary small"
                disabled={batchBusy || !selectedKeys.size || !batchFamily}
                onClick={() =>
                  void runBatchPatch(
                    (k) => ({ workflow_key: k, family: batchFamily === '__clear__' ? null : batchFamily }),
                    batchFamily === '__clear__'
                      ? `已将 ${selectedKeys.size} 个工作流恢复为自动识别家族`
                      : `已将 ${selectedKeys.size} 个工作流归类到「${batchFamily}」`,
                  )
                }
              >
                应用分类
              </button>
              <button
                type="button"
                className="button secondary small"
                disabled={batchBusy || !selectedKeys.size}
                onClick={() =>
                  void runBatchPatch(
                    (k) => ({ workflow_key: k, hidden: true }),
                    `已从创作页隐藏 ${selectedKeys.size} 个工作流（酒馆 API 照常可用）`,
                  )
                }
              >
                <EyeOff size={13} aria-hidden />
                批量隐藏
              </button>
              <button
                type="button"
                className="button secondary small"
                disabled={batchBusy || !selectedKeys.size}
                onClick={() =>
                  void runBatchPatch(
                    (k) => ({ workflow_key: k, hidden: false }),
                    `已恢复显示 ${selectedKeys.size} 个工作流`,
                  )
                }
              >
                <Eye size={13} aria-hidden />
                批量显示
              </button>
            </div>
          </div>
        )}
      </div>

      {slice.length ? (
        <div className={styles.list}>
          {slice.map((g) => {
            const { current, sample } = g;
            const isOpen = openKeys.has(g.key);
            const all = showAll.has(g.key);
            const shown = all ? g.items : g.items.slice(0, VERSIONS_SHOWN);
            const activeWatch = g.items.map((item) => watch[item.id]).find((item) => item && ['queued', 'running', 'pending'].includes(item.state.toLowerCase()));
            const cover = resolveWorkflowCover(g.key, workflowPrefs, gallery, true);
            const hasCoverImg = Boolean(cover.url && cover.assetId && !brokenCovers.has(cover.assetId));
            return (
              <article className={styles.wfGroup} key={g.key} data-open={isOpen}>
                <div className={orgStyles.wfManagerHeadRow}>
                  {batchMode && (
                    <input
                      type="checkbox"
                      className={orgStyles.wfManagerCheckbox}
                      aria-label={`选择 ${g.title}`}
                      checked={selectedKeys.has(g.key)}
                      onChange={() => toggle(selectedKeys, setSelectedKeys, g.key)}
                    />
                  )}
                  <button type="button" className={styles.wfGroupHead} aria-expanded={isOpen} onClick={() => toggle(openKeys, setOpenKeys, g.key)}>
                    <span className={orgStyles.coverBox}>
                      {hasCoverImg && cover.url ? (
                        <img
                          src={cover.url}
                          alt=""
                          loading="lazy"
                          decoding="async"
                          onError={() => {
                            if (cover.assetId) setBrokenCovers((prev) => new Set(prev).add(cover.assetId!));
                          }}
                        />
                      ) : (
                        <span
                          className={orgStyles.coverFallback}
                          data-tone={familyBadgeTone(g.family)}
                        >
                          {familyBadgeInitial(g.family, g.title)}
                        </span>
                      )}
                    </span>
                    <span className={orgStyles.wfInfo}>
                      <span className={orgStyles.wfTitleRow}>
                        <strong className={orgStyles.wfTitle}>{g.title}</strong>
                      </span>
                      {g.summary && <span className={orgStyles.wfSummary}>{g.summary}</span>}
                      <span className={orgStyles.wfMetaLine}>
                        {current ? (
                          <span className={orgStyles.miniBadge} data-tone="active">当前 v{current.workflow_version}</span>
                        ) : g.hasPublished ? (
                          <span className={orgStyles.miniBadge}>未设为当前</span>
                        ) : (
                          <span className={orgStyles.miniBadge}>未启用</span>
                        )}
                        {g.family && <span className={orgStyles.miniBadge}>{g.family}</span>}
                        <span className={orgStyles.miniBadge}>{g.items.length} 个版本</span>
                        {g.hidden && <span className={orgStyles.miniBadge} data-tone="hidden">已隐藏</span>}
                      </span>
                      <span className={orgStyles.wfKeyLine}>{g.key}</span>
                    </span>
                  </button>
                  <div className={orgStyles.wfManagerQuickBtns}>
                    {onPatchWorkflowPrefs && (
                      <>
                        <button
                          type="button"
                          className={orgStyles.iconBtn}
                          data-on={g.favorite}
                          aria-label={g.favorite ? '取消收藏' : '收藏置顶'}
                          title={g.favorite ? '取消收藏' : '收藏置顶'}
                          onClick={() =>
                            void onPatchWorkflowPrefs(
                              { items: [{ workflow_key: g.key, favorite: !g.favorite }] },
                              g.favorite ? `已取消收藏「${g.title}」` : `已收藏置顶「${g.title}」`,
                            )
                          }
                        >
                          <Star size={14} strokeWidth={1.7} fill={g.favorite ? 'currentColor' : 'none'} aria-hidden />
                        </button>
                        <button
                          type="button"
                          className={orgStyles.iconBtn}
                          aria-label={g.hidden ? '在创作页恢复显示' : '从创作页隐藏'}
                          title={g.hidden ? '恢复显示到创作页' : '仅从创作页隐藏（不影响酒馆 API）'}
                          onClick={() =>
                            void onPatchWorkflowPrefs(
                              { items: [{ workflow_key: g.key, hidden: !g.hidden }] },
                              g.hidden ? `已恢复显示「${g.title}」` : `已从创作页隐藏「${g.title}」（酒馆 API 照常可用）`,
                            )
                          }
                        >
                          {g.hidden ? <Eye size={14} strokeWidth={1.7} aria-hidden /> : <EyeOff size={14} strokeWidth={1.7} aria-hidden />}
                        </button>
                        <button
                          type="button"
                          className={orgStyles.iconBtn}
                          aria-label={`编辑「${g.title}」信息`}
                          title="编辑标题 / 底模家族 / 封面 / 备注"
                          onClick={() => setEditingWf(sample)}
                        >
                          <Pencil size={13} strokeWidth={1.7} aria-hidden />
                        </button>
                      </>
                    )}
                    <button
                      type="button"
                      className={orgStyles.iconBtn}
                      aria-expanded={isOpen}
                      aria-label={isOpen ? `收起「${g.title}」版本列表` : `展开「${g.title}」版本列表`}
                      title={isOpen ? '收起版本列表' : '展开版本列表'}
                      onClick={() => toggle(openKeys, setOpenKeys, g.key)}
                    >
                      <ChevronDown size={15} strokeWidth={1.7} aria-hidden className={styles.chev} />
                    </button>
                  </div>
                </div>
                {activeWatch && activating !== activeWatch.workflowId ? (
                  <p className="muted small" style={{ padding: '0 12px 10px' }}>
                    启用冒烟仍在进行（最长 {activeWatch.maxRuntimeMinutes ?? '以服务端为准'} 分钟）。收起后点「查看启用进度」即可继续看，不会重新提交。
                    <button className="button ghost small" type="button" onClick={() => { setOpenKeys((curr) => new Set(curr).add(g.key)); setActivating(activeWatch.workflowId); }}>查看启用进度</button>
                  </p>
                ) : null}
                {isOpen && (
                  <div className={styles.versionList}>
                    {shown.map((wf) => {
                      const published = wf.state === 'published';
                      return (
                        <Fragment key={wf.id}>
                        <div className={styles.versionItem}>
                          <span className={styles.versionName}>
                            <strong>v{wf.workflow_version}</strong>
                            <span className="pill" data-state={wf.active ? 'active' : wf.state}>{workflowState(wf.state, wf.active)}</span>
                          </span>
                          <span className={styles.versionActions}>
                            <button className="button secondary small" type="button" onClick={() => setPreviewing(wf)}>离线预览</button>
                            {published && onExport && (
                              <button
                                className="button secondary small"
                                type="button"
                                disabled={exportingId === wf.id}
                                title="导出不含个人 Drive ID 的 Studio 工作流分享包"
                                onClick={() => void handleExport(wf)}
                              >
                                <Download size={14} aria-hidden />
                                {exportingId === wf.id ? '导出中…' : '导出'}
                              </button>
                            )}
                            {!published && (
                              <button className="button small" type="button" disabled={Array.isArray(wf.pending_configuration) && wf.pending_configuration.length > 0} title={Array.isArray(wf.pending_configuration) && wf.pending_configuration.length ? '请先补充图片草稿配置' : undefined} onClick={() => setActivating(activating === wf.id ? null : wf.id)}>
                                {activating === wf.id ? '收起启用向导' : watch[wf.id] && ['queued', 'running', 'pending'].includes(watch[wf.id].state.toLowerCase()) ? '查看启用进度' : '一键启用'}
                              </button>
                            )}
                            {!published && <button className="button secondary small" type="button" onClick={() => onValidate(wf)}>校验</button>}
                            {!published && <button className="button ghost small" type="button" onClick={() => onPublish(wf)} title="发布不会跳过冒烟和模型启用检查">发布</button>}
                            {published && wf.active && onDeactivate ? <button className="button secondary small" type="button" title="不再作为默认版本。已经在跑的任务会继续完成。" onClick={() => onDeactivate(wf)}>停用</button> : null}
                            {published && !wf.active && <button className="button secondary small" type="button" onClick={() => onRollback(wf)}>设为当前</button>}
                            {onDelete && <button className="button danger small" type="button" disabled={deleting} onClick={() => setDeletingTarget(wf)}><Trash2 size={14} aria-hidden />删除</button>}
                          </span>
                        </div>
                        <ModelDependencies workflowId={wf.id} onDraft={onActivated} />
                        {wf.image_extraction && wf.state === 'draft' ? <ImageDraftConfiguration workflow={wf} onDone={onActivated} /> : null}
                        {activating === wf.id && (
                          <div className={styles.versionDetail}>
                            <WorkflowActivationPanel
                              workflow={wf}
                              projectId={projectId}
                              projectTitle={projectTitle}
                              onClose={() => setActivating(null)}
                              onDone={onActivated}
                              onPreview={() => setPreviewing(wf)}
                              onOpenJob={onOpenJob}
                              onUseProject={onUseProject}
                              onWatch={(next) => rememberWatch(wf.id, next)}
                              onTransferToEphemeral={onFocusTransfer ? (instanceId) => onFocusTransfer({ instanceId, targetPool: 'ephemeral' }) : undefined}
                            />
                          </div>
                        )}
                        {!published && activating !== wf.id && (wf.manifest?.parameters && Object.values(wf.manifest.parameters).some((parameter) => parameter && typeof parameter === 'object' && (parameter as { type?: string }).type === 'image')) ? (
                          <p className="muted small" style={{ padding: '0 12px 8px' }}>启用前要在向导里上传必填图片。直接发布不会跳过冒烟，模型未启用时会被拒绝。</p>
                        ) : null}
                        </Fragment>
                      );
                    })}
                    {g.items.length > VERSIONS_SHOWN && (
                      <button type="button" className="button ghost small" onClick={() => toggle(showAll, setShowAll, g.key)}>
                        {all ? '收起旧版本' : `显示全部 ${g.items.length} 个版本`}
                      </button>
                    )}
                  </div>
                )}
              </article>
            );
          })}
        </div>
      ) : (
        <div className="empty"><strong>{workflows.length ? '没有匹配的工作流' : '还没有工作流'}</strong></div>
      )}

      <Pager page={safePage} pages={pages} onChange={setPage} />
      {previewing && (
        <Suspense fallback={null}>
          <WorkflowGraphPreview workflow={previewing} loadPreview={() => fetchWorkflowGraphPreview(previewing)} onClose={() => setPreviewing(null)} />
        </Suspense>
      )}
      <ConfirmDialog
        open={Boolean(deletingTarget)}
        title="删除工作流版本？"
        description={deletingTarget ? `将删除「${workflowTitle(deletingTarget)}」v${deletingTarget.workflow_version}。该版本将无法再用于新任务，已有任务和作品会保留。` : ''}
        confirmLabel="确认删除"
        danger
        busy={deleting}
        onCancel={() => setDeletingTarget(null)}
        onConfirm={() => {
          if (deletingTarget && onDelete) onDelete(deletingTarget);
          setDeletingTarget(null);
        }}
      />
      {onPatchWorkflowPrefs && (
        <>
          <WorkflowMetadataEditor
            open={Boolean(editingWf)}
            workflow={editingWf}
            prefs={workflowPrefs}
            gallery={gallery}
            onPatchPrefs={onPatchWorkflowPrefs}
            onClose={() => setEditingWf(null)}
          />
          <WorkflowFamilyManagerModal
            open={familyMgrOpen}
            prefs={workflowPrefs}
            workflows={workflows}
            onPatchPrefs={onPatchWorkflowPrefs}
            onClose={() => setFamilyMgrOpen(false)}
          />
        </>
      )}
    </div>
  );
}
