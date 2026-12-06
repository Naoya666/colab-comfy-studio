import { useEffect, useMemo, useRef, useState } from 'react';
import {
  Check,
  Clock,
  Eye,
  EyeOff,
  FolderCog,
  Info,
  LayoutGrid,
  List,
  Pencil,
  Search,
  Star,
  X,
} from 'lucide-react';
import type { CreationWorkflowPrefs, CreationWorkflowPrefsPatch, GalleryAsset, GpuWorkflow } from '../lib/gpu-api';
import {
  ALL_FAMILY_FILTER,
  FAVORITE_FAMILY_FILTER,
  RECENT_FAMILY_FILTER,
  UNCATEGORIZED_FAMILY,
  buildWorkflowSearchText,
  familyBadgeInitial,
  familyBadgeTone,
  getPrefItem,
  readPickerSortMode,
  readPickerViewMode,
  resolveWorkflowCover,
  resolveWorkflowDisplayTitle,
  resolveWorkflowFamily,
  resolveWorkflowSummaryLine,
  sortWorkflowEntries,
  writePickerSortMode,
  writePickerViewMode,
  type WorkflowPickerSortMode,
  type WorkflowPickerViewMode,
} from '../lib/creation-workflow-prefs';
import { workflowUsage } from '../lib/workflow-copy';
import { WorkflowFamilyManagerModal } from './WorkflowFamilyManagerModal';
import { WorkflowMetadataEditor } from './WorkflowMetadataEditor';
import styles from '../gpu.module.css';
import orgStyles from './WorkflowOrganizer.module.css';

export interface WorkflowFamilyBucket {
  key: string;
  modelId: string;
  items: GpuWorkflow[];
  category: 'image' | 'video';
}

export interface WorkflowPickerModalProps {
  open: boolean;
  category: 'image' | 'video';
  families: WorkflowFamilyBucket[];
  allWorkflows: GpuWorkflow[];
  currentWorkflowId: string;
  currentFamilyKey?: string;
  prefs: CreationWorkflowPrefs;
  gallery: GalleryAsset[];
  modelName: (id?: string) => string;
  pickable: (fam: WorkflowFamilyBucket) => GpuWorkflow[];
  onChooseFamily: (fam: WorkflowFamilyBucket) => void;
  onChooseWorkflow: (wf: GpuWorkflow) => void;
  onPatchPrefs: (patch: CreationWorkflowPrefsPatch, successMsg?: string) => Promise<void>;
  onClose: () => void;
}

interface ResolvedEntry {
  bucket: WorkflowFamilyBucket;
  sample: GpuWorkflow;
  versions: GpuWorkflow[];
  key: string;
  title: string;
  summary: string;
  fullDesc: string;
  family: string | null;
  favorite: boolean;
  hidden: boolean;
  lastUsedAt: number;
  searchText: string;
}

export function WorkflowPickerModal({
  open,
  category,
  families,
  allWorkflows,
  currentWorkflowId,
  currentFamilyKey,
  prefs,
  gallery,
  modelName,
  pickable,
  onChooseFamily,
  onChooseWorkflow,
  onPatchPrefs,
  onClose,
}: WorkflowPickerModalProps) {
  const [query, setQuery] = useState('');
  const [activeFilter, setActiveFilter] = useState<string>(ALL_FAMILY_FILTER);
  const [showHidden, setShowHidden] = useState(false);
  const [viewMode, setViewMode] = useState<WorkflowPickerViewMode>(() => readPickerViewMode());
  const [sortMode, setSortMode] = useState<WorkflowPickerSortMode>(() => readPickerSortMode());
  const [expandedKey, setExpandedKey] = useState<string | null>(null);
  const [editingWf, setEditingWf] = useState<GpuWorkflow | null>(null);
  const [familyMgrOpen, setFamilyMgrOpen] = useState(false);
  const [brokenCovers, setBrokenCovers] = useState<Set<string>>(() => new Set());
  const [busyKey, setBusyKey] = useState<string | null>(null);
  const searchInputRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    if (!open) return;
    setExpandedKey(null);
    if (typeof window !== 'undefined' && window.innerWidth >= 700) {
      const id = window.setTimeout(() => searchInputRef.current?.focus(), 20);
      return () => window.clearTimeout(id);
    }
    return undefined;
  }, [open]);

  useEffect(() => {
    if (!open) return;
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key !== 'Escape') return;
      if (editingWf) {
        setEditingWf(null);
      } else if (familyMgrOpen) {
        setFamilyMgrOpen(false);
      } else {
        onClose();
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [open, editingWf, familyMgrOpen, onClose]);

  // Reset family filter when category switches and filter no longer applies
  useEffect(() => {
    setActiveFilter(ALL_FAMILY_FILTER);
  }, [category]);

  const categoryEntries = useMemo<ResolvedEntry[]>(() => {
    return families
      .filter((bucket) => bucket.category === category)
      .map((bucket) => {
        const versions = pickable(bucket);
        const sample = versions.find((v) => v.active) || versions[0] || bucket.items[0];
        const pref = getPrefItem(prefs, bucket.key);
        const { family } = resolveWorkflowFamily(sample, prefs);
        const title = resolveWorkflowDisplayTitle(sample, prefs);
        const summary = resolveWorkflowSummaryLine(sample, prefs, modelName(bucket.modelId));
        return {
          bucket,
          sample,
          versions,
          key: bucket.key,
          title,
          summary,
          fullDesc: workflowUsage(sample),
          family,
          favorite: Boolean(pref?.favorite),
          hidden: Boolean(pref?.hidden),
          lastUsedAt: pref?.last_used_at || 0,
          searchText: buildWorkflowSearchText(sample, prefs, family),
        };
      });
  }, [families, category, pickable, prefs, modelName]);

  const hiddenCount = useMemo(
    () => categoryEntries.filter((e) => e.hidden).length,
    [categoryEntries],
  );

  const visibleBase = useMemo(
    () => (showHidden ? categoryEntries : categoryEntries.filter((e) => !e.hidden)),
    [categoryEntries, showHidden],
  );

  const counts = useMemo(() => {
    const byFamily = new Map<string, number>();
    let favorites = 0;
    let recent = 0;
    let uncategorized = 0;
    for (const entry of visibleBase) {
      if (entry.favorite) favorites += 1;
      if (entry.lastUsedAt > 0) recent += 1;
      if (entry.family) {
        byFamily.set(entry.family, (byFamily.get(entry.family) || 0) + 1);
      } else {
        uncategorized += 1;
      }
    }
    return { total: visibleBase.length, favorites, recent, uncategorized, byFamily };
  }, [visibleBase]);

  // Keep activeFilter valid if family becomes empty or removed
  useEffect(() => {
    if (
      activeFilter !== ALL_FAMILY_FILTER &&
      activeFilter !== FAVORITE_FAMILY_FILTER &&
      activeFilter !== RECENT_FAMILY_FILTER &&
      activeFilter !== UNCATEGORIZED_FAMILY &&
      !prefs.families.includes(activeFilter)
    ) {
      setActiveFilter(ALL_FAMILY_FILTER);
    }
  }, [activeFilter, prefs.families]);

  const trimmedQuery = query.trim().toLowerCase();

  const filteredEntries = useMemo(() => {
    let list = visibleBase;
    if (activeFilter === FAVORITE_FAMILY_FILTER) {
      list = list.filter((e) => e.favorite);
    } else if (activeFilter === RECENT_FAMILY_FILTER) {
      list = list.filter((e) => e.lastUsedAt > 0);
    } else if (activeFilter === UNCATEGORIZED_FAMILY) {
      list = list.filter((e) => !e.family);
    } else if (activeFilter !== ALL_FAMILY_FILTER) {
      list = list.filter((e) => e.family === activeFilter);
    }

    if (trimmedQuery) {
      const tokens = trimmedQuery.split(/\s+/).filter(Boolean);
      list = list.filter((e) => tokens.every((tok) => e.searchText.includes(tok)));
    }

    const effectiveSort: WorkflowPickerSortMode =
      activeFilter === RECENT_FAMILY_FILTER ? 'recent' : sortMode;
    return sortWorkflowEntries(list, effectiveSort);
  }, [visibleBase, activeFilter, trimmedQuery, sortMode]);

  const groupedSections = useMemo(() => {
    if (activeFilter !== ALL_FAMILY_FILTER || trimmedQuery) {
      return null;
    }
    const groups: Array<{ id: string; label: string; entries: ResolvedEntry[] }> = [];
    const byFam = new Map<string, ResolvedEntry[]>();
    const uncategorized: ResolvedEntry[] = [];
    for (const entry of filteredEntries) {
      if (entry.family) {
        const arr = byFam.get(entry.family) || [];
        arr.push(entry);
        byFam.set(entry.family, arr);
      } else {
        uncategorized.push(entry);
      }
    }
    for (const fam of prefs.families) {
      const items = byFam.get(fam);
      if (items?.length) {
        groups.push({ id: fam, label: fam, entries: items });
      }
    }
    if (uncategorized.length) {
      groups.push({ id: UNCATEGORIZED_FAMILY, label: '未分类', entries: uncategorized });
    }
    return groups;
  }, [activeFilter, trimmedQuery, filteredEntries, prefs.families]);

  if (!open) return null;

  const familyChips = prefs.families.filter((f) => (counts.byFamily.get(f) || 0) > 0);

  async function quickPatch(
    wfKey: string,
    patch: { favorite?: boolean; hidden?: boolean },
    msg: string,
  ) {
    if (busyKey) return;
    setBusyKey(wfKey);
    try {
      await onPatchPrefs({ items: [{ workflow_key: wfKey, ...patch }] }, msg);
    } finally {
      setBusyKey(null);
    }
  }

  function handleViewMode(next: WorkflowPickerViewMode) {
    setViewMode(next);
    writePickerViewMode(next);
  }

  function handleSortMode(next: WorkflowPickerSortMode) {
    setSortMode(next);
    writePickerSortMode(next);
  }

  function renderEntry(entry: ResolvedEntry) {
    const here = currentFamilyKey === entry.key;
    const isExpanded = expandedKey === entry.key;
    const cover = resolveWorkflowCover(entry.key, prefs, gallery, true);
    const showImg = Boolean(cover.url && cover.assetId && !brokenCovers.has(cover.assetId));
    const isList = viewMode === 'list';

    return (
      <div
        key={entry.key}
        className={orgStyles.wfTile}
        data-on={here}
        data-hidden={entry.hidden}
      >
        <div className={orgStyles.wfTileRow}>
          <button
            type="button"
            className={orgStyles.wfSelectBtn}
            onClick={() => {
              onChooseFamily(entry.bucket);
              onClose();
            }}
          >
            <span className={`${orgStyles.coverBox} ${isList ? orgStyles.coverBoxSm : ''}`}>
              {showImg && cover.url ? (
                <img
                  src={cover.url}
                  alt=""
                  loading="lazy"
                  decoding="async"
                  onError={() => {
                    if (cover.assetId) {
                      setBrokenCovers((prev) => new Set(prev).add(cover.assetId!));
                    }
                  }}
                />
              ) : (
                <span
                  className={orgStyles.coverFallback}
                  data-tone={familyBadgeTone(entry.family)}
                >
                  {familyBadgeInitial(entry.family, entry.title)}
                </span>
              )}
            </span>

            <span className={orgStyles.wfInfo}>
              <span className={orgStyles.wfTitleRow}>
                <strong className={orgStyles.wfTitle}>{entry.title}</strong>
                {here && <Check size={15} strokeWidth={2.2} aria-hidden style={{ flex: 'none' }} />}
              </span>
              {!isList && entry.summary && (
                <span className={orgStyles.wfSummary}>{entry.summary}</span>
              )}
              <span className={orgStyles.wfMetaLine}>
                {entry.family && (
                  <span className={orgStyles.miniBadge}>{entry.family}</span>
                )}
                <span className={orgStyles.miniBadge}>v{entry.sample.workflow_version}</span>
                {entry.versions.length > 1 && (
                  <span className={orgStyles.miniBadge}>{entry.versions.length} 版本</span>
                )}
                {entry.hidden && (
                  <span className={orgStyles.miniBadge} data-tone="hidden">已隐藏 · API 可用</span>
                )}
              </span>
            </span>
          </button>

          <div
            className={`${orgStyles.wfTileActions} ${isList ? orgStyles.wfTileActionsRow : ''}`}
          >
            <button
              type="button"
              className={orgStyles.iconBtn}
              data-on={entry.favorite}
              aria-label={entry.favorite ? '取消收藏' : '收藏置顶'}
              title={entry.favorite ? '取消收藏' : '收藏置顶'}
              disabled={busyKey === entry.key}
              onClick={() =>
                void quickPatch(
                  entry.key,
                  { favorite: !entry.favorite },
                  entry.favorite ? `已取消收藏「${entry.title}」` : `已收藏置顶「${entry.title}」`,
                )
              }
            >
              <Star size={14} strokeWidth={1.7} fill={entry.favorite ? 'currentColor' : 'none'} aria-hidden />
            </button>

            <button
              type="button"
              className={orgStyles.iconBtn}
              aria-label={entry.hidden ? '在创作页恢复显示' : '从创作页隐藏'}
              title={entry.hidden ? '恢复显示到创作页' : '仅从创作页隐藏（不影响酒馆 API）'}
              disabled={busyKey === entry.key}
              onClick={() =>
                void quickPatch(
                  entry.key,
                  { hidden: !entry.hidden },
                  entry.hidden
                    ? `已恢复显示「${entry.title}」`
                    : `已从创作页隐藏「${entry.title}」（酒馆 API 照常可用）`,
                )
              }
            >
              {entry.hidden ? <Eye size={14} strokeWidth={1.7} aria-hidden /> : <EyeOff size={14} strokeWidth={1.7} aria-hidden />}
            </button>

            <button
              type="button"
              className={orgStyles.iconBtn}
              aria-label={`编辑「${entry.title}」信息`}
              title="编辑标题 / 底模家族 / 封面 / 备注"
              onClick={() => setEditingWf(entry.sample)}
            >
              <Pencil size={13} strokeWidth={1.7} aria-hidden />
            </button>

            <button
              type="button"
              className={orgStyles.iconBtn}
              aria-expanded={isExpanded}
              aria-label={`查看「${entry.title}」详情与版本`}
              title="查看技术详情与版本"
              onClick={() => setExpandedKey((curr) => (curr === entry.key ? null : entry.key))}
            >
              <Info size={14} strokeWidth={1.7} aria-hidden />
            </button>
          </div>
        </div>

        {isExpanded && (
          <div className={orgStyles.detailBox}>
            {entry.fullDesc && <p className={orgStyles.detailDesc}>{entry.fullDesc}</p>}
            <span className={orgStyles.detailKey}>
              key: {entry.key} · model: {entry.bucket.modelId}
            </span>
            {entry.versions.length > 1 && (
              <div className={orgStyles.versionRow} role="group" aria-label={`${entry.key} 的版本`}>
                {entry.versions.map((wf) => (
                  <button
                    key={wf.id}
                    type="button"
                    className={orgStyles.versionChip}
                    data-active={wf.id === currentWorkflowId}
                    onClick={() => {
                      onChooseWorkflow(wf);
                      onClose();
                    }}
                  >
                    v{wf.workflow_version}
                    {wf.active ? ' · 当前' : ''}
                  </button>
                ))}
              </div>
            )}
          </div>
        )}
      </div>
    );
  }

  return (
    <>
      <div className={styles.dialogBackdrop} role="presentation" onClick={onClose}>
        <section
          className={orgStyles.pickerDialog}
          role="dialog"
          aria-modal="true"
          aria-label="选择工作流"
          onClick={(e) => e.stopPropagation()}
        >
          <div className={orgStyles.pickerHead}>
            <div className={orgStyles.pickerHeadTitle}>
              <h2>选择工作流</h2>
              <span className="muted small">
                {category === 'image' ? '图片类' : '视频类'} · 显示 {filteredEntries.length} / {counts.total}
                {hiddenCount > 0 ? `（已隐藏 ${hiddenCount}）` : ''}
              </span>
            </div>
            <div className={orgStyles.pickerHeadActions}>
              <div className={orgStyles.viewToggle} role="group" aria-label="视图模式">
                <button
                  type="button"
                  data-active={viewMode === 'card'}
                  title="封面卡片视图"
                  onClick={() => handleViewMode('card')}
                >
                  <LayoutGrid size={13} aria-hidden />
                  卡片
                </button>
                <button
                  type="button"
                  data-active={viewMode === 'list'}
                  title="紧凑列表视图"
                  onClick={() => handleViewMode('list')}
                >
                  <List size={13} aria-hidden />
                  列表
                </button>
              </div>
              <button
                type="button"
                className="button secondary small"
                title="管理底模家族分类"
                onClick={() => setFamilyMgrOpen(true)}
              >
                <FolderCog size={14} aria-hidden />
                家族
              </button>
              <button
                className={styles.iconGhost}
                type="button"
                aria-label="关闭"
                onClick={onClose}
              >
                <X size={18} strokeWidth={1.6} aria-hidden />
              </button>
            </div>
          </div>

          <div className={orgStyles.toolbar}>
            <div className={orgStyles.searchWrap}>
              <Search size={15} strokeWidth={1.7} className={orgStyles.searchIcon} aria-hidden />
              <input
                ref={searchInputRef}
                className={orgStyles.searchInput}
                aria-label="搜索工作流"
                placeholder="搜索标题、底模家族、备注或 key…"
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === 'Enter' && filteredEntries.length === 1) {
                    e.preventDefault();
                    onChooseFamily(filteredEntries[0].bucket);
                    onClose();
                  }
                }}
              />
              {query && (
                <button
                  type="button"
                  className={orgStyles.searchClear}
                  aria-label="清空搜索"
                  onClick={() => setQuery('')}
                >
                  <X size={14} aria-hidden />
                </button>
              )}
            </div>

            <select
              className={orgStyles.sortSelect}
              aria-label="排序方式"
              value={sortMode}
              onChange={(e) => handleSortMode(e.target.value as WorkflowPickerSortMode)}
            >
              <option value="smart">常用优先</option>
              <option value="recent">最近使用</option>
              <option value="name">按名称</option>
            </select>

            {hiddenCount > 0 && (
              <button
                type="button"
                className={orgStyles.toggleChip}
                data-active={showHidden}
                onClick={() => setShowHidden((v) => !v)}
              >
                {showHidden ? <Eye size={13} aria-hidden /> : <EyeOff size={13} aria-hidden />}
                {showHidden ? `含已隐藏 (${hiddenCount})` : `显示已隐藏 (${hiddenCount})`}
              </button>
            )}
          </div>

          <div className={orgStyles.familyBar} role="tablist" aria-label="按底模家族筛选">
            <button
              type="button"
              role="tab"
              aria-selected={activeFilter === ALL_FAMILY_FILTER}
              className={orgStyles.familyChip}
              data-active={activeFilter === ALL_FAMILY_FILTER}
              onClick={() => setActiveFilter(ALL_FAMILY_FILTER)}
            >
              全部
              <span className={orgStyles.familyChipCount}>{counts.total}</span>
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={activeFilter === FAVORITE_FAMILY_FILTER}
              className={orgStyles.familyChip}
              data-active={activeFilter === FAVORITE_FAMILY_FILTER}
              onClick={() => setActiveFilter(FAVORITE_FAMILY_FILTER)}
            >
              <Star size={12} fill="currentColor" aria-hidden />
              收藏
              <span className={orgStyles.familyChipCount}>{counts.favorites}</span>
            </button>
            {counts.recent > 0 && (
              <button
                type="button"
                role="tab"
                aria-selected={activeFilter === RECENT_FAMILY_FILTER}
                className={orgStyles.familyChip}
                data-active={activeFilter === RECENT_FAMILY_FILTER}
                onClick={() => setActiveFilter(RECENT_FAMILY_FILTER)}
              >
                <Clock size={12} aria-hidden />
                最近
                <span className={orgStyles.familyChipCount}>{counts.recent}</span>
              </button>
            )}

            {(familyChips.length > 0 || counts.uncategorized > 0) && (
              <span className={orgStyles.familyDivider} aria-hidden />
            )}

            {familyChips.map((fam) => (
              <button
                key={fam}
                type="button"
                role="tab"
                aria-selected={activeFilter === fam}
                className={orgStyles.familyChip}
                data-active={activeFilter === fam}
                onClick={() => setActiveFilter(fam)}
              >
                {fam}
                <span className={orgStyles.familyChipCount}>{counts.byFamily.get(fam) || 0}</span>
              </button>
            ))}

            {counts.uncategorized > 0 && (
              <button
                type="button"
                role="tab"
                aria-selected={activeFilter === UNCATEGORIZED_FAMILY}
                className={orgStyles.familyChip}
                data-active={activeFilter === UNCATEGORIZED_FAMILY}
                onClick={() => setActiveFilter(UNCATEGORIZED_FAMILY)}
              >
                未分类
                <span className={orgStyles.familyChipCount}>{counts.uncategorized}</span>
              </button>
            )}
          </div>

          <div className={orgStyles.pickerBody}>
            {groupedSections ? (
              groupedSections.length > 0 ? (
                groupedSections.map((section) => (
                  <section key={section.id} className={orgStyles.sectionBlock}>
                    <header className={orgStyles.sectionHeader}>
                      <span className={orgStyles.sectionTitle}>
                        {section.label}
                        <span className={orgStyles.miniBadge}>{section.entries.length}</span>
                      </span>
                    </header>
                    <div className={viewMode === 'card' ? orgStyles.cardGrid : orgStyles.listStack}>
                      {section.entries.map(renderEntry)}
                    </div>
                  </section>
                ))
              ) : (
                <p className="muted small">
                  {hiddenCount > 0 && !showHidden
                    ? `当前类型下的 ${hiddenCount} 个工作流已隐藏，可点上方「显示已隐藏」查看。`
                    : '这个类型下还没有工作流。'}
                </p>
              )
            ) : filteredEntries.length > 0 ? (
              <div className={viewMode === 'card' ? orgStyles.cardGrid : orgStyles.listStack}>
                {filteredEntries.map(renderEntry)}
              </div>
            ) : (
              <p className="muted small">
                {trimmedQuery
                  ? `没有匹配「${query.trim()}」的工作流${hiddenCount > 0 && !showHidden ? '（可尝试勾选「显示已隐藏」）' : ''}。`
                  : activeFilter === FAVORITE_FAMILY_FILTER
                    ? '还没有收藏的工作流，点任意卡片上的星标即可置顶收藏。'
                    : '当前分组下没有工作流。'}
              </p>
            )}
          </div>
        </section>
      </div>

      <WorkflowMetadataEditor
        open={Boolean(editingWf)}
        workflow={editingWf}
        prefs={prefs}
        gallery={gallery}
        onPatchPrefs={onPatchPrefs}
        onClose={() => setEditingWf(null)}
      />

      <WorkflowFamilyManagerModal
        open={familyMgrOpen}
        prefs={prefs}
        workflows={allWorkflows}
        onPatchPrefs={onPatchPrefs}
        onClose={() => setFamilyMgrOpen(false)}
      />
    </>
  );
}
