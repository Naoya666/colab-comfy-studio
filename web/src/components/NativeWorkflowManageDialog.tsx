import { useEffect, useMemo, useRef, useState } from 'react';
import {
  Check,
  Eye,
  EyeOff,
  FolderKanban,
  Pencil,
  Plus,
  Search,
  Sparkles,
  Star,
  Trash2,
  X,
} from 'lucide-react';
import { apiFetch, apiMessage } from '../lib/gpu-api';
import {
  filterDriveWorkflows,
  formatKiB,
  formatRelativePreparedAt,
  isBackupOrTestWorkflow,
  matchCategoryByName,
  sortDriveWorkflows,
  summarizeWorkflowCounts,
  workflowItemKey,
  type DriveWorkflowItem,
  type WorkflowFilterCategory,
  type WorkflowPrefsResponse,
} from '../lib/native-model-prep';
import styles from './NativeWorkflowManageDialog.module.css';

const PREFS_PATH = '/api/gpu/native/workflow-prefs';

type VisibilityTab = 'visible' | 'hidden' | 'all';

export function NativeWorkflowManageDialog({
  open,
  workflows,
  categories,
  accountId,
  onClose,
  onPrefsUpdated,
}: {
  open: boolean;
  workflows: DriveWorkflowItem[];
  categories: string[];
  accountId?: string | null;
  onClose: () => void;
  onPrefsUpdated: (prefs: WorkflowPrefsResponse) => void;
}) {
  const dialogRef = useRef<HTMLDialogElement>(null);
  const [visibility, setVisibility] = useState<VisibilityTab>('visible');
  const [categoryFilter, setCategoryFilter] = useState<WorkflowFilterCategory>('__all__');
  const [query, setQuery] = useState('');
  const [newCategoryName, setNewCategoryName] = useState('');
  const [renamingCategory, setRenamingCategory] = useState<string | null>(null);
  const [renameDraft, setRenameDraft] = useState('');
  const [confirmDeleteCategory, setConfirmDeleteCategory] = useState<string | null>(null);
  const [selectedKeys, setSelectedKeys] = useState<Record<string, boolean>>({});
  const [batchCategory, setBatchCategory] = useState<string>('__choose__');
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState('');
  const [notice, setNotice] = useState('');

  useEffect(() => {
    const el = dialogRef.current;
    if (!el) return;
    if (open) {
      if (!el.open) el.showModal();
      setError('');
      setNotice('');
      setConfirmDeleteCategory(null);
      setRenamingCategory(null);
    } else if (el.open) {
      el.close();
    }
  }, [open]);

  useEffect(() => {
    if (
      categoryFilter !== '__all__' &&
      categoryFilter !== '__favorites__' &&
      categoryFilter !== '__uncategorized__' &&
      !categories.includes(categoryFilter)
    ) {
      setCategoryFilter('__all__');
    }
  }, [categories, categoryFilter]);

  const counts = useMemo(
    () => summarizeWorkflowCounts(workflows, categories, { includeHiddenInBuckets: true }),
    [workflows, categories],
  );

  const filteredWorkflows = useMemo(() => {
    const filtered = filterDriveWorkflows(workflows, {
      query,
      category: categoryFilter,
      showHidden: visibility !== 'visible',
      hiddenOnly: visibility === 'hidden',
    });
    return sortDriveWorkflows(filtered, 'recent_prep');
  }, [workflows, query, categoryFilter, visibility]);

  const selectedItems = useMemo(
    () => filteredWorkflows.filter((item) => selectedKeys[workflowItemKey(item)]),
    [filteredWorkflows, selectedKeys],
  );

  const allFilteredSelected =
    filteredWorkflows.length > 0 && selectedItems.length === filteredWorkflows.length;

  const uncategorizedCount = useMemo(
    () => workflows.filter((item) => !item.category).length,
    [workflows],
  );

  async function patchPrefs(body: Record<string, unknown>, successMsg?: string) {
    setSaving(true);
    setError('');
    setNotice('');
    try {
      const payload = accountId ? { ...body, account_id: accountId } : body;
      const updated = await apiFetch<WorkflowPrefsResponse>(
        PREFS_PATH,
        { method: 'PATCH', body: JSON.stringify(payload) },
        20_000,
      );
      onPrefsUpdated(updated);
      if (successMsg) setNotice(successMsg);
      return updated;
    } catch (cause) {
      setError(apiMessage(cause));
      return null;
    } finally {
      setSaving(false);
    }
  }

  async function handleAddCategory() {
    const trimmed = newCategoryName.trim();
    if (!trimmed || saving) return;
    const updated = await patchPrefs({ add_category: trimmed }, `已新建架构分类「${trimmed}」`);
    if (updated) {
      setNewCategoryName('');
    }
  }

  async function handleRenameCategory(fromName: string) {
    const toName = renameDraft.trim();
    if (!toName || saving) return;
    if (toName === fromName) {
      setRenamingCategory(null);
      return;
    }
    const updated = await patchPrefs(
      { rename_category: { from: fromName, to: toName } },
      `已将架构「${fromName}」重命名为「${toName}」`,
    );
    if (updated) {
      setRenamingCategory(null);
      if (categoryFilter === fromName) {
        setCategoryFilter(toName);
      }
    }
  }

  async function handleDeleteCategory(name: string) {
    if (saving) return;
    const updated = await patchPrefs(
      { delete_category: name },
      `已删除架构「${name}」，其下工作流已转为未分类`,
    );
    if (updated) {
      setConfirmDeleteCategory(null);
      if (categoryFilter === name) {
        setCategoryFilter('__all__');
      }
    }
  }

  async function updateItems(
    items: Array<{ source: 'comfy' | 'warmup'; path: string; category?: string | null; hidden?: boolean; favorite?: boolean }>,
    successMsg?: string,
    clearSelection = false,
  ) {
    if (!items.length || saving) return;
    const updated = await patchPrefs({ items }, successMsg);
    if (updated && clearSelection) {
      setSelectedKeys({});
    }
  }

  function handleSelectBackups() {
    const matched = filteredWorkflows.filter((item) => isBackupOrTestWorkflow(item.path));
    if (!matched.length) {
      setNotice('当前筛选结果中没有匹配到备份或测试工作流。');
      return;
    }
    const next: Record<string, boolean> = { ...selectedKeys };
    for (const item of matched) {
      next[workflowItemKey(item)] = true;
    }
    setSelectedKeys(next);
    setNotice(`已勾选 ${matched.length} 个备份 / 测试工作流，可点击「批量隐藏」收起。`);
  }

  async function handleAutoMatchUncategorized() {
    if (!categories.length || saving) return;
    const updates: Array<{ source: 'comfy' | 'warmup'; path: string; category: string }> = [];
    for (const item of workflows) {
      if (item.category) continue;
      const matched = matchCategoryByName(item.path, categories);
      if (matched) {
        updates.push({ source: item.source, path: item.path, category: matched });
      }
    }
    if (!updates.length) {
      setNotice('未分类工作流中没有匹配到现有架构名称的条目。');
      return;
    }
    await updateItems(updates, `已按名称自动归类 ${updates.length} 个未分类工作流（已手动分类项未改动）`);
  }

  async function handleBatchApplyCategory() {
    if (!selectedItems.length || batchCategory === '__choose__' || saving) return;
    const targetCategory = batchCategory === '__clear__' ? null : batchCategory;
    await updateItems(
      selectedItems.map((item) => ({
        source: item.source,
        path: item.path,
        category: targetCategory,
      })),
      targetCategory
        ? `已将 ${selectedItems.length} 个工作流归入「${targetCategory}」`
        : `已将 ${selectedItems.length} 个工作流设为未分类`,
      true,
    );
    setBatchCategory('__choose__');
  }

  return (
    <dialog
      ref={dialogRef}
      className={styles.dialog}
      onCancel={(event) => {
        event.preventDefault();
        onClose();
      }}
      onClick={(event) => {
        if (event.target === dialogRef.current) onClose();
      }}
    >
      <div className={styles.shell}>
        <header className={styles.header}>
          <div className={styles.titleGroup}>
            <h2 className={styles.title}>
              <FolderKanban size={18} strokeWidth={1.9} aria-hidden />
              管理预热工作流
            </h2>
            <p className={styles.subtitle}>
              隐藏仅影响模型预热列表，不改动 Drive 文件或原生 ComfyUI 侧边栏；在线与离线均可随时整理。
            </p>
          </div>
          <button
            type="button"
            className={styles.closeBtn}
            aria-label="关闭工作流管理窗口"
            onClick={onClose}
          >
            <X size={16} aria-hidden />
          </button>
        </header>

        <div className={styles.body}>
          {error && <p className="status error" role="alert">{error}</p>}
          {notice && <p className="status" role="status">{notice}</p>}

          {/* 架构分类管理 */}
          <section className={styles.sectionBox} aria-label="模型架构分类管理">
            <div className={styles.sectionHead}>
              <span className={styles.sectionLabel}>模型架构分类（{categories.length}）</span>
              <span className="muted small">每个工作流可单选一个主架构分类</span>
            </div>
            <div className={styles.addCatRow}>
              <input
                type="text"
                className={styles.addCatInput}
                value={newCategoryName}
                maxLength={48}
                placeholder="手动输入架构名称，例如 Anima、Krea2、Anima×Illustrious"
                onChange={(e) => setNewCategoryName(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === 'Enter') {
                    e.preventDefault();
                    void handleAddCategory();
                  }
                }}
              />
              <button
                type="button"
                className="button secondary small"
                disabled={saving || !newCategoryName.trim()}
                onClick={() => void handleAddCategory()}
              >
                <Plus size={14} aria-hidden /> 新建架构
              </button>
            </div>
            {categories.length > 0 ? (
              <div className={styles.catChipWrap}>
                {categories.map((cat) => {
                  const catCount = counts.byCategory[cat] || 0;
                  if (renamingCategory === cat) {
                    return (
                      <span key={cat} className={styles.catTag}>
                        <span className={styles.renameInline}>
                          <input
                            type="text"
                            className={styles.renameInput}
                            value={renameDraft}
                            maxLength={48}
                            autoFocus
                            onChange={(e) => setRenameDraft(e.target.value)}
                            onKeyDown={(e) => {
                              if (e.key === 'Enter') {
                                e.preventDefault();
                                void handleRenameCategory(cat);
                              } else if (e.key === 'Escape') {
                                setRenamingCategory(null);
                              }
                            }}
                          />
                          <button
                            type="button"
                            className={styles.catActionBtn}
                            title="保存重命名"
                            disabled={saving || !renameDraft.trim()}
                            onClick={() => void handleRenameCategory(cat)}
                          >
                            <Check size={13} aria-hidden />
                          </button>
                          <button
                            type="button"
                            className={styles.catActionBtn}
                            title="取消"
                            onClick={() => setRenamingCategory(null)}
                          >
                            <X size={13} aria-hidden />
                          </button>
                        </span>
                      </span>
                    );
                  }
                  if (confirmDeleteCategory === cat) {
                    return (
                      <span key={cat} className={styles.confirmInline}>
                        <span>删除「{cat}」？（{catCount} 个工作流将转为未分类）</span>
                        <button
                          type="button"
                          className="button danger small"
                          disabled={saving}
                          onClick={() => void handleDeleteCategory(cat)}
                        >
                          确认删除
                        </button>
                        <button
                          type="button"
                          className="button ghost small"
                          disabled={saving}
                          onClick={() => setConfirmDeleteCategory(null)}
                        >
                          取消
                        </button>
                      </span>
                    );
                  }
                  return (
                    <span key={cat} className={styles.catTag}>
                      <span>{cat}</span>
                      <span className={styles.catTagCount}>{catCount}</span>
                      <button
                        type="button"
                        className={styles.catActionBtn}
                        title={`重命名 ${cat}`}
                        disabled={saving}
                        onClick={() => {
                          setConfirmDeleteCategory(null);
                          setRenamingCategory(cat);
                          setRenameDraft(cat);
                        }}
                      >
                        <Pencil size={12} aria-hidden />
                      </button>
                      <button
                        type="button"
                        className={styles.catActionBtn}
                        data-danger="true"
                        title={`删除 ${cat}`}
                        disabled={saving}
                        onClick={() => {
                          setRenamingCategory(null);
                          if (catCount === 0) {
                            void handleDeleteCategory(cat);
                          } else {
                            setConfirmDeleteCategory(cat);
                          }
                        }}
                      >
                        <Trash2 size={12} aria-hidden />
                      </button>
                    </span>
                  );
                })}
              </div>
            ) : (
              <p className="muted small" style={{ margin: 0 }}>
                还没有架构分类，可在上方输入架构名创建。
              </p>
            )}
          </section>

          {/* 筛选与快捷整理工具栏 */}
          <div className={styles.toolbar}>
            <div className={styles.toolbarRow}>
              <div className={styles.tabRow} role="tablist" aria-label="可见状态筛选">
                <button
                  type="button"
                  role="tab"
                  aria-selected={visibility === 'visible'}
                  className={styles.tabBtn}
                  data-active={visibility === 'visible' ? 'true' : undefined}
                  onClick={() => {
                    setVisibility('visible');
                    setSelectedKeys({});
                  }}
                >
                  显示中（{counts.totalVisible}）
                </button>
                <button
                  type="button"
                  role="tab"
                  aria-selected={visibility === 'hidden'}
                  className={styles.tabBtn}
                  data-active={visibility === 'hidden' ? 'true' : undefined}
                  onClick={() => {
                    setVisibility('hidden');
                    setSelectedKeys({});
                  }}
                >
                  已隐藏（{counts.hiddenCount}）
                </button>
                <button
                  type="button"
                  role="tab"
                  aria-selected={visibility === 'all'}
                  className={styles.tabBtn}
                  data-active={visibility === 'all' ? 'true' : undefined}
                  onClick={() => {
                    setVisibility('all');
                    setSelectedKeys({});
                  }}
                >
                  全部（{counts.totalAll}）
                </button>
              </div>

              <select
                className={styles.filterSelect}
                aria-label="按架构筛选"
                value={categoryFilter}
                onChange={(e) => {
                  setCategoryFilter(e.target.value);
                  setSelectedKeys({});
                }}
              >
                <option value="__all__">全部架构</option>
                <option value="__favorites__">★ 常用（{counts.favoriteCount}）</option>
                <option value="__uncategorized__">未分类（{counts.uncategorizedCount}）</option>
                {categories.map((cat) => (
                  <option key={cat} value={cat}>
                    {cat}（{counts.byCategory[cat] || 0}）
                  </option>
                ))}
              </select>

              <div className={styles.searchWrap}>
                <Search size={14} className={styles.searchIcon} aria-hidden />
                <input
                  type="text"
                  className={styles.searchInput}
                  value={query}
                  placeholder="搜索工作流名称…"
                  onChange={(e) => setQuery(e.target.value)}
                />
                {query && (
                  <button
                    type="button"
                    className={styles.clearSearchBtn}
                    aria-label="清空搜索"
                    onClick={() => setQuery('')}
                  >
                    <X size={13} aria-hidden />
                  </button>
                )}
              </div>
            </div>

            <div className={styles.toolbarRow}>
              <button
                type="button"
                className="button ghost small"
                disabled={saving || filteredWorkflows.length === 0}
                onClick={handleSelectBackups}
              >
                勾选备份 / 测试项
              </button>
              <button
                type="button"
                className="button ghost small"
                disabled={saving || categories.length === 0 || uncategorizedCount === 0}
                title="仅对未分类的工作流按名称匹配现有架构，不会覆盖已手动分类的工作流"
                onClick={() => void handleAutoMatchUncategorized()}
              >
                <Sparkles size={13} aria-hidden /> 按名称匹配未分类
              </button>
            </div>

            {selectedItems.length > 0 && (
              <div className={styles.batchBar}>
                <span className={styles.batchCount}>已选 {selectedItems.length} 项</span>
                <select
                  className={styles.filterSelect}
                  aria-label="批量设置架构分类"
                  value={batchCategory}
                  onChange={(e) => setBatchCategory(e.target.value)}
                >
                  <option value="__choose__">设为架构…</option>
                  {categories.map((cat) => (
                    <option key={cat} value={cat}>{cat}</option>
                  ))}
                  <option value="__clear__">清除分类（未分类）</option>
                </select>
                <button
                  type="button"
                  className="button secondary small"
                  disabled={saving || batchCategory === '__choose__'}
                  onClick={() => void handleBatchApplyCategory()}
                >
                  应用分类
                </button>
                <button
                  type="button"
                  className="button secondary small"
                  disabled={saving}
                  onClick={() =>
                    void updateItems(
                      selectedItems.map((i) => ({ source: i.source, path: i.path, hidden: true })),
                      `已隐藏 ${selectedItems.length} 个工作流`,
                      true,
                    )
                  }
                >
                  <EyeOff size={13} aria-hidden /> 批量隐藏
                </button>
                <button
                  type="button"
                  className="button secondary small"
                  disabled={saving}
                  onClick={() =>
                    void updateItems(
                      selectedItems.map((i) => ({ source: i.source, path: i.path, hidden: false })),
                      `已恢复显示 ${selectedItems.length} 个工作流`,
                      true,
                    )
                  }
                >
                  <Eye size={13} aria-hidden /> 恢复显示
                </button>
                <button
                  type="button"
                  className="button ghost small"
                  disabled={saving}
                  onClick={() =>
                    void updateItems(
                      selectedItems.map((i) => ({ source: i.source, path: i.path, favorite: true })),
                      `已将 ${selectedItems.length} 个工作流标为常用`,
                      true,
                    )
                  }
                >
                  <Star size={13} aria-hidden /> 标为常用
                </button>
                <button
                  type="button"
                  className="button ghost small"
                  disabled={saving}
                  onClick={() =>
                    void updateItems(
                      selectedItems.map((i) => ({ source: i.source, path: i.path, favorite: false })),
                      `已取消 ${selectedItems.length} 个工作流的常用标记`,
                      true,
                    )
                  }
                >
                  取消常用
                </button>
              </div>
            )}
          </div>

          {/* 工作流列表 */}
          <div className={styles.listWrap}>
            <div className={styles.listHead}>
              <label className={styles.selectAllLabel}>
                <input
                  type="checkbox"
                  checked={allFilteredSelected}
                  disabled={filteredWorkflows.length === 0}
                  onChange={(e) => {
                    if (e.target.checked) {
                      const next: Record<string, boolean> = {};
                      for (const item of filteredWorkflows) next[workflowItemKey(item)] = true;
                      setSelectedKeys(next);
                    } else {
                      setSelectedKeys({});
                    }
                  }}
                />
                <span>
                  {allFilteredSelected ? '取消全选' : '全选当前列表'}（{filteredWorkflows.length}）
                </span>
              </label>
              <span>架构 / 常用 / 隐藏即时生效</span>
            </div>

            {filteredWorkflows.length === 0 ? (
              <div className={styles.emptyList}>
                当前筛选条件下没有工作流。
              </div>
            ) : (
              <div className={styles.listScroll}>
                {filteredWorkflows.map((item) => {
                  const key = workflowItemKey(item);
                  const checked = Boolean(selectedKeys[key]);
                  return (
                    <div key={key} className={styles.row} data-hidden={item.hidden ? 'true' : undefined}>
                      <input
                        type="checkbox"
                        className={styles.rowCheck}
                        checked={checked}
                        aria-label={`选择 ${item.path}`}
                        onChange={(e) =>
                          setSelectedKeys((cur) => ({ ...cur, [key]: e.target.checked }))
                        }
                      />
                      <div className={styles.rowMain}>
                        <div className={styles.rowTitleLine}>
                          {item.source === 'warmup' && <span className={styles.apiBadge}>API</span>}
                          <span className={styles.rowName}>{item.path}</span>
                          {item.hidden && <span className={styles.hiddenBadge}>预热已隐藏</span>}
                        </div>
                        <div className={styles.rowMeta}>
                          <span>{formatRelativePreparedAt(item.last_prepared_at)}</span>
                          <span>·</span>
                          <span>{formatKiB(item.size)}</span>
                        </div>
                      </div>
                      <div className={styles.rowControls}>
                        <select
                          className={styles.rowCatSelect}
                          aria-label={`${item.path} 的架构分类`}
                          value={item.category || ''}
                          disabled={saving}
                          onChange={(e) => {
                            const nextCat = e.target.value || null;
                            void updateItems([{ source: item.source, path: item.path, category: nextCat }]);
                          }}
                        >
                          <option value="">未分类</option>
                          {categories.map((cat) => (
                            <option key={cat} value={cat}>{cat}</option>
                          ))}
                        </select>
                        <button
                          type="button"
                          className={styles.iconBtn}
                          data-active={item.favorite ? 'true' : undefined}
                          title={item.favorite ? '取消常用' : '标为常用'}
                          aria-label={item.favorite ? `取消常用 ${item.path}` : `标为常用 ${item.path}`}
                          disabled={saving}
                          onClick={() =>
                            void updateItems([
                              { source: item.source, path: item.path, favorite: !item.favorite },
                            ])
                          }
                        >
                          <Star size={14} fill={item.favorite ? 'currentColor' : 'none'} aria-hidden />
                        </button>
                        <button
                          type="button"
                          className={styles.iconBtn}
                          data-hidden={item.hidden ? 'true' : undefined}
                          title={item.hidden ? '在预热列表中恢复显示' : '在预热列表中隐藏'}
                          aria-label={item.hidden ? `恢复显示 ${item.path}` : `隐藏 ${item.path}`}
                          disabled={saving}
                          onClick={() =>
                            void updateItems([
                              { source: item.source, path: item.path, hidden: !item.hidden },
                            ])
                          }
                        >
                          {item.hidden ? <EyeOff size={14} aria-hidden /> : <Eye size={14} aria-hidden />}
                        </button>
                      </div>
                    </div>
                  );
                })}
              </div>
            )}
          </div>
        </div>
      </div>
    </dialog>
  );
}
