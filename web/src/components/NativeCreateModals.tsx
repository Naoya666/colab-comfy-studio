import { useMemo, useState } from 'react';
import {
  Check,
  Loader2,
  Search,
  SlidersHorizontal,
  Star,
  Workflow,
  X,
} from 'lucide-react';
import { apiMessage } from '../lib/gpu-api';
import { useBodyScrollLock } from '../lib/modal-scroll-lock';
import type { WorkspaceWorkflowItem } from '../lib/native-workspace';
import {
  nativeCoverInitial,
  nativeCoverTone,
  nativeWorkflowCoverUrl,
  nativeWorkflowPrefSource,
  nativeWorkflowTitle,
  patchNativeWorkflowPrefs,
} from '../lib/native-workflows-api';
import type {
  NativeAvailableInput,
  NativeCustomFormFieldSpec,
} from '../lib/native-create-api';
import orgStyles from './WorkflowOrganizer.module.css';
import styles from '../gpu.module.css';

/* ────────────────────── 1. Workflow Picker Modal for Quick Create ────────────────────── */

export function NativeCreateWorkflowPickerModal({
  workflows,
  categories,
  selectedKey,
  onSelect,
  onClose,
}: {
  workflows: WorkspaceWorkflowItem[];
  categories: string[];
  selectedKey: string;
  onSelect: (wf: WorkspaceWorkflowItem) => void;
  onClose: () => void;
}) {
  useBodyScrollLock(true);

  const [query, setQuery] = useState('');
  const [catFilter, setCatFilter] = useState<string>('__all__');
  const [modeFilter, setModeFilter] = useState<'all' | 'runnable' | 'canvas_only'>('all');
  const [brokenCovers, setBrokenCovers] = useState<Set<string>>(() => new Set());

  const isRunnableWf = (wf: WorkspaceWorkflowItem) =>
    wf.source === 'warmup' || Boolean(wf.bound_api_exists) || Boolean(wf.api_runnable);

  const visibleWorkflows = useMemo(
    () => workflows.filter((w) => !w.hidden && (w.source === 'warmup' || w.source === 'comfy') && !(w.source === 'warmup' && w.bound_to_canvas_path)),
    [workflows],
  );

  const visibleCategories = useMemo(() => {
    const used = new Set<string>();
    for (const wf of visibleWorkflows) {
      if (wf.category) used.add(wf.category);
    }
    const ordered: string[] = [];
    for (const cat of categories) {
      if (used.has(cat)) {
        ordered.push(cat);
        used.delete(cat);
      }
    }
    for (const extra of used) {
      ordered.push(extra);
    }
    return ordered;
  }, [categories, visibleWorkflows]);

  const effectiveCatFilter =
    catFilter !== '__all__' && catFilter !== '__favorites__' && catFilter !== '__uncategorized__' && !visibleCategories.includes(catFilter)
      ? '__all__'
      : catFilter;

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    return visibleWorkflows
      .filter((wf) => {
        if (modeFilter === 'runnable' && !isRunnableWf(wf)) return false;
        if (modeFilter === 'canvas_only' && isRunnableWf(wf)) return false;
        if (effectiveCatFilter === '__favorites__' && !wf.favorite) return false;
        if (effectiveCatFilter === '__uncategorized__' && wf.category) return false;
        if (
          effectiveCatFilter !== '__all__' &&
          effectiveCatFilter !== '__favorites__' &&
          effectiveCatFilter !== '__uncategorized__' &&
          wf.category !== effectiveCatFilter
        ) {
          return false;
        }
        if (q) {
          const hay = `${nativeWorkflowTitle(wf)} ${wf.path} ${wf.category || ''} ${wf.description || ''}`.toLowerCase();
          if (!hay.includes(q)) return false;
        }
        return true;
      })
      .sort((a, b) => {
        // Prioritize runnable (bound canvas or pure API) first, then favorites, then recent prep
        const runDiff = (isRunnableWf(a) ? 0 : 1) - (isRunnableWf(b) ? 0 : 1);
        if (runDiff !== 0) return runDiff;
        const favDiff = (b.favorite ? 1 : 0) - (a.favorite ? 1 : 0);
        if (favDiff !== 0) return favDiff;
        return (b.last_prepared_at || 0) - (a.last_prepared_at || 0) || nativeWorkflowTitle(a).localeCompare(nativeWorkflowTitle(b));
      });
  }, [visibleWorkflows, modeFilter, effectiveCatFilter, query]);

  const runnableCount = visibleWorkflows.filter(isRunnableWf).length;
  const canvasOnlyCount = visibleWorkflows.length - runnableCount;

  return (
    <div className={styles.dialogBackdrop} role="presentation" onClick={onClose}>
      <section
        className={orgStyles.pickerDialog}
        role="dialog"
        aria-modal="true"
        aria-label="选择原生工作流"
        onClick={(e) => e.stopPropagation()}
      >
        <div className={orgStyles.pickerHead}>
          <div className={orgStyles.pickerHeadTitle}>
            <Workflow size={17} aria-hidden />
            <h2>选择原生工作流</h2>
            <span className="muted small">已绑定 API 的画布与纯 API 工作流均可直接在此创作</span>
          </div>
          <button type="button" className="iconButton" aria-label="关闭" onClick={onClose}>
            <X size={16} aria-hidden />
          </button>
        </div>

        <div className={orgStyles.toolbar}>
          <div className={orgStyles.searchWrap}>
            <Search size={15} className={orgStyles.searchIcon} aria-hidden />
            <input
              type="text"
              className={orgStyles.searchInput}
              placeholder="搜索工作流名称、路径或分类…"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
            />
            {query && (
              <button type="button" className={orgStyles.searchClear} aria-label="清空" onClick={() => setQuery('')}>
                <X size={13} aria-hidden />
              </button>
            )}
          </div>

          <div className={orgStyles.viewToggle} role="group" aria-label="形态筛选">
            <button type="button" data-active={modeFilter === 'all'} onClick={() => setModeFilter('all')}>
              全部 ({visibleWorkflows.length})
            </button>
            <button type="button" data-active={modeFilter === 'runnable'} onClick={() => setModeFilter('runnable')}>
              可创作 ({runnableCount})
            </button>
            {canvasOnlyCount > 0 && (
              <button type="button" data-active={modeFilter === 'canvas_only'} onClick={() => setModeFilter('canvas_only')}>
                仅画布 ({canvasOnlyCount})
              </button>
            )}
          </div>
        </div>

        <div className={orgStyles.familyBar}>
          <button type="button" className={orgStyles.familyChip} data-active={effectiveCatFilter === '__all__'} onClick={() => setCatFilter('__all__')}>
            全部
          </button>
          <button type="button" className={orgStyles.familyChip} data-active={effectiveCatFilter === '__favorites__'} onClick={() => setCatFilter('__favorites__')}>
            <Star size={12} aria-hidden />收藏
          </button>
          {visibleCategories.map((cat) => (
            <button key={cat} type="button" className={orgStyles.familyChip} data-active={effectiveCatFilter === cat} onClick={() => setCatFilter(cat)}>
              {cat}
            </button>
          ))}
        </div>

        <div className={orgStyles.pickerBody}>
          {filtered.length === 0 ? (
            <p className="muted small" style={{ textAlign: 'center', padding: '24px 0' }}>
              没有找到匹配的工作流。你可以前往「资产 → 工作流」导入 ComfyUI API 格式工作流（`.json` 或出图 `.png`）。
            </p>
          ) : (
            <div className={orgStyles.cardGrid}>
              {filtered.map((wf) => {
                const key = `${wf.source}:${wf.path}`;
                const title = nativeWorkflowTitle(wf);
                const coverUrl = wf.cover_asset_id && !brokenCovers.has(wf.cover_asset_id)
                  ? nativeWorkflowCoverUrl(wf.cover_asset_id, true)
                  : null;
                const active = key === selectedKey;
                return (
                  <button
                    key={key}
                    type="button"
                    className={orgStyles.wfTile}
                    data-on={active}
                    style={{ textAlign: 'left', cursor: 'pointer' }}
                    onClick={() => onSelect(wf)}
                  >
                    <div className={orgStyles.wfTileRow} style={{ alignItems: 'center' }}>
                      <div className={orgStyles.coverBox}>
                        {coverUrl ? (
                          <img
                            src={coverUrl}
                            alt=""
                            loading="lazy"
                            onError={() => {
                              if (wf.cover_asset_id) {
                                setBrokenCovers((prev) => new Set(prev).add(wf.cover_asset_id!));
                              }
                            }}
                          />
                        ) : (
                          <div className={orgStyles.coverFallback} data-tone={nativeCoverTone(wf.category, wf.path)}>
                            {nativeCoverInitial(title, wf.category)}
                          </div>
                        )}
                      </div>
                      <div className={orgStyles.wfInfo}>
                        <div className={orgStyles.wfTitleRow}>
                          <span className={orgStyles.wfTitle}>{title}</span>
                          {wf.favorite && <Star size={12} fill="#eab308" color="#eab308" aria-hidden />}
                        </div>
                        {wf.description && <span className={orgStyles.wfSummary}>{wf.description}</span>}
                        <span className={orgStyles.wfKeyLine}>{wf.path}</span>
                        <div className={orgStyles.wfMetaLine}>
                          <span className={orgStyles.miniBadge} data-tone={isRunnableWf(wf) ? 'active' : undefined}>
                            {wf.source === 'warmup' ? '纯 API' : wf.bound_api_exists ? 'API 已就绪' : '仅画布'}
                          </span>
                          {wf.category && <span className={orgStyles.miniBadge}>{wf.category}</span>}
                          <span className={orgStyles.miniBadge}>{wf.node_count} 节点</span>
                        </div>
                      </div>
                      {active && <Check size={16} aria-hidden />}
                    </div>
                  </button>
                );
              })}
            </div>
          )}
        </div>
      </section>
    </div>
  );
}

/* ────────────────────── 2. Custom Pinned Form Fields Modal ────────────────────── */

export function NativeCreateFieldCustomizerModal({
  source,
  path,
  availableInputs,
  customFields,
  onClose,
  onSaved,
}: {
  source: 'comfy' | 'warmup';
  path: string;
  availableInputs: NativeAvailableInput[];
  customFields: NativeCustomFormFieldSpec[];
  onClose: () => void;
  onSaved: () => void;
}) {
  useBodyScrollLock(true);

  const [query, setQuery] = useState('');
  const [catFilter, setCatFilter] = useState<'all' | 'param' | 'model'>('all');
  const [selected, setSelected] = useState<Map<string, NativeCustomFormFieldSpec>>(() => {
    const map = new Map<string, NativeCustomFormFieldSpec>();
    for (const f of customFields) {
      map.set(`${f.node_id}:${f.input_name}`, { ...f });
    }
    return map;
  });
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState('');

  const modelCount = useMemo(
    () => availableInputs.filter((inp) => inp.category === 'model').length,
    [availableInputs],
  );

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    return availableInputs.filter((inp) => {
      if (catFilter === 'model' && inp.category !== 'model') return false;
      if (catFilter === 'param' && inp.category === 'model') return false;
      if (!q) return true;
      return `${inp.node_title} ${inp.class_type} ${inp.input_name} ${inp.node_id}`.toLowerCase().includes(q);
    });
  }, [availableInputs, catFilter, query]);

  function toggleInput(inp: NativeAvailableInput) {
    const key = `${inp.node_id}:${inp.input_name}`;
    setSelected((prev) => {
      const next = new Map(prev);
      if (next.has(key)) {
        next.delete(key);
      } else if (next.size < 32) {
        next.set(key, {
          node_id: inp.node_id,
          input_name: inp.input_name,
          label: `${inp.node_title} · ${inp.input_name}`,
          kind: inp.kind,
        });
      }
      return next;
    });
  }

  function updateLabel(key: string, label: string) {
    setSelected((prev) => {
      const curr = prev.get(key);
      if (!curr) return prev;
      const next = new Map(prev);
      next.set(key, { ...curr, label });
      return next;
    });
  }

  async function handleSave() {
    if (saving) return;
    setSaving(true);
    setError('');
    try {
      await patchNativeWorkflowPrefs({
        items: [
          {
            source: nativeWorkflowPrefSource(source),
            path,
            form_fields: [...selected.values()],
          },
        ],
      });
      onSaved();
    } catch (cause) {
      setError(apiMessage(cause));
    } finally {
      setSaving(false);
    }
  }

  return (
    <div className={styles.dialogBackdrop} role="presentation" onClick={onClose}>
      <section
        className={orgStyles.pickerDialog}
        style={{ maxWidth: 660 }}
        role="dialog"
        aria-modal="true"
        aria-label="自定义暴露表单字段"
        onClick={(e) => e.stopPropagation()}
      >
        <div className={orgStyles.pickerHead}>
          <div className={orgStyles.pickerHeadTitle}>
            <SlidersHorizontal size={16} aria-hidden />
            <h2>自定义表单字段</h2>
            <span className="muted small">已固定 {selected.size} / 32 个额外节点参数</span>
          </div>
          <button type="button" className="iconButton" aria-label="关闭" onClick={onClose}>
            <X size={16} aria-hidden />
          </button>
        </div>

        <p className="muted small" style={{ margin: 0 }}>
          核心字段（提示词、分辨率、步数、CFG、Seed、参考图、LoRA 权重、视频帧数/FPS）已自动提取；你可以在下方额外勾选任意节点参数（含模型 / LoRA / VAE 切换）固定到创作表单中。
        </p>

        <div className={orgStyles.toolbar}>
          <div className={orgStyles.searchWrap}>
            <Search size={14} className={orgStyles.searchIcon} aria-hidden />
            <input
              type="text"
              className={orgStyles.searchInput}
              placeholder="按节点名、节点类型或字段名筛选…"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
            />
            {query && (
              <button type="button" className={orgStyles.searchClear} aria-label="清空" onClick={() => setQuery('')}>
                <X size={13} aria-hidden />
              </button>
            )}
          </div>
          {modelCount > 0 && (
            <div className={orgStyles.viewToggle} role="group" aria-label="字段类型筛选">
              <button type="button" data-active={catFilter === 'all'} onClick={() => setCatFilter('all')}>
                全部 ({availableInputs.length})
              </button>
              <button type="button" data-active={catFilter === 'param'} onClick={() => setCatFilter('param')}>
                节点参数
              </button>
              <button type="button" data-active={catFilter === 'model'} onClick={() => setCatFilter('model')}>
                模型 / LoRA ({modelCount})
              </button>
            </div>
          )}
        </div>

        <div className={orgStyles.pickerBody}>
          <div className={orgStyles.listStack}>
            {filtered.map((inp) => {
              const key = `${inp.node_id}:${inp.input_name}`;
              const spec = selected.get(key);
              const isChecked = Boolean(spec);
              const autoExposed = inp.already_exposed && !isChecked;
              return (
                <div key={key} className={orgStyles.familyRow} style={{ flexDirection: 'column', alignItems: 'stretch', gap: 6 }}>
                  <label style={{ display: 'flex', alignItems: 'center', gap: 8, cursor: autoExposed ? 'default' : 'pointer' }}>
                    <input
                      type="checkbox"
                      checked={isChecked || autoExposed}
                      disabled={autoExposed}
                      onChange={() => toggleInput(inp)}
                    />
                    <span style={{ flex: 1, minWidth: 0, fontSize: '0.84rem' }}>
                      <strong>#{inp.node_id} {inp.node_title}</strong> · <code>{inp.input_name}</code>
                    </span>
                    {autoExposed ? (
                      <span className={orgStyles.miniBadge}>已自动提取</span>
                    ) : inp.category === 'model' ? (
                      <span className={orgStyles.miniBadge} data-tone="active">
                        {inp.options?.length ? `模型下拉 (${inp.options.length})` : '模型'}
                      </span>
                    ) : (
                      <span className={orgStyles.miniBadge}>
                        {inp.options?.length ? `下拉 (${inp.options.length})` : inp.kind}
                      </span>
                    )}
                    <span className="muted small" style={{ maxWidth: 140, overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
                      默认：{String(inp.default)}
                    </span>
                  </label>
                  {isChecked && spec && (
                    <input
                      type="text"
                      maxLength={80}
                      placeholder="自定义表单显示名称"
                      value={spec.label || ''}
                      onChange={(e) => updateLabel(key, e.target.value)}
                      style={{ fontSize: '0.8rem', minHeight: 30 }}
                    />
                  )}
                </div>
              );
            })}
          </div>
        </div>

        {error && <p className="status error" role="alert">{error}</p>}

        <div className="actions" style={{ justifyContent: 'flex-end', flexShrink: 0 }}>
          <button type="button" className="button secondary" disabled={saving} onClick={onClose}>取消</button>
          <button type="button" className="button" disabled={saving} onClick={() => void handleSave()}>
            {saving ? <><Loader2 size={14} className={styles.spin} aria-hidden />保存中…</> : '保存表单配置'}
          </button>
        </div>
      </section>
    </div>
  );
}
