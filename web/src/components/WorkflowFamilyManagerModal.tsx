import { useMemo, useState } from 'react';
import { ArrowDown, ArrowUp, Check, FolderPlus, Pencil, Sparkles, Trash2, X } from 'lucide-react';
import type { CreationWorkflowPrefs, CreationWorkflowPrefsPatch, GpuWorkflow } from '../lib/gpu-api';
import { inferWorkflowFamily, resolveWorkflowFamily } from '../lib/creation-workflow-prefs';
import styles from '../gpu.module.css';
import orgStyles from './WorkflowOrganizer.module.css';

export interface WorkflowFamilyManagerModalProps {
  open: boolean;
  prefs: CreationWorkflowPrefs;
  workflows: GpuWorkflow[];
  onPatchPrefs: (patch: CreationWorkflowPrefsPatch, successMsg?: string) => Promise<void>;
  onClose: () => void;
}

export function WorkflowFamilyManagerModal({
  open,
  prefs,
  workflows,
  onPatchPrefs,
  onClose,
}: WorkflowFamilyManagerModalProps) {
  const [newName, setNewName] = useState('');
  const [editing, setEditing] = useState<string | null>(null);
  const [editValue, setEditValue] = useState('');
  const [busy, setBusy] = useState(false);

  // Deduplicate workflows by workflow_key (pick active or newest version)
  const uniqueWorkflows = useMemo(() => {
    const map = new Map<string, GpuWorkflow>();
    for (const wf of workflows) {
      const prev = map.get(wf.workflow_key);
      if (!prev || (!prev.active && wf.active)) {
        map.set(wf.workflow_key, wf);
      }
    }
    return [...map.values()];
  }, [workflows]);

  const counts = useMemo(() => {
    const map = new Map<string, number>();
    for (const wf of uniqueWorkflows) {
      const { family } = resolveWorkflowFamily(wf, prefs);
      if (family) map.set(family, (map.get(family) || 0) + 1);
    }
    return map;
  }, [uniqueWorkflows, prefs]);

  const autoAssignable = useMemo(() => {
    const list: Array<{ workflow_key: string; family: string }> = [];
    for (const wf of uniqueWorkflows) {
      if (prefs.items[wf.workflow_key]?.family) continue;
      const inferred = inferWorkflowFamily(wf, prefs.families);
      if (inferred) {
        list.push({ workflow_key: wf.workflow_key, family: inferred });
      }
    }
    return list;
  }, [uniqueWorkflows, prefs]);

  if (!open) return null;

  async function run(patch: CreationWorkflowPrefsPatch, msg?: string) {
    if (busy) return;
    setBusy(true);
    try {
      await onPatchPrefs(patch, msg);
    } finally {
      setBusy(false);
    }
  }

  async function handleAdd() {
    const trimmed = newName.trim();
    if (!trimmed) return;
    await run({ add_family: trimmed }, `已新增底模家族「${trimmed}」`);
    setNewName('');
  }

  async function handleRename(from: string) {
    const to = editValue.trim();
    if (!to || to === from) {
      setEditing(null);
      return;
    }
    await run({ rename_family: { from, to } }, `已将「${from}」重命名为「${to}」`);
    setEditing(null);
  }

  async function handleMove(index: number, delta: -1 | 1) {
    const target = index + delta;
    if (target < 0 || target >= prefs.families.length) return;
    const next = [...prefs.families];
    const [moved] = next.splice(index, 1);
    next.splice(target, 0, moved);
    await run({ reorder_families: next });
  }

  async function handleDelete(name: string) {
    await run(
      { delete_family: name },
      `已删除底模家族「${name}」（不会删除任何工作流）`,
    );
  }

  async function handleAutoClassify() {
    if (!autoAssignable.length) return;
    await run(
      { items: autoAssignable },
      `已自动归类 ${autoAssignable.length} 个工作流到对应底模家族`,
    );
  }

  return (
    <div className={styles.dialogBackdrop} role="presentation" onClick={onClose}>
      <section
        className={orgStyles.subDialog}
        role="dialog"
        aria-modal="true"
        aria-label="管理底模家族"
        onClick={(e) => e.stopPropagation()}
      >
        <div className={styles.cardHead}>
          <h2>管理底模家族</h2>
          <button className={styles.iconGhost} type="button" aria-label="关闭" onClick={onClose}>
            <X size={18} strokeWidth={1.6} aria-hidden />
          </button>
        </div>
        <p className="muted small">
          用于给创作模式工作流分组（单选主底模家族）。删除或改名只影响分类标签，不会改动工作流本身或酒馆 API。
        </p>

        <div className={styles.inlineForm}>
          <input
            aria-label="新增底模家族名称"
            placeholder="新增底模家族，例如：SD3.5 / Wan / Hunyuan…"
            value={newName}
            maxLength={48}
            disabled={busy}
            onChange={(e) => setNewName(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === 'Enter') {
                e.preventDefault();
                void handleAdd();
              }
            }}
          />
          <button
            type="button"
            className="button small"
            disabled={busy || !newName.trim()}
            onClick={() => void handleAdd()}
          >
            <FolderPlus size={14} aria-hidden />
            新增
          </button>
        </div>

        {autoAssignable.length > 0 && (
          <button
            type="button"
            className="button secondary small"
            disabled={busy}
            onClick={() => void handleAutoClassify()}
          >
            <Sparkles size={14} aria-hidden />
            一键固化自动归类（{autoAssignable.length} 个未手动分类的工作流）
          </button>
        )}

        <div className={orgStyles.formStack}>
          {prefs.families.map((name, index) => (
            <div key={name} className={orgStyles.familyRow}>
              {editing === name ? (
                <>
                  <input
                    aria-label={`重命名 ${name}`}
                    value={editValue}
                    maxLength={48}
                    autoFocus
                    onChange={(e) => setEditValue(e.target.value)}
                    onKeyDown={(e) => {
                      if (e.key === 'Enter') {
                        e.preventDefault();
                        void handleRename(name);
                      } else if (e.key === 'Escape') {
                        setEditing(null);
                      }
                    }}
                  />
                  <button
                    type="button"
                    className={orgStyles.iconBtn}
                    aria-label="保存名称"
                    disabled={busy}
                    onClick={() => void handleRename(name)}
                  >
                    <Check size={15} aria-hidden />
                  </button>
                  <button
                    type="button"
                    className={orgStyles.iconBtn}
                    aria-label="取消重命名"
                    onClick={() => setEditing(null)}
                  >
                    <X size={15} aria-hidden />
                  </button>
                </>
              ) : (
                <>
                  <span className={orgStyles.familyRowName}>
                    <span>{name}</span>
                    <span className={orgStyles.miniBadge}>{counts.get(name) || 0}</span>
                  </span>
                  <button
                    type="button"
                    className={orgStyles.iconBtn}
                    aria-label={`上移 ${name}`}
                    title="上移"
                    disabled={busy || index === 0}
                    onClick={() => void handleMove(index, -1)}
                  >
                    <ArrowUp size={14} aria-hidden />
                  </button>
                  <button
                    type="button"
                    className={orgStyles.iconBtn}
                    aria-label={`下移 ${name}`}
                    title="下移"
                    disabled={busy || index === prefs.families.length - 1}
                    onClick={() => void handleMove(index, 1)}
                  >
                    <ArrowDown size={14} aria-hidden />
                  </button>
                  <button
                    type="button"
                    className={orgStyles.iconBtn}
                    aria-label={`重命名 ${name}`}
                    title="重命名"
                    disabled={busy}
                    onClick={() => {
                      setEditing(name);
                      setEditValue(name);
                    }}
                  >
                    <Pencil size={14} aria-hidden />
                  </button>
                  <button
                    type="button"
                    className={orgStyles.iconBtn}
                    aria-label={`删除 ${name}`}
                    title="删除分类"
                    disabled={busy}
                    onClick={() => void handleDelete(name)}
                  >
                    <Trash2 size={14} aria-hidden />
                  </button>
                </>
              )}
            </div>
          ))}
          {prefs.families.length === 0 && (
            <p className="muted small">还没有底模家族，在上方输入名称即可新增。</p>
          )}
        </div>
      </section>
    </div>
  );
}
