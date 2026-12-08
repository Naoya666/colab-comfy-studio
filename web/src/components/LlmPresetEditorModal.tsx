import { useEffect, useRef, useState } from 'react';
import { createPortal } from 'react-dom';
import {
  ArrowDown,
  ArrowUp,
  Copy,
  Download,
  Eye,
  Lock,
  Plus,
  Save,
  Trash2,
  Upload,
  X,
} from 'lucide-react';
import { apiMessage } from '../lib/gpu-api';
import { useBodyScrollLock } from '../lib/modal-scroll-lock';
import {
  createLlmPreset,
  deleteLlmPreset,
  dryRunLlmPreset,
  exportLlmPresets,
  importLlmPresets,
  updateLlmPreset,
  type LlmDryRunResult,
  type LlmMessageBlock,
  type LlmMessageRole,
  type LlmOutputMode,
  type LlmPreset,
  type LlmPresetScope,
  type LlmProvider,
} from '../lib/llm-api';
import styles from '../gpu.module.css';
import llmStyles from './LlmAssistant.module.css';

const CREATION_MACROS = [
  '{{workflow_context}}',
  '{{workflow_models}}',
  '{{workflow_slots}}',
  '{{workflow_notes}}',
  '{{workflow_raw_json}}',
  '{{dialect}}',
  '{{dialect_guide}}',
  '{{lora_triggers}}',
  '{{fixed_prompts}}',
  '{{json_schema}}',
  '{{current_prompt}}',
  '{{current_negative_prompt}}',
  '{{attached_images_info}}',
  '{{user_input}}',
  '{{previous_positive}}',
  '{{previous_negative}}',
  '{{previous_json}}',
];

const REVERSE_MACROS = [
  '{{output_style}}',
  '{{output_style_instruction}}',
  '{{json_schema}}',
  '{{attached_images_info}}',
  '{{user_input}}',
];

function makeNewDraft(scope: LlmPresetScope = 'creation'): LlmPreset {
  return {
    id: '',
    name: '自定义提示词预设',
    description: '',
    scope,
    output_mode: scope === 'reverse' ? 'single' : 'auto',
    readonly: false,
    provider_id: null,
    model_override: null,
    sampling: {
      temperature: 0.7,
      top_p: 0.95,
      max_tokens: 2048,
      frequency_penalty: 0,
      presence_penalty: 0,
    },
    messages: [
      {
        id: 'blk_sys_1',
        name: '系统提示词',
        role: 'system',
        enabled: true,
        attach_images: false,
        content:
          scope === 'reverse'
            ? 'You are a vision prompt captioner.\nStyle: {{output_style}}\n{{output_style_instruction}}'
            : 'You are an expert prompt engineer.\n\n{{workflow_context}}',
      },
      {
        id: 'blk_user_1',
        name: '用户输入',
        role: 'user',
        enabled: true,
        attach_images: true,
        content: '{{user_input}}',
      },
    ],
    prefill_stitch: true,
    skip_prefill_if_unsupported: true,
    postprocess: {
      strip_think_tags: true,
      positive_tag: 'positive',
      negative_tag: 'negative',
      custom_extract_regex: '',
    },
  };
}

export interface LlmPresetEditorModalProps {
  open: boolean;
  presets: LlmPreset[];
  providers: LlmProvider[];
  initialPresetId?: string;
  defaultScope?: LlmPresetScope;
  contextSnapshot?: {
    project_id?: string | null;
    workflow_id?: string | null;
    params_snapshot?: Record<string, unknown>;
    current_prompt?: string;
    current_negative_prompt?: string;
    user_input?: string;
  };
  onPresetsChanged: (selectedId?: string) => Promise<void> | void;
  onClose: () => void;
}

export function LlmPresetEditorModal({
  open,
  presets,
  providers,
  initialPresetId,
  defaultScope = 'creation',
  contextSnapshot,
  onPresetsChanged,
  onClose,
}: LlmPresetEditorModalProps) {
  const [selectedId, setSelectedId] = useState<string>('');
  const [draft, setDraft] = useState<LlmPreset | null>(null);
  const [activeBlockIdx, setActiveBlockIdx] = useState<number>(0);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const [notice, setNotice] = useState('');
  const [dryRunBusy, setDryRunBusy] = useState(false);
  const [dryRunResult, setDryRunResult] = useState<LlmDryRunResult | null>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);
  const wasOpenRef = useRef(false);

  useBodyScrollLock(open);

  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape' && !busy) onClose();
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [open, busy, onClose]);

  useEffect(() => {
    if (!open) {
      wasOpenRef.current = false;
      return;
    }
    if (wasOpenRef.current) return;
    wasOpenRef.current = true;
    const found =
      presets.find((p) => p.id === initialPresetId)
      || presets.find((p) => p.scope === defaultScope)
      || presets[0]
      || null;
    if (found) {
      setSelectedId(found.id);
      setDraft(structuredClone(found));
    } else {
      setSelectedId('');
      setDraft(makeNewDraft(defaultScope));
    }
    setActiveBlockIdx(0);
    setError('');
    setNotice('');
    setDryRunResult(null);
  }, [open, initialPresetId, presets, defaultScope]);

  if (!open) return null;

  const creationPresets = presets.filter((p) => p.scope === 'creation');
  const reversePresets = presets.filter((p) => p.scope === 'reverse');
  const isReadonly = Boolean(draft?.readonly);
  const macros = draft?.scope === 'reverse' ? REVERSE_MACROS : CREATION_MACROS;

  function selectPreset(p: LlmPreset, opts?: { keepNotice?: boolean }) {
    setSelectedId(p.id);
    setDraft(structuredClone(p));
    setActiveBlockIdx(0);
    setError('');
    if (!opts?.keepNotice) setNotice('');
    setDryRunResult(null);
  }

  function handleDuplicateAsCustom() {
    if (!draft) return;
    const copy: LlmPreset = {
      ...structuredClone(draft),
      id: '',
      name: `${draft.name}（自定义）`,
      readonly: false,
      provider_id: null,
    };
    setSelectedId('');
    setDraft(copy);
    setNotice('已复制为自定义草稿，修改后点击「保存预设」即可落库。');
    setError('');
  }

  function handleNewPreset(opts?: { keepNotice?: boolean }) {
    setSelectedId('');
    setDraft(makeNewDraft(defaultScope));
    setActiveBlockIdx(0);
    setError('');
    if (!opts?.keepNotice) setNotice('');
    setDryRunResult(null);
  }

  function updateBlock(idx: number, patch: Partial<LlmMessageBlock>) {
    setDraft((prev) => {
      if (!prev) return prev;
      const next = prev.messages.map((blk, i) => {
        if (i !== idx) return blk;
        const merged = { ...blk, ...patch };
        if (merged.role !== 'user') merged.attach_images = false;
        return merged;
      });
      return { ...prev, messages: next };
    });
  }

  function moveBlock(idx: number, dir: -1 | 1) {
    setDraft((prev) => {
      if (!prev) return prev;
      const target = idx + dir;
      if (target < 0 || target >= prev.messages.length) return prev;
      const next = [...prev.messages];
      const [item] = next.splice(idx, 1);
      next.splice(target, 0, item);
      return { ...prev, messages: next };
    });
  }

  function addBlock(role: LlmMessageRole) {
    if (!draft) return;
    const newBlk: LlmMessageBlock = {
      id: `blk_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 6)}`,
      name: role === 'system' ? '系统块' : role === 'user' ? '用户块' : 'Assistant 块',
      role,
      enabled: true,
      attach_images: false,
      content: '',
    };
    const nextIdx = draft.messages.length;
    setDraft((prev) => (prev ? { ...prev, messages: [...prev.messages, newBlk] } : prev));
    setActiveBlockIdx(nextIdx);
  }

  function removeBlock(idx: number) {
    setDraft((prev) => {
      if (!prev || prev.messages.length <= 1) return prev;
      return { ...prev, messages: prev.messages.filter((_, i) => i !== idx) };
    });
  }

  function insertMacro(macro: string) {
    if (!draft || isReadonly) return;
    const idx = Math.min(activeBlockIdx, draft.messages.length - 1);
    const cur = draft.messages[idx];
    if (!cur) return;
    updateBlock(idx, { content: cur.content ? `${cur.content}\n${macro}` : macro });
  }

  async function handleSave() {
    if (!draft || isReadonly || busy) return;
    setBusy(true);
    setError('');
    setNotice('');
    try {
      const payload = {
        name: draft.name,
        description: draft.description,
        scope: draft.scope,
        output_mode: draft.output_mode,
        provider_id: draft.provider_id || null,
        model_override: draft.model_override || null,
        sampling: draft.sampling,
        messages: draft.messages,
        prefill_stitch: draft.prefill_stitch,
        skip_prefill_if_unsupported: draft.skip_prefill_if_unsupported,
        postprocess: draft.postprocess,
      };
      let saved: LlmPreset;
      if (draft.id) {
        saved = await updateLlmPreset(draft.id, payload);
        setNotice(`已更新预设「${saved.name}」。`);
      } else {
        saved = await createLlmPreset(payload);
        setNotice(`已新建预设「${saved.name}」。`);
      }
      setSelectedId(saved.id);
      setDraft(structuredClone(saved));
      await onPresetsChanged(saved.id);
    } catch (cause) {
      setError(apiMessage(cause));
    } finally {
      setBusy(false);
    }
  }

  async function handleDelete() {
    if (!draft || !draft.id || isReadonly || busy) return;
    if (!window.confirm(`确定删除自定义预设「${draft.name}」吗？`)) return;
    setBusy(true);
    setError('');
    try {
      const deletedName = draft.name;
      const deletedId = draft.id;
      await deleteLlmPreset(deletedId);
      await onPresetsChanged();
      const fallback = presets.find((p) => p.id !== deletedId);
      if (fallback) selectPreset(fallback, { keepNotice: true });
      else handleNewPreset({ keepNotice: true });
      setNotice(`已删除预设「${deletedName}」。`);
    } catch (cause) {
      setError(apiMessage(cause));
    } finally {
      setBusy(false);
    }
  }

  async function handleDryRun() {
    if (!draft || dryRunBusy) return;
    setDryRunBusy(true);
    setError('');
    try {
      const res = await dryRunLlmPreset({
        preset: draft,
        project_id: contextSnapshot?.project_id,
        workflow_id: contextSnapshot?.workflow_id,
        params_snapshot: contextSnapshot?.params_snapshot,
        current_prompt: contextSnapshot?.current_prompt || '',
        current_negative_prompt: contextSnapshot?.current_negative_prompt || '',
        user_input: contextSnapshot?.user_input || '（示例用户输入：黄昏海边独行的红围巾旅人）',
      });
      setDryRunResult(res);
    } catch (cause) {
      setError(apiMessage(cause));
    } finally {
      setDryRunBusy(false);
    }
  }

  async function handleExport() {
    setError('');
    try {
      const bundle = await exportLlmPresets(draft?.id ? { preset_id: draft.id } : undefined);
      const blob = new Blob([JSON.stringify(bundle, null, 2)], { type: 'application/json' });
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = `ccs-llm-presets-${Date.now()}.json`;
      a.click();
      URL.revokeObjectURL(url);
      setNotice(`已导出 ${bundle.presets.length} 套预设 JSON（不含任何 API 密钥）。`);
    } catch (cause) {
      setError(apiMessage(cause));
    }
  }

  async function handleImportFile(file: File | null) {
    if (!file) return;
    setError('');
    setNotice('');
    try {
      const text = await file.text();
      const parsed = JSON.parse(text);
      const res = await importLlmPresets(parsed);
      await onPresetsChanged(res.imported[0]?.id);
      if (res.imported[0]) selectPreset(res.imported[0], { keepNotice: true });
      setNotice(`成功导入 ${res.count} 套预设。`);
    } catch (cause) {
      setError(cause instanceof SyntaxError ? '导入文件不是合法 JSON' : apiMessage(cause));
    }
  }

  const modalNode = (
    <div
      className={styles.dialogBackdrop}
      style={{ zIndex: 100 }}
      role="presentation"
      onClick={(e) => {
        e.stopPropagation();
        onClose();
      }}
    >
      <section
        className={llmStyles.editorModal}
        role="dialog"
        aria-modal="true"
        aria-label="提示词预设编排器"
        onClick={(e) => e.stopPropagation()}
      >
        <div className={llmStyles.drawerHeader}>
          <div className={llmStyles.drawerHeaderTitle}>
            <h2>提示词预设编排器（酒馆式消息块）</h2>
            <span className="pill">内置只读 + 自定义</span>
          </div>
          <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap', alignItems: 'center' }}>
            <button type="button" className="button secondary small" onClick={() => handleNewPreset()}>
              <Plus size={14} aria-hidden />新建
            </button>
            <button type="button" className="button secondary small" onClick={() => fileInputRef.current?.click()}>
              <Upload size={14} aria-hidden />导入 JSON
            </button>
            <input
              ref={fileInputRef}
              type="file"
              accept="application/json,.json"
              hidden
              onChange={(e) => {
                void handleImportFile(e.target.files?.[0] || null);
                e.currentTarget.value = '';
              }}
            />
            <button type="button" className="button secondary small" onClick={() => void handleExport()}>
              <Download size={14} aria-hidden />导出 JSON
            </button>
            <button type="button" className={styles.iconGhost} aria-label="关闭" onClick={onClose}>
              <X size={18} aria-hidden />
            </button>
          </div>
        </div>

        <div className={llmStyles.editorSplit}>
          {/* 左侧预设分组列表 */}
          <aside className={llmStyles.editorSidebar}>
            <div className="muted small" style={{ fontWeight: 600 }}>创作提示词助手（{creationPresets.length}）</div>
            {creationPresets.map((p) => (
              <button
                key={p.id}
                type="button"
                className={llmStyles.presetListBtn}
                data-active={selectedId === p.id}
                onClick={() => selectPreset(p)}
              >
                <span style={{ fontSize: 13, fontWeight: 500, display: 'flex', alignItems: 'center', gap: 4 }}>
                  {p.readonly && <Lock size={11} aria-hidden />}
                  {p.name}
                </span>
                <span className="muted" style={{ fontSize: 11 }}>{p.output_mode} · {p.messages.length} 块</span>
              </button>
            ))}

            <div className="muted small" style={{ fontWeight: 600, marginTop: 8 }}>视觉图片反推（{reversePresets.length}）</div>
            {reversePresets.map((p) => (
              <button
                key={p.id}
                type="button"
                className={llmStyles.presetListBtn}
                data-active={selectedId === p.id}
                onClick={() => selectPreset(p)}
              >
                <span style={{ fontSize: 13, fontWeight: 500, display: 'flex', alignItems: 'center', gap: 4 }}>
                  {p.readonly && <Lock size={11} aria-hidden />}
                  {p.name}
                </span>
                <span className="muted" style={{ fontSize: 11 }}>{p.messages.length} 块</span>
              </button>
            ))}
          </aside>

          {/* 右侧编辑器 */}
          <div className={llmStyles.editorMain}>
            {error && <p className="status error" role="alert">{error}</p>}
            {notice && <p className="status ok" role="status">{notice}</p>}

            {draft && (
              <>
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
                  <div className={llmStyles.targetBadges}>
                    {isReadonly ? (
                      <span className="pill"><Lock size={12} aria-hidden />内置只读模板</span>
                    ) : (
                      <span className="pill solid">{draft.id ? '自定义预设' : '新建草稿'}</span>
                    )}
                  </div>
                  <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
                    <button type="button" className="button secondary small" disabled={dryRunBusy} onClick={() => void handleDryRun()}>
                      <Eye size={14} aria-hidden />
                      {dryRunBusy ? '预览中…' : 'Dry-Run 预览'}
                    </button>
                    {isReadonly ? (
                      <button type="button" className="button small" onClick={handleDuplicateAsCustom}>
                        <Copy size={14} aria-hidden />复制为自定义魔改
                      </button>
                    ) : (
                      <>
                        {draft.id && (
                          <button type="button" className="button ghost small" disabled={busy} onClick={() => void handleDelete()}>
                            <Trash2 size={14} aria-hidden />删除
                          </button>
                        )}
                        <button type="button" className="button small" disabled={busy} onClick={() => void handleSave()}>
                          <Save size={14} aria-hidden />{busy ? '保存中…' : '保存预设'}
                        </button>
                      </>
                    )}
                  </div>
                </div>

                {/* 基础信息 */}
                <div className={llmStyles.settingsGrid2}>
                  <label className="field">
                    预设名称
                    <input
                      value={draft.name}
                      disabled={isReadonly}
                      maxLength={80}
                      onChange={(e) => setDraft((d) => (d ? { ...d, name: e.target.value } : d))}
                    />
                  </label>

                  <label className="field">
                    适用场景
                    <select
                      value={draft.scope}
                      disabled={isReadonly || Boolean(draft.id)}
                      onChange={(e) => setDraft((d) => (d ? { ...d, scope: e.target.value as LlmPresetScope } : d))}
                    >
                      <option value="creation">创作提示词助手</option>
                      <option value="reverse">视觉图片反推</option>
                    </select>
                  </label>

                  <label className="field">
                    输出解析模式
                    <select
                      value={draft.output_mode}
                      disabled={isReadonly}
                      onChange={(e) => setDraft((d) => (d ? { ...d, output_mode: e.target.value as LlmOutputMode } : d))}
                    >
                      <option value="auto">auto（随工作流有效槽位自动适配）</option>
                      <option value="single">single（仅正向）</option>
                      <option value="dual">dual（正向 + 负向双字段）</option>
                      <option value="workflow_json">workflow_json（结构化 JSON）</option>
                    </select>
                  </label>

                  <label className="field">
                    可选绑定渠道（留空跟随默认）
                    <select
                      value={draft.provider_id || ''}
                      disabled={isReadonly}
                      onChange={(e) => setDraft((d) => (d ? { ...d, provider_id: e.target.value || null } : d))}
                    >
                      <option value="">跟随系统默认渠道</option>
                      {draft.provider_id && !providers.some((p) => p.state === 'enabled' && p.id === draft.provider_id) && (
                        <option value={draft.provider_id}>
                          {(() => {
                            const matched = providers.find((p) => p.id === draft.provider_id);
                            return matched ? `${matched.name}（已停用）` : `已失效渠道 (${draft.provider_id})`;
                          })()}
                        </option>
                      )}
                      {providers.filter((p) => p.state === 'enabled').map((p) => (
                        <option key={p.id} value={p.id}>{p.name} ({p.model})</option>
                      ))}
                    </select>
                  </label>
                </div>

                <label className="field">
                  简介说明
                  <input
                    value={draft.description}
                    disabled={isReadonly}
                    maxLength={300}
                    onChange={(e) => setDraft((d) => (d ? { ...d, description: e.target.value } : d))}
                  />
                </label>

                {/* 采样参数 */}
                <details className="foldable">
                  <summary className="small">
                    采样参数（T={draft.sampling.temperature}, top_p={draft.sampling.top_p}, max_tokens={draft.sampling.max_tokens}）
                  </summary>
                  <div className={`foldContent ${llmStyles.settingsGrid2}`}>
                    <label className="field">
                      Temperature (0~2)
                      <input
                        type="number"
                        step={0.05}
                        min={0}
                        max={2}
                        disabled={isReadonly}
                        value={draft.sampling.temperature}
                        onChange={(e) => setDraft((d) => (d ? { ...d, sampling: { ...d.sampling, temperature: Number(e.target.value) } } : d))}
                      />
                    </label>
                    <label className="field">
                      Top-P (0~1)
                      <input
                        type="number"
                        step={0.05}
                        min={0}
                        max={1}
                        disabled={isReadonly}
                        value={draft.sampling.top_p}
                        onChange={(e) => setDraft((d) => (d ? { ...d, sampling: { ...d.sampling, top_p: Number(e.target.value) } } : d))}
                      />
                    </label>
                    <label className="field">
                      Max Tokens
                      <input
                        type="number"
                        step={128}
                        min={16}
                        max={32768}
                        disabled={isReadonly}
                        value={draft.sampling.max_tokens}
                        onChange={(e) => setDraft((d) => (d ? { ...d, sampling: { ...d.sampling, max_tokens: Number(e.target.value) } } : d))}
                      />
                    </label>
                    <label className="field">
                      模型覆写（可选）
                      <input
                        value={draft.model_override || ''}
                        disabled={isReadonly}
                        placeholder="留空使用渠道默认模型"
                        onChange={(e) => setDraft((d) => (d ? { ...d, model_override: e.target.value || null } : d))}
                      />
                    </label>
                  </div>
                </details>

                {/* 宏芯片快捷插入 */}
                {!isReadonly && (
                  <div style={{ display: 'grid', gap: 4 }}>
                    <span className="muted small">点击宏芯片插入到当前选中的消息块（单遍非递归替换，空宏所在标签行自动折叠）：</span>
                    <div className={llmStyles.macroChipRow}>
                      {macros.map((m) => (
                        <button key={m} type="button" className={llmStyles.macroChip} onClick={() => insertMacro(m)}>
                          {m}
                        </button>
                      ))}
                    </div>
                  </div>
                )}

                {/* 有序消息块编排器 */}
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
                  <strong className="small">消息块编排（{draft.messages.length}）</strong>
                  {!isReadonly && (
                    <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
                      <button type="button" className="button secondary small" onClick={() => addBlock('system')}>+ System</button>
                      <button type="button" className="button secondary small" onClick={() => addBlock('user')}>+ User</button>
                      <button type="button" className="button secondary small" onClick={() => addBlock('assistant')}>+ Assistant / Prefill</button>
                    </div>
                  )}
                </div>

                <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
                  {draft.messages.map((blk, idx) => (
                    <div
                      key={blk.id || idx}
                      className={llmStyles.blockCard}
                      data-disabled={!blk.enabled}
                      onClick={() => setActiveBlockIdx(idx)}
                    >
                      <div className={llmStyles.toolbarRow} style={{ justifyContent: 'space-between' }}>
                        <div className={llmStyles.toolbarRow}>
                          <input
                            type="checkbox"
                            checked={blk.enabled}
                            disabled={isReadonly}
                            title="启用/关闭此块"
                            onChange={(e) => updateBlock(idx, { enabled: e.target.checked })}
                          />
                          <select
                            value={blk.role}
                            disabled={isReadonly}
                            style={{ width: 112, flex: 'none' }}
                            onChange={(e) => updateBlock(idx, { role: e.target.value as LlmMessageRole })}
                          >
                            <option value="system">system</option>
                            <option value="user">user</option>
                            <option value="assistant">assistant</option>
                          </select>
                          <input
                            value={blk.name}
                            disabled={isReadonly}
                            placeholder="块名称"
                            style={{ flex: '1 1 130px', minWidth: 0, width: 'auto' }}
                            onChange={(e) => updateBlock(idx, { name: e.target.value })}
                          />
                          {blk.role === 'user' && (
                            <label style={{ display: 'flex', alignItems: 'center', gap: 4, fontSize: 12 }}>
                              <input
                                type="checkbox"
                                checked={blk.attach_images}
                                disabled={isReadonly}
                                onChange={(e) => updateBlock(idx, { attach_images: e.target.checked })}
                              />
                              挂载附图
                            </label>
                          )}
                        </div>
                        {!isReadonly && (
                          <div style={{ display: 'flex', gap: 4 }}>
                            <button type="button" className="button ghost small" disabled={idx === 0} onClick={() => moveBlock(idx, -1)}>
                              <ArrowUp size={13} aria-hidden />
                            </button>
                            <button type="button" className="button ghost small" disabled={idx === draft.messages.length - 1} onClick={() => moveBlock(idx, 1)}>
                              <ArrowDown size={13} aria-hidden />
                            </button>
                            <button type="button" className="button ghost small" disabled={draft.messages.length <= 1} onClick={() => removeBlock(idx)}>
                              <Trash2 size={13} aria-hidden />
                            </button>
                          </div>
                        )}
                      </div>
                      <textarea
                        rows={4}
                        className={llmStyles.resultTextarea}
                        style={{ minHeight: 80 }}
                        value={blk.content}
                        disabled={isReadonly}
                        onFocus={() => setActiveBlockIdx(idx)}
                        onChange={(e) => updateBlock(idx, { content: e.target.value })}
                      />
                    </div>
                  ))}
                </div>

                {/* 后处理与提取规则 */}
                <details className="foldable">
                  <summary className="small">后处理、预填回拼与提取规则</summary>
                  <div className="foldContent" style={{ display: 'grid', gap: 8 }}>
                    <div className={llmStyles.toolbarRow}>
                      <label style={{ display: 'flex', alignItems: 'center', gap: 6, fontSize: 12.5 }}>
                        <input
                          type="checkbox"
                          checked={draft.postprocess.strip_think_tags}
                          disabled={isReadonly}
                          onChange={(e) => setDraft((d) => (d ? { ...d, postprocess: { ...d.postprocess, strip_think_tags: e.target.checked } } : d))}
                        />
                        剥离 {'<think>...</think>'} 至思考区
                      </label>
                      <label style={{ display: 'flex', alignItems: 'center', gap: 6, fontSize: 12.5 }}>
                        <input
                          type="checkbox"
                          checked={draft.prefill_stitch}
                          disabled={isReadonly}
                          onChange={(e) => setDraft((d) => (d ? { ...d, prefill_stitch: e.target.checked } : d))}
                        />
                        末尾预填自动回拼正文头部
                      </label>
                      <label style={{ display: 'flex', alignItems: 'center', gap: 6, fontSize: 12.5 }}>
                        <input
                          type="checkbox"
                          checked={draft.skip_prefill_if_unsupported}
                          disabled={isReadonly}
                          onChange={(e) => setDraft((d) => (d ? { ...d, skip_prefill_if_unsupported: e.target.checked } : d))}
                        />
                        渠道不支持预填时自动跳过
                      </label>
                    </div>
                    <div className={llmStyles.settingsGrid2}>
                      <label className="field">
                        正向 XML 标签名
                        <input
                          value={draft.postprocess.positive_tag}
                          disabled={isReadonly}
                          onChange={(e) => setDraft((d) => (d ? { ...d, postprocess: { ...d.postprocess, positive_tag: e.target.value } } : d))}
                        />
                      </label>
                      <label className="field">
                        负向 XML 标签名
                        <input
                          value={draft.postprocess.negative_tag}
                          disabled={isReadonly}
                          onChange={(e) => setDraft((d) => (d ? { ...d, postprocess: { ...d.postprocess, negative_tag: e.target.value } } : d))}
                        />
                      </label>
                    </div>
                    <label className="field">
                      自定义提取正则（可选，≤256 字符，禁止嵌套量词，200ms 超时保护）
                      <input
                        value={draft.postprocess.custom_extract_regex}
                        disabled={isReadonly}
                        maxLength={256}
                        placeholder="留空使用默认 XML/JSON 提取"
                        onChange={(e) => setDraft((d) => (d ? { ...d, postprocess: { ...d.postprocess, custom_extract_regex: e.target.value } } : d))}
                      />
                    </label>
                  </div>
                </details>

                {/* Dry-Run 预览结果 */}
                {dryRunResult && (
                  <div className={llmStyles.resultCard}>
                    <div className={llmStyles.toolbarRow} style={{ justifyContent: 'space-between' }}>
                      <strong className="small">Dry-Run 渲染预览（模式：{dryRunResult.resolved_output_mode} · 方言：{dryRunResult.dialect}）</strong>
                      <button type="button" className="button ghost small" onClick={() => setDryRunResult(null)}>收起</button>
                    </div>
                    {dryRunResult.warnings.length > 0 && (
                      <p className="status warn small">{dryRunResult.warnings.join(' ')}</p>
                    )}
                    {dryRunResult.messages.map((m, idx) => (
                      <div key={idx} style={{ display: 'grid', gap: 4 }}>
                        <span className="pill" style={{ width: 'fit-content' }}>{m.role}{m.name ? ` · ${m.name}` : ''}</span>
                        <pre className={llmStyles.contextPre}>
                          {typeof m.content === 'string'
                            ? m.content
                            : m.content.map((part) => (part.type === 'text' ? part.text : `[Image Placeholder: ${part.label}]`)).join('\n')}
                        </pre>
                      </div>
                    ))}
                  </div>
                )}
              </>
            )}
          </div>
        </div>
      </section>
    </div>
  );

  return typeof document !== 'undefined' ? createPortal(modalNode, document.body) : modalNode;
}
