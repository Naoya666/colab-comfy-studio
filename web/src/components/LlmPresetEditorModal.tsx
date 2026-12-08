import { useEffect, useRef, useState } from 'react';
import { createPortal } from 'react-dom';
import {
  ArrowDown,
  ArrowUp,
  ChevronDown,
  Copy,
  Download,
  Eye,
  Lock,
  Maximize2,
  Minimize2,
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

function isMobileScreen(): boolean {
  return typeof window !== 'undefined' && window.matchMedia('(max-width: 760px)').matches;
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
  const [mobileSidebarOpen, setMobileSidebarOpen] = useState(false);
  const [focusedBlockIdx, setFocusedBlockIdx] = useState<number | null>(null);
  const [basicInfoOpen, setBasicInfoOpen] = useState<boolean>(() => !isMobileScreen());
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const [notice, setNotice] = useState('');
  const [dryRunBusy, setDryRunBusy] = useState(false);
  const [dryRunResult, setDryRunResult] = useState<LlmDryRunResult | null>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);
  const focusTextareaRef = useRef<HTMLTextAreaElement>(null);
  const dryRunCardRef = useRef<HTMLDivElement>(null);
  const wasOpenRef = useRef(false);

  useBodyScrollLock(open);

  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key !== 'Escape') return;
      if (focusedBlockIdx !== null) {
        setFocusedBlockIdx(null);
        return;
      }
      if (mobileSidebarOpen) {
        setMobileSidebarOpen(false);
        return;
      }
      if (!busy) onClose();
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [open, busy, focusedBlockIdx, mobileSidebarOpen, onClose]);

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
    setMobileSidebarOpen(false);
    setFocusedBlockIdx(null);
    setBasicInfoOpen(!isMobileScreen());
    setError('');
    setNotice('');
    setDryRunResult(null);
  }, [open, initialPresetId, presets, defaultScope]);

  useEffect(() => {
    if (focusedBlockIdx === null) return;
    const el = focusTextareaRef.current;
    if (el) {
      el.focus();
      const len = el.value.length;
      el.setSelectionRange(len, len);
    }
  }, [focusedBlockIdx]);

  if (!open) return null;

  const creationPresets = presets.filter((p) => p.scope === 'creation');
  const reversePresets = presets.filter((p) => p.scope === 'reverse');
  const isReadonly = Boolean(draft?.readonly);
  const macros = draft?.scope === 'reverse' ? REVERSE_MACROS : CREATION_MACROS;
  const safeActiveIdx = draft ? Math.min(activeBlockIdx, Math.max(0, draft.messages.length - 1)) : 0;
  const activeBlock = draft?.messages[safeActiveIdx] ?? null;
  const focusedBlock =
    focusedBlockIdx !== null && draft && focusedBlockIdx >= 0 && focusedBlockIdx < draft.messages.length
      ? draft.messages[focusedBlockIdx]
      : null;
  const selectedProviderLabel = (() => {
    if (!draft?.provider_id) return '默认渠道';
    const matched = providers.find((p) => p.id === draft.provider_id);
    if (!matched) return '已失效渠道';
    return matched.state === 'enabled' ? matched.name : `${matched.name}（停用）`;
  })();

  function selectPreset(p: LlmPreset, opts?: { keepNotice?: boolean }) {
    setSelectedId(p.id);
    setDraft(structuredClone(p));
    setActiveBlockIdx(0);
    setFocusedBlockIdx(null);
    setMobileSidebarOpen(false);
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
    setFocusedBlockIdx(null);
    setMobileSidebarOpen(false);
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
    const target = idx + dir;
    if (!draft || target < 0 || target >= draft.messages.length) return;
    setDraft((prev) => {
      if (!prev) return prev;
      if (target < 0 || target >= prev.messages.length) return prev;
      const next = [...prev.messages];
      const [item] = next.splice(idx, 1);
      next.splice(target, 0, item);
      return { ...prev, messages: next };
    });
    if (activeBlockIdx === idx) setActiveBlockIdx(target);
    else if (activeBlockIdx === target) setActiveBlockIdx(idx);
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
    if (!draft || draft.messages.length <= 1) return;
    setDraft((prev) => {
      if (!prev || prev.messages.length <= 1) return prev;
      return { ...prev, messages: prev.messages.filter((_, i) => i !== idx) };
    });
    setActiveBlockIdx((cur) => {
      if (cur > idx) return cur - 1;
      return Math.min(cur, draft.messages.length - 2);
    });
    setFocusedBlockIdx((cur) => {
      if (cur === null) return null;
      if (cur === idx) return null;
      return cur > idx ? cur - 1 : cur;
    });
  }

  function insertMacro(macro: string, targetIdx?: number) {
    if (!draft || isReadonly) return;
    const idx = Math.min(targetIdx ?? activeBlockIdx, draft.messages.length - 1);
    const cur = draft.messages[idx];
    if (!cur) return;
    if (focusedBlockIdx === idx && focusTextareaRef.current) {
      const el = focusTextareaRef.current;
      const start = el.selectionStart ?? cur.content.length;
      const end = el.selectionEnd ?? cur.content.length;
      const nextContent = `${cur.content.slice(0, start)}${macro}${cur.content.slice(end)}`;
      updateBlock(idx, { content: nextContent });
      const nextPos = start + macro.length;
      requestAnimationFrame(() => {
        el.focus();
        el.setSelectionRange(nextPos, nextPos);
      });
      return;
    }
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
      requestAnimationFrame(() => {
        dryRunCardRef.current?.scrollIntoView({ behavior: 'smooth', block: 'start' });
      });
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
      setMobileSidebarOpen(false);
    } catch (cause) {
      setError(apiMessage(cause));
      setMobileSidebarOpen(false);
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
      else setMobileSidebarOpen(false);
      setNotice(`成功导入 ${res.count} 套预设。`);
    } catch (cause) {
      setError(cause instanceof SyntaxError ? '导入文件不是合法 JSON' : apiMessage(cause));
      setMobileSidebarOpen(false);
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
        <div className={llmStyles.editorHeader}>
          <div className={llmStyles.drawerHeaderTitle}>
            <h2>提示词预设编排器（酒馆式消息块）</h2>
            <span className="pill">内置只读 + 自定义</span>
          </div>

          <button
            type="button"
            className={llmStyles.mobilePresetTrigger}
            aria-label="切换预设或导入导出"
            aria-expanded={mobileSidebarOpen}
            onClick={() => setMobileSidebarOpen(true)}
          >
            <span className={llmStyles.mobilePresetTriggerText}>
              <span className={llmStyles.mobilePresetTriggerName}>
                {isReadonly && <Lock size={12} aria-hidden />}
                <span className={llmStyles.mobilePresetTriggerNameText}>{draft?.name || '提示词预设编排器'}</span>
              </span>
              <span className={llmStyles.mobilePresetTriggerMeta}>
                {isReadonly ? '内置只读' : draft?.id ? '自定义预设' : '新建草稿'} · {draft?.messages.length ?? 0} 块 · 切换预设（{presets.length}）
              </span>
            </span>
            <span className={llmStyles.mobilePresetTriggerChevron} aria-hidden>
              <ChevronDown size={16} />
            </span>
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

          <div style={{ display: 'flex', gap: 6, alignItems: 'center', flexShrink: 0 }}>
            <div className={llmStyles.editorHeaderDesktopActions}>
              <button type="button" className="button secondary small" onClick={() => handleNewPreset()}>
                <Plus size={14} aria-hidden />新建
              </button>
              <button type="button" className="button secondary small" onClick={() => fileInputRef.current?.click()}>
                <Upload size={14} aria-hidden />导入 JSON
              </button>
              <button type="button" className="button secondary small" onClick={() => void handleExport()}>
                <Download size={14} aria-hidden />导出 JSON
              </button>
            </div>
            <button type="button" className={styles.iconGhost} aria-label="关闭" onClick={onClose}>
              <X size={18} aria-hidden />
            </button>
          </div>
        </div>

        <div className={llmStyles.editorSplit}>
          {/* 左侧预设分组列表（移动端为全屏切换抽屉） */}
          <aside className={llmStyles.editorSidebar} data-mobile-open={mobileSidebarOpen}>
            <div className={llmStyles.mobileSidebarHead}>
              <div className={llmStyles.mobileSidebarTopRow}>
                <h3>提示词预设编排器（{presets.length}）</h3>
                <button
                  type="button"
                  className={styles.iconGhost}
                  aria-label="返回编辑"
                  onClick={() => setMobileSidebarOpen(false)}
                >
                  <X size={18} aria-hidden />
                </button>
              </div>
              <div className={llmStyles.mobileSidebarActions}>
                <button type="button" className="button secondary small" onClick={() => handleNewPreset()}>
                  <Plus size={14} aria-hidden />新建
                </button>
                <button type="button" className="button secondary small" onClick={() => fileInputRef.current?.click()}>
                  <Upload size={14} aria-hidden />导入 JSON
                </button>
                <button type="button" className="button secondary small" onClick={() => void handleExport()}>
                  <Download size={14} aria-hidden />导出 JSON
                </button>
              </div>
            </div>

            <div className={llmStyles.editorSidebarList}>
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
            </div>
          </aside>

          {/* 右侧编辑器 */}
          <div className={llmStyles.editorMain}>
            {(error || notice) && (
              <div className={llmStyles.editorStatusStack}>
                {error && (
                  <div className={`status error ${llmStyles.editorStatusItem}`} role="alert">
                    <span>{error}</span>
                    <button
                      type="button"
                      className={`button ghost small ${llmStyles.blockIconBtn}`}
                      aria-label="关闭错误提示"
                      onClick={() => setError('')}
                    >
                      <X size={13} aria-hidden />
                    </button>
                  </div>
                )}
                {notice && (
                  <div className={`status ok ${llmStyles.editorStatusItem}`} role="status">
                    <span>{notice}</span>
                    <button
                      type="button"
                      className={`button ghost small ${llmStyles.blockIconBtn}`}
                      aria-label="关闭提示"
                      onClick={() => setNotice('')}
                    >
                      <X size={13} aria-hidden />
                    </button>
                  </div>
                )}
              </div>
            )}

            {draft && (
              <>
                <div className={llmStyles.editorMainTopBar}>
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

                {/* 基础信息（桌面默认展开，移动端默认折叠以直达消息块） */}
                <details
                  className="foldable"
                  open={basicInfoOpen}
                  onToggle={(e) => setBasicInfoOpen(e.currentTarget.open)}
                >
                  <summary className="small">
                    基础配置（{draft.scope === 'reverse' ? '图片反推' : '创作助手'} · {draft.output_mode} · {selectedProviderLabel}）
                  </summary>
                  <div className="foldContent" style={{ display: 'grid', gap: 10 }}>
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
                  </div>
                </details>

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
                    <span className="muted small">
                      点击宏芯片插入到「{activeBlock?.name || `第 ${safeActiveIdx + 1} 块`}」（单遍非递归替换，空宏行自动折叠）：
                    </span>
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
                      data-active={!isReadonly && safeActiveIdx === idx}
                      data-disabled={!blk.enabled}
                      onClick={() => setActiveBlockIdx(idx)}
                    >
                      <div className={llmStyles.blockHead}>
                        <div className={llmStyles.blockHeadLead}>
                          <input
                            type="checkbox"
                            checked={blk.enabled}
                            disabled={isReadonly}
                            title="启用/关闭此块"
                            aria-label={`启用消息块 ${blk.name || idx + 1}`}
                            onChange={(e) => updateBlock(idx, { enabled: e.target.checked })}
                          />
                          <select
                            className={llmStyles.blockRoleSelect}
                            value={blk.role}
                            disabled={isReadonly}
                            aria-label="消息角色"
                            onChange={(e) => updateBlock(idx, { role: e.target.value as LlmMessageRole })}
                          >
                            <option value="system">system</option>
                            <option value="user">user</option>
                            <option value="assistant">assistant</option>
                          </select>
                        </div>

                        <div className={llmStyles.blockHeadName}>
                          <input
                            className={llmStyles.blockNameInput}
                            value={blk.name}
                            disabled={isReadonly}
                            placeholder="块名称"
                            aria-label="消息块名称"
                            onChange={(e) => updateBlock(idx, { name: e.target.value })}
                          />
                          {blk.role === 'user' && (
                            <label className={llmStyles.blockAttachLabel}>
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

                        <div className={llmStyles.blockHeadActions}>
                          <button
                            type="button"
                            className={`button ghost small ${llmStyles.blockIconBtn}`}
                            title={isReadonly ? '全屏查看' : '全屏编辑'}
                            aria-label={isReadonly ? '全屏查看此消息块' : '全屏编辑此消息块'}
                            onClick={(e) => {
                              e.stopPropagation();
                              setActiveBlockIdx(idx);
                              setFocusedBlockIdx(idx);
                            }}
                          >
                            <Maximize2 size={13} aria-hidden />
                          </button>
                          {!isReadonly && (
                            <>
                              <button
                                type="button"
                                className={`button ghost small ${llmStyles.blockIconBtn}`}
                                disabled={idx === 0}
                                aria-label="上移消息块"
                                onClick={(e) => {
                                  e.stopPropagation();
                                  moveBlock(idx, -1);
                                }}
                              >
                                <ArrowUp size={13} aria-hidden />
                              </button>
                              <button
                                type="button"
                                className={`button ghost small ${llmStyles.blockIconBtn}`}
                                disabled={idx === draft.messages.length - 1}
                                aria-label="下移消息块"
                                onClick={(e) => {
                                  e.stopPropagation();
                                  moveBlock(idx, 1);
                                }}
                              >
                                <ArrowDown size={13} aria-hidden />
                              </button>
                              <button
                                type="button"
                                className={`button ghost small ${llmStyles.blockIconBtn}`}
                                disabled={draft.messages.length <= 1}
                                aria-label="删除消息块"
                                onClick={(e) => {
                                  e.stopPropagation();
                                  removeBlock(idx);
                                }}
                              >
                                <Trash2 size={13} aria-hidden />
                              </button>
                            </>
                          )}
                        </div>
                      </div>
                      <textarea
                        rows={4}
                        className={llmStyles.resultTextarea}
                        style={{ minHeight: 88 }}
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
                  <div ref={dryRunCardRef} className={llmStyles.resultCard}>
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

        {/* 移动端吸底操作栏 */}
        {draft && (
          <div className={llmStyles.editorFooter}>
            <button type="button" className="button secondary small" disabled={dryRunBusy} onClick={() => void handleDryRun()}>
              <Eye size={14} aria-hidden />
              {dryRunBusy ? '预览中…' : '预览'}
            </button>
            {isReadonly ? (
              <button type="button" className={`button small ${llmStyles.editorFooterPrimary}`} onClick={handleDuplicateAsCustom}>
                <Copy size={14} aria-hidden />复制为自定义魔改
              </button>
            ) : (
              <>
                {draft.id && (
                  <button
                    type="button"
                    className={`button ghost small ${llmStyles.blockIconBtn}`}
                    disabled={busy}
                    aria-label="删除预设"
                    title="删除预设"
                    onClick={() => void handleDelete()}
                  >
                    <Trash2 size={15} aria-hidden />
                  </button>
                )}
                <button type="button" className={`button small ${llmStyles.editorFooterPrimary}`} disabled={busy} onClick={() => void handleSave()}>
                  <Save size={14} aria-hidden />{busy ? '保存中…' : '保存预设'}
                </button>
              </>
            )}
          </div>
        )}

        {/* 单消息块全屏专注编辑/查看层 */}
        {focusedBlock && focusedBlockIdx !== null && (
          <div className={llmStyles.blockFocusOverlay} role="region" aria-label="全屏编辑消息块">
            <div className={llmStyles.blockFocusHeader}>
              <span className="pill" style={{ flexShrink: 0 }}>{focusedBlock.role}</span>
              {isReadonly ? (
                <span className={llmStyles.blockFocusTitleText}>{focusedBlock.name || `消息块 #${focusedBlockIdx + 1}`}</span>
              ) : (
                <input
                  className={llmStyles.blockFocusTitleInput}
                  value={focusedBlock.name}
                  placeholder="块名称"
                  aria-label="消息块名称"
                  onChange={(e) => updateBlock(focusedBlockIdx, { name: e.target.value })}
                />
              )}
              <button
                type="button"
                className="button secondary small"
                style={{ flexShrink: 0 }}
                onClick={() => setFocusedBlockIdx(null)}
              >
                <Minimize2 size={14} aria-hidden />完成
              </button>
            </div>

            {!isReadonly && (
              <div className={llmStyles.blockFocusMacros}>
                <div className={llmStyles.blockFocusMacroScroll}>
                  {macros.map((m) => (
                    <button
                      key={m}
                      type="button"
                      className={llmStyles.macroChip}
                      onMouseDown={(e) => e.preventDefault()}
                      onClick={() => insertMacro(m, focusedBlockIdx)}
                    >
                      {m}
                    </button>
                  ))}
                </div>
              </div>
            )}

            <div className={llmStyles.blockFocusBody}>
              <textarea
                ref={focusTextareaRef}
                className={llmStyles.blockFocusTextarea}
                value={focusedBlock.content}
                disabled={isReadonly}
                placeholder="输入提示词内容，可点击上方宏芯片插入占位符…"
                onChange={(e) => updateBlock(focusedBlockIdx, { content: e.target.value })}
              />
              <div className={llmStyles.blockFocusMeta}>
                <span>{focusedBlock.content.length} 字符</span>
                <span>{isReadonly ? '只读模板（返回后可复制魔改）' : '实时同步草稿，返回后点保存落库'}</span>
              </div>
            </div>
          </div>
        )}
      </section>
    </div>
  );

  return typeof document !== 'undefined' ? createPortal(modalNode, document.body) : modalNode;
}
