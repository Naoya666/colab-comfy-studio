import { useCallback, useEffect, useRef, useState } from 'react';
import { createPortal } from 'react-dom';
import {
  Bot,
  CheckCircle2,
  Copy,
  Eye,
  ListFilter,
  Pencil,
  Play,
  Plus,
  Power,
  Save,
  ShieldAlert,
  Trash2,
  X,
} from 'lucide-react';
import { apiMessage } from '../lib/gpu-api';
import {
  createLlmProvider,
  deleteLlmProvider,
  fetchLlmProviderModels,
  getLlmConfig,
  patchLlmDefaults,
  testLlmProviderModel,
  updateLlmProvider,
  type LlmConfig,
  type LlmDefaults,
  type LlmProvider,
  type LlmUrlMode,
} from '../lib/llm-api';
import { formatDateTime } from '../lib/ui-helpers';
import { useBodyScrollLock } from '../lib/modal-scroll-lock';
import { Card } from './ui';
import styles from '../gpu.module.css';
import llmStyles from './LlmAssistant.module.css';

interface ProviderFormState {
  id?: string;
  originalBaseUrl: string;
  originalUrlMode: LlmUrlMode;
  hadApiKey: boolean;
  hadExtraHeaders: boolean;
  existingExtraHeaderKeys: string[];
  name: string;
  base_url: string;
  url_mode: LlmUrlMode;
  api_key: string;
  clear_api_key: boolean;
  model: string;
  supports_vision: boolean;
  supports_prefill: boolean;
  supports_stream_usage: boolean;
  timeout_seconds: number;
  extra_headers_text: string;
  clear_extra_headers: boolean;
  state: 'enabled' | 'disabled';
}

function emptyProviderForm(): ProviderFormState {
  return {
    originalBaseUrl: '',
    originalUrlMode: 'auto_v1',
    hadApiKey: false,
    hadExtraHeaders: false,
    existingExtraHeaderKeys: [],
    name: '',
    base_url: '',
    url_mode: 'auto_v1',
    api_key: '',
    clear_api_key: false,
    model: '',
    supports_vision: false,
    supports_prefill: true,
    supports_stream_usage: true,
    timeout_seconds: 120,
    extra_headers_text: '',
    clear_extra_headers: false,
    state: 'enabled',
  };
}

function providerToForm(p: LlmProvider, asCopy = false): ProviderFormState {
  return {
    id: asCopy ? undefined : p.id,
    originalBaseUrl: asCopy ? '' : p.base_url,
    originalUrlMode: asCopy ? 'auto_v1' : p.url_mode,
    hadApiKey: asCopy ? false : p.api_key_configured,
    hadExtraHeaders: asCopy ? false : p.extra_headers_keys.length > 0,
    existingExtraHeaderKeys: asCopy ? [] : p.extra_headers_keys,
    name: asCopy ? `${p.name}（副本）` : p.name,
    base_url: p.base_url,
    url_mode: p.url_mode,
    api_key: '',
    clear_api_key: false,
    model: p.model,
    supports_vision: p.supports_vision,
    supports_prefill: p.supports_prefill,
    supports_stream_usage: p.supports_stream_usage,
    timeout_seconds: p.timeout_seconds,
    extra_headers_text: '',
    clear_extra_headers: false,
    state: p.state,
  };
}

function parseHeadersText(text: string): Record<string, string> | undefined {
  const trimmed = text.trim();
  if (!trimmed) return undefined;
  const out: Record<string, string> = {};
  for (const rawLine of trimmed.split(/\r?\n/)) {
    const line = rawLine.trim();
    if (!line) continue;
    const idx = line.indexOf(':');
    if (idx <= 0) {
      throw new Error(`自定义 Header 格式无效（应为 Key: Value）：${line}`);
    }
    const key = line.slice(0, idx).trim();
    const val = line.slice(idx + 1).trim();
    if (!key) throw new Error(`自定义 Header 键名不能为空：${line}`);
    out[key] = val;
  }
  return out;
}

export function LlmApiSettings({ canEdit }: { canEdit: boolean }) {
  const [config, setConfig] = useState<LlmConfig | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');
  const [status, setStatus] = useState('');
  const [savingDefaults, setSavingDefaults] = useState(false);

  // Defaults draft
  const [defaultsDraft, setDefaultsDraft] = useState<LlmDefaults | null>(null);

  // Provider editor dialog
  const [form, setForm] = useState<ProviderFormState | null>(null);
  const [formBusy, setFormBusy] = useState(false);
  const [formError, setFormError] = useState('');
  const [formNotice, setFormNotice] = useState('');
  const [fetchingModels, setFetchingModels] = useState(false);
  const [testingModel, setTestingModel] = useState(false);
  const [fetchedModels, setFetchedModels] = useState<string[]>([]);
  const dialogSessionRef = useRef(0);

  useBodyScrollLock(Boolean(form));

  useEffect(() => {
    if (!form) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape' && !formBusy) {
        dialogSessionRef.current += 1;
        setFetchingModels(false);
        setTestingModel(false);
        setForm(null);
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [form, formBusy]);

  const load = useCallback(async (signal?: AbortSignal) => {
    setLoading(true);
    setError('');
    try {
      const cfg = await getLlmConfig(signal);
      if (!signal?.aborted) {
        setConfig(cfg);
        setDefaultsDraft(cfg.defaults);
      }
    } catch (cause) {
      if (!signal?.aborted) setError(apiMessage(cause));
    } finally {
      if (!signal?.aborted) setLoading(false);
    }
  }, []);

  useEffect(() => {
    const controller = new AbortController();
    void load(controller.signal);
    return () => controller.abort();
  }, [load]);

  const enabledProviders = (config?.providers || []).filter((p) => p.state === 'enabled');
  const visionProviders = enabledProviders.filter((p) => p.supports_vision);

  async function handleSaveDefaults() {
    if (!canEdit || !defaultsDraft || savingDefaults) return;
    setSavingDefaults(true);
    setError('');
    setStatus('');
    try {
      const next = await patchLlmDefaults({
        default_text_provider_id: defaultsDraft.default_text_provider_id || null,
        default_vision_provider_id: defaultsDraft.default_vision_provider_id || null,
        image_max_edge: defaultsDraft.image_max_edge,
        image_jpeg_quality: defaultsDraft.image_jpeg_quality,
        max_attached_images: defaultsDraft.max_attached_images,
        retention_max_generations: defaultsDraft.retention_max_generations,
      });
      setConfig((prev) => (prev ? { ...prev, defaults: next } : prev));
      setDefaultsDraft(next);
      setStatus('已保存 LLM 默认指派与图片压缩设置。');
    } catch (cause) {
      setError(apiMessage(cause));
    } finally {
      setSavingDefaults(false);
    }
  }

  function closeFormDialog() {
    if (formBusy) return;
    dialogSessionRef.current += 1;
    setFetchingModels(false);
    setTestingModel(false);
    setForm(null);
  }

  function openNewProvider() {
    dialogSessionRef.current += 1;
    setFetchingModels(false);
    setTestingModel(false);
    setForm(emptyProviderForm());
    setFormError('');
    setFormNotice('');
    setFetchedModels([]);
  }

  function openEditProvider(p: LlmProvider, asCopy = false) {
    dialogSessionRef.current += 1;
    setFetchingModels(false);
    setTestingModel(false);
    setForm(providerToForm(p, asCopy));
    setFormError('');
    setFormNotice('');
    setFetchedModels([]);
  }

  const targetChanged = Boolean(
    form?.id
    && (form.base_url.trim().replace(/\/+$/, '') !== form.originalBaseUrl.trim().replace(/\/+$/, '')
      || form.url_mode !== form.originalUrlMode),
  );

  async function handleFetchModels() {
    if (!form || fetchingModels) return;
    const session = dialogSessionRef.current;
    setFetchingModels(true);
    setFormError('');
    setFormNotice('');
    try {
      const extraHeaders = parseHeadersText(form.extra_headers_text);
      const res = await fetchLlmProviderModels({
        provider_id: form.id,
        base_url: form.base_url.trim(),
        url_mode: form.url_mode,
        ...(form.api_key.trim() ? { api_key: form.api_key.trim() } : {}),
        ...(form.clear_api_key && !form.api_key.trim() ? { clear_api_key: true } : {}),
        ...(extraHeaders ? { extra_headers: extraHeaders } : {}),
        ...(form.clear_extra_headers && !extraHeaders ? { clear_extra_headers: true } : {}),
        timeout_seconds: form.timeout_seconds,
      });
      if (session !== dialogSessionRef.current) return;
      setFetchedModels(res.models);
      setFormNotice(`已从 ${res.models_url} 拉取 ${res.count} 个模型（耗时 ${res.latency_ms}ms），点击下方列表或下拉框即可选择。`);
    } catch (cause) {
      if (session !== dialogSessionRef.current) return;
      setFormError(apiMessage(cause));
    } finally {
      if (session === dialogSessionRef.current) setFetchingModels(false);
    }
  }

  async function handleTestModel() {
    if (!form || testingModel) return;
    if (!form.model.trim()) {
      setFormError('请先填写或选择一个模型名称再测试。');
      return;
    }
    const session = dialogSessionRef.current;
    setTestingModel(true);
    setFormError('');
    setFormNotice('');
    try {
      const extraHeaders = parseHeadersText(form.extra_headers_text);
      const res = await testLlmProviderModel({
        provider_id: form.id,
        base_url: form.base_url.trim(),
        url_mode: form.url_mode,
        model: form.model.trim(),
        ...(form.api_key.trim() ? { api_key: form.api_key.trim() } : {}),
        ...(form.clear_api_key && !form.api_key.trim() ? { clear_api_key: true } : {}),
        ...(extraHeaders ? { extra_headers: extraHeaders } : {}),
        ...(form.clear_extra_headers && !extraHeaders ? { clear_extra_headers: true } : {}),
        timeout_seconds: form.timeout_seconds,
      });
      if (session !== dialogSessionRef.current) return;
      setFormNotice(`测试通过：模型 ${res.model} 响应正常（${res.latency_ms}ms）${res.reply_preview ? ` · 回复：“${res.reply_preview}”` : ''}`);
      if (form.id) void load();
    } catch (cause) {
      if (session !== dialogSessionRef.current) return;
      setFormError(apiMessage(cause));
    } finally {
      if (session === dialogSessionRef.current) setTestingModel(false);
    }
  }

  async function handleSaveProvider() {
    if (!canEdit || !form || formBusy) return;
    setFormBusy(true);
    setFormError('');
    try {
      const extraHeaders = parseHeadersText(form.extra_headers_text);
      const body = {
        name: form.name.trim(),
        base_url: form.base_url.trim(),
        url_mode: form.url_mode,
        model: form.model.trim(),
        supports_vision: form.supports_vision,
        supports_prefill: form.supports_prefill,
        supports_stream_usage: form.supports_stream_usage,
        timeout_seconds: Number(form.timeout_seconds) || 120,
        state: form.state,
        ...(form.api_key.trim() ? { api_key: form.api_key.trim() } : {}),
        ...(form.clear_api_key && !form.api_key.trim() ? { clear_api_key: true } : {}),
        ...(extraHeaders ? { extra_headers: extraHeaders } : {}),
        ...(form.clear_extra_headers && !extraHeaders ? { clear_extra_headers: true } : {}),
      };
      if (form.id) {
        await updateLlmProvider(form.id, body);
        setStatus(`已更新渠道「${body.name}」。`);
      } else {
        const created = await createLlmProvider(body);
        setStatus(`已添加渠道「${created.name}」。`);
        // Auto-assign defaults if none are configured yet
        if (config && !config.defaults.default_text_provider_id && created.state === 'enabled') {
          await patchLlmDefaults({
            default_text_provider_id: created.id,
            ...(created.supports_vision && !config.defaults.default_vision_provider_id
              ? { default_vision_provider_id: created.id }
              : {}),
          }).catch(() => undefined);
        }
      }
      setForm(null);
      await load();
    } catch (cause) {
      setFormError(apiMessage(cause));
    } finally {
      setFormBusy(false);
    }
  }

  async function handleToggleProvider(p: LlmProvider) {
    if (!canEdit) return;
    setError('');
    setStatus('');
    try {
      const nextState = p.state === 'enabled' ? 'disabled' : 'enabled';
      await updateLlmProvider(p.id, { state: nextState });
      setStatus(`渠道「${p.name}」已${nextState === 'enabled' ? '启用' : '停用'}。`);
      await load();
    } catch (cause) {
      setError(apiMessage(cause));
    }
  }

  async function handleDeleteProvider(p: LlmProvider) {
    if (!canEdit) return;
    if (!window.confirm(`确定删除 LLM 渠道「${p.name}」吗？加密凭据将同步清除。`)) return;
    setError('');
    setStatus('');
    try {
      await deleteLlmProvider(p.id);
      setStatus(`已删除渠道「${p.name}」。`);
      await load();
    } catch (cause) {
      setError(apiMessage(cause));
    }
  }

  const outbound = config?.outbound;

  return (
    <Card
      icon={<Bot size={17} strokeWidth={1.6} aria-hidden />}
      title="内置 LLM 大模型 API（提示词助手 & 视觉反推）"
      aside={
        <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap', alignItems: 'center' }}>
          {outbound && (
            <span className="pill" title={outbound.allow_private_endpoints ? '已放行私网端点' : '默认仅公网'}>
              {outbound.mode === 'proxy' ? '出站：代理模式' : '出站：直连 IP Pinning'}
              {outbound.allow_private_endpoints ? ' · 允许内网' : ''}
            </span>
          )}
          <span className={enabledProviders.length > 0 ? 'pill solid' : 'pill'}>
            {enabledProviders.length > 0 ? `${enabledProviders.length} 个可用渠道` : '未配置'}
          </span>
        </div>
      }
    >
      <p className="muted small">
        接入 OpenAI 兼容协议（OpenAI、DeepSeek、OpenRouter、Gemini OpenAI 端点、中转站或本地 Ollama/vLLM），用于创作页「AI 提示词助手」与免 GPU 视觉反推（0 CU）。所有 API Key 与敏感 Header 均在后端使用 ENCRYPTION_KEY 加密落库并强绑定目标地址。
      </p>

      {error && <p className="status error" role="alert">{error}</p>}
      {status && <p className="status ok" role="status">{status}</p>}

      {loading && !config ? (
        <p className="muted small">正在加载 LLM 渠道配置…</p>
      ) : (
        <div className={styles.stack}>
          {/* 默认指派与图片压缩设置 */}
          {defaultsDraft && (
            <div className={llmStyles.resultCard}>
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
                <strong className="small">默认渠道指派与多模态图片压缩</strong>
                {canEdit && (
                  <button
                    type="button"
                    className="button small"
                    disabled={savingDefaults}
                    onClick={() => void handleSaveDefaults()}
                  >
                    <Save size={14} aria-hidden />
                    {savingDefaults ? '保存中…' : '保存默认配置'}
                  </button>
                )}
              </div>

              <div className={llmStyles.settingsGrid2}>
                <label className="field">
                  默认文本渠道（纯文本扩写/改词）
                  <select
                    value={defaultsDraft.default_text_provider_id || ''}
                    disabled={!canEdit || savingDefaults}
                    onChange={(e) => setDefaultsDraft((d) => (d ? { ...d, default_text_provider_id: e.target.value || null } : d))}
                  >
                    <option value="">未指派（自动选首个启用渠道）</option>
                    {enabledProviders.map((p) => (
                      <option key={p.id} value={p.id}>
                        {p.name} ({p.model || '未填模型'})
                      </option>
                    ))}
                  </select>
                </label>

                <label className="field">
                  默认视觉渠道（附图写词 & 视觉反推）
                  <select
                    value={defaultsDraft.default_vision_provider_id || ''}
                    disabled={!canEdit || savingDefaults}
                    onChange={(e) => setDefaultsDraft((d) => (d ? { ...d, default_vision_provider_id: e.target.value || null } : d))}
                  >
                    <option value="">未指派</option>
                    {visionProviders.map((p) => (
                      <option key={p.id} value={p.id}>
                        {p.name} ({p.model || '未填模型'})
                      </option>
                    ))}
                  </select>
                </label>

                <label className="field">
                  创作附图长边上限
                  <select
                    value={String(defaultsDraft.image_max_edge)}
                    disabled={!canEdit || savingDefaults}
                    onChange={(e) => setDefaultsDraft((d) => (d ? { ...d, image_max_edge: Number(e.target.value) as LlmDefaults['image_max_edge'] } : d))}
                  >
                    <option value="1024">1024 px（省 Token）</option>
                    <option value="1536">1536 px（推荐默认）</option>
                    <option value="2048">2048 px（高清细节）</option>
                    <option value="0">原图不缩放（受 12 MiB 整包上限约束）</option>
                  </select>
                  <small className="muted">视觉反推统一复用 1344px 上限；超 1344px 时反推自动按 1344px 执行。</small>
                </label>

                <label className="field">
                  JPEG 压缩质量（{defaultsDraft.image_jpeg_quality}）
                  <input
                    type="range"
                    min={60}
                    max={95}
                    step={5}
                    value={defaultsDraft.image_jpeg_quality}
                    disabled={!canEdit || savingDefaults}
                    onChange={(e) => setDefaultsDraft((d) => (d ? { ...d, image_jpeg_quality: Number(e.target.value) } : d))}
                  />
                </label>
              </div>
            </div>
          )}

          {/* 渠道列表 */}
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
            <strong className="small">已配置的渠道（{(config?.providers || []).length}）</strong>
            {canEdit && (
              <button type="button" className="button small" onClick={openNewProvider}>
                <Plus size={14} aria-hidden />
                添加 OpenAI 兼容渠道
              </button>
            )}
          </div>

          {(!config?.providers || config.providers.length === 0) ? (
            <p className="muted small">
              尚未添加任何 LLM 渠道。点击右上角「添加 OpenAI 兼容渠道」即可配置 DeepSeek、OpenRouter、Gemini 或本机 Ollama。
            </p>
          ) : (
            <div className={llmStyles.providerGrid}>
              {config.providers.map((p) => {
                const isDefaultText = config.defaults.default_text_provider_id === p.id;
                const isDefaultVision = config.defaults.default_vision_provider_id === p.id;
                return (
                  <div key={p.id} className={llmStyles.providerCard} data-disabled={p.state !== 'enabled'}>
                    <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', gap: 8 }}>
                      <div style={{ minWidth: 0 }}>
                        <strong style={{ fontSize: 14 }}>{p.name}</strong>
                        <div className="muted small" style={{ wordBreak: 'break-all' }}>
                          <code>{p.canonical_target}</code>
                        </div>
                      </div>
                      <span className={p.state === 'enabled' ? 'pill solid' : 'pill'}>
                        {p.state === 'enabled' ? '已启用' : '已停用'}
                      </span>
                    </div>

                    <div className={llmStyles.targetBadges}>
                      <span className="pill">模型：{p.model || '未设置'}</span>
                      {p.supports_vision && <span className="pill"><Eye size={11} aria-hidden />视觉</span>}
                      {isDefaultText && <span className="pill solid">默认文本</span>}
                      {isDefaultVision && <span className="pill solid">默认视觉</span>}
                      {p.api_key_configured && <span className="pill">Key: {p.api_key_hint || '****'}</span>}
                    </div>

                    {p.last_test_status && (
                      <div className="muted small" style={{ display: 'flex', alignItems: 'center', gap: 5 }}>
                        {p.last_test_status === 'ok' ? (
                          <CheckCircle2 size={13} color="var(--workspace-accent, #16a34a)" aria-hidden />
                        ) : (
                          <ShieldAlert size={13} color="var(--danger, #ef4444)" aria-hidden />
                        )}
                        <span>
                          {p.last_test_status === 'ok' ? '上次测试通过' : `测试失败：${p.last_test_error}`}
                          {p.last_test_at ? ` · ${formatDateTime(p.last_test_at)}` : ''}
                        </span>
                      </div>
                    )}

                    {canEdit && (
                      <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap', marginTop: 2 }}>
                        <button type="button" className="button secondary small" onClick={() => openEditProvider(p, false)}>
                          <Pencil size={13} aria-hidden />
                          编辑
                        </button>
                        <button type="button" className="button ghost small" onClick={() => openEditProvider(p, true)}>
                          <Copy size={13} aria-hidden />
                          复制
                        </button>
                        <button type="button" className="button ghost small" onClick={() => void handleToggleProvider(p)}>
                          <Power size={13} aria-hidden />
                          {p.state === 'enabled' ? '停用' : '启用'}
                        </button>
                        <button type="button" className="button ghost small" onClick={() => void handleDeleteProvider(p)}>
                          <Trash2 size={13} aria-hidden />
                          删除
                        </button>
                      </div>
                    )}
                  </div>
                );
              })}
            </div>
          )}
        </div>
      )}

      {/* 渠道新建/编辑弹窗 */}
      {form && (() => {
        const dialogNode = (
          <div className={styles.dialogBackdrop} role="presentation" onClick={() => closeFormDialog()}>
            <section
              className={styles.dialog}
              style={{ maxWidth: 620 }}
              role="dialog"
              aria-modal="true"
              aria-label={form.id ? '编辑 LLM 渠道' : '添加 LLM 渠道'}
              onClick={(e) => e.stopPropagation()}
            >
            <div className={styles.cardHead}>
              <h2>{form.id ? '编辑 LLM 渠道' : '添加 OpenAI 兼容渠道'}</h2>
              <button type="button" className={styles.iconGhost} aria-label="关闭" disabled={formBusy} onClick={() => closeFormDialog()}>
                <X size={18} aria-hidden />
              </button>
            </div>

            {formError && <p className="status error" role="alert">{formError}</p>}
            {formNotice && <p className="status ok" role="status">{formNotice}</p>}

            <div className={styles.stack}>
              <label className="field">
                渠道名称
                <input
                  value={form.name}
                  maxLength={80}
                  placeholder="例如：DeepSeek Chat / OpenRouter Gemini Flash / 本机 Ollama"
                  onChange={(e) => setForm((f) => (f ? { ...f, name: e.target.value } : f))}
                />
              </label>

              <div className={llmStyles.settingsGrid2}>
                <label className="field">
                  Base URL
                  <input
                    value={form.base_url}
                    placeholder="https://api.openai.com/v1"
                    onChange={(e) => setForm((f) => (f ? { ...f, base_url: e.target.value } : f))}
                  />
                </label>

                <label className="field">
                  路径拼接模式
                  <select
                    value={form.url_mode}
                    onChange={(e) => setForm((f) => (f ? { ...f, url_mode: e.target.value as LlmUrlMode } : f))}
                  >
                    <option value="auto_v1">自动补齐 /v1（默认）</option>
                    <option value="exact_prefix">严格前缀（用于 /api/paas/v4、/v1beta/openai）</option>
                  </select>
                </label>
              </div>

              {targetChanged && (form.hadApiKey || form.hadExtraHeaders) && (
                <p className="status warn small" role="status">
                  检测到接口目标地址已变更：为防止凭据泄露至新地址，后端要求重新填写 API Key / 自定义 Header，或显式勾选下方「清空旧凭据」。
                </p>
              )}

              <label className="field">
                API Key（后端加密落库，留空保持不变）
                <input
                  type="password"
                  autoComplete="new-password"
                  value={form.api_key}
                  placeholder={
                    form.hadApiKey
                      ? (targetChanged ? '地址已变：请重填新目标的 API Key 或勾选清空' : '已加密保存，留空保持不变')
                      : 'sk-...（本地免鉴权 Ollama 可留空）'
                  }
                  onChange={(e) =>
                    setForm((f) => (f ? { ...f, api_key: e.target.value, clear_api_key: e.target.value.trim() ? false : f.clear_api_key } : f))
                  }
                />
                {form.hadApiKey && !form.api_key.trim() && (
                  <label style={{ display: 'flex', alignItems: 'center', gap: 6, marginTop: 4, fontSize: 12 }}>
                    <input
                      type="checkbox"
                      checked={form.clear_api_key}
                      onChange={(e) => setForm((f) => (f ? { ...f, clear_api_key: e.target.checked } : f))}
                    />
                    清空已保存的 API Key
                  </label>
                )}
              </label>

              <div className="field">
                <label>模型名称（Model ID）</label>
                <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
                  <input
                    style={{ flex: 1, minWidth: 180 }}
                    list="llm-fetched-models"
                    value={form.model}
                    placeholder="例如：deepseek-chat / google/gemini-2.5-flash"
                    onChange={(e) => setForm((f) => (f ? { ...f, model: e.target.value } : f))}
                  />
                  <datalist id="llm-fetched-models">
                    {fetchedModels.map((m) => <option key={m} value={m} />)}
                  </datalist>
                  <button
                    type="button"
                    className="button secondary small"
                    disabled={fetchingModels || !form.base_url.trim()}
                    onClick={() => void handleFetchModels()}
                  >
                    <ListFilter size={14} aria-hidden />
                    {fetchingModels ? '拉取中…' : '拉取模型列表'}
                  </button>
                  <button
                    type="button"
                    className="button secondary small"
                    disabled={testingModel || !form.base_url.trim() || !form.model.trim()}
                    onClick={() => void handleTestModel()}
                  >
                    <Play size={14} aria-hidden />
                    {testingModel ? '测试中…' : '测试当前模型'}
                  </button>
                </div>
                {fetchedModels.length > 0 && (
                  <select
                    style={{ marginTop: 6 }}
                    value={fetchedModels.includes(form.model) ? form.model : ''}
                    onChange={(e) => e.target.value && setForm((f) => (f ? { ...f, model: e.target.value } : f))}
                  >
                    <option value="">从拉取的 {fetchedModels.length} 个模型中选择…</option>
                    {fetchedModels.map((m) => (
                      <option key={m} value={m}>{m}</option>
                    ))}
                  </select>
                )}
              </div>

              <div className={llmStyles.toolbarRow}>
                <label style={{ display: 'flex', alignItems: 'center', gap: 6, fontSize: 13 }}>
                  <input
                    type="checkbox"
                    checked={form.supports_vision}
                    onChange={(e) => setForm((f) => (f ? { ...f, supports_vision: e.target.checked } : f))}
                  />
                  支持视觉（多模态看图写词 & 反推）
                </label>
                <label style={{ display: 'flex', alignItems: 'center', gap: 6, fontSize: 13 }}>
                  <input
                    type="checkbox"
                    checked={form.supports_prefill}
                    onChange={(e) => setForm((f) => (f ? { ...f, supports_prefill: e.target.checked } : f))}
                  />
                  支持末尾 Assistant 预填
                </label>
                <label style={{ display: 'flex', alignItems: 'center', gap: 6, fontSize: 13 }}>
                  <input
                    type="checkbox"
                    checked={form.supports_stream_usage}
                    onChange={(e) => setForm((f) => (f ? { ...f, supports_stream_usage: e.target.checked } : f))}
                  />
                  流式返回 Token 用量
                </label>
              </div>

              <div className={llmStyles.settingsGrid2}>
                <label className="field">
                  超时时间（秒）
                  <input
                    type="number"
                    min={10}
                    max={600}
                    value={form.timeout_seconds}
                    onChange={(e) => setForm((f) => (f ? { ...f, timeout_seconds: Number(e.target.value) } : f))}
                  />
                </label>
              </div>

              <details className="foldable">
                <summary className="small muted">
                  高级：自定义请求头（可选，如 OpenRouter 的 HTTP-Referer / X-Title）
                  {form.existingExtraHeaderKeys.length > 0 ? ` · 已存：${form.existingExtraHeaderKeys.join(', ')}` : ''}
                </summary>
                <div className="foldContent" style={{ display: 'grid', gap: 6 }}>
                  <textarea
                    rows={3}
                    placeholder={'HTTP-Referer: https://studio.example.com\nX-Title: Colab GPU Studio'}
                    value={form.extra_headers_text}
                    onChange={(e) => setForm((f) => (f ? { ...f, extra_headers_text: e.target.value } : f))}
                  />
                  {form.hadExtraHeaders && !form.extra_headers_text.trim() && (
                    <label style={{ display: 'flex', alignItems: 'center', gap: 6, fontSize: 12 }}>
                      <input
                        type="checkbox"
                        checked={form.clear_extra_headers}
                        onChange={(e) => setForm((f) => (f ? { ...f, clear_extra_headers: e.target.checked } : f))}
                      />
                      清空已保存的自定义请求头
                    </label>
                  )}
                </div>
              </details>

              <div style={{ display: 'flex', justifyContent: 'flex-end', gap: 8 }}>
                <button type="button" className="button secondary small" disabled={formBusy} onClick={() => closeFormDialog()}>
                  取消
                </button>
                <button type="button" className="button small" disabled={formBusy} onClick={() => void handleSaveProvider()}>
                  <Save size={14} aria-hidden />
                  {formBusy ? '保存中…' : '保存渠道'}
                </button>
              </div>
            </div>
          </section>
        </div>
        );
        return typeof document !== 'undefined' ? createPortal(dialogNode, document.body) : dialogNode;
      })()}
    </Card>
  );
}
