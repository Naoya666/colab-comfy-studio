import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  AlertTriangle,
  CheckCircle2,
  ChevronLeft,
  ChevronRight,
  Copy,
  RefreshCw,
  ShieldCheck,
  SlidersHorizontal,
  XCircle,
} from 'lucide-react';
import { apiFetch, apiMessage } from '../lib/gpu-api';
import {
  buildCaddyProxyConfig,
  buildNginxProxyConfig,
  nativeAccountReason,
  sourceLabel,
} from '../lib/native-setup';
import {
  clearFizgigSetup,
  diagnoseFizgigSetup,
  getFizgigSetup,
  saveFizgigSetup,
  type FizgigSetupDiagnoseResult,
  type FizgigSetupPayload,
} from '../lib/train-api';
import styles from '../gpu.module.css';

type StepId = 1 | 2;

const STEPS: { id: StepId; short: string; title: string }[] = [
  { id: 1, short: '1. 前置检查', title: '检查炼丹开关、Native SSH 账号与 Google Drive' },
  { id: 2, short: '2. 访问入口与预检', title: '配置独立域名或独立端口并执行免开机预检' },
];

export function FizgigSetupWizard({
  configured,
  openRequest,
  hideTrigger = false,
  onSaved,
  onOpenSettings,
}: {
  configured?: boolean;
  openRequest?: { seq: number; step?: StepId } | null;
  hideTrigger?: boolean;
  onSaved?: () => void;
  onOpenSettings?: () => void;
}) {
  const dialog = useRef<HTMLDialogElement>(null);
  const [step, setStep] = useState<StepId>(1);
  const [data, setData] = useState<FizgigSetupPayload | null>(null);
  const [loading, setLoading] = useState(false);
  const [saving, setSaving] = useState(false);
  const [diagnosing, setDiagnosing] = useState(false);
  const [error, setError] = useState('');
  const [notice, setNotice] = useState('');

  // Form fields
  const [entryMode, setEntryMode] = useState<'domain' | 'port'>('domain');
  const [publicUrl, setPublicUrl] = useState('');
  const [listenPort, setListenPort] = useState('8790');
  const [allowLan, setAllowLan] = useState(false);
  const [proxyTab, setProxyTab] = useState<'nginx' | 'caddy'>('nginx');
  const [confirmClear, setConfirmClear] = useState(false);
  const [diag, setDiag] = useState<FizgigSetupDiagnoseResult | null>(null);

  const hydrate = useCallback((loaded: FizgigSetupPayload) => {
    setData(loaded);
    const mode = loaded.entry_mode === 'port' ? 'port' : 'domain';
    setEntryMode(mode);
    setPublicUrl(loaded.values.public_url || '');
    setListenPort(String(loaded.values.listen_port || loaded.suggested_port || 8790));
    setAllowLan(Boolean(loaded.values.allow_lan));
  }, []);

  const loadSetup = useCallback(async (preserveDraft = false, refreshBalance = false) => {
    setLoading(true);
    setError('');
    try {
      if (refreshBalance) await apiFetch('/api/gpu/compute/cu-balance', {}, 30_000);
      const loaded = await getFizgigSetup();
      if (preserveDraft) setData(loaded);
      else hydrate(loaded);
    } catch (cause) {
      setError(apiMessage(cause));
    } finally {
      setLoading(false);
    }
  }, [hydrate]);

  const openWizard = useCallback((targetStep?: StepId) => {
    setStep(targetStep || 1);
    setError('');
    setNotice('');
    setConfirmClear(false);
    setDiag(null);
    dialog.current?.showModal();
    void loadSetup();
  }, [loadSetup]);

  useEffect(() => {
    if (openRequest && openRequest.seq > 0) {
      openWizard(openRequest.step);
    }
  }, [openRequest, openWizard]);

  const sshEligibleCount = data?.prerequisites.native_ssh_eligible_accounts || 0;
  const featureEnabled = Boolean(data?.prerequisites.lora_training_enabled && data?.prerequisites.fizgig_native_enabled);
  const driveReady = Boolean(data?.prerequisites.drive_storage_configured);

  const parsedPort = Number(listenPort);
  const portValid = Number.isInteger(parsedPort) && parsedPort >= 1024 && parsedPort <= 65535;

  const stepReady: Record<StepId, boolean> = {
    1: Boolean(featureEnabled && sshEligibleCount > 0 && data?.prerequisites.native_ssh_supported && driveReady),
    2: Boolean(
      diag?.ok
      || (entryMode === 'domain' ? Boolean(publicUrl.trim()) : portValid),
    ),
  };

  const proxySnippet = useMemo(() => {
    const port = data?.bind_port || 8788;
    return proxyTab === 'nginx'
      ? buildNginxProxyConfig(publicUrl, port, 'fizgig.example.com')
      : buildCaddyProxyConfig(publicUrl, port, 'fizgig.example.com');
  }, [data?.bind_port, proxyTab, publicUrl]);

  async function copyText(text: string, label: string) {
    try {
      await navigator.clipboard.writeText(text);
      setNotice(`已复制${label}`);
    } catch {
      setError('无法访问剪贴板，请选中内容后手动复制。');
    }
  }

  async function runDiagnose() {
    setDiagnosing(true);
    setError('');
    try {
      const result = await diagnoseFizgigSetup();
      setDiag(result);
    } catch (cause) {
      setError(apiMessage(cause));
    } finally {
      setDiagnosing(false);
    }
  }

  async function saveAndDiagnose(withDiagnose: boolean) {
    setSaving(true);
    setError('');
    setNotice('');
    try {
      const saved = await saveFizgigSetup(
        entryMode === 'domain'
          ? { entry_mode: 'domain', public_url: publicUrl.trim() }
          : { entry_mode: 'port', listen_port: parsedPort, allow_lan: allowLan },
      );
      hydrate(saved);
      setNotice(
        entryMode === 'port'
          ? `独立本地端口已即时生效（${saved.effective_public_url}），无需重启服务。`
          : '配置已保存并即时生效，无需重启服务。',
      );
      onSaved?.();
      if (withDiagnose) {
        await runDiagnose();
      }
    } catch (cause) {
      setError(apiMessage(cause));
    } finally {
      setSaving(false);
    }
  }

  async function clearDbConfig() {
    setSaving(true);
    setError('');
    setNotice('');
    try {
      const next = await clearFizgigSetup();
      hydrate(next);
      setConfirmClear(false);
      setDiag(null);
      setNotice('已清除网页保存的配置，当前已回退使用服务器 .env 环境变量。');
      onSaved?.();
    } catch (cause) {
      setError(apiMessage(cause));
    } finally {
      setSaving(false);
    }
  }

  const busy = loading || saving || diagnosing;
  const triggerLabel = configured === false ? '配置访问入口' : '连接配置';

  return <>
    {!hideTrigger && (
      <button
        className={configured === false ? 'button small' : 'button secondary small'}
        type="button"
        onClick={() => openWizard(configured === false ? 2 : 1)}
      >
        <SlidersHorizontal size={14} strokeWidth={1.8} aria-hidden />
        {triggerLabel}
      </button>
    )}

    <dialog
      className="nativeRestartDialog nativeSetupDialog"
      ref={dialog}
      aria-labelledby="fizgig-setup-title"
      onCancel={(event) => { if (busy) event.preventDefault(); }}
    >
      <div className="actions nativeApiHeading">
        <div>
          <h2 id="fizgig-setup-title">原生 Fizgig 访问入口配置</h2>
        </div>
        <button className="button ghost" type="button" disabled={busy} onClick={() => dialog.current?.close()}>关闭</button>
      </div>

      <nav className={styles.wizardTabs} aria-label="配置步骤">
        {STEPS.map((item) => (
          <button
            key={item.id}
            type="button"
            className={styles.wizardTab}
            data-active={step === item.id}
            data-done={stepReady[item.id]}
            onClick={() => setStep(item.id)}
          >
            <span>{item.short}</span>
            {stepReady[item.id] && <CheckCircle2 size={13} aria-hidden />}
          </button>
        ))}
      </nav>

      {data?.active_session_locked && (
        <p className={styles.cuWarning} role="status">
          当前已有运行中的原生 Fizgig 会话；请先关闭会话再修改访问入口配置。
        </p>
      )}

      {data && !data.has_db_override && data.configured && (
        <p className="status" role="status">
          当前正在使用服务器 .env 配置（{data.effective_public_url}）。在此保存后网页配置将即时覆盖 .env，并可随时一键清除回退。
        </p>
      )}

      {error && <p className="status error" role="alert">{error}</p>}
      {notice && <p className="status" role="status">{notice}</p>}
      {loading && !data && <p className="muted" role="status">正在读取当前配置…</p>}

      {data && (
        <div className={styles.wizardBody}>
          {step === 1 && (
            <section className={styles.stack} aria-label={STEPS[0].title}>
              <h3>第一步：确认服务器开关、Native SSH 与 Drive 存储</h3>
              <p className="muted small">
                原生 Fizgig 通过主机公钥锁定的 Native SSH 隧道连接 Colab GPU，并用独立源站反代（同站点独立域名或独立本地端口）隔离 Cookie 与 WebSocket，确保免密进入且不与 Studio / 原生 ComfyUI 冲突。
              </p>

              <div className={styles.wizardCheckList}>
                <div className={styles.wizardCheckRow}>
                  <div>
                    <strong>炼丹与原生 Fizgig 开关</strong>
                    <p className="muted small">
                      {featureEnabled
                        ? 'LORA_TRAINING_ENABLED 与 LORA_FIZGIG_NATIVE_ENABLED 均已开启。'
                        : '请在服务器 .env 中确认 LORA_TRAINING_ENABLED=1 与 LORA_FIZGIG_NATIVE_ENABLED=1 后重启服务。'}
                    </p>
                  </div>
                  <span className={`pill ${featureEnabled ? 'solid' : 'danger'}`}>
                    {featureEnabled ? '已开启' : '未开启'}
                  </span>
                </div>

                <div className={styles.wizardCheckRow}>
                  <div>
                    <strong>真实 GPU 开关（GPU_REAL_ENABLED）</strong>
                    <p className="muted small">
                      {data.prerequisites.real_gpu_enabled
                        ? '已开启，允许分配真实 Google Colab GPU。'
                        : '当前处于模拟模式（GPU_REAL_ENABLED=0）。若需启动真实 Colab GPU，请在 .env 开启后重启。'}
                    </p>
                  </div>
                  <span className={`pill ${data.prerequisites.real_gpu_enabled ? 'solid' : ''}`}>
                    {data.prerequisites.real_gpu_enabled ? '已开启' : '模拟模式'}
                  </span>
                </div>

                <div className={styles.wizardCheckRow}>
                  <div>
                    <strong>Native SSH 账号资格</strong>
                    <p className="muted small">
                      {data.prerequisites.cli_tunnel_ready_accounts || 0} 个账号已授权 Colab CLI 与 Drive，
                      {sshEligibleCount} 个已确认正 CU 余额。原生 Fizgig 仅走 Native SSH 隧道。
                    </p>
                    {[...new Set(Object.values(data.prerequisites.native_ssh_account_eligibility || {})
                      .filter((item) => !item.eligible)
                      .map((item) => nativeAccountReason(item.reason_code))
                      .filter(Boolean))]
                      .map((reason) => <p key={reason} className="muted small">{reason}</p>)}
                  </div>
                  <span className={`pill ${sshEligibleCount > 0 ? 'solid' : 'danger'}`}>
                    {sshEligibleCount > 0 ? `${sshEligibleCount} 个就绪` : '未就绪'}
                  </span>
                </div>

                <div className={styles.wizardCheckRow}>
                  <div>
                    <strong>Google Drive 模型库存储账号</strong>
                    <p className="muted small">
                      {driveReady
                        ? '已绑定 Drive 存储账号，支持数据集同步与 Sidecar 自动回传训练产物。'
                        : '尚未绑定 Google Drive 存储账号，请前往「设置 → Google 账号」连接 Drive。'}
                    </p>
                  </div>
                  <span className={`pill ${driveReady ? 'solid' : 'danger'}`}>
                    {driveReady ? '已绑定' : '未绑定'}
                  </span>
                </div>
              </div>

              <div className="actions">
                <button
                  type="button"
                  className="button secondary small"
                  disabled={busy}
                  onClick={() => void loadSetup(true, true)}
                >
                  <RefreshCw size={14} aria-hidden />刷新 CU 余额与检查状态
                </button>
                {onOpenSettings && (sshEligibleCount === 0 || !driveReady) && (
                  <button
                    type="button"
                    className="button small"
                    onClick={() => {
                      dialog.current?.close();
                      onOpenSettings();
                    }}
                  >
                    前往「设置」配置 Google 账号
                  </button>
                )}
              </div>
            </section>
          )}

          {step === 2 && (
            <section className={styles.stack} aria-label={STEPS[1].title}>
              <h3>第二步：选择访问入口并运行免开机预检</h3>

              <div className={styles.nativeModeCards} role="group" aria-label="原生 Fizgig 访问模式">
                <button
                  type="button"
                  className={styles.nativeModeCard}
                  aria-pressed={entryMode === 'domain'}
                  disabled={busy || data.active_session_locked}
                  onClick={() => { setEntryMode('domain'); setDiag(null); setError(''); setNotice(''); }}
                >
                  <strong>独立 HTTPS 域名（推荐）</strong>
                  <span>通过 Nginx / Caddy 反代到 Studio 主端口 {data.bind_port}，适合公网 HTTPS 与手机访问</span>
                </button>
                <button
                  type="button"
                  className={styles.nativeModeCard}
                  aria-pressed={entryMode === 'port'}
                  disabled={busy || data.active_session_locked}
                  onClick={() => { setEntryMode('port'); setDiag(null); setError(''); setNotice(''); }}
                >
                  <strong>独立本地端口（无域名）</strong>
                  <span>Studio 立即监听独立端口（如 {data.suggested_port || 8790}），无需额外域名与反代</span>
                </button>
              </div>

              {entryMode === 'domain' ? (
                <>
                  <label className="field">
                    <span className={styles.wizardFieldHead}>
                      <span>原生 Fizgig 独立域名（LORA_FIZGIG_PUBLIC_URL）</span>
                      <span className="pill">{sourceLabel(data.sources.public_url)}</span>
                    </span>
                    <input
                      type="url"
                      autoCapitalize="none"
                      spellCheck={false}
                      disabled={busy || data.active_session_locked}
                      placeholder="https://fizgig.example.com"
                      value={publicUrl}
                      onChange={(e) => setPublicUrl(e.target.value)}
                    />
                    <span className="muted small">
                      独立 HTTPS 源地址，不能与 Studio 域名（{data.site_url || 'SITE_URL'}）
                      {data.native_comfy_url ? `或原生 ComfyUI 域名（${data.native_comfy_url}）` : ''}
                      相同。将 DNS 指向本服务器并反代到本地端口 <code>{data.bind_port}</code>。
                    </span>
                  </label>

                  <div className={styles.wizardCodeBox}>
                    <div className={styles.wizardCodeHead}>
                      <div className="actions">
                        <button
                          type="button"
                          className={`button small ${proxyTab === 'nginx' ? '' : 'secondary'}`}
                          onClick={() => setProxyTab('nginx')}
                        >
                          Nginx 配置
                        </button>
                        <button
                          type="button"
                          className={`button small ${proxyTab === 'caddy' ? '' : 'secondary'}`}
                          onClick={() => setProxyTab('caddy')}
                        >
                          Caddy 配置
                        </button>
                      </div>
                      <button
                        type="button"
                        className="button secondary small"
                        onClick={() => void copyText(proxySnippet, `${proxyTab === 'nginx' ? 'Nginx' : 'Caddy'} 反代配置`)}
                      >
                        <Copy size={13} aria-hidden />复制配置
                      </button>
                    </div>
                    <pre className={styles.diagnostics}>{proxySnippet}</pre>
                    <p className="muted small">
                      整个子域名所有路径全部转给 Studio 主端口 <code>{data.bind_port}</code>，务必保留原始 <code>Host</code> 头、开启 WebSocket 升级并关闭代理缓冲。
                    </p>
                  </div>
                </>
              ) : (
                <div className={styles.inlinePanel}>
                  <label className="field">
                    <span className={styles.wizardFieldHead}>
                      <span>独立监听端口（LORA_FIZGIG_LISTEN_PORT）</span>
                      <span className="pill">{sourceLabel(data.sources.listen_port)}</span>
                    </span>
                    <input
                      type="number"
                      min={1024}
                      max={65535}
                      step={1}
                      disabled={busy || data.active_session_locked}
                      value={listenPort}
                      onChange={(e) => setListenPort(e.target.value)}
                      placeholder={String(data.suggested_port || 8790)}
                    />
                    <span className="muted small">
                      1024–65535 之间，不能与 Studio 主端口（<code>{data.bind_port}</code>）或原生 ComfyUI 独立端口冲突。保存后后端会立即热启明文 HTTP 监听（<code>http://…</code>）；若使用 Docker Compose 部署，需同步在 <code>api.ports</code> 中映射该端口。
                    </span>
                  </label>

                  <label style={{ display: 'inline-flex', alignItems: 'center', gap: 8, marginTop: 8 }}>
                    <input
                      type="checkbox"
                      checked={allowLan}
                      disabled={busy || data.active_session_locked}
                      onChange={(e) => setAllowLan(e.target.checked)}
                    />
                    <span className="small">允许局域网访问（绑定 <code>0.0.0.0</code>；不勾选仅本机 <code>127.0.0.1</code> 可访问）</span>
                  </label>

                  <div className="actions" style={{ marginTop: 8 }}>
                    <span className={`pill ${data.listener.active ? 'solid' : data.listener.error ? 'danger' : ''}`}>
                      {data.listener.active
                        ? `监听中：${data.listener.host || '127.0.0.1'}:${data.listener.port}`
                        : data.listener.error
                          ? `监听失败：${data.listener.error}`
                          : '尚未启动独立监听'}
                    </span>
                  </div>
                </div>
              )}

              <div className="actions">
                <button
                  type="button"
                  className="button"
                  disabled={busy || data.active_session_locked || (entryMode === 'domain' ? !publicUrl.trim() : !portValid)}
                  onClick={() => void saveAndDiagnose(true)}
                >
                  <ShieldCheck size={16} aria-hidden />
                  {saving ? '正在保存…' : diagnosing ? '正在运行预检…' : '保存配置并运行预检'}
                </button>
                <button
                  type="button"
                  className="button secondary"
                  disabled={busy || data.active_session_locked || (entryMode === 'domain' ? !publicUrl.trim() : !portValid)}
                  onClick={() => void saveAndDiagnose(false)}
                >
                  仅保存
                </button>
                <button
                  type="button"
                  className="button secondary"
                  disabled={busy}
                  onClick={() => void runDiagnose()}
                >
                  <RefreshCw size={14} aria-hidden />
                  {diagnosing ? '预检中…' : '仅运行预检'}
                </button>
              </div>

              {diag && (
                <div className={styles.inlinePanel}>
                  <div className="actions nativeApiHeading">
                    <strong>免开机预检结果</strong>
                    <span className={`pill ${diag.ok ? 'solid' : 'danger'}`}>
                      {diag.ok ? (diag.has_warnings ? '通过（含提示）' : '全部通过') : '存在未通过项'}
                    </span>
                  </div>
                  <div className={styles.wizardCheckList}>
                    {diag.checks.map((item) => (
                      <div key={item.id} className={styles.wizardCheckRow}>
                        <div>
                          <div className={styles.wizardCheckTitle}>
                            {item.status === 'pass' && <CheckCircle2 size={15} aria-hidden />}
                            {item.status === 'warn' && <AlertTriangle size={15} aria-hidden />}
                            {item.status === 'fail' && <XCircle size={15} aria-hidden />}
                            <strong>{item.label}</strong>
                          </div>
                          <p className="muted small">{item.detail}</p>
                          {item.hint && <p className={item.status === 'fail' ? styles.errorText : 'muted small'}>{item.hint}</p>}
                        </div>
                        <span className={`pill ${item.status === 'pass' ? 'solid' : item.status === 'fail' ? 'danger' : ''}`}>
                          {item.status === 'pass' ? '通过' : item.status === 'warn' ? '提示' : item.status === 'fail' ? '未通过' : '跳过'}
                        </span>
                      </div>
                    ))}
                  </div>
                  {diag.ok && (
                    <p className="status" role="status">
                      原生 Fizgig 入口与环境预检通过！现在可以关闭向导并直接启动工作台。
                    </p>
                  )}
                </div>
              )}

              {data.has_db_override && (
                <div className={styles.inlinePanel}>
                  <div className="actions">
                    {confirmClear ? (
                      <>
                        <span className="muted small">确认清除网页保存的配置并回退服务器 .env 环境变量？</span>
                        <button
                          type="button"
                          className="button danger small"
                          disabled={busy || data.active_session_locked}
                          onClick={() => void clearDbConfig()}
                        >
                          确认清除
                        </button>
                        <button type="button" className="button ghost small" disabled={busy} onClick={() => setConfirmClear(false)}>
                          取消
                        </button>
                      </>
                    ) : (
                      <button
                        type="button"
                        className="button ghost small"
                        disabled={busy || data.active_session_locked}
                        onClick={() => setConfirmClear(true)}
                      >
                        清除网页配置（回退 .env）
                      </button>
                    )}
                  </div>
                </div>
              )}
            </section>
          )}

          <div className={styles.wizardFooter}>
            <button
              type="button"
              className="button secondary"
              disabled={step === 1 || busy}
              onClick={() => setStep(1)}
            >
              <ChevronLeft size={15} aria-hidden />上一步
            </button>
            <span className="muted small">第 {step} / {STEPS.length} 步</span>
            {step < 2 ? (
              <button
                type="button"
                className="button"
                disabled={busy}
                onClick={() => setStep(2)}
              >
                下一步<ChevronRight size={15} aria-hidden />
              </button>
            ) : (
              <button
                type="button"
                className="button secondary"
                disabled={busy}
                onClick={() => dialog.current?.close()}
              >
                完成并关闭
              </button>
            )}
          </div>
        </div>
      )}
    </dialog>
  </>;
}
