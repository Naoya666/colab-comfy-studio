import { useEffect, useMemo, useRef, useState, type DragEvent, type KeyboardEvent } from 'react';
import {
  AlertTriangle,
  BookOpen,
  Check,
  CheckCircle2,
  Copy,
  ExternalLink,
  FileJson,
  Info,
  KeyRound,
  Lock,
  RefreshCw,
  ShieldCheck,
  Upload,
  X,
} from 'lucide-react';
import {
  apiMessage,
  getGoogleAccounts,
  getGoogleClientConfig,
  saveGoogleClientConfig,
  type GoogleClientConfig,
} from '../lib/gpu-api';
import { Segmented } from './ui';
import oauthStyles from './GoogleOAuthSetup.module.css';

const CLIENT_ID_PATTERN = /^[0-9]{3,32}-[A-Za-z0-9_-]{3,128}\.apps\.googleusercontent\.com$/;
const MAX_JSON_BYTES = 65536;
const MIN_SECRET_LEN = 8;
const MAX_SECRET_LEN = 4096;

const GCP_LINKS = {
  driveApi: 'https://console.cloud.google.com/apis/library/drive.googleapis.com',
  colabApi: 'https://console.cloud.google.com/apis/library/colaboratory.googleapis.com',
  audience: 'https://console.cloud.google.com/auth/audience',
  scopes: 'https://console.cloud.google.com/auth/scopes',
  createClient: 'https://console.cloud.google.com/auth/clients/create',
} as const;

const DRIVE_SCOPE = 'https://www.googleapis.com/auth/drive.file';
const COLAB_SCOPE = 'https://www.googleapis.com/auth/colaboratory';

type ImportMode = 'json' | 'manual';

interface ParsedClientFile {
  fileName: string;
  payload: Record<string, unknown>;
  clientId: string;
  clientIdValid: boolean;
  secretValid: boolean;
  redirectUris: string[];
}

function maskClientId(value: string | null | undefined): string {
  if (!value) return '';
  const trimmed = value.trim();
  const suffix = '.apps.googleusercontent.com';
  if (trimmed.endsWith(suffix)) {
    const head = trimmed.slice(0, -suffix.length);
    if (head.length > 18) {
      return `${head.slice(0, 14)}…${head.slice(-4)}${suffix}`;
    }
    return trimmed;
  }
  if (trimmed.length > 32) {
    return `${trimmed.slice(0, 16)}…${trimmed.slice(-10)}`;
  }
  return trimmed;
}

function sourceBadgeLabel(source: string | undefined): string {
  if (source === 'encrypted_database') return '数据库加密存储';
  if (source === 'environment') return '环境变量 (.env)';
  return '已配置';
}

function parseWebClientJson(rawText: string, fileName: string): ParsedClientFile {
  let value: unknown;
  try {
    value = JSON.parse(rawText);
  } catch {
    throw new Error('JSON 文件格式无法解析，请重新从 Google Cloud 下载原始客户端 JSON');
  }
  if (!value || typeof value !== 'object' || Array.isArray(value)) {
    throw new Error('请选择 Web 应用客户端 JSON，不是桌面客户端或服务账号密钥');
  }
  const record = value as Record<string, unknown>;
  if ('installed' in record || !('web' in record)) {
    throw new Error('请选择 Web 应用客户端 JSON，不是桌面客户端或服务账号密钥');
  }
  const web = record.web;
  if (!web || typeof web !== 'object' || Array.isArray(web)) {
    throw new Error('客户端 JSON 中的 web 字段格式无效');
  }
  const webObj = web as Record<string, unknown>;
  const rawClientId = typeof webObj.client_id === 'string' ? webObj.client_id.trim() : '';
  const rawSecret = typeof webObj.client_secret === 'string' ? webObj.client_secret : '';
  const redirectUris = Array.isArray(webObj.redirect_uris)
    ? webObj.redirect_uris.filter((item): item is string => typeof item === 'string').map((item) => item.trim())
    : [];

  return {
    fileName,
    payload: record,
    clientId: rawClientId,
    clientIdValid: CLIENT_ID_PATTERN.test(rawClientId),
    secretValid: rawSecret.length >= MIN_SECRET_LEN && rawSecret.length <= MAX_SECRET_LEN,
    redirectUris,
  };
}

export function GoogleOAuthSetup({
  accounts: suppliedAccounts,
  onConfigured,
  onStatusChange,
}: {
  accounts?: Array<{ account_id: string; alias?: string | null }>;
  onConfigured: () => void;
  onStatusChange?: (configured: boolean) => void;
}) {
  const [accounts, setAccounts] = useState<Array<{ account_id: string; alias?: string | null }>>(suppliedAccounts || []);
  const [accountId, setAccountId] = useState('');
  const [config, setConfig] = useState<GoogleClientConfig | null>(null);
  const [loadingConfig, setLoadingConfig] = useState(true);
  const [importMode, setImportMode] = useState<ImportMode>('json');
  const [clientId, setClientId] = useState('');
  const [clientSecret, setClientSecret] = useState('');
  const [parsedFile, setParsedFile] = useState<ParsedClientFile | null>(null);
  const [dragging, setDragging] = useState(false);
  const [confirmed, setConfirmed] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const [notice, setNotice] = useState('');
  const [copiedKey, setCopiedKey] = useState<string | null>(null);
  const [showGuideWhenConfigured, setShowGuideWhenConfigured] = useState(false);
  const [showEditorWhenConfigured, setShowEditorWhenConfigured] = useState(false);

  const configRequest = useRef(0);
  const targetGeneration = useRef(0);
  const saveRequest = useRef(0);
  const copyTimerRef = useRef<number | null>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);
  const onStatusChangeRef = useRef(onStatusChange);
  onStatusChangeRef.current = onStatusChange;

  const origin = typeof window !== 'undefined' ? window.location.origin : '';
  const callback = config?.redirect_uri || `${origin}/api/gpu/auth/google/callback`;
  const isConfigured = Boolean(config?.configured);
  const showGuide = !isConfigured || showGuideWhenConfigured;
  const showEditor = !isConfigured || showEditorWhenConfigured;

  useEffect(() => () => {
    if (copyTimerRef.current !== null) {
      window.clearTimeout(copyTimerRef.current);
    }
  }, []);

  useEffect(() => {
    if (suppliedAccounts) {
      setAccounts(suppliedAccounts);
      return;
    }
    const generation = targetGeneration.current;
    let alive = true;
    getGoogleAccounts()
      .then((next) => {
        if (alive && generation === targetGeneration.current) setAccounts(next);
      })
      .catch((cause) => {
        if (alive && generation === targetGeneration.current) setError(apiMessage(cause));
      });
    return () => {
      alive = false;
    };
  }, [suppliedAccounts]);

  useEffect(() => {
    const requestId = ++configRequest.current;
    let alive = true;
    setConfig(null);
    setLoadingConfig(true);
    getGoogleClientConfig(accountId || undefined)
      .then((next) => {
        if (alive && requestId === configRequest.current) {
          setConfig(next);
          setLoadingConfig(false);
          if (!accountId) {
            onStatusChangeRef.current?.(Boolean(next.configured));
          }
        }
      })
      .catch((cause) => {
        if (alive && requestId === configRequest.current) {
          setLoadingConfig(false);
          setError(apiMessage(cause));
        }
      });
    return () => {
      alive = false;
    };
  }, [accountId]);

  function clearDraft() {
    setClientId('');
    setClientSecret('');
    setParsedFile(null);
    setConfirmed(false);
    setError('');
    setNotice('');
  }

  function changeTarget(nextAccountId: string) {
    // Invalidate in-flight reads before React runs the next effect cleanup.
    targetGeneration.current += 1;
    configRequest.current += 1;
    setAccountId(nextAccountId);
    setConfig(null);
    setShowGuideWhenConfigured(false);
    setShowEditorWhenConfigured(false);
    clearDraft();
  }

  async function copyText(key: string, value: string, label: string) {
    try {
      await navigator.clipboard.writeText(value);
      setCopiedKey(key);
      if (copyTimerRef.current !== null) {
        window.clearTimeout(copyTimerRef.current);
      }
      copyTimerRef.current = window.setTimeout(() => {
        setCopiedKey((current) => (current === key ? null : current));
      }, 2000);
      setNotice(`已复制${label}`);
      setError('');
    } catch {
      setNotice(`无法直接写入剪贴板，请手动全选复制${label}`);
    }
  }

  async function handleClientFile(file: File | null | undefined) {
    if (!file) return;
    setError('');
    setNotice('');
    try {
      if (file.size > MAX_JSON_BYTES) {
        throw new Error('客户端 JSON 文件过大（上限 64 KB）');
      }
      const parsed = parseWebClientJson(await file.text(), file.name);
      setParsedFile(parsed);
      setClientId('');
      setClientSecret('');
      setImportMode('json');
      setNotice('已读取并预检客户端 JSON，确认信息无误后点击下方保存。');
    } catch (cause) {
      setParsedFile(null);
      setError(apiMessage(cause));
    }
  }

  function handleDrop(event: DragEvent<HTMLDivElement>) {
    event.preventDefault();
    setDragging(false);
    const file = event.dataTransfer.files?.[0];
    void handleClientFile(file);
  }

  function handleDropzoneKeyDown(event: KeyboardEvent<HTMLDivElement>) {
    if (event.key === 'Enter' || event.key === ' ') {
      event.preventDefault();
      fileInputRef.current?.click();
    }
  }

  const fileCallbackMatched = useMemo(() => {
    if (!parsedFile) return false;
    return parsedFile.redirectUris.includes(callback);
  }, [parsedFile, callback]);

  const manualClientIdTrimmed = clientId.trim();
  const manualClientIdValid = !manualClientIdTrimmed || CLIENT_ID_PATTERN.test(manualClientIdTrimmed);
  const manualSecretValid = !clientSecret || (clientSecret.length >= MIN_SECRET_LEN && clientSecret.length <= MAX_SECRET_LEN);

  const canSubmit = useMemo(() => {
    if (busy || !confirmed) return false;
    if (importMode === 'json') {
      if (!parsedFile) return false;
      if (!parsedFile.clientIdValid || !parsedFile.secretValid) return false;
      if (config?.redirect_uri && !fileCallbackMatched) return false;
      return true;
    }
    return (
      CLIENT_ID_PATTERN.test(manualClientIdTrimmed)
      && clientSecret.length >= MIN_SECRET_LEN
      && clientSecret.length <= MAX_SECRET_LEN
    );
  }, [
    busy,
    confirmed,
    importMode,
    parsedFile,
    config?.redirect_uri,
    fileCallbackMatched,
    manualClientIdTrimmed,
    clientSecret,
  ]);

  async function save() {
    if (!canSubmit) return;
    const targetAccountId = accountId;
    const targetRequestId = configRequest.current;
    const saveId = ++saveRequest.current;
    setBusy(true);
    setError('');
    setNotice('');
    try {
      const body = importMode === 'json' && parsedFile
        ? { account_id: targetAccountId || undefined, client_json: parsedFile.payload, confirmed: true as const }
        : {
            account_id: targetAccountId || undefined,
            client_id: manualClientIdTrimmed,
            client_secret: clientSecret,
            confirmed: true as const,
          };
      const next = await saveGoogleClientConfig(body);
      if (saveId !== saveRequest.current || targetRequestId !== configRequest.current) return;
      setConfig(next);
      setClientId('');
      setClientSecret('');
      setParsedFile(null);
      setConfirmed(false);
      setShowEditorWhenConfigured(false);
      setNotice('应用配置已加密保存。下一步可在上方账号卡片完成「Google Drive 授权」或绑定「官方 REST API 抢卡通道」；不会自动开 GPU。');
      if (!targetAccountId) {
        onStatusChange?.(Boolean(next.configured));
      }
      onConfigured();
    } catch (cause) {
      if (saveId === saveRequest.current && targetRequestId === configRequest.current) {
        setError(apiMessage(cause));
      }
    } finally {
      if (saveId === saveRequest.current) setBusy(false);
    }
  }

  function renderRedirectParams(includeAriaOnCallback: boolean) {
    return (
      <div className={oauthStyles.copyGroup}>
        {origin && (
          <div className={oauthStyles.copyItem}>
            <div className={oauthStyles.copyItemHead}>
              <span className={oauthStyles.copyItemLabel}>已获授权的 JavaScript 来源</span>
              <span className={oauthStyles.copyItemNote}>填写当前站点源地址</span>
            </div>
            <div className={oauthStyles.copyRow}>
              <code className={oauthStyles.copyValueCode}>{origin}</code>
              <button
                type="button"
                className={oauthStyles.copyBtn}
                data-copied={copiedKey === 'origin'}
                onClick={() => void copyText('origin', origin, 'JavaScript 来源')}
              >
                {copiedKey === 'origin'
                  ? <Check size={14} strokeWidth={2} aria-hidden />
                  : <Copy size={14} strokeWidth={1.7} aria-hidden />}
                <span>{copiedKey === 'origin' ? '已复制' : '复制'}</span>
              </button>
            </div>
          </div>
        )}

        <div className={oauthStyles.copyItem}>
          <div className={oauthStyles.copyItemHead}>
            <span className={oauthStyles.copyItemLabel}>
              已获授权的重定向 URI（授权回调地址）
              <span className={oauthStyles.tagRequired}>必须完全一致</span>
            </span>
          </div>
          <div className={oauthStyles.copyRow}>
            <input
              aria-label={includeAriaOnCallback ? 'Google OAuth 回调地址' : '当前授权回调地址'}
              className={oauthStyles.copyValueInput}
              readOnly
              value={callback}
              onFocus={(event) => event.target.select()}
            />
            <button
              type="button"
              className={oauthStyles.copyBtn}
              data-copied={copiedKey === 'callback'}
              onClick={() => void copyText('callback', callback, '回调地址')}
            >
              {copiedKey === 'callback'
                ? <Check size={14} strokeWidth={2} aria-hidden />
                : <Copy size={14} strokeWidth={1.7} aria-hidden />}
              <span>{copiedKey === 'callback' ? '已复制' : '复制'}</span>
            </button>
          </div>
        </div>
      </div>
    );
  }

  function renderImportEditor() {
    return (
      <div className={oauthStyles.editorPanel}>
        <Segmented<ImportMode>
          ariaLabel="选择 OAuth 客户端导入方式"
          value={importMode}
          onChange={(nextMode) => {
            setImportMode(nextMode);
            setError('');
          }}
          options={[
            {
              value: 'json',
              label: '导入客户端 JSON（推荐）',
              icon: <FileJson size={15} strokeWidth={1.7} aria-hidden />,
            },
            {
              value: 'manual',
              label: '手动填写 ID / Secret',
              icon: <KeyRound size={15} strokeWidth={1.7} aria-hidden />,
            },
          ]}
        />

        {importMode === 'json' ? (
          <>
            <input
              ref={fileInputRef}
              data-testid="google-client-file"
              hidden
              type="file"
              accept="application/json,.json"
              onChange={(event) => {
                const file = event.target.files?.[0];
                event.target.value = '';
                void handleClientFile(file);
              }}
            />

            {!parsedFile ? (
              <div
                role="button"
                tabIndex={0}
                className={oauthStyles.dropzone}
                data-dragging={dragging}
                onClick={() => fileInputRef.current?.click()}
                onKeyDown={handleDropzoneKeyDown}
                onDragOver={(event) => {
                  event.preventDefault();
                  if (!dragging) setDragging(true);
                }}
                onDragLeave={() => setDragging(false)}
                onDrop={handleDrop}
              >
                <span className={oauthStyles.dropzoneIcon} aria-hidden>
                  <Upload size={17} strokeWidth={1.7} />
                </span>
                <span className={oauthStyles.dropzoneTitle}>点击选择或拖拽 Google 客户端 JSON 到此处</span>
                <span className={oauthStyles.dropzoneHint}>
                  支持从 Google Cloud 下载的 Web 应用 JSON（client_secret_*.json，上限 64 KB）
                </span>
              </div>
            ) : (
              <div className={oauthStyles.filePreview}>
                <div className={oauthStyles.filePreviewHead}>
                  <span className={oauthStyles.fileNameGroup}>
                    <FileJson size={16} strokeWidth={1.7} aria-hidden />
                    <span className={oauthStyles.fileNameText}>{parsedFile.fileName}</span>
                  </span>
                  <div className={oauthStyles.filePreviewActions}>
                    <button
                      type="button"
                      className="button secondary small"
                      disabled={busy}
                      onClick={() => fileInputRef.current?.click()}
                    >
                      重新选择
                    </button>
                    <button
                      type="button"
                      className="button ghost small"
                      disabled={busy}
                      onClick={() => {
                        setParsedFile(null);
                        setNotice('');
                        setError('');
                      }}
                    >
                      <X size={14} strokeWidth={1.8} aria-hidden />
                      移除
                    </button>
                  </div>
                </div>

                <ul className={oauthStyles.preflightList}>
                  <li className={oauthStyles.preflightItem} data-state={parsedFile.clientIdValid ? 'ok' : 'error'}>
                    {parsedFile.clientIdValid
                      ? <CheckCircle2 size={14} strokeWidth={1.8} aria-hidden />
                      : <AlertTriangle size={14} strokeWidth={1.8} aria-hidden />}
                    <span>
                      {parsedFile.clientIdValid
                        ? `Client ID 有效：${maskClientId(parsedFile.clientId)}`
                        : 'Client ID 格式无效，请确认上传的是完整的 Web 应用客户端 JSON'}
                    </span>
                  </li>
                  <li className={oauthStyles.preflightItem} data-state={parsedFile.secretValid ? 'ok' : 'error'}>
                    {parsedFile.secretValid
                      ? <CheckCircle2 size={14} strokeWidth={1.8} aria-hidden />
                      : <AlertTriangle size={14} strokeWidth={1.8} aria-hidden />}
                    <span>
                      {parsedFile.secretValid
                        ? '已检测到 Client Secret（仅提交后加密存库，不会在页面回显）'
                        : '缺少有效的 Client Secret（长度需至少 8 位）'}
                    </span>
                  </li>
                  <li
                    className={oauthStyles.preflightItem}
                    data-state={fileCallbackMatched ? 'ok' : 'warn'}
                  >
                    {fileCallbackMatched
                      ? <CheckCircle2 size={14} strokeWidth={1.8} aria-hidden />
                      : <AlertTriangle size={14} strokeWidth={1.8} aria-hidden />}
                    <span>
                      {fileCallbackMatched
                        ? '重定向 URI 已包含当前回调地址，可直接保存'
                        : '重定向 URI 中未包含当前回调地址，后端校验会拒绝保存；请先在 GCP 补填上方重定向 URI 后重新下载 JSON'}
                    </span>
                  </li>
                </ul>
              </div>
            )}
          </>
        ) : (
          <div className={oauthStyles.manualGrid}>
            <label className="field">
              <span>Client ID</span>
              <input
                autoComplete="off"
                autoCapitalize="none"
                spellCheck={false}
                placeholder="例如：1234567890-xxxxx.apps.googleusercontent.com"
                value={clientId}
                disabled={busy}
                onChange={(event) => setClientId(event.target.value)}
              />
              {!manualClientIdValid && (
                <span className={oauthStyles.fieldHintError}>
                  格式应以 <code>.apps.googleusercontent.com</code> 结尾
                </span>
              )}
            </label>
            <label className="field">
              <span>Client Secret</span>
              <input
                type="password"
                autoComplete="new-password"
                placeholder="例如：GOCSPX-..."
                value={clientSecret}
                disabled={busy}
                onChange={(event) => setClientSecret(event.target.value)}
              />
              {!manualSecretValid ? (
                <span className={oauthStyles.fieldHintError}>Client Secret 长度至少为 8 位</span>
              ) : (
                <span className={oauthStyles.fieldHint}>
                  手动填写时请确保已在 GCP 客户端中填入上方「已获授权的重定向 URI」
                </span>
              )}
            </label>
          </div>
        )}

        <label className={oauthStyles.confirmBox}>
          <input
            type="checkbox"
            checked={confirmed}
            disabled={busy}
            onChange={(event) => setConfirmed(event.target.checked)}
          />
          <span>这是我自己的 Google 应用，确认加密保存到本站后端。</span>
        </label>

        <div className={oauthStyles.saveRow}>
          <span className={oauthStyles.securityNote}>
            <Lock size={13} strokeWidth={1.7} aria-hidden />
            授权与保存不会产生 GPU 费用；请勿把客户端 JSON 或 Secret 发给他人
          </span>
          <button
            className="button"
            type="button"
            disabled={!canSubmit}
            onClick={() => void save()}
          >
            {busy ? '保存中…' : isConfigured ? '更新 OAuth 应用配置' : '保存 OAuth 应用配置'}
          </button>
        </div>
      </div>
    );
  }

  return (
    <section className={oauthStyles.root} aria-label="Google OAuth 应用配置">
      {/* 顶部状态与配置目标 */}
      <div className={oauthStyles.statusCard} data-configured={isConfigured}>
        <div className={oauthStyles.statusTop}>
          <div className={oauthStyles.statusLead}>
            <span className={oauthStyles.statusIcon} data-state={isConfigured ? 'ok' : 'idle'} aria-hidden>
              {isConfigured ? <ShieldCheck size={18} strokeWidth={1.8} /> : <KeyRound size={18} strokeWidth={1.7} />}
            </span>
            <div className={oauthStyles.statusMeta}>
              <div className={oauthStyles.statusTitleRow}>
                <span className={oauthStyles.statusTitle}>
                  {loadingConfig
                    ? '正在读取 Web OAuth 应用状态…'
                    : isConfigured
                      ? 'Web OAuth 应用已配置'
                      : '尚未配置 Web OAuth 应用'}
                </span>
                {!loadingConfig && isConfigured && (
                  <span className="pill solid">{sourceBadgeLabel(config?.source)}</span>
                )}
                {!loadingConfig && !isConfigured && <span className="pill">待配置</span>}
              </div>
              {isConfigured && config?.client_id ? (
                <span className={oauthStyles.clientIdChip} title={config.client_id}>
                  Client ID: {maskClientId(config.client_id)}
                </span>
              ) : (
                <span className={oauthStyles.statusSub}>
                  {loadingConfig
                    ? '正在检查当前目标的 OAuth 客户端配置'
                    : '按下方 4 步创建自己的 GCP Web 客户端并导入，即可启用 Drive 存储与官方 REST API 抢卡通道'}
                </span>
              )}
            </div>
          </div>

          <label className={oauthStyles.scopePicker}>
            <span className={oauthStyles.scopePickerLabel}>配置目标</span>
            <select
              aria-label="OAuth 配置目标"
              value={accountId}
              disabled={busy}
              onChange={(event) => changeTarget(event.target.value)}
            >
              <option value="">共享默认应用（推荐）</option>
              {accounts.map((account) => (
                <option key={account.account_id} value={account.account_id}>
                  账号专用 · {account.alias || account.account_id}
                </option>
              ))}
            </select>
          </label>
        </div>

        <div className={oauthStyles.statusFooter}>
          <span className={oauthStyles.scopeHint}>
            {accountId
              ? '账号专用应用只影响当前选中的 Google 账号，不会影响其他账号或共享默认配置。'
              : '共享默认应用仅服务于依赖共享配置的 Drive 与官方 REST API 连接，不影响 Colab CLI 算力底座凭据。'}
          </span>

          {isConfigured && (
            <div className={oauthStyles.statusActions}>
              <button
                type="button"
                className="button secondary small"
                onClick={() => setShowGuideWhenConfigured((prev) => !prev)}
              >
                <BookOpen size={14} strokeWidth={1.7} aria-hidden />
                {showGuideWhenConfigured ? '收起配置指引' : '查看配置指引'}
              </button>
              <button
                type="button"
                className="button secondary small"
                onClick={() => setShowEditorWhenConfigured((prev) => !prev)}
              >
                <RefreshCw size={14} strokeWidth={1.7} aria-hidden />
                {showEditorWhenConfigured ? '收起更换表单' : '更换 OAuth 客户端'}
              </button>
            </div>
          )}
        </div>
      </div>

      {/* 场景区分说明 */}
      <div className={oauthStyles.callout}>
        <Info size={16} strokeWidth={1.7} aria-hidden />
        <span>
          <strong>适用范围：</strong>Drive 存储与官方 REST API 抢卡通道共用（需在 GCP 启用 <strong>Google Drive API</strong> 与 <strong>Colaboratory API</strong>）。常规 Colab CLI 基础底座无需此配置，可直接在上方点击「Colab CLI 授权」。
        </span>
      </div>

      {/* 已配置且折叠指引时，直接提供常用回调参数速查 */}
      {isConfigured && !showGuide && renderRedirectParams(true)}

      {/* 已配置且仅展开更换表单时，无需展开 1~3 步即可直接替换 */}
      {isConfigured && !showGuide && showEditor && (
        <div className={oauthStyles.stepCard}>
          <div className={oauthStyles.stepHeader}>
            <div className={oauthStyles.stepTitleGroup}>
              <span className={oauthStyles.stepNum} aria-hidden>
                <RefreshCw size={12} strokeWidth={2.2} />
              </span>
              <span className={oauthStyles.stepTitle}>更换 Google Web OAuth 客户端</span>
            </div>
          </div>
          {renderImportEditor()}
        </div>
      )}

      {/* 4 步可交互配置指引 */}
      {showGuide && (
        <ol className={oauthStyles.steps}>
          {/* 步骤 1 */}
          <li className={oauthStyles.stepCard}>
            <div className={oauthStyles.stepHeader}>
              <div className={oauthStyles.stepTitleGroup}>
                <span className={oauthStyles.stepNum}>1</span>
                <span className={oauthStyles.stepTitle}>在 Google Cloud 创建项目并启用 API</span>
              </div>
            </div>
            <p className={oauthStyles.stepDesc}>
              新建或选择一个个人 GCP 项目，并按需启用下方两个 API（点按钮可直达对应页面）：
            </p>
            <div className={oauthStyles.stepLinks}>
              <a
                className={oauthStyles.extLink}
                href={GCP_LINKS.driveApi}
                target="_blank"
                rel="noreferrer noopener"
              >
                <span>Google Drive API</span>
                <span className={oauthStyles.tagRequired}>必填 · 存储</span>
                <ExternalLink size={13} strokeWidth={1.8} aria-hidden />
              </a>
              <a
                className={oauthStyles.extLink}
                href={GCP_LINKS.colabApi}
                target="_blank"
                rel="noreferrer noopener"
              >
                <span>Colaboratory API</span>
                <span className={oauthStyles.tagOptional}>可选 · REST 抢卡</span>
                <ExternalLink size={13} strokeWidth={1.8} aria-hidden />
              </a>
            </div>
          </li>

          {/* 步骤 2 */}
          <li className={oauthStyles.stepCard}>
            <div className={oauthStyles.stepHeader}>
              <div className={oauthStyles.stepTitleGroup}>
                <span className={oauthStyles.stepNum}>2</span>
                <span className={oauthStyles.stepTitle}>配置 Google Auth Platform（受众与权限）</span>
              </div>
              <div className={oauthStyles.stepLinks}>
                <a
                  className={oauthStyles.extLink}
                  href={GCP_LINKS.audience}
                  target="_blank"
                  rel="noreferrer noopener"
                >
                  <span>受众与测试用户</span>
                  <ExternalLink size={13} strokeWidth={1.8} aria-hidden />
                </a>
                <a
                  className={oauthStyles.extLink}
                  href={GCP_LINKS.scopes}
                  target="_blank"
                  rel="noreferrer noopener"
                >
                  <span>数据访问（Scopes）</span>
                  <ExternalLink size={13} strokeWidth={1.8} aria-hidden />
                </a>
              </div>
            </div>
            <p className={oauthStyles.stepDesc}>
              填写应用名称并将受众选为 <strong>外部（External）</strong>；若处于 <strong>测试（Testing）</strong> 模式，务必把要授权的 Google 邮箱加入 <strong>测试用户（Test users）</strong>，否则授权时会报 <code>403 access_denied</code>。
            </p>
            <div className={oauthStyles.copyGroup}>
              <div className={oauthStyles.copyItem}>
                <div className={oauthStyles.copyItemHead}>
                  <span className={oauthStyles.copyItemLabel}>
                    Google Drive 最小权限
                    <span className={oauthStyles.tagRequired}>必填 · Drive</span>
                  </span>
                  <span className={oauthStyles.copyItemNote}>仅访问本站创建的目录，按客户端隔离</span>
                </div>
                <div className={oauthStyles.copyRow}>
                  <code className={oauthStyles.copyValueCode}>{DRIVE_SCOPE}</code>
                  <button
                    type="button"
                    className={oauthStyles.copyBtn}
                    data-copied={copiedKey === 'scope-drive'}
                    onClick={() => void copyText('scope-drive', DRIVE_SCOPE, 'Drive 权限地址')}
                  >
                    {copiedKey === 'scope-drive'
                      ? <Check size={14} strokeWidth={2} aria-hidden />
                      : <Copy size={14} strokeWidth={1.7} aria-hidden />}
                    <span>{copiedKey === 'scope-drive' ? '已复制' : '复制'}</span>
                  </button>
                </div>
              </div>

              <div className={oauthStyles.copyItem}>
                <div className={oauthStyles.copyItemHead}>
                  <span className={oauthStyles.copyItemLabel}>
                    官方 REST API 权限
                    <span className={oauthStyles.tagOptional}>可选 · REST 抢卡</span>
                  </span>
                  <span className={oauthStyles.copyItemNote}>单独解绑 REST 默认仅清本地凭据，不影响 Drive</span>
                </div>
                <div className={oauthStyles.copyRow}>
                  <code className={oauthStyles.copyValueCode}>{COLAB_SCOPE}</code>
                  <button
                    type="button"
                    className={oauthStyles.copyBtn}
                    data-copied={copiedKey === 'scope-colab'}
                    onClick={() => void copyText('scope-colab', COLAB_SCOPE, 'Colaboratory 权限地址')}
                  >
                    {copiedKey === 'scope-colab'
                      ? <Check size={14} strokeWidth={2} aria-hidden />
                      : <Copy size={14} strokeWidth={1.7} aria-hidden />}
                    <span>{copiedKey === 'scope-colab' ? '已复制' : '复制'}</span>
                  </button>
                </div>
              </div>
            </div>
          </li>

          {/* 步骤 3 */}
          <li className={oauthStyles.stepCard}>
            <div className={oauthStyles.stepHeader}>
              <div className={oauthStyles.stepTitleGroup}>
                <span className={oauthStyles.stepNum}>3</span>
                <span className={oauthStyles.stepTitle}>创建 Web 应用客户端并下载 JSON</span>
              </div>
              <a
                className={oauthStyles.extLink}
                href={GCP_LINKS.createClient}
                target="_blank"
                rel="noreferrer noopener"
              >
                <span>前往创建 OAuth 客户端</span>
                <ExternalLink size={13} strokeWidth={1.8} aria-hidden />
              </a>
            </div>
            <p className={oauthStyles.stepDesc}>
              应用类型必须选择 <strong>Web 应用（Web application）</strong>，依次填入下方两项地址；创建完成后点击 <strong>下载 JSON</strong>。
            </p>
            {renderRedirectParams(true)}
          </li>

          {/* 步骤 4 */}
          {showEditor && (
            <li className={oauthStyles.stepCard}>
              <div className={oauthStyles.stepHeader}>
                <div className={oauthStyles.stepTitleGroup}>
                  <span className={oauthStyles.stepNum}>4</span>
                  <span className={oauthStyles.stepTitle}>
                    {isConfigured ? '导入新的客户端 JSON 并更新' : '导入客户端 JSON 并加密保存'}
                  </span>
                </div>
              </div>
              <p className={oauthStyles.stepDesc}>
                保存后即可回到上方账号卡片，点击 <strong>授权独立 Drive</strong> 或在已连接 CLI 底座的算力账号上绑定 <strong>官方 REST API</strong>。
              </p>
              {renderImportEditor()}
            </li>
          )}
        </ol>
      )}

      {/* 状态反馈 */}
      {error && (
        <p className="status error" role="alert">
          {error}
        </p>
      )}
      {notice && (
        <p className="status ok" role="status">
          {notice}
        </p>
      )}

      {/* 常见报错速查 */}
      <details className={oauthStyles.faqFold}>
        <summary>常见报错与排查速查（403 access_denied / 回调地址不匹配 / 更换受阻）</summary>
        <ul className={oauthStyles.faqList}>
          <li className={oauthStyles.faqItem}>
            <strong>授权页提示 Error 403: access_denied</strong>
            <span>应用处于测试（Testing）状态时，请前往「受众与测试用户」把当前授权的 Google 邮箱加入 Test users 列表。</span>
          </li>
          <li className={oauthStyles.faqItem}>
            <strong>提示 redirect_uri_mismatch 或保存校验拒绝</strong>
            <span>请确认创建的是「Web 应用」而非桌面客户端，且 GCP 中的重定向 URI 与上方回调地址逐字一致（含协议、域名、端口与路径）。</span>
          </li>
          <li className={oauthStyles.faqItem}>
            <strong>更换客户端时提示“请先断开受影响的连接”</strong>
            <span>若当前配置目标下已有生效中的 Drive 或官方 REST API 连接，需先在上方账号卡片解除对应连接后再更换；此操作不影响 Colab CLI 基础底座。</span>
          </li>
        </ul>
      </details>
    </section>
  );
}
