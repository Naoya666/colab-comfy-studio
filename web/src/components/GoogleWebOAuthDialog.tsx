import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { Check, Copy, ExternalLink, RefreshCw, ShieldCheck } from 'lucide-react';
import { apiMessage } from '../lib/gpu-api';
import type {
  GoogleWebOAuthCompleteResponse,
  GoogleWebOAuthPurpose,
  GoogleWebOAuthStartResponse,
} from '../lib/v020-types';
import { useBodyScrollLock } from '../lib/modal-scroll-lock';
import type { GpuAccount } from './AccountDirectory';
import styles from './v020.module.css';

export interface GoogleWebOAuthDialogProps {
  account: GpuAccount;
  purpose: GoogleWebOAuthPurpose;
  onStart: (
    accountId: string,
    purpose: GoogleWebOAuthPurpose,
    idempotencyKey: string,
  ) => Promise<GoogleWebOAuthStartResponse | string>;
  onComplete: (
    accountId: string,
    purpose: GoogleWebOAuthPurpose,
    body: { callback_url?: string; code?: string; state?: string },
    idempotencyKey: string,
  ) => Promise<GoogleWebOAuthCompleteResponse>;
  onCheckStatus: () => Promise<GpuAccount | null>;
  onCompleted: () => Promise<void> | void;
  onClose: () => void;
}

interface StoredWebOAuthSession {
  authorization_url: string;
  state: string;
  expires_at: number | null;
  redirect_uri: string | null;
}

let oauthKeySeq = 0;
function nextKey(prefix: string): string {
  oauthKeySeq += 1;
  return `${prefix}-${Date.now().toString(36)}-${oauthKeySeq.toString(36)}`;
}

function storageKey(accountId: string, purpose: GoogleWebOAuthPurpose): string {
  return `studio-google-web-oauth:${accountId}:${purpose}`;
}

export function safeWebOAuthUrl(candidate: string | undefined | null): string | null {
  if (!candidate || typeof window === 'undefined') return null;
  try {
    const url = new URL(candidate, window.location.origin);
    if (url.protocol !== 'https:' && url.origin !== window.location.origin) return null;
    return url.href;
  } catch {
    return null;
  }
}

function isLoopbackUri(uri: string | null | undefined): boolean {
  if (!uri) return false;
  try {
    const parsed = new URL(uri);
    const host = parsed.hostname.toLowerCase();
    return host === 'localhost' || host === '127.0.0.1' || host === '::1' || host === '[::1]';
  } catch {
    return false;
  }
}

function extractRedirectUri(authUrl: string, explicit?: string | null): string | null {
  if (typeof explicit === 'string' && explicit.trim()) return explicit.trim();
  try {
    const parsed = new URL(authUrl);
    const redirect = parsed.searchParams.get('redirect_uri');
    return redirect ? redirect.trim() : null;
  } catch {
    return null;
  }
}

function readStoredSession(accountId: string, purpose: GoogleWebOAuthPurpose): StoredWebOAuthSession | null {
  if (typeof window === 'undefined' || !window.sessionStorage) return null;
  try {
    const raw = window.sessionStorage.getItem(storageKey(accountId, purpose));
    if (!raw) return null;
    const parsed = JSON.parse(raw) as Partial<StoredWebOAuthSession>;
    if (typeof parsed.authorization_url !== 'string' || !safeWebOAuthUrl(parsed.authorization_url)) {
      window.sessionStorage.removeItem(storageKey(accountId, purpose));
      return null;
    }
    if (typeof parsed.expires_at === 'number' && parsed.expires_at * 1000 <= Date.now() + 60_000) {
      window.sessionStorage.removeItem(storageKey(accountId, purpose));
      return null;
    }
    return {
      authorization_url: parsed.authorization_url,
      state: typeof parsed.state === 'string' ? parsed.state : '',
      expires_at: typeof parsed.expires_at === 'number' ? parsed.expires_at : null,
      redirect_uri: typeof parsed.redirect_uri === 'string' ? parsed.redirect_uri : null,
    };
  } catch {
    return null;
  }
}

function writeStoredSession(
  accountId: string,
  purpose: GoogleWebOAuthPurpose,
  value: StoredWebOAuthSession | null,
): void {
  if (typeof window === 'undefined' || !window.sessionStorage) return;
  try {
    if (!value) {
      window.sessionStorage.removeItem(storageKey(accountId, purpose));
    } else {
      window.sessionStorage.setItem(storageKey(accountId, purpose), JSON.stringify(value));
    }
  } catch {
    // Ignore storage quota or private-mode failures.
  }
}

function remainingMinutes(expiresAt: number | null): number {
  if (!expiresAt) return 0;
  return Math.max(0, Math.ceil((expiresAt * 1000 - Date.now()) / 60_000));
}

function isPurposeConnected(account: GpuAccount | null | undefined, purpose: GoogleWebOAuthPurpose): boolean {
  if (!account) return false;
  const auth = account.authorization?.[purpose];
  if (auth) {
    if (auth.auth_state === 'reauth_required' || auth.auth_state === 'client_misconfigured' || auth.message) {
      return false;
    }
    return Boolean(auth.connected);
  }
  if (purpose === 'colab_rest') {
    return Boolean(account.colab_rest_connected);
  }
  return account.drive?.status === 'connected' || account.drive_status === 'connected';
}

function purposeCredentialFingerprint(account: GpuAccount | null | undefined, purpose: GoogleWebOAuthPurpose): string {
  if (!account) return '';
  const auth = account.authorization?.[purpose];
  const summary = purpose === 'drive' ? account.drive : undefined;
  return [
    String(Boolean(auth?.connected)),
    String(auth?.auth_state ?? ''),
    String(auth?.expires_at ?? summary?.expires_at ?? ''),
    String(summary?.checked_at ?? ''),
    String(summary?.status ?? ''),
  ].join('|');
}

export function GoogleWebOAuthDialog({
  account,
  purpose,
  onStart,
  onComplete,
  onCheckStatus,
  onCompleted,
  onClose,
}: GoogleWebOAuthDialogProps) {
  const [session, setSession] = useState<StoredWebOAuthSession | null>(() =>
    readStoredSession(account.account_id, purpose),
  );
  const [callbackInput, setCallbackInput] = useState('');
  const [busy, setBusy] = useState<'start' | 'complete' | 'check' | null>(null);
  const [copied, setCopied] = useState(false);
  const [error, setError] = useState('');
  const [notice, setNotice] = useState('');
  const [completedInfo, setCompletedInfo] = useState<{
    via: 'callback' | 'manual';
    message?: string;
    probe_ok?: boolean;
    subscription_tier?: string | null;
    eligible_gpus?: string[];
    probe_error?: string | null;
    error_code?: string | null;
    activation_url?: string | null;
  } | null>(null);
  const [nowTick, setNowTick] = useState(() => Date.now());
  const completeKeyRef = useRef<string>('');
  const initiatedRef = useRef(false);
  const pollingRef = useRef(false);
  const initialConnectedRef = useRef<boolean>(isPurposeConnected(account, purpose));
  const initialFingerprintRef = useRef<string>(purposeCredentialFingerprint(account, purpose));

  useBodyScrollLock(true);

  const isDrive = purpose === 'drive';
  const isRest = purpose === 'colab_rest';
  const purposeTitle = isDrive ? 'Google Drive 独立授权' : '官方 REST API 抢卡通道授权';
  const safeUrl = useMemo(() => safeWebOAuthUrl(session?.authorization_url), [session?.authorization_url]);
  const loopbackRedirect = useMemo(() => isLoopbackUri(session?.redirect_uri), [session?.redirect_uri]);

  const generateLink = useCallback(
    async (forceNew = false) => {
      if (!forceNew) {
        const existing = readStoredSession(account.account_id, purpose);
        if (existing) {
          setSession(existing);
          return;
        }
      }
      setBusy('start');
      setError('');
      setNotice('');
      setCopied(false);
      try {
        const started = await onStart(
          account.account_id,
          purpose,
          nextKey(`google-${purpose}-start-${account.account_id}`),
        );
        const rawUrl = typeof started === 'string' ? started : started?.authorization_url;
        const verifiedUrl = safeWebOAuthUrl(rawUrl);
        if (!verifiedUrl) {
          throw new Error('授权地址无效或未返回；没有生成外部链接。');
        }
        const expiresAt =
          typeof started !== 'string' && typeof started?.expires_at === 'number'
            ? started.expires_at
            : typeof started !== 'string' && typeof started?.expires_in === 'number'
              ? Math.floor(Date.now() / 1000) + started.expires_in
              : Math.floor(Date.now() / 1000) + 600;
        const saved: StoredWebOAuthSession = {
          authorization_url: verifiedUrl,
          state: typeof started !== 'string' && typeof started?.state === 'string' ? started.state : '',
          expires_at: expiresAt,
          redirect_uri: extractRedirectUri(
            verifiedUrl,
            typeof started !== 'string' ? started?.redirect_uri : null,
          ),
        };
        writeStoredSession(account.account_id, purpose, saved);
        setSession(saved);
        setCallbackInput('');
        completeKeyRef.current = '';
        if (forceNew) {
          setNotice('已生成新的原始授权链接，可复制发送到手机或在新窗口打开。');
        }
      } catch (cause) {
        setError(apiMessage(cause));
      } finally {
        setBusy(null);
      }
    },
    [account.account_id, onStart, purpose],
  );

  useEffect(() => {
    if (initiatedRef.current) return;
    initiatedRef.current = true;
    if (!session) {
      void generateLink(false);
    }
  }, [generateLink, session]);

  useEffect(() => {
    if (!session?.expires_at || completedInfo) return;
    const timer = window.setInterval(() => setNowTick(Date.now()), 30_000);
    return () => window.clearInterval(timer);
  }, [session?.expires_at, completedInfo]);

  const checkAuthorizationStatus = useCallback(
    async (manual = false) => {
      if (completedInfo) return;
      if (manual) {
        if (busy) return;
        setBusy('check');
        setError('');
        setNotice('');
      } else {
        if (busy || pollingRef.current) return;
        pollingRef.current = true;
      }
      try {
        const latest = await onCheckStatus();
        const nowConnected = isPurposeConnected(latest, purpose);
        const fingerprintChanged =
          purposeCredentialFingerprint(latest, purpose) !== initialFingerprintRef.current;
        const becameAuthorized =
          nowConnected && (!initialConnectedRef.current || fingerprintChanged);
        if (becameAuthorized) {
          writeStoredSession(account.account_id, purpose, null);
          setCompletedInfo({ via: 'callback' });
          setNotice('');
          setError('');
          return;
        }
        if (manual) {
          if (initialConnectedRef.current && nowConnected) {
            setNotice(
              '当前仍显示为原有授权状态；如果另一台设备刚完成重新授权请稍等几秒再试，或展开下方粘贴跳转后的回调链接。',
            );
          } else {
            setNotice(
              '尚未检测到回调完成。请确认已在目标设备点击「允许」，若目标设备无法访问本站回调地址，请展开下方粘贴跳转后的完整链接。',
            );
          }
        }
      } catch (cause) {
        if (manual) setError(apiMessage(cause));
      } finally {
        if (manual) {
          setBusy(null);
        } else {
          pollingRef.current = false;
        }
      }
    },
    [account.account_id, busy, completedInfo, onCheckStatus, purpose],
  );

  useEffect(() => {
    if (!session || completedInfo) return;
    const interval = window.setInterval(() => {
      if (typeof document !== 'undefined' && document.hidden) return;
      void checkAuthorizationStatus(false);
    }, 3500);
    const onFocus = () => {
      void checkAuthorizationStatus(false);
    };
    window.addEventListener('focus', onFocus);
    return () => {
      window.clearInterval(interval);
      window.removeEventListener('focus', onFocus);
    };
  }, [session, completedInfo, checkAuthorizationStatus]);

  async function copyUrl() {
    if (!safeUrl) return;
    try {
      await navigator.clipboard.writeText(safeUrl);
      setCopied(true);
      setNotice('已复制原始授权链接，可发送到手机或其他设备的浏览器中打开授权。');
    } catch {
      setNotice('请点击链接输入框全选后手动复制。');
    }
  }

  async function submitCallback() {
    const trimmed = callbackInput.trim();
    if (!trimmed || busy) return;
    setBusy('complete');
    setError('');
    setNotice('');
    const key = (completeKeyRef.current ||= nextKey(`google-${purpose}-complete-${account.account_id}`));
    try {
      const payload: { callback_url?: string; code?: string; state?: string } =
        trimmed.startsWith('http://') ||
        trimmed.startsWith('https://') ||
        trimmed.includes('code=')
          ? { callback_url: trimmed, ...(session?.state ? { state: session.state } : {}) }
          : { code: trimmed, ...(session?.state ? { state: session.state } : {}) };
      const completed = await onComplete(account.account_id, purpose, payload, key);
      completeKeyRef.current = '';
      writeStoredSession(account.account_id, purpose, null);
      await onCompleted();
      if (!completed.connected) {
        setError(completed.message || 'Google 权限不足，请重新生成链接并在授权页勾选全部所需权限。');
        return;
      }
      setCompletedInfo({
        via: 'manual',
        message: completed.message,
        probe_ok: completed.probe_ok,
        subscription_tier: completed.subscription_tier,
        eligible_gpus: completed.eligible_gpus,
        probe_error: completed.probe_error,
        error_code: completed.error_code,
        activation_url: completed.activation_url,
      });
    } catch (cause) {
      completeKeyRef.current = '';
      setError(apiMessage(cause));
    } finally {
      setBusy(null);
    }
  }

  void nowTick;
  const minsLeft = remainingMinutes(session?.expires_at ?? null);

  return (
    <div className={styles.sheetBackdrop} role="presentation" onClick={() => !busy && onClose()}>
      <section
        className={`${styles.sheet} ${styles.cliWizardSheet}`}
        role="dialog"
        aria-modal="true"
        aria-labelledby="google-web-oauth-title"
        onClick={(event) => event.stopPropagation()}
      >
        <div className={styles.cliWizardHeader}>
          <div>
            <p className={styles.eyebrow}>{isDrive ? 'Google Drive · Web OAuth' : '官方 REST API 抢卡通道 · Web OAuth'}</p>
            <h3 id="google-web-oauth-title">
              为「{account.alias || '未命名账号'}」完成{purposeTitle}
            </h3>
          </div>
        </div>

        {completedInfo ? (
          <div className={styles.stack}>
            <div className={styles.cliSuccessBox} role="status">
              <div className={styles.cliSuccessTitle}>
                <ShieldCheck size={18} strokeWidth={1.8} aria-hidden />
                <strong>{isDrive ? 'Google Drive 独立授权已连接并加密保存' : '官方 REST API 抢卡通道已连接并加密保存'}</strong>
              </div>
              <p className={styles.muted}>
                {completedInfo.via === 'manual'
                  ? '已通过手动粘贴回调链接完成令牌交换并保存至当前账号。'
                  : '已检测到授权回调完成并自动同步到当前账号。'}
                {isDrive ? ' 现在该账号可作为独立网盘或被其他算力账号复用。' : ''}
                {isRest && completedInfo.subscription_tier ? ` · 订阅等级 ${completedInfo.subscription_tier}` : ''}
                {isRest && completedInfo.eligible_gpus?.length ? ` · 可用 GPU：${completedInfo.eligible_gpus.join(' / ')}` : ''}
              </p>
              {isRest && completedInfo.probe_error && (
                <p className={styles.warning} role="alert">
                  {completedInfo.probe_error}
                  {completedInfo.activation_url && (
                    <>
                      {' '}
                      <a href={completedInfo.activation_url} target="_blank" rel="noreferrer noopener">
                        前往 GCP 启用 Colaboratory API
                      </a>
                    </>
                  )}
                </p>
              )}
            </div>
            <div className={styles.sheetActions}>
              <button type="button" className={styles.button} onClick={onClose}>
                完成
              </button>
            </div>
          </div>
        ) : (
          <div className={styles.stack}>
            <p className={styles.muted}>
              {isRest
                ? '请务必使用与当前账号「Colab CLI 基础底座」完全相同的 Google 账号登录授权（后端会强校验 Google 主体一致，防止串号），并确认自建 GCP 项目已启用 Colaboratory API。'
                : '下方是 Google 原始授权链接（支持跨设备打开）。如果目标 Google 账号登录在手机或其他设备上，直接复制链接发送到该设备打开即可；授权完成后无需在手机上登录本站。'}
            </p>

            <div className={styles.cliStepCard}>
              <div className={styles.cliStepHead}>
                <span className={styles.cliStepNum}>1</span>
                <strong>复制或打开原始授权链接</strong>
                {minsLeft > 0 && <span className={styles.muted}>约 {minsLeft} 分钟内有效</span>}
              </div>
              <p className={styles.muted}>
                <strong>跨设备（推荐）</strong>：点「复制授权链接」发到已登录对应 Google 账号的手机/浏览器中打开并点「允许」；<strong>本机已有账号</strong>：直接点「新窗口打开」。
              </p>
              <input
                aria-label="Google 原始授权链接"
                readOnly
                value={busy === 'start' ? '正在生成原始授权链接…' : safeUrl || ''}
                onFocus={(event) => event.target.select()}
              />
              <div className={styles.cliActionRow}>
                <button
                  type="button"
                  className={styles.button}
                  disabled={!safeUrl || Boolean(busy)}
                  onClick={() => void copyUrl()}
                >
                  {copied ? <Check size={15} strokeWidth={2} aria-hidden /> : <Copy size={15} strokeWidth={1.8} aria-hidden />}
                  {copied ? '已复制链接' : '复制授权链接'}
                </button>
                {safeUrl && (
                  <a
                    className={styles.buttonSecondary}
                    href={safeUrl}
                    target="_blank"
                    rel="noreferrer noopener"
                  >
                    <ExternalLink size={15} strokeWidth={1.8} aria-hidden />
                    新窗口打开
                  </a>
                )}
                <button
                  type="button"
                  className={styles.buttonSecondary}
                  disabled={Boolean(busy)}
                  onClick={() => void generateLink(true)}
                >
                  <RefreshCw size={14} strokeWidth={1.8} aria-hidden />
                  重新生成
                </button>
              </div>
            </div>

            <div className={styles.cliStepCard}>
              <div className={styles.cliStepHead}>
                <span className={styles.cliStepNum}>2</span>
                <strong>完成授权并同步状态</strong>
              </div>
              <p className={styles.muted}>
                {loopbackRedirect
                  ? '当前回调地址为本机地址（localhost），在手机等其他设备点击允许后会跳转失败；请直接复制手机浏览器地址栏里的完整链接粘贴到下方完成授权。'
                  : '如果目标设备可以直接访问本站回调地址，在 Google 页面点击「允许」后本弹窗会自动检测到授权成功（手机端即便跳转到本站登录页，后端也已保存成功）。'}
              </p>
              <div className={styles.cliActionRow}>
                <button
                  type="button"
                  className={styles.buttonSecondary}
                  disabled={!safeUrl || Boolean(busy)}
                  onClick={() => void checkAuthorizationStatus(true)}
                >
                  <RefreshCw size={14} strokeWidth={1.8} aria-hidden />
                  {busy === 'check' ? '检查中…' : '刷新授权状态'}
                </button>
              </div>
            </div>

            <details className={styles.cliImportFold} open={loopbackRedirect}>
              <summary>目标设备无法访问回调地址？粘贴跳转后的回调链接手动完成</summary>
              <div className={styles.stack}>
                <p className={styles.muted}>
                  在手机点击「允许」后，即使浏览器提示无法打开回调页面（例如 <code>localhost</code> 或受访问网关拦截），地址栏仍会包含 <code>?state=...&amp;code=...</code>。把完整链接（或其中的 <code>code</code>）粘贴到这里提交即可：
                </p>
                <textarea
                  aria-label="Google 授权回调链接或授权码"
                  rows={2}
                  autoComplete="off"
                  autoCapitalize="none"
                  spellCheck={false}
                  placeholder="粘贴跳转后的完整回调 URL（含 ?state=...&code=...）或授权码"
                  value={callbackInput}
                  disabled={Boolean(busy)}
                  onChange={(event) => setCallbackInput(event.target.value)}
                />
                <div className={styles.cliActionRow}>
                  <button
                    type="button"
                    className={styles.button}
                    disabled={!callbackInput.trim() || Boolean(busy)}
                    onClick={() => void submitCallback()}
                  >
                    {busy === 'complete' ? '正在验证并保存…' : '提交回调链接并连接'}
                  </button>
                </div>
              </div>
            </details>

            {notice && <p className={styles.status} role="status">{notice}</p>}
            {error && <p className={styles.error} role="alert">{error}</p>}

            <div className={styles.sheetActions}>
              <button type="button" className={styles.buttonSecondary} onClick={onClose} disabled={Boolean(busy)}>
                关闭
              </button>
            </div>
          </div>
        )}
      </section>
    </div>
  );
}
