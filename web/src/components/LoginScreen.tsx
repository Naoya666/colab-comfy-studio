import { useEffect, useRef, useState, type FormEvent } from 'react';
import { Triangle } from 'lucide-react';
import { apiMessage, buildOidcLoginUrl, getAuthConfig, login, type AuthConfig } from '../lib/gpu-api';
import {
  OIDC_REDIRECT_AT_KEY,
  OIDC_RETURN_HASH_KEY,
  consumeOidcRedirectParams,
  hasStudioLogout,
  oidcErrorMessage,
  shouldAutoRedirectToOidc,
} from '../lib/oidc-auth';

function readLastRedirectAt(): number {
  try {
    const raw = sessionStorage.getItem(OIDC_REDIRECT_AT_KEY);
    const parsed = raw ? Number(raw) : 0;
    return Number.isFinite(parsed) ? parsed : 0;
  } catch {
    return 0;
  }
}

function startOidcRedirect(loginUrl: string, recordCooldown: boolean, reauthenticate = false) {
  try {
    if (window.location.hash) {
      sessionStorage.setItem(OIDC_RETURN_HASH_KEY, window.location.hash);
    } else {
      sessionStorage.removeItem(OIDC_RETURN_HASH_KEY);
    }
    if (recordCooldown) {
      sessionStorage.setItem(OIDC_REDIRECT_AT_KEY, String(Date.now()));
    } else {
      sessionStorage.removeItem(OIDC_REDIRECT_AT_KEY);
    }
  } catch {
    /* storage can be unavailable in private mode */
  }
  window.location.assign(buildOidcLoginUrl(loginUrl, '/', reauthenticate));
}

export function LoginScreen({
  onLoggedIn,
  manualLogout = false,
}: {
  onLoggedIn: () => void;
  manualLogout?: boolean;
}) {
  const initialParamsRef = useRef<ReturnType<typeof consumeOidcRedirectParams> | null>(null);
  if (initialParamsRef.current === null) {
    initialParamsRef.current = consumeOidcRedirectParams(
      typeof window !== 'undefined' ? window.location.search : '',
    );
  }
  const [password, setPassword] = useState('');
  const [error, setError] = useState('');
  const [oidcError, setOidcError] = useState(() =>
    initialParamsRef.current?.errorCode ? oidcErrorMessage(initialParamsRef.current.errorCode) : '',
  );
  const [forceLocal, setForceLocal] = useState(() => Boolean(initialParamsRef.current?.forceLocal));
  const [busy, setBusy] = useState(false);
  const [configLoading, setConfigLoading] = useState(true);
  const [redirecting, setRedirecting] = useState(false);
  const [authConfig, setAuthConfig] = useState<AuthConfig>({
    oidc_enabled: false,
    provider_name: 'Authentik',
    auto_redirect: false,
    password_enabled: true,
    login_url: null,
  });

  useEffect(() => {
    let alive = true;
    const { errorCode, forceLocal: localOnly, cleanedSearch } = initialParamsRef.current!;
    if (errorCode) {
      setOidcError(oidcErrorMessage(errorCode));
      if (typeof window !== 'undefined' && window.history?.replaceState && window.location.search !== cleanedSearch) {
        const nextUrl = `${window.location.pathname}${cleanedSearch}${window.location.hash}`;
        window.history.replaceState(null, '', nextUrl);
      }
    }
    setForceLocal(localOnly);

    getAuthConfig().then((config) => {
      if (!alive) return;
      setAuthConfig(config);
      setConfigLoading(false);
      if (
        config.login_url
        && shouldAutoRedirectToOidc({
          config,
          manualLogout: manualLogout || hasStudioLogout(),
          errorCode,
          forceLocal: localOnly,
          lastRedirectAt: readLastRedirectAt(),
          now: Date.now(),
        })
      ) {
        setRedirecting(true);
        startOidcRedirect(config.login_url, true);
      }
    });

    return () => {
      alive = false;
    };
  }, [manualLogout]);

  async function submit(event: FormEvent) {
    event.preventDefault();
    setBusy(true);
    setError('');
    try {
      await login(password);
      onLoggedIn();
    } catch (cause) {
      setError(apiMessage(cause));
    } finally {
      setBusy(false);
    }
  }

  function handleOidcClick() {
    if (!authConfig.login_url) return;
    setRedirecting(true);
    setOidcError('');
    setError('');
    startOidcRedirect(authConfig.login_url, false, manualLogout || hasStudioLogout());
  }

  if (configLoading || redirecting) {
    return (
      <main className="login">
        <section className="loginCard">
          <div className="brand">
            <span className="brandMark"><Triangle size={16} strokeWidth={1.6} aria-hidden /></span>
            <h1>Colab GPU Studio</h1>
          </div>
          <p className="muted">
            {redirecting ? `正在跳转到 ${authConfig.provider_name} 登录…` : '正在检查登录方式…'}
          </p>
        </section>
      </main>
    );
  }

  if (!authConfig.oidc_enabled) {
    if (!authConfig.password_enabled) {
      return <main className="login"><section className="loginCard">
        <h1>Colab GPU Studio</h1>
        <p className="status error" role="alert">本站暂无可用的登录方式，请联系管理员。</p>
      </section></main>;
    }
    return (
      <main className="login">
        <form className="loginCard" onSubmit={submit}>
          <div className="brand">
            <span className="brandMark"><Triangle size={16} strokeWidth={1.6} aria-hidden /></span>
            <h1>Colab GPU Studio</h1>
          </div>
          <p className="muted">输入访问密码进入工作台</p>
          <label>
            访问密码
            <input
              autoFocus
              type="password"
              value={password}
              onChange={(event) => setPassword(event.target.value)}
              autoComplete="current-password"
              placeholder="请输入密码"
              required
            />
          </label>
          {error && <p className="status error" role="alert">{error}</p>}
          <button className="button big" disabled={busy} type="submit">
            {busy ? '登录中…' : '进入工作台'}
          </button>
        </form>
      </main>
    );
  }

  return (
    <main className="login">
      <section className="loginCard">
        <div className="brand">
          <span className="brandMark"><Triangle size={16} strokeWidth={1.6} aria-hidden /></span>
          <h1>Colab GPU Studio</h1>
        </div>
        <p className="muted">使用 {authConfig.provider_name} 单点登录进入工作台</p>
        {oidcError && <p className="status error" role="alert">{oidcError}</p>}
        <button className="button big" type="button" onClick={handleOidcClick}>
          使用 {authConfig.provider_name} 登录
        </button>
        {authConfig.password_enabled && (
          <details className="foldable" open={forceLocal || Boolean(error)}>
            <summary>使用访问密码登录</summary>
            <form className="foldContent" onSubmit={submit}>
              <label>
                访问密码
                <input
                  type="password"
                  value={password}
                  onChange={(event) => setPassword(event.target.value)}
                  autoComplete="current-password"
                  placeholder="请输入密码"
                  required
                />
              </label>
              {error && <p className="status error" role="alert">{error}</p>}
              <button className="button" disabled={busy} type="submit">
                {busy ? '登录中…' : '密码登录'}
              </button>
            </form>
          </details>
        )}
      </section>
    </main>
  );
}
