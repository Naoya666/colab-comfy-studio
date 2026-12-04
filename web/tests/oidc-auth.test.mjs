import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import ts from 'typescript';

function loadTsModule(relPath, extraExports = {}) {
  const full = join(process.cwd(), relPath);
  const source = readFileSync(full, 'utf8');
  const transpiled = ts.transpileModule(source, {
    compilerOptions: {
      module: ts.ModuleKind.CommonJS,
      target: ts.ScriptTarget.ES2022,
      esModuleInterop: true,
    },
  }).outputText;
  const mod = { exports: {} };
  const req = (spec) => {
    if (extraExports[spec]) return extraExports[spec];
    throw new Error(`Unexpected require in test: ${spec}`);
  };
  const fn = new Function('require', 'module', 'exports', transpiled);
  fn(req, mod, mod.exports);
  return mod.exports;
}

const oidcAuth = loadTsModule('src/lib/oidc-auth.ts');

test('consumeOidcRedirectParams extracts oidc_error and local flag cleanly', () => {
  const res = oidcAuth.consumeOidcRedirectParams('?oidc_error=forbidden&foo=bar&local=1');
  assert.equal(res.errorCode, 'forbidden');
  assert.equal(res.forceLocal, true);
  assert.equal(res.cleanedSearch, '?foo=bar&local=1');

  const clean = oidcAuth.consumeOidcRedirectParams('?oidc_error=access_denied');
  assert.equal(clean.errorCode, 'access_denied');
  assert.equal(clean.forceLocal, false);
  assert.equal(clean.cleanedSearch, '');
});

test('oidcErrorMessage maps known error codes and falls back safely', () => {
  assert.match(oidcAuth.oidcErrorMessage('forbidden'), /白名单/);
  assert.match(oidcAuth.oidcErrorMessage('access_denied'), /取消/);
  assert.match(oidcAuth.oidcErrorMessage('unknown_raw_value'), /单点登录失败/);
  assert.equal(oidcAuth.oidcErrorMessage(''), '');
});

test('shouldAutoRedirectToOidc respects manualLogout, errors, local flag, and loop cooldown', () => {
  const baseConfig = {
    oidc_enabled: true,
    provider_name: 'Authentik',
    auto_redirect: true,
    password_enabled: true,
    login_url: '/api/auth/oidc/login',
  };

  assert.equal(
    oidcAuth.shouldAutoRedirectToOidc({
      config: baseConfig,
      manualLogout: false,
      errorCode: '',
      forceLocal: false,
      lastRedirectAt: 0,
      now: 100_000,
    }),
    true,
  );

  assert.equal(
    oidcAuth.shouldAutoRedirectToOidc({
      config: baseConfig,
      manualLogout: true,
      errorCode: '',
      forceLocal: false,
      lastRedirectAt: 0,
      now: 100_000,
    }),
    false,
  );

  assert.equal(
    oidcAuth.shouldAutoRedirectToOidc({
      config: baseConfig,
      manualLogout: false,
      errorCode: 'forbidden',
      forceLocal: false,
      lastRedirectAt: 0,
      now: 100_000,
    }),
    false,
  );

  assert.equal(
    oidcAuth.shouldAutoRedirectToOidc({
      config: baseConfig,
      manualLogout: false,
      errorCode: '',
      forceLocal: true,
      lastRedirectAt: 0,
      now: 100_000,
    }),
    false,
  );

  // Cooldown suppresses tight redirect loops.
  assert.equal(
    oidcAuth.shouldAutoRedirectToOidc({
      config: baseConfig,
      manualLogout: false,
      errorCode: '',
      forceLocal: false,
      lastRedirectAt: 95_000,
      now: 100_000,
    }),
    false,
  );

  // After cooldown passes, auto-redirect is allowed again.
  assert.equal(
    oidcAuth.shouldAutoRedirectToOidc({
      config: baseConfig,
      manualLogout: false,
      errorCode: '',
      forceLocal: false,
      lastRedirectAt: 80_000,
      now: 100_000,
    }),
    true,
  );
});

test('getAuthConfig and restoreSession integrate cleanly with sessionStorage', async () => {
  const storage = new Map();
  let expiredEvents = 0;
  const calls = [];
  globalThis.sessionStorage = {
    getItem(k) { return storage.get(k) ?? null; },
    setItem(k, v) { storage.set(k, String(v)); },
    removeItem(k) { storage.delete(k); },
  };
  globalThis.window = {
    setTimeout,
    clearTimeout,
    dispatchEvent(evt) { if (evt?.type === 'gpu-auth-expired') expiredEvents += 1; },
  };
  globalThis.fetch = async (url, init) => {
    calls.push({ url: String(url), init });
    if (String(url).endsWith('/api/auth/config')) {
      return Response.json({
        oidc_enabled: true,
        provider_name: 'Authentik',
        auto_redirect: true,
        password_enabled: true,
        login_url: '/api/auth/oidc/login',
      });
    }
    if (String(url).endsWith('/api/auth/session')) {
      if (storage.get('mode') === 'unauth') {
        return new Response(JSON.stringify({ code: 'UNAUTHENTICATED' }), { status: 401 });
      }
      return Response.json({ access_token: 'restored-tok-99', token_type: 'bearer', expires_in: 3600 });
    }
    return new Response('', { status: 404 });
  };

  const apiSource = readFileSync(join(process.cwd(), 'src/lib/gpu-api.ts'), 'utf8')
    .replace(/import\.meta\.env\?\.VITE_API_BASE_URL/g, 'undefined');
  const transpiled = ts.transpileModule(apiSource, {
    compilerOptions: {
      module: ts.ModuleKind.CommonJS,
      target: ts.ScriptTarget.ES2022,
      esModuleInterop: true,
    },
  }).outputText;
  const mod = { exports: {} };
  new Function('require', 'module', 'exports', transpiled)(() => { throw new Error('unexpected'); }, mod, mod.exports);
  const api = mod.exports;

  const cfg = await api.getAuthConfig();
  assert.equal(cfg.oidc_enabled, true);
  assert.equal(cfg.provider_name, 'Authentik');
  assert.equal(cfg.auto_redirect, true);
  assert.equal(cfg.login_url, '/api/auth/oidc/login');

  const tok = await api.restoreSession();
  assert.equal(tok, 'restored-tok-99');
  assert.equal(storage.get('colab-gpu-studio-token'), 'restored-tok-99');
  assert.equal(expiredEvents, 0);

  storage.set('mode', 'unauth');
  const missing = await api.restoreSession();
  assert.equal(missing, null);
  assert.equal(expiredEvents, 0);

  assert.equal(api.buildOidcLoginUrl('/api/auth/oidc/login'), '/api/auth/oidc/login');
  assert.equal(api.buildOidcLoginUrl('/api/auth/oidc/login', '/#jobs'), '/api/auth/oidc/login?next=%2F%23jobs');
  assert.equal(api.buildOidcLoginUrl('/api/auth/oidc/login', '/', true), '/api/auth/oidc/login?reauthenticate=true');
});

test('LoginScreen latches oidc_error across StrictMode re-runs and clears stale return hash', () => {
  const loginSrc = readFileSync('src/components/LoginScreen.tsx', 'utf8');
  assert.match(loginSrc, /initialParamsRef\s*=\s*useRef/);
  assert.match(loginSrc, /sessionStorage\.removeItem\(OIDC_RETURN_HASH_KEY\)/);
});
