import assert from 'node:assert/strict';
import { test, beforeEach } from 'node:test';
import { readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { pathToFileURL } from 'node:url';
import { tmpdir } from 'node:os';
import { build } from 'esbuild';

const sourcePath = join(process.cwd(), 'src/lib/gpu-api.ts');
let api;
let requests;
let bundledCode;

beforeEach(async () => {
  requests = [];
  globalThis.window = {
    setTimeout,
    clearTimeout,
    dispatchEvent() {},
  };
  globalThis.sessionStorage = {
    getItem() { return ''; },
    setItem() {},
    removeItem() {},
  };
  globalThis.fetch = async (url, init) => {
    requests.push({ url: String(url), init });
    return new Response(JSON.stringify({ data: { ok: true }, request_id: 'contract-1' }), {
      status: 200,
      headers: { 'content-type': 'application/json' },
    });
  };
  if (!bundledCode) {
    const compiled = await build({
      entryPoints: [sourcePath],
      bundle: true,
      write: false,
      format: 'esm',
      target: 'es2020',
      define: { 'import.meta.env.VITE_API_BASE_URL': '""' },
      sourcemap: false,
    });
    bundledCode = compiled.outputFiles[0].text;
  }
  const modulePath = join(tmpdir(), `gpu-api-contract-${Date.now()}-${Math.random()}.mjs`);
  writeFileSync(modulePath, bundledCode);
  api = await import(`${pathToFileURL(modulePath).href}?test=${Math.random()}`);
});

function lastRequest() {
  assert.equal(requests.length, 1);
  return requests[0];
}

function header(request, name) {
  return request.init.headers instanceof Headers
    ? request.init.headers.get(name)
    : request.init.headers?.[name];
}

async function jsonBody(call) {
  await call;
  const request = lastRequest();
  return { request, body: JSON.parse(request.init.body) };
}

test('exports the v2 account, instance, and native output client functions', () => {
  for (const name of [
    'getGoogleAccounts', 'createGoogleAccount', 'updateGoogleAccount',
    'disconnectGoogleAccount', 'deleteGoogleAccount', 'startGoogleAccountAuth', 'completeGoogleAccountAuth',
    'startColabCliAuth', 'completeColabCliAuth', 'importColabCliCredentials', 'getAccountRuntimes',
    'listGpuInstances', 'getGpuInstance', 'getInstanceJobs', 'getInstanceEvents',
    'setInstanceRetention', 'stopInstance', 'getNativeOutputs', 'restartNativeComfy',
    'getGpuOverview', 'getGpuUsageOverview', 'listGpuHistoryJobs', 'listGpuHistoryInstances',
    'listAllActiveGpuJobs', 'listAllActiveGpuInstances', 'resetLegacyOverviewFallback',
  ]) assert.equal(typeof api[name], 'function', `${name} should be exported`);
});

test('account writes use the account routes and caller-supplied idempotency key', async () => {
  let result = await jsonBody(api.createGoogleAccount({ alias: 'main' }, 'acct-create-1'));
  assert.equal(result.request.url, '/api/gpu/accounts');
  assert.equal(result.request.init.method, 'POST');
  assert.equal(header(result.request, 'Idempotency-Key'), 'acct-create-1');
  assert.deepEqual(result.body, { alias: 'main' });

  requests = [];
  result = await jsonBody(api.updateGoogleAccount('account/1', { enabled: false }, 'acct-update-1'));
  assert.equal(result.request.url, '/api/gpu/accounts/account%2F1');
  assert.equal(result.request.init.method, 'PATCH');
  assert.equal(header(result.request, 'Idempotency-Key'), 'acct-update-1');
  assert.deepEqual(result.body, { enabled: false });

  requests = [];
  result = await jsonBody(api.disconnectGoogleAccount('account/1', 'acct-disconnect-1'));
  assert.equal(result.request.url, '/api/gpu/accounts/account%2F1/disconnect');
  assert.equal(result.request.init.method, 'POST');
  assert.equal(header(result.request, 'Idempotency-Key'), 'acct-disconnect-1');

  requests = [];
  await api.deleteGoogleAccount('account/1', 'acct-delete-1');
  const deleteReq = lastRequest();
  assert.equal(deleteReq.url, '/api/gpu/accounts/account%2F1');
  assert.equal(deleteReq.init.method, 'DELETE');
  assert.equal(header(deleteReq, 'Idempotency-Key'), 'acct-delete-1');
});

test('account auth and runtime reads preserve the typed route contract', async () => {
  await api.startGoogleAccountAuth('account/1', 'colab', 'oauth-1');
  let request = lastRequest();
  assert.equal(request.url, '/api/gpu/accounts/account%2F1/auth/colab/start');
  assert.equal(header(request, 'Idempotency-Key'), 'oauth-1');
  assert.deepEqual(JSON.parse(request.init.body), { purpose: 'colab' });

  requests = [];
  await api.completeGoogleAccountAuth(
    'account/1',
    'drive',
    { callback_url: 'http://localhost:8000/api/gpu/auth/google/callback?state=st-1&code=4/0A-drive', state: 'st-1' },
    'oauth-complete-1',
  );
  request = lastRequest();
  assert.equal(request.url, '/api/gpu/accounts/account%2F1/auth/drive/complete');
  assert.equal(request.init.method, 'POST');
  assert.equal(header(request, 'Idempotency-Key'), 'oauth-complete-1');
  assert.deepEqual(JSON.parse(request.init.body), {
    purpose: 'drive',
    callback_url: 'http://localhost:8000/api/gpu/auth/google/callback?state=st-1&code=4/0A-drive',
    state: 'st-1',
  });

  requests = [];
  await api.startColabCliAuth('account/1', 'cli-start-1');
  request = lastRequest();
  assert.equal(request.url, '/api/gpu/accounts/account%2F1/auth/colab-cli/start');
  assert.equal(request.init.method, 'POST');
  assert.equal(header(request, 'Idempotency-Key'), 'cli-start-1');
  assert.deepEqual(JSON.parse(request.init.body), {});

  requests = [];
  await api.completeColabCliAuth('account/1', { state: 'st-1', code: '4/0A-code' }, 'cli-complete-1');
  request = lastRequest();
  assert.equal(request.url, '/api/gpu/accounts/account%2F1/auth/colab-cli/complete');
  assert.equal(header(request, 'Idempotency-Key'), 'cli-complete-1');
  assert.deepEqual(JSON.parse(request.init.body), { state: 'st-1', code: '4/0A-code' });

  requests = [];
  await api.importColabCliCredentials('account/1', { refresh_token: '1//abc' }, 'cli-import-1');
  request = lastRequest();
  assert.equal(request.url, '/api/gpu/accounts/account%2F1/auth/colab-cli/import');
  assert.equal(header(request, 'Idempotency-Key'), 'cli-import-1');
  assert.deepEqual(JSON.parse(request.init.body), { refresh_token: '1//abc' });

  requests = [];
  await api.disconnectGoogleAccount('account/1', 'disc-local', { revoke_remote: false });
  request = lastRequest();
  assert.equal(request.url, '/api/gpu/accounts/account%2F1/disconnect');
  assert.deepEqual(JSON.parse(request.init.body), { revoke_remote: false });

  requests = [];
  await api.deleteGoogleAccount('account/1', 'del-local', { revoke_remote: false });
  request = lastRequest();
  assert.equal(request.url, '/api/gpu/accounts/account%2F1?revoke_remote=false');
  assert.equal(request.init.method, 'DELETE');

  requests = [];
  await api.getAccountRuntimes('account/1');
  request = lastRequest();
  assert.equal(request.url, '/api/gpu/accounts/account%2F1/runtimes');
  assert.equal(request.init.method, undefined);
});

test('instance reads encode ids and query state', async () => {
  await api.listGpuInstances({ state: 'retained_idle', account_id: 'acct/1' });
  let request = lastRequest();
  assert.equal(request.url, '/api/gpu/instances?state=retained_idle&account_id=acct%2F1');

  requests = [];
  await api.getGpuInstance('instance/1');
  assert.equal(lastRequest().url, '/api/gpu/instances/instance%2F1');
  requests = [];
  await api.getInstanceJobs('instance/1');
  assert.equal(lastRequest().url, '/api/gpu/instances/instance%2F1/jobs');
  requests = [];
  await api.getInstanceEvents('instance/1');
  assert.equal(lastRequest().url, '/api/gpu/instances/instance%2F1/events');
});

test('retention and stop writes send exact safe bodies', async () => {
  let result = await jsonBody(api.setInstanceRetention('instance/1', {
    retention_mode: 'retain', idle_minutes: 15, expected_version: 7,
  }, 'retain-1'));
  assert.equal(result.request.url, '/api/gpu/instances/instance%2F1/retention');
  assert.equal(result.request.init.method, 'PATCH');
  assert.equal(header(result.request, 'Idempotency-Key'), 'retain-1');
  assert.deepEqual(result.body, { retention_mode: 'retain', idle_minutes: 15, expected_version: 7 });

  requests = [];
  result = await jsonBody(api.stopInstance('instance/1', 'stop-1'));
  assert.equal(result.request.url, '/api/gpu/instances/instance%2F1/stop');
  assert.equal(header(result.request, 'Idempotency-Key'), 'stop-1');
  assert.deepEqual(result.body, { confirmed: true });
});

test('Google OAuth config reads target the shared app or the selected account', async () => {
  await api.getGoogleClientConfig();
  let request = lastRequest();
  assert.equal(request.url, '/api/gpu/auth/google/config');
  assert.equal(request.init.method, undefined);

  requests = [];
  await api.getGoogleClientConfig('account/1');
  request = lastRequest();
  assert.equal(request.url, '/api/gpu/auth/google/config?account_id=account%2F1');
});

test('Google OAuth config writes include account_id only for account-specific apps', async () => {
  let result = await jsonBody(api.saveGoogleClientConfig({ client_id: 'client', client_secret: 'secret1234', confirmed: true }));
  assert.equal(result.request.url, '/api/gpu/auth/google/config');
  assert.deepEqual(result.body, { client_id: 'client', client_secret: 'secret1234', confirmed: true });

  requests = [];
  result = await jsonBody(api.saveGoogleClientConfig({ account_id: 'account/1', client_json: { web: {} }, confirmed: true }));
  assert.equal(result.request.url, '/api/gpu/auth/google/config');
  assert.deepEqual(result.body, { account_id: 'account/1', client_json: { web: {} }, confirmed: true });
});

test('jobs, native outputs, and assets clients match backend contract without projects', async () => {
  requests = [];
  await api.getGpuJobs();
  assert.equal(lastRequest().url, '/api/gpu/jobs');

  requests = [];
  await api.getNativeOutputs({ limit: 24, offset: 0 });
  assert.equal(lastRequest().url, '/api/gpu/native/outputs?limit=24&offset=0&media_type=all&favorite=all');
  requests = [];
  await api.getReferenceAssets();
  assert.equal(lastRequest().url, '/api/assets');
});

test('batch ZIP download and local storage governance clients match backend contract', async () => {
  let result = await jsonBody(api.createBatchAssetDownload(['a1', 'a2'], true));
  assert.equal(result.request.url, '/api/assets/batch-download');
  assert.equal(result.request.init.method, 'POST');
  assert.deepEqual(result.body, { asset_ids: ['a1', 'a2'], strip_metadata: true });

  requests = [];
  result = await jsonBody(api.createNativeBatchDownload(['f1', 'f2'], false));
  assert.equal(result.request.url, '/api/gpu/native/outputs/batch-download');
  assert.equal(result.request.init.method, 'POST');
  assert.deepEqual(result.body, { file_ids: ['f1', 'f2'], strip_metadata: false });

  requests = [];
  await api.getLocalStorageOverview();
  assert.equal(lastRequest().url, '/api/gpu/storage/local');
  assert.equal(lastRequest().init.method, undefined);

  requests = [];
  result = await jsonBody(api.previewLocalStorageCleanup({ action: 'unfavorited_outputs', older_than_days: 30 }));
  assert.equal(result.request.url, '/api/gpu/storage/local/cleanup/preview');
  assert.equal(result.request.init.method, 'POST');
  assert.deepEqual(result.body, { action: 'unfavorited_outputs', older_than_days: 30 });

  requests = [];
  result = await jsonBody(api.executeLocalStorageCleanup({ action: 'thumb_cache', confirmed: true }));
  assert.equal(result.request.url, '/api/gpu/storage/local/cleanup');
  assert.equal(result.request.init.method, 'POST');
  assert.deepEqual(result.body, { action: 'thumb_cache', confirmed: true });

  requests = [];
  result = await jsonBody(api.previewLocalStorageCleanup({ action: 'preview_cache' }));
  assert.equal(result.request.url, '/api/gpu/storage/local/cleanup/preview');
  assert.equal(result.request.init.method, 'POST');
  assert.deepEqual(result.body, { action: 'preview_cache' });

  requests = [];
  result = await jsonBody(api.executeLocalStorageCleanup({ action: 'preview_cache', confirmed: true }));
  assert.equal(result.request.url, '/api/gpu/storage/local/cleanup');
  assert.equal(result.request.init.method, 'POST');
  assert.deepEqual(result.body, { action: 'preview_cache', confirmed: true });

  requests = [];
  result = await jsonBody(api.vacuumLocalSqlite());
  assert.equal(result.request.url, '/api/gpu/storage/local/vacuum');
  assert.equal(result.request.init.method, 'POST');
  assert.deepEqual(result.body, { confirmed: true });

  requests = [];
  result = await jsonBody(api.createLocalSqliteSnapshot());
  assert.equal(result.request.url, '/api/gpu/storage/local/snapshot');
  assert.equal(result.request.init.method, 'POST');
  assert.deepEqual(result.body, {});
});

test('logoutSession posts to /api/auth/logout with credentials and clears local token', async () => {
  let removedKey = '';
  let expiredEvents = 0;
  globalThis.sessionStorage = {
    getItem(key) { return key === 'colab-gpu-studio-token' ? 'tok-123' : ''; },
    setItem() {},
    removeItem(key) { removedKey = key; },
  };
  globalThis.window = {
    setTimeout,
    clearTimeout,
    dispatchEvent(evt) { if (evt?.type === 'gpu-auth-expired') expiredEvents += 1; },
  };
  globalThis.fetch = async (url, init) => {
    requests.push({ url: String(url), init });
    return Response.json({ logged_out: true });
  };

  await api.logoutSession();
  const request = lastRequest();
  assert.equal(request.url, '/api/auth/logout');
  assert.equal(request.init.method, 'POST');
  assert.equal(request.init.credentials, 'include');
  assert.equal(header(request, 'Authorization'), 'Bearer tok-123');
  assert.equal(removedKey, 'colab-gpu-studio-token');
  assert.equal(expiredEvents, 1);

  const appSource = readFileSync(join(process.cwd(), 'src/App.tsx'), 'utf8');
  assert.ok(appSource.includes('logoutSession'), 'App.tsx should call logoutSession on logout');
});

test('logoutSession keeps local session and throws retryable ApiError on HTTP 503', async () => {
  let removedKey = '';
  let expiredEvents = 0;
  globalThis.sessionStorage = {
    getItem(key) { return key === 'colab-gpu-studio-token' ? 'tok-503' : ''; },
    setItem() {},
    removeItem(key) { removedKey = key; },
  };
  globalThis.window = {
    setTimeout,
    clearTimeout,
    dispatchEvent(evt) { if (evt?.type === 'gpu-auth-expired') expiredEvents += 1; },
  };
  globalThis.fetch = async (url, init) => {
    requests.push({ url: String(url), init });
    return new Response(JSON.stringify({ error: { message: '服务暂不可用' } }), {
      status: 503,
      headers: { 'content-type': 'application/json' },
    });
  };

  await assert.rejects(
    () => api.logoutSession(),
    (err) => err?.name === 'ApiError' && err.status === 503 && err.code === 'LOGOUT_FAILED' && err.message.includes('重试'),
  );
  assert.equal(removedKey, '');
  assert.equal(expiredEvents, 0);
});

test('logoutSession aborts on timeout and preserves session for retry', async () => {
  let removedKey = '';
  let expiredEvents = 0;
  globalThis.sessionStorage = {
    getItem(key) { return key === 'colab-gpu-studio-token' ? 'tok-timeout' : ''; },
    setItem() {},
    removeItem(key) { removedKey = key; },
  };
  globalThis.window = {
    setTimeout,
    clearTimeout,
    dispatchEvent(evt) { if (evt?.type === 'gpu-auth-expired') expiredEvents += 1; },
  };
  globalThis.fetch = (_url, init) => new Promise((_resolve, reject) => {
    init.signal.addEventListener('abort', () => {
      const abortErr = new Error('aborted');
      abortErr.name = 'AbortError';
      reject(abortErr);
    }, { once: true });
  });

  await assert.rejects(
    () => api.logoutSession(25),
    (err) => err?.name === 'ApiError' && err.code === 'LOGOUT_TIMEOUT' && err.message.includes('重试'),
  );
  assert.equal(removedKey, '');
  assert.equal(expiredEvents, 0);
});

test('logoutSession times out while reading a stalled error response', { timeout: 1000 }, async () => {
  globalThis.sessionStorage.removeItem = () => assert.fail('unconfirmed logout cleared the local session');
  globalThis.fetch = async (_url, { signal }) => new Response(new ReadableStream({
    start(controller) {
      signal.addEventListener('abort', () => controller.error(signal.reason), { once: true });
    },
  }), { status: 503 });

  await assert.rejects(() => api.logoutSession(25), { code: 'LOGOUT_TIMEOUT' });
});

test('logoutSession requires a server confirmation even with HTTP 200', async () => {
  globalThis.sessionStorage.removeItem = () => assert.fail('unconfirmed logout cleared the local session');
  for (const response of [new Response('<html>Proxy fallback</html>'), Response.json({ logged_out: false })]) {
    globalThis.fetch = async () => response;
    await assert.rejects(() => api.logoutSession(), { code: 'LOGOUT_UNCONFIRMED' });
  }
});

test('overview and cursor-paginated history clients match backend routes and query params', async () => {
  api.resetLegacyOverviewFallback();

  requests = [];
  await api.getGpuOverview();
  assert.equal(lastRequest().url, '/api/gpu/overview');

  requests = [];
  await api.getGpuOverview(10);
  assert.equal(lastRequest().url, '/api/gpu/overview?recent_limit=10');

  requests = [];
  await api.getGpuUsageOverview();
  assert.equal(lastRequest().url, '/api/gpu/overview/usage');

  requests = [];
  await api.listGpuHistoryJobs({ limit: 20, cursor: 'v1:abc', state: 'completed,succeeded', system: 'exclude' });
  assert.equal(
    lastRequest().url,
    '/api/gpu/history/jobs?limit=20&cursor=v1%3Aabc&state=completed%2Csucceeded&system=exclude',
  );

  requests = [];
  await api.listGpuHistoryJobs({ limit: 100, active_only: true, system: 'all' });
  assert.equal(lastRequest().url, '/api/gpu/history/jobs?limit=100&active_only=true');

  requests = [];
  await api.listGpuHistoryInstances({ limit: 20, cursor: 'v1:xyz', state: 'retained_idle' });
  assert.equal(lastRequest().url, '/api/gpu/history/instances?limit=20&cursor=v1%3Axyz&state=retained_idle');

  requests = [];
  await api.listGpuHistoryInstances({ limit: 50, active_only: true });
  assert.equal(lastRequest().url, '/api/gpu/history/instances?limit=50&active_only=true');
});

test('overview and history routes fall back once per session only on HTTP 404/405', async () => {
  api.resetLegacyOverviewFallback();
  globalThis.fetch = async (url, init) => {
    const u = String(url);
    requests.push({ url: u, init });
    if (u.startsWith('/api/gpu/overview/usage')) {
      return Response.json({ error: { message: 'Not Found' } }, { status: 404 });
    }
    if (u.startsWith('/api/gpu/overview')) {
      return Response.json({ error: { message: 'Not Found' } }, { status: 404 });
    }
    if (u.startsWith('/api/gpu/history/jobs')) {
      return Response.json({ error: { message: 'Method Not Allowed' } }, { status: 405 });
    }
    if (u.startsWith('/api/gpu/history/instances')) {
      return Response.json({ error: { message: 'Not Found' } }, { status: 404 });
    }
    if (u === '/api/gpu/jobs') {
      return Response.json({
        data: [
          { id: 'j1', state: 'running', workflow_key: 'wf/a', created_at: '2026-12-13T03:00:00Z', updated_at: '2026-12-13T03:01:00Z' },
          { id: 'j2', state: 'running', workflow_key: 'system/native-comfy', system: true, created_at: '2026-12-13T02:00:00Z', updated_at: '2026-12-13T02:01:00Z' },
          { id: 'j3', state: 'completed', workflow_key: 'wf/b', created_at: '2026-12-13T01:00:00Z', updated_at: '2026-12-13T01:01:00Z' },
        ],
      });
    }
    if (u === '/api/gpu/instances') {
      return Response.json({
        data: [
          { id: 'i1', instance_id: 'i1', state: 'ready', instance_pool: 'native', runtime_deleted: false, created_at: '2026-12-13T03:00:00Z', updated_at: '2026-12-13T03:02:00Z' },
          { id: 'i2', instance_id: 'i2', state: 'deleted', instance_pool: 'native', runtime_deleted: true, created_at: '2026-12-13T01:00:00Z', updated_at: '2026-12-13T01:02:00Z' },
        ],
      });
    }
    if (u === '/api/gpu/usage') {
      return Response.json({ data: { today_actual_cu: 1.5, active_runtimes: 1, accounts: [] } });
    }
    return Response.json({ data: {} });
  };

  const ov1 = await api.getGpuOverview();
  assert.equal(ov1.active_jobs_total, 2);
  assert.equal(ov1.active_jobs_count, 1);
  assert.equal(ov1.has_active_jobs, true);
  assert.equal(ov1.active_instances_count, 1);
  assert.equal(ov1.has_active_instances, true);
  assert.equal(ov1.native_ready, true);
  assert.deepEqual(requests.map((r) => r.url), ['/api/gpu/overview', '/api/gpu/jobs', '/api/gpu/instances']);

  // Second call must skip /api/gpu/overview in the same session.
  requests = [];
  const ov2 = await api.getGpuOverview();
  assert.equal(ov2.active_jobs_count, 1);
  assert.deepEqual(requests.map((r) => r.url), ['/api/gpu/jobs', '/api/gpu/instances']);

  // Usage overview falls back once and latches.
  requests = [];
  const u1 = await api.getGpuUsageOverview();
  assert.equal(u1.today_actual_cu, 1.5);
  assert.deepEqual(requests.map((r) => r.url), ['/api/gpu/overview/usage', '/api/gpu/usage']);
  requests = [];
  await api.getGpuUsageOverview();
  assert.deepEqual(requests.map((r) => r.url), ['/api/gpu/usage']);

  // History jobs falls back and supports cursor slicing + system filter.
  requests = [];
  const page1 = await api.listGpuHistoryJobs({ limit: 1, system: 'exclude' });
  assert.equal(page1.items.length, 1);
  assert.equal(page1.items[0].id, 'j1');
  assert.equal(page1.next_cursor, 'legacy:1');
  requests = [];
  const page2 = await api.listGpuHistoryJobs({ limit: 1, system: 'exclude', cursor: page1.next_cursor });
  assert.equal(page2.items.length, 1);
  assert.equal(page2.items[0].id, 'j3');
  assert.equal(page2.next_cursor, null);
  assert.deepEqual(requests.map((r) => r.url), ['/api/gpu/jobs']);

  // History instances falls back and supports cursor slicing.
  requests = [];
  const ip1 = await api.listGpuHistoryInstances({ limit: 1 });
  assert.equal(ip1.items.length, 1);
  assert.equal(ip1.items[0].id, 'i1');
  assert.equal(ip1.next_cursor, 'legacy:1');

  // logout() clears session fallback latch.
  api.logout();
  assert.deepEqual(api.getLegacyOverviewFallbackState(), {
    overview: false,
    usageOverview: false,
    historyJobs: false,
    historyInstances: false,
  });
});

test('overview and history routes never fall back on 401, 403, 400, 5xx, or timeout', async () => {
  for (const status of [400, 401, 403, 500, 503]) {
    api.resetLegacyOverviewFallback();
    requests = [];
    globalThis.fetch = async (url, init) => {
      requests.push({ url: String(url), init });
      return Response.json({ error: { code: `ERR_${status}`, message: `http ${status}` } }, { status });
    };
    await assert.rejects(() => api.getGpuOverview(), (err) => err?.status === status);
    assert.deepEqual(requests.map((r) => r.url), ['/api/gpu/overview']);
    assert.equal(api.getLegacyOverviewFallbackState().overview, false);

    requests = [];
    await assert.rejects(() => api.getGpuUsageOverview(), (err) => err?.status === status);
    assert.deepEqual(requests.map((r) => r.url), ['/api/gpu/overview/usage']);
    assert.equal(api.getLegacyOverviewFallbackState().usageOverview, false);

    requests = [];
    await assert.rejects(() => api.listGpuHistoryJobs({ limit: 20 }), (err) => err?.status === status);
    assert.deepEqual(requests.map((r) => r.url), ['/api/gpu/history/jobs?limit=20']);
    assert.equal(api.getLegacyOverviewFallbackState().historyJobs, false);

    requests = [];
    await assert.rejects(() => api.listGpuHistoryInstances({ limit: 20 }), (err) => err?.status === status);
    assert.deepEqual(requests.map((r) => r.url), ['/api/gpu/history/instances?limit=20']);
    assert.equal(api.getLegacyOverviewFallbackState().historyInstances, false);
  }
});

test('listAllActiveGpuJobs and listAllActiveGpuInstances paginate across cursors and deduplicate by id', async () => {
  api.resetLegacyOverviewFallback();
  requests = [];
  globalThis.fetch = async (url, init) => {
    const u = String(url);
    requests.push({ url: u, init });
    if (u === '/api/gpu/history/jobs?limit=100&active_only=true') {
      return Response.json({ data: { items: [{ id: 'j1', state: 'running' }, { id: 'j2', state: 'queued' }], next_cursor: 'c2' } });
    }
    if (u === '/api/gpu/history/jobs?limit=100&cursor=c2&active_only=true') {
      return Response.json({ data: { items: [{ id: 'j2', state: 'queued' }, { id: 'j3', state: 'running' }], next_cursor: null } });
    }
    if (u === '/api/gpu/history/instances?limit=100&active_only=true') {
      return Response.json({ data: { items: [{ id: 'i1', state: 'ready' }], next_cursor: 'ic2' } });
    }
    if (u === '/api/gpu/history/instances?limit=100&cursor=ic2&active_only=true') {
      return Response.json({ data: { items: [{ id: 'i1', state: 'ready' }, { id: 'i2', state: 'busy' }], next_cursor: null } });
    }
    return Response.json({ data: {} });
  };

  const jobs = await api.listAllActiveGpuJobs();
  assert.deepEqual(jobs.map((j) => j.id), ['j1', 'j2', 'j3']);
  const insts = await api.listAllActiveGpuInstances();
  assert.deepEqual(insts.map((i) => i.id), ['i1', 'i2']);
});
