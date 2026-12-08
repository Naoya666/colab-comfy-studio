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

test('exports the v0.2 account, instance, and workbench client functions', () => {
  for (const name of [
    'getGoogleAccounts', 'createGoogleAccount', 'updateGoogleAccount',
    'disconnectGoogleAccount', 'deleteGoogleAccount', 'startGoogleAccountAuth',
    'startColabCliAuth', 'completeColabCliAuth', 'importColabCliCredentials', 'getAccountRuntimes',
    'listGpuInstances', 'getGpuInstance', 'getInstanceJobs', 'getInstanceEvents',
    'setInstanceRetention', 'stopInstance', 'getWorkbench', 'workbenchAction',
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

test('retention, stop, and workbench writes send exact safe bodies', async () => {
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

  requests = [];
  await api.getWorkbench('instance/1');
  assert.equal(lastRequest().url, '/api/gpu/instances/instance%2F1/workbench');
  requests = [];
  result = await jsonBody(api.workbenchAction('instance/1', 'health', { verbose: true }, 'workbench-1'));
  assert.equal(result.request.url, '/api/gpu/instances/instance%2F1/workbench/actions');
  assert.equal(header(result.request, 'Idempotency-Key'), 'workbench-1');
  assert.deepEqual(result.body, { action: 'health', verbose: true });
  requests = [];
  result = await jsonBody(api.workbenchAction('instance/1', 'get_reviewed_graph', {
    workflow_key: 'demo-mock', workflow_version: 1,
  }, 'graph-1'));
  assert.deepEqual(result.body, { action: 'get_reviewed_graph', workflow_key: 'demo-mock', workflow_version: 1 });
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

test('createGpuBatch accepts the v0.2 retain mode and envelopes are unwrapped', async () => {
  const result = await api.createGpuBatch([], 'retain', 'batch-1');
  assert.deepEqual(result, { ok: true });
  const request = lastRequest();
  assert.equal(header(request, 'Idempotency-Key'), 'batch-1');
  assert.deepEqual(JSON.parse(request.init.body), { jobs: [], mode: 'retain' });
});

test('project default, batch asset move, and optional project_id queries match backend contract', async () => {
  await api.setDefaultProject('proj/1');
  let request = lastRequest();
  assert.equal(request.url, '/api/gpu/projects/proj%2F1/default');
  assert.equal(request.init.method, 'POST');

  requests = [];
  const moved = await jsonBody(api.batchMoveAssets(['a1', 'a2'], 'proj-2'));
  assert.equal(moved.request.url, '/api/assets/batch-move');
  assert.equal(moved.request.init.method, 'POST');
  assert.deepEqual(moved.body, { asset_ids: ['a1', 'a2'], target_project_id: 'proj-2' });

  requests = [];
  await api.getGpuJobs();
  assert.equal(lastRequest().url, '/api/gpu/jobs');
  requests = [];
  await api.getGpuJobs('p1');
  assert.equal(lastRequest().url, '/api/gpu/jobs?project_id=p1');

  requests = [];
  await api.getGpuGallery();
  assert.equal(lastRequest().url, '/api/gpu/gallery');
  requests = [];
  await api.getReferenceAssets();
  assert.equal(lastRequest().url, '/api/assets');

  requests = [];
  await api.exportGpuWorkflow('wf/1');
  assert.equal(lastRequest().url, '/api/gpu/workflows/wf%2F1/export');
  assert.equal(lastRequest().init.method, undefined);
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
  result = await jsonBody(api.previewLocalStorageCleanup({ action: 'unfavorited_outputs', older_than_days: 30, project_id: 'p1' }));
  assert.equal(result.request.url, '/api/gpu/storage/local/cleanup/preview');
  assert.equal(result.request.init.method, 'POST');
  assert.deepEqual(result.body, { action: 'unfavorited_outputs', older_than_days: 30, project_id: 'p1' });

  requests = [];
  result = await jsonBody(api.executeLocalStorageCleanup({ action: 'thumb_cache', confirmed: true }));
  assert.equal(result.request.url, '/api/gpu/storage/local/cleanup');
  assert.equal(result.request.init.method, 'POST');
  assert.deepEqual(result.body, { action: 'thumb_cache', confirmed: true });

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
