import assert from 'node:assert/strict';
import { beforeEach, test } from 'node:test';
import { readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { tmpdir } from 'node:os';
import { pathToFileURL } from 'node:url';
import { build } from 'esbuild';
import ts from 'typescript';

const gpuApiPath = join(process.cwd(), 'src/lib/gpu-api.ts');
const apiClientPath = join(process.cwd(), 'src/lib/api-client.ts');
const reverseApiPath = join(process.cwd(), 'src/lib/reverse-api.ts');
const compatPath = join(process.cwd(), 'tests/gpu-api-compat.ts');
const bundleCache = new Map();

async function loadBundledModule(entryPath, apiBase = '""') {
  const cacheKey = `${entryPath}::${apiBase}`;
  let code = bundleCache.get(cacheKey);
  if (!code) {
    const compiled = await build({
      entryPoints: [entryPath],
      bundle: true,
      write: false,
      format: 'esm',
      target: 'es2022',
      define: { 'import.meta.env.VITE_API_BASE_URL': apiBase },
      sourcemap: false,
    });
    code = compiled.outputFiles[0].text;
    bundleCache.set(cacheKey, code);
  }
  const modulePath = join(tmpdir(), `r2a-contract-${Date.now()}-${Math.random()}.mjs`);
  writeFileSync(modulePath, code);
  return import(`${pathToFileURL(modulePath).href}?t=${Math.random()}`);
}

let api;
let requests;
let storage;
let expiredEvents;
let scheduledTimeouts;

function installGlobals({ token = 'tok-initial', fetchImpl } = {}) {
  requests = [];
  storage = new Map();
  if (token) storage.set('colab-gpu-studio-token', token);
  expiredEvents = 0;
  scheduledTimeouts = [];

  globalThis.sessionStorage = {
    getItem(key) { return storage.get(key) ?? null; },
    setItem(key, value) { storage.set(key, String(value)); },
    removeItem(key) { storage.delete(key); },
  };
  globalThis.window = {
    setTimeout(fn, ms) {
      scheduledTimeouts.push(ms);
      return setTimeout(fn, ms);
    },
    clearTimeout(id) {
      clearTimeout(id);
    },
    dispatchEvent(evt) {
      if (evt?.type === 'gpu-auth-expired') expiredEvents += 1;
    },
  };
  globalThis.fetch = fetchImpl || (async (url, init) => {
    requests.push({ url: String(url), init });
    return new Response(JSON.stringify({ data: { ok: true }, request_id: 'req-ok' }), {
      status: 200,
      headers: { 'content-type': 'application/json' },
    });
  });
}

function headerValue(request, name) {
  return request.init?.headers instanceof Headers
    ? request.init.headers.get(name)
    : request.init?.headers?.[name];
}

beforeEach(async () => {
  installGlobals();
  api = await loadBundledModule(gpuApiPath);
});

test('apiFetch sends credentials, bearer token, JSON content-type, and omits JSON content-type for FormData or empty body', async () => {
  await api.apiFetch('/api/gpu/ping');
  assert.equal(requests.length, 1);
  assert.equal(requests[0].url, '/api/gpu/ping');
  assert.equal(requests[0].init.credentials, 'include');
  assert.equal(headerValue(requests[0], 'Authorization'), 'Bearer tok-initial');
  assert.equal(headerValue(requests[0], 'Content-Type'), null);
  assert.equal(scheduledTimeouts.at(-1), 15000);

  requests = [];
  await api.apiFetch('/api/gpu/echo', { method: 'POST', body: JSON.stringify({ hello: 'world' }) });
  assert.equal(headerValue(requests[0], 'Content-Type'), 'application/json');
  assert.equal(headerValue(requests[0], 'Authorization'), 'Bearer tok-initial');

  requests = [];
  const form = new FormData();
  form.append('note', 'abc');
  await api.apiFetch('/api/gpu/upload', { method: 'POST', body: form });
  assert.equal(headerValue(requests[0], 'Content-Type'), null);
  assert.ok(requests[0].init.body instanceof FormData);
});

test('apiFetch prefixes VITE_API_BASE_URL when configured', async () => {
  const prefixedApi = await loadBundledModule(gpuApiPath, '"https://studio.example.com"');
  await prefixedApi.apiFetch('/api/gpu/ping');
  assert.equal(requests[0].url, 'https://studio.example.com/api/gpu/ping');
  assert.equal(
    prefixedApi.buildOidcLoginUrl('/api/auth/oidc/login', '/#compute'),
    'https://studio.example.com/api/auth/oidc/login?next=%2F%23compute',
  );
});

test('unwrapGpuResponse and apiFetch unwrap envelopes, pass through raw payloads, and wrap envelope errors', async () => {
  assert.deepEqual(api.unwrapGpuResponse({ data: { count: 3 }, request_id: 'r1' }), { count: 3 });
  assert.deepEqual(api.unwrapGpuResponse({ plain: true }), { plain: true });

  assert.throws(
    () => api.unwrapGpuResponse({ error: '后端拒绝', request_id: 'r-str' }),
    (err) => err instanceof api.ApiError
      && err.status === 200
      && err.code === 'GPU_API_ERROR'
      && err.message === '后端拒绝'
      && err.requestId === 'r-str',
  );

  assert.throws(
    () => api.unwrapGpuResponse({
      error: { code: 'QUOTA_EXCEEDED', message: '额度不足', detail: { remaining: 0 } },
      request_id: 'r-obj',
    }),
    (err) => err instanceof api.ApiError
      && err.status === 200
      && err.code === 'QUOTA_EXCEEDED'
      && err.message === '额度不足'
      && err.requestId === 'r-obj'
      && err.detail?.remaining === 0,
  );

  assert.equal(api.apiMessage(new api.ApiError('自定义错误', 400, 'BAD_REQ')), '自定义错误');
  assert.equal(api.apiMessage('not-an-error'), '网络连接失败，请稍后重试');
});

test('apiFetch maps HTTP errors with code/requestId/detail, handles plain-text bodies, and triggers logout on 401 only', async () => {
  globalThis.fetch = async (url, init) => {
    requests.push({ url: String(url), init });
    return new Response(
      JSON.stringify({
        error: { code: 'INVALID_PARAM', message: '参数非法', detail: { field: 'model_key' } },
        request_id: 'req-422',
      }),
      { status: 422, headers: { 'content-type': 'application/json' } },
    );
  };

  await assert.rejects(
    () => api.apiFetch('/api/gpu/test'),
    (err) => err instanceof api.ApiError
      && err.status === 422
      && err.code === 'INVALID_PARAM'
      && err.message === '参数非法'
      && err.requestId === 'req-422'
      && err.detail?.field === 'model_key',
  );
  assert.equal(api.isLoggedIn(), true);
  assert.equal(expiredEvents, 0);

  globalThis.fetch = async () => new Response('Bad Gateway', { status: 502 });
  await assert.rejects(
    () => api.apiFetch('/api/gpu/test'),
    (err) => err instanceof api.ApiError
      && err.status === 502
      && err.code === 'HTTP_ERROR'
      && err.message === '请求失败（502）',
  );
  assert.equal(api.isLoggedIn(), true);
  assert.equal(expiredEvents, 0);

  // Trigger legacy overview fallback first, then verify HTTP 401 clears token, emits event, AND resets fallback state.
  globalThis.fetch = async (url) => {
    const u = String(url);
    if (u.startsWith('/api/gpu/overview')) {
      return Response.json({ error: { message: 'Not Found' } }, { status: 404 });
    }
    if (u === '/api/gpu/jobs' || u === '/api/gpu/instances') {
      return Response.json({ data: [] });
    }
    return Response.json({ error: { code: 'UNAUTHORIZED', message: '会话已过期' }, request_id: 'req-401' }, { status: 401 });
  };

  await api.getGpuOverview();
  assert.equal(api.getLegacyOverviewFallbackState().overview, true);

  await assert.rejects(
    () => api.apiFetch('/api/gpu/protected'),
    (err) => err instanceof api.ApiError
      && err.status === 401
      && err.code === 'UNAUTHORIZED'
      && err.message === '会话已过期'
      && err.requestId === 'req-401',
  );
  assert.equal(api.sessionToken(), '');
  assert.equal(api.isLoggedIn(), false);
  assert.equal(expiredEvents, 1);
  assert.deepEqual(api.getLegacyOverviewFallbackState(), {
    overview: false,
    usageOverview: false,
    historyJobs: false,
    historyInstances: false,
  });
});

test('apiFetch distinguishes caller abort, timeout abort, and non-abort network errors', async () => {
  // Caller-initiated AbortSignal
  const caller = new AbortController();
  globalThis.fetch = (_url, init) => new Promise((_resolve, reject) => {
    init.signal.addEventListener('abort', () => {
      const err = new Error('aborted');
      err.name = 'AbortError';
      reject(err);
    }, { once: true });
  });
  const cancelledPromise = api.apiFetch('/api/gpu/slow', { signal: caller.signal }, 5000);
  caller.abort();
  await assert.rejects(
    () => cancelledPromise,
    (err) => err instanceof api.ApiError && err.status === 0 && err.code === 'NETWORK_TIMEOUT' && err.message === '请求已取消',
  );

  // Timeout abort
  await assert.rejects(
    () => api.apiFetch('/api/gpu/slow', {}, 20),
    (err) => err instanceof api.ApiError
      && err.status === 0
      && err.code === 'NETWORK_TIMEOUT'
      && err.message === '请求超时或网络中断，请刷新后再试',
  );

  // Non-abort network error rethrown directly
  const netErr = new TypeError('Failed to fetch');
  globalThis.fetch = async () => { throw netErr; };
  await assert.rejects(() => api.apiFetch('/api/gpu/down'), (err) => err === netErr);
});

test('login, reauthSession, and logoutSession maintain session storage and reset fallback state only on confirmed logout', async () => {
  // Latch fallback on 404 overview
  globalThis.fetch = async (url, init) => {
    const u = String(url);
    requests.push({ url: u, init });
    if (u === '/api/gpu/overview') return Response.json({ error: { message: 'missing' } }, { status: 404 });
    if (u === '/api/gpu/jobs' || u === '/api/gpu/instances') return Response.json({ data: [] });
    if (u === '/api/auth/logout') return Response.json({ error: { message: 'busy' } }, { status: 503 });
    return Response.json({ data: {} });
  };
  await api.getGpuOverview();
  assert.equal(api.getLegacyOverviewFallbackState().overview, true);

  // Failed logoutSession must preserve token and fallback state
  await assert.rejects(() => api.logoutSession(), { code: 'LOGOUT_FAILED', status: 503 });
  assert.equal(api.sessionToken(), 'tok-initial');
  assert.equal(api.getLegacyOverviewFallbackState().overview, true);

  // Confirmed logoutSession clears token, emits event, and resets fallback state
  globalThis.fetch = async (url, init) => {
    requests.push({ url: String(url), init });
    return Response.json({ logged_out: true });
  };
  await api.logoutSession();
  assert.equal(api.sessionToken(), '');
  assert.equal(expiredEvents, 1);
  assert.equal(api.getLegacyOverviewFallbackState().overview, false);

  // login stores token
  requests = [];
  globalThis.fetch = async (url, init) => {
    requests.push({ url: String(url), init });
    return Response.json({ access_token: 'tok-login-1' });
  };
  const tok = await api.login('secret-pass');
  assert.equal(tok, 'tok-login-1');
  assert.equal(api.sessionToken(), 'tok-login-1');
  assert.equal(requests[0].url, '/api/auth/login');
  assert.deepEqual(JSON.parse(requests[0].init.body), { password: 'secret-pass' });

  // reauthSession sends bearer token, stores refreshed token, and maps error codes without clearing session on 401
  requests = [];
  globalThis.fetch = async (url, init) => {
    requests.push({ url: String(url), init });
    return Response.json({ access_token: 'tok-reauth-2', reauth_expires_in: 600 });
  };
  const reauth = await api.reauthSession('secret-pass');
  assert.deepEqual(reauth, { access_token: 'tok-reauth-2', reauth_expires_in: 600 });
  assert.equal(api.sessionToken(), 'tok-reauth-2');
  assert.equal(requests[0].url, '/api/auth/reauth');
  assert.equal(requests[0].init.credentials, 'include');
  assert.equal(headerValue(requests[0], 'Authorization'), 'Bearer tok-login-1');

  globalThis.fetch = async () => Response.json(
    { error: { code: 'INVALID_PASSWORD', message: '密码错误' }, request_id: 'reauth-bad' },
    { status: 401 },
  );
  await assert.rejects(
    () => api.reauthSession('wrong'),
    (err) => err instanceof api.ApiError
      && err.status === 401
      && err.code === 'INVALID_PASSWORD'
      && err.requestId === 'reauth-bad',
  );
  assert.equal(api.sessionToken(), 'tok-reauth-2');
});

test('reverse catalog, staging, preview, submit, native session, and HF Space settings match backend contract', async () => {
  // getReverseCatalog with explicit accountId (must NOT send account_selection_strategy)
  const controller = new AbortController();
  await api.getReverseCatalog('colab', 'acct/1', controller.signal, 'max_balance');
  assert.equal(requests[0].url, '/api/gpu/reverse/catalog?provider=colab&account_id=acct%2F1');
  assert.equal(requests[0].init.credentials, 'include');
  assert.equal(scheduledTimeouts.at(-1), 45000);

  // getReverseCatalog with auto account + strategy
  requests = [];
  await api.getReverseCatalog('colab', '', undefined, 'idle_first');
  assert.equal(requests[0].url, '/api/gpu/reverse/catalog?provider=colab&account_selection_strategy=idle_first');

  // getReverseCatalog with hf_space and no account/strategy
  requests = [];
  await api.getReverseCatalog('hf_space', '');
  assert.equal(requests[0].url, '/api/gpu/reverse/catalog?provider=hf_space');

  // stageReverseImage: File upload via FormData (explicit name + fallback name)
  requests = [];
  const namedFile = new File([new Uint8Array([1, 2, 3])], 'sample.png', { type: 'image/png' });
  await api.stageReverseImage(namedFile);
  assert.equal(requests[0].url, '/api/gpu/reverse/stage');
  assert.equal(requests[0].init.method, 'POST');
  assert.equal(headerValue(requests[0], 'Content-Type'), null);
  assert.ok(requests[0].init.body instanceof FormData);
  assert.equal(requests[0].init.body.get('image').name, 'sample.png');
  assert.equal(scheduledTimeouts.at(-1), 45000);

  requests = [];
  const unnamedFile = new File([new Uint8Array([1, 2, 3])], '', { type: 'image/webp' });
  await api.stageReverseImage(unnamedFile);
  assert.equal(requests[0].init.body.get('image').name, 'clipboard.webp');

  // stageReverseImage: URL and asset JSON payloads
  requests = [];
  await api.stageReverseImage({ source_kind: 'url', url: 'https://example.com/a.png' });
  assert.equal(requests[0].url, '/api/gpu/reverse/stage');
  assert.equal(headerValue(requests[0], 'Content-Type'), 'application/json');
  assert.deepEqual(JSON.parse(requests[0].init.body), { source_kind: 'url', url: 'https://example.com/a.png' });

  requests = [];
  await api.stageReverseImage({ source_kind: 'asset', asset_id: 'asset-9' });
  assert.deepEqual(JSON.parse(requests[0].init.body), { source_kind: 'asset', asset_id: 'asset-9' });

  // deleteReverseStage
  requests = [];
  await api.deleteReverseStage('stage/1?x');
  assert.equal(requests[0].url, '/api/gpu/reverse/stage/stage%2F1%3Fx');
  assert.equal(requests[0].init.method, 'DELETE');
  assert.equal(scheduledTimeouts.at(-1), 15000);

  // previewReverseJob
  requests = [];
  const selection = {
    model_key: 'wd14_eva02',
    provider: 'colab',
    compute_spec: { variant: 'VARIANT_GPU', accelerator: 'T4', shape: 'SHAPE_STANDARD' },
    account_id: 'acct-1',
    lifecycle: 'smart',
    retain_idle_minutes: 15,
    max_runtime_minutes: 60,
  };
  await api.previewReverseJob(selection);
  assert.equal(requests[0].url, '/api/gpu/reverse/preview');
  assert.equal(requests[0].init.method, 'POST');
  assert.deepEqual(JSON.parse(requests[0].init.body), selection);
  assert.equal(scheduledTimeouts.at(-1), 60000);

  // createReverseJob with Idempotency-Key
  requests = [];
  const submission = {
    ...selection,
    staged_image_id: 'stg-1',
    output_style: 'danbooru_tags',
    target_mode: 'create_new',
    target_instance_id: null,
    confirm_lifetime_shortening: false,
    extra_instruction: '',
    wd14_general_threshold: 0.35,
    wd14_character_threshold: 0.85,
    wd14_keep_rating: false,
    wd14_replace_underscores: true,
  };
  await api.createReverseJob(submission, 'rev-idem-1');
  assert.equal(requests[0].url, '/api/gpu/reverse/jobs');
  assert.equal(requests[0].init.method, 'POST');
  assert.equal(headerValue(requests[0], 'Idempotency-Key'), 'rev-idem-1');
  assert.deepEqual(JSON.parse(requests[0].init.body), submission);
  assert.equal(scheduledTimeouts.at(-1), 60000);

  // getReverseNativeSession
  requests = [];
  await api.getReverseNativeSession('job/42');
  assert.equal(requests[0].url, '/api/gpu/reverse/jobs/job%2F42/native-session');
  assert.equal(requests[0].init.method, undefined);

  // HF Space reverse settings
  requests = [];
  await api.getHfReverseSettings();
  assert.equal(requests[0].url, '/api/settings/reverse-hf-space');
  assert.equal(requests[0].init.cache, 'no-store');

  requests = [];
  await api.saveHfReverseSettings({ space_url: 'owner/space', clear_token: true });
  assert.equal(requests[0].url, '/api/settings/reverse-hf-space');
  assert.equal(requests[0].init.method, 'PUT');
  assert.deepEqual(JSON.parse(requests[0].init.body), { space_url: 'owner/space', clear_token: true });

  requests = [];
  await api.testHfReverseSettings();
  assert.equal(requests[0].url, '/api/settings/reverse-hf-space/test');
  assert.equal(requests[0].init.method, 'POST');
  assert.deepEqual(JSON.parse(requests[0].init.body), {});
  assert.equal(scheduledTimeouts.at(-1), 30000);

  requests = [];
  await api.testHfReverseSettings({ space_url: 'https://demo.hf.space', hf_token: 'hf_test' });
  assert.deepEqual(JSON.parse(requests[0].init.body), { space_url: 'https://demo.hf.space', hf_token: 'hf_test' });

  // getReverseCatalog forwards caller AbortSignal cancellation
  const abortCtrl = new AbortController();
  globalThis.fetch = (_url, init) => new Promise((_resolve, reject) => {
    init.signal.addEventListener('abort', () => {
      const err = new Error('aborted');
      err.name = 'AbortError';
      reject(err);
    }, { once: true });
  });
  const catalogPending = api.getReverseCatalog('colab', 'acct-1', abortCtrl.signal);
  abortCtrl.abort();
  await assert.rejects(
    () => catalogPending,
    (err) => err instanceof api.ApiError && err.code === 'NETWORK_TIMEOUT' && err.message === '请求已取消',
  );

  // createReverseJob preserves domain error codes and status
  globalThis.fetch = async () => Response.json(
    { error: { code: 'HF_SPACE_TARGET_CHANGED', message: '目标 Space 已变更' }, request_id: 'rev-409' },
    { status: 409 },
  );
  await assert.rejects(
    () => api.createReverseJob(submission, 'rev-idem-2'),
    (err) => err instanceof api.ApiError
      && err.status === 409
      && err.code === 'HF_SPACE_TARGET_CHANGED'
      && err.requestId === 'rev-409',
  );
});

test('reverse pure helpers format thumbnails, model labels, and style labels consistently', () => {
  assert.equal(api.reverseJobThumbnailUrl('job/1#a'), '/api/gpu/reverse/jobs/job%2F1%23a/thumbnail');
  assert.equal(api.formatReverseModelLabel(null), '图片反推');
  assert.equal(api.formatReverseModelLabel({ model_key: 'wd14', model_label: 'WD14 v3', output_style: 'danbooru_tags', target_mode: 'hf_space', effective_spec: { variant: 'VARIANT_CLOUD', accelerator: 'HF_SPACE', shape: 'SHAPE_STANDARD' }, borrowed_native: false }), 'WD14 v3');
  assert.equal(api.formatReverseModelLabel({
    model_key: 'joycaption',
    model_label: 'JoyCaption',
    tag_model_key: 'wd14',
    tag_model_label: 'WD14 v3',
    output_style: 'english_detailed',
    target_mode: 'create_new',
    effective_spec: { variant: 'VARIANT_GPU', accelerator: 'L4', shape: 'SHAPE_STANDARD' },
    borrowed_native: false,
  }), 'JoyCaption + WD14 v3');
  assert.equal(api.formatReverseModelLabel({
    model_key: 'wd14',
    model_label: 'WD14 v3',
    tag_model_key: 'wd14',
    tag_model_label: 'WD14 v3',
    output_style: 'danbooru_tags',
    target_mode: 'create_new',
    effective_spec: { variant: 'VARIANT_GPU', accelerator: 'T4', shape: 'SHAPE_STANDARD' },
    borrowed_native: false,
  }), 'WD14 v3');
  // Summary shape without tag_model_key
  assert.equal(api.formatReverseModelLabel({
    model_label: 'Qwen-VL',
    tag_model_label: 'WD14 v3',
    output_style: 'chinese_detailed',
  }), 'Qwen-VL + WD14 v3');

  assert.equal(api.formatReverseStyleLabel(null), '');
  assert.equal(api.formatReverseStyleLabel({ output_style: 'danbooru_tags' }), 'Danbooru 标签');
  assert.equal(api.formatReverseStyleLabel({ output_style: 'english_detailed', tag_model_label: 'WD14 v3' }), '详细英文 + Danbooru 标签');
  assert.equal(api.formatReverseStyleLabel({ output_style: 'workflow_json' }), '工作流 JSON');
});

test('gpu-api callers can read GpuJob fields from an inferred createReverseJob result', () => {
  const config = ts.readConfigFile('tsconfig.json', ts.sys.readFile);
  const { options } = ts.parseJsonConfigFileContent(config.config, ts.sys, process.cwd());
  const program = ts.createProgram([compatPath], options);
  const diagnostics = ts.getPreEmitDiagnostics(program);
  assert.equal(diagnostics.length, 0, ts.formatDiagnostics(diagnostics, ts.createCompilerHost(options)));
});

test('a reverse-api 401 uses the same ApiError and clears the gpu-api overview fallback', async () => {
  const { gpu, client, reverse } = await loadBundledModule(compatPath);
  assert.equal(gpu.ApiError, client.ApiError);
  assert.equal(gpu.createReverseJob, reverse.createReverseJob);
  globalThis.fetch = async (url) => {
    if (url === '/api/gpu/overview') return Response.json({}, { status: 404 });
    if (url === '/api/gpu/reverse/jobs/job-1/native-session') return Response.json({}, { status: 401 });
    return Response.json({ data: [] });
  };

  await gpu.getGpuOverview();
  assert.equal(gpu.getLegacyOverviewFallbackState().overview, true);
  await assert.rejects(
    reverse.getReverseNativeSession('job-1'),
    (err) => err instanceof gpu.ApiError && err.status === 401,
  );
  assert.equal(gpu.getLegacyOverviewFallbackState().overview, false);
  assert.equal(gpu.sessionToken(), '');
  assert.equal(expiredEvents, 1);
});

test('api-client standalone logout cleanup hooks run safely on logout/401/confirmed logoutSession and can be unregistered', async () => {
  const client = await loadBundledModule(apiClientPath);
  const events = [];
  const unregisterA = client.registerLogoutCleanup(() => { events.push('a'); });
  client.registerLogoutCleanup(() => {
    events.push('throwing');
    throw new Error('cleanup failure should not block logout');
  });
  client.registerLogoutCleanup(() => { events.push('b'); });

  client.logout();
  assert.deepEqual(events, ['a', 'throwing', 'b']);
  assert.equal(client.sessionToken(), '');
  assert.equal(expiredEvents, 1);

  // Unregistering stops further notifications
  unregisterA();
  events.length = 0;
  storage.set('colab-gpu-studio-token', 'tok-401');
  globalThis.fetch = async () => Response.json({ error: { code: 'EXPIRED', message: '过期' } }, { status: 401 });
  await assert.rejects(() => client.apiFetch('/api/gpu/any'), (err) => err instanceof client.ApiError && err.status === 401);
  assert.deepEqual(events, ['throwing', 'b']);
  assert.equal(client.sessionToken(), '');
  assert.equal(expiredEvents, 2);
});

test('reverse-api standalone module matches gpu-api contract directly without importing gpu-api', async () => {
  const reverse = await loadBundledModule(reverseApiPath);

  const controller = new AbortController();
  await reverse.getReverseCatalog('colab', 'acct/9', controller.signal, 'round_robin');
  assert.equal(requests[0].url, '/api/gpu/reverse/catalog?provider=colab&account_id=acct%2F9');
  assert.equal(requests[0].init.credentials, 'include');
  assert.equal(headerValue(requests[0], 'Authorization'), 'Bearer tok-initial');
  assert.equal(scheduledTimeouts.at(-1), 45000);

  requests = [];
  await reverse.stageReverseImage(new File([new Uint8Array([9])], '', { type: 'image/png' }));
  assert.equal(requests[0].url, '/api/gpu/reverse/stage');
  assert.equal(headerValue(requests[0], 'Content-Type'), null);
  assert.equal(requests[0].init.body.get('image').name, 'clipboard.png');

  requests = [];
  await reverse.createReverseJob({
    model_key: 'wd14',
    provider: 'hf_space',
    compute_spec: null,
    account_id: null,
    lifecycle: 'save',
    retain_idle_minutes: 0,
    max_runtime_minutes: 10,
    staged_image_id: 'stg-direct',
    output_style: 'danbooru_tags',
    target_mode: 'hf_space',
    target_instance_id: null,
    confirm_lifetime_shortening: false,
    extra_instruction: '',
    wd14_general_threshold: 0.35,
    wd14_character_threshold: 0.85,
    wd14_keep_rating: false,
    wd14_replace_underscores: true,
  }, 'direct-idem-1');
  assert.equal(requests[0].url, '/api/gpu/reverse/jobs');
  assert.equal(headerValue(requests[0], 'Idempotency-Key'), 'direct-idem-1');
  assert.equal(scheduledTimeouts.at(-1), 60000);

  requests = [];
  await reverse.getHfReverseSettings();
  assert.equal(requests[0].url, '/api/settings/reverse-hf-space');
  assert.equal(requests[0].init.cache, 'no-store');

  requests = [];
  await reverse.testHfReverseSettings({ space_url: 'owner/demo' });
  assert.equal(requests[0].url, '/api/settings/reverse-hf-space/test');
  assert.equal(scheduledTimeouts.at(-1), 30000);

  assert.equal(reverse.reverseJobThumbnailUrl('a/b'), api.reverseJobThumbnailUrl('a/b'));
  assert.equal(reverse.formatReverseStyleLabel({ output_style: 'chinese_detailed' }), '详细中文');
});

test('R2a dependency graph is strictly unidirectional with no cycle back to gpu-api', () => {
  const importSpecifiers = (relPath) => {
    const src = readFileSync(join(process.cwd(), relPath), 'utf8');
    return Array.from(src.matchAll(/from\s+['"]([^'"]+)['"]/g), (m) => m[1]);
  };

  assert.deepEqual(importSpecifiers('src/lib/api-client.ts'), [], 'api-client.ts must have zero imports');
  assert.deepEqual(importSpecifiers('src/lib/rate-format.ts'), [], 'rate-format.ts must be a leaf module');

  const reverseDeps = importSpecifiers('src/lib/reverse-api.ts');
  assert.ok(reverseDeps.includes('./api-client'), 'reverse-api.ts must depend on ./api-client');
  assert.ok(!reverseDeps.some((dep) => dep.includes('gpu-api')), 'reverse-api.ts must never import gpu-api');

  // Verify transitive local dependencies of reverse-api never loop back to gpu-api
  const visited = new Set();
  const queue = [...reverseDeps];
  while (queue.length > 0) {
    const dep = queue.shift();
    if (!dep.startsWith('./') || visited.has(dep)) continue;
    visited.add(dep);
    assert.ok(!dep.includes('gpu-api'), `transitive dependency ${dep} must not point to gpu-api`);
    const nextPath = `src/lib/${dep.slice(2)}.ts`;
    for (const child of importSpecifiers(nextPath)) {
      queue.push(child);
    }
  }

  for (const decoupledFile of [
    'src/components/HfReverseSettings.tsx',
    'src/components/ReverseTagBreakdown.tsx',
    'src/lib/reverse-tag-filter.ts',
    'src/lib/oidc-auth.ts',
  ]) {
    const deps = importSpecifiers(decoupledFile);
    assert.ok(!deps.some((dep) => dep.includes('gpu-api')), `${decoupledFile} should no longer import gpu-api`);
  }
});
