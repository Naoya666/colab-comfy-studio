import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync, writeFileSync } from 'node:fs';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { join } from 'node:path';
import { tmpdir } from 'node:os';
import { build } from 'esbuild';

const webRoot = fileURLToPath(new URL('..', import.meta.url));
const read = (rel) => readFileSync(join(webRoot, rel), 'utf8');

async function loadBundledModule(relPath) {
  const compiled = await build({
    entryPoints: [join(webRoot, relPath)],
    bundle: true,
    write: false,
    format: 'esm',
    target: 'es2020',
    define: { 'import.meta.env.VITE_API_BASE_URL': '""' },
    sourcemap: false,
  });
  const outPath = join(tmpdir(), `colab-rest-${Date.now()}-${Math.random()}.mjs`);
  writeFileSync(outPath, compiled.outputFiles[0].text);
  return import(`${pathToFileURL(outPath).href}?t=${Math.random()}`);
}

test('gpu-api exports and wires official Colab REST endpoints', async () => {
  const requests = [];
  globalThis.window = { setTimeout, clearTimeout, dispatchEvent() {} };
  globalThis.sessionStorage = { getItem() { return ''; }, setItem() {}, removeItem() {} };
  globalThis.fetch = async (url, init) => {
    requests.push({ url: String(url), init });
    return new Response(JSON.stringify({ data: { ok: true }, request_id: 'rest-contract-1' }), {
      status: 200,
      headers: { 'content-type': 'application/json' },
    });
  };

  const api = await loadBundledModule('src/lib/gpu-api.ts');

  await api.getRestAllocationRetrySettings();
  assert.equal(requests.at(-1).url, '/api/gpu/settings/allocation-retry-rest');

  await api.saveRestAllocationRetrySettings({
    enabled: true,
    min_post_interval_seconds: 32,
    retry_cooldown_seconds: 5,
    max_total_attempts: 10,
    max_attempts_per_account: 6,
    enforce_local_window_limits: false,
    local_window_count_mode: 'succeeded_only',
    quota_per_user_per_minute: 2,
    quota_per_user_per_4hours: 8,
    quota_per_user_per_day: 20,
    quota_per_project_per_minute: 20,
  });
  assert.equal(requests.at(-1).url, '/api/gpu/settings/allocation-retry-rest');
  assert.equal(requests.at(-1).init.method, 'PUT');
  assert.equal(JSON.parse(requests.at(-1).init.body).min_post_interval_seconds, 32);

  await api.getComputeRestQuota();
  assert.equal(requests.at(-1).url, '/api/gpu/compute/rest-quota');

  await api.startGoogleAccountAuth('acct-1', 'colab_rest', 'rest-start-1');
  assert.equal(requests.at(-1).url, '/api/gpu/accounts/acct-1/auth/colab_rest/start');
  assert.deepEqual(JSON.parse(requests.at(-1).init.body), { purpose: 'colab_rest' });

  await api.completeGoogleAccountAuth('acct-1', 'colab_rest', { code: '4/0A-rest', state: 'st-1' }, 'rest-complete-1');
  assert.equal(requests.at(-1).url, '/api/gpu/accounts/acct-1/auth/colab_rest/complete');
  assert.deepEqual(JSON.parse(requests.at(-1).init.body), { purpose: 'colab_rest', code: '4/0A-rest', state: 'st-1' });

  await api.disconnectGoogleAccountPurpose('acct-1', { purpose: 'colab_rest', revoke_remote: false }, 'rest-disc-1');
  assert.equal(requests.at(-1).url, '/api/gpu/accounts/acct-1/auth/disconnect');
  assert.deepEqual(JSON.parse(requests.at(-1).init.body), { purpose: 'colab_rest', revoke_remote: false });

  await api.checkAccountAuth('acct-1', 'colab_rest');
  assert.equal(requests.at(-1).url, '/api/gpu/accounts/acct-1/auth/check');
  assert.deepEqual(JSON.parse(requests.at(-1).init.body), { purpose: 'colab_rest' });
});

test('AllocationRetrySettings separates CLI tunnel and official REST API retry & quota tabs', () => {
  const retry = read('src/components/AllocationRetrySettings.tsx');
  assert.match(retry, /CLI 隧道抢卡设置/);
  assert.match(retry, /官方 REST API 抢卡与配额设置/);
  assert.match(retry, /getRestAllocationRetrySettings/);
  assert.match(retry, /saveRestAllocationRetrySettings/);
  assert.match(retry, /min_post_interval_seconds/);
  assert.match(retry, /retry_cooldown_seconds/);
  assert.match(retry, /max_total_attempts/);
  assert.match(retry, /max_attempts_per_account/);
  assert.match(retry, /enforce_local_window_limits/);
  assert.match(retry, /local_window_count_mode/);
  assert.match(retry, /锁定本次所选 GPU 规格，不做升\/降配/);
});

test('NativeComfyPage exposes explicit CLI vs REST selector, locked spec notice, REST quota view, and channel badge', () => {
  const nativePage = read('src/pages/NativeComfyPage.tsx');
  assert.match(nativePage, /Colab CLI 隧道（默认）/);
  assert.match(nativePage, /官方 REST API/);
  assert.match(nativePage, /allocation_channel:\s*isRestChannel \? 'colab_rest' : 'colab_cli'/);
  assert.match(nativePage, /getComputeRestQuota/);
  assert.match(nativePage, /锁定所选规格，不做升\/降配/);
  assert.match(nativePage, /REST 抢卡配置/);
  assert.match(nativePage, /nativeChannelBadge/);
  assert.match(nativePage, /initialTab="rest"/);
});

test('GoogleWebOAuthDialog supports colab_rest probe details and activation link without experimental badge', () => {
  const dialog = read('src/components/GoogleWebOAuthDialog.tsx');
  assert.match(dialog, /官方 REST API 抢卡通道/);
  assert.match(dialog, /activation_url/);
  assert.match(dialog, /subscription_tier/);
  assert.doesNotMatch(dialog, /channelTagExperimental/);
});

test('formatAllocationRetryHeadline formats REST attempt budget accurately', async () => {
  const copyMod = await loadBundledModule('src/lib/allocation-retry-copy.ts');
  const initial = copyMod.formatAllocationRetryHeadline({
    allocation_channel: 'colab_rest',
    phase: 'waiting',
    total_attempts_used: 0,
    max_total_attempts: 3,
    next_retry_at: 1030,
  }, 1000);
  assert.match(initial, /等待首次申请.*0\/3 次.*30 秒后尝试/);
  const waiting = copyMod.formatAllocationRetryHeadline(
    {
      allocation_channel: 'colab_rest',
      phase: 'waiting',
      total_attempts_used: 3,
      max_total_attempts: 10,
      next_retry_at: 1030,
      next_account_alias: 'Pro号',
      next_spec: { variant: 'VARIANT_GPU', accelerator: 'L4', shape: 'SHAPE_STANDARD' },
    },
    1000,
  );
  assert.match(waiting, /REST 自动排队抢卡中（已尝试 3\/10 次）/);
  assert.match(waiting, /30 秒后尝试/);
  assert.match(waiting, /Pro号/);
});
