import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { build } from 'esbuild';

const ALLOWED_ACTION_KEYS = new Set(['action', 'items', 'overwrite', 'also_plugins', 'account_id']);

const { outputFiles } = await build({
  stdin: {
    contents: `
      export { runNativeWorkspaceWorkflowAction } from './src/lib/native-workflows-api';
    `,
    resolveDir: process.cwd(),
    loader: 'ts',
  },
  bundle: true,
  platform: 'node',
  format: 'cjs',
  write: false,
  outfile: 'native-workflows-api-check.cjs',
});

const mod = { exports: {} };
new Function('require', 'module', 'exports', outputFiles[0].text)(
  createRequire(import.meta.url),
  mod,
  mod.exports,
);

const { runNativeWorkspaceWorkflowAction } = mod.exports;

const prevWindow = globalThis.window;
const prevFetch = globalThis.fetch;
const requests = [];

globalThis.window = {
  setTimeout: globalThis.setTimeout.bind(globalThis),
  clearTimeout: globalThis.clearTimeout.bind(globalThis),
  dispatchEvent() {},
};

globalThis.fetch = async (url, init = {}) => {
  const body = init.body ? JSON.parse(String(init.body)) : undefined;
  requests.push({ url: String(url), method: init.method || 'GET', body });
  return new Response(JSON.stringify({ data: { ok: true, count: body?.items?.length ?? 0 }, error: null }), {
    status: 200,
    headers: { 'Content-Type': 'application/json' },
  });
};

try {
  // 1. Trash / archive / restore single workflow payload matches backend schema (`items`, not `workflows`).
  for (const [action, source] of [
    ['trash', 'comfy'],
    ['archive', 'comfy'],
    ['restore', 'archived'],
  ]) {
    const res = await runNativeWorkspaceWorkflowAction({
      action,
      items: [{ source, path: 'demo/portrait.json' }],
    });
    assert.deepEqual(res, { ok: true, count: 1 });
  }

  // 2. Optional fields (`overwrite`, `also_plugins`, `account_id`) serialize cleanly within backend allowlist.
  await runNativeWorkspaceWorkflowAction({
    action: 'trash',
    items: [{ source: 'warmup', path: 'api/demo.json' }],
    overwrite: false,
    also_plugins: { action: 'disable', paths: ['ComfyUI-Demo'], force_in_use: false },
    account_id: 'acc-1',
  });

  assert.equal(requests.length, 4);
  for (const req of requests) {
    assert.equal(req.url, '/api/gpu/native/workspace/workflows/action');
    assert.equal(req.method, 'POST');
    assert.ok(Array.isArray(req.body.items) && req.body.items.length === 1);
    assert.equal('workflows' in req.body, false, 'must not send legacy unsupported field `workflows`');
    assert.equal('linked_plugins' in req.body, false, 'must not send legacy unsupported field `linked_plugins`');
    for (const key of Object.keys(req.body)) {
      assert.ok(ALLOWED_ACTION_KEYS.has(key), `unexpected payload key: ${key}`);
    }
  }
  assert.deepEqual(requests[0].body, {
    action: 'trash',
    items: [{ source: 'comfy', path: 'demo/portrait.json' }],
  });
  assert.deepEqual(requests[3].body.also_plugins, {
    action: 'disable',
    paths: ['ComfyUI-Demo'],
    force_in_use: false,
  });

  // 3. Static contract guard: NativeWorkflowManagerPage must pass `items` to runNativeWorkspaceWorkflowAction.
  const managerSrc = readFileSync('src/pages/NativeWorkflowManagerPage.tsx', 'utf8');
  const actionCallMatch = managerSrc.match(/runNativeWorkspaceWorkflowAction\(\{[\s\S]*?\}\)/);
  assert.ok(actionCallMatch, 'NativeWorkflowManagerPage must call runNativeWorkspaceWorkflowAction');
  assert.match(actionCallMatch[0], /\bitems\s*:/);
  assert.doesNotMatch(actionCallMatch[0], /\bworkflows\s*:/);
} finally {
  if (prevWindow === undefined) delete globalThis.window;
  else globalThis.window = prevWindow;
  globalThis.fetch = prevFetch;
}

console.log('native-workflows-api workspace action contract checks passed');
