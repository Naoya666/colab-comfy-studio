import assert from 'node:assert/strict';
import { test } from 'node:test';
import { readFileSync } from 'node:fs';
import { build } from 'esbuild';

async function loadModule() {
  const result = await build({
    entryPoints: ['src/lib/native-session-state.ts'],
    bundle: true,
    format: 'esm',
    write: false,
  });
  const code = result.outputFiles[0].text;
  return import('data:text/javascript;base64,' + Buffer.from(code).toString('base64'));
}

test('degraded active native session keeps session panel visible and surfaces tunnel error instead of completed state', async () => {
  const { deriveNativeSessionViewState } = await loadModule();
  const view = deriveNativeSessionViewState({
    status: {
      instance_id: 'inst-a100-1',
      ready: false,
      state: 'completed',
      tunnel_error_code: 'NATIVE_SSH_UNSUPPORTED',
      tunnel_error: '此 Colab 运行时未启用 SSH，可切换 Cloudflare Tunnel',
      error: '此 Colab 运行时未启用 SSH，可切换 Cloudflare Tunnel',
      standby_instance: null,
      transferring_in: null,
      transferred_out: null,
    },
    restartInProgress: false,
    hasRestartRecord: false,
    startupPending: false,
    pendingStart: false,
    draining: false,
  });

  assert.equal(view.sessionDegraded, true);
  assert.equal(view.showSessionPanel, true);
  assert.equal(view.sessionStatusLabel, '通道异常');
  assert.equal(view.sessionStatusTone, 'warn');
  assert.equal(view.activityStatusLabel, '实例运行中，连接通道异常');
  assert.equal(view.degradedDetail, '此 Colab 运行时未启用 SSH，可切换 Cloudflare Tunnel');
});

test('healthy, starting, standby, and stopped states preserve existing NativeComfyPage semantics', async () => {
  const { deriveNativeSessionViewState } = await loadModule();

  const ready = deriveNativeSessionViewState({
    status: { instance_id: 'inst-1', ready: true, state: 'completed' },
    restartInProgress: false,
    hasRestartRecord: false,
    startupPending: false,
    pendingStart: false,
    draining: false,
  });
  assert.equal(ready.sessionDegraded, false);
  assert.equal(ready.showSessionPanel, true);
  assert.equal(ready.sessionStatusLabel, '服务就绪');
  assert.equal(ready.sessionStatusTone, 'live');
  assert.equal(ready.activityStatusLabel, '服务就绪');

  const starting = deriveNativeSessionViewState({
    status: { instance_id: 'inst-1', ready: false, state: 'running' },
    restartInProgress: false,
    hasRestartRecord: false,
    startupPending: true,
    pendingStart: false,
    draining: false,
  });
  assert.equal(starting.sessionDegraded, false);
  assert.equal(starting.showSessionPanel, false);
  assert.equal(starting.sessionStatusLabel, '启动中');

  const standby = deriveNativeSessionViewState({
    status: {
      instance_id: 'inst-1',
      ready: false,
      state: 'failed',
      standby_instance: { instance_id: 'inst-1' },
    },
    restartInProgress: false,
    hasRestartRecord: false,
    startupPending: false,
    pendingStart: false,
    draining: false,
  });
  assert.equal(standby.sessionDegraded, false);
  assert.equal(standby.showSessionPanel, false);

  const reclaimed = deriveNativeSessionViewState({
    status: { instance_id: null, ready: false, state: 'completed', error: 'Colab 运行时已回收' },
    restartInProgress: false,
    hasRestartRecord: false,
    startupPending: false,
    pendingStart: false,
    draining: false,
  });
  assert.equal(reclaimed.sessionDegraded, false);
  assert.equal(reclaimed.showSessionPanel, false);
  assert.equal(reclaimed.activityStatusLabel, '当前状态：已完成');
});

test('NativeComfyPage renders degraded warning banner and recheck action without falling back to start form', () => {
  const src = readFileSync('src/pages/NativeComfyPage.tsx', 'utf8');
  assert.match(src, /deriveNativeSessionViewState/);
  assert.match(src, /原生实例仍在运行，但连接通道异常/);
  assert.match(src, /重新检测连接/);
  assert.match(src, /前往算力中心/);
});
