import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';
import { transform } from 'esbuild';

async function loadTimelineModule() {
  const stageRows = readFileSync('src/lib/job-stage-rows.ts', 'utf8');
  const timeline = readFileSync('src/lib/stage-timeline.ts', 'utf8')
    .replace(/^import .*?;\n/gm, '');
  const { code } = await transform(`${stageRows}\n${timeline}`, { loader: 'ts', format: 'esm' });
  return import('data:text/javascript;base64,' + Buffer.from(code).toString('base64'));
}

test('stage heat ratio increases monotonically and shifts hue from green toward red', async () => {
  const { stageHeatRatio, stageHeatLevel, stageHeatColor } = await loadTimelineModule();
  const r0 = stageHeatRatio(0);
  const r2 = stageHeatRatio(2);
  const r12 = stageHeatRatio(12);
  const r40 = stageHeatRatio(40);
  const r90 = stageHeatRatio(90);
  assert.equal(r0, 0);
  assert.ok(r0 < r2 && r2 < r12 && r12 < r40 && r40 < r90 && r90 === 1);
  assert.equal(stageHeatLevel(2), 'fast');
  assert.equal(stageHeatLevel(10), 'normal');
  assert.equal(stageHeatLevel(24), 'slow');
  assert.equal(stageHeatLevel(50), 'hot');

  const hue = (css) => Number(css.match(/^hsl\((\d+)/)?.[1]);
  assert.ok(hue(stageHeatColor(1)) > hue(stageHeatColor(15)));
  assert.ok(hue(stageHeatColor(15)) > hue(stageHeatColor(60)));
  assert.equal(stageHeatColor(1, 'failed'), 'var(--danger)');
});

test('buildNativeStartupStages orders chronologically, denoises fast tail stages, and ticks active stage live', async () => {
  const { buildNativeStartupStages, computeTimelineSegments } = await loadTimelineModule();
  const fastTail = buildNativeStartupStages({
    state: 'completed',
    timingDetails: {
      comfy_start: { seconds: 24.5, source: 'worker', status: 'completed' },
      queue: { seconds: 2.0, source: 'events', status: 'completed' },
      native_system: { seconds: 6.1, source: 'worker', status: 'completed' },
      upload: { seconds: 0.3, source: 'events', status: 'completed' },
      cleanup: { seconds: 0.4, source: 'events', status: 'completed' },
    },
  });
  assert.deepEqual(fastTail.map((s) => s.key), ['queue', 'native_system', 'comfy_start']);

  const slowTail = buildNativeStartupStages({
    state: 'completed',
    timingDetails: {
      native_system: { seconds: 5.0, source: 'worker', status: 'completed' },
      upload: { seconds: 1.2, source: 'events', status: 'completed' },
      cleanup: { seconds: 1.3, source: 'events', status: 'completed' },
    },
  });
  assert.deepEqual(slowTail.map((s) => [s.key, s.label, s.seconds]), [
    ['native_system', '安装系统依赖', 5.0],
    ['native_finalize', '服务就绪收尾', 2.5],
  ]);

  const running = buildNativeStartupStages({
    state: 'running',
    stage: 'native_env_cache',
    timingDetails: {
      allocate: { seconds: 4.0, source: 'events', status: 'completed' },
      native_env_cache: { seconds: 10.0, source: 'worker', status: 'in_progress' },
    },
    elapsedDeltaSeconds: 3.4,
  });
  assert.equal(running[1].key, 'native_env_cache');
  assert.equal(running[1].status, 'in_progress');
  assert.equal(running[1].seconds, 13.4);

  const { segments, totalSeconds, hasInProgress } = computeTimelineSegments(running);
  assert.equal(hasInProgress, true);
  assert.equal(totalSeconds, 17.4);
  assert.equal(segments.length, 2);
  assert.ok(segments[1].percent > segments[0].percent);

  const failedAlloc = buildNativeStartupStages({
    state: 'failed',
    stage: null,
    timingDetails: {
      queue: { seconds: 0.6, source: 'events', status: 'completed' },
      allocate: { seconds: 14.1, source: 'events', status: 'completed' },
      cleanup: { seconds: 65.6, source: 'events', status: 'completed' },
    },
  });
  assert.deepEqual(failedAlloc.map((s) => [s.key, s.label, s.status]), [
    ['queue', '排队等待', 'completed'],
    ['allocate', '分配算力', 'failed'],
    ['cleanup', '释放算力', 'completed'],
  ]);
});

test('buildNativeRestartStages exposes four restart phases with live elapsed and failed phase highlight', async () => {
  const { buildNativeRestartStages } = await loadTimelineModule();
  const active = buildNativeRestartStages({
    restart: {
      restart_id: 'r1',
      instance_id: 'i1',
      phase: 'recovering',
      timing_details: {
        restart_checking: { seconds: 0.4, source: 'events', status: 'completed' },
        restart_syncing: { seconds: 2.1, source: 'events', status: 'completed' },
        restart_rebooting: { seconds: 0.8, source: 'events', status: 'completed' },
        restart_recovering: { seconds: 9.0, source: 'events', status: 'in_progress' },
      },
    },
    elapsedDeltaSeconds: 2.5,
  });
  assert.deepEqual(active.map((s) => [s.key, s.status, s.seconds]), [
    ['restart_checking', 'completed', 0.4],
    ['restart_syncing', 'completed', 2.1],
    ['restart_rebooting', 'completed', 0.8],
    ['restart_recovering', 'in_progress', 11.5],
  ]);

  const failed = buildNativeRestartStages({
    restart: {
      restart_id: 'r2',
      instance_id: 'i1',
      phase: 'failed',
      failed_phase: 'syncing',
      timing_details: {
        restart_checking: { seconds: 0.3, source: 'events', status: 'completed' },
        restart_syncing: { seconds: 4.2, source: 'events', status: 'completed' },
      },
    },
  });
  assert.equal(failed[1].key, 'restart_syncing');
  assert.equal(failed[1].status, 'failed');
  assert.equal(failed[1].seconds, 4.2);

  const pending = buildNativeRestartStages({
    restart: null,
    pending: true,
    fallbackActiveSeconds: 1.4,
  });
  assert.deepEqual(pending.map((s) => [s.key, s.status, s.seconds]), [
    ['restart_checking', 'in_progress', 1.4],
  ]);
});

test('buildReverseJobStages includes queue/allocate/reverse stages, live ticks, and legacy empty timings', async () => {
  const { buildReverseJobStages, computeTimelineSegments } = await loadTimelineModule();

  const running = buildReverseJobStages({
    state: 'running',
    stage: 'reverse_download_model',
    timingDetails: {
      queue: { seconds: 0.4, source: 'events', status: 'completed' },
      allocate: { seconds: 4.0, source: 'events', status: 'completed' },
      reverse_prepare_runtime: { seconds: 1.5, source: 'worker', status: 'completed' },
      reverse_download_model: { seconds: 12.0, source: 'worker', status: 'in_progress' },
    },
    elapsedDeltaSeconds: 2.0,
  });
  assert.deepEqual(running.map((s) => [s.key, s.status, s.seconds]), [
    ['queue', 'completed', 0.4],
    ['allocate', 'completed', 4.0],
    ['reverse_prepare_runtime', 'completed', 1.5],
    ['reverse_download_model', 'in_progress', 14.0],
  ]);
  const runningSummary = computeTimelineSegments(running);
  assert.equal(runningSummary.hasInProgress, true);
  assert.equal(runningSummary.hasMeasuredDuration, true);
  assert.equal(runningSummary.totalSeconds, 19.9);

  // Completed run drops <1.5s cleanup noise, keeps all reverse stages chronologically
  const completed = buildReverseJobStages({
    state: 'completed',
    stage: 'reverse_infer',
    timingDetails: {
      queue: { seconds: 0.2, source: 'events', status: 'completed' },
      allocate: { seconds: 2.0, source: 'events', status: 'completed' },
      reverse_prepare_runtime: { seconds: 0.5, source: 'worker', status: 'completed' },
      reverse_model_reuse: { seconds: 0.1, source: 'worker', status: 'completed' },
      reverse_free_memory: { seconds: 0.3, source: 'worker', status: 'completed' },
      reverse_infer: { seconds: 1.8, source: 'worker', status: 'completed' },
      cleanup: { seconds: 0.4, source: 'events', status: 'completed' },
    },
  });
  assert.deepEqual(completed.map((s) => s.key), [
    'queue', 'allocate', 'reverse_prepare_runtime', 'reverse_model_reuse', 'reverse_free_memory', 'reverse_infer',
  ]);

  // Legacy completed reverse job with no persisted seconds
  const legacy = buildReverseJobStages({
    state: 'completed',
    stage: 'reverse_infer',
    timings: {},
    timingDetails: {},
  });
  assert.deepEqual(legacy.map((s) => [s.key, s.status, s.seconds]), [
    ['reverse_infer', 'completed', null],
  ]);
  const legacySummary = computeTimelineSegments(legacy);
  assert.equal(legacySummary.hasInProgress, false);
  assert.equal(legacySummary.hasMeasuredDuration, false);
  assert.equal(legacySummary.totalSeconds, 0);
});

test('StageTimelineBar renders consistent duration labels across tooltip/legend/list and handles unmeasured terminal jobs', async () => {
  const { build } = await import('esbuild');
  const { createRequire } = await import('node:module');
  const { outputFiles } = await build({
    stdin: {
      contents: `
        import { createElement } from 'react';
        import { renderToStaticMarkup } from 'react-dom/server';
        import { StageTimelineBar, formatStageDuration } from './src/components/StageTimelineBar';
        module.exports = {
          formatStageDuration,
          render(props) { return renderToStaticMarkup(createElement(StageTimelineBar, props)); },
        };
      `,
      resolveDir: process.cwd(),
      loader: 'tsx',
    },
    bundle: true,
    platform: 'node',
    format: 'cjs',
    write: false,
    outfile: 'timeline-bar-check.cjs',
    external: ['react', 'react-dom/server'],
    loader: { '.css': 'empty' },
  });
  const mod = { exports: {} };
  new Function('require', 'module', 'exports', outputFiles[0].text)(createRequire(import.meta.url), mod, mod.exports);
  const { formatStageDuration, render } = mod.exports;

  assert.equal(formatStageDuration({ seconds: 4.2, status: 'completed' }), '4.2秒');
  assert.equal(formatStageDuration({ seconds: null, status: 'in_progress' }), '进行中');
  assert.equal(formatStageDuration({ seconds: null, status: 'failed' }), '失败');
  assert.equal(formatStageDuration({ seconds: null, status: 'completed' }), '未记录');

  // Legacy terminal job with null seconds -> 暂无计时 + 未记录 (NEVER 0秒 or 进行中 or <1秒)
  const legacyHtml = render({
    title: '反推进度',
    items: [{ key: 'reverse_infer', label: '执行图片反推', seconds: null, status: 'completed' }],
  });
  assert.match(legacyHtml, /暂无计时/);
  assert.match(legacyHtml, /未记录/);
  assert.doesNotMatch(legacyHtml, /总耗时 0秒|进行中|<1秒/);

  // Legacy terminal job with explicit wall-clock fallback
  const fallbackHtml = render({
    title: '反推进度',
    items: [{ key: 'reverse_infer', label: '执行图片反推', seconds: null, status: 'completed' }],
    fallbackTotalSeconds: 12.5,
  });
  assert.match(fallbackHtml, /约 .*12\.5秒/);

  // Running job with sub-step detail and progress
  const activeHtml = render({
    title: '反推进度',
    items: [{ key: 'reverse_download_model', label: '下载和校验反推模型', seconds: 5.0, status: 'in_progress' }],
    activeDetail: '正在下载 model.onnx（120.0 / 445.0 MB）',
    activeProgress: 27,
  });
  assert.match(activeHtml, /已耗时/);
  assert.match(activeHtml, /正在下载 model\.onnx/);
  assert.match(activeHtml, /27%/);

  // Ready-state collapsible mode keeps bar & total visible while hiding detailed stage rows by default
  const collapsedHtml = render({
    title: '启动阶段耗时',
    items: [
      { key: 'allocate', label: '分配 GPU', seconds: 4.5, status: 'completed' },
      { key: 'sync_models', label: '同步模型', seconds: 18.2, status: 'completed' },
      { key: 'boot', label: '启动 ComfyUI', seconds: 9.3, status: 'completed' },
    ],
    defaultDetailsCollapsed: true,
  });
  assert.match(collapsedHtml, /启动阶段耗时/);
  assert.match(collapsedHtml, /总耗时 <strong>32秒<\/strong>/);
  assert.match(collapsedHtml, /展开阶段明细（3 个阶段）/);
  assert.match(collapsedHtml, /最慢：同步模型 18\.2秒/);
  assert.doesNotMatch(collapsedHtml, /aria-label="启动阶段耗时明细"/);
});

test('NativeComfyPage collapses startup/restart stage details once session is ready', async () => {
  const { readFileSync } = await import('node:fs');
  const nativePage = readFileSync(new URL('../src/pages/NativeComfyPage.tsx', import.meta.url), 'utf8');
  assert.match(nativePage, /collapseReadyStartup\s*=\s*Boolean\(status\?\.ready && !startupPending && !restartInProgress\)/);
  assert.match(nativePage, /defaultDetailsCollapsed=\{collapseReadyStartup\}/);
  assert.match(nativePage, /defaultDetailsCollapsed=\{collapseReadyRestart\}/);
});
