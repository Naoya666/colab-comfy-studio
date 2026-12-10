import assert from 'node:assert/strict';
import { test } from 'node:test';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { build } from 'esbuild';

const webRoot = process.cwd();
const readSrc = (rel) => readFileSync(join(webRoot, 'src', rel), 'utf8');

const bundled = await build({
  stdin: {
    contents: `
      export * from './src/lib/route-state.ts';
      export * from './src/lib/train-api.ts';
      export * from './src/lib/train-studio-helpers.ts';
      export * from './src/lib/instance-display.ts';
      export * from './src/lib/job-stage-rows.ts';
      export * from './src/lib/gpu-status-summary.ts';
    `,
    resolveDir: webRoot,
    sourcefile: 'train-stage2-entry.ts',
    loader: 'ts',
  },
  bundle: true,
  format: 'esm',
  write: false,
  platform: 'node',
  logLevel: 'silent',
});

const mod = await import(
  'data:text/javascript;base64,' + Buffer.from(bundled.outputFiles[0].text).toString('base64')
);

test('route-state preserves trainRunId on #/train/runs?run=<id>', () => {
  const parsed = mod.parseHashRoute('#/train/runs?run=trn_abc123');
  assert.equal(parsed.tab, '炼丹');
  assert.equal(parsed.trainSubTab, 'runs');
  assert.equal(parsed.trainRunId, 'trn_abc123');
  assert.equal(mod.formatHashRoute(parsed), '#/train/runs?run=trn_abc123');
});

test('buildTrainStageTimeline builds 8-stage light training timeline accurately', () => {
  const runningItems = mod.buildTrainStageTimeline(
    { state: 'running', progress: { stage: 'train_loop' } },
    { allocate_gpu: 12, prepare_env: 53, fetch_models: 18, fetch_dataset: 4, cache_features: 22 },
  );
  assert.equal(runningItems.length, 6);
  assert.equal(runningItems[0].status, 'completed');
  assert.equal(runningItems[5].key, 'train_loop');
  assert.equal(runningItems[5].status, 'in_progress');

  const doneClean = mod.buildTrainStageTimeline({ state: 'completed', progress: { stage: 'finalize' } });
  assert.ok(!doneClean.some((s) => s.key === 'graceful_stopping'));
  assert.ok(doneClean.every((s) => s.status === 'completed'));

  const stoppedEarly = mod.buildTrainStageTimeline({
    state: 'stopped_early',
    progress: { stage: 'finalize' },
    stop_control: { requested_mode: 'save_and_stop' },
  });
  assert.ok(stoppedEarly.some((s) => s.key === 'graceful_stopping'));
});

test('computeLossChartGeometry computes bounded SVG polyline and area path', () => {
  assert.equal(mod.computeLossChartGeometry([]), null);
  const geom = mod.computeLossChartGeometry([
    { step: 10, loss: 0.42 },
    { step: 20, loss: 0.25 },
    { step: 30, loss: 0.14 },
  ]);
  assert.ok(geom);
  assert.equal(geom.points.length, 3);
  assert.equal(geom.minLoss, 0.14);
  assert.equal(geom.maxLoss, 0.42);
  assert.equal(geom.latestLoss, 0.14);
  assert.ok(geom.polyline.includes(','));
  assert.ok(geom.areaPath.startsWith('M '));
});

test('groupCheckpointsForMatrix groups by lora_name and collects sorted prompt indices', () => {
  const groups = mod.groupCheckpointsForMatrix([
    {
      id: 'ck2',
      lora_name: 'my_style',
      filename: 'my_style-000004.safetensors',
      epoch: 4,
      samples: [{ prompt_index: 1 }, { prompt_index: 0 }],
    },
    {
      id: 'ck1',
      lora_name: 'my_style',
      filename: 'my_style-000002.safetensors',
      epoch: 2,
      samples: [{ prompt_index: 0 }],
    },
    {
      id: 'ck3',
      lora_name: 'my_style_repaired',
      filename: 'my_style_repaired.safetensors',
      artifact_origin: 'repair_studio',
      epoch: null,
      samples: [],
    },
  ]);
  assert.equal(groups.length, 2);
  const mainGroup = groups.find((g) => g.loraName === 'my_style');
  assert.ok(mainGroup);
  assert.deepEqual(mainGroup.checkpoints.map((c) => c.id), ['ck1', 'ck2']);
  assert.deepEqual(mainGroup.promptIndices, [0, 1]);
  assert.equal(mod.checkpointOriginLabel('repair_studio'), 'Repair Studio');
  assert.equal(mod.checkpointOriginLabel('native_train'), '原生训练');
  assert.equal(mod.checkpointOriginLabel('headless_train'), '轻炼丹');
});

test('instance-display, job-stage-rows and gpu-status-summary support POOL_TRAINING & training jobs', () => {
  assert.equal(mod.domainBadgeLabel('training'), '炼丹池');
  assert.equal(mod.domainBadgeLabel({ instance_pool: 'training', active_mode: 'native_webui' }), '原生 Fizgig');
  assert.equal(mod.domainBadgeLabel({ instance_pool: 'training', active_mode: 'headless' }), '轻炼丹');
  assert.equal(mod.domainBadgeTone({ instance_pool: 'training' }), 'training');

  assert.equal(mod.jobStageLabel('train_loop'), '执行 LoRA 训练循环');
  assert.equal(mod.jobStageLabel('graceful_stopping'), '写入早停信号并等待存盘');
  assert.equal(mod.jobStageLabel('native_ready'), '原生 Fizgig 已就绪');

  const summary = mod.buildGpuStatusSummary({
    settings: { real_enabled: true, offline_mode: false },
    instances: [
      {
        id: 'inst_tr1',
        provider: 'colab',
        instance_pool: 'training',
        state: 'retained_idle',
        active_mode: 'idle',
        gpu_reported: 'NVIDIA L4',
        account_alias_snapshot: 's妈妈的ultra',
        idle_deadline_at: 2000,
      },
    ],
    jobs: [],
    usage: null,
    workflows: [],
    nowSec: 1500,
  });
  assert.equal(summary.tracks.length, 1);
  assert.equal(summary.tracks[0].domainLabel, '炼丹池');
  assert.equal(summary.tracks[0].primaryAction.kind, 'train');
});

test('Stage 2 frontend components and cross-page linkages are wired cleanly', () => {
  const trainPageSrc = readSrc('pages/TrainStudioPage.tsx');
  assert.match(trainPageSrc, /TrainingStatusStrip/);
  assert.match(trainPageSrc, /TrainRunsPanel/);
  assert.match(trainPageSrc, /FizgigWorkbench/);

  const runsSrc = readSrc('components/TrainRunsPanel.tsx');
  assert.match(runsSrc, /StageTimelineBar/);
  assert.match(runsSrc, /GalleryViewer/);
  assert.match(runsSrc, /TrainLossChart/);
  assert.match(runsSrc, /送入 Repair Studio/);
  assert.match(runsSrc, /清理未入库的中间检查点/);
  assert.match(runsSrc, /第 1 层 · 选择场景配方/);
  assert.match(runsSrc, /第 2 层 · 核心训练配置与算力预估/);
  assert.match(runsSrc, /第 3 层 · 高级参数/);

  const fizgigSrc = readSrc('components/FizgigWorkbench.tsx');
  assert.match(fizgigSrc, /5 秒热切至原生 Fizgig/);
  assert.match(fizgigSrc, /新标签打开原生 Fizgig ↗/);
  assert.match(fizgigSrc, /Sidecar/);

  const instCenterSrc = readSrc('components/InstanceCenter.tsx');
  assert.match(instCenterSrc, /training: '炼丹池'/);
  assert.match(instCenterSrc, /同时顺延炼丹会话硬上限/);

  const jobsSrc = readSrc('pages/JobsPage.tsx');
  assert.match(jobsSrc, /\['lora_train', '轻炼丹'\]/);
  assert.match(jobsSrc, /\['fizgig_native', '原生 Fizgig'\]/);

  const appSrc = readSrc('App.tsx');
  assert.match(appSrc, /actionTarget\.kind === 'train'/);
  assert.match(appSrc, /onTryLoraInCreate=/);
});
