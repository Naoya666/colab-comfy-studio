import test from 'node:test';
import assert from 'node:assert/strict';
import { fileURLToPath } from 'node:url';
import { build } from 'esbuild';

const bundled = await build({
  stdin: {
    contents: `
      export {
        groupJobsByBatch,
        partitionJobEntries,
        groupGalleryAssets,
        jobDateBucket,
        isDiagnosticAsset,
      } from './src/lib/history-grouping.ts';
      export { parseHashRoute, formatHashRoute } from './src/lib/route-state.ts';
      export { isSystemJob } from './src/lib/project-label.ts';
    `,
    resolveDir: fileURLToPath(new URL('..', import.meta.url)),
    sourcefile: 'ux-optimizations-entry.ts',
    loader: 'ts',
  },
  bundle: true,
  format: 'esm',
  write: false,
  platform: 'node',
  logLevel: 'silent',
});

const {
  groupJobsByBatch,
  partitionJobEntries,
  groupGalleryAssets,
  jobDateBucket,
  isDiagnosticAsset,
  parseHashRoute,
  formatHashRoute,
  isSystemJob,
} = await import('data:text/javascript;base64,' + Buffer.from(bundled.outputFiles[0].text).toString('base64'));

test('groupJobsByBatch stacks multi-job batches and leaves single jobs flat', () => {
  const jobs = [
    { id: 'j1', project_id: 'p1', batch_id: 'b1', state: 'completed', workflow_key: 'flux', provider: 'colab', created_at: '2026-11-21T10:00:00Z' },
    { id: 'j2', project_id: 'p1', batch_id: 'b1', state: 'failed', workflow_key: 'flux', provider: 'colab', created_at: '2026-11-21T09:59:00Z' },
    { id: 'j3', project_id: 'p1', batch_id: 'single-batch', state: 'completed', workflow_key: 'flux', provider: 'mock', created_at: '2026-11-21T09:00:00Z' },
    { id: 'j4', project_id: 'p1', state: 'running', workflow_key: 'i2v', provider: 'colab', created_at: '2026-11-21T10:05:00Z' },
  ];
  const entries = groupJobsByBatch(jobs);
  assert.equal(entries.length, 3);
  assert.equal(entries[0].kind, 'batch');
  assert.equal(entries[0].jobs.length, 2);
  assert.equal(entries[0].doneCount, 1);
  assert.equal(entries[0].failedCount, 1);
  assert.equal(entries[0].allTerminal, true);
  assert.equal(entries[1].kind, 'single');
  assert.equal(entries[1].job.id, 'j3');
  assert.equal(entries[2].kind, 'single');
  assert.equal(entries[2].allTerminal, false);
});

test('partitionJobEntries pins active items and buckets history by date', () => {
  const now = new Date(2026, 10, 21, 15, 0, 0).getTime();
  const todayIso = new Date(2026, 10, 21, 12, 0, 0).toISOString();
  const yesterdayIso = new Date(2026, 10, 20, 12, 0, 0).toISOString();
  const olderIso = new Date(2026, 10, 10, 12, 0, 0).toISOString();

  assert.equal(jobDateBucket(todayIso, now), 'today');
  assert.equal(jobDateBucket(yesterdayIso, now), 'yesterday');
  assert.equal(jobDateBucket(olderIso, now), 'older');

  const entries = groupJobsByBatch([
    { id: 'run', project_id: 'p1', state: 'running', created_at: olderIso },
    { id: 't1', project_id: 'p1', state: 'completed', created_at: todayIso },
    { id: 'y1', project_id: 'p1', state: 'failed', created_at: yesterdayIso },
    { id: 'o1', project_id: 'p1', state: 'cancelled', created_at: olderIso },
  ]);
  const { active, buckets } = partitionJobEntries(entries, now);
  assert.equal(active.length, 1);
  assert.equal(active[0].job.id, 'run');
  assert.deepEqual(buckets.map((b) => b.key), ['today', 'yesterday', 'older']);

  const running = entries.find((entry) => entry.job.id === 'run');
  const limited = partitionJobEntries([...entries.filter((entry) => entry !== running), running], now, 1);
  assert.deepEqual(limited.active.map((entry) => entry.job.id), ['run']);
  assert.deepEqual(limited.buckets.flatMap((bucket) => bucket.entries.map((entry) => entry.job.id)), ['t1']);
});

test('groupGalleryAssets stacks same-batch assets and prefers favorited cover', () => {
  const assets = [
    { id: 'a1', project_id: 'p1', mime: 'image/png', batch_id: 'b1', favorite: false },
    { id: 'a2', project_id: 'p1', mime: 'image/png', batch_id: 'b1', favorite: true },
    { id: 'a3', project_id: 'p1', mime: 'application/json', filename: 'diag.json' },
  ];
  assert.equal(isDiagnosticAsset(assets[2]), true);
  assert.equal(isDiagnosticAsset(assets[0]), false);

  const stacks = groupGalleryAssets(assets);
  assert.equal(stacks.length, 2);
  assert.equal(stacks[0].items.length, 2);
  assert.equal(stacks[0].cover.id, 'a2');
  assert.equal(stacks[1].items.length, 1);
});

test('hash route parse and format preserve tab, sub-tab, settings section, and selection state', () => {
  const routes = [
    { tab: '创作', assetsSubTab: 'workflows', computeSubTab: 'instances', settingsSection: 'accounts', jobId: '', assetId: '', galleryPage: 1 },
    { tab: '原生 ComfyUI', assetsSubTab: 'workflows', computeSubTab: 'instances', settingsSection: 'accounts', jobId: '', assetId: '', galleryPage: 1 },
    { tab: '资产', assetsSubTab: 'workflows', computeSubTab: 'instances', settingsSection: 'accounts', jobId: '', assetId: '', galleryPage: 1 },
    { tab: '资产', assetsSubTab: 'models', computeSubTab: 'instances', settingsSection: 'accounts', jobId: '', assetId: '', galleryPage: 1 },
    { tab: '作品', assetsSubTab: 'workflows', computeSubTab: 'instances', settingsSection: 'accounts', jobId: '', assetId: 'asset-9', galleryPage: 1 },
    { tab: '作品', assetsSubTab: 'workflows', computeSubTab: 'instances', settingsSection: 'accounts', jobId: '', assetId: '', galleryPage: 3 },
    { tab: '作品', assetsSubTab: 'workflows', computeSubTab: 'instances', settingsSection: 'accounts', jobId: '', assetId: 'asset-9', galleryPage: 4 },
    { tab: '监控', assetsSubTab: 'workflows', computeSubTab: 'instances', settingsSection: 'accounts', jobId: '', assetId: '', galleryPage: 1 },
    { tab: '监控', assetsSubTab: 'workflows', computeSubTab: 'tasks', settingsSection: 'accounts', jobId: '', assetId: '', galleryPage: 1 },
    { tab: '监控', assetsSubTab: 'workflows', computeSubTab: 'tasks', settingsSection: 'accounts', jobId: 'job-42', assetId: '', galleryPage: 1 },
    { tab: '监控', assetsSubTab: 'workflows', computeSubTab: 'billing', settingsSection: 'accounts', jobId: '', assetId: '', galleryPage: 1 },
    { tab: '监控', assetsSubTab: 'workflows', computeSubTab: 'guard', settingsSection: 'accounts', jobId: '', assetId: '', galleryPage: 1 },
    { tab: '设置', assetsSubTab: 'workflows', computeSubTab: 'instances', settingsSection: 'accounts', jobId: '', assetId: '', galleryPage: 1 },
    { tab: '设置', assetsSubTab: 'workflows', computeSubTab: 'instances', settingsSection: 'compute', jobId: '', assetId: '', galleryPage: 1 },
    { tab: '设置', assetsSubTab: 'workflows', computeSubTab: 'instances', settingsSection: 'integrations', jobId: '', assetId: '', galleryPage: 1 },
    { tab: '设置', assetsSubTab: 'workflows', computeSubTab: 'instances', settingsSection: 'storage', jobId: '', assetId: '', galleryPage: 1 },
    { tab: '设置', assetsSubTab: 'workflows', computeSubTab: 'instances', settingsSection: 'general', jobId: '', assetId: '', galleryPage: 1 },
  ];
  for (const state of routes) {
    const hash = formatHashRoute(state);
    assert.deepEqual(parseHashRoute(hash), state);
  }
  assert.equal(parseHashRoute('#/gallery?page=1').galleryPage, 1);
  assert.equal(parseHashRoute('#/gallery?page=0').galleryPage, 1);
  assert.equal(parseHashRoute('#/gallery?page=abc').galleryPage, 1);
  assert.equal(parseHashRoute('#/gallery?page=5').galleryPage, 5);
  assert.equal(
    formatHashRoute({ tab: '作品', assetsSubTab: 'workflows', computeSubTab: 'instances', settingsSection: 'accounts', jobId: '', assetId: '', galleryPage: 1 }),
    '#/gallery',
  );
  assert.equal(
    formatHashRoute({ tab: '作品', assetsSubTab: 'workflows', computeSubTab: 'instances', settingsSection: 'accounts', jobId: '', assetId: '', galleryPage: 3 }),
    '#/gallery?page=3',
  );
  assert.equal(parseHashRoute('').tab, '创作');
  assert.equal(formatHashRoute({ tab: '创作', assetsSubTab: 'workflows', computeSubTab: 'instances', settingsSection: 'accounts', jobId: '', assetId: '' }), '#/create');
  assert.equal(formatHashRoute({ tab: '原生 ComfyUI', assetsSubTab: 'workflows', computeSubTab: 'instances', settingsSection: 'accounts', jobId: '', assetId: '' }), '#/native');
  assert.equal(formatHashRoute({ tab: '资产', assetsSubTab: 'workflows', computeSubTab: 'instances', settingsSection: 'accounts', jobId: '', assetId: '' }), '#/assets/workflows');
  assert.equal(formatHashRoute({ tab: '资产', assetsSubTab: 'models', computeSubTab: 'instances', settingsSection: 'accounts', jobId: '', assetId: '' }), '#/assets/models');
  // Legacy & shorthand route aliases redirect cleanly
  assert.equal(parseHashRoute('#/models').tab, '资产');
  assert.equal(parseHashRoute('#/models').assetsSubTab, 'models');
  assert.equal(parseHashRoute('#/workflows').tab, '资产');
  assert.equal(parseHashRoute('#/workflows').assetsSubTab, 'workflows');
  assert.equal(parseHashRoute('#/assets').assetsSubTab, 'workflows');
  assert.equal(parseHashRoute('#/assets/models').assetsSubTab, 'models');
  assert.equal(parseHashRoute('#/prompts').tab, '创作');
  assert.equal(parseHashRoute('#/reverse').tab, '创作');
  assert.equal(parseHashRoute('#/jobs').tab, '监控');
  assert.equal(parseHashRoute('#/jobs').computeSubTab, 'tasks');
  assert.equal(parseHashRoute('#/jobs?job=job-7').jobId, 'job-7');
  assert.equal(parseHashRoute('#/tasks').tab, '监控');
  assert.equal(parseHashRoute('#/tasks').computeSubTab, 'tasks');
  assert.equal(parseHashRoute('#/tasks?job=job-8').jobId, 'job-8');

  assert.equal(parseHashRoute('#/compute').tab, '监控');
  assert.equal(parseHashRoute('#/compute/instances').computeSubTab, 'instances');
  assert.equal(parseHashRoute('#/compute?sub=billing').computeSubTab, 'billing');
  assert.equal(parseHashRoute('#/compute/unknown').computeSubTab, 'instances');
  assert.equal(parseHashRoute('#/monitor/tasks?job=job-9').jobId, 'job-9');
  assert.equal(parseHashRoute('#/monitor?job=job-10').computeSubTab, 'tasks');
  assert.equal(parseHashRoute('#/monitor?job=job-10').jobId, 'job-10');
  assert.equal(
    formatHashRoute({ tab: '监控', assetsSubTab: 'workflows', computeSubTab: 'instances', settingsSection: 'accounts', jobId: '', assetId: '' }),
    '#/monitor',
  );
  assert.equal(
    formatHashRoute({ tab: '监控', assetsSubTab: 'workflows', computeSubTab: 'tasks', settingsSection: 'accounts', jobId: '', assetId: '' }),
    '#/monitor/tasks',
  );
  assert.equal(
    formatHashRoute({ tab: '监控', assetsSubTab: 'workflows', computeSubTab: 'tasks', settingsSection: 'accounts', jobId: 'job-42', assetId: '' }),
    '#/monitor/tasks?job=job-42',
  );
  assert.equal(
    formatHashRoute({ tab: '监控', assetsSubTab: 'workflows', computeSubTab: 'billing', settingsSection: 'accounts', jobId: '', assetId: '' }),
    '#/monitor/billing',
  );
  assert.equal(
    formatHashRoute({ tab: '监控', assetsSubTab: 'workflows', computeSubTab: 'guard', settingsSection: 'accounts', jobId: '', assetId: '' }),
    '#/monitor/guard',
  );
  assert.equal(parseHashRoute('#/settings/accounts').settingsSection, 'accounts');
  assert.equal(parseHashRoute('#/settings?section=storage').settingsSection, 'storage');
  assert.equal(parseHashRoute('#/settings/unknown').settingsSection, 'accounts');
  assert.equal(
    formatHashRoute({ tab: '设置', assetsSubTab: 'workflows', computeSubTab: 'instances', settingsSection: 'accounts', jobId: '', assetId: '' }),
    '#/settings',
  );
  assert.equal(
    formatHashRoute({ tab: '设置', assetsSubTab: 'workflows', computeSubTab: 'instances', settingsSection: 'integrations', jobId: '', assetId: '' }),
    '#/settings/integrations',
  );
});

test('system job helper detects system jobs accurately', () => {
  assert.equal(isSystemJob({ system: true }), true);
  assert.equal(isSystemJob({ workflow_key: 'system/native-comfy' }), true);
  assert.equal(isSystemJob({ workflow_key: 'flux-dev', system: false }), false);
});
