import assert from 'node:assert/strict';
import { test } from 'node:test';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { join } from 'node:path';
import { build } from 'esbuild';

const webRoot = fileURLToPath(new URL('..', import.meta.url));
const read = (rel) => readFileSync(join(webRoot, rel), 'utf8');

const bundled = await build({
  stdin: {
    contents: `
      export * from './src/lib/history-pagination.ts';
      export { parseHashRoute, formatHashRoute } from './src/lib/route-state.ts';
    `,
    resolveDir: webRoot,
    sourcefile: 'batch3-entry.ts',
    loader: 'ts',
  },
  bundle: true,
  format: 'esm',
  write: false,
  platform: 'node',
  define: { 'import.meta.env': '{}' },
  logLevel: 'silent',
});

const mod = await import(
  'data:text/javascript;base64,' + Buffer.from(bundled.outputFiles[0].text).toString('base64')
);

test('job and instance filter mappers preserve domain-specific states and system filters', () => {
  assert.deepEqual(mod.jobFilterToHistoryParams('all', false), { system: 'exclude' });
  assert.deepEqual(mod.jobFilterToHistoryParams('all', true), { system: 'all' });
  assert.deepEqual(mod.jobFilterToHistoryParams('running', false), { active_only: true, system: 'exclude' });
  assert.deepEqual(mod.jobFilterToHistoryParams('completed', true), { state: 'completed,succeeded', system: 'all' });
  assert.deepEqual(mod.jobFilterToHistoryParams('failed', false), {
    state: 'failed,failed_final,cancelled,cancelled_local,blocked',
    system: 'exclude',
  });
  assert.deepEqual(mod.jobFilterToHistoryParams('queued', true), { state: 'queued', system: 'all' });

  assert.deepEqual(mod.instanceFilterToHistoryParams('all'), {});
  assert.deepEqual(mod.instanceFilterToHistoryParams('retained'), { state: 'retained_idle' });
  assert.equal(
    mod.instanceFilterToHistoryParams('history').state,
    'deleted,unknown,cleanup_pending,quarantined',
  );
  assert.ok(mod.instanceFilterToHistoryParams('active').state.includes('transferring'));
  assert.ok(mod.instanceFilterToHistoryParams('active').state.includes('releasing'));

  // Active instance predicate includes releasing, cleanup_pending, quarantined, unknown, transferring
  for (const state of ['requested', 'allocating', 'preparing', 'ready', 'busy', 'retained_idle', 'transferring', 'releasing', 'quarantined', 'cleanup_pending', 'unknown']) {
    assert.equal(mod.isActiveInstanceSummary({ state, runtime_deleted: false }), true, `${state} should be active`);
  }
  assert.equal(mod.isActiveInstanceSummary({ state: 'ready', runtime_deleted: true }), false);
  assert.equal(mod.isActiveInstanceSummary({ state: 'deleted', runtime_deleted: false }), false);
});

test('cursor page merging and live overview overlay deduplicate by ID and respect active filters', () => {
  const page1 = [
    { id: 'j3', state: 'running', progress: 0.2 },
    { id: 'j2', state: 'completed', progress: 1 },
  ];
  const page2 = [
    { id: 'j2', state: 'completed', progress: 1 },
    { id: 'j1', state: 'failed_final', progress: 0 },
  ];
  const merged = mod.mergeCursorPage(page1, page2, mod.jobSummaryId);
  assert.deepEqual(merged.map((j) => j.id), ['j3', 'j2', 'j1']);

  const live = [
    { id: 'j4', state: 'queued', progress: 0 },
    { id: 'j3', state: 'running', progress: 0.8 },
    { id: 'j5', state: 'completed', progress: 1 },
    { id: 'j6', state: 'running', workflow_key: 'system/native-comfy', system: true },
  ];
  // With filter='all' and showSystemJobs=false: j4 prepended, j3 updated in place, j6 excluded, j5 (terminal) not force-prepended
  const overlaidAll = mod.overlayLiveSummaries(
    merged,
    live,
    mod.jobSummaryId,
    (item) => mod.matchesJobHistoryFilter(item, 'all', false),
    mod.isActiveJobSummary,
  );
  assert.deepEqual(overlaidAll.map((j) => j.id), ['j4', 'j3', 'j2', 'j1']);
  assert.equal(overlaidAll.find((j) => j.id === 'j3').progress, 0.8);

  // With filter='completed': active j4 is not prepended; j3 excluded since still running
  const overlaidDone = mod.overlayLiveSummaries(
    merged,
    live,
    mod.jobSummaryId,
    (item) => mod.matchesJobHistoryFilter(item, 'completed', false),
    mod.isActiveJobSummary,
  );
  assert.deepEqual(overlaidDone.map((j) => j.id), ['j2']);
});

test('mergeActiveWithRecent handles >20 active items overflow without duplicates', () => {
  const activeOverflow = Array.from({ length: 25 }, (_, i) => ({
    id: `active-${i + 1}`,
    state: 'running',
  }));
  const recent20 = [
    ...activeOverflow.slice(0, 15),
    ...Array.from({ length: 5 }, (_, i) => ({ id: `done-${i + 1}`, state: 'completed' })),
  ];
  const merged = mod.mergeActiveWithRecent(activeOverflow, recent20, mod.jobSummaryId);
  assert.equal(merged.length, 30);
  assert.equal(new Set(merged.map((x) => x.id)).size, 30);
  assert.equal(merged.filter((x) => x.state === 'running').length, 25);
});

test('stale guard discards out-of-order race responses after filter switch or invalidation', () => {
  const guard = mod.createStaleGuard();
  const req1 = guard.next();
  assert.equal(guard.isCurrent(req1), true);
  const req2 = guard.next();
  assert.equal(guard.isCurrent(req1), false);
  assert.equal(guard.isCurrent(req2), true);
  guard.invalidate();
  assert.equal(guard.isCurrent(req2), false);
});

test('route-state supports deep links to non-first-page job and instance details', () => {
  const jobRoute = mod.parseHashRoute('#/monitor/tasks?job=job-page-2-abc');
  assert.equal(jobRoute.tab, '监控');
  assert.equal(jobRoute.computeSubTab, 'tasks');
  assert.equal(jobRoute.jobId, 'job-page-2-abc');
  assert.equal(mod.formatHashRoute(jobRoute), '#/monitor/tasks?job=job-page-2-abc');

  const instRoute = mod.parseHashRoute('#/monitor?instance=inst-page-2-xyz');
  assert.equal(instRoute.tab, '监控');
  assert.equal(instRoute.computeSubTab, 'instances');
  assert.equal(instRoute.instanceId, 'inst-page-2-xyz');
  assert.equal(mod.formatHashRoute(instRoute), '#/monitor?instance=inst-page-2-xyz');
});

test('App switches periodic polling to overview endpoints, uses server counts, and independently polls non-terminal detail', () => {
  const app = read('src/App.tsx');
  const overviewHook = read('src/hooks/useMonitorOverview.ts');
  const detailHook = read('src/hooks/useJobDetailPoll.ts');

  // App delegates overview polling and detail polling to dedicated hooks and never uses full-list polling
  assert.match(app, /useMonitorOverview\(/);
  assert.match(app, /useJobDetailPoll\(/);
  assert.doesNotMatch(app, /\bgetGpuJobs\b/);
  assert.doesNotMatch(app, /\blistGpuInstances\b/);
  assert.doesNotMatch(app, /\bgetGpuUsage\b/);

  // Overview polling replaces full-list polling in useMonitorOverview
  assert.match(overviewHook, /getGpuOverview\(/);
  assert.match(overviewHook, /getGpuUsageOverview\(/);
  assert.doesNotMatch(overviewHook, /\bgetGpuJobs\b/);
  assert.doesNotMatch(overviewHook, /\blistGpuInstances\b/);
  assert.doesNotMatch(overviewHook, /\bgetGpuUsage\b/);

  // Server-aggregated counts & flags drive badges, native readiness, and polling cadence
  assert.match(overviewHook, /const activeJobsCount = overview \? overview\.active_jobs_count : 0/);
  assert.match(overviewHook, /const hasAnyActiveJob = overview \? overview\.has_active_jobs : false/);
  assert.match(overviewHook, /const activeInstancesCount = overview \? overview\.active_instances_count : 0/);
  assert.match(overviewHook, /const hasActiveInstances = overview \? overview\.has_active_instances : false/);
  assert.match(overviewHook, /const onlineNativeReady = overview \? overview\.native_ready : false/);

  // >20 active items overflow paginates via active_only history endpoints
  assert.match(overviewHook, /listAllActiveGpuJobs\(/);
  assert.match(overviewHook, /listAllActiveGpuInstances\(/);

  // Direct job detail fetch + independent non-terminal polling that stops on terminal/close
  assert.match(detailHook, /getGpuJob\(targetId, signal\)/);
  assert.match(detailHook, /const detailIsNonTerminal = Boolean\(/);
  assert.match(detailHook, /enabled:\s*detailIsNonTerminal/);
  assert.match(detailHook, /detailSequenceRef/);
  assert.match(overviewHook, /overviewSequenceRef/);
  assert.match(overviewHook, /appliedOverviewSequenceRef/);
});

test('JobsPage, InstanceCenter, ComputePage, and NativeComfyPage enforce pagination, on-demand billing, and Drive sync preservation', () => {
  const jobsPage = read('src/pages/JobsPage.tsx');
  const instanceCenter = read('src/components/InstanceCenter.tsx');
  const historyHook = read('src/hooks/useCursorHistory.ts');
  const computePage = read('src/pages/ComputePage.tsx');
  const nativePage = read('src/pages/NativeComfyPage.tsx');

  // Shared cursor history hook owns cursor reset, stale-response sequence guard, and AbortController cleanup
  assert.match(historyHook, /setHistoryNextCursor\(null\)/);
  assert.match(historyHook, /historySeqRef/);
  assert.match(historyHook, /historyRequestRef\.current\?\.abort\(\)/);

  // JobsPage cursor pagination via useCursorHistory + no detail-only fields
  assert.match(jobsPage, /listGpuHistoryJobs\(/);
  assert.match(jobsPage, /useCursorHistory\(/);
  assert.doesNotMatch(jobsPage, /reverse_result/);
  assert.doesNotMatch(jobsPage, /jobSize\(/);

  // InstanceCenter cursor pagination via useCursorHistory + deep link workbench target
  assert.match(instanceCenter, /listGpuHistoryInstances\(/);
  assert.match(instanceCenter, /useCursorHistory\(/);
  assert.match(instanceCenter, /selectedInstanceId/);
  assert.match(instanceCenter, /加载更多历史实例/);

  // ComputePage only fetches full /api/gpu/usage when billing sub-tab is active
  assert.match(computePage, /if \(activeSubTab !== 'billing'\) return;/);
  assert.match(computePage, /getGpuUsage\(signal\)/);
  assert.match(computePage, /usage:\s*GpuUsageOverview \| null/);

  // NativeComfyPage keeps telemetry-first drive_sync fallback and uses targeted inspector instead of full usage
  assert.match(nativePage, /const driveSync = telemetry\?\.drive_sync \?\? status\?\.drive_sync/);
  assert.match(nativePage, /getInstanceInspector\(/);
  assert.doesNotMatch(nativePage, /usage\?\.active_sessions/);
});

test('loaded history keeps terminal states after overview eviction and late page responses', () => {
  for (const [keyOf, isActive, active, terminal] of [
    [mod.jobSummaryId, mod.isActiveJobSummary, 'running', 'completed'],
    [mod.instanceSummaryId, mod.isActiveInstanceSummary, 'busy', 'deleted'],
  ]) {
    const before = { id: 'old', state: active, updated_at: '2026-12-13T08:00:00.123100+00:00' };
    const after = { ...before, state: terminal, updated_at: '2026-12-13T08:00:00.123900+00:00' };
    const page = [before];
    const updated = mod.refreshHistoryRows(page, [after], keyOf);
    assert.equal(page[0].state, active);
    assert.equal(updated[0].state, terminal);
    const recent = Array.from({ length: 20 }, (_, i) => ({ id: String(i), state: terminal }));
    assert.equal(mod.refreshHistoryRows(updated, recent, keyOf), updated);
    assert.deepEqual(mod.overlayLiveSummaries(updated, recent, keyOf, () => true, isActive), [after]);
    assert.deepEqual(mod.overlayLiveSummaries(updated, [before], keyOf, isActive, isActive), []);
    assert.deepEqual(mod.mergeCursorPage(updated, [before], keyOf), [after]);
    assert.equal(mod.refreshHistoryRows(updated, [before], keyOf), updated);
  }
});

test('global cleanup confirmations cover unloaded history without page-local totals', () => {
  const jobs = read('src/pages/JobsPage.tsx');
  const instances = read('src/components/InstanceCenter.tsx');
  for (const source of [jobs, instances]) {
    assert.match(source, /包含尚未加载的记录/);
    assert.doesNotMatch(source, /将隐藏 \$\{counts\.|将从列表隐藏 \$\{clearableCount\}/);
    assert.doesNotMatch(source, /清[理除].*\(\{(?:counts\.|clearableCount)/);
  }
  assert.match(jobs, /相关反推缩略图会被删除/);
  assert.equal(jobs.match(/\$\{cleanupScope\}/g)?.length, 3);
});
