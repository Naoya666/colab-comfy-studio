import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { join } from 'node:path';

const webRoot = fileURLToPath(new URL('..', import.meta.url));
const read = (rel) => readFileSync(join(webRoot, rel), 'utf8');

test('ComputePage uses compact KPI strip, 4 lazy-mounted sub-tabs (with tasks), and puts telemetry above InstanceCenter', () => {
  const compute = read('src/pages/ComputePage.tsx');
  const app = read('src/App.tsx');
  const gpuCss = read('src/gpu.module.css');

  assert.match(compute, /aria-label="监控核心摘要"/);
  assert.match(compute, /ariaLabel="监控分类"/);
  assert.match(compute, /visitedTabs/);

  for (const subTab of ['instances', 'tasks', 'billing', 'guard']) {
    assert.match(compute, new RegExp(`value:\\s*'${subTab}'`));
    assert.match(compute, new RegExp(`activeSubTab === '${subTab}'`));
  }

  const telemetryIdx = compute.indexOf('<RuntimeTelemetryCard');
  const instanceIdx = compute.indexOf('<InstanceCenter');
  assert.ok(telemetryIdx > 0 && instanceIdx > telemetryIdx, 'RuntimeTelemetryCard must render above InstanceCenter');

  assert.match(app, /subTab=\{computeSubTab\}/);
  assert.match(app, /onSubTabChange=\{setComputeSubTab\}/);
  assert.match(app, /setComputeSubTab\([^)]*'guard'/);
  assert.match(app, /setComputeSubTab\('instances'\)/);
  assert.match(app, /setComputeSubTab\('tasks'\)/);
  assert.match(app, /tasksSlot=/);

  assert.match(gpuCss, /\.computeKpiStrip\s*\{[\s\S]*repeat\(3,\s*minmax\(0,\s*1fr\)\)/);
  assert.match(gpuCss, /\.computeSubBar\s*\{/);
});

test('RuntimeTelemetryCard hides when idle and InstanceCenter merges counts into filter pills with default all', () => {
  const telemetry = read('src/components/RuntimeTelemetryCard.tsx');
  const instanceCenter = read('src/components/InstanceCenter.tsx');

  assert.match(telemetry, /if \(!telemetry && !isNativeStarting\)\s*\{\s*return null;\s*\}/);
  assert.doesNotMatch(telemetry, /styles\.envBanner/);

  assert.match(instanceCenter, /useState<Filter>\('all'\)/);
  assert.doesNotMatch(instanceCenter, /styles\.summaryRow/);
  assert.match(instanceCenter, /styles\.filterCount/);
  assert.match(instanceCenter, /compactHeader = false/);
});

test('Tasks view uses full-width layout with on-demand slide-over detail drawer and clickable cards', () => {
  const app = read('src/App.tsx');
  const jobsPage = read('src/pages/JobsPage.tsx');
  const inspector = read('src/components/JobDetailInspector.tsx');
  const gpuCss = read('src/gpu.module.css');

  // tasksSlot renders TasksPanel directly without permanent 2-column detailWorkspace empty inspector
  assert.match(app, /tasksSlot=\{\(\s*<TasksPanel/);
  assert.match(app, /styles\.drawerBackdrop[\s\S]*styles\.jobDetailDrawer[\s\S]*<JobDetailInspector[\s\S]*inDrawer/);
  assert.match(inspector, /inDrawer = false/);
  assert.match(inspector, /styles\.drawerHeader/);
  assert.match(inspector, /styles\.drawerBody/);

  // Task cards are clickable with compact detail trigger and unified desktop toolbar row
  assert.match(jobsPage, /handleJobCardClick/);
  assert.match(jobsPage, /styles\.jobDetailTrigger/);
  assert.match(jobsPage, /styles\.tasksToolbarRow/);
  assert.match(gpuCss, /\.jobDetailDrawer\s*\{/);
  assert.match(gpuCss, /\.tasksToolbarRow\s*\{/);
});
