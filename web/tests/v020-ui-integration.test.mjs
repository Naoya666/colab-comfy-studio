import assert from 'node:assert/strict';
import { test } from 'node:test';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';

const root = join(process.cwd(), 'src');
const read = (name) => readFileSync(join(root, name), 'utf8');

test('App polls account/instance resources and avoids legacy shutdown flags', () => {
  const source = read('App.tsx');
  assert.match(source, /listGpuInstances|getGpuInstances|apiFetch/);
  assert.match(source, /\/api\/gpu\/accounts/);
  assert.doesNotMatch(source, /shutdown_after_job/);
  assert.doesNotMatch(source, /idle_grace_minutes/);
});

test('Streamlined 6-tab navigation exposes NativeCreatePage, NativeComfyPage, NativeWorkflowManagerPage, ModelLibraryPage, and merged Monitor tab', () => {
  const source = read('App.tsx');
  assert.match(source, /'创作',\s*'原生 ComfyUI',\s*'资产',\s*'作品',\s*'监控',\s*'设置'/);
  assert.match(source, /<NativeCreatePage\b/);
  assert.match(source, /<NativeComfyPage\b/);
  assert.match(source, /<NativeWorkflowManagerPage\b/);
  assert.match(source, /<ModelLibraryPage\b/);
});

test('settings uses account directory and compute uses instance center', () => {
  const settings = read('pages/SettingsPage.tsx');
  const compute = read('pages/ComputePage.tsx');
  assert.match(settings, /AccountDirectory/);
  assert.match(compute, /InstanceCenter/);
  assert.doesNotMatch(compute, /GoogleOAuthSetup/);
});

test('App wires retention success back into the instance state without duplicates', () => {
  const source = read('App.tsx');
  assert.match(source, /const updatedInstance = await apiFetch<GpuInstance>\(/);
  assert.match(source, /method: 'PATCH'/);
  assert.match(source, /\/retention/);
  assert.match(source, /setInstances\(\(current\) =>/);
  assert.match(source, /findIndex\(\(item\) => item\.instance_id === updatedInstance\.instance_id\)/);
});

test('jobs render machine history and only expose retention action through callback', () => {
  const source = read('pages/JobsPage.tsx');
  assert.match(source, /instance_id/);
  assert.match(source, /account_alias_snapshot/);
  assert.match(source, /onRetain\?:/);
  assert.match(source, /onInstance\?:/);
  assert.match(source, /key=\{jobKey\}/);
});
