import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';

function read(path) {
  return readFileSync(path, 'utf8');
}

test('model download priority settings UI is wired to SettingsPage, NativeModelPreparation, and gpu-api', () => {
  const api = read('src/lib/gpu-api.ts');
  const settingsPage = read('src/pages/SettingsPage.tsx');
  const priorityCard = read('src/components/ModelDownloadPrioritySettings.tsx');
  const nativePrep = read('src/components/NativeModelPreparation.tsx');

  assert.match(api, /\/api\/gpu\/settings\/model-download-priority/);
  assert.match(api, /MODEL_DOWNLOAD_PRIORITY_EVENT/);
  assert.match(api, /export const getModelDownloadPriority/);
  assert.match(api, /export const saveModelDownloadPriority/);

  assert.match(settingsPage, /ModelDownloadPrioritySettings/);
  assert.match(priorityCard, /云盘优先/);
  assert.match(priorityCard, /外链优先/);
  assert.match(priorityCard, /drive_first/);
  assert.match(priorityCard, /external_first/);
  assert.match(priorityCard, /热修改/);

  assert.match(nativePrep, /getModelDownloadPriority/);
  assert.match(nativePrep, /saveModelDownloadPriority/);
  assert.match(nativePrep, /MODEL_DOWNLOAD_PRIORITY_EVENT/);
  assert.match(nativePrep, /云盘优先/);
  assert.match(nativePrep, /外链优先/);
});
