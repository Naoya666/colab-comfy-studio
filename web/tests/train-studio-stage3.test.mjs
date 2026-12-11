import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import path from 'node:path';
import test from 'node:test';
import { fileURLToPath } from 'node:url';

import {
  defaultGpuForArch,
  inferTrainArchFromModel,
  minVramForArch,
  normalizeTrainArch,
  resolveArchCapabilities,
} from '../src/lib/train-studio-helpers.ts';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const WEB_ROOT = path.resolve(__dirname, '..');

test('Phase 3 arch normalization & VRAM/GPU helpers', () => {
  assert.equal(normalizeTrainArch('anima'), 'anima');
  assert.equal(normalizeTrainArch('Krea-2'), 'krea2');
  assert.equal(normalizeTrainArch('moss_image'), 'moss');
  assert.equal(normalizeTrainArch('MOSS-Image'), 'moss');
  assert.equal(normalizeTrainArch('sdxl'), null);

  assert.equal(minVramForArch('anima'), 15);
  assert.equal(minVramForArch('krea2'), 24);
  assert.equal(minVramForArch('moss'), 24);

  assert.equal(defaultGpuForArch('anima', 'T4'), 'T4');
  assert.equal(defaultGpuForArch('krea2', 'T4'), 'L4');
  assert.equal(defaultGpuForArch('moss', 'T4'), 'L4');
  assert.equal(defaultGpuForArch('krea2', 'A100'), 'A100');

  assert.equal(
    inferTrainArchFromModel({ architecture: 'krea2', filename: 'portrait.safetensors' }),
    'krea2',
  );
  assert.equal(
    inferTrainArchFromModel({ architecture: 'unknown', filename: 'my_moss_image_char.safetensors' }),
    'moss',
  );
  assert.equal(
    inferTrainArchFromModel({ architecture: 'unknown', filename: 'style_v1.safetensors', tags: ['Anima'] }),
    'anima',
  );
  assert.equal(
    inferTrainArchFromModel({ architecture: 'unknown', filename: 'generic.safetensors' }),
    null,
  );
});

test('resolveArchCapabilities supports both selected_capabilities and nested arch×gpu maps', () => {
  const nested = {
    capabilities: {
      krea2: {
        L4: { gpu_accelerator: 'L4', effective_auto_precision: 'int8', block_swap_max: 28 },
        A100: { gpu_accelerator: 'A100', effective_auto_precision: 'bf16', block_swap_max: 28 },
      },
    },
  };
  assert.equal(resolveArchCapabilities(nested, 'krea2', 'L4')?.effective_auto_precision, 'int8');
  assert.equal(resolveArchCapabilities(nested, 'krea2', 'A100')?.effective_auto_precision, 'bf16');

  const withSelected = {
    ...nested,
    selected_capabilities: {
      moss: { gpu_accelerator: 'L4', effective_auto_precision: 'int8', default_moss_lownoise_schedule: '11:7:40:8:3' },
    },
  };
  assert.equal(resolveArchCapabilities(withSelected, 'moss', 'L4')?.default_moss_lownoise_schedule, '11:7:40:8:3');
});

test('Phase 3 frontend wiring: Krea-2/MOSS controls, 1-click presets, and ModelLibrary -> Repair Studio shortcut', () => {
  const trainRunsSrc = readFileSync(path.join(WEB_ROOT, 'src/components/TrainRunsPanel.tsx'), 'utf8');
  assert.match(trainRunsSrc, /use_speed_lora_preview/);
  assert.match(trainRunsSrc, /moss_lownoise_schedule/);
  assert.match(trainRunsSrc, /bindTrainBaseModelPreset/);
  assert.match(trainRunsSrc, /minVramForArch\(detail\.arch\)/);
  assert.match(trainRunsSrc, /arch:\s*detail\.arch/);

  const fizgigSrc = readFileSync(path.join(WEB_ROOT, 'src/components/FizgigWorkbench.tsx'), 'utf8');
  assert.match(fizgigSrc, /bindTrainBaseModelPreset/);
  assert.match(fizgigSrc, /include_optional_roles/);
  assert.match(fizgigSrc, /normalizeTrainArch\(pendingRepairLora\.arch\)/);

  const drawerSrc = readFileSync(path.join(WEB_ROOT, 'src/components/ModelDetailDrawer.tsx'), 'utf8');
  assert.match(drawerSrc, /onSendLoraToRepairStudio/);
  assert.match(drawerSrc, /送入 Repair Studio/);

  const librarySrc = readFileSync(path.join(WEB_ROOT, 'src/pages/ModelLibraryPage.tsx'), 'utf8');
  assert.match(librarySrc, /onSendLoraToRepairStudio/);

  const appSrc = readFileSync(path.join(WEB_ROOT, 'src/App.tsx'), 'utf8');
  assert.match(appSrc, /pendingRepairLora/);
  assert.match(appSrc, /externalRepairLora=\{pendingRepairLora\}/);
  assert.match(appSrc, /onSendLoraToRepairStudio/);
});

test('TrainRunsPanel and FizgigWorkbench use listReadyLibraryModels instead of libData.models', () => {
  const trainRunsSrc = readFileSync(path.join(WEB_ROOT, 'src/components/TrainRunsPanel.tsx'), 'utf8');
  const fizgigSrc = readFileSync(path.join(WEB_ROOT, 'src/components/FizgigWorkbench.tsx'), 'utf8');
  assert.match(trainRunsSrc, /listReadyLibraryModels/);
  assert.match(fizgigSrc, /listReadyLibraryModels/);
  assert.doesNotMatch(trainRunsSrc, /libData\.models/);
  assert.doesNotMatch(fizgigSrc, /libData\.models/);
});
