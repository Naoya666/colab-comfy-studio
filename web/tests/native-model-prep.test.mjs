import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { build } from 'esbuild';

const webRoot = fileURLToPath(new URL('..', import.meta.url));
const readSrc = (rel) => readFileSync(join(webRoot, rel), 'utf8');

const bundled = await build({
  stdin: {
    contents: `
      export {
        formatModelCategoryBadge,
        splitModelName,
        sortPreparedModels,
        summarizePreparation,
        countExplicitDeclarations,
        formatMiB,
        formatKiB,
        formatDuration,
        applyPrefsToWorkflows,
        sortDriveWorkflows,
        filterDriveWorkflows,
        summarizeWorkflowCounts,
        isBackupOrTestWorkflow,
        matchCategoryByName,
        formatRelativePreparedAt,
      } from './src/lib/native-model-prep.ts';
    `,
    resolveDir: webRoot,
    sourcefile: 'native-model-prep-entry.ts',
    loader: 'ts',
  },
  bundle: true,
  format: 'esm',
  write: false,
  platform: 'node',
  logLevel: 'silent',
});

const {
  formatModelCategoryBadge,
  splitModelName,
  sortPreparedModels,
  summarizePreparation,
  countExplicitDeclarations,
  formatMiB,
  formatKiB,
  formatDuration,
  applyPrefsToWorkflows,
  sortDriveWorkflows,
  filterDriveWorkflows,
  summarizeWorkflowCounts,
  isBackupOrTestWorkflow,
  matchCategoryByName,
  formatRelativePreparedAt,
} = await import('data:text/javascript;base64,' + Buffer.from(bundled.outputFiles[0].text).toString('base64'));

test('formatModelCategoryBadge maps ComfyUI directories to short uppercase badges', () => {
  assert.deepEqual(formatModelCategoryBadge('diffusion_models'), {
    short: 'UNET',
    raw: 'diffusion_models',
    tone: 'core',
  });
  assert.deepEqual(formatModelCategoryBadge('text_encoders'), {
    short: 'CLIP',
    raw: 'text_encoders',
    tone: 'core',
  });
  assert.deepEqual(formatModelCategoryBadge('vae'), {
    short: 'VAE',
    raw: 'vae',
    tone: 'core',
  });
  assert.deepEqual(formatModelCategoryBadge('loras'), {
    short: 'LoRA',
    raw: 'loras',
    tone: 'lora',
  });
  assert.deepEqual(formatModelCategoryBadge('checkpoints'), {
    short: 'CKPT',
    raw: 'checkpoints',
    tone: 'core',
  });
  assert.deepEqual(formatModelCategoryBadge('controlnet'), {
    short: 'CN',
    raw: 'controlnet',
    tone: 'aux',
  });
  assert.deepEqual(formatModelCategoryBadge('upscale_models'), {
    short: 'UPSCALE',
    raw: 'upscale_models',
    tone: 'aux',
  });
  assert.deepEqual(formatModelCategoryBadge('SEEDVR2'), {
    short: 'SEEDVR2',
    raw: 'SEEDVR2',
    tone: 'aux',
  });
  assert.deepEqual(formatModelCategoryBadge('custom_depth_models'), {
    short: 'CUSTOM_D',
    raw: 'custom_depth_models',
    tone: 'aux',
  });
});

test('splitModelName separates nested folder path from filename', () => {
  assert.deepEqual(splitModelName('qwen_image_vae.safetensors'), {
    dir: '',
    file: 'qwen_image_vae.safetensors',
  });
  assert.deepEqual(splitModelName('styles/krea/aurora.safetensors'), {
    dir: 'styles/krea/',
    file: 'aurora.safetensors',
  });
});

test('sortPreparedModels stably prioritizes failed > downloading > pending > ready', () => {
  const models = [
    { category: 'vae', name: 'a.safetensors', state: 'ready' },
    { category: 'loras', name: 'b.safetensors', state: 'pending' },
    { category: 'loras', name: 'c.safetensors', state: 'downloading' },
    { category: 'diffusion_models', name: 'd.safetensors', state: 'failed' },
    { category: 'loras', name: 'e.safetensors', state: 'ready' },
  ];
  const sorted = sortPreparedModels(models);
  assert.deepEqual(
    sorted.map((m) => `${m.state}:${m.name}`),
    [
      'failed:d.safetensors',
      'downloading:c.safetensors',
      'pending:b.safetensors',
      'ready:a.safetensors',
      'ready:e.safetensors',
    ],
  );
});

test('summarizePreparation aggregates counts, sources, bytes, duration, and headlines', () => {
  const readySummary = summarizePreparation({
    state: 'ready',
    models: [
      { category: 'diffusion_models', name: 'unet.safetensors', state: 'ready', source: 'local', seconds: 0 },
      { category: 'loras', name: 'style.safetensors', state: 'ready', source: 'local', seconds: 0 },
    ],
  });
  assert.equal(readySummary.total, 2);
  assert.equal(readySummary.ready, 2);
  assert.equal(readySummary.sources.local, 2);
  assert.equal(readySummary.percent, 100);
  assert.equal(readySummary.elapsedSeconds, 0);
  assert.equal(readySummary.headline, '2 / 2 个模型已就绪');

  const downloadingSummary = summarizePreparation({
    state: 'preparing',
    models: [
      { category: 'vae', name: 'vae.safetensors', state: 'ready', source: 'local', bytes: 100, total: 100, seconds: 0 },
      { category: 'loras', name: 'l1.safetensors', state: 'downloading', source: 'drive', bytes: 50, total: 100, seconds: 1.5 },
      { category: 'loras', name: 'l2.safetensors', state: 'pending' },
    ],
  });
  assert.equal(downloadingSummary.ready, 1);
  assert.equal(downloadingSummary.downloading, 1);
  assert.equal(downloadingSummary.pending, 1);
  assert.equal(downloadingSummary.bytes, 150);
  assert.equal(downloadingSummary.totalBytes, 200);
  assert.equal(downloadingSummary.percent, 75);
  assert.equal(downloadingSummary.elapsedSeconds, 1.5);
  assert.equal(downloadingSummary.headline, '正在准备模型（1 / 3）');

  const failedSummary = summarizePreparation({
    state: 'failed',
    models: [
      { category: 'vae', name: 'vae.safetensors', state: 'ready', source: 'local' },
      { category: 'loras', name: 'missing.safetensors', state: 'failed', error: 'Not found' },
    ],
  });
  assert.equal(failedSummary.failed, 1);
  assert.equal(failedSummary.headline, '1 / 2 就绪，1 个失败');

  const emptySummary = summarizePreparation({ state: 'ready', models: [] });
  assert.equal(emptySummary.headline, '此工作流未识别出模型文件，可补充显式依赖。');
});

test('countExplicitDeclarations validates JSON arrays and ignores blank text', () => {
  assert.equal(countExplicitDeclarations('   '), 0);
  assert.equal(countExplicitDeclarations('[{"category":"loras","name":"a.safetensors"}]'), 1);
  assert.equal(countExplicitDeclarations('{"not":"an array"}'), null);
  assert.equal(countExplicitDeclarations('[broken'), null);
});

test('formatting helpers render compact sizes and durations', () => {
  assert.equal(formatKiB(512), '512 B');
  assert.equal(formatKiB(32 * 1024), '32.0 KiB');
  assert.equal(formatMiB(150 * 1024 * 1024), '150.0 MiB');
  assert.equal(formatMiB(2 * 1024 * 1024 * 1024), '2.00 GiB');
  assert.equal(formatDuration(0), '0s');
  assert.equal(formatDuration(4.2), '4.2s');
  assert.equal(formatDuration(75), '1m 15s');
});

test('NativeModelPreparation uses custom progress bars, filterable workflow list, and manage dialog', () => {
  const tsx = readSrc('src/components/NativeModelPreparation.tsx');
  const css = readSrc('src/components/NativeModelPreparation.module.css');
  const wsTsx = readSrc('src/components/NativeWorkspaceManager.tsx');

  assert.equal(tsx.includes('<progress'), false);
  assert.match(tsx, /role="progressbar"/);
  assert.match(tsx, /formatModelCategoryBadge/);
  assert.match(tsx, /sortPreparedModels/);
  assert.match(tsx, /NativeWorkflowManageDialog/);
  assert.match(tsx, /role="listbox"/);
  assert.match(wsTsx, /NativeWorkflowManageDialog/);
  assert.match(css, /\.modelList\s*\{[^}]*max-height:\s*\d+px;[^}]*overflow-y:\s*auto;/s);
  assert.match(css, /\.wfList\s*\{[^}]*max-height:\s*\d+px;[^}]*overflow-y:\s*auto;/s);
  // Only stamp last_prepared_at once polling confirms status.state === 'ready', not on job acceptance.
  assert.match(tsx, /if\s*\(status\.state\s*===\s*'ready'\)\s*\{[\s\S]*last_prepared_at:/);
  assert.doesNotMatch(tsx, /async function prepare\(\)[\s\S]*?last_prepared_at:\s*nowEpoch[\s\S]*?async function saveToDrive/);
  assert.match(tsx, /Drive 失败，已尝试外部来源/);
});

test('sortDriveWorkflows defaults to favorites first, then last_prepared_at desc, then modified_at desc', () => {
  const items = [
    { source: 'comfy', path: 'd-never-newest.json', size: 100, modified_at: 400, favorite: false, last_prepared_at: null },
    { source: 'comfy', path: 'c-prepped-old.json', size: 100, modified_at: 100, favorite: false, last_prepared_at: 200 },
    { source: 'comfy', path: 'b-fav-never.json', size: 100, modified_at: 50, favorite: true, last_prepared_at: null },
    { source: 'comfy', path: 'a-fav-prepped.json', size: 100, modified_at: 10, favorite: true, last_prepared_at: 150 },
    { source: 'comfy', path: 'e-prepped-new.json', size: 100, modified_at: 20, favorite: false, last_prepared_at: 300 },
  ];

  assert.deepEqual(
    sortDriveWorkflows(items, 'recent_prep').map((x) => x.path),
    [
      'a-fav-prepped.json',
      'b-fav-never.json',
      'e-prepped-new.json',
      'c-prepped-old.json',
      'd-never-newest.json',
    ],
  );
  assert.deepEqual(
    sortDriveWorkflows(items, 'modified').map((x) => x.path),
    [
      'd-never-newest.json',
      'c-prepped-old.json',
      'b-fav-never.json',
      'e-prepped-new.json',
      'a-fav-prepped.json',
    ],
  );
  assert.deepEqual(
    sortDriveWorkflows(items, 'name').map((x) => x.path),
    [
      'a-fav-prepped.json',
      'b-fav-never.json',
      'c-prepped-old.json',
      'd-never-newest.json',
      'e-prepped-new.json',
    ],
  );
});

test('filterDriveWorkflows and summarizeWorkflowCounts respect hidden, category, favorites, and search', () => {
  const items = [
    { source: 'comfy', path: 'Anima-Base.json', size: 100, modified_at: 10, category: 'Anima', favorite: true, hidden: false },
    { source: 'comfy', path: 'Anima-原始备份.json', size: 100, modified_at: 9, category: 'Anima', favorite: false, hidden: true },
    { source: 'comfy', path: 'Krea2-Turbo.json', size: 100, modified_at: 8, category: 'Krea2', favorite: false, hidden: false },
    { source: 'warmup', path: 'misc.json', size: 100, modified_at: 7, category: null, favorite: false, hidden: false },
  ];

  const counts = summarizeWorkflowCounts(items, ['Anima', 'Krea2']);
  assert.equal(counts.totalAll, 4);
  assert.equal(counts.totalVisible, 3);
  assert.equal(counts.hiddenCount, 1);
  assert.equal(counts.favoriteCount, 1);
  assert.equal(counts.uncategorizedCount, 1);
  assert.equal(counts.byCategory.Anima, 1);
  assert.equal(counts.byCategory.Krea2, 1);

  assert.deepEqual(
    filterDriveWorkflows(items, { category: 'Anima', showHidden: false }).map((x) => x.path),
    ['Anima-Base.json'],
  );
  assert.deepEqual(
    filterDriveWorkflows(items, { category: 'Anima', showHidden: true }).map((x) => x.path),
    ['Anima-Base.json', 'Anima-原始备份.json'],
  );
  assert.deepEqual(
    filterDriveWorkflows(items, { hiddenOnly: true }).map((x) => x.path),
    ['Anima-原始备份.json'],
  );
  assert.deepEqual(
    filterDriveWorkflows(items, { category: '__favorites__' }).map((x) => x.path),
    ['Anima-Base.json'],
  );
  assert.deepEqual(
    filterDriveWorkflows(items, { category: '__uncategorized__' }).map((x) => x.path),
    ['misc.json'],
  );
  assert.deepEqual(
    filterDriveWorkflows(items, { query: 'krea2' }).map((x) => x.path),
    ['Krea2-Turbo.json'],
  );
});

test('isBackupOrTestWorkflow and matchCategoryByName handle real-world workflow names', () => {
  assert.equal(isBackupOrTestWorkflow('Anima-Base-手绘草稿2风格-原始备份.json'), true);
  assert.equal(isBackupOrTestWorkflow('l4-acceptance-20261117.json'), true);
  assert.equal(isBackupOrTestWorkflow('Krea2-Turbo-电影感厚涂-二阶段高清.json'), false);

  const cats = ['Anima', 'Anima×Illustrious', 'Krea2'];
  assert.equal(matchCategoryByName('Anima × Illustrious - 日式清新风2.json', cats), 'Anima×Illustrious');
  assert.equal(matchCategoryByName('Anima-MiaoMiaoHarem 1.2.json', cats), 'Anima');
  assert.equal(matchCategoryByName('Krea2-RedCraft-极光旧梦.json', cats), 'Krea2');
  assert.equal(matchCategoryByName('KonyaKarasue-BA-vPred.json', cats), null);
});

test('applyPrefsToWorkflows and formatRelativePreparedAt behave accurately', () => {
  const base = [
    { source: 'comfy', path: 'a.json', size: 10, modified_at: 100 },
    { source: 'comfy', path: 'b.json', size: 10, modified_at: 90 },
  ];
  const merged = applyPrefsToWorkflows(base, {
    categories: ['Anima'],
    items: {
      'comfy:a.json': { category: 'Anima', hidden: true, favorite: true, last_prepared_at: 1700000000 },
      'comfy:b.json': { category: 'DeletedCat', hidden: false, favorite: false, last_prepared_at: null },
    },
  });
  assert.equal(merged[0].category, 'Anima');
  assert.equal(merged[0].hidden, true);
  assert.equal(merged[0].favorite, true);
  assert.equal(merged[0].last_prepared_at, 1700000000);
  assert.equal(merged[1].category, null);

  const nowMs = 1_795_934_400_000;
  assert.equal(formatRelativePreparedAt(null, nowMs), '未预热');
  assert.equal(formatRelativePreparedAt(nowMs / 1000 - 20, nowMs), '刚刚预热');
  assert.equal(formatRelativePreparedAt(nowMs / 1000 - 15 * 60, nowMs), '15 分钟前');
  assert.equal(formatRelativePreparedAt(nowMs / 1000 - 3 * 3600, nowMs), '3 小时前');
  assert.equal(formatRelativePreparedAt(nowMs / 1000 - 2 * 86400, nowMs), '2 天前');
});
