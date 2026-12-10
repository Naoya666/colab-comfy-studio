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
      export * from './src/lib/train-prefs.ts';
    `,
    resolveDir: webRoot,
    sourcefile: 'train-stage1-entry.ts',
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

test('route-state parses and formats #/train/datasets, #/train/runs, and #/train/fizgig', () => {
  const dsRoute = mod.parseHashRoute('#/train/datasets?dataset=tds_abc123');
  assert.equal(dsRoute.tab, '炼丹');
  assert.equal(dsRoute.trainSubTab, 'datasets');
  assert.equal(dsRoute.trainDatasetId, 'tds_abc123');
  assert.equal(mod.formatHashRoute(dsRoute), '#/train/datasets?dataset=tds_abc123');

  const runsRoute = mod.parseHashRoute('#/train/runs');
  assert.equal(runsRoute.tab, '炼丹');
  assert.equal(runsRoute.trainSubTab, 'runs');
  assert.equal(mod.formatHashRoute(runsRoute), '#/train/runs');

  const fizRoute = mod.parseHashRoute('#/train/fizgig');
  assert.equal(fizRoute.tab, '炼丹');
  assert.equal(fizRoute.trainSubTab, 'fizgig');
  assert.equal(mod.formatHashRoute(fizRoute), '#/train/fizgig');

  const defaultTrain = mod.parseHashRoute('#/train');
  assert.equal(defaultTrain.tab, '炼丹');
  assert.equal(defaultTrain.trainSubTab, 'datasets');
  assert.equal(mod.formatHashRoute(defaultTrain), '#/train/datasets');
});

test('showTrainTab preference defaults to false and toggles cleanly', () => {
  const store = new Map();
  const events = [];
  globalThis.window = {
    localStorage: {
      getItem: (k) => (store.has(k) ? store.get(k) : null),
      setItem: (k, v) => store.set(k, String(v)),
    },
    dispatchEvent: (ev) => events.push(ev),
  };
  globalThis.CustomEvent = class CustomEvent {
    constructor(type, init) {
      this.type = type;
      this.detail = init?.detail;
    }
  };

  assert.equal(mod.loadShowTrainTab(), false);
  mod.saveShowTrainTab(true);
  assert.equal(mod.loadShowTrainTab(), true);
  assert.equal(events.length, 1);
  assert.equal(events[0].detail.enabled, true);
  mod.saveShowTrainTab(false);
  assert.equal(mod.loadShowTrainTab(), false);
  delete globalThis.window;
});

test('App, SettingsPage, and NativeGalleryPanel wire hidden-by-default Train tab & gallery import', () => {
  const appSrc = readSrc('App.tsx');
  assert.match(appSrc, /const TrainStudioPage = lazy\(/);
  assert.match(appSrc, /loadShowTrainTab/);
  assert.match(appSrc, /\{tab === '炼丹' &&/);
  assert.match(appSrc, /showTrainTab=\{showTrainTab\}/);

  const settingsSrc = readSrc('pages/SettingsPage.tsx');
  assert.match(settingsSrc, /显示炼丹工作台（进阶功能）/);
  assert.match(settingsSrc, /saveShowTrainTab/);

  const gallerySrc = readSrc('components/NativeGalleryPanel.tsx');
  assert.match(gallerySrc, /GalleryImportDatasetModal/);
  assert.match(gallerySrc, /showTrainTab &&/);
  assert.match(gallerySrc, /加入数据集/);
});
