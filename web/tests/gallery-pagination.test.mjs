import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { dirname, join } from 'node:path';
import { build } from 'esbuild';

const here = dirname(fileURLToPath(import.meta.url));
const webRoot = join(here, '..');

async function loadModules() {
  const result = await build({
    stdin: {
      contents: `
        export * from './src/lib/gallery-pagination.ts';
        export { getNativeOutputs } from './src/lib/gpu-api.ts';
      `,
      resolveDir: webRoot,
      loader: 'ts',
    },
    bundle: true,
    format: 'esm',
    platform: 'neutral',
    write: false,
  });
  const code = result.outputFiles[0].text;
  return import(`data:text/javascript;base64,${Buffer.from(code).toString('base64')}`);
}

const mod = await loadModules();

test('buildPaginationTokens generates compact page tokens with ellipsis', () => {
  assert.deepEqual(mod.buildPaginationTokens(1, 1), [1]);
  assert.deepEqual(mod.buildPaginationTokens(3, 7), [1, 2, 3, 4, 5, 6, 7]);
  assert.deepEqual(mod.buildPaginationTokens(1, 20), [1, 2, 3, 4, 5, 'ellipsis-right', 20]);
  assert.deepEqual(mod.buildPaginationTokens(4, 20), [1, 2, 3, 4, 5, 'ellipsis-right', 20]);
  assert.deepEqual(mod.buildPaginationTokens(10, 20), [1, 'ellipsis-left', 9, 10, 11, 'ellipsis-right', 20]);
  assert.deepEqual(mod.buildPaginationTokens(17, 20), [1, 'ellipsis-left', 16, 17, 18, 19, 20]);
  assert.deepEqual(mod.buildPaginationTokens(20, 20), [1, 'ellipsis-left', 16, 17, 18, 19, 20]);
});

test('computeTotalPages and clampGalleryPage handle edge values cleanly', () => {
  assert.equal(mod.computeTotalPages(0, 48), 1);
  assert.equal(mod.computeTotalPages(48, 48), 1);
  assert.equal(mod.computeTotalPages(49, 48), 2);
  assert.equal(mod.clampGalleryPage(0, 100, 48), 1);
  assert.equal(mod.clampGalleryPage(99, 100, 48), 3);
  assert.equal(mod.clampGalleryPage(2.9, 100, 48), 2);
  assert.deepEqual([...mod.GALLERY_PAGE_SIZE_OPTIONS], [24, 48, 96]);
});

test('gallery date range helpers mirror ComputePage presets and labels', () => {
  const today = '2026-12-09';
  assert.deepEqual(mod.galleryDatePresetRange(today, 'all'), { start: '', end: '' });
  assert.deepEqual(mod.galleryDatePresetRange(today, 'today'), { start: '2026-12-09', end: '2026-12-09' });
  assert.deepEqual(mod.galleryDatePresetRange(today, '7d'), { start: '2026-12-03', end: '2026-12-09' });
  assert.deepEqual(mod.galleryDatePresetRange(today, '30d'), { start: '2026-11-10', end: '2026-12-09' });
  assert.deepEqual(mod.galleryDatePresetRange(today, 'month'), { start: '2026-12-01', end: '2026-12-09' });

  assert.equal(mod.matchGalleryDatePreset(today, '', ''), 'all');
  assert.equal(mod.matchGalleryDatePreset(today, '2026-12-03', '2026-12-09'), '7d');
  assert.equal(mod.matchGalleryDatePreset(today, '2026-12-02', '2026-12-05'), null);

  assert.equal(mod.formatGalleryDateRangeLabel(today, '', ''), '全部日期');
  assert.equal(mod.formatGalleryDateRangeLabel(today, '2026-12-09', '2026-12-09'), '今天 · 12-09');
  assert.equal(mod.formatGalleryDateRangeLabel(today, '2026-12-03', '2026-12-09'), '近 7 天 · 12-03 ~ 12-09');
  assert.equal(mod.formatGalleryDateRangeLabel(today, '2026-12-02', '2026-12-05'), '2026-12-02 ~ 2026-12-05');
  assert.equal(mod.formatGalleryDateRangeLabel(today, '2026-12-02', ''), '2026-12-02 起');
  assert.equal(mod.formatGalleryDateRangeLabel(today, '', '2026-12-05'), '截至 2026-12-05');
});

test('getNativeOutputs encodes start_date and end_date query parameters', async () => {
  const calls = [];
  const origFetch = globalThis.fetch;
  const origWindow = globalThis.window;
  const origLocalStorage = globalThis.localStorage;
  const storage = new Map();
  globalThis.localStorage = {
    getItem: (k) => (storage.has(k) ? storage.get(k) : null),
    setItem: (k, v) => { storage.set(k, String(v)); },
    removeItem: (k) => { storage.delete(k); },
  };
  globalThis.window = {
    setTimeout: globalThis.setTimeout.bind(globalThis),
    clearTimeout: globalThis.clearTimeout.bind(globalThis),
    dispatchEvent: () => true,
    localStorage: globalThis.localStorage,
  };
  globalThis.fetch = async (url) => {
    calls.push(String(url));
    return {
      ok: true,
      status: 200,
      headers: new Headers({ 'content-type': 'application/json' }),
      text: async () => JSON.stringify({ data: { connected: true, items: [], total: 0, total_all: 0, subfolders: [], has_more: false } }),
    };
  };
  try {
    await mod.getNativeOutputs({ limit: 24, offset: 48, startDate: '2026-12-01', endDate: '2026-12-09' });
    assert.equal(calls.length, 1);
    const parsed = new URL(calls[0], 'http://localhost');
    assert.equal(parsed.pathname, '/api/gpu/native/outputs');
    assert.equal(parsed.searchParams.get('limit'), '24');
    assert.equal(parsed.searchParams.get('offset'), '48');
    assert.equal(parsed.searchParams.get('start_date'), '2026-12-01');
    assert.equal(parsed.searchParams.get('end_date'), '2026-12-09');
  } finally {
    globalThis.fetch = origFetch;
    globalThis.window = origWindow;
    globalThis.localStorage = origLocalStorage;
  }
});

test('NativeGalleryPanel, useGalleryState, GalleryViewer, and App wire pagination, date filter, and auto-turn', () => {
  const panel = readFileSync(join(webRoot, 'src/components/NativeGalleryPanel.tsx'), 'utf8');
  const hook = readFileSync(join(webRoot, 'src/hooks/useGalleryState.ts'), 'utf8');
  const viewer = readFileSync(join(webRoot, 'src/components/GalleryViewer.tsx'), 'utf8');
  const app = readFileSync(join(webRoot, 'src/App.tsx'), 'utf8');

  // Top compact pager + bottom full pagination bar + page size selector + jump form
  assert.match(panel, /galleryTopPagerBar/);
  assert.match(panel, /galleryPaginationBar/);
  assert.match(panel, /aria-label="每页显示数量"/);
  assert.match(panel, /aria-label="跳转到指定页码"/);
  assert.match(panel, /全选本页/);
  assert.match(panel, /本页未收藏/);

  // Date range picker (desktop popover + mobile collapsible block + active pill)
  assert.match(panel, /aria-label="按日期范围筛选作品"/);
  assert.match(panel, /galleryMobileDateBlock/);
  assert.match(panel, /起始日期不能晚于终止日期/);

  // SWR background sync preserves current page instead of resetting to offset 0
  assert.match(panel, /load\(\{\s*page:\s*targetPage,\s*silent:\s*true\s*\}\)/);

  // Cross-page viewer auto-turn wiring
  assert.match(hook, /onRequestPageTurn\?\.\(nativePageMeta\.page \+ 1, 'first'\)/);
  assert.match(hook, /onRequestPageTurn\?\.\(nativePageMeta\.page - 1, 'last'\)/);
  assert.match(viewer, /disabled=\{navBusy \|\| navIndex <= 0\}/);
  assert.match(viewer, /disabled=\{navBusy \|\| navIndex >= navCount - 1\}/);
  assert.match(app, /galleryPage:\s*tab === '作品' \? galleryPage : 1/);
  assert.match(app, /pendingViewerTurn=\{pendingNativePageTurn\}/);
});
