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
      export * from './src/lib/train-api.ts';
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

  const workbenchSrc = readSrc('components/DatasetWorkbench.tsx');
  assert.match(workbenchSrc, /上传 ZIP 压缩包/);
  assert.match(workbenchSrc, /导出标准 ZIP/);
  assert.match(workbenchSrc, /断点续传/);
  assert.match(workbenchSrc, /取消导入/);
});

test('sha256FallbackHex matches NIST vectors and extractFilenameFromContentDisposition parses UTF-8 headers', () => {
  const enc = new TextEncoder();
  assert.equal(
    mod.sha256FallbackHex(enc.encode('')),
    'e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855',
  );
  assert.equal(
    mod.sha256FallbackHex(enc.encode('abc')),
    'ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad',
  );
  assert.equal(
    mod.sha256FallbackHex(enc.encode('abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq')),
    '248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1',
  );

  assert.equal(
    mod.extractFilenameFromContentDisposition("attachment; filename=\"anima-20261210.zip\"", 'fallback.zip'),
    'anima-20261210.zip',
  );
  assert.equal(
    mod.extractFilenameFromContentDisposition(
      "attachment; filename=\"fallback.zip\"; filename*=UTF-8''%E7%94%BB%E9%A3%8E-2026.zip",
      'fallback.zip',
    ),
    '画风-2026.zip',
  );
});

test('uploadZipWithResume retries failed chunk and skips already received chunks on resume', async () => {
  const origFetch = globalThis.fetch;
  const origWindow = globalThis.window;
  globalThis.window = {
    setTimeout: globalThis.setTimeout,
    clearTimeout: globalThis.clearTimeout,
  };

  const calls = [];
  let chunk1Failures = 1;
  const received = {};

  globalThis.fetch = async (url, init = {}) => {
    const u = String(url);
    const method = init.method || 'GET';
    calls.push(`${method} ${u.split('?')[0]}`);

    if (method === 'POST' && u.endsWith('/import/zip/init')) {
      const body = JSON.parse(init.body);
      return new Response(
        JSON.stringify({
          data: {
            id: 'tdimp_mock1',
            owner_id: 'u1',
            dataset_id: 'tds_1',
            state: 'uploading_chunks',
            version: 1,
            source_kind: 'zip_chunked',
            filename: body.filename,
            total_bytes: body.total_bytes,
            chunk_size_bytes: body.chunk_size_bytes,
            expected_chunk_count: Math.ceil(body.total_bytes / body.chunk_size_bytes),
            received_chunks: {},
            received_bytes: 0,
            total_entries: 0,
            processed_count: 0,
            imported_count: 0,
            deduped_count: 0,
            skipped_count: 0,
            error_count: 0,
            created_at: '',
            updated_at: '',
          },
        }),
        { status: 200, headers: { 'Content-Type': 'application/json' } },
      );
    }

    if (method === 'PUT' && u.includes('/chunks/')) {
      const idx = Number(u.split('/chunks/')[1].split('?')[0]);
      if (idx === 1 && chunk1Failures > 0) {
        chunk1Failures -= 1;
        return new Response(
          JSON.stringify({ error: { code: 'BAD_GATEWAY', message: 'transient 502' } }),
          { status: 502, headers: { 'Content-Type': 'application/json' } },
        );
      }
      const parsed = new URL('http://localhost' + u);
      received[String(idx)] = {
        offset: Number(parsed.searchParams.get('offset')),
        size: Number(parsed.searchParams.get('size')),
        sha256: parsed.searchParams.get('chunk_sha256'),
      };
      const receivedBytes = Object.values(received).reduce((acc, c) => acc + c.size, 0);
      return new Response(
        JSON.stringify({
          data: {
            id: 'tdimp_mock1',
            owner_id: 'u1',
            dataset_id: 'tds_1',
            state: 'uploading_chunks',
            version: 2,
            source_kind: 'zip_chunked',
            filename: 'pack.zip',
            total_bytes: 10,
            chunk_size_bytes: 4,
            expected_chunk_count: 3,
            received_chunks: { ...received },
            received_bytes: receivedBytes,
            total_entries: 0,
            processed_count: 0,
            imported_count: 0,
            deduped_count: 0,
            skipped_count: 0,
            error_count: 0,
            created_at: '',
            updated_at: '',
          },
        }),
        { status: 200, headers: { 'Content-Type': 'application/json' } },
      );
    }

    if (method === 'GET' && u.endsWith('/imports/tdimp_mock1')) {
      return new Response(
        JSON.stringify({
          data: {
            id: 'tdimp_mock1',
            owner_id: 'u1',
            dataset_id: 'tds_1',
            state: 'uploading_chunks',
            version: 2,
            source_kind: 'zip_chunked',
            filename: 'pack.zip',
            total_bytes: 10,
            chunk_size_bytes: 4,
            expected_chunk_count: 3,
            received_chunks: {
              '0': { offset: 0, size: 4, sha256: 'a'.repeat(64) },
            },
            received_bytes: 4,
            total_entries: 0,
            processed_count: 0,
            imported_count: 0,
            deduped_count: 0,
            skipped_count: 0,
            error_count: 0,
            created_at: '',
            updated_at: '',
          },
        }),
        { status: 200, headers: { 'Content-Type': 'application/json' } },
      );
    }

    if (method === 'POST' && u.endsWith('/complete')) {
      return new Response(
        JSON.stringify({
          data: {
            id: 'tdimp_mock1',
            state: 'queued',
            expected_chunk_count: 3,
            received_chunks: { ...received },
            received_bytes: 10,
          },
        }),
        { status: 200, headers: { 'Content-Type': 'application/json' } },
      );
    }

    throw new Error(`Unexpected fetch: ${method} ${u}`);
  };

  try {
    const file = new Blob([new Uint8Array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9])]);
    const finalRes = await mod.uploadZipWithResume({
      datasetId: 'tds_1',
      file,
      filename: 'pack.zip',
      chunkSizeBytes: 4,
      maxRetriesPerChunk: 3,
    });
    assert.equal(finalRes.state, 'queued');
    // chunk 1 should have been attempted twice (1 failure + 1 retry)
    assert.equal(calls.filter((c) => c.endsWith('/chunks/1')).length, 2);

    // Resume flow: server already has chunk 0 -> should NOT re-upload chunk 0
    calls.length = 0;
    for (const k of Object.keys(received)) delete received[k];
    received['0'] = { offset: 0, size: 4, sha256: 'a'.repeat(64) };
    const resumed = await mod.uploadZipWithResume({
      datasetId: 'tds_1',
      file,
      filename: 'pack.zip',
      chunkSizeBytes: 4,
      existingImport: { id: 'tdimp_mock1', state: 'uploading_chunks', chunk_size_bytes: 4, expected_chunk_count: 3 },
    });
    assert.equal(resumed.state, 'queued');
    assert.equal(calls.filter((c) => c.endsWith('/chunks/0')).length, 0);
    assert.equal(calls.filter((c) => c.endsWith('/chunks/1')).length, 1);
    assert.equal(calls.filter((c) => c.endsWith('/chunks/2')).length, 1);
  } finally {
    globalThis.fetch = origFetch;
    if (origWindow === undefined) delete globalThis.window;
    else globalThis.window = origWindow;
  }
});

test('Stage 1.3 wires DatasetCaptionModal, live progress/conflict panel, and JobsPage caption filter', () => {
  const workbenchSrc = readSrc('components/DatasetWorkbench.tsx');
  assert.match(workbenchSrc, /Colab 批量打标/);
  assert.match(workbenchSrc, /DatasetCaptionModal/);
  assert.match(workbenchSrc, /处理人工冲突/);
  assert.match(workbenchSrc, /续跑未完成项/);
  assert.match(workbenchSrc, /VERSION_CONFLICT/);
  assert.match(workbenchSrc, /采用新标/);
  assert.match(workbenchSrc, /保留人工版/);

  const modalSrc = readSrc('components/DatasetCaptionModal.tsx');
  assert.match(modalSrc, /wd14-swinv2-v3/);
  assert.match(modalSrc, /qwen3-vl-8b-instruct-q4/);
  assert.match(modalSrc, /anima-dual/);
  assert.match(modalSrc, /借用空闲原生 ComfyUI 实例/);
  assert.match(modalSrc, /previewDatasetCaption/);
  assert.match(modalSrc, /submitDatasetCaptionJob/);

  const jobsSrc = readSrc('pages/JobsPage.tsx');
  assert.match(jobsSrc, /\['caption', '打标'\]/);
  assert.match(jobsSrc, /dataset_caption/);
});

test('Stage 1.3 train-api batch caption client sends Idempotency-Key and expected_version cleanly', async () => {
  const origFetch = globalThis.fetch;
  const origWindow = globalThis.window;
  globalThis.window = {
    localStorage: { getItem: () => null },
    setTimeout: globalThis.setTimeout.bind(globalThis),
    clearTimeout: globalThis.clearTimeout.bind(globalThis),
  };
  const calls = [];

  globalThis.fetch = async (url, init = {}) => {
    const headersObj = {};
    if (init.headers) {
      for (const [k, v] of new Headers(init.headers).entries()) {
        headersObj[k.toLowerCase()] = v;
      }
    }
    calls.push({ url: String(url), method: init.method || 'GET', headers: headersObj, body: init.body });
    return new Response(JSON.stringify({ data: { id: 'tcap_1', state: 'queued' } }), {
      status: 200,
      headers: { 'Content-Type': 'application/json' },
    });
  };

  try {
    await mod.previewDatasetCaption('tds_1', { engine: 'wd14-swinv2-v3' });
    await mod.submitDatasetCaptionJob(
      'tds_1',
      { engine: 'anima-dual', target_mode: 'create_new' },
      'idem-key-123',
    );
    await mod.resolveCaptionConflicts('tcap_1', [
      { item_id: 'tdi_1', decision: 'accept_new', expected_version: 3 },
    ]);
    await mod.cancelCaptionJob('job_1');

    assert.equal(calls.length, 4);
    assert.ok(calls[0].url.endsWith('/api/gpu/train/datasets/tds_1/caption/preview'));
    assert.ok(calls[1].url.endsWith('/api/gpu/train/datasets/tds_1/caption/jobs'));
    assert.equal(calls[1].headers['idempotency-key'], 'idem-key-123');
    assert.ok(calls[2].url.endsWith('/api/gpu/train/caption/runs/tcap_1/resolve-conflicts'));
    assert.match(String(calls[2].body), /"expected_version":3/);
    assert.ok(calls[3].url.endsWith('/api/gpu/train/caption/jobs/job_1/cancel'));
  } finally {
    globalThis.fetch = origFetch;
    if (origWindow === undefined) delete globalThis.window;
    else globalThis.window = origWindow;
  }
});
