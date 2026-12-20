import assert from 'node:assert/strict';
import { createRequire } from 'node:module';
import { test } from 'node:test';
import { fileURLToPath } from 'node:url';
import { buildSync } from 'esbuild';
import { JSDOM } from 'jsdom';

const webRoot = fileURLToPath(new URL('..', import.meta.url));
const dom = new JSDOM('<div id="root"></div>', { url: 'https://example.invalid/', pretendToBeVisual: true });
Object.assign(globalThis, {
  window: dom.window,
  document: dom.window.document,
  localStorage: dom.window.localStorage,
  sessionStorage: dom.window.sessionStorage,
  HTMLElement: dom.window.HTMLElement,
  Event: dom.window.Event,
  CustomEvent: dom.window.CustomEvent,
  IS_REACT_ACT_ENVIRONMENT: true,
});

const { createRoot } = await import('react-dom/client');
const { createElement, act } = await import('react');

const compiled = buildSync({
  stdin: {
    contents: `
      export { useSmartPoll } from './src/lib/smart-poll';
      export { InstanceCenter } from './src/components/InstanceCenter';
      export { TasksPanel } from './src/pages/JobsPage';
      export { resetLegacyOverviewFallback } from './src/lib/gpu-api';
    `,
    resolveDir: webRoot,
    sourcefile: 'r2b-baseline-entry.ts',
    loader: 'ts',
  },
  write: false,
  bundle: true,
  platform: 'node',
  jsx: 'automatic',
  outfile: 'r2b-baseline.cjs',
  external: ['react', 'react-dom', 'lucide-react'],
  loader: { '.css': 'empty' },
  define: { 'import.meta.env.VITE_API_BASE_URL': '""' },
});

const requireFromHere = createRequire(import.meta.url);
const iconProxy = new Proxy({}, {
  get: (_target, prop) => {
    if (prop === '__esModule') return true;
    return () => null;
  },
});
const mod = { exports: {} };
new Function('require', 'module', 'exports', compiled.outputFiles[0].text)(
  (spec) => (spec === 'lucide-react' ? iconProxy : requireFromHere(spec)),
  mod,
  mod.exports,
);
const { useSmartPoll, InstanceCenter, TasksPanel, resetLegacyOverviewFallback } = mod.exports;

function createDeferred() {
  let resolve;
  let reject;
  const promise = new Promise((res, rej) => {
    resolve = res;
    reject = rej;
  });
  return { promise, resolve, reject };
}

test('useSmartPoll prevents duplicate timers on rapid active toggling and aborts in-flight work on disable', async (t) => {
  t.mock.timers.enable({ apis: ['setTimeout'] });
  const signals = [];
  let calls = 0;
  let pending = null;

  function Harness({ enabled, active }) {
    useSmartPoll(
      async (signal) => {
        calls += 1;
        signals.push(signal);
        if (pending) await pending.promise;
      },
      { enabled, active, activeMs: 4000, idleMs: 20000 },
    );
    return null;
  }

  const root = createRoot(document.getElementById('root'));
  t.after(async () => {
    await act(async () => root.unmount());
  });

  // Initial mount with active=false runs once and schedules idle timer (20s)
  await act(async () => root.render(createElement(Harness, { enabled: true, active: false })));
  assert.equal(calls, 1);

  // Rapidly toggle active true -> false -> true: prior AbortSignals must abort and only one timer stays live
  pending = createDeferred();
  await act(async () => root.render(createElement(Harness, { enabled: true, active: true })));
  assert.equal(calls, 2);
  const sig2 = signals.at(-1);
  assert.equal(sig2.aborted, false);

  await act(async () => root.render(createElement(Harness, { enabled: true, active: false })));
  assert.equal(sig2.aborted, true);
  assert.equal(calls, 3);
  const sig3 = signals.at(-1);

  pending.resolve();
  pending = null;
  await act(async () => root.render(createElement(Harness, { enabled: true, active: true })));
  assert.equal(sig3.aborted, true);
  assert.equal(calls, 4);

  // Advancing one active interval (4s) fires exactly one poll (no duplicated timers)
  await act(async () => {
    t.mock.timers.tick(4000);
  });
  assert.equal(calls, 5);

  // Disabling aborts current controller and stops all future polling
  const sig5 = signals.at(-1);
  await act(async () => root.render(createElement(Harness, { enabled: false, active: true })));
  assert.equal(sig5.aborted, true);
  await act(async () => {
    t.mock.timers.tick(25000);
  });
  assert.equal(calls, 5);
});

test('InstanceCenter cursor pagination aborts superseded filter requests, discards stale responses, and loads next pages', async (t) => {
  resetLegacyOverviewFallback();
  const originalFetch = globalThis.fetch;
  const requests = [];
  const firstReq = createDeferred();
  const secondReq = createDeferred();

  globalThis.fetch = (url, init) => {
    const u = String(url);
    const entry = { url: u, signal: init?.signal };
    requests.push(entry);
    if (u === '/api/gpu/history/instances?limit=20') {
      return firstReq.promise;
    }
    if (u === '/api/gpu/history/instances?limit=20&state=retained_idle') {
      return secondReq.promise;
    }
    if (u === '/api/gpu/history/instances?limit=20&cursor=c2&state=retained_idle') {
      return Promise.resolve(Response.json({
        data: {
          items: [{
            id: 'inst-page-2',
            instance_id: 'inst-page-2',
            instance_label: '第二页保留实例',
            state: 'retained_idle',
            created_at: '2026-12-20T01:00:00Z',
          }],
          next_cursor: null,
        },
      }));
    }
    return Promise.resolve(Response.json({ data: { items: [], next_cursor: null } }));
  };

  const root = createRoot(document.getElementById('root'));
  t.after(async () => {
    firstReq.resolve(Response.json({ data: { items: [], next_cursor: null } }));
    secondReq.resolve(Response.json({ data: { items: [], next_cursor: null } }));
    await act(async () => root.unmount());
    globalThis.fetch = originalFetch;
  });

  await act(async () => {
    root.render(createElement(InstanceCenter, {
      active: true,
      instances: [],
      recoveryPlans: [],
    }));
  });
  assert.equal(requests.length, 1);
  assert.equal(requests[0].url, '/api/gpu/history/instances?limit=20');

  // Switch filter to 保留 before first request finishes -> first request must abort
  const retainedBtn = [...document.querySelectorAll('button')].find((b) => b.textContent.trim().startsWith('保留'));
  assert.ok(retainedBtn, 'expected 保留 filter button');
  await act(async () => {
    retainedBtn.click();
  });
  assert.equal(requests[0].signal.aborted, true);
  assert.equal(requests.length, 2);
  assert.equal(requests[1].url, '/api/gpu/history/instances?limit=20&state=retained_idle');

  // Resolve the newer request first, then resolve the older stale request -> stale data must NOT appear
  await act(async () => {
    secondReq.resolve(Response.json({
      data: {
        items: [{
          id: 'inst-retained-1',
          instance_id: 'inst-retained-1',
          instance_label: '当前保留实例A',
          state: 'retained_idle',
          created_at: '2026-12-20T03:00:00Z',
        }],
        next_cursor: 'c2',
      },
    }));
    await Promise.resolve();
  });

  await act(async () => {
    firstReq.resolve(Response.json({
      data: {
        items: [{
          id: 'inst-stale-old',
          instance_id: 'inst-stale-old',
          instance_label: '过期旧实例不应显示',
          state: 'deleted',
          created_at: '2026-12-20T04:00:00Z',
        }],
        next_cursor: null,
      },
    }));
    await Promise.resolve();
  });

  assert.ok(document.body.textContent.includes('当前保留实例A'));
  assert.ok(!document.body.textContent.includes('过期旧实例不应显示'));

  // Click load more -> fetches cursor=c2 and appends page 2 without dropping page 1
  const loadMoreBtn = [...document.querySelectorAll('button')].find((b) => b.textContent.includes('加载更多历史实例'));
  assert.ok(loadMoreBtn, 'expected 加载更多历史实例 button');
  await act(async () => {
    loadMoreBtn.click();
  });
  assert.equal(requests.at(-1).url, '/api/gpu/history/instances?limit=20&cursor=c2&state=retained_idle');
  assert.ok(document.body.textContent.includes('当前保留实例A'));
  assert.ok(document.body.textContent.includes('第二页保留实例'));
});

test('TasksPanel cursor pagination aborts superseded filter requests, discards stale responses, and loads next pages', async (t) => {
  resetLegacyOverviewFallback();
  const originalFetch = globalThis.fetch;
  const requests = [];
  const firstReq = createDeferred();
  const secondReq = createDeferred();

  globalThis.fetch = (url, init) => {
    const u = String(url);
    requests.push({ url: u, signal: init?.signal });
    if (u === '/api/gpu/history/jobs?limit=20&system=exclude') {
      return firstReq.promise;
    }
    if (u === '/api/gpu/history/jobs?limit=20&state=completed%2Csucceeded&system=exclude') {
      return secondReq.promise;
    }
    if (u === '/api/gpu/history/jobs?limit=20&cursor=j2&state=completed%2Csucceeded&system=exclude') {
      return Promise.resolve(Response.json({
        data: {
          items: [{
            id: 'job-page-2',
            state: 'completed',
            workflow_key: 'wf/second-page',
            created_at: '2026-12-20T01:00:00Z',
          }],
          next_cursor: null,
        },
      }));
    }
    if (u.startsWith('/api/llm/generations')) {
      return Promise.resolve(Response.json({ items: [], total: 0, terminal_ids: [] }));
    }
    return Promise.resolve(Response.json({ data: { items: [], next_cursor: null } }));
  };

  const root = createRoot(document.getElementById('root'));
  t.after(async () => {
    firstReq.resolve(Response.json({ data: { items: [], next_cursor: null } }));
    secondReq.resolve(Response.json({ data: { items: [], next_cursor: null } }));
    await act(async () => root.unmount());
    globalThis.fetch = originalFetch;
  });

  await act(async () => {
    root.render(createElement(TasksPanel, {
      embedded: true,
      active: true,
      jobs: [],
      error: '',
      refreshing: false,
      onRefresh() {},
      onCancel() {},
      onDetail() {},
    }));
  });

  const jobReqs = () => requests.filter((r) => r.url.startsWith('/api/gpu/history/jobs'));
  assert.equal(jobReqs().length, 1);
  assert.equal(jobReqs()[0].url, '/api/gpu/history/jobs?limit=20&system=exclude');

  // Switch filter to 已完成 while initial request is still pending -> initial request must abort
  const completedBtn = [...document.querySelectorAll('button')].find((b) => b.textContent.trim().startsWith('已完成'));
  assert.ok(completedBtn, 'expected 已完成 filter button');
  await act(async () => {
    completedBtn.click();
  });
  assert.equal(jobReqs()[0].signal.aborted, true);
  assert.equal(jobReqs().length, 2);
  assert.equal(jobReqs()[1].url, '/api/gpu/history/jobs?limit=20&state=completed%2Csucceeded&system=exclude');

  // Resolve newer filter response first, then stale response -> stale job must NOT appear
  await act(async () => {
    secondReq.resolve(Response.json({
      data: {
        items: [{
          id: 'job-done-1',
          state: 'completed',
          workflow_key: 'wf/completed-first',
          created_at: '2026-12-20T03:00:00Z',
        }],
        next_cursor: 'j2',
      },
    }));
    await Promise.resolve();
  });

  await act(async () => {
    firstReq.resolve(Response.json({
      data: {
        items: [{
          id: 'job-stale-0',
          state: 'failed',
          workflow_key: 'wf/stale-should-not-render',
          created_at: '2026-12-20T04:00:00Z',
        }],
        next_cursor: null,
      },
    }));
    await Promise.resolve();
  });

  assert.ok(document.body.textContent.includes('wf/completed-first'));
  assert.ok(!document.body.textContent.includes('wf/stale-should-not-render'));

  // Load next cursor page
  const loadMoreBtn = [...document.querySelectorAll('button')].find((b) => b.textContent.includes('加载更多任务'));
  assert.ok(loadMoreBtn, 'expected 加载更多任务 button');
  await act(async () => {
    loadMoreBtn.click();
  });
  assert.equal(jobReqs().at(-1).url, '/api/gpu/history/jobs?limit=20&cursor=j2&state=completed%2Csucceeded&system=exclude');
  assert.ok(document.body.textContent.includes('wf/completed-first'));
  assert.ok(document.body.textContent.includes('wf/second-page'));
});
