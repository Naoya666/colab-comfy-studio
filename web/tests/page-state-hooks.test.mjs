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
      export { useMonitorOverview } from './src/hooks/useMonitorOverview';
      export { useJobDetailPoll } from './src/hooks/useJobDetailPoll';
      export { useCursorHistory } from './src/hooks/useCursorHistory';
      export { InstanceCenter } from './src/components/InstanceCenter';
      export { TasksPanel } from './src/pages/JobsPage';
      export { logout, resetLegacyOverviewFallback, getLegacyOverviewFallbackState } from './src/lib/gpu-api';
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
const {
  useSmartPoll,
  useMonitorOverview,
  useJobDetailPoll,
  useCursorHistory,
  InstanceCenter,
  TasksPanel,
  logout,
  resetLegacyOverviewFallback,
  getLegacyOverviewFallbackState,
} = mod.exports;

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

test('useMonitorOverview supports legacy 404 fallback, >20 active overflow, session-switch isolation, and fast tab switches without duplicate polling', async (t) => {
  t.mock.timers.enable({ apis: ['setTimeout'] });
  resetLegacyOverviewFallback();
  const originalFetch = globalThis.fetch;
  const requests = [];
  let latest;

  // Session A: slow manual overview + usage + resources responses that resolve AFTER Session B logs in
  const staleManualOverviewA = createDeferred();
  const staleManualUsageA = createDeferred();
  const staleManualAccountsA = createDeferred();
  let mode = 'sessionA_initial';

  globalThis.fetch = (url, init) => {
    const u = String(url);
    requests.push({ url: u, signal: init?.signal });
    if (mode === 'sessionA_stale_manual') {
      if (u === '/api/gpu/overview') return staleManualOverviewA.promise;
      if (u === '/api/gpu/overview/usage') return staleManualUsageA.promise;
      if (u === '/api/gpu/accounts') return staleManualAccountsA.promise;
      if (u === '/api/gpu/recovery/status') return Promise.resolve(Response.json({ data: { active_plans: [] } }));
    }
    if (mode === 'sessionA_initial') {
      if (u === '/api/gpu/overview') {
        return Promise.resolve(Response.json({
          data: {
            active_jobs_total: 2,
            active_jobs_count: 2,
            has_active_jobs: true,
            active_instances_count: 1,
            has_active_instances: true,
            native_ready: true,
            recent_jobs: [{ id: 'a-job-1', state: 'running', workflow_key: 'wf/a1' }],
            recent_instances: [{ id: 'a-inst-1', instance_id: 'a-inst-1', state: 'ready', instance_pool: 'native' }],
            recent_limit: 20,
            updated_at: '2026-12-20T01:00:00Z',
          },
        }));
      }
      if (u === '/api/gpu/history/jobs?limit=100&active_only=true') {
        return Promise.resolve(Response.json({
          data: {
            items: [
              { id: 'a-job-1', state: 'running', workflow_key: 'wf/a1' },
              { id: 'a-job-overflow-2', state: 'queued', workflow_key: 'wf/a2' },
            ],
            next_cursor: null,
          },
        }));
      }
      if (u === '/api/gpu/overview/usage') {
        return Promise.resolve(Response.json({ data: { today_actual_cu: 9.5, active_runtimes: 1, accounts: [] } }));
      }
      if (u === '/api/gpu/accounts') {
        return Promise.resolve(Response.json({ data: [{ account_id: 'acct-a', alias: 'Account A' }] }));
      }
      if (u === '/api/gpu/recovery/status') {
        return Promise.resolve(Response.json({ data: { active_plans: [{ plan_id: 'plan-a', state: 'scheduled' }] } }));
      }
    }
    if (mode === 'sessionB_legacy') {
      if (u === '/api/gpu/overview') return Promise.resolve(Response.json({ error: { message: 'Not Found' } }, { status: 404 }));
      if (u === '/api/gpu/overview/usage') return Promise.resolve(Response.json({ error: { message: 'Not Found' } }, { status: 404 }));
      if (u === '/api/gpu/jobs') {
        return Promise.resolve(Response.json({
          data: [{ id: 'b-job-1', state: 'completed', workflow_key: 'wf/b1', created_at: '2026-12-20T05:00:00Z', updated_at: '2026-12-20T05:00:00Z' }],
        }));
      }
      if (u === '/api/gpu/instances') {
        return Promise.resolve(Response.json({
          data: [{ id: 'b-inst-1', instance_id: 'b-inst-1', state: 'deleted', runtime_deleted: true, created_at: '2026-12-20T04:00:00Z' }],
        }));
      }
      if (u === '/api/gpu/usage') {
        return Promise.resolve(Response.json({ data: { today_actual_cu: 1.25, active_runtimes: 0, accounts: [] } }));
      }
      if (u === '/api/gpu/accounts') {
        return Promise.resolve(Response.json({ data: [{ account_id: 'acct-b', alias: 'Account B' }] }));
      }
      if (u === '/api/gpu/recovery/status') {
        return Promise.resolve(Response.json({ data: { active_plans: [] } }));
      }
    }
    return Promise.resolve(Response.json({ data: {} }));
  };

  function Harness(props) {
    latest = useMonitorOverview(props);
    return null;
  }

  const root = createRoot(document.getElementById('root'));
  t.after(async () => {
    staleManualOverviewA.resolve(Response.json({ data: { recent_jobs: [], recent_instances: [] } }));
    staleManualUsageA.resolve(Response.json({ data: {} }));
    staleManualAccountsA.resolve(Response.json({ data: [] }));
    await act(async () => root.unmount());
    globalThis.fetch = originalFetch;
  });

  // 1. Session A mounts -> loads overview + overflow active job + usage + accounts + recovery
  await act(async () => {
    root.render(createElement(Harness, { loggedIn: true, tab: '创作', computeSubTab: 'instances' }));
  });
  assert.equal(latest.activeJobsCount, 2);
  assert.equal(latest.onlineNativeReady, true);
  assert.deepEqual(latest.jobs.map((j) => j.id), ['a-job-1', 'a-job-overflow-2']);
  assert.equal(latest.usage?.today_actual_cu, 9.5);
  assert.deepEqual(latest.accounts.map((a) => a.account_id), ['acct-a']);
  assert.equal(latest.recoveryPlans.length, 1);

  // 2. Start slow manual refreshes under Session A, then log out
  mode = 'sessionA_stale_manual';
  const reqCountBeforeManual = requests.length;
  let manualPromises;
  await act(async () => {
    manualPromises = [
      latest.refreshOverview(),
      latest.refreshUsage().catch(() => {}),
      latest.refreshResources(),
    ];
  });
  const manualPendingSignals = requests
    .slice(reqCountBeforeManual)
    .filter((r) => r.url !== '/api/gpu/recovery/status')
    .map((r) => r.signal);
  assert.equal(manualPendingSignals.length, 3);

  // Logout: clears all state immediately and aborts in-flight manual requests
  logout();
  await act(async () => {
    root.render(createElement(Harness, { loggedIn: false, tab: '创作', computeSubTab: 'instances' }));
  });
  assert.equal(latest.overview, null);
  assert.deepEqual(latest.jobs, []);
  assert.deepEqual(latest.instances, []);
  assert.deepEqual(latest.accounts, []);
  assert.equal(latest.accountsLoaded, false);
  assert.deepEqual(latest.recoveryPlans, []);
  assert.equal(latest.usage, null);
  for (const sig of manualPendingSignals) {
    assert.equal(sig.aborted, true, 'logout must abort in-flight manual monitor requests');
  }

  // 3. Session B logs in against a legacy backend (404 on /overview and /overview/usage -> falls back cleanly)
  mode = 'sessionB_legacy';
  await act(async () => {
    root.render(createElement(Harness, { loggedIn: true, tab: '创作', computeSubTab: 'instances' }));
  });
  assert.equal(getLegacyOverviewFallbackState().overview, true);
  assert.equal(getLegacyOverviewFallbackState().usageOverview, true);
  assert.deepEqual(latest.jobs.map((j) => j.id), ['b-job-1']);
  assert.equal(latest.usage?.today_actual_cu, 1.25);
  assert.deepEqual(latest.accounts.map((a) => a.account_id), ['acct-b']);

  // 4. Late responses from Session A resolve now -> MUST NOT overwrite Session B!
  await act(async () => {
    staleManualOverviewA.resolve(Response.json({
      data: {
        active_jobs_total: 9,
        active_jobs_count: 9,
        has_active_jobs: true,
        active_instances_count: 1,
        has_active_instances: true,
        native_ready: true,
        recent_jobs: [{ id: 'a-stale-job', state: 'running' }],
        recent_instances: [{ id: 'a-stale-inst', instance_id: 'a-stale-inst', state: 'ready' }],
        recent_limit: 20,
        updated_at: '2026-12-20T02:00:00Z',
      },
    }));
    staleManualUsageA.resolve(Response.json({ data: { today_actual_cu: 999, active_runtimes: 5, accounts: [] } }));
    staleManualAccountsA.resolve(Response.json({ data: [{ account_id: 'acct-a-stale', alias: 'Stale A' }] }));
    await Promise.all(manualPromises);
  });
  assert.deepEqual(latest.jobs.map((j) => j.id), ['b-job-1']);
  assert.equal(latest.usage?.today_actual_cu, 1.25);
  assert.deepEqual(latest.accounts.map((a) => a.account_id), ['acct-b']);

  // 5. Fast tab switching (创作 -> 监控/tasks -> 作品 -> 监控/tasks): no duplicate overview timers
  await act(async () => root.render(createElement(Harness, { loggedIn: true, tab: '监控', computeSubTab: 'tasks' })));
  await act(async () => root.render(createElement(Harness, { loggedIn: true, tab: '作品', computeSubTab: 'tasks' })));
  await act(async () => root.render(createElement(Harness, { loggedIn: true, tab: '监控', computeSubTab: 'tasks' })));
  const jobCallsBeforeTick = requests.filter((r) => r.url === '/api/gpu/jobs').length;
  await act(async () => {
    t.mock.timers.tick(4000);
  });
  const jobCallsAfterTick = requests.filter((r) => r.url === '/api/gpu/jobs').length;
  assert.equal(jobCallsAfterTick - jobCallsBeforeTick, 1, 'rapid tab switches must leave exactly one active overview timer');
});

test('useJobDetailPoll polls only non-terminal jobs, stops on terminal transition, aborts on switch, and discards stale responses', async (t) => {
  t.mock.timers.enable({ apis: ['setTimeout'] });
  const originalFetch = globalThis.fetch;
  const requests = [];
  let latest;
  let job1Fetches = 0;
  const slowJob1 = createDeferred();

  globalThis.fetch = (url, init) => {
    const u = String(url);
    requests.push({ url: u, signal: init?.signal });
    if (u === '/api/gpu/jobs/job-running') {
      job1Fetches += 1;
      if (job1Fetches === 1) {
        return Promise.resolve(Response.json({ data: { id: 'job-running', state: 'running', progress: 0.4 } }));
      }
      if (job1Fetches === 2) {
        return Promise.resolve(Response.json({ data: { id: 'job-running', state: 'completed', progress: 1 } }));
      }
      return slowJob1.promise;
    }
    if (u === '/api/gpu/jobs/job-slow') {
      return slowJob1.promise;
    }
    if (u === '/api/gpu/jobs/job-fast') {
      return Promise.resolve(Response.json({ data: { id: 'job-fast', state: 'failed', error_message: 'oom' } }));
    }
    return Promise.resolve(Response.json({ data: { id: 'unknown', state: 'completed' } }));
  };

  function Harness(props) {
    latest = useJobDetailPoll(props);
    return null;
  }

  const root = createRoot(document.getElementById('root'));
  t.after(async () => {
    slowJob1.resolve(Response.json({ data: { id: 'job-slow', state: 'running' } }));
    await act(async () => root.unmount());
    globalThis.fetch = originalFetch;
  });

  // 1. Open running job -> initial fetch returns running -> detailIsNonTerminal=true
  await act(async () => {
    root.render(createElement(Harness, { detailId: 'job-running', loggedIn: true, active: true }));
  });
  assert.equal(latest.inspectedJob?.id, 'job-running');
  assert.equal(latest.inspectedJob?.state, 'running');
  assert.equal(latest.detailIsNonTerminal, true);
  assert.equal(job1Fetches, 1);

  // 2. Next 4s poll returns completed -> detailIsNonTerminal flips false and polling stops
  await act(async () => {
    t.mock.timers.tick(4000);
  });
  assert.equal(latest.inspectedJob?.state, 'completed');
  assert.equal(latest.detailIsNonTerminal, false);
  assert.equal(job1Fetches, 2);

  await act(async () => {
    t.mock.timers.tick(20000);
  });
  assert.equal(job1Fetches, 2, 'terminal job must stop detail polling');

  // 3. Rapidly switch detailId: job-slow (pending) -> job-fast (resolves immediately)
  await act(async () => {
    root.render(createElement(Harness, { detailId: 'job-slow', loggedIn: true, active: true }));
  });
  const slowReq = requests.find((r) => r.url === '/api/gpu/jobs/job-slow');
  assert.ok(slowReq);
  assert.equal(slowReq.signal.aborted, false);

  await act(async () => {
    root.render(createElement(Harness, { detailId: 'job-fast', loggedIn: true, active: true }));
  });
  assert.equal(slowReq.signal.aborted, true, 'switching detailId must abort previous detail request');
  assert.equal(latest.inspectedJob?.id, 'job-fast');

  // Stale slow response resolves late -> must NOT overwrite job-fast
  await act(async () => {
    slowJob1.resolve(Response.json({ data: { id: 'job-slow', state: 'running' } }));
    await Promise.resolve();
  });
  assert.equal(latest.inspectedJob?.id, 'job-fast');
  assert.equal(latest.inspectedJob?.state, 'failed');

  // 4. Logout clears detail immediately
  await act(async () => {
    root.render(createElement(Harness, { detailId: 'job-fast', loggedIn: false, active: true }));
  });
  assert.equal(latest.inspectedJob, null);
  assert.equal(latest.detailError, '');
});

test('useCursorHistory aborts on inactive transition, discards late responses, and overlays live updates', async (t) => {
  const firstPage = createDeferred();
  const calls = [];
  let latest;

  const keyOf = (item) => item.id;
  const matchesFilter = () => true;
  const isActiveItem = (item) => item.state === 'running';
  const fetchPage = (cursor, signal) => {
    calls.push({ cursor, signal });
    if (calls.length === 1) return firstPage.promise;
    return Promise.resolve({
      items: [{ id: 'row-fresh', state: 'running', updated_at: '2026-12-20T02:00:00Z' }],
      next_cursor: 'next-1',
    });
  };

  function Harness({ active, liveItems, refreshSeq = 0 }) {
    latest = useCursorHistory({
      active,
      liveItems,
      refreshSeq,
      keyOf,
      matchesFilter,
      isActiveItem,
      fetchPage,
    });
    return null;
  }

  const root = createRoot(document.getElementById('root'));
  t.after(async () => {
    firstPage.resolve({ items: [], next_cursor: null });
    await act(async () => root.unmount());
  });

  // Mount active -> starts request #1
  await act(async () => {
    root.render(createElement(Harness, { active: true, liveItems: [] }));
  });
  assert.equal(calls.length, 1);
  assert.equal(calls[0].signal.aborted, false);

  // Switch inactive before request #1 resolves -> aborts request #1
  await act(async () => {
    root.render(createElement(Harness, { active: false, liveItems: [] }));
  });
  assert.equal(calls[0].signal.aborted, true);

  // Late response from aborted request #1 must not populate history
  await act(async () => {
    firstPage.resolve({ items: [{ id: 'row-stale', state: 'completed' }], next_cursor: 'stale' });
    await Promise.resolve();
  });
  assert.equal(latest.historyLoaded, false);
  assert.deepEqual(latest.historyItems, []);

  // Re-activate -> loads fresh page #2, then live overview marks row-fresh completed -> terminal state preserved
  await act(async () => {
    root.render(createElement(Harness, { active: true, liveItems: [] }));
  });
  assert.equal(latest.historyLoaded, true);
  assert.equal(latest.historyNextCursor, 'next-1');
  assert.deepEqual(latest.mergedItems.map((r) => [r.id, r.state]), [['row-fresh', 'running']]);

  await act(async () => {
    root.render(createElement(Harness, {
      active: true,
      liveItems: [{ id: 'row-fresh', state: 'completed', updated_at: '2026-12-20T02:05:00Z' }],
    }));
  });
  assert.deepEqual(latest.mergedItems.map((r) => [r.id, r.state]), [['row-fresh', 'completed']]);

  // Even after overview evicts row-fresh from recent 20, loaded history keeps its terminal state
  await act(async () => {
    root.render(createElement(Harness, { active: true, liveItems: [] }));
  });
  assert.deepEqual(latest.mergedItems.map((r) => [r.id, r.state]), [['row-fresh', 'completed']]);
});
