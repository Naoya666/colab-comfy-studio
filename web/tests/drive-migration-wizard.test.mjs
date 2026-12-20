import assert from 'node:assert/strict';
import { createRequire } from 'node:module';
import { test } from 'node:test';
import { fileURLToPath } from 'node:url';
import { buildSync } from 'esbuild';
import { JSDOM } from 'jsdom';

// Exercise the mounted wizard and its actual HTTP client with in-memory responses.
const { window } = new JSDOM('<div id="root"></div>', { url: 'https://example.invalid/', pretendToBeVisual: true });
Object.assign(globalThis, {
  window, document: window.document, localStorage: window.localStorage,
  IS_REACT_ACT_ENVIRONMENT: true,
});
const { createRoot } = await import('react-dom/client');
const { createElement, act } = await import('react');
const { outputFiles } = buildSync({
  stdin: {
    contents: `
      export { DriveAccountMigrationWizard as Wizard } from './src/components/DriveAccountMigrationWizard';
      export { NativeComfyPage } from './src/pages/NativeComfyPage';
    `,
    resolveDir: fileURLToPath(new URL('..', import.meta.url)),
  },
  write: false, bundle: true, platform: 'node', jsx: 'automatic', outfile: 'migration.cjs',
  external: ['react', 'react-dom'], define: { 'import.meta.env': '{}' },
});
const mod = { exports: {} };
new Function('require', 'module', 'exports', outputFiles[0].text)(createRequire(import.meta.url), mod, mod.exports);
const { Wizard, NativeComfyPage } = mod.exports;

const accounts = ['a', 'b', 'c1', 'c2'].map(id => ({
  account_id: id, alias: id, can_be_source: true, can_be_target: true, own_drive_connected: true,
  is_independent_storage: !id.startsWith('c'), compute_drive_delegated_to: id.startsWith('c') ? 'a' : null,
  encryption: { enabled: false },
}));
const makeJob = (id, state = 'completed') => ({
  id, state, source_account_id: 'src-' + id, target_account_id: 'dst-' + id,
  cutover_committed_at: state === 'awaiting_cutover' ? null : '2026-12-01T00:00:00Z',
  available_actions: ['source-cleanup-report'], options: {}, progress: {}, finalization: {},
});
async function render(t, { jobs = [], props = {}, reply, expires = 300 }) {
  const calls = [];
  const root = createRoot(document.getElementById('root'));
  const original = globalThis.fetch;
  t.after(async () => {
    await act(async () => root.unmount());
    globalThis.fetch = original;
  });
  globalThis.fetch = async (path, init) => {
    const body = init.body && JSON.parse(init.body);
    calls.push({ path, body });
    const job = jobs.find(j => path.includes('/jobs/' + j.id));
    if (path.endsWith('/eligibility')) return Response.json({
      accounts, default_storage_account_id: 'a', reauth: { recent: true, expires_in_seconds: expires },
      capabilities: { stage: 'phase4', preview_enabled: true, copy_enabled: true,
        extended_assets_enabled: true, source_trash_enabled: true, permanent_delete_enabled: true },
    });
    if (path.includes('/jobs?')) return Response.json({ items: jobs });
    const custom = reply?.(path, body);
    if (custom) return custom;
    if (path.includes('/items?')) return Response.json({ items: [], total: 0 });
    if (path.endsWith('/source-cleanup-report')) return Response.json({
      job_id: job.id, counts: { trashed: 1 }, bytes: {},
      trashed: [{ label: job.id, old_file_id: job.id + '-file', can_permanently_delete: true }],
    });
    if (job) return Response.json(job);
    if (path.endsWith('/cleanup/preview')) return Response.json({
      preview_id: 'prev-' + body.migration_job_id, migration_job_id: body.migration_job_id,
      account_id: body.account_id, item_count: 1,
    });
    if (path.endsWith('/cleanup/execute')) return Response.json({ job_id: 'cleanup', succeeded_count: 1 });
    return Response.json(null);
  };
  await act(async () => root.render(createElement(Wizard, {
    open: true, canEdit: true, initialPreset: 'capacity_switch', onClose() {}, ...props,
  })));
  return { root, calls };
}

const find = (tag, text) => [...document.querySelectorAll(tag)].find(el => el.textContent.includes(text));
async function click(text, checkbox = false) {
  const el = checkbox ? find('label', text)?.querySelector('input') : find('button', text);
  assert.ok(el && !el.disabled, 'Missing or disabled: ' + text);
  await act(async () => el.click());
}
async function select(selector, value) {
  const el = document.querySelector(selector);
  await act(async () => {
    el.value = value;
    el.dispatchEvent(new window.Event('change', { bubbles: true }));
  });
}

for (const filter of ['none', 'favorites', 'all']) {
  test('sends explicit output and delegation scope: ' + filter, async t => {
    const { calls } = await render(t, {});
    await click('下一步');
    await select('#mig-outputs-filter', filter);
    if (filter === 'none') await click('切流时将原指向源盘', true);
    if (filter === 'favorites') await click('改绑算力账号：c2', true);
    await click('下一步');
    await click('开始只读预演');
    const { options } = calls.find(c => c.path.endsWith('/preview')).body;
    assert.equal(options.include_scope.outputs_filter, filter);
    assert.deepEqual(options.rebind_account_ids, filter === 'none' ? [] : filter === 'favorites' ? ['a', 'c1'] : ['a', 'c1', 'c2']);
  });
}

test('permanent deletion requires a fresh preview after switching jobs, refreshing or changing selection', async t => {
  const { calls } = await render(t, { jobs: [makeJob('jobA'), makeJob('jobB')] });
  await click('jobA');
  await click('查看本次已回收文件');
  await click('预演永久删除');
  await click('同意永久删除', true);
  await click('选择账号与预设');
  await click('jobB');
  await click('查看本次已回收文件');
  assert.equal(find('button', '确认永久删除'), undefined);
  await click('预演永久删除');
  await click('查看本次已回收文件');
  assert.equal(find('button', '确认永久删除'), undefined);
  await click('预演永久删除');
  await click('jobB', true);
  assert.equal(find('button', '确认永久删除'), undefined);
  await click('jobB', true);
  await click('预演永久删除');
  assert.ok(find('button', '确认永久删除').disabled);
  await click('同意永久删除', true);
  await click('确认永久删除');
  assert.deepEqual(calls.filter(c => c.path.endsWith('/cleanup/execute')).map(c => c.body), [{
    preview_id: 'prev-jobB', confirmed: true, account_id: 'src-jobB',
    migration_job_id: 'jobB', selected_file_ids: ['jobB-file'],
  }]);
});

test('job detail uses server total and resets offset on filtering', async t => {
  const { calls } = await render(t, {
    jobs: [makeJob('job1', 'awaiting_cutover')],
    reply: path => path.includes('/items?') && Response.json({ total: 201, items: [] }),
  });
  assert.match(document.body.textContent, /共 201 项/);
  await click('下一页');
  assert.ok(find('button', '下一页').disabled);
  await select('[aria-label="筛选文件状态"]', 'failed');
  const queries = calls.filter(c => c.path.includes('/items?')).map(c => new URL(c.path, window.location).searchParams);
  assert.deepEqual(queries.map(q => q.get('offset')), ['0', '200', '0']);
  assert.equal(queries.at(-1).get('state'), 'failed');
});

test('source cleanup reports actual trashed, skipped and uncertain counts', async t => {
  const job = { ...makeJob('job1', 'awaiting_cleanup'), available_actions: ['cleanup-preview'] };
  await render(t, {
    jobs: [job],
    reply: path => {
      if (path.endsWith('/cleanup-preview')) return Response.json({
        action: 'source_trash', job_id: job.id, preview_id: 'prev', retained_items: [],
        eligible_count: 4, eligible_items: ['a', 'b', 'c', 'd'].map(old_file_id => ({ old_file_id })),
      });
      if (path.endsWith('/cleanup')) return Response.json({
        trashed_count: 1, retained_skipped: [{ old_file_id: 'b' }],
        restricted_skipped: [{ old_file_id: 'c' }], uncertain_items: ['d'],
      });
    },
  });
  await click('预演回收本次已迁源件');
  await click('确认仅将所选', true);
  await click('确认移入源盘回收站');
  assert.match(document.body.textContent, /移入回收站 1 项，跳过 2 项，待对账 1 项/);
});

test('expired session immediately restores the reauth form on REAUTH_REQUIRED', async t => {
  await render(t, {
    jobs: [makeJob('jobA')],
    reply: path => path.endsWith('/cleanup/execute') && Response.json({ error: { code: 'REAUTH_REQUIRED' } }, { status: 403 }),
  });
  await click('jobA');
  await click('查看本次已回收文件');
  await click('预演永久删除');
  await click('同意永久删除', true);
  await click('确认永久删除');
  assert.ok(document.querySelector('input[type=password]'));
  assert.ok(find('button', '确认永久删除').disabled);
});

test('reauth expires without needing another HTTP request', async t => {
  t.mock.timers.enable({ apis: ['setTimeout'] });
  await render(t, { jobs: [makeJob('job1', 'validating')], expires: 2 });
  assert.equal(document.querySelector('input[type=password]'), null);
  await act(async () => t.mock.timers.tick(2000));
  assert.ok(document.querySelector('input[type=password]'));
});

test('validation launch uses the job ID and only compute accounts bound to the target Drive', async t => {
  let validation;
  const { root, calls } = await render(t, {
    jobs: [makeJob('job1', 'validating')],
    props: { onOpenNativeWorkspace: value => { validation = value; } },
    reply: path => {
      if (path.endsWith('/native/status')) return Response.json({ configured: true, state: 'stopped', events: [] });
      if (path.endsWith('/native/start')) return Response.json({});
      if (path.endsWith('/accounts')) return Response.json([]);
      return undefined;
    },
  });
  await click('验证原生工作区与插件');
  assert.deepEqual(validation, { jobId: 'job1', targetAccountId: 'dst-job1' });
  const key = 'studio-native-comfy-prefs';
  const preferences = JSON.stringify({
    account: 'old', spec: { variant: 'VARIANT_GPU', shape: 'SHAPE_STANDARD', accelerator: 'T4' },
    storage: { model_storage_mode: 'local', cache_gb: 10, cache_max_age_minutes: 60 },
    idleMinutes: '10', runtimeMinutes: '30',
  });
  localStorage.setItem(key, preferences);
  t.after(() => localStorage.clear());
  const renderNative = async extra => act(async () => root.render(createElement(NativeComfyPage, {
    migrationValidation: validation, accountsLoaded: true, desktop: true,
    accounts: [{ account_id: 'old', alias: 'Old' }, { account_id: 'compute', alias: 'Target', drive_account_id: 'dst-job1' }, ...extra],
  })));
  await renderNative([]);
  assert.equal(find('label', 'Google 账号').querySelector('select').value, 'compute');
  await renderNative([{ account_id: 'dst-job1', alias: 'Target owner' }]);
  const accountSelect = find('label', 'Google 账号').querySelector('select');
  assert.deepEqual([...accountSelect.options].map(o => o.value), ['', 'compute', 'dst-job1']);
  assert.ok(find('button', '启动 / 复用 GPU').disabled);
  await act(async () => {
    accountSelect.value = 'compute';
    accountSelect.dispatchEvent(new window.Event('change', { bubbles: true }));
  });
  assert.equal(document.querySelector('option[value="old"]'), null);
  assert.equal(calls.some(c => c.path.endsWith('/native/start')), false);
  await click('启动 / 复用 GPU');
  const start = calls.find(c => c.path.endsWith('/native/start'));
  assert.equal(start.body.account_id, 'compute');
  assert.equal(start.body.migration_validation_job_id, 'job1');
  assert.equal(localStorage.getItem(key), preferences);
});

test('a broader server preview cannot be confirmed', async t => {
  await render(t, {
    reply: path => path.endsWith('/preview') && Response.json({
      preview_id: 'unexpected', can_proceed: true, blockers: [], warnings: [], estimates: {},
      scope: { topology: { rebind_account_ids: ['a', 'c1', 'c2'] } },
      options: { include_scope: { outputs_filter: 'all' } },
    }),
  });
  await click('下一步');
  await select('#mig-outputs-filter', 'none');
  await click('下一步');
  await click('开始只读预演');
  assert.match(document.body.textContent, /预演范围与当前选择不一致/);
  await click('确认切流事务提交时', true);
  await click('我已核对本次搬家范围', true);
  assert.ok(find('button', '确认并启动跨账号搬家').disabled);
});
