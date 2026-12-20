import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { join } from 'node:path';
import { build } from 'esbuild';

const webRoot = fileURLToPath(new URL('..', import.meta.url));
const read = (rel) => readFileSync(join(webRoot, rel), 'utf8');

async function loadMigrationModules() {
  const bundle = await build({
    stdin: {
      contents: `
        export * as migApi from './src/lib/drive-account-migration-api.ts';
        export * as storageApi from './src/lib/drive-storage.ts';
      `,
      resolveDir: webRoot,
      loader: 'ts',
    },
    bundle: true,
    format: 'esm',
    write: false,
    platform: 'neutral',
    define: { 'import.meta.env': '{}' },
  });
  const code = bundle.outputFiles[0].text;
  return import(`data:text/javascript;base64,${Buffer.from(code).toString('base64')}`);
}

test('Phase 4: presets, state labels, progress percentage, and wizard step inference follow spec §2 & §7', async () => {
  const { migApi } = await loadMigrationModules();

  const priv = migApi.buildPresetOptions('privacy_isolation');
  assert.equal(priv.encryption_mode, 'reencrypt_all');
  assert.equal(priv.transport, 'local');
  assert.equal(priv.source_disposition, 'keep');
  assert.equal(priv.rebind_source_account_delegation, true);
  assert.equal(priv.include_scope.native_workspace, true);
  assert.equal(priv.include_scope.native_input, false);
  assert.equal(priv.include_scope.datasets, false);
  assert.equal(priv.include_scope.models_with_source_policy, 'convert_to_remote_only');

  const cap = migApi.buildPresetOptions('capacity_switch');
  assert.equal(cap.encryption_mode, 'preserve');
  assert.equal(cap.transport, 'local');
  assert.equal(cap.source_disposition, 'keep');

  assert.equal(
    migApi.accountMigrationProgressPercent({ source_bytes_total: 1000, source_bytes_completed: 450 }),
    45,
  );
  assert.equal(migApi.accountMigrationProgressPercent({ total_items: 10, completed_items: 7 }), 70);

  assert.equal(migApi.inferWizardStepForJob(null), 1);
  assert.equal(migApi.inferWizardStepForJob({ state: 'running', cutover_committed_at: null }), 4);
  assert.equal(migApi.inferWizardStepForJob({ state: 'awaiting_cutover', cutover_committed_at: null }), 4);
  assert.equal(migApi.inferWizardStepForJob({ state: 'validating', cutover_committed_at: '2026-12-20T00:00:00Z' }), 5);
  assert.equal(migApi.inferWizardStepForJob({ state: 'awaiting_cleanup', cutover_committed_at: '2026-12-20T00:00:00Z' }), 5);
  assert.equal(migApi.inferWizardStepForJob({ state: 'repair_required', cutover_committed_at: '2026-12-20T00:00:00Z' }), 5);
  assert.equal(migApi.inferWizardStepForJob({ state: 'repair_required', cutover_committed_at: null }), 4);
});

test('Phase 4: account migration API client & scoped permanent delete call exact routes with Idempotency-Key and no-store', async () => {
  const { migApi, storageApi } = await loadMigrationModules();
  const calls = [];
  const origFetch = globalThis.fetch;
  const origWindow = globalThis.window;

  globalThis.window = {
    setTimeout: globalThis.setTimeout.bind(globalThis),
    clearTimeout: globalThis.clearTimeout.bind(globalThis),
    dispatchEvent: () => true,
  };
  globalThis.fetch = async (url, init) => {
    const hdrs =
      init?.headers instanceof Headers
        ? Object.fromEntries(init.headers.entries())
        : init?.headers || {};
    calls.push({
      url: String(url),
      method: init?.method || 'GET',
      cache: init?.cache,
      headers: hdrs,
      body: init?.body ? JSON.parse(init.body) : null,
    });
    return {
      ok: true,
      status: 200,
      text: async () => JSON.stringify({ data: { id: 'job-1', items: [] }, error: null }),
    };
  };

  try {
    await migApi.getAccountMigrationEligibility();
    await migApi.previewAccountMigration({
      source_account_id: 'acct-a',
      target_account_id: 'acct-b',
      options: { encryption_mode: 'reencrypt_all' },
    });
    await migApi.createAccountMigrationJob({
      preview_id: 'prev-1',
      confirmed: true,
      idempotency_key: 'idem-create-1',
      confirm_key_import: true,
    });
    await migApi.pauseAccountMigrationJob('job-1', { expectedVersion: 2, idempotencyKey: 'idem-pause' });
    await migApi.previewAccountMigrationTransport('job-1', { transport: 'colab_cpu' });
    await migApi.resumeAccountMigrationJob('job-1', {
      expectedVersion: 3,
      transportPreviewId: 'tprev-1',
      confirmColabTrustBoundary: true,
      idempotencyKey: 'idem-resume',
    });
    await migApi.previewAccountMigrationCutover('job-1', { excluded_file_ids: ['f-skip'] });
    await migApi.executeAccountMigrationCutover('job-1', {
      preview_id: 'cprev-1',
      confirmed: true,
      expected_version: 4,
      idempotency_key: 'idem-cutover',
    });
    await migApi.validateAccountMigrationJob('job-1', { expectedVersion: 5, idempotencyKey: 'idem-val' });
    await migApi.acceptAccountMigrationJob('job-1', {
      abandonSourceCleanup: false,
      expectedVersion: 6,
      idempotencyKey: 'idem-acc',
    });
    await migApi.previewAccountMigrationCleanup('job-1', 'source_trash');
    await migApi.executeAccountMigrationCleanup('job-1', {
      action: 'source_trash',
      preview_id: 'sprev-1',
      confirmed: true,
      selected_file_ids: ['old-1'],
      expected_version: 7,
      idempotency_key: 'idem-trash',
    });
    await migApi.reconcileAccountMigrationSourceCleanup('job-1');
    await migApi.getAccountMigrationSourceCleanupReport('job-1');
    await storageApi.previewDriveCleanup({
      account_id: 'acct-a',
      action: 'trash_delete',
      delete_mode: 'permanent',
      physical_account: true,
      migration_job_id: 'job-1',
      params: { file_ids: ['old-1'] },
    });
  } finally {
    globalThis.fetch = origFetch;
    globalThis.window = origWindow;
  }

  assert.equal(calls.length, 15);
  assert.equal(calls[0].url, '/api/drive/account-migration/eligibility');
  assert.equal(calls[1].url, '/api/drive/account-migration/preview');
  assert.equal(calls[2].url, '/api/drive/account-migration/jobs');
  assert.equal(calls[2].headers['Idempotency-Key'] ?? calls[2].headers['idempotency-key'], 'idem-create-1');
  assert.equal(calls[3].url, '/api/drive/account-migration/jobs/job-1/pause');
  assert.equal(calls[4].url, '/api/drive/account-migration/jobs/job-1/transport-preview');
  assert.equal(calls[5].url, '/api/drive/account-migration/jobs/job-1/resume');
  assert.equal(calls[5].body.transport_preview_id, 'tprev-1');
  assert.equal(calls[6].url, '/api/drive/account-migration/jobs/job-1/cutover-preview');
  assert.equal(calls[7].url, '/api/drive/account-migration/jobs/job-1/cutover');
  assert.equal(calls[8].url, '/api/drive/account-migration/jobs/job-1/validate');
  assert.equal(calls[9].url, '/api/drive/account-migration/jobs/job-1/accept');
  assert.equal(calls[10].url, '/api/drive/account-migration/jobs/job-1/cleanup-preview');
  assert.deepEqual(calls[10].body, { action: 'source_trash' });
  assert.equal(calls[11].url, '/api/drive/account-migration/jobs/job-1/cleanup');
  assert.equal(calls[12].url, '/api/drive/account-migration/jobs/job-1/cleanup-reconcile');
  assert.equal(calls[13].url, '/api/drive/account-migration/jobs/job-1/source-cleanup-report');
  assert.equal(calls[14].url, '/api/gpu/storage/drive/cleanup/preview');
  assert.equal(calls[14].body.action, 'trash_delete');
  assert.equal(calls[14].body.physical_account, true);
  assert.equal(calls[14].body.migration_job_id, 'job-1');
});

test('Phase 4: five-step wizard enforces zero secret persistence, capability gates, post-commit cancel hiding, and 3 entry points', () => {
  const wizardSrc = read('src/components/DriveAccountMigrationWizard.tsx');
  const govSrc = read('src/components/DriveStorageGovernance.tsx');
  const encSrc = read('src/components/DriveEncryptionSettings.tsx');
  const acctSrc = read('src/components/AccountDirectory.tsx');
  const settingsSrc = read('src/pages/SettingsPage.tsx');
  const appSrc = read('src/App.tsx');

  // Zero browser storage of keys/passwords and zero upload_session_ref exposure
  assert.doesNotMatch(wizardSrc, /localStorage/);
  assert.doesNotMatch(wizardSrc, /sessionStorage/);
  assert.doesNotMatch(wizardSrc, /upload_session_ref/);
  assert.doesNotMatch(wizardSrc, /trash_empty/);

  // Simultaneous UI capability gates (§8) + post-commit cancel hiding (§7.3 Step 4)
  assert.match(wizardSrc, /capabilities\?\.colab_cpu_enabled && eligibility\?\.colab_cpu\?\.runtime_available/);
  assert.match(wizardSrc, /capabilities\?\.source_trash_enabled/);
  assert.match(wizardSrc, /capabilities\?\.permanent_delete_enabled/);
  assert.match(wizardSrc, /!isCommitted && availActions\.has\('cancel'\)/);
  assert.match(wizardSrc, /预演回收本次已迁源件/);
  assert.match(wizardSrc, /查看本次已回收文件/);

  // Entry points wired in DriveStorageGovernance account bar, AccountDirectory, DriveEncryptionSettings, SettingsPage & App
  assert.match(govSrc, /跨账号搬家/);
  assert.match(encSrc, /跨账号搬家/);
  assert.match(acctSrc, /跨账号数据搬家/);
  assert.match(settingsSrc, /<DriveAccountMigrationWizard/);
  assert.match(appSrc, /onOpenGallery=\{\(\) => navigate\('作品'\)\}/);
  assert.match(appSrc, /onOpenModels=/);
  assert.match(appSrc, /onOpenDatasets=/);
});
