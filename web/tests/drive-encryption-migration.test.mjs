import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { join } from 'node:path';
import { build } from 'esbuild';

const webRoot = fileURLToPath(new URL('..', import.meta.url));
const read = (rel) => readFileSync(join(webRoot, rel), 'utf8');

async function loadDriveEncryptionApi() {
  const bundle = await build({
    stdin: {
      contents: `
        export * from './src/lib/drive-encryption-api.ts';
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

function makeStatus(overrides = {}) {
  return {
    connected: true,
    scope: {
      owner_id: 'owner',
      drive_account_id: 'acc-1',
      drive_account_alias: 'Main Drive',
      native_drive_subdir: 'native-comfy',
      scope_digest: 'a'.repeat(64),
    },
    enabled: true,
    input_sync_policy: 'encrypted',
    policy_version: 2,
    ever_enabled: true,
    vault_present: true,
    vault_error: null,
    vault_error_message: null,
    active_key_id: '1'.repeat(32),
    keys: [
      {
        key_id: '1'.repeat(32),
        state: 'active',
        created_at: '2026-12-19T00:00:00+00:00',
        backup_confirmed_at: '2026-12-19T00:01:00+00:00',
        backup_confirmed: true,
      },
    ],
    missing_key_ids: [],
    active_migration_job: null,
    idle: true,
    blocking_reason: null,
    updated_at: null,
    reauth: {
      recent: true,
      expires_in_seconds: 240,
      max_age_seconds: 300,
      auth_method: 'password',
      password_enabled: true,
      oidc_enabled: false,
    },
    ...overrides,
  };
}

function makePreview(overrides = {}) {
  return {
    preview_id: 'mprev_abc123',
    scope: makeStatus().scope,
    direction: 'encrypt',
    policy_version: 2,
    target_key_id: '1'.repeat(32),
    categories: ['output', 'workflow', 'archived', 'warmup', 'input', 'user'],
    history_input_mode: 'keep',
    pagination_complete: true,
    confirmable: true,
    blocking_reasons: [],
    total_files: 4,
    total_plain_bytes: 20480,
    estimated_extra_cloud_bytes: 25600,
    skipped_history_input_count: 1,
    per_category: {
      output: { count: 2, plain_bytes: 16384, estimated_extra_cloud_bytes: 20480, already_target_count: 0 },
      workflow: { count: 2, plain_bytes: 4096, estimated_extra_cloud_bytes: 5120, already_target_count: 0 },
      input: { count: 0, plain_bytes: 0, estimated_extra_cloud_bytes: 0, already_target_count: 0 },
    },
    conflicts: [],
    missing_keys: [],
    unreadable_files: [],
    empty_dirs: [],
    quota: { limit: 1000000, usage: 100000, usage_in_drive: 90000, usage_in_trash: 10000, available: 900000, sufficient: true },
    vps_disk: { free_bytes: 500000000, max_single_file_required_bytes: 65536, safety_margin_bytes: 134217728, sufficient: true },
    warnings: [],
    created_at: '2026-12-19T00:05:00+00:00',
    expires_at: '2026-12-19T00:35:00+00:00',
    ...overrides,
  };
}

test('Phase 4d: migration direction and start gates enforce backup confirmation, pagination, trash auth, and decrypt reauth + plaintext warning', async () => {
  const api = await loadDriveEncryptionApi();

  // Encrypt requires enabled=true and backup-confirmed active key
  assert.equal(api.canPreviewMigrationDirection(makeStatus({ enabled: false }), 'encrypt').allowed, false);
  assert.equal(
    api.canPreviewMigrationDirection(
      makeStatus({
        keys: [{ key_id: '1'.repeat(32), state: 'active', created_at: '', backup_confirmed_at: null, backup_confirmed: false }],
      }),
      'encrypt',
    ).allowed,
    false,
  );
  assert.equal(api.canPreviewMigrationDirection(makeStatus(), 'encrypt').allowed, true);
  assert.equal(api.canPreviewMigrationDirection(makeStatus({ enabled: false }), 'rekey').allowed, true);
  assert.equal(api.canPreviewMigrationDirection(makeStatus({ enabled: false }), 'decrypt').allowed, true);
  assert.equal(api.canPreviewMigrationDirection(makeStatus({ vault_present: false, keys: [] }), 'decrypt').allowed, false);

  // Incomplete pagination blocks start
  assert.equal(
    api.canStartMigrationFromPreview({
      status: makeStatus(),
      preview: makePreview({ pagination_complete: false }),
      confirmed: true,
      confirmPlaintextExposure: false,
      confirmTrashHistoryInput: false,
      selectedEmptyDirIds: [],
      confirmTrashEmptyDirs: false,
    }).allowed,
    false,
  );

  // History input trash requires independent explicit confirmation
  const trashPreview = makePreview({
    history_input_mode: 'trash',
    per_category: {
      input: { count: 2, plain_bytes: 1024, estimated_extra_cloud_bytes: 0, already_target_count: 0 },
    },
  });
  assert.equal(
    api.canStartMigrationFromPreview({
      status: makeStatus(),
      preview: trashPreview,
      confirmed: true,
      confirmPlaintextExposure: false,
      confirmTrashHistoryInput: false,
      selectedEmptyDirIds: [],
      confirmTrashEmptyDirs: false,
    }).allowed,
    false,
  );
  assert.equal(
    api.canStartMigrationFromPreview({
      status: makeStatus(),
      preview: trashPreview,
      confirmed: true,
      confirmPlaintextExposure: false,
      confirmTrashHistoryInput: true,
      selectedEmptyDirIds: [],
      confirmTrashEmptyDirs: false,
    }).allowed,
    true,
  );

  // Selected empty dirs require separate confirmation
  assert.equal(
    api.canStartMigrationFromPreview({
      status: makeStatus(),
      preview: makePreview(),
      confirmed: true,
      confirmPlaintextExposure: false,
      confirmTrashHistoryInput: false,
      selectedEmptyDirIds: ['fld-empty-1'],
      confirmTrashEmptyDirs: false,
    }).allowed,
    false,
  );

  // Decrypt rollback requires BOTH recent reauth AND confirmPlaintextExposure
  const decPreview = makePreview({ direction: 'decrypt' });
  assert.equal(
    api.canStartMigrationFromPreview({
      status: makeStatus({ reauth: { recent: false, expires_in_seconds: 0, max_age_seconds: 300, auth_method: 'password', password_enabled: true, oidc_enabled: false } }),
      preview: decPreview,
      confirmed: true,
      confirmPlaintextExposure: true,
      confirmTrashHistoryInput: false,
      selectedEmptyDirIds: [],
      confirmTrashEmptyDirs: false,
    }).allowed,
    false,
  );
  assert.equal(
    api.canStartMigrationFromPreview({
      status: makeStatus(),
      preview: decPreview,
      confirmed: true,
      confirmPlaintextExposure: false,
      confirmTrashHistoryInput: false,
      selectedEmptyDirIds: [],
      confirmTrashEmptyDirs: false,
    }).allowed,
    false,
  );
  assert.equal(
    api.canStartMigrationFromPreview({
      status: makeStatus(),
      preview: decPreview,
      confirmed: true,
      confirmPlaintextExposure: true,
      confirmTrashHistoryInput: false,
      selectedEmptyDirIds: [],
      confirmTrashEmptyDirs: false,
    }).allowed,
    true,
  );

  // Progress & formatting helpers
  assert.equal(api.migrationProgressPercent({ total_plain_bytes: 1000, completed_plain_bytes: 250, total_items: 4, completed_items: 1 }), 25);
  assert.equal(api.migrationProgressPercent({ total_plain_bytes: 0, completed_plain_bytes: 0, total_items: 4, completed_items: 2 }), 50);
  assert.equal(api.formatMigrationBytes(0), '0 B');
  assert.equal(api.formatMigrationBytes(1024), '1.00 KiB');
  assert.equal(api.formatMigrationBytes(1024 * 1024), '1.00 MiB');
});

test('migration confirmation is bound to preview scope, policy, categories and input handling', async () => {
  const api = await loadDriveEncryptionApi();
  const preview = makePreview();
  const opts = {
    status: makeStatus(),
    preview,
    selectedCategories: [...preview.categories].reverse(),
    historyInputMode: 'keep',
    confirmed: true,
    confirmPlaintextExposure: true,
    confirmTrashHistoryInput: true,
    selectedEmptyDirIds: [],
    confirmTrashEmptyDirs: false,
  };
  const allowed = (changes) => api.canStartMigrationFromPreview({ ...opts, ...changes }).allowed;
  assert.equal(allowed({}), true);
  assert.equal(allowed({ selectedCategories: ['output'] }), false);
  assert.equal(allowed({ historyInputMode: 'trash' }), false);
  assert.equal(allowed({ status: makeStatus({ policy_version: 3 }) }), false);
  assert.equal(allowed({ status: makeStatus({ scope: { ...preview.scope, scope_digest: 'b'.repeat(64) } }) }), false);
  assert.equal(allowed({ preview: makePreview({ direction: 'decrypt' }), historyInputMode: 'trash' }), true);
});

test('Phase 4d: migration API functions call exact backend routes with Idempotency-Key and cache no-store', async () => {
  const api = await loadDriveEncryptionApi();
  const calls = [];
  const timeouts = [];
  const origFetch = globalThis.fetch;
  const origWindow = globalThis.window;

  globalThis.window = {
    setTimeout: (fn, ms) => {
      timeouts.push(ms);
      return globalThis.setTimeout(fn, ms);
    },
    clearTimeout: globalThis.clearTimeout.bind(globalThis),
    dispatchEvent: () => true,
  };
  globalThis.fetch = async (url, init) => {
    const hdrs = init?.headers instanceof Headers ? Object.fromEntries(init.headers.entries()) : (init?.headers || {});
    calls.push({ url: String(url), method: init?.method, cache: init?.cache, headers: hdrs, body: init?.body });
    return {
      ok: true,
      status: 200,
      text: async () => JSON.stringify({ data: { jobs: [], id: 'mjob_1' }, error: null }),
    };
  };

  try {
    await api.previewDriveEncryptionMigration({
      accountId: 'acc-1',
      direction: 'encrypt',
      categories: ['output', 'workflow'],
      history_input_mode: 'trash',
    });
    await api.startDriveEncryptionMigration({
      accountId: 'acc-1',
      preview_id: 'mprev_1',
      confirmed: true,
      idempotency_key: 'idem-4d-1',
      confirm_plaintext_exposure: true,
      confirm_trash_history_input: true,
      confirm_trash_empty_dirs: true,
      empty_dir_ids: ['fld-1'],
    });
    await api.listDriveEncryptionMigrationJobs({ accountId: 'acc-1', limit: 15 });
    await api.getDriveEncryptionMigrationJob('mjob_1');
    await api.controlDriveEncryptionMigrationJob('mjob_1', 'pause');
    await api.controlDriveEncryptionMigrationJob('mjob_1', 'resume');
    await api.controlDriveEncryptionMigrationJob('mjob_1', 'retry-failed');
    await api.controlDriveEncryptionMigrationJob('mjob_1', 'cancel');
    await api.previewDriveEncryptionMigration({ direction: 'encrypt', categories: [] });
    await api.startDriveEncryptionMigration({
      preview_id: 'mprev_2',
      confirmed: true,
      idempotency_key: 'idem-4d-2',
      selected_file_ids: [],
      empty_dir_ids: ['folder-only'],
      confirm_trash_empty_dirs: true,
    });
  } finally {
    globalThis.fetch = origFetch;
    globalThis.window = origWindow;
  }

  assert.equal(calls.length, 10);
  assert.equal(timeouts[0], 30 * 60 * 1000);
  assert.equal(timeouts[1], 15000);
  assert.deepEqual(JSON.parse(calls[8].body).categories, []);
  assert.deepEqual(JSON.parse(calls[9].body).selected_file_ids, []);
  assert.equal(calls[0].url, '/api/drive/encryption/migrate/preview');
  assert.equal(calls[0].method, 'POST');
  assert.deepEqual(JSON.parse(calls[0].body), {
    direction: 'encrypt',
    history_input_mode: 'trash',
    categories: ['output', 'workflow'],
    account_id: 'acc-1',
  });

  assert.equal(calls[1].url, '/api/drive/encryption/migrate/start');
  assert.equal(calls[1].method, 'POST');
  assert.equal(calls[1].headers['idempotency-key'] ?? calls[1].headers['Idempotency-Key'], 'idem-4d-1');
  assert.deepEqual(JSON.parse(calls[1].body), {
    preview_id: 'mprev_1',
    confirmed: true,
    confirm_plaintext_exposure: true,
    confirm_trash_history_input: true,
    confirm_trash_empty_dirs: true,
    empty_dir_ids: ['fld-1'],
    account_id: 'acc-1',
  });

  assert.equal(calls[2].url, '/api/drive/encryption/migrate/jobs?account_id=acc-1&limit=15');
  assert.equal(calls[3].url, '/api/drive/encryption/migrate/jobs/mjob_1');
  assert.equal(calls[4].url, '/api/drive/encryption/migrate/jobs/mjob_1/pause');
  assert.equal(calls[5].url, '/api/drive/encryption/migrate/jobs/mjob_1/resume');
  assert.equal(calls[6].url, '/api/drive/encryption/migrate/jobs/mjob_1/retry-failed');
  assert.equal(calls[7].url, '/api/drive/encryption/migrate/jobs/mjob_1/cancel');
  for (const c of calls) {
    assert.equal(c.cache, 'no-store');
  }
});

test('Phase 4d: DriveEncryptionMigration enforces zero browser secret persistence, advanced confirmation UX, and Settings integration', () => {
  const migSrc = read('src/components/DriveEncryptionMigration.tsx');
  const settingsSrc = read('src/components/DriveEncryptionSettings.tsx');

  // Zero browser persistence or upload_session_ref exposure
  assert.doesNotMatch(migSrc, /localStorage/);
  assert.doesNotMatch(migSrc, /sessionStorage/);
  assert.doesNotMatch(migSrc, /upload_session_ref/);

  // Required UI blocks: preview, conflicts, quota/disk, progress, pause/resume/retry-failed/cancel, advanced rekey/decrypt
  assert.match(migSrc, /PLAINTEXT_EXPOSURE_WARNING/);
  assert.match(migSrc, /confirm_plaintext_exposure/);
  assert.match(migSrc, /confirm_trash_history_input/);
  assert.match(migSrc, /confirm_trash_empty_dirs/);
  assert.match(migSrc, /remaining_plaintext_warning/);
  assert.match(migSrc, /trash_retention_notice/);
  assert.match(migSrc, /retry-failed/);
  assert.match(migSrc, /role="progressbar"/);

  // Integrated into DriveEncryptionSettings without Phase 4 placeholder text
  assert.match(settingsSrc, /import \{ DriveEncryptionMigration \} from '\.\/DriveEncryptionMigration'/);
  assert.match(settingsSrc, /<DriveEncryptionMigration/);
  assert.doesNotMatch(settingsSrc, /将在 Phase 4 解锁/);
});

test('stopping a long migration preview aborts its HTTP request', async (t) => {
  const api = await loadDriveEncryptionApi();
  const controller = new AbortController();
  const origWindow = globalThis.window;
  globalThis.window = { setTimeout, clearTimeout };
  t.after(() => { globalThis.window = origWindow; });
  let requestSignal;
  t.mock.method(globalThis, 'fetch', async (_url, init) => {
    requestSignal = init.signal;
    controller.abort();
    if (requestSignal.aborted) throw requestSignal.reason;
    return new Response('{}');
  });

  await assert.rejects(
    api.previewDriveEncryptionMigration({ direction: 'encrypt', signal: controller.signal }),
    { message: '请求已取消' },
  );
  assert.equal(requestSignal.aborted, true);
});
