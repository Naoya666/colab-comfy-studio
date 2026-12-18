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
    enabled: false,
    input_sync_policy: 'encrypted',
    policy_version: 0,
    ever_enabled: false,
    vault_present: true,
    vault_error: null,
    vault_error_message: null,
    active_key_id: null,
    keys: [],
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

test('Phase 1d: canEnableDriveEncryption enforces backup confirmation, idle, vault health, and connection gates', async () => {
  const api = await loadDriveEncryptionApi();

  assert.equal(api.canEnableDriveEncryption(null).allowed, false);
  assert.equal(api.canEnableDriveEncryption(makeStatus({ connected: false })).allowed, false);
  assert.equal(
    api.canEnableDriveEncryption(makeStatus({ vault_error: 'vault_corrupt', vault_error_message: '已损坏' })).allowed,
    false,
  );
  assert.equal(
    api.canEnableDriveEncryption(makeStatus({ idle: false, blocking_reason: '存在活跃实例' })).allowed,
    false,
  );

  // Pending unconfirmed key cannot enable encryption
  const unconfirmedPending = makeStatus({
    keys: [
      {
        key_id: '2c72481f53d63ca878a8a8d0eba7916c',
        state: 'pending',
        created_at: '2026-12-18T14:00:00+00:00',
        backup_confirmed_at: null,
        backup_confirmed: false,
      },
    ],
  });
  assert.equal(api.canEnableDriveEncryption(unconfirmedPending).allowed, false);
  assert.equal(api.getPendingKeyVersion(unconfirmedPending)?.key_id, '2c72481f53d63ca878a8a8d0eba7916c');
  assert.equal(api.getConfirmedActivatableKeys(unconfirmedPending).length, 0);

  // Once backup is confirmed and scope is idle, enabling is allowed
  const confirmedPending = makeStatus({
    keys: [
      {
        key_id: '2c72481f53d63ca878a8a8d0eba7916c',
        state: 'pending',
        created_at: '2026-12-18T14:00:00+00:00',
        backup_confirmed_at: '2026-12-18T14:01:00+00:00',
        backup_confirmed: true,
      },
    ],
  });
  assert.equal(api.canEnableDriveEncryption(confirmedPending).allowed, true);
  assert.equal(api.getConfirmedActivatableKeys(confirmedPending).length, 1);
});

test('Phase 1d: parseLocalKeyFilePreview validates CGS-VAULT-KEY-1 structure strictly', async () => {
  const api = await loadDriveEncryptionApi();

  const valid = api.parseLocalKeyFilePreview(
    JSON.stringify({
      format: 'CGS-VAULT-KEY-1',
      key_id: '2c72481f53d63ca878a8a8d0eba7916c',
      key: 'AAECAwQFBgcICQoLDA0ODxAREhMUFRYXGBkaGxwdHh8',
    }),
  );
  assert.equal(valid.valid, true);
  assert.equal(valid.keyId, '2c72481f53d63ca878a8a8d0eba7916c');

  for (const bad of [
    '',
    '{not-json',
    '[]',
    JSON.stringify({ format: 'WRONG', key_id: '2c72481f53d63ca878a8a8d0eba7916c', key: 'abc' }),
    JSON.stringify({ format: 'CGS-VAULT-KEY-1', key_id: 'NOT_HEX', key: 'abc' }),
    JSON.stringify({ format: 'CGS-VAULT-KEY-1', key_id: '2c72481f53d63ca878a8a8d0eba7916c', key: '' }),
  ]) {
    assert.equal(api.parseLocalKeyFilePreview(bad).valid, false, `expected invalid for: ${bad}`);
  }
});

test('Phase 1d: drive-encryption-api sends exact backend endpoints and no-store cache mode', async () => {
  const api = await loadDriveEncryptionApi();
  const calls = [];
  const origFetch = globalThis.fetch;
  const origWindow = globalThis.window;

  globalThis.window = {
    setTimeout: globalThis.setTimeout.bind(globalThis),
    clearTimeout: globalThis.clearTimeout.bind(globalThis),
    dispatchEvent: () => true,
  };
  globalThis.fetch = async (url, init) => {
    calls.push({ url: String(url), method: init?.method, cache: init?.cache, body: init?.body });
    return {
      ok: true,
      status: 200,
      text: async () => JSON.stringify({ data: makeStatus(), error: null }),
    };
  };

  try {
    await api.getDriveEncryptionStatus({ accountId: 'acc-1', subdir: 'native-comfy-canary' });
    await api.generateDriveEncryptionKey({ accountId: 'acc-1', replacePending: true });
    await api.discardPendingDriveEncryptionKey({ accountId: 'acc-1', keyId: 'a'.repeat(32) });
    await api.importDriveEncryptionKey('{"format":"CGS-VAULT-KEY-1"}', { accountId: 'acc-1' });
    await api.confirmDriveEncryptionBackup('b'.repeat(32), '{"format":"CGS-VAULT-KEY-1"}', { accountId: 'acc-1' });
    await api.updateDriveEncryptionConfig({
      accountId: 'acc-1',
      expected_policy_version: 2,
      confirmed: true,
      enabled: true,
      input_sync_policy: 'ephemeral',
      active_key_id: 'b'.repeat(32),
    });
  } finally {
    globalThis.fetch = origFetch;
    globalThis.window = origWindow;
  }

  assert.equal(calls.length, 6);
  assert.equal(calls[0].url, '/api/drive/encryption/status?account_id=acc-1&subdir=native-comfy-canary');
  assert.equal(calls[0].method, 'GET');
  assert.equal(calls[1].url, '/api/drive/encryption/keys/generate');
  assert.equal(calls[1].method, 'POST');
  assert.equal(calls[2].url, '/api/drive/encryption/keys/discard-pending');
  assert.equal(calls[3].url, '/api/drive/encryption/keys/import');
  assert.equal(calls[4].url, '/api/drive/encryption/keys/confirm-backup');
  assert.equal(calls[5].url, '/api/drive/encryption/config');
  assert.equal(calls[5].method, 'PATCH');
  assert.deepEqual(JSON.parse(calls[5].body), {
    expected_policy_version: 2,
    confirmed: true,
    enabled: true,
    input_sync_policy: 'ephemeral',
    active_key_id: 'b'.repeat(32),
    account_id: 'acc-1',
  });
  for (const call of calls) {
    assert.equal(call.cache, 'no-store');
  }
});

test('Phase 1d: DriveEncryptionSettings enforces trust-boundary copy, zero browser key persistence, and SettingsPage integration', () => {
  const apiSrc = read('src/lib/drive-encryption-api.ts');
  const compSrc = read('src/components/DriveEncryptionSettings.tsx');
  const settingsSrc = read('src/pages/SettingsPage.tsx');

  // Trust boundary wording mandated by spec §1.2 & §9.3
  assert.match(apiSrc, /Google Drive 客户端加密，VPS 和运行中的可信 Colab 可解密/);
  assert.match(compSrc, /TRUST_BOUNDARY_NOTICE/);

  // Strict zero-persistence rule: raw keys must NEVER touch localStorage, sessionStorage, or URL
  for (const src of [apiSrc, compSrc]) {
    assert.doesNotMatch(src, /localStorage/);
    assert.doesNotMatch(src, /sessionStorage/);
    assert.doesNotMatch(src, /history\.replaceState|history\.pushState/);
  }
  // Blob URL for .key download is immediately revoked
  assert.match(apiSrc, /URL\.revokeObjectURL/);

  // Backup confirmation gate, input policies, offline tool guide, and reauth integration
  assert.match(compSrc, /canEnableDriveEncryption/);
  assert.match(compSrc, /reauthSession/);
  assert.match(compSrc, /buildOidcLoginUrl/);
  assert.match(compSrc, /value:\s*'encrypted'/);
  assert.match(compSrc, /value:\s*'ephemeral'/);
  assert.match(apiSrc, /scripts\/cgs_decrypt\.py/);

  // Mounted in SettingsPage under Google Drive storage tab
  assert.match(settingsSrc, /import \{ DriveEncryptionSettings \} from '\.\.\/components\/DriveEncryptionSettings'/);
  assert.match(settingsSrc, /<DriveEncryptionSettings/);
});
