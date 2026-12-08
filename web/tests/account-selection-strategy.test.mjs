import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';

function read(path) {
  return readFileSync(path, 'utf8');
}

test('account-selection library defines 4 strategies, reserved aliases, and >=2 visibility rule', () => {
  const lib = read('src/lib/account-selection.ts');
  for (const label of ['智能调度', '轮询', '余额最多', '空闲优先']) {
    assert.ok(lib.includes(label), `expected strategy label ${label}`);
  }
  assert.match(lib, /DEFAULT_GPU_ACCOUNT_STRATEGY:\s*AccountSelectionStrategy\s*=\s*'smart'/);
  assert.match(lib, /DEFAULT_TRANSFER_ACCOUNT_STRATEGY:\s*AccountSelectionStrategy\s*=\s*'idle_first'/);
  assert.match(lib, /return eligibleCount >= 2/);
  assert.match(lib, /export function validateAccountAlias/);
  assert.match(lib, /export function encodeAccountSelectValue/);
  assert.match(lib, /export function decodeAccountSelectValue/);
});

test('AccountDirectory enforces reserved alias validation on create, replacement, and rename', () => {
  const dir = read('src/components/AccountDirectory.tsx');
  assert.match(dir, /validateAccountAlias/);
  assert.ok((dir.match(/validateAccountAlias\(/g) || []).length >= 3);
});

test('all 4 account selector entrypoints are wired to AccountSelectOptions with expected defaults', () => {
  const nativePage = read('src/pages/NativeComfyPage.tsx');
  const nativeApi = read('src/components/NativeApiSettings.tsx');
  const reverseModal = read('src/components/ImageReverseModal.tsx');
  const modelSettings = read('src/components/ModelLibrarySettings.tsx');

  for (const [name, src] of [
    ['NativeComfyPage', nativePage],
    ['NativeApiSettings', nativeApi],
    ['ImageReverseModal', reverseModal],
    ['ModelLibrarySettings', modelSettings],
  ]) {
    assert.match(src, /AccountSelectOptions/, `${name} should use AccountSelectOptions`);
  }

  assert.match(nativePage, /DEFAULT_GPU_ACCOUNT_STRATEGY/);
  assert.match(nativeApi, /DEFAULT_GPU_ACCOUNT_STRATEGY/);
  assert.match(reverseModal, /DEFAULT_GPU_ACCOUNT_STRATEGY/);
  assert.match(modelSettings, /DEFAULT_TRANSFER_ACCOUNT_STRATEGY/);

  assert.match(nativePage, /account_selection_strategy/);
  assert.match(nativeApi, /account_selection_strategy/);
  assert.match(reverseModal, /account_selection_strategy/);
  assert.match(modelSettings, /account_selection_strategy/);

  // Audit regressions: effectiveAccount for balance check, no dead duplicated blocks, invalid/empty select guards
  assert.match(nativePage, /row\.account_id === effectiveAccount/);
  assert.equal((reverseModal.match(/const selectedAccountLabel =/g) || []).length, 1);
  assert.match(reverseModal, /getReverseCatalog\(provider,\s*catalogAccount,\s*controller\.signal,\s*projectId,\s*catalogStrategy\)/);
  assert.match(reverseModal, /invalidAccountLabel=/);
  assert.match(reverseModal, /forceShowAutoOption=/);
  assert.match(modelSettings, /allow_allocation !== false/);
  assert.match(modelSettings, /balances=\{balances\}/);
});
