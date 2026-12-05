import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { join } from 'node:path';

const webRoot = fileURLToPath(new URL('..', import.meta.url));
const read = (rel) => readFileSync(join(webRoot, rel), 'utf8');

test('creation output transport E2EE settings UI is wired to SettingsPage and gpu-api', () => {
  const api = read('src/lib/gpu-api.ts');
  const settingsPage = read('src/pages/SettingsPage.tsx');
  const card = read('src/components/CreationOutputTransportSettings.tsx');

  assert.match(api, /\/api\/gpu\/settings\/creation-output-transport/);
  assert.match(api, /CREATION_OUTPUT_TRANSPORT_EVENT/);
  assert.match(api, /export const getCreationOutputTransport/);
  assert.match(api, /export const saveCreationOutputTransport/);

  assert.match(settingsPage, /CreationOutputTransportSettings/);
  assert.match(card, /创作模式出图传输/);
  assert.match(card, /二进制传输（默认）/);
  assert.match(card, /端到端加密传输/);
  assert.match(card, /X25519 \+ AES-256-GCM/);
  assert.match(card, /Native SSH/);
});
