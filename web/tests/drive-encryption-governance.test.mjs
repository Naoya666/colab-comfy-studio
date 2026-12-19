import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { join } from 'node:path';
import { build } from 'esbuild';

const webRoot = fileURLToPath(new URL('..', import.meta.url));
const read = (rel) => readFileSync(join(webRoot, rel), 'utf8');

async function loadEncryptionHelpers() {
  const bundle = await build({
    stdin: {
      contents: `
        export {
          describeEncryptionBadge,
          isReferenceAnalysisIncomplete,
          requiresImgBedPlaintextExportConfirmation,
        } from './src/lib/drive-encryption-api.ts';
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

test('Phase 2d: describeEncryptionBadge classifies encrypted, missing_key (with fingerprint), corrupt, conflict, and plaintext', async () => {
  const { describeEncryptionBadge } = await loadEncryptionHelpers();

  assert.equal(describeEncryptionBadge({ encrypted: false, readable: true }), null);

  const ok = describeEncryptionBadge({
    encrypted: true,
    readable: true,
    encrypted_status: 'ok',
    key_id: '2c72481f53d63ca878a8a8d0eba7916c',
  });
  assert.equal(ok.kind, 'encrypted');
  assert.equal(ok.tone, 'encrypted');
  assert.equal(ok.label, '已加密');
  assert.match(ok.title, /2c72481f53d63ca878a8a8d0eba7916c/);

  const missing = describeEncryptionBadge({
    encrypted: true,
    readable: false,
    encrypted_status: 'missing_key',
    key_id: 'abcdef0123456789abcdef0123456789',
  });
  assert.equal(missing.kind, 'missing_key');
  assert.equal(missing.tone, 'warn');
  assert.equal(missing.label, '缺钥 · abcdef01');
  assert.match(missing.title, /abcdef0123456789abcdef0123456789/);

  const corrupt = describeEncryptionBadge({
    encrypted: true,
    readable: false,
    encryption_status: 'corrupt',
  });
  assert.equal(corrupt.kind, 'corrupt');
  assert.equal(corrupt.tone, 'danger');
  assert.equal(corrupt.label, '损坏');

  const legacy = describeEncryptionBadge({
    encrypted: true,
    readable: false,
    encrypted_status: 'legacy_x25519',
  });
  assert.equal(legacy.kind, 'corrupt');
  assert.equal(legacy.tone, 'danger');
  assert.equal(legacy.label, '不兼容密文');

  const conflict = describeEncryptionBadge({
    encrypted: true,
    readable: false,
    conflict: true,
    conflict_reason: '同路径明密文内容不一致',
  });
  assert.equal(conflict.kind, 'conflict');
  assert.equal(conflict.tone, 'danger');
  assert.equal(conflict.label, '冲突');
  assert.match(conflict.title, /同路径明密文内容不一致/);
});

test('Phase 2d: isReferenceAnalysisIncomplete and requiresImgBedPlaintextExportConfirmation enforce fail-closed guards', async () => {
  const {
    isReferenceAnalysisIncomplete,
    requiresImgBedPlaintextExportConfirmation,
  } = await loadEncryptionHelpers();

  assert.equal(isReferenceAnalysisIncomplete(null), false);
  assert.equal(isReferenceAnalysisIncomplete({ scan_complete: true, reference_analysis_incomplete: false }), false);
  assert.equal(isReferenceAnalysisIncomplete({ scan_complete: false }), true);
  assert.equal(isReferenceAnalysisIncomplete({ scan_complete: true, reference_analysis_incomplete: true }), true);

  assert.deepEqual(
    requiresImgBedPlaintextExportConfirmation([{ encrypted: false }, { encrypted: true, readable: false }]),
    { required: false, encryptedCount: 0 },
  );
  assert.deepEqual(
    requiresImgBedPlaintextExportConfirmation([
      { encrypted: false },
      { encrypted: true, readable: true },
      { encrypted: true },
    ]),
    { required: true, encryptedCount: 2 },
  );
});

test('Phase 2d: Gallery, ImgBed modals, Workflow Manager, and DriveStorageGovernance wire encryption badges and confirmations', () => {
  const gallery = read('src/components/NativeGalleryPanel.tsx');
  const viewer = read('src/components/GalleryViewer.tsx');
  const imgbedSingle = read('src/components/ImgBedAssetModal.tsx');
  const imgbedBatch = read('src/components/ImgBedBatchModal.tsx');
  const wfPage = read('src/pages/NativeWorkflowManagerPage.tsx');
  const wfDrawer = read('src/components/NativeWorkflowDetailDrawer.tsx');
  const driveGov = read('src/components/DriveStorageGovernance.tsx');

  // Gallery & viewer encryption badges + encrypted offload ban
  assert.match(gallery, /describeEncryptionBadge/);
  assert.match(gallery, /tileEncBadge/);
  assert.match(gallery, /需明文外发二次确认/);
  assert.match(viewer, /describeEncryptionBadge/);
  assert.match(viewer, /!item\.asset\.encrypted/);

  // Manual ImgBed single & batch plaintext export secondary confirmation
  assert.match(imgbedSingle, /明文外发二次确认/);
  assert.match(imgbedSingle, /confirm_plaintext_export:\s*true/);
  assert.match(imgbedSingle, /disabled=\{Boolean\(busy\) \|\| \(nativeEncrypted && !confirmPlaintextExport\)\}/);
  assert.match(imgbedBatch, /明文外发二次确认/);
  assert.match(imgbedBatch, /confirm_plaintext_export:\s*true/);
  assert.match(imgbedBatch, /requiresImgBedPlaintextExportConfirmation/);

  // Workflow manager & detail drawer encryption/missing-key/corrupt/conflict badges & isolated banner
  assert.match(wfPage, /describeEncryptionBadge/);
  assert.match(wfPage, /检测到受保护工作流异常（已隔离）/);
  assert.match(wfDrawer, /describeEncryptionBadge/);

  // Model storage governance: incomplete reference analysis warning & disabled unreferenced bulk cleanup
  assert.match(driveGov, /isReferenceAnalysisIncomplete/);
  assert.match(driveGov, /引用分析不完整，已禁用按「未引用」批量清理模型/);
  assert.match(driveGov, /disabled=\{refAnalysisIncomplete\}/);
  assert.match(driveGov, /only_unreferenced:\s*true/);
  assert.match(driveGov, /加密作品禁止自动 offload 到外部图床/);
});
