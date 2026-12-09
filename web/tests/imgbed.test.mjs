import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import ts from 'typescript';

function loadTsModule(relPath) {
  const full = path.resolve(relPath);
  const src = fs.readFileSync(full, 'utf8');
  const transpiled = ts.transpileModule(src, {
    compilerOptions: { module: ts.ModuleKind.ESNext, target: ts.ScriptTarget.ES2022 },
  }).outputText;
  const encoded = Buffer.from(transpiled, 'utf8').toString('base64');
  return import(`data:text/javascript;base64,${encoded}`);
}

test('imgbed path formatting, project segment sanitization, and share link helpers', async () => {
  const mod = await loadTsModule('src/lib/imgbed.ts');
  assert.equal(mod.normalizeDisplayFolder('/colab-studio//角色/'), 'colab-studio/角色');
  assert.equal(mod.sanitizeProjectFolderSegment('角色 / 设定: v1, test'), '角色 - 设定- v1- test');
  assert.equal(mod.sanitizeDriveSubfolder('2026-12/角色A/SeedVR2'), '2026-12/角色A/SeedVR2');
  assert.equal(mod.sanitizeDriveSubfolder(''), '');
  assert.equal(mod.formatRootPrefix('/colab-studio/'), '/colab-studio/');
  assert.equal(mod.formatRootPrefix(''), '/');
  assert.equal(mod.formatImgBedFullPath('colab-studio', '项目A/精选'), '/colab-studio/项目A/精选');
  assert.equal(mod.formatImgBedFullPath('colab-studio', ''), '/colab-studio');
  assert.equal(mod.deriveSubFolder('colab-studio/项目A/精选', 'colab-studio'), '项目A/精选');
  assert.equal(mod.deriveSubFolder('colab-studio', 'colab-studio'), '');

  const url = 'https://img.example.com/file/colab-studio/test.png';
  assert.equal(mod.formatShareLink(url, 'hero.png', 'url'), url);
  assert.equal(mod.formatShareLink(url, 'hero.png', 'markdown'), `![hero.png](${url})`);
  assert.equal(mod.formatShareLink(url, 'hero.png', 'html'), `<img src="${url}" alt="hero.png" />`);
});

test('Settings, LocalStorageGovernance, GalleryViewer, and NativeGalleryPanel wire CloudFlare-ImgBed UI', () => {
  const settings = fs.readFileSync(path.resolve('src/pages/SettingsPage.tsx'), 'utf8');
  assert.match(settings, /ImgBedSettings/);

  const storage = fs.readFileSync(path.resolve('src/components/LocalStorageGovernance.tsx'), 'utf8');
  assert.match(storage, /uploaded_local_originals/);
  assert.match(storage, /清理已上传图床的本地原图/);

  const viewer = fs.readFileSync(path.resolve('src/components/GalleryViewer.tsx'), 'utf8');
  assert.match(viewer, /ImgBedAssetModal/);
  assert.match(viewer, /从图床拉回本地/);
  assert.match(viewer, /图床管理/);

  const nativeGallery = fs.readFileSync(path.resolve('src/components/NativeGalleryPanel.tsx'), 'utf8');
  assert.match(nativeGallery, /ImgBedBatchModal/);
  assert.match(nativeGallery, /上传图床/);

  const assetModal = fs.readFileSync(path.resolve('src/components/ImgBedAssetModal.tsx'), 'utf8');
  assert.match(assetModal, /sanitizeDriveSubfolder\(props\.asset\.subfolder\)/);
  assert.doesNotMatch(assetModal, /isNative\s*\?\s*'native'/);

  const batchModal = fs.readFileSync(path.resolve('src/components/ImgBedBatchModal.tsx'), 'utf8');
  assert.match(batchModal, /setFolderMode\('by_subfolder'\)/);
  assert.match(batchModal, /与 Drive 目录保持一致/);
  assert.doesNotMatch(batchModal, /by_project/);
});
