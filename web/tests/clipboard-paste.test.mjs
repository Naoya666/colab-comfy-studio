import assert from 'node:assert/strict';
import fs from 'node:fs';
import test from 'node:test';
import { fileURLToPath } from 'node:url';
import { build } from 'esbuild';

const bundled = await build({
  stdin: {
    contents: `
      export {
        CLIPBOARD_PNG_NO_METADATA_ERROR,
        CLIPBOARD_NON_PNG_IMAGE_ERROR,
        extractClipboardFiles,
        resolveWorkflowClipboardPaste,
        resolveImageClipboardPaste,
        formatClipboardWorkflowImageError,
        fallbackImageFilename,
        isGenericClipboardFilename,
        isEditableTarget,
        isCoveredByOtherModal,
        isImageFile,
        isPngFile,
        isJsonFile,
      } from './src/lib/clipboard-paste.ts';
    `,
    resolveDir: fileURLToPath(new URL('..', import.meta.url)),
    sourcefile: 'clipboard-paste-test-entry.ts',
    loader: 'ts',
  },
  bundle: true,
  format: 'esm',
  write: false,
  platform: 'node',
  logLevel: 'silent',
});

const {
  CLIPBOARD_PNG_NO_METADATA_ERROR,
  CLIPBOARD_NON_PNG_IMAGE_ERROR,
  extractClipboardFiles,
  resolveWorkflowClipboardPaste,
  resolveImageClipboardPaste,
  formatClipboardWorkflowImageError,
  fallbackImageFilename,
  isGenericClipboardFilename,
  isEditableTarget,
  isCoveredByOtherModal,
} = await import('data:text/javascript;base64,' + Buffer.from(bundled.outputFiles[0].text).toString('base64'));

function makeFile(name, type, size = 128, lastModified = 1700000000000) {
  return { name, type, size, lastModified };
}

test('extractClipboardFiles reads items, falls back to files, and deduplicates', () => {
  const png = makeFile('image.png', 'image/png', 512, 100);
  const fromItemsOnly = extractClipboardFiles({
    files: [],
    items: [
      { kind: 'string', type: 'text/plain', getAsFile: () => null },
      { kind: 'file', type: 'image/png', getAsFile: () => png },
    ],
  });
  assert.deepEqual(fromItemsOnly, [png]);

  const fromFilesOnly = extractClipboardFiles({
    files: [png],
    items: [],
  });
  assert.deepEqual(fromFilesOnly, [png]);

  const deduped = extractClipboardFiles({
    files: [png],
    items: [{ kind: 'file', type: 'image/png', getAsFile: () => png }],
  });
  assert.equal(deduped.length, 1);
  assert.equal(deduped[0], png);
});

test('resolveWorkflowClipboardPaste handles PNG/JSON files, URLs, JSON text, and editable guards', () => {
  const txt = makeFile('notes.txt', 'text/plain', 20, 1);
  const png = makeFile('comfy.png', 'image/png', 1024, 2);
  const jpg = makeFile('photo.jpg', 'image/jpeg', 2048, 3);

  // Prefers PNG/JSON over unrelated files
  assert.deepEqual(
    resolveWorkflowClipboardPaste({ files: [txt, png] }, { targetIsEditable: false }),
    { kind: 'file', file: png },
  );

  // Passes non-PNG image through so caller can give a clear PNG-only message
  assert.deepEqual(
    resolveWorkflowClipboardPaste({ items: [{ kind: 'file', type: 'image/jpeg', getAsFile: () => jpg }] }, { targetIsEditable: false }),
    { kind: 'file', file: jpg },
  );

  // Respects allowFileWhenEditable when focused in an input
  assert.deepEqual(
    resolveWorkflowClipboardPaste({ files: [png] }, { targetIsEditable: true, allowFileWhenEditable: false }),
    { kind: 'ignore' },
  );
  assert.deepEqual(
    resolveWorkflowClipboardPaste({ files: [png] }, { targetIsEditable: true, allowFileWhenEditable: true }),
    { kind: 'file', file: png },
  );

  // Recognizes single-line HTTPS URL and JSON objects when non-editable
  assert.deepEqual(
    resolveWorkflowClipboardPaste(
      { getData: () => '  https://example.com/workflow.png  ' },
      { targetIsEditable: false },
    ),
    { kind: 'url', url: 'https://example.com/workflow.png' },
  );
  assert.deepEqual(
    resolveWorkflowClipboardPaste(
      { getData: () => '{"nodes":[]}' },
      { targetIsEditable: false },
    ),
    { kind: 'json', text: '{"nodes":[]}' },
  );

  // Ignores text paste in editable inputs and unrelated plain text
  assert.deepEqual(
    resolveWorkflowClipboardPaste(
      { getData: () => '{"nodes":[]}' },
      { targetIsEditable: true },
    ),
    { kind: 'ignore' },
  );
  assert.deepEqual(
    resolveWorkflowClipboardPaste(
      { getData: () => 'just some random text' },
      { targetIsEditable: false },
    ),
    { kind: 'ignore' },
  );
});

test('resolveImageClipboardPaste supports screenshot items, extension fallback, URL paste, and editable guards', () => {
  const webpShot = makeFile('', 'image/webp', 4096, 10);
  const extOnly = makeFile('PixPin_capture.webp', '', 4096, 11);
  const jsonFile = makeFile('workflow.json', 'application/json', 200, 12);

  assert.deepEqual(
    resolveImageClipboardPaste({ items: [{ kind: 'file', type: 'image/webp', getAsFile: () => webpShot }] }),
    { kind: 'image', file: webpShot },
  );

  assert.deepEqual(
    resolveImageClipboardPaste({ files: [extOnly] }),
    { kind: 'image', file: extOnly },
  );

  // Non-image files are ignored
  assert.deepEqual(
    resolveImageClipboardPaste({ files: [jsonFile] }),
    { kind: 'ignore' },
  );

  // Image paste inside an editable field within the modal still succeeds when allowed
  assert.deepEqual(
    resolveImageClipboardPaste(
      { items: [{ kind: 'file', type: 'image/webp', getAsFile: () => webpShot }] },
      { targetIsEditable: true, allowFileWhenEditable: true },
    ),
    { kind: 'image', file: webpShot },
  );

  // Text URL paste works outside editable controls, ignored inside them
  assert.deepEqual(
    resolveImageClipboardPaste(
      { getData: () => 'https://cdn.example.com/pic.png' },
      { targetIsEditable: false },
    ),
    { kind: 'url', url: 'https://cdn.example.com/pic.png' },
  );
  assert.deepEqual(
    resolveImageClipboardPaste(
      { getData: () => 'https://cdn.example.com/pic.png' },
      { targetIsEditable: true },
    ),
    { kind: 'ignore' },
  );
});

test('formatClipboardWorkflowImageError maps pasted PNG errors to clear guidance', () => {
  const noMeta = new Error('没有找到 ComfyUI 元数据。图片可能被社交平台压缩或转码，请选择 PNG 原图');
  const nonPng = new Error('请选择 PNG 原图，不支持此文件格式');
  const other = new Error('图片不能超过 32 MiB');

  assert.equal(formatClipboardWorkflowImageError(noMeta, 'paste'), CLIPBOARD_PNG_NO_METADATA_ERROR);
  assert.equal(formatClipboardWorkflowImageError(nonPng, 'paste'), CLIPBOARD_NON_PNG_IMAGE_ERROR);
  assert.equal(formatClipboardWorkflowImageError(noMeta, 'drop'), null);
  assert.equal(formatClipboardWorkflowImageError(noMeta, 'picker'), null);
  assert.equal(formatClipboardWorkflowImageError(other, 'paste'), null);
});

test('fallbackImageFilename, isGenericClipboardFilename, and isEditableTarget behave accurately', () => {
  assert.equal(fallbackImageFilename('image/webp'), 'clipboard.webp');
  assert.equal(fallbackImageFilename('image/jpeg'), 'clipboard.jpg');
  assert.equal(fallbackImageFilename(''), 'clipboard.png');

  assert.equal(isGenericClipboardFilename(''), true);
  assert.equal(isGenericClipboardFilename('image.png'), true);
  assert.equal(isGenericClipboardFilename('PixPin_2026.webp'), false);

  assert.equal(isEditableTarget({ tagName: 'TEXTAREA' }), true);
  assert.equal(isEditableTarget({ tagName: 'INPUT', type: 'text' }), true);
  assert.equal(isEditableTarget({ tagName: 'INPUT', type: 'url' }), true);
  assert.equal(isEditableTarget({ tagName: 'INPUT', type: 'checkbox' }), false);
  assert.equal(isEditableTarget({ tagName: 'BUTTON' }), false);
  assert.equal(isEditableTarget({ tagName: 'SELECT' }), false);
  assert.equal(isEditableTarget({ tagName: 'DIV', isContentEditable: true }), true);
  assert.equal(isEditableTarget({ nodeType: 3, parentElement: { tagName: 'TEXTAREA' } }), true);
});

test('isCoveredByOtherModal distinguishes own host modal from foreign modals', () => {
  const prevDocument = globalThis.document;
  try {
    const insideDropzone = { id: 'img-dropzone' };
    const behindForm = { id: 'create-form' };
    const reverseDialog = {
      contains: (node) => node === insideDropzone,
    };
    globalThis.document = {
      querySelectorAll: () => [reverseDialog],
    };

    assert.equal(isCoveredByOtherModal(insideDropzone), false);
    assert.equal(isCoveredByOtherModal(behindForm), true);
    assert.equal(isCoveredByOtherModal(null), true);
  } finally {
    if (prevDocument === undefined) delete globalThis.document;
    else globalThis.document = prevDocument;
  }
});

test('WorkflowSourceDropzone and ImageSourceDropzone wire capture-phase window paste listeners', () => {
  const wfDropzone = fs.readFileSync(
    fileURLToPath(new URL('../src/components/WorkflowSourceDropzone.tsx', import.meta.url)),
    'utf8',
  );
  const imgDropzone = fs.readFileSync(
    fileURLToPath(new URL('../src/components/ImageSourceDropzone.tsx', import.meta.url)),
    'utf8',
  );
  const reverseModal = fs.readFileSync(
    fileURLToPath(new URL('../src/components/ImageReverseModal.tsx', import.meta.url)),
    'utf8',
  );

  assert.match(wfDropzone, /window\.addEventListener\('paste',\s*handleWindowPaste,\s*true\)/);
  assert.match(imgDropzone, /window\.addEventListener\('paste',\s*handleWindowPaste,\s*true\)/);
  assert.doesNotMatch(reverseModal, /onPaste=\{\(event\)/);
});

test('WorkflowSourceDropzone and ImageSourceDropzone provide quick URL clear action and wire onClearError', () => {
  const read = (rel) => fs.readFileSync(fileURLToPath(new URL(rel, import.meta.url)), 'utf8');
  const wfDropzone = read('../src/components/WorkflowSourceDropzone.tsx');
  const imgDropzone = read('../src/components/ImageSourceDropzone.tsx');
  const depInspector = read('../src/components/WorkflowDependencyInspector.tsx');
  const nativeModals = read('../src/components/NativeWorkflowModals.tsx');
  const apiBindPanel = read('../src/components/NativeWorkflowApiBindPanel.tsx');
  const reverseModal = read('../src/components/ImageReverseModal.tsx');
  const css = read('../src/gpu.module.css');

  for (const src of [wfDropzone, imgDropzone]) {
    assert.match(src, /className=\{styles\.depInlineUrlField\}/);
    assert.match(src, /className=\{styles\.depInlineUrlClear\}/);
    assert.match(src, /aria-label="清空链接"/);
    assert.match(src, /urlText\.length > 0 && !busy/);
    assert.match(src, /urlInputRef\.current\?\.focus\(\)/);
    assert.match(src, /onClearError\?\.\(\)/);
    assert.match(src, /e\.key === 'Escape' && urlText && !busy/);
  }

  // Paste JSON mode also supports quick clear
  assert.match(wfDropzone, /pasteText\.length > 0 && !busy/);
  assert.match(wfDropzone, /pasteInputRef\.current\?\.focus\(\)/);

  // Parent panels clear stale error messages when user clears URL/paste input
  assert.match(depInspector, /onClearError=\{\(\) => setError\(''\)\}/);
  assert.match(nativeModals, /onClearError=\{\(\) => setParseError\(''\)\}/);
  assert.match(apiBindPanel, /onClearError=\{\(\) => setError\(''\)\}/);
  assert.match(reverseModal, /onClearError=\{\(\) => setError\(''\)\}/);

  // Responsive layout & touch-friendly clear button styling
  assert.match(css, /\.wfImportUrlRow > \.depInlineUrlField\s*\{\s*flex:\s*1 1 220px;/);
  assert.match(css, /\.depInlineUrlField\s*\{/);
  assert.match(css, /\.depInlineUrlClear\s*\{/);
});
