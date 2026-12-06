import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { build } from 'esbuild';

const webRoot = fileURLToPath(new URL('..', import.meta.url));

const bundled = await build({
  stdin: {
    contents: `
      export {
        IMAGE_ACTION_MODE_KEY,
        isReversibleImageMime,
        loadImageActionMode,
        saveImageActionMode,
        imageActionButtonLabel,
        manifestSupportsReferenceInput,
        evaluateReferenceWorkflowSupport,
      } from './src/lib/reference-action-prefs.ts';
      export {
        isUpscaleRefineWorkflow,
        pickPreferredUpscaleWorkflow,
        defaultPreserveOriginalImages,
        workflowTitle,
      } from './src/lib/workflow-copy.ts';
    `,
    resolveDir: webRoot,
    sourcefile: 'reference-action-prefs-entry.ts',
    loader: 'ts',
  },
  bundle: true,
  format: 'esm',
  write: false,
  platform: 'node',
  logLevel: 'silent',
});

const {
  IMAGE_ACTION_MODE_KEY,
  isReversibleImageMime,
  loadImageActionMode,
  saveImageActionMode,
  imageActionButtonLabel,
  manifestSupportsReferenceInput,
  evaluateReferenceWorkflowSupport,
  isUpscaleRefineWorkflow,
  pickPreferredUpscaleWorkflow,
  defaultPreserveOriginalImages,
  workflowTitle,
} = await import('data:text/javascript;base64,' + Buffer.from(bundled.outputFiles[0].text).toString('base64'));

function createMemoryStorage(initial = {}) {
  const map = new Map(Object.entries(initial));
  return {
    getItem: (k) => (map.has(k) ? map.get(k) : null),
    setItem: (k, v) => { map.set(k, String(v)); },
  };
}

test('isReversibleImageMime accepts supported image formats and rejects videos/others', () => {
  for (const mime of ['image/png', 'image/jpeg', 'image/webp', 'image/gif', 'image/bmp', 'IMAGE/PNG']) {
    assert.equal(isReversibleImageMime(mime), true);
  }
  for (const mime of ['video/mp4', 'video/webm', 'audio/wav', 'application/json', '', undefined, null]) {
    assert.equal(isReversibleImageMime(mime), false);
  }
});

test('image action mode preference persists reference/reverse choice and falls back safely', () => {
  const storage = createMemoryStorage();
  assert.equal(loadImageActionMode(storage), 'reference');
  assert.equal(imageActionButtonLabel('reference'), '用作参考图');
  assert.equal(imageActionButtonLabel('reverse'), '用作反推图');
  assert.equal(imageActionButtonLabel('reference', { busy: true }), '导入中…');
  assert.equal(imageActionButtonLabel('reverse', { busy: true }), '准备反推…');

  saveImageActionMode('reverse', storage);
  assert.equal(storage.getItem(IMAGE_ACTION_MODE_KEY), 'reverse');
  assert.equal(loadImageActionMode(storage), 'reverse');

  saveImageActionMode('reference', storage);
  assert.equal(loadImageActionMode(storage), 'reference');

  assert.equal(loadImageActionMode(createMemoryStorage({ [IMAGE_ACTION_MODE_KEY]: 'unknown' })), 'reference');
  const brokenStorage = {
    getItem() { throw new Error('blocked'); },
    setItem() { throw new Error('blocked'); },
  };
  assert.equal(loadImageActionMode(brokenStorage), 'reference');
  assert.doesNotThrow(() => saveImageActionMode('reverse', brokenStorage));
});

test('evaluateReferenceWorkflowSupport warns clearly when workflow is missing, loading, or lacks image input', () => {
  const noWf = evaluateReferenceWorkflowSupport(null, null);
  assert.equal(noWf.supported, false);
  assert.equal(noWf.reason, 'no_workflow');
  assert.match(noWf.message, /未选择创作工作流/);

  const t2iWorkflow = {
    workflow_key: 'moss-image-sft-t2i',
    workflow_version: '1.0.0',
    manifest: {
      title: 'MOSS-Image SFT 文生图',
      parameters: {
        prompt: { type: 'string', label: '提示词' },
        width: { type: 'integer', label: '宽' },
      },
    },
  };
  const loadingWf = evaluateReferenceWorkflowSupport({ workflow_key: 'custom-wf', workflow_version: '1.0.0' }, null);
  assert.equal(loadingWf.supported, false);
  assert.equal(loadingWf.reason, 'manifest_loading');

  const unsupported = evaluateReferenceWorkflowSupport(t2iWorkflow, t2iWorkflow.manifest);
  assert.equal(unsupported.supported, false);
  assert.equal(unsupported.reason, 'unsupported_workflow');
  assert.match(unsupported.message, /不支持图片输入/);
  assert.match(unsupported.message, /用作反推图/);

  const i2vManifest = {
    title: 'MiniMax H3 图生视频',
    parameters: {
      first_frame: { type: 'image', label: '首帧图', required: true },
      prompt: { type: 'string', label: '提示词' },
    },
  };
  assert.equal(manifestSupportsReferenceInput(i2vManifest), true);
  assert.deepEqual(evaluateReferenceWorkflowSupport({ workflow_key: 'minimax-h3-i2v', workflow_version: '1.1.0', manifest: i2vManifest }, i2vManifest), { supported: true });

  const declaredAssetsManifest = {
    assets: { optional: ['reference'] },
    parameters: { prompt: { type: 'string' } },
  };
  assert.equal(manifestSupportsReferenceInput(declaredAssetsManifest), true);
});

test('UI components wire split reference/reverse button, warning toast, and direct reverse auto-staging', () => {
  const splitButton = readFileSync(join(webRoot, 'src/components/ImageActionSplitButton.tsx'), 'utf8');
  const viewer = readFileSync(join(webRoot, 'src/components/GalleryViewer.tsx'), 'utf8');
  const createResults = readFileSync(join(webRoot, 'src/components/CreateResults.tsx'), 'utf8');
  const reverseModal = readFileSync(join(webRoot, 'src/components/ImageReverseModal.tsx'), 'utf8');
  const feedback = readFileSync(join(webRoot, 'src/components/Feedback.tsx'), 'utf8');
  const app = readFileSync(join(webRoot, 'src/App.tsx'), 'utf8');

  assert.match(splitButton, /role="menu"/);
  assert.match(splitButton, /role="menuitemradio"/);
  assert.match(splitButton, /用作参考图/);
  assert.match(splitButton, /送去超分\/精修/);
  assert.match(splitButton, /用作反推图/);
  assert.match(splitButton, /addEventListener\('pointerdown'/);
  assert.match(splitButton, /event\.key === 'Escape'/);

  const viewerMatches = viewer.match(/<ImageActionSplitButton\b/g) || [];
  assert.equal(viewerMatches.length, 2, 'GalleryViewer should render ImageActionSplitButton for both studio and native items');
  assert.match(createResults, /<ImageActionSplitButton\b/);
  assert.match(reverseModal, /initialSource\?: ReverseLaunchSource \| null/);
  assert.match(reverseModal, /expected_space_url: target\.space_url/);
  assert.match(reverseModal, /cause\.code === 'HF_SPACE_TARGET_CHANGED'/);
  assert.match(feedback, /tone: 'info' \| 'success' \| 'warning' \| 'error'/);
  assert.match(app, /evaluateReferenceWorkflowSupport/);
  assert.match(app, /pushToast\(support\.message, 'warning'\)/);

  const createPage = readFileSync(join(webRoot, 'src/pages/CreatePage.tsx'), 'utf8');
  assert.match(createPage, /原图直传（不压缩）/);
  assert.match(app, /hasImageInputs && preserveOriginalImages !== undefined/);
});

test('upscale quick action mode, workflow picker, and lossless original defaults behave cleanly', () => {
  const storage = createMemoryStorage();
  saveImageActionMode('upscale', storage);
  assert.equal(loadImageActionMode(storage), 'upscale');
  assert.equal(imageActionButtonLabel('upscale'), '送去超分/精修');
  assert.equal(imageActionButtonLabel('upscale', { busy: true }), '准备超分…');

  const workflows = [
    { id: 'wf-t2i', workflow_key: 'moss-image-sft-t2i', state: 'published', active: true },
    { id: 'wf-upscale-draft', workflow_key: 'upscale-fast', state: 'draft', active: false },
    { id: 'wf-moss-ref', workflow_key: 'moss-image-refine', state: 'published', active: true },
    { id: 'wf-seedvr2', workflow_key: 'seedvr2-upscale', state: 'published', active: true },
  ];
  assert.equal(isUpscaleRefineWorkflow(workflows[0]), false);
  assert.equal(isUpscaleRefineWorkflow(workflows[1]), true);
  assert.equal(workflowTitle({ workflow_key: 'upscale-fast' }), '极速像素超分');
  assert.equal(workflowTitle({ workflow_key: 'moss-image-refine' }), 'MOSS AI 超分精修');
  assert.equal(workflowTitle({ workflow_key: 'seedvr2-upscale' }), 'SeedVR2 扩散超分修复');

  assert.equal(pickPreferredUpscaleWorkflow(workflows, workflows[0])?.id, 'wf-moss-ref');
  assert.equal(pickPreferredUpscaleWorkflow(workflows, workflows[3])?.id, 'wf-seedvr2');
  assert.equal(pickPreferredUpscaleWorkflow([workflows[0], workflows[1]], workflows[0]), null);

  assert.equal(defaultPreserveOriginalImages({ parameters: { image: { type: 'image', preserve_original: true } } }), true);
  assert.equal(defaultPreserveOriginalImages({ parameters: { ref: { type: 'image' } } }), false);
  assert.equal(defaultPreserveOriginalImages({ parameters: { ref_1: { type: 'image', max_edge: 768 } } }), false);
  assert.equal(defaultPreserveOriginalImages({ parameters: { prompt: { type: 'string' } } }), false);
  const mixed = { parameters: { first: { type: 'image', preserve_original: true }, second: { type: 'image' } } };
  assert.equal(defaultPreserveOriginalImages(mixed), false);
  const video = JSON.parse(readFileSync(join(webRoot, '../api/app/gpu/templates/builtin/minimax-h3-i2v-1.1.0.json'), 'utf8'));
  assert.equal(defaultPreserveOriginalImages(video.manifest), false);
});
