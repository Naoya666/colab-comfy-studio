import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { join } from 'node:path';

const webRoot = fileURLToPath(new URL('..', import.meta.url));
const read = (rel) => readFileSync(join(webRoot, rel), 'utf8');

test('LlmApiSettings is wired into SettingsPage integrations section with separated models/test actions', () => {
  const settings = read('src/pages/SettingsPage.tsx');
  const llmSettings = read('src/components/LlmApiSettings.tsx');

  assert.match(settings, /import \{ LlmApiSettings \} from '\.\.\/components\/LlmApiSettings'/);
  assert.match(settings, /<LlmApiSettings canEdit=\{canEditGuard\} \/>/);

  assert.match(llmSettings, /拉取模型列表/);
  assert.match(llmSettings, /测试当前模型/);
  assert.match(llmSettings, /clear_api_key/);
  assert.match(llmSettings, /LLM 渠道|OpenAI 兼容渠道/);
  assert.match(llmSettings, /1344px/);
});

test('CreatePage, CreateResults, GalleryViewer, and WorkflowMetadataEditor integrate LLM assistant cleanly', () => {
  const createPage = read('src/pages/CreatePage.tsx');
  const createResults = read('src/components/CreateResults.tsx');
  const viewer = read('src/components/GalleryViewer.tsx');
  const wfEditor = read('src/components/WorkflowMetadataEditor.tsx');
  const drawer = read('src/components/LlmPromptAssistantDrawer.tsx');
  const presetEditor = read('src/components/LlmPresetEditorModal.tsx');

  assert.match(createPage, /AI 助手/);
  assert.match(createPage, /<LlmPromptAssistantDrawer/);
  assert.match(createResults, /发给提示词助手/);
  assert.match(viewer, /发给提示词助手/);
  assert.match(wfEditor, /llm_prompt_notes/);

  // Drawer target confirmation, follow-up drafts, and SSE replay
  assert.match(drawer, /expected_provider_id/);
  assert.match(drawer, /expected_provider_version/);
  assert.match(drawer, /expected_target/);
  assert.match(drawer, /expected_model/);
  assert.match(drawer, /draft_positive/);
  assert.match(drawer, /基于此结果微调/);
  assert.match(drawer, /subscribeLlmGenerationStream/);

  // Preset editor supports SillyTavern-style blocks, Dry-Run, Import/Export
  assert.match(presetEditor, /Dry-Run 预览/);
  assert.match(presetEditor, /导入 JSON/);
  assert.match(presetEditor, /导出 JSON/);
  assert.match(presetEditor, /复制为自定义魔改/);
});

test('ImageReverseModal adds LLM Vision API source with 1344px cap notice, thinking and usage display', () => {
  const modal = read('src/components/ImageReverseModal.tsx');

  assert.match(modal, /LLM 视觉 API（免 GPU）/);
  assert.match(modal, /llm-api-vision/);
  assert.match(modal, /反推输入最高/);
  assert.match(modal, /expected_provider_version/);
  assert.match(modal, /思考过程/);
  assert.match(modal, /Token 用量/);
});

test('JobsPage adds dedicated prompts tab and LocalStorageGovernance includes llm_thumbs and llm_history', () => {
  const jobs = read('src/pages/JobsPage.tsx');
  const storage = read('src/components/LocalStorageGovernance.tsx');

  assert.match(jobs, /\['prompts',\s*'提示词'\]/);
  assert.match(jobs, /listLlmGenerations/);
  assert.match(jobs, /clearLlmGenerations/);

  assert.match(storage, /llm_thumbs:/);
  assert.match(storage, /llm_history:/);
  assert.match(storage, /清理助手缩略图/);
  assert.match(storage, /清理提示词历史/);
});

test('subscribeLlmGenerationStream bounds non-terminal clean EOF reconnects with non-zero backoff', async () => {
  const { build } = await import('esbuild');
  const compiled = await build({
    entryPoints: [join(webRoot, 'src/lib/llm-api.ts')],
    bundle: true,
    write: false,
    format: 'cjs',
    target: 'es2022',
    define: { 'import.meta.env.VITE_API_BASE_URL': '""' },
  });

  const delays = [];
  let fetchCount = 0;
  let connectionErrors = 0;
  const origWindow = globalThis.window;
  const origFetch = globalThis.fetch;
  const origSessionStorage = globalThis.sessionStorage;

  try {
    globalThis.sessionStorage = {
      getItem() { return ''; },
      setItem() {},
      removeItem() {},
    };
    globalThis.window = {
      setTimeout(fn, ms) {
        delays.push(ms);
        return setTimeout(fn, 1);
      },
      clearTimeout,
      dispatchEvent() {},
    };
    globalThis.fetch = async () => {
      fetchCount += 1;
      const stream = new ReadableStream({
        start(controller) {
          controller.close();
        },
      });
      return new Response(stream, {
        status: 200,
        headers: { 'content-type': 'text/event-stream' },
      });
    };

    const mod = { exports: {} };
    new Function('require', 'module', 'exports', compiled.outputFiles[0].text)(
      () => { throw new Error('unexpected require'); },
      mod,
      mod.exports,
    );

    await new Promise((resolve) => {
      mod.exports.subscribeLlmGenerationStream(
        'llmg_test_eof',
        {
          onSnapshot() {},
          onThinkingDelta() {},
          onContentDelta() {},
          onTerminal() {},
          onConnectionError() {
            connectionErrors += 1;
            resolve();
          },
        },
        { maxReconnects: 2 },
      );
    });

    assert.equal(fetchCount, 3);
    assert.equal(connectionErrors, 1);
    assert.deepEqual(delays, [400, 800]);
  } finally {
    globalThis.window = origWindow;
    globalThis.fetch = origFetch;
    globalThis.sessionStorage = origSessionStorage;
  }
});

test('LLM assistant drawer, preset editor, and provider modal use valid theme tokens and dialog classes', () => {
  const llmCss = read('src/components/LlmAssistant.module.css');
  const globalCss = read('src/styles.css');
  const gpuCss = read('src/gpu.module.css');
  const llmSettings = read('src/components/LlmApiSettings.tsx');
  const drawer = read('src/components/LlmPromptAssistantDrawer.tsx');
  const presetEditor = read('src/components/LlmPresetEditorModal.tsx');

  // Theme tokens must match styles.css (:root / light / dark) rather than undefined dark fallbacks
  for (const undefinedToken of ['--bg-elevated', '--surface', '--surface-2', '--border', '--accent']) {
    assert.doesNotMatch(llmCss, new RegExp(`var\\(${undefinedToken}\\b`), `unexpected undefined CSS token ${undefinedToken}`);
  }
  assert.match(llmCss, /background:\s*var\(--bg\)/);
  assert.match(llmCss, /background:\s*var\(--card\)/);
  assert.match(llmCss, /background:\s*var\(--overlay\)/);
  assert.match(llmCss, /color:\s*var\(--text\)/);

  // Provider editor dialog must reference existing styles.dialog (not undefined styles.dialogCard)
  assert.doesNotMatch(llmSettings, /styles\.dialogCard/);
  assert.match(llmSettings, /className=\{styles\.dialog\}/);
  assert.match(gpuCss, /^\.dialog\s*\{/m);
  assert.match(llmSettings, /createPortal\(/);
  assert.match(llmSettings, /useBodyScrollLock\(/);

  // Drawer and preset editor portal to document.body, lock body scroll, and don't nest modal inside drawerBackdrop
  assert.match(drawer, /createPortal\(/);
  assert.match(drawer, /useBodyScrollLock\(/);
  assert.match(presetEditor, /createPortal\(/);
  assert.match(presetEditor, /useBodyScrollLock\(/);
  const portalIdx = drawer.indexOf('createPortal(drawerNode');
  const editorIdx = drawer.indexOf('<LlmPresetEditorModal');
  assert.ok(portalIdx > 0 && editorIdx > portalIdx, 'LlmPresetEditorModal should render as a sibling outside drawerBackdrop');

  // Global status variants used by LLM UI exist in styles.css
  assert.match(globalCss, /\.status\.warn\b/);
  assert.match(globalCss, /\.status\.ok\b/);
});
