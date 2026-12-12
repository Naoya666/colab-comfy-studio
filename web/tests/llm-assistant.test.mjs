import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { join } from 'node:path';

const webRoot = fileURLToPath(new URL('..', import.meta.url));
const read = (rel) => readFileSync(join(webRoot, rel), 'utf8');

test('JobsPage searches the full prompt history and clears only the confirmed IDs', () => {
  const jobs = read('src/pages/JobsPage.tsx');
  assert.match(jobs, /q: query\.trim\(\)/);
  assert.match(jobs, /include_summary: true/);
  assert.match(jobs, /loadLlmHistory\(nextOffset\)/);
  assert.match(jobs, /const ids = llmPage\?\.terminal_ids/);
  assert.match(jobs, /executeClearLlmHistory\(action\.ids\)/);
  assert.match(jobs, /clearLlmGenerations\(\{ generation_ids: ids \}\)/);
  assert.doesNotMatch(jobs, /clearLlmGenerations\(\{\}\)/);
});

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

test('NativeCreatePage and GalleryViewer integrate LLM assistant cleanly', () => {
  const createPage = read('src/pages/NativeCreatePage.tsx');
  const viewer = read('src/components/GalleryViewer.tsx');
  const drawer = read('src/components/LlmPromptAssistantDrawer.tsx');
  const presetEditor = read('src/components/LlmPresetEditorModal.tsx');

  assert.match(createPage, /AI 提示词助手/);
  assert.match(createPage, /<LlmPromptAssistantDrawer/);
  assert.match(viewer, /发给提示词助手/);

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

test('Rules of Hooks regression guard, ErrorBoundary, merged JobsPage prompts, mobile generate dock, and workflow cover lightbox', () => {
  const drawer = read('src/components/LlmPromptAssistantDrawer.tsx');
  const chart = read('src/components/CuBreakdownChart.tsx');
  const mainTsx = read('src/main.tsx');
  const jobs = read('src/pages/JobsPage.tsx');
  const createPage = read('src/pages/NativeCreatePage.tsx');
  const detailDrawer = read('src/components/NativeWorkflowDetailDrawer.tsx');
  const wfModals = read('src/components/NativeWorkflowModals.tsx');

  // No hook may appear after the early `if (!open) return null;` in LlmPromptAssistantDrawer
  const drawerEarlyReturn = drawer.indexOf('if (!open) return null;');
  assert.ok(drawerEarlyReturn > 0, 'expected early return in LlmPromptAssistantDrawer');
  assert.doesNotMatch(
    drawer.slice(drawerEarlyReturn),
    /^\s*(?:const\s+.*=\s*)?use(?:State|Effect|Memo|Callback|Ref|Context|Reducer|LayoutEffect)\s*\(/m,
    'LlmPromptAssistantDrawer must not call React hooks after `if (!open) return null;`',
  );

  // No hook may appear after `if (!buckets.length) return null;` in CuBreakdownChart
  const chartEarlyReturn = chart.indexOf('if (!buckets.length) return null;');
  assert.ok(chartEarlyReturn > 0, 'expected early return in CuBreakdownChart');
  assert.doesNotMatch(
    chart.slice(chartEarlyReturn),
    /^\s*(?:const\s+.*=\s*)?use(?:State|Effect|Memo|Callback|Ref|Context|Reducer|LayoutEffect)\s*\(/m,
    'CuBreakdownChart must not call React hooks after `if (!buckets.length) return null;`',
  );

  // Top-level ErrorBoundary protects against white-screen render crashes
  assert.match(mainTsx, /<ErrorBoundary>/);

  // JobsPage merges LLM prompt history into the "all" timeline while keeping cleanup isolated
  assert.match(jobs, /partitionTimelineEntries/);
  assert.match(jobs, /清理已结束提示词历史/);
  assert.match(jobs, /kind:\s*'llm'/);

  // Mobile floating generate dock on NativeCreatePage with clickable "启动原生" when offline
  assert.match(createPage, /styles\.mobileCreateDock/);
  assert.match(createPage, /启动原生/);

  // Workflow cover lightbox wired into detail drawer, metadata form, and create page current workflow card
  assert.match(detailDrawer, /<WorkflowCoverLightbox/);
  assert.match(wfModals, /<WorkflowCoverLightbox/);
  assert.match(createPage, /<WorkflowCoverLightbox/);
});

test('JobsPage compacts LLM prompt cards and routes full prompt details into the right-hand inspector drawer', () => {
  const jobs = read('src/pages/JobsPage.tsx');
  const app = read('src/App.tsx');
  const inspector = read('src/components/LlmGenerationInspector.tsx');
  const css = read('src/gpu.module.css');

  // Compact card layout with clamped instruction and positive prompt preview
  assert.match(jobs, /styles\.llmInstructionLine/);
  assert.match(jobs, /styles\.llmPromptSummary/);
  assert.match(jobs, /styles\.llmPromptPreview/);
  assert.match(jobs, /onLlmDetail\?: \(item: LlmGeneration\) => void/);
  assert.match(css, /\.llmInstructionLine\s*\{[\s\S]*?-webkit-line-clamp:\s*1;/);
  assert.match(css, /\.llmPromptPreview\s*\{[\s\S]*?-webkit-line-clamp:\s*3;/);

  // App wires LlmGenerationInspector inside the unified task detail drawer
  assert.match(app, /const LlmGenerationInspector = lazy/);
  assert.match(app, /<LlmGenerationInspector/);
  assert.match(app, /onLlmDetail=\{\(item\) => inspectLlm\(item\)\}/);
  assert.match(app, /selectedLlmId=\{llmDetail\?\.id\}/);

  // Inspector fetches full generation detail and supports lightbox, copy, thinking, and raw output
  assert.match(inspector, /getLlmGeneration\(generationId\)/);
  assert.match(inspector, /正向提示词/);
  assert.match(inspector, /负向提示词/);
  assert.match(inspector, /思考过程/);
  assert.match(inspector, /原始输出/);
});

test('LlmGenerationInspector apply-to-create wiring, JobsPage kind-scoped counts, G4 VRAM, and Fizgig port hint', () => {
  const inspector = read('src/components/LlmGenerationInspector.tsx');
  const app = read('src/App.tsx');
  const createPage = read('src/pages/NativeCreatePage.tsx');
  const jobs = read('src/pages/JobsPage.tsx');
  const trainGpu = read('src/components/TrainGpuSelection.tsx');
  const fizgigWizard = read('src/components/FizgigSetupWizard.tsx');

  // Apply-to-create handoff from LlmGenerationInspector -> App -> NativeCreatePage
  assert.match(inspector, /onApplyToCreate\?: \(item: LlmGeneration\) => void/);
  assert.match(inspector, /应用到关联工作流/);
  assert.match(inspector, /应用到创作页/);
  assert.match(app, /onApplyToCreate=\{\(item\) => \{/);
  assert.match(app, /llmApplyLaunch=\{llmApplyLaunch\}/);
  assert.match(createPage, /export interface LlmApplyToCreateRequest/);
  assert.match(createPage, /onConsumeLlmApplyLaunch\?\.\(\)/);

  // JobsPage scopes status pill counts by jobKind and deduplicates removedLlmEvent by seq
  assert.match(jobs, /kindScopedCounts/);
  assert.match(jobs, /lastHandledRemovedLlmSeqRef/);

  // G4 VRAM aligned to 96 GiB (RTX PRO 6000) and Fizgig port mode clarifies HTTP + Docker api.ports
  assert.match(trainGpu, /G4:\s*96/);
  assert.match(fizgigWizard, /api\.ports/);
});
