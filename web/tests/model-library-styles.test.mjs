import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { basename, dirname, join, resolve } from 'node:path';
import { test } from 'node:test';
import { fileURLToPath } from 'node:url';
import { build } from 'esbuild';
import { JSDOM } from 'jsdom';

const webRoot = fileURLToPath(new URL('..', import.meta.url));
const dom = new JSDOM('<div id="root"></div>', { url: 'https://example.invalid/', pretendToBeVisual: true });
Object.assign(globalThis, {
  window: dom.window,
  document: dom.window.document,
  localStorage: dom.window.localStorage,
  sessionStorage: dom.window.sessionStorage,
  HTMLElement: dom.window.HTMLElement,
  HTMLInputElement: dom.window.HTMLInputElement,
  Node: dom.window.Node,
  Event: dom.window.Event,
  MouseEvent: dom.window.MouseEvent,
  KeyboardEvent: dom.window.KeyboardEvent,
  CustomEvent: dom.window.CustomEvent,
  getComputedStyle: dom.window.getComputedStyle.bind(dom.window),
  requestAnimationFrame: (cb) => setTimeout(cb, 0),
  cancelAnimationFrame: (id) => clearTimeout(id),
  IS_REACT_ACT_ENVIRONMENT: true,
});

function extractCssClasses(cssText) {
  const withoutComments = cssText.replace(/\/\*[\s\S]*?\*\//g, '');
  const classes = new Set();
  for (const match of withoutComments.matchAll(/\.([a-zA-Z_][a-zA-Z0-9_-]*)/g)) {
    classes.add(match[1]);
  }
  return classes;
}

function collectImportedCssModules(tsxRelPath) {
  const absTsx = join(webRoot, tsxRelPath);
  const src = readFileSync(absTsx, 'utf8');
  const files = [];
  for (const match of src.matchAll(/import\s+\w+\s+from\s+['"]([^'"]+\.module\.css)['"]/g)) {
    files.push(resolve(dirname(absTsx), match[1]));
  }
  return files;
}

const cssModulePlugin = {
  name: 'strict-css-modules',
  setup(build) {
    build.onLoad({ filter: /\.module\.css$/ }, (args) => {
      const cssText = readFileSync(args.path, 'utf8');
      const prefix = basename(args.path, '.module.css');
      const mapping = {};
      for (const cls of extractCssClasses(cssText)) {
        mapping[cls] = `${prefix}__${cls}`;
      }
      return {
        contents: `export default ${JSON.stringify(mapping)};`,
        loader: 'js',
      };
    });
  },
};

const { createRoot } = await import('react-dom/client');
const { createElement, act } = await import('react');

const compiled = await build({
  stdin: {
    contents: `
      export { ModelLibraryPage } from './src/pages/ModelLibraryPage';
      export { ModelAddDialog } from './src/components/ModelAddDialog';
      export { ModelDetailDrawer } from './src/components/ModelDetailDrawer';
      export { ModelLibrarySettingsDialog } from './src/components/ModelLibrarySettings';
    `,
    resolveDir: webRoot,
    sourcefile: 'r2c-model-library-entry.ts',
    loader: 'ts',
  },
  write: false,
  bundle: true,
  platform: 'node',
  jsx: 'automatic',
  outfile: 'r2c-model-library.cjs',
  external: ['react', 'react-dom', 'lucide-react'],
  plugins: [cssModulePlugin],
  loader: { '.css': 'empty' },
  define: { 'import.meta.env.VITE_API_BASE_URL': '""' },
});

const requireFromHere = createRequire(import.meta.url);
const iconProxy = new Proxy({}, {
  get: (_target, prop) => {
    if (prop === '__esModule') return true;
    return () => null;
  },
});
const mod = { exports: {} };
new Function('require', 'module', 'exports', compiled.outputFiles[0].text)(
  (spec) => (spec === 'lucide-react' ? iconProxy : requireFromHere(spec)),
  mod,
  mod.exports,
);
const {
  ModelLibraryPage,
  ModelAddDialog,
  ModelDetailDrawer,
  ModelLibrarySettingsDialog,
} = mod.exports;

function hasModuleClass(el, className) {
  if (!el || typeof el.className !== 'string') return false;
  return el.className.split(/\s+/).some((tok) => tok === className || tok.endsWith(`__${className}`));
}

function queryByModuleClass(rootEl, className) {
  for (const el of rootEl.querySelectorAll('[class]')) {
    if (hasModuleClass(el, className)) return el;
  }
  return null;
}

function assertNoUndefinedClassTokens(rootEl, label) {
  for (const el of rootEl.querySelectorAll('[class]')) {
    const cls = typeof el.className === 'string' ? el.className : '';
    assert.ok(
      !cls.split(/\s+/).includes('undefined'),
      `${label}: element <${el.tagName.toLowerCase()}> has undefined className token: "${cls}"`,
    );
  }
}

function makeJsonResponse(data, status = 200) {
  return {
    ok: status >= 200 && status < 300,
    status,
    headers: { get: () => 'application/json' },
    json: async () => data,
    text: async () => JSON.stringify(data),
  };
}

const SAMPLE_MODELS = [
  {
    id: 'mdl_01',
    display_name: 'Illustrious XL v1.0',
    filename: 'illustrious_xl_v1.safetensors',
    relative_path: 'checkpoints/illustrious_xl_v1.safetensors',
    model_type: 'checkpoints',
    architecture: 'sdxl',
    size: 6_938_000_000,
    state: 'ready',
    sha256: 'abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789',
    reference_count: 2,
    reference_state: 'referenced',
    created_at: '2026-10-01T12:00:00Z',
    updated_at: '2026-10-01T12:00:00Z',
    tags: ['anime', 'sdxl'],
    trigger_words: ['masterpiece'],
  },
  {
    id: 'mdl_02',
    display_name: 'Detailer LoRA',
    filename: 'detailer_lora.safetensors',
    relative_path: 'loras/detailer_lora.safetensors',
    model_type: 'loras',
    architecture: 'sdxl',
    size: 144_000_000,
    state: 'remote_only',
    reference_count: 0,
    reference_state: 'unreferenced',
    created_at: '2026-10-02T12:00:00Z',
    updated_at: '2026-10-02T12:00:00Z',
  },
];

function installModelLibraryFetchMock(t) {
  const prevFetch = globalThis.fetch;
  globalThis.fetch = async (input) => {
    const url = String(input);
    if (url.includes('/api/gpu/model-library/settings/sources')) {
      return makeJsonResponse({
        sources: {
          civitai: { configured: true, env_configured: false, hint: 'civ***' },
          huggingface: { configured: false, env_configured: false, hint: '' },
        },
      });
    }
    if (url.includes('/api/gpu/model-library/settings/storage')) {
      return makeJsonResponse({
        configured: false,
        active_account_id: 'acc-1',
        effective_account_id: 'acc-1',
        effective_email: 'owner@example.com',
        accounts: [{ id: 'acc-1', email: 'owner@example.com', label: 'Primary', is_primary: true }],
      });
    }
    if (url.includes('/api/gpu/model-library/transfer-settings') || url.includes('/api/gpu/model-library/settings/transfer')) {
      return makeJsonResponse({
        mode: 'colab_cpu',
        small_file_filter_enabled: true,
        small_file_threshold_mb: 1024,
        account_id: null,
        account_selection_strategy: 'smart',
      });
    }
    if (url.includes('/api/gpu/model-library/transfer-instance')) {
      return makeJsonResponse({
        instance: {
          instance_id: 'inst_cpu_1',
          account_id: 'acc-1',
          account_alias: 'Primary',
          state: 'retained_idle',
          idle_deadline_at: Math.floor(Date.now() / 1000) + 600,
        },
      });
    }
    if (url.includes('/api/gpu/model-library/tasks')) {
      return makeJsonResponse([]);
    }
    if (url.includes('/api/gpu/model-library/mdl_01')) {
      return makeJsonResponse({
        ...SAMPLE_MODELS[0],
        references: [{ workflow_id: 'wf_hero', path: 'studio/hero.json', source: 'drive' }],
        archived_references: [],
      });
    }
    if (url.includes('/api/gpu/model-library')) {
      return makeJsonResponse({
        items: SAMPLE_MODELS,
        types: { checkpoints: '主模型', loras: 'LoRA', vae: 'VAE' },
        statistics: {
          count: SAMPLE_MODELS.length,
          remote_only_count: 1,
          bytes: SAMPLE_MODELS.reduce((sum, m) => sum + (m.size || 0), 0),
          by_type: {
            checkpoints: { count: 1, bytes: SAMPLE_MODELS[0].size },
            loras: { count: 1, bytes: SAMPLE_MODELS[1].size },
          },
        },
      });
    }
    return makeJsonResponse({});
  };
  t.after(() => {
    globalThis.fetch = prevFetch;
  });
}

async function flushUi() {
  for (let i = 0; i < 6; i += 1) {
    await act(async () => {
      await new Promise((r) => setTimeout(r, 0));
    });
  }
}

test('ModelLibraryPage mounts with resolved CSS classes, selection batch bar, row menu, and bulk delete preview scroll list', async (t) => {
  installModelLibraryFetchMock(t);
  const host = document.createElement('div');
  document.body.appendChild(host);
  const root = createRoot(host);
  t.after(async () => {
    await act(async () => root.unmount());
    host.remove();
  });

  await act(async () => {
    root.render(createElement(ModelLibraryPage, { accounts: [{ id: 'acc-1', email: 'owner@example.com' }] }));
  });
  await flushUi();

  assertNoUndefinedClassTokens(host, 'ModelLibraryPage');
  assert.ok(queryByModuleClass(host, 'modelInventoryCard'), 'should render modelInventoryCard');
  assert.ok(queryByModuleClass(host, 'modelToolbar'), 'should render modelToolbar');
  assert.ok(queryByModuleClass(host, 'modelSearchBox'), 'should render modelSearchBox');
  assert.ok(queryByModuleClass(host, 'modelTable'), 'should render modelTable');
  assert.ok(queryByModuleClass(host, 'modelTableHead'), 'should render modelTableHead');
  assert.ok(queryByModuleClass(host, 'modelRow'), 'should render modelRow');
  assert.ok(queryByModuleClass(host, 'modelTransferBanner'), 'should render modelTransferBanner');

  // Open row action menu popover
  const menuBtn = host.querySelector('button[aria-label*="更多操作"]');
  assert.ok(menuBtn, 'row menu button should exist');
  await act(async () => {
    menuBtn.click();
  });
  assert.ok(queryByModuleClass(host, 'rowMenuPopover'), 'rowMenuPopover should open');
  assertNoUndefinedClassTokens(host, 'ModelLibraryPage with rowMenuPopover');

  // Select a row -> batch bar appears -> click batch delete -> scrollable preview modal opens
  const rowCheck = host.querySelector('input[type="checkbox"][aria-label*="选择"]');
  assert.ok(rowCheck, 'row checkbox should exist');
  await act(async () => {
    rowCheck.click();
  });
  assert.ok(queryByModuleClass(host, 'modelBatchBar'), 'modelBatchBar should appear when a row is selected');
  assert.ok(queryByModuleClass(host, 'modelBatchBytes'), 'modelBatchBytes should render');

  const removeIdxBtn = Array.from(host.querySelectorAll('button')).find((b) => b.textContent?.includes('移除索引'));
  assert.ok(removeIdxBtn, 'batch remove index button should exist');
  await act(async () => {
    removeIdxBtn.click();
  });
  assert.ok(queryByModuleClass(document.body, 'batchPreviewList'), 'batchPreviewList scroll container should render in confirm dialog');
  assert.ok(queryByModuleClass(document.body, 'batchPreviewItem'), 'batchPreviewItem should render');
  assertNoUndefinedClassTokens(document.body, 'ModelLibraryPage with batch preview modal');
});

test('ModelAddDialog renders shared dialog + dedicated modelAddDialog classes and toggles body scroll lock', async (t) => {
  installModelLibraryFetchMock(t);
  const host = document.createElement('div');
  document.body.appendChild(host);
  const root = createRoot(host);
  t.after(async () => {
    await act(async () => root.unmount());
    host.remove();
  });

  await act(async () => {
    root.render(
      createElement(ModelAddDialog, {
        open: true,
        availableTypes: ['checkpoints', 'loras'],
        models: SAMPLE_MODELS,
        onClose: () => {},
        onAdded: async () => {},
        onLocateModel: () => {},
      }),
    );
  });
  await flushUi();

  assertNoUndefinedClassTokens(host, 'ModelAddDialog');
  const dialog = host.querySelector('[role="dialog"]');
  assert.ok(dialog, 'ModelAddDialog should render role="dialog"');
  assert.ok(hasModuleClass(dialog, 'dialog'), 'ModelAddDialog must keep shared dialog class');
  assert.ok(hasModuleClass(dialog, 'modelAddDialog'), 'ModelAddDialog must apply dedicated modelAddDialog class');
  assert.ok(queryByModuleClass(host, 'dialogBackdrop'), 'ModelAddDialog must keep shared dialogBackdrop class');
  assert.ok(queryByModuleClass(host, 'modelAddPrimaryGrid'), 'ModelAddDialog must render modelAddPrimaryGrid');
  assert.equal(document.documentElement.dataset.modalOpen, 'true', 'body scroll lock should activate while open');

  await act(async () => {
    root.render(
      createElement(ModelAddDialog, {
        open: false,
        availableTypes: ['checkpoints', 'loras'],
        models: SAMPLE_MODELS,
        onClose: () => {},
        onAdded: async () => {},
        onLocateModel: () => {},
      }),
    );
  });
  assert.equal(document.documentElement.dataset.modalOpen, undefined, 'body scroll lock should release on close');
});

test('ModelDetailDrawer renders shared drawer shell + dedicated drawer sections and toggles body scroll lock', async (t) => {
  installModelLibraryFetchMock(t);
  const host = document.createElement('div');
  document.body.appendChild(host);
  const root = createRoot(host);
  t.after(async () => {
    await act(async () => root.unmount());
    host.remove();
  });

  await act(async () => {
    root.render(
      createElement(ModelDetailDrawer, {
        model: SAMPLE_MODELS[0],
        categorySlot: 0,
        hasPrev: false,
        hasNext: true,
        onPrev: () => {},
        onNext: () => {},
        onClose: () => {},
        onRefresh: async () => {},
        onProgress: () => {},
      }),
    );
  });
  await flushUi();

  assertNoUndefinedClassTokens(host, 'ModelDetailDrawer');
  assert.ok(queryByModuleClass(host, 'drawerBackdrop'), 'should keep shared drawerBackdrop');
  assert.ok(queryByModuleClass(host, 'drawer'), 'should keep shared drawer');
  assert.ok(queryByModuleClass(host, 'drawerHeader'), 'should keep shared drawerHeader');
  assert.ok(queryByModuleClass(host, 'drawerBody'), 'should keep shared drawerBody scroll container');
  assert.ok(queryByModuleClass(host, 'drawerQuickBar'), 'should render dedicated drawerQuickBar');
  assert.ok(queryByModuleClass(host, 'drawerSection'), 'should render dedicated drawerSection');
  assert.ok(queryByModuleClass(host, 'drawerDangerSection'), 'should render dedicated drawerDangerSection');
  assert.ok(queryByModuleClass(host, 'monoInline'), 'should render dedicated monoInline');
  assert.equal(document.documentElement.dataset.modalOpen, 'true', 'body scroll lock should activate while drawer is open');

  await act(async () => {
    root.render(
      createElement(ModelDetailDrawer, {
        model: null,
        categorySlot: 0,
        hasPrev: false,
        hasNext: false,
        onPrev: () => {},
        onNext: () => {},
        onClose: () => {},
        onRefresh: async () => {},
        onProgress: () => {},
      }),
    );
  });
  assert.equal(document.documentElement.dataset.modalOpen, undefined, 'body scroll lock should release when drawer closes');
});

test('ModelLibrarySettingsDialog renders shared dialog + dedicated settings classes and toggles body scroll lock', async (t) => {
  installModelLibraryFetchMock(t);
  const host = document.createElement('div');
  document.body.appendChild(host);
  const root = createRoot(host);
  t.after(async () => {
    await act(async () => root.unmount());
    host.remove();
  });

  await act(async () => {
    root.render(
      createElement(ModelLibrarySettingsDialog, {
        open: true,
        accounts: [{ id: 'acc-1', email: 'owner@example.com' }],
        onClose: () => {},
      }),
    );
  });
  await flushUi();

  assertNoUndefinedClassTokens(host, 'ModelLibrarySettingsDialog');
  const dialog = host.querySelector('[role="dialog"]');
  assert.ok(dialog, 'ModelLibrarySettingsDialog should render role="dialog"');
  assert.ok(hasModuleClass(dialog, 'dialog'), 'must keep shared dialog class');
  assert.ok(hasModuleClass(dialog, 'modelSettingsDialog'), 'must apply dedicated modelSettingsDialog class');
  assert.ok(queryByModuleClass(host, 'modelSettingsSection'), 'must render modelSettingsSection');
  assert.ok(queryByModuleClass(host, 'modelSettingsSectionHead'), 'must render modelSettingsSectionHead');
  assert.ok(queryByModuleClass(host, 'modelSourceList'), 'must render modelSourceList');
  assert.equal(document.documentElement.dataset.modalOpen, 'true', 'body scroll lock should activate while open');

  await act(async () => {
    root.render(
      createElement(ModelLibrarySettingsDialog, {
        open: false,
        accounts: [{ id: 'acc-1', email: 'owner@example.com' }],
        onClose: () => {},
      }),
    );
  });
  assert.equal(document.documentElement.dataset.modalOpen, undefined, 'body scroll lock should release on close');
});

test('ModelLibrary imported stylesheets preserve responsive media queries, scroll containers, and shared overlay containment', () => {
  const pageCss = collectImportedCssModules('src/pages/ModelLibraryPage.tsx')
    .map((f) => readFileSync(f, 'utf8'))
    .join('\n');
  const addCss = collectImportedCssModules('src/components/ModelAddDialog.tsx')
    .map((f) => readFileSync(f, 'utf8'))
    .join('\n');
  const drawerCss = collectImportedCssModules('src/components/ModelDetailDrawer.tsx')
    .map((f) => readFileSync(f, 'utf8'))
    .join('\n');
  const settingsCss = collectImportedCssModules('src/components/ModelLibrarySettings.tsx')
    .map((f) => readFileSync(f, 'utf8'))
    .join('\n');

  // Desktop vs mobile table breakpoint + iOS zoom prevention on search input
  assert.match(pageCss, /@media\s*\(max-width:\s*960px\)[\s\S]*\.modelTableHead\s*\{\s*display:\s*none;/);
  assert.match(pageCss, /@media\s*\(max-width:\s*960px\)[\s\S]*\.modelRow\s*\{[\s\S]*grid-template-areas:/);
  assert.match(pageCss, /@media\s*\(max-width:\s*799px\)[\s\S]*\.modelSearchBox\s+input[^{]*\{[^}]*font-size:\s*16px/);
  // Scrollable inner lists
  assert.match(pageCss, /\.modelSessionChipList\s*\{[^}]*overflow-y:\s*auto/);
  assert.match(pageCss, /\.batchPreviewList\s*\{[^}]*max-height:\s*220px[^}]*overflow-y:\s*auto/);

  // ModelAddDialog responsive grid + scrollable choice list + shared modal containment
  assert.match(addCss, /\.modelAddDialog\s*\{[^}]*max-width:\s*min\(640px,\s*calc\(100vw - 32px\)\)/);
  assert.match(addCss, /@media\s*\(min-width:\s*640px\)[\s\S]*\.modelAddPrimaryGrid\s*\{/);
  assert.match(addCss, /\.modelChoiceList\s*\{[^}]*max-height:\s*320px[^}]*overflow-y:\s*auto/);
  assert.match(addCss, /\.dialog\s*\{[^}]*max-height:\s*88dvh[^}]*overflow-y:\s*auto[^}]*overscroll-behavior:\s*contain/);

  // ModelDetailDrawer shared drawer scroll + dedicated sections
  assert.match(drawerCss, /\.drawer\s*\{[^}]*overscroll-behavior:\s*contain/);
  assert.match(drawerCss, /\.drawerBody\s*\{[^}]*overflow-y:\s*auto[^}]*overscroll-behavior:\s*contain/);
  assert.match(drawerCss, /\.drawerDangerSection\s*\{[^}]*border-color:\s*var\(--danger-line\)/);

  // ModelLibrarySettingsDialog max-width & section styles
  assert.match(settingsCss, /\.modelSettingsDialog\s*\{[^}]*max-width:\s*min\(600px,\s*calc\(100vw - 32px\)\)/);
  assert.match(settingsCss, /\.modelSettingsSection\s*\{[^}]*background:\s*var\(--bg\)/);
});

test('ModelLibrary adjacent CSS Modules stay isolated from gpu.module.css, define only valid theme tokens, and preserve cascade order', () => {
  const stylesCss = readFileSync(join(webRoot, 'src/styles.css'), 'utf8');
  const gpuCss = readFileSync(join(webRoot, 'src/gpu.module.css'), 'utf8');
  const gpuClasses = extractCssClasses(gpuCss);

  // Extract CSS variables defined in :root (dark) and verify light overrides exist for color tokens
  const definedVars = new Set(Array.from(stylesCss.matchAll(/(--[a-zA-Z0-9-]+)\s*:/g), (m) => m[1]));
  const lightBlockMatch = stylesCss.match(/:root\[data-theme="light"\]\s*\{([\s\S]*?)\n\}/);
  assert.ok(lightBlockMatch, 'styles.css must define :root[data-theme="light"] block');
  const lightVars = new Set(Array.from(lightBlockMatch[1].matchAll(/(--[a-zA-Z0-9-]+)\s*:/g), (m) => m[1]));
  const systemLightBlockMatch = stylesCss.match(/@media\s*\(prefers-color-scheme:\s*light\)\s*\{[\s\S]*?:root\[data-theme="system"\]\s*\{([\s\S]*?)\n\s*\}/);
  assert.ok(systemLightBlockMatch, 'styles.css must define prefers-color-scheme light fallback');

  const pairs = [
    { tsx: 'src/pages/ModelLibraryPage.tsx', css: 'src/pages/ModelLibraryPage.module.css', ident: 'pageStyles' },
    { tsx: 'src/components/ModelAddDialog.tsx', css: 'src/components/ModelAddDialog.module.css', ident: 'dialogStyles' },
    { tsx: 'src/components/ModelDetailDrawer.tsx', css: 'src/components/ModelDetailDrawer.module.css', ident: 'drawerStyles' },
    { tsx: 'src/components/ModelLibrarySettings.tsx', css: 'src/components/ModelLibrarySettings.module.css', ident: 'settingsStyles' },
  ];

  const seenExtracted = new Map();
  for (const { tsx, css, ident } of pairs) {
    const tsxSrc = readFileSync(join(webRoot, tsx), 'utf8');
    const cssSrc = readFileSync(join(webRoot, css), 'utf8');
    const localClasses = extractCssClasses(cssSrc);
    assert.ok(localClasses.size > 0, `${css} must define dedicated classes`);

    // Import order: gpu.module.css before adjacent CSS module for predictable cascade
    const gpuImportIdx = tsxSrc.indexOf("from '../gpu.module.css'");
    const localImportIdx = tsxSrc.indexOf(`from './${basename(css)}'`);
    assert.ok(gpuImportIdx > 0 && localImportIdx > gpuImportIdx, `${tsx} must import gpu.module.css before ${basename(css)}`);

    // No duplicate definitions in gpu.module.css or across sibling modules, and every class is used
    for (const cls of localClasses) {
      assert.ok(!gpuClasses.has(cls), `dedicated class .${cls} (${css}) must not remain duplicated in gpu.module.css`);
      assert.ok(!seenExtracted.has(cls), `dedicated class .${cls} duplicated between ${seenExtracted.get(cls)} and ${css}`);
      seenExtracted.set(cls, css);
      assert.ok(
        new RegExp(`\\b${ident}\\.${cls}\\b`).test(tsxSrc),
        `class .${cls} in ${css} should be referenced via ${ident}.${cls} in ${tsx}`,
      );
    }

    // All CSS custom properties used in extracted module must be defined in styles.css
    const usedVars = new Set(Array.from(cssSrc.matchAll(/var\((--[a-zA-Z0-9-]+)/g), (m) => m[1]));
    for (const token of usedVars) {
      assert.ok(definedVars.has(token), `${css} references undefined CSS variable ${token}`);
      if (!token.startsWith('--r-') && !token.startsWith('--safe-')) {
        assert.ok(lightVars.has(token), `color theme token ${token} used in ${css} must have a light theme value`);
      }
    }
  }
});
