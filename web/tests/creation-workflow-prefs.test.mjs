import assert from 'node:assert/strict';
import test from 'node:test';
import { fileURLToPath } from 'node:url';
import { build } from 'esbuild';

const bundled = await build({
  stdin: {
    contents: `
      export {
        DEFAULT_CREATION_FAMILIES,
        EMPTY_CREATION_WORKFLOW_PREFS,
        inferWorkflowFamily,
        resolveWorkflowFamily,
        resolveWorkflowDisplayTitle,
        resolveWorkflowSummaryLine,
        resolveWorkflowCover,
        buildWorkflowSearchText,
        selectVisibleCategoryEntry,
        sortWorkflowEntries,
      } from './src/lib/creation-workflow-prefs.ts';
    `,
    resolveDir: fileURLToPath(new URL('..', import.meta.url)),
    sourcefile: 'creation-workflow-prefs-test-entry.ts',
    loader: 'ts',
  },
  bundle: true,
  format: 'esm',
  write: false,
  platform: 'node',
  logLevel: 'silent',
});

const {
  DEFAULT_CREATION_FAMILIES,
  inferWorkflowFamily,
  resolveWorkflowFamily,
  resolveWorkflowDisplayTitle,
  resolveWorkflowSummaryLine,
  resolveWorkflowCover,
  buildWorkflowSearchText,
  selectVisibleCategoryEntry,
  sortWorkflowEntries,
} = await import('data:text/javascript;base64,' + Buffer.from(bundled.outputFiles[0].text).toString('base64'));

test('inferWorkflowFamily picks single primary base-model family cleanly', () => {
  const fams = [...DEFAULT_CREATION_FAMILIES];

  // Upscale/refine workflows always land in 超分修复
  assert.equal(
    inferWorkflowFamily({ workflow_key: 'seedvr2-upscale', model_id: 'seedvr2', title: 'SeedVR2 扩散超分修复' }, fams),
    '超分修复',
  );
  assert.equal(
    inferWorkflowFamily({ workflow_key: 'moss-image-refine', model_id: 'moss', title: 'MOSS-Image AI 超分精修' }, fams),
    '超分修复',
  );
  assert.equal(
    inferWorkflowFamily({ workflow_key: 'upscale-fast', model_id: 'upscale', title: '极速像素超分' }, fams),
    '超分修复',
  );

  // Video workflows land in 视频
  assert.equal(
    inferWorkflowFamily({ workflow_key: 'minimax-h3-i2v', model_id: 'minimax', title: '图生视频（首帧）' }, fams),
    '视频',
  );

  // Multi-stage workflows assign to primary base stage (earliest mention wins)
  assert.equal(
    inferWorkflowFamily({
      workflow_key: 'anima-illustrious-fresh1-hires',
      model_id: 'anima-illustrious',
      title: 'Anima×Illustrious 日式清新风1 · 2× 超分转绘版',
    }, fams),
    'Anima',
  );
  assert.equal(
    inferWorkflowFamily({
      workflow_key: 'krea2-moss-dual-t2i',
      model_id: 'krea2-moss',
      title: 'Krea-2 + MOSS 文生图',
    }, fams),
    'Krea2',
  );
  assert.equal(
    inferWorkflowFamily({
      workflow_key: 'moss-cat-tower-wada-shiyin-t2i',
      model_id: 'moss',
      title: 'MOSS Cat Tower · Wada Arco × 五更诗音',
    }, fams),
    'MOSS',
  );
  assert.equal(
    inferWorkflowFamily({
      workflow_key: 'pornmaster-krea2-turbo-v4-aesthetic-hires',
      model_id: 'krea2',
      title: 'Krea2 Turbo V4 唯美半写实 · 1.5× 超分细化版',
    }, fams),
    'Krea2',
  );

  // Custom user family matches directly
  assert.equal(
    inferWorkflowFamily({
      workflow_key: 'qwen-image-portrait',
      model_id: 'qwen-image',
      title: 'QwenImage 质感人像',
    }, [...fams, 'QwenImage']),
    'QwenImage',
  );

  // demo-mock stays uncategorized by default
  assert.equal(
    inferWorkflowFamily({ workflow_key: 'demo-mock', model_id: 'demo-mock', title: '离线演示' }, fams),
    null,
  );
});

test('resolveWorkflowFamily, display title, summary, and cover priority semantics', () => {
  const wf = {
    workflow_key: 'krea2-dasiwa-t2i',
    model_id: 'krea2',
    title: 'Krea2 DaSiWa · 日系光影插画',
    description: '超长技术描述...',
  };
  const prefs = {
    schema: 1,
    families: [...DEFAULT_CREATION_FAMILIES],
    items: {
      'krea2-dasiwa-t2i': {
        family: 'MOSS',
        hidden: false,
        favorite: true,
        cover_asset_id: 'ast_manual',
        cover_disabled: false,
        display_title: '日系黄昏插画',
        short_note: '主推画风',
        last_used_at: 100,
      },
    },
    auto_covers: {
      'krea2-dasiwa-t2i': 'ast_auto',
      'moss-soft-cel-t2i': 'ast_cel',
    },
  };

  assert.deepEqual(resolveWorkflowFamily(wf, prefs), { family: 'MOSS', isAuto: false });
  assert.equal(resolveWorkflowDisplayTitle(wf, prefs), '日系黄昏插画');
  assert.equal(resolveWorkflowSummaryLine(wf, prefs), '主推画风');
  assert.ok(buildWorkflowSearchText(wf, prefs, 'MOSS').includes('日系黄昏插画'));
  assert.ok(buildWorkflowSearchText(wf, prefs, 'MOSS').includes('主推画风'));

  // Manual cover beats auto cover
  const manualCover = resolveWorkflowCover('krea2-dasiwa-t2i', prefs);
  assert.equal(manualCover.source, 'manual');
  assert.equal(manualCover.assetId, 'ast_manual');
  assert.equal(manualCover.url, '/api/assets/ast_manual/thumbnail');

  // Auto cover fallback when no manual cover
  const autoCover = resolveWorkflowCover('moss-soft-cel-t2i', prefs);
  assert.equal(autoCover.source, 'auto');
  assert.equal(autoCover.assetId, 'ast_cel');

  // Explicit cover_disabled suppresses auto cover
  const disabledPrefs = {
    ...prefs,
    items: {
      'moss-soft-cel-t2i': {
        family: null,
        hidden: false,
        favorite: false,
        cover_asset_id: null,
        cover_disabled: true,
        display_title: null,
        short_note: null,
        last_used_at: null,
      },
    },
  };
  const disabledCover = resolveWorkflowCover('moss-soft-cel-t2i', disabledPrefs);
  assert.equal(disabledCover.source, 'disabled');
  assert.equal(disabledCover.url, null);
});

test('sortWorkflowEntries respects smart, recent, and name ordering', () => {
  const entries = [
    { key: 'a', title: 'Alpha', favorite: false, lastUsedAt: 500 },
    { key: 'b', title: 'Beta', favorite: true, lastUsedAt: 100 },
    { key: 'c', title: 'Gamma', favorite: false, lastUsedAt: 0 },
  ];

  assert.deepEqual(
    sortWorkflowEntries(entries, 'smart').map((e) => e.key),
    ['b', 'a', 'c'],
  );
  assert.deepEqual(
    sortWorkflowEntries(entries, 'recent').map((e) => e.key),
    ['a', 'b', 'c'],
  );
  assert.deepEqual(
    sortWorkflowEntries(entries, 'name').map((e) => e.key),
    ['a', 'b', 'c'],
  );
});

test('selectVisibleCategoryEntry never falls back to hidden workflows when all in category are hidden', () => {
  const candidates = [
    { key: 'vid-a', title: 'Video A' },
    { key: 'vid-b', title: 'Video B' },
  ];
  const allHiddenPrefs = {
    schema: 1,
    families: [...DEFAULT_CREATION_FAMILIES],
    items: {
      'vid-a': {
        family: '视频',
        hidden: true,
        favorite: true,
        cover_asset_id: null,
        cover_disabled: false,
        display_title: null,
        short_note: null,
        last_used_at: 900,
      },
      'vid-b': {
        family: '视频',
        hidden: true,
        favorite: false,
        cover_asset_id: null,
        cover_disabled: false,
        display_title: null,
        short_note: null,
        last_used_at: 100,
      },
    },
    auto_covers: {},
  };

  assert.equal(
    selectVisibleCategoryEntry(candidates, allHiddenPrefs, (item) => ({
      title: item.title,
      favorite: Boolean(allHiddenPrefs.items[item.key]?.favorite),
      lastUsedAt: allHiddenPrefs.items[item.key]?.last_used_at || 0,
    })),
    null,
  );

  // When one workflow is visible, pick only from visible workflows even if a hidden one is favorited.
  const partialHiddenPrefs = {
    ...allHiddenPrefs,
    items: {
      ...allHiddenPrefs.items,
      'vid-b': { ...allHiddenPrefs.items['vid-b'], hidden: false },
    },
  };
  const chosen = selectVisibleCategoryEntry(candidates, partialHiddenPrefs, (item) => ({
    title: item.title,
    favorite: Boolean(partialHiddenPrefs.items[item.key]?.favorite),
    lastUsedAt: partialHiddenPrefs.items[item.key]?.last_used_at || 0,
  }));
  assert.equal(chosen?.key, 'vid-b');
});
