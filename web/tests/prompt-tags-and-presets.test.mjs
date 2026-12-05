import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { join } from 'node:path';
import { build } from 'esbuild';

const webRoot = fileURLToPath(new URL('..', import.meta.url));
const bundled = await build({
  stdin: {
    contents: `
      export * from './src/lib/prompt-tags.ts';
      export * from './src/lib/preset-utils.ts';
      export { lookupDanbooruZh, ratingZhLabel } from './src/lib/danbooru-tag-dict.ts';
      export { applyFixedPromptsToParams, composePrompt, defaultFixedPromptConfig } from './src/lib/fixed-prompts.ts';
    `,
    resolveDir: webRoot,
    sourcefile: 'prompt-tags-presets-test-entry.ts',
    loader: 'ts',
  },
  bundle: true,
  format: 'esm',
  write: false,
  platform: 'node',
  logLevel: 'silent',
});

const mod = await import('data:text/javascript;base64,' + Buffer.from(bundled.outputFiles[0].text).toString('base64'));
const {
  splitPromptTags,
  joinPromptTags,
  parsePromptTag,
  formatPromptTag,
  isProseLine,
  isLoraTag,
  stripMutedTags,
  countMutedTags,
  tidyCleanDedupe,
  tidyNormalizeComfyWeights,
  tidyStripStyleBoilerplate,
  tidyExtractArtists,
  lookupDanbooruZh,
  ratingZhLabel,
  presetsForWorkflow,
  filterPresetEntries,
  resolvePresetOverridesForManifest,
  isPresetDirty,
  findSimilarPresets,
  presetCoverUrl,
  summarizePresetBadges,
  composePrompt,
  applyFixedPromptsToParams,
  defaultFixedPromptConfig,
} = mod;

test('splitPromptTags preserves ComfyUI weights, escaped parens, comments, and prose paragraphs', () => {
  const input = [
    '1girl, (masterpiece:1.2), miku_\\(vocaloid\\), /*blurry*/, 1.3::artist:foo::',
    'A serene anime illustration of a girl standing under cherry blossoms at twilight with warm lantern light.',
  ].join('\n');

  const tokens = splitPromptTags(input);
  assert.equal(tokens.length, 7);
  assert.equal(tokens[0].kind, 'tag');
  assert.equal(tokens[0].raw, '1girl');
  assert.equal(tokens[1].raw, '(masterpiece:1.2)');
  assert.equal(tokens[2].raw, 'miku_\\(vocaloid\\)');
  assert.equal(tokens[3].raw, '/*blurry*/');
  assert.equal(tokens[4].raw, '1.3::artist:foo::');
  assert.equal(tokens[5].kind, 'break');
  assert.equal(tokens[6].kind, 'prose');
  assert.ok(tokens[6].raw.startsWith('A serene anime illustration'));
  assert.equal(joinPromptTags(tokens), input);
});

test('parsePromptTag & formatPromptTag handle ComfyUI, NAI, brace, bracket, and muted syntaxes', () => {
  assert.deepEqual(parsePromptTag('(blue eyes:1.25)'), {
    content: 'blue eyes',
    weight: 1.25,
    muted: false,
    syntax: 'comfy',
    isArtist: false,
  });
  assert.deepEqual(parsePromptTag('1.3::artist:wlop::'), {
    content: 'artist:wlop',
    weight: 1.3,
    muted: false,
    syntax: 'nai',
    isArtist: true,
  });
  assert.equal(parsePromptTag('{{lighting}}').weight, 1.1);
  assert.equal(parsePromptTag('[shadow]').weight, 0.95);
  assert.equal(parsePromptTag('((glow))').weight, 1.21);

  const muted = parsePromptTag('/*(rain:1.4)*/');
  assert.equal(muted.muted, true);
  assert.equal(muted.content, 'rain');
  assert.equal(muted.weight, 1.4);

  assert.equal(formatPromptTag({ content: 'blue eyes', weight: 1.2 }), '(blue eyes:1.2)');
  assert.equal(formatPromptTag({ content: 'blue eyes', weight: 1.0 }), 'blue eyes');
  assert.equal(formatPromptTag({ content: 'rain', weight: 1.2, muted: true }), '/*(rain:1.2)*/');
});

test('stripMutedTags integrates with composePrompt and applyFixedPromptsToParams', () => {
  assert.equal(countMutedTags('1girl, /*hat*/, (smile:1.1), /*bad*/'), 2);
  assert.equal(stripMutedTags('1girl, /*hat*/, (smile:1.1), /*bad*/'), '1girl, (smile:1.1)');

  // Composing with fixed prompts strips muted tags from both main and fixed slots
  assert.equal(
    composePrompt('1girl, /*umbrella*/', {
      enabled: true,
      text: 'anime_style, /*old_trigger*/',
      position: 'prefix',
      separator: 'comma',
    }),
    'anime_style, 1girl',
  );

  // Even when fixed prompts are disabled, muted tags in main/negative prompt are stripped before submission
  const res = applyFixedPromptsToParams(
    { prompt: '1girl, /*muted_tag*/, smile', negative_prompt: '/*unused*/, lowres', width: 768 },
    defaultFixedPromptConfig(),
    'prompt',
    'negative_prompt',
  );
  assert.equal(res.params.prompt, '1girl, smile');
  assert.equal(res.params.negative_prompt, 'lowres');
  assert.equal(res.promptComposition, undefined);
});

test('tidy helpers clean duplicates, convert NAI weights to ComfyUI, strip style boilerplate, and extract artists', () => {
  const deduped = tidyCleanDedupe('1girl， solo, /*1girl*/, (solo:1.2), 1girl');
  assert.equal(deduped.changed, true);
  assert.equal(deduped.text, '1girl, (solo:1.2)');

  const normalized = tidyNormalizeComfyWeights('1.3::artist:foo::, {{lighting}}, [fog], (detail:1.1)');
  assert.equal(normalized.changed, true);
  assert.equal(normalized.text, '(artist:foo:1.3), (lighting:1.1), (fog:0.95), (detail:1.1)');

  const stripped = tidyStripStyleBoilerplate('masterpiece, best quality, artist:foo, year 2024, 1girl, silver hair');
  assert.equal(stripped.changed, true);
  assert.equal(stripped.text, '1girl, silver hair');

  const artists = tidyExtractArtists('masterpiece, artist:foo, by bar, 1girl');
  assert.equal(artists.changed, true);
  assert.equal(artists.text, 'artist:foo, by bar');
});

test('preset-utils supports workflow family compatibility, starring sort, search, dirty check, cover url, and similarity', () => {
  const wfV1 = { id: 'wf-1', workflow_key: 'flux-anime', workflow_version: '1.0.0' };
  const wfV2 = { id: 'wf-2', workflow_key: 'flux-anime', workflow_version: '2.0.0' };
  const wfOther = { id: 'wf-other', workflow_key: 'wan-video', workflow_version: '1.0.0' };
  const workflows = [wfV1, wfV2, wfOther];

  const presets = [
    {
      id: 'p-old-star',
      name: '水彩厚涂',
      workflow_version_id: 'wf-1',
      workflow_key: 'flux-anime',
      workflow_version: '1.0.0',
      starred: true,
      cover_asset_id: 'asset-cover-1',
      overrides: { width: 768, height: 1024, deprecated_flag: true },
      fixed_prompts: {
        positive: { enabled: true, text: 'watercolor, painterly, soft lighting', position: 'prefix', separator: 'comma' },
        negative: { enabled: false, text: '', position: 'prefix', separator: 'comma' },
      },
    },
    {
      id: 'p-cur',
      name: '赛博朋克',
      workflow_version_id: 'wf-2',
      workflow_key: 'flux-anime',
      workflow_version: '2.0.0',
      starred: false,
      overrides: { width: 1024, height: 1024 },
      fixed_prompts: {
        positive: { enabled: true, text: 'cyberpunk, neon, soft lighting, watercolor', position: 'prefix', separator: 'comma' },
        negative: { enabled: false, text: '', position: 'prefix', separator: 'comma' },
      },
    },
    {
      id: 'p-other',
      name: '视频预设',
      workflow_version_id: 'wf-other',
      workflow_key: 'wan-video',
      overrides: { width: 832, height: 480 },
    },
  ];

  // Active workflow is wfV2 -> sees both wfV2 (exact) and wfV1 (family), starred first
  const entries = presetsForWorkflow(presets, wfV2, workflows);
  assert.equal(entries.length, 2);
  assert.equal(entries[0].preset.id, 'p-old-star');
  assert.equal(entries[0].compatibility, 'family');
  assert.equal(entries[1].preset.id, 'p-cur');
  assert.equal(entries[1].compatibility, 'exact');

  // Filter by fixed prompt text and starred flag
  assert.equal(filterPresetEntries(entries, { query: 'neon' }).length, 1);
  assert.equal(filterPresetEntries(entries, { onlyStarred: true }).length, 1);

  // Manifest compatibility drops deprecated keys cleanly
  const manifest = {
    parameters: [
      { key: 'prompt', type: 'text' },
      { key: 'width', type: 'integer' },
      { key: 'height', type: 'integer' },
    ],
  };
  const resolved = resolvePresetOverridesForManifest(presets[0], manifest);
  assert.deepEqual(resolved.appliedOverrides, { width: 768, height: 1024 });
  assert.deepEqual(resolved.droppedKeys, ['deprecated_flag']);

  // Dirty detection
  assert.equal(
    isPresetDirty(presets[0], { width: 768, height: 1024, prompt: 'test' }, presets[0].fixed_prompts, manifest, 'prompt'),
    false,
  );
  assert.equal(
    isPresetDirty(presets[0], { width: 896, height: 1024, prompt: 'test' }, presets[0].fixed_prompts, manifest, 'prompt'),
    true,
  );

  // Cover URL & badges
  assert.equal(presetCoverUrl(presets[0], [], true), '/api/assets/asset-cover-1/thumbnail');
  assert.ok(summarizePresetBadges(entries[0]).includes('v1.0.0 兼容'));
  assert.ok(summarizePresetBadges(entries[0]).includes('768×1024'));

  // Similarity
  const sim = findSimilarPresets(presets[0], [presets[0], presets[1]], 5);
  assert.equal(sim.length, 1);
  assert.equal(sim[0].preset.id, 'p-cur');
  assert.ok(sim[0].shared.includes('watercolor'));
  assert.ok(sim[0].shared.includes('soft lighting'));
});

test('danbooru dict lookup is immune to Object.prototype keys like __proto__ and constructor', () => {
  const plainDict = JSON.parse('{"1girl":"1女孩"}');
  assert.equal(lookupDanbooruZh(plainDict, '1girl'), '1女孩');
  for (const key of ['__proto__', 'constructor', 'toString', 'valueOf', 'hasOwnProperty']) {
    assert.equal(lookupDanbooruZh(plainDict, key), null, `expected null for ${key}`);
    assert.equal(ratingZhLabel(key), '', `expected empty string for rating ${key}`);
  }
});

test('prompt tokenizer and parser handle emoticons, dynamic prompts, scheduling, nested/spaced weights, inline comments, and BREAK', () => {
  // Unbalanced emoticons & mid-token :: must not swallow subsequent tags
  assert.deepEqual(
    splitPromptTags('1girl, >_<, ;(, v2::style, blue eyes\nmasterpiece').map((t) => t.raw),
    ['1girl', '>_<', ';(', 'v2::style', 'blue eyes', '\n', 'masterpiece'],
  );

  // Dynamic Prompts and prompt scheduling are preserved as plain tags
  assert.equal(parsePromptTag('{cat|dog}').syntax, 'plain');
  assert.equal(parsePromptTag('{cat|dog}').weight, 1);
  assert.equal(parsePromptTag('[day:night:0.5]').syntax, 'plain');
  assert.equal(parsePromptTag('[day:night:0.5]').weight, 1);
  assert.equal(tidyNormalizeComfyWeights('{cat|dog}, [day:night:0.5]').text, '{cat|dog}, [day:night:0.5]');

  // Nested and spaced ComfyUI weights
  assert.deepEqual(
    { content: parsePromptTag('((masterpiece:1.2))').content, weight: parsePromptTag('((masterpiece:1.2))').weight },
    { content: 'masterpiece', weight: 1.32 },
  );
  assert.deepEqual(
    { content: parsePromptTag('( (foo) )').content, weight: parsePromptTag('( (foo) )').weight },
    { content: 'foo', weight: 1.21 },
  );
  assert.deepEqual(
    { content: parsePromptTag('(blue eyes: 1.2)').content, weight: parsePromptTag('(blue eyes: 1.2)').weight },
    { content: 'blue eyes', weight: 1.2 },
  );
  assert.equal(isLoraTag('<lora:my_lora:0.8>'), true);

  // Non-greedy /*...*/ preserves unmuted tags between comments & strips inline prose comments
  assert.equal(stripMutedTags('/*a*/ 1girl /*b*/'), '1girl');
  assert.equal(
    stripMutedTags('A serene anime illustration of a girl, /*wearing a hat,*/ standing under cherry blossoms.'),
    'A serene anime illustration of a girl, standing under cherry blossoms.',
  );

  // Comma-dense Danbooru tag lists with abbreviations or trailing punctuation are not prose
  assert.equal(isProseLine('1girl, solo, St. Louis (Azur Lane), masterpiece, best quality, smile'), false);
  assert.equal(isProseLine('1girl, solo, blue eyes, long hair, school uniform, ...'), false);

  // Multiple BREAK keywords survive dedupe
  assert.equal(tidyCleanDedupe('1girl, BREAK, solo, BREAK, smile').text, '1girl, BREAK, solo, BREAK, smile');
});

test('multiline weight groups survive tokenization, editing, and normalization', () => {
  const comfy = '(blue eyes,\nsoft lighting:1.4)';
  const nai = '1.3::gentle smile,\nlong hair::';
  const tokens = splitPromptTags(`${comfy}, ${nai}, portrait\nnew scene`);
  assert.deepEqual(tokens.map((t) => t.raw), [comfy, nai, 'portrait', '\n', 'new scene']);
  assert.equal(parsePromptTag(tokens[0].raw).weight, 1.4);
  assert.equal(parsePromptTag(tokens[1].raw).weight, 1.3);
  assert.equal(parsePromptTag(tokens[1].raw).content, 'gentle smile,\nlong hair');
  assert.equal(joinPromptTags(tokens.filter((t) => t.raw !== 'portrait')), `${comfy}, ${nai}\nnew scene`);
  assert.equal(tidyNormalizeComfyWeights(nai).text, '(gentle smile,\nlong hair:1.3)');
  assert.deepEqual(
    splitPromptTags('1.4::unclosed, portrait\n1.2::cat, dog::, ;(, flower').map((t) => t.raw),
    ['1.4::unclosed', 'portrait', '\n', '1.2::cat, dog::', ';(', 'flower'],
  );
  assert.deepEqual(splitPromptTags('>_<\n>_<').map((t) => t.raw), ['>_<', '\n', '>_<']);
});

test('preset helpers support ImgBed-offloaded cover fallback, custom promptKey, and safe UI syncing', () => {
  const offloaded = {
    id: 'asset-off',
    local_offloaded: true,
    imgbed: { url: 'https://img.example.com/off.png' },
  };
  const preset = {
    id: 'p-custom',
    name: '自定义键',
    workflow_version_id: 'wf-1',
    cover_asset_id: 'asset-off',
    overrides: { positive_prompt: 'cyberpunk neon city, rain' },
  };
  assert.equal(presetCoverUrl(preset, [offloaded], false), 'https://img.example.com/off.png');

  const entries = [{ preset, compatibility: 'exact' }];
  assert.equal(filterPresetEntries(entries, { query: 'cyberpunk', promptKey: 'positive_prompt' }).length, 1);

  const other = {
    id: 'p-custom-2',
    name: '霓虹雨夜',
    workflow_version_id: 'wf-1',
    overrides: { positive_prompt: 'cyberpunk neon city, reflection' },
  };
  assert.equal(findSimilarPresets(preset, [preset, other], 5, 'positive_prompt').length, 1);

  const presetPanelSrc = readFileSync(join(webRoot, 'src/components/PresetSelectorPanel.tsx'), 'utf8');
  const tagEditorSrc = readFileSync(join(webRoot, 'src/components/TagCapsuleEditor.tsx'), 'utf8');
  assert.match(presetPanelSrc, /setIncludeMainPrompt\(/);
  assert.match(presetPanelSrc, /useBodyScrollLock\(Boolean\(lightboxUrl\)\)/);
  assert.match(presetPanelSrc, /e\.nativeEvent\.isComposing/);
  assert.match(tagEditorSrc, /e\.nativeEvent\.isComposing/);
  assert.match(tagEditorSrc, /if \(nextContent === parsed\.content\) return;/);
  assert.match(tagEditorSrc, /tabIndex=\{disabled \? undefined : 0\}/);

  const gpuCssSrc = readFileSync(join(webRoot, 'src/gpu.module.css'), 'utf8');
  assert.match(gpuCssSrc, /\.tcModeBtn:hover:not\(:disabled\):not\(\[data-active="true"\]\)/);
});
