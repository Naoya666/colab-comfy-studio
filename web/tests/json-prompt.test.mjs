import test from 'node:test';
import assert from 'node:assert/strict';
import { fileURLToPath } from 'node:url';
import { build } from 'esbuild';

const bundled = await build({
  stdin: {
    contents: `
      export * from './src/lib/json-prompt.ts';
      export * from './src/lib/fixed-prompts.ts';
      export * from './src/lib/workflow-draft.ts';
      export * from './src/lib/gallery-search.ts';
      export * from './src/lib/job-detail-copy.ts';
    `,
    resolveDir: fileURLToPath(new URL('..', import.meta.url)),
    sourcefile: 'json-prompt-test-entry.ts',
    loader: 'ts',
  },
  bundle: true,
  format: 'esm',
  write: false,
  platform: 'node',
  logLevel: 'silent',
});

const mod = await import('data:text/javascript;base64,' + Buffer.from(bundled.outputFiles[0].text).toString('base64'));

const mossSpec = {
  key: 'prompt',
  type: 'json',
  required: true,
  json_serialize: 'compact',
  json_prune_empty: true,
  json_schema: {
    type: 'object',
    properties: {
      summary: {
        type: 'object',
        properties: {
          meta: { type: 'array', items: { type: 'string' } },
          canvas: { type: 'string', enum: ['single', 'grid'] },
          caption: { type: 'string', multiline: true },
        },
      },
      shot: {
        type: 'object',
        properties: {
          camera: { type: 'string' },
          composition: { type: 'string' },
        },
      },
      items: {
        type: 'array',
        items: {
          type: 'object',
          properties: {
            label: { type: 'string' },
            caption: { type: 'string' },
          },
        },
      },
    },
  },
  default: '{"summary":{"meta":["anime illustration"],"canvas":"single","caption":"default scene"}}',
};

test('parseJsonPrompt strips markdown fences and rejects plain text or scalars', () => {
  const ok = mod.parseJsonPrompt('```json\n{"summary":{"caption":"starry sky"}}\n```');
  assert.equal(ok.ok, true);
  assert.deepEqual(ok.value, { summary: { caption: 'starry sky' } });

  const badText = mod.parseJsonPrompt('plain english prompt');
  assert.equal(badText.ok, false);

  const badScalar = mod.parseJsonPrompt('"hello"');
  assert.equal(badScalar.ok, false);
});

test('mergeJsonPrompt puts main first, appends fixed strings, respects enum, dedups arrays', () => {
  const main = {
    summary: {
      meta: ['anime illustration'],
      canvas: 'single',
      caption: 'fox girl under cherry blossoms',
    },
    shot: { camera: '' },
    items: [{ label: 'character', caption: 'blonde hair' }],
  };
  const fixed = {
    summary: {
      meta: ['Anime Illustration', 'soft cel shading'],
      canvas: 'grid',
      caption: 'warm volumetric lighting',
    },
    shot: { camera: 'close-up portrait', angle: 'eye level' },
    items: [
      { label: 'character', caption: 'blonde hair' },
      { label: 'photo_background', caption: 'misty dusk' },
    ],
  };

  const merged = mod.mergeJsonPrompt(main, fixed, { separator: 'comma', schema: mossSpec.json_schema });
  assert.deepEqual(merged.summary.meta, ['anime illustration', 'soft cel shading']);
  assert.equal(merged.summary.canvas, 'single');
  assert.equal(merged.summary.caption, 'fox girl under cherry blossoms, warm volumetric lighting');
  assert.equal(merged.shot.camera, 'close-up portrait');
  assert.equal(merged.shot.angle, 'eye level');
  assert.equal(merged.items.length, 2);
  assert.equal(merged.items[1].label, 'photo_background');
});

test('applyFixedPromptsToParams & restoreFromHistoricalJob handle JSON positive + text negative cleanly', () => {
  const fixed = {
    positive: {
      enabled: true,
      text: '{"summary":{"meta":["soft cel"],"caption":"rim light"}}',
      position: 'suffix',
      separator: 'comma',
      mode: 'json',
    },
    negative: {
      enabled: true,
      text: 'watermark',
      position: 'suffix',
      separator: 'comma',
    },
  };
  const applied = mod.applyFixedPromptsToParams(
    {
      prompt: '{"summary":{"meta":["anime"],"caption":"girl in rain"},"empty":""}',
      negative: 'lowres',
    },
    fixed,
    'prompt',
    'negative',
    { positiveSpec: mossSpec, negativeSpec: { key: 'negative', type: 'string' } },
  );

  const parsedFinal = JSON.parse(applied.params.prompt);
  assert.deepEqual(parsedFinal, {
    summary: { meta: ['anime', 'soft cel'], caption: 'girl in rain, rim light' },
  });
  assert.equal(applied.params.negative, 'lowres, watermark');
  assert.equal(applied.promptComposition.positive.mode, 'json');
  assert.equal(applied.promptComposition.negative.mode, undefined);

  // Round-trip restore
  const restored = mod.restoreFromHistoricalJob(
    applied.params,
    applied.promptComposition,
    mod.defaultFixedPromptConfig(),
    'prompt',
    'negative',
  );
  assert.equal(restored.pausedLegacy, false);
  assert.equal(restored.params.prompt, '{"summary":{"meta":["anime"],"caption":"girl in rain"},"empty":""}');
  assert.equal(restored.fixedPrompts.positive.mode, 'json');
  assert.equal(restored.fixedPrompts.positive.text, fixed.positive.text);
  assert.equal(restored.params.negative, 'lowres');
});

test('toggleTriggerWordInJson injects and removes trigger words in array and string paths', () => {
  let text = '';
  text = mod.toggleTriggerWordInJson(text, 'tjfilm', 'summary.meta', 'string_array', 'comma');
  assert.equal(mod.hasTriggerWordInJson(text, 'tjfilm', 'summary.meta', 'string_array'), true);
  assert.deepEqual(JSON.parse(text), { summary: { meta: ['tjfilm'] } });

  text = mod.toggleTriggerWordInJson(text, 'tjfilm', 'summary.meta', 'string_array', 'comma');
  assert.equal(text, '');

  let strJson = '{"summary":{"caption":"quiet garden"}}';
  strJson = mod.toggleTriggerWordInJson(strJson, 'soft_glow', 'summary.caption', 'string', 'comma');
  assert.equal(JSON.parse(strJson).summary.caption, 'quiet garden, soft_glow');
});

test('workflow-draft isolates JSON prompts from plain-text prompts across workflow switches', () => {
  const jsonManifest = { parameters: { prompt: mossSpec, width: { type: 'integer', default: 1024, min: 512, max: 1536, step: 16 }, height: { type: 'integer', default: 1024, min: 512, max: 1536, step: 16 } } };
  const textManifest = { parameters: { prompt: { type: 'string', default: 'plain default' }, width: { type: 'integer', default: 1024, min: 512, max: 1536, step: 16 }, height: { type: 'integer', default: 1024, min: 512, max: 1536, step: 16 } } };

  // Plain text -> JSON workflow: does NOT overwrite JSON default with plain text
  const carriedText = mod.carriedDraft({ prompt: 'a cat on roof', width: 768, height: 1024 }, textManifest);
  assert.equal(carriedText.isJsonPrompt, false);
  const intoJson = mod.mergeWorkflowDraft(jsonManifest, null, carriedText);
  assert.equal(intoJson.prompt, mossSpec.default);
  assert.equal(intoJson.width, 768);

  // JSON -> plain text workflow: does NOT carry raw JSON into plain text box
  const carriedJson = mod.carriedDraft({ prompt: '{"summary":{"caption":"moon"}}', width: 832, height: 1248 }, jsonManifest);
  assert.equal(carriedJson.isJsonPrompt, true);
  const intoText = mod.mergeWorkflowDraft(textManifest, null, carriedJson);
  assert.equal(intoText.prompt, 'plain default');

  // JSON -> JSON workflow: carries JSON prompt cleanly
  const intoJson2 = mod.mergeWorkflowDraft(jsonManifest, null, carriedJson);
  assert.equal(intoJson2.prompt, '{"summary":{"caption":"moon"}}');
});

test('galleryPromptPreview & paramRows format JSON prompts nicely', () => {
  const jsonText = JSON.stringify({
    summary: { meta: ['anime'], caption: 'A silver-haired knight beneath aurora skies' },
    shot: { camera: 'wide shot' },
  });
  const preview = mod.galleryPromptPreview({ id: 'a1', filename: 'x.png', mime: 'image/png', prompt: jsonText });
  assert.equal(preview, 'A silver-haired knight beneath aurora skies');

  const rows = mod.paramRows({ prompt: jsonText, seed: 42 });
  const promptRow = rows.find((r) => r.key === 'prompt');
  assert.equal(promptRow.isJson, true);
  assert.match(promptRow.prettyJson, /\n  "summary": \{/);
  assert.equal(promptRow.compactJson, jsonText);
});
