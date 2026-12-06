import assert from 'node:assert/strict';
import { createRequire } from 'node:module';
import { test } from 'node:test';
import { build } from 'esbuild';

async function loadModules() {
  const { outputFiles } = await build({
    stdin: {
      contents: `
        export { normalizeDanbooruKey, ratingZhLabel, lookupDanbooruZh } from './src/lib/danbooru-tag-dict';
        export {
          DEFAULT_BLOCKED_TAGS_TEXT,
          computeMcutThreshold,
          parseBlockedTags,
          evaluateReverseTags,
          candidateFloorBounds,
          buildCombinedDualPrompt,
          countBlacklistMatchesInResult,
        } from './src/lib/reverse-tag-filter';
      `,
      resolveDir: process.cwd(),
      loader: 'ts',
    },
    bundle: true,
    platform: 'node',
    format: 'cjs',
    write: false,
    outfile: 'reverse-filter-check.cjs',
  });
  const mod = { exports: {} };
  new Function('require', 'module', 'exports', outputFiles[0].text)(createRequire(import.meta.url), mod, mod.exports);
  return mod.exports;
}

test('normalizeDanbooruKey canonicalizes whitespace, case, and escaped parentheses', async () => {
  const { normalizeDanbooruKey, ratingZhLabel } = await loadModules();
  assert.equal(normalizeDanbooruKey('  Seia \\(Blue Archive\\)  '), 'seia_(blue_archive)');
  assert.equal(normalizeDanbooruKey('Yellow   Halo'), 'yellow_halo');
  assert.equal(normalizeDanbooruKey('1girl'), '1girl');
  assert.equal(ratingZhLabel('general'), '全年龄');
  assert.equal(ratingZhLabel('explicit'), 'R18 露骨');
});

test('evaluateReverseTags enforces priority manualOverrides > blockedTags > threshold and zero-tag state', async () => {
  const { evaluateReverseTags, DEFAULT_BLOCKED_TAGS_TEXT } = await loadModules();
  const tags = [
    { raw_tag: 'seia_(blue_archive)', tag: 'seia (blue archive)', category: 'character', score: 0.91 },
    { raw_tag: '1girl', tag: '1girl', category: 'general', score: 0.98 },
    { raw_tag: 'watermark', tag: 'watermark', category: 'general', score: 0.85 },
    { raw_tag: 'yellow_halo', tag: 'yellow halo', category: 'general', score: 0.42 },
    { raw_tag: 'clouds', tag: 'clouds', category: 'general', score: 0.25 },
  ];
  const ratings = [
    { raw_tag: 'general', tag: 'general', score: 0.95 },
    { raw_tag: 'explicit', tag: 'explicit', score: 0.01 },
  ];

  // 1. Default filter: watermark blocked, clouds below 0.35, seia above 0.85
  const base = evaluateReverseTags(tags, ratings, {
    generalThreshold: 0.35,
    characterThreshold: 0.85,
    keepRating: false,
    replaceUnderscores: true,
    blockedTagsText: DEFAULT_BLOCKED_TAGS_TEXT,
    blacklistEnabled: true,
    manualOverrides: {},
  });
  assert.equal(base.tagsText, '1girl, seia (blue archive), yellow halo');
  assert.equal(base.autoFilteredCount, 1);
  assert.equal(base.selectedCount, 3);

  // 2. Manual override beats blacklist & threshold: add back watermark & clouds, remove 1girl
  const manual = evaluateReverseTags(tags, ratings, {
    generalThreshold: 0.35,
    characterThreshold: 0.85,
    keepRating: false,
    replaceUnderscores: false,
    blockedTagsText: DEFAULT_BLOCKED_TAGS_TEXT,
    blacklistEnabled: true,
    manualOverrides: {
      watermark: true,
      clouds: true,
      '1girl': false,
    },
  });
  assert.equal(manual.tagsText, 'seia_(blue_archive), watermark, yellow_halo, clouds');
  assert.equal(manual.autoFilteredCount, 0);

  // 3. Keep rating included when toggled on
  const withRating = evaluateReverseTags(tags, ratings, {
    generalThreshold: 0.35,
    characterThreshold: 0.85,
    keepRating: true,
    replaceUnderscores: true,
    blockedTagsText: DEFAULT_BLOCKED_TAGS_TEXT,
    blacklistEnabled: true,
    manualOverrides: {},
  });
  assert.equal(withRating.tagsText, '1girl, general, seia (blue archive), yellow halo');

  // 4. Zero-tag state when threshold is 0.99
  const empty = evaluateReverseTags(tags, ratings, {
    generalThreshold: 0.99,
    characterThreshold: 0.99,
    keepRating: false,
    replaceUnderscores: true,
    blockedTagsText: DEFAULT_BLOCKED_TAGS_TEXT,
    blacklistEnabled: true,
    manualOverrides: {},
  });
  assert.equal(empty.tagsText, '');
  assert.equal(empty.selectedCount, 0);
});

test('candidateFloorBounds, history diff count, and dual prompt merge behave consistently', async () => {
  const { candidateFloorBounds, countBlacklistMatchesInResult, buildCombinedDualPrompt } = await loadModules();

  const truncated = candidateFloorBounds({
    format: 'tags',
    prompt_text: 'a, b',
    tags: [{ tag: 'a', score: 0.8 }],
    general_candidate_floor: 0.24,
    character_candidate_floor: 0.15,
    candidates_truncated: true,
  });
  assert.equal(truncated.truncated, true);
  assert.equal(truncated.generalFloor, 0.24);
  assert.equal(truncated.characterFloor, 0.15);
  assert.equal(truncated.legacyOnlyMatched, false);

  const legacy = candidateFloorBounds({
    format: 'tags',
    prompt_text: 'a',
    tags: [{ tag: 'a', score: 0.9 }],
  });
  assert.equal(legacy.legacyOnlyMatched, true);
  assert.equal(legacy.truncated, false);

  const diffCount = countBlacklistMatchesInResult(
    {
      format: 'tags',
      prompt_text: '1girl, watermark',
      tags: [
        { raw_tag: '1girl', tag: '1girl', category: 'general', score: 0.98 },
        { raw_tag: 'watermark', tag: 'watermark', category: 'general', score: 0.72 },
      ],
    },
    0.35,
    0.85,
    false,
    'watermark, signature',
  );
  assert.equal(diffCount, 1);

  assert.equal(buildCombinedDualPrompt('A sunlit forest.', '1girl, sunlight'), 'A sunlit forest., 1girl, sunlight');
  assert.equal(buildCombinedDualPrompt('A sunlit forest.', ''), 'A sunlit forest.');
});

test('computeMcutThreshold and evaluateReverseTags support zero-compute MCut toggling', async () => {
  const { computeMcutThreshold, evaluateReverseTags } = await loadModules();
  assert.equal(computeMcutThreshold([0.99, 0.96, 0.91, 0.31, 0.22], 0.15, 0), 0.61);
  assert.equal(computeMcutThreshold([0.94], 0.15, 0.15), 0.545);
  assert.equal(computeMcutThreshold([0.08, 0.02], null, 0.15), 0.15);

  const tags = [
    { raw_tag: 'seia_(blue_archive)', tag: 'seia (blue archive)', category: 'character', score: 0.94 },
    { raw_tag: 'other_char', tag: 'other char', category: 'character', score: 0.18 },
    { raw_tag: '1girl', tag: '1girl', category: 'general', score: 0.99 },
    { raw_tag: 'solo', tag: 'solo', category: 'general', score: 0.96 },
    { raw_tag: 'long_hair', tag: 'long hair', category: 'general', score: 0.91 },
    { raw_tag: 'clouds', tag: 'clouds', category: 'general', score: 0.31 },
  ];
  const out = evaluateReverseTags(tags, [], {
    generalThreshold: 0.2,
    characterThreshold: 0.85,
    generalMcut: true,
    characterMcut: true,
    generalFloor: 0.15,
    characterFloor: 0.15,
    keepRating: false,
    replaceUnderscores: true,
    blockedTagsText: '',
    blacklistEnabled: false,
    manualOverrides: {},
  });
  assert.equal(out.effectiveGeneralThreshold, 0.61);
  assert.equal(out.effectiveCharacterThreshold, 0.56);
  assert.equal(out.tagsText, '1girl, solo, seia (blue archive), long hair');
});

test('evaluateReverseTags preserves backend MCut threshold instead of recomputing on pruned candidates', async () => {
  const { evaluateReverseTags, countBlacklistMatchesInResult } = await loadModules();
  // Backend computed MCut on [0.33, 0.18, 0.18, 0.01] -> threshold 0.095, pruned 0.01, floor 0.095.
  // Recomputing MCut on pruned [0.33, 0.18, 0.18] + floor 0.095 would wrongly jump to 0.255 (1 tag).
  const prunedTags = [
    { raw_tag: 't1', tag: 't1', category: 'general', score: 0.33 },
    { raw_tag: 't2', tag: 't2', category: 'general', score: 0.18 },
    { raw_tag: 'watermark', tag: 'watermark', category: 'general', score: 0.18 },
  ];

  const preserved = evaluateReverseTags(prunedTags, [], {
    generalThreshold: 0.35,
    characterThreshold: 0.85,
    generalMcut: true,
    characterMcut: false,
    generalMcutThreshold: 0.095,
    characterMcutThreshold: null,
    generalFloor: 0.095,
    characterFloor: 0.15,
    keepRating: false,
    replaceUnderscores: true,
    blockedTagsText: '',
    blacklistEnabled: false,
    manualOverrides: {},
  });
  assert.equal(preserved.effectiveGeneralThreshold, 0.095);
  assert.equal(preserved.tagsText, 't1, t2, watermark');

  // With blacklist enabled, backend MCut threshold is still respected while filtering blocked tags.
  const filtered = evaluateReverseTags(prunedTags, [], {
    generalThreshold: 0.35,
    characterThreshold: 0.85,
    generalMcut: true,
    characterMcut: false,
    generalMcutThreshold: 0.095,
    characterMcutThreshold: null,
    generalFloor: 0.095,
    characterFloor: 0.15,
    keepRating: false,
    replaceUnderscores: true,
    blockedTagsText: 'watermark',
    blacklistEnabled: true,
    manualOverrides: {},
  });
  assert.equal(filtered.effectiveGeneralThreshold, 0.095);
  assert.equal(filtered.tagsText, 't1, t2');
  assert.equal(filtered.autoFilteredCount, 1);

  // Turning MCut off uses manual slider threshold.
  const manual = evaluateReverseTags(prunedTags, [], {
    generalThreshold: 0.25,
    characterThreshold: 0.85,
    generalMcut: false,
    characterMcut: false,
    generalMcutThreshold: 0.095,
    characterMcutThreshold: null,
    generalFloor: 0.095,
    characterFloor: 0.15,
    keepRating: false,
    replaceUnderscores: true,
    blockedTagsText: '',
    blacklistEnabled: false,
    manualOverrides: {},
  });
  assert.equal(manual.effectiveGeneralThreshold, 0.25);
  assert.equal(manual.tagsText, 't1');

  // History diff count also respects saved backend MCut threshold.
  const diffCount = countBlacklistMatchesInResult(
    {
      format: 'tags',
      prompt_text: 't1, t2, watermark',
      tags: prunedTags,
      general_mcut_applied: true,
      effective_general_threshold: 0.095,
      general_candidate_floor: 0.095,
    },
    0.35,
    0.85,
    false,
    'watermark',
  );
  assert.equal(diffCount, 1);
});
