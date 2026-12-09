import assert from 'node:assert/strict';
import {
  MOSS_LAYOUT_PRESETS,
  applyLlmMossLayoutToDraft,
  buildBlankMossLayoutDraft,
  buildMossLayoutDraftSnapshotForLlm,
  buildMossLayoutPreset,
  buildNumberedBoxInstructionTemplate,
  compileMossLayout,
  composeFixedPromptIntoMossLayout,
  extractMossLayoutFromExtractedPng,
  fitMossLayoutToCanvas,
  hasNegativeTextConflicts,
  isAnyMossLayoutJson,
  isMossLayoutPrompt,
  isMossWorkflowMeta,
  normalizeLlmMossLayoutToCompiled,
  parseMossLayoutPrompt,
  rescaleCompiledMossLayout,
  snap16,
  stripNegativeTextConflicts,
} from '../src/lib/moss-layout.ts';

// 1. snap16 & workflow detection
assert.equal(snap16(830, 832), 832);
assert.equal(snap16(1248, 832), 1248);
assert.equal(snap16(100, 832), 256);
assert.equal(isMossWorkflowMeta('moss-image-sft-t2i.json', null, null), true);
assert.equal(isMossWorkflowMeta('krea2-moss-dual-t2i.json', null, null), true);
assert.equal(isMossWorkflowMeta('anima-base-t2i.json', null, 'Anima Base'), false);

// 2. Compile & round-trip parse all 6 presets
for (const preset of MOSS_LAYOUT_PRESETS) {
  const draft = buildMossLayoutPreset(preset.id, 832, 1248);
  const compiled = compileMossLayout(draft);
  assert.equal(isMossLayoutPrompt(compiled), true, `preset ${preset.id} should compile to valid MOSS prompt`);
  const parsed = parseMossLayoutPrompt(compiled, 832, 1248);
  assert.equal(parsed.ok, true, `preset ${preset.id} should round-trip parse`);
  assert.equal(parsed.outOfBounds, false);
  assert.equal(parsed.draft.items.length, preset.items.length);
  assert.deepEqual(parsed.draft.items[0].bbox, draft.items[0].bbox);
}

// 3. Exact official abs_centralized / yxyx coordinate conversion
const sampleDraft = {
  width: 832,
  height: 1248,
  bbox_coord_space: 'abs',
  bbox_format: 'xyxy',
  summary: { canvas: 'multi_panel', meta: ['comic'], caption: 'Ink wash comic' },
  items: [
    { label: 'character', caption: 'Box 1', bbox: [32, 48, 400, 600] },
    { label: 'text', text: '夜雨\n长安', caption: 'Title', bbox: [432, 48, 800, 260] },
    { label: 'object', caption: 'Box 3', bbox: [32, 640, 400, 1200] },
    { label: 'character', caption: 'Box 4', bbox: [432, 640, 800, 1200] },
  ],
};
const compiledSample = compileMossLayout(sampleDraft);
const parsedRaw = JSON.parse(compiledSample);
assert.equal(parsedRaw.bbox_coord_space, 'abs_centralized');
assert.equal(parsedRaw.bbox_format, 'yxyx');
// halfW=416, halfH=624 => [48-624, 32-416, 600-624, 400-416] = [-576, -384, -24, -16]
assert.deepEqual(parsedRaw.items[0].bbox, [-576, -384, -24, -16]);

// 4. Numbered box template & LLM snapshot
const tpl = buildNumberedBoxInstructionTemplate(sampleDraft);
assert.ok(tpl.includes('#1（角色）：'));
assert.ok(tpl.includes('#2（文字）：'));
assert.ok(tpl.includes('#3（物体/分格）：'));
assert.ok(tpl.includes('#4（角色）：'));

const snap = buildMossLayoutDraftSnapshotForLlm(sampleDraft, true);
assert.equal(snap.lock_coordinates, true);
assert.equal(snap.items.length, 4);
assert.equal(snap.items[3].index, 4);

// 5. Coordinate-locked AI backfill strictly preserves user-dragged bboxes even if LLM alters them
const llmResponseWithDriftedCoords = {
  width: 832,
  height: 1248,
  bbox_coord_space: 'abs',
  bbox_format: 'xyxy',
  summary: {
    canvas: 'multi_panel',
    meta: ['comic', 'cyber-guochao'],
    caption: 'Atmospheric neon rain ink-and-gouache four-panel manga page.',
  },
  items: [
    // Out of order by index to verify index matching!
    { index: 2, label: 'text', text: '雨夜长安', caption: 'Glowing vermilion calligraphy headline.', bbox: [0, 0, 100, 100] },
    { index: 1, label: 'character', caption: 'Silver-haired swordswoman holding oil-paper umbrella in rain.', bbox: [10, 10, 200, 200] },
    { index: 4, label: 'character', caption: 'Sharp eyes close-up reflecting neon lantern.', bbox: [10, 10, 200, 200] },
    { index: 3, label: 'object', caption: 'Detailed hand gripping glowing bronze lantern.', bbox: [10, 10, 200, 200] },
  ],
};
const lockedBackfill = applyLlmMossLayoutToDraft(sampleDraft, llmResponseWithDriftedCoords, {
  preserveCoordinates: true,
});
assert.equal(lockedBackfill.ok, true);
assert.equal(lockedBackfill.preservedCoords, true);
assert.equal(lockedBackfill.updatedBoxes, 4);
// Exact user bboxes MUST be preserved!
assert.deepEqual(lockedBackfill.draft.items[0].bbox, [32, 48, 400, 600]);
assert.deepEqual(lockedBackfill.draft.items[1].bbox, [432, 48, 800, 260]);
assert.deepEqual(lockedBackfill.draft.items[2].bbox, [32, 640, 400, 1200]);
assert.deepEqual(lockedBackfill.draft.items[3].bbox, [432, 640, 800, 1200]);
// Content matched by #index!
assert.ok(lockedBackfill.draft.items[0].caption.includes('Silver-haired swordswoman'));
assert.equal(lockedBackfill.draft.items[1].text, '雨夜长安');
assert.ok(lockedBackfill.draft.items[2].caption.includes('bronze lantern'));
assert.ok(lockedBackfill.draft.items[3].caption.includes('Sharp eyes'));

// 6. Unlocked AI backfill adopts LLM layout and clamps/fits cleanly
const freeBackfill = applyLlmMossLayoutToDraft(sampleDraft, llmResponseWithDriftedCoords, {
  preserveCoordinates: false,
});
assert.equal(freeBackfill.ok, true);
assert.equal(freeBackfill.preservedCoords, false);
assert.equal(isAnyMossLayoutJson(llmResponseWithDriftedCoords), true);
const compiledFree = compileMossLayout(freeBackfill.draft);
assert.equal(isMossLayoutPrompt(compiledFree), true);

// 7. Standalone drawer normalization (abs/xyxy -> compiled abs_centralized/yxyx)
const normalized = normalizeLlmMossLayoutToCompiled(JSON.stringify(llmResponseWithDriftedCoords), 832, 1248);
assert.equal(normalized.ok, true);
if (normalized.ok) {
  assert.equal(isMossLayoutPrompt(normalized.compiled), true);
  assert.equal(normalized.hasTextItems, true);
}

// 8. Fixed prompt safe composition into summary.caption (NEVER breaks JSON!)
const withFixedPrefix = composeFixedPromptIntoMossLayout(compiledSample, {
  enabled: true,
  text: 'masterpiece lighting',
  position: 'prefix',
  separator: 'comma',
});
assert.equal(isMossLayoutPrompt(withFixedPrefix), true);
const parsedWithPrefix = JSON.parse(withFixedPrefix);
assert.ok(parsedWithPrefix.summary.caption.startsWith('masterpiece lighting, '));

const withFixedSuffix = composeFixedPromptIntoMossLayout(compiledSample, {
  enabled: true,
  text: 'ultra detailed ink',
  position: 'suffix',
  separator: 'comma',
});
assert.equal(isMossLayoutPrompt(withFixedSuffix), true);
const parsedWithSuffix = JSON.parse(withFixedSuffix);
assert.ok(parsedWithSuffix.summary.caption.endsWith(', ultra detailed ink'));

// 9. Fit upscale & out-of-bounds downscale rescale + negative prompt conflict stripping
const fitted2K = fitMossLayoutToCanvas(sampleDraft, 1664, 2496);
assert.deepEqual(fitted2K.items[0].bbox, [64, 96, 800, 1200]);

const compiled2K = compileMossLayout(fitted2K);
const parsed2KOn1K = parseMossLayoutPrompt(compiled2K, 832, 1248);
assert.equal(parsed2KOn1K.ok, true);
assert.equal(parsed2KOn1K.outOfBounds, true);

const rescaledTo1K = rescaleCompiledMossLayout(compiled2K, 832, 1248);
const parsedRescaled = parseMossLayoutPrompt(rescaledTo1K, 832, 1248);
assert.equal(parsedRescaled.ok, true);
assert.equal(parsedRescaled.outOfBounds, false);
assert.ok(parsedRescaled.draft.items.every((it) => it.bbox[0] >= 0 && it.bbox[1] >= 0 && it.bbox[2] <= 832 && it.bbox[3] <= 1248));

assert.equal(hasNegativeTextConflicts('lowres, blurry, text, speech bubbles, watermark'), true);
assert.equal(stripNegativeTextConflicts('lowres, blurry, text, speech bubbles, watermark'), 'lowres, blurry, watermark');

// 10. Blank canvas draft + custom size + AI backfill fallback on 0 boxes
const blank = buildBlankMossLayoutDraft(1020, 1540);
assert.equal(blank.width, 1024);
assert.equal(blank.height, 1536);
assert.equal(blank.items.length, 0);
assert.throws(() => compileMossLayout(blank), /items 至少需要 1 个排版区块/);
const blankFitted = fitMossLayoutToCanvas(blank, 1536, 1024);
assert.equal(blankFitted.width, 1536);
assert.equal(blankFitted.height, 1024);
assert.equal(blankFitted.items.length, 0);
const aiIntoBlank = applyLlmMossLayoutToDraft(blank, llmResponseWithDriftedCoords, {
  preserveCoordinates: true,
});
assert.equal(aiIntoBlank.ok, true);
assert.equal(aiIntoBlank.preservedCoords, false);
assert.equal(aiIntoBlank.draft.items.length, 4);

// 11. Extract embedded MOSS layout JSON from ComfyUI PNG metadata (API prompt & visual workflow fallback)
const extractedFromApi = extractMossLayoutFromExtractedPng({
  image_width: 832,
  image_height: 1248,
  prompt: {
    '3': { class_type: 'KSampler', inputs: { seed: 424242, steps: 20 } },
    '6': { class_type: 'CLIPTextEncode', inputs: { text: compiledSample } },
    '5': { class_type: 'EmptySD3LatentImage', inputs: { width: 832, height: 1248 } },
  },
});
assert.equal(extractedFromApi.found, true);
assert.equal(extractedFromApi.prompt, compiledSample);
assert.equal(extractedFromApi.width, 832);
assert.equal(extractedFromApi.height, 1248);
assert.equal(extractedFromApi.seed, 424242);

const extractedFromWorkflow = extractMossLayoutFromExtractedPng({
  workflow: {
    nodes: [{ id: 1, widgets_values: ['unrelated', compiledSample] }],
  },
  image_width: 1104,
  image_height: 1472,
});
assert.equal(extractedFromWorkflow.found, true);
assert.equal(extractedFromWorkflow.prompt, compiledSample);
assert.equal(extractedFromWorkflow.width, 1104);
assert.equal(extractedFromWorkflow.height, 1472);

const extractedNone = extractMossLayoutFromExtractedPng({
  prompt: { '6': { class_type: 'CLIPTextEncode', inputs: { text: 'a cute cat sitting on a desk' } } },
  image_width: 1024,
  image_height: 1024,
});
assert.equal(extractedNone.found, false);
assert.equal(extractedNone.width, 1024);

// 12. Regression checks: ceil16 out-of-bounds centralized expansion, omitted width/height xyxy rescale, and clearing stale text on label change
const edgeCentralized = JSON.stringify({
  bbox_coord_space: 'abs_centralized',
  bbox_format: 'yxyx',
  summary: { canvas: 'single', meta: ['poster'], caption: 'Edge coordinate test.' },
  items: [{ label: 'object', caption: 'Near edge.', bbox: [-497, -497, 497, 497] }],
});
const parsedEdge = parseMossLayoutPrompt(edgeCentralized, 832, 832);
assert.equal(parsedEdge.ok, true);
assert.equal(parsedEdge.outOfBounds, true);
assert.equal(parsedEdge.draft.width, 1008);
assert.equal(parsedEdge.draft.height, 1008);
assert.doesNotThrow(() => compileMossLayout(parsedEdge.draft));

const omittedDimXyxy = JSON.stringify({
  bbox_coord_space: 'abs',
  bbox_format: 'xyxy',
  summary: { canvas: 'single', meta: ['poster'], caption: 'Omitted dimensions test.' },
  items: [{ label: 'character', caption: 'Large canvas hero.', bbox: [800, 1000, 1600, 2000] }],
});
const parsedOmitted = parseMossLayoutPrompt(omittedDimXyxy, 832, 1248);
assert.equal(parsedOmitted.ok, true);
assert.equal(parsedOmitted.outOfBounds, true);
assert.equal(parsedOmitted.draft.width, 1600);
assert.equal(parsedOmitted.draft.height, 2000);
const fittedOmitted = fitMossLayoutToCanvas(parsedOmitted.draft, 832, 1248);
assert.ok(fittedOmitted.items[0].bbox[2] - fittedOmitted.items[0].bbox[0] > 300);

const textDraft = buildMossLayoutPreset('poster-guochao', 832, 1248);
const textIdx = textDraft.items.findIndex((it) => it.label === 'text');
assert.ok(textIdx >= 0 && textDraft.items[textIdx].text);
const relabeled = applyLlmMossLayoutToDraft(
  textDraft,
  {
    items: textDraft.items.map((it, idx) => ({
      index: idx + 1,
      label: idx === textIdx ? 'object' : it.label,
      caption: 'Converted to object',
      bbox: it.bbox,
    })),
  },
  { preserveCoordinates: true },
);
assert.equal(relabeled.ok, true);
assert.equal(relabeled.draft.items[textIdx].label, 'object');
assert.equal(relabeled.draft.items[textIdx].text, undefined);

console.log('moss-layout unit checks passed (12/12)');
