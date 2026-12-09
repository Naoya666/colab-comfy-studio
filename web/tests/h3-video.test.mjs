import assert from 'node:assert/strict';
import test from 'node:test';
import { fileURLToPath } from 'node:url';
import { build } from 'esbuild';

const bundled = await build({
  stdin: {
    contents: `
      export {
        H3_RESOLUTIONS,
        SEEDVR2_VIDEO_PROFILES,
        alignH3Length,
        alignMultipleOf,
        computeH3KeyframeIndices,
        h3KeyframeRole,
        h3ResolutionForOrientation,
        h3TimingForSeconds,
        moveListItem,
      } from './src/lib/h3-video.ts';
    `,
    resolveDir: fileURLToPath(new URL('..', import.meta.url)),
    sourcefile: 'h3-video-test-entry.ts',
    loader: 'ts',
  },
  bundle: true,
  format: 'esm',
  write: false,
  platform: 'node',
  logLevel: 'silent',
});

const {
  H3_RESOLUTIONS,
  SEEDVR2_VIDEO_PROFILES,
  alignH3Length,
  alignMultipleOf,
  computeH3KeyframeIndices,
  h3KeyframeRole,
  h3ResolutionForOrientation,
  h3TimingForSeconds,
  moveListItem,
} = await import('data:text/javascript;base64,' + Buffer.from(bundled.outputFiles[0].text).toString('base64'));

test('alignH3Length and h3TimingForSeconds snap upward to 17k+5 at 24fps', () => {
  assert.equal(alignH3Length(120), 124);
  assert.equal(alignH3Length(124), 124);
  assert.equal(alignH3Length(125), 141);
  assert.equal(h3TimingForSeconds(5, 24).length, 124);
  assert.equal(h3TimingForSeconds(8, 24).length, 192);
  assert.equal(h3TimingForSeconds(10, 24).length, 243);
  assert.equal(h3TimingForSeconds(15, 24).length, 362);
});

test('alignMultipleOf and h3ResolutionForOrientation enforce 32px alignment', () => {
  assert.equal(alignMultipleOf(550, 32), 544);
  assert.equal(alignMultipleOf(950, 32), 960);
  const res720 = H3_RESOLUTIONS.find((r) => r.id === '720p');
  assert.deepEqual(h3ResolutionForOrientation(res720, false), { width: 1280, height: 736 });
  assert.deepEqual(h3ResolutionForOrientation(res720, true), { width: 736, height: 1280 });
});

test('computeH3KeyframeIndices handles Route A and Route B continue constraints', () => {
  assert.deepEqual(computeH3KeyframeIndices(1, 124), [0]);
  assert.deepEqual(computeH3KeyframeIndices(2, 124), [0, 123]);
  assert.deepEqual(computeH3KeyframeIndices(4, 192), [0, 64, 127, 191]);
  assert.equal(h3KeyframeRole(0, 124, false), '首帧');
  assert.equal(h3KeyframeRole(64, 124, false), '关键帧');
  assert.equal(h3KeyframeRole(123, 124, false), '尾帧');

  // Continue mode reserves [0..continueFrames-1] for source video tail
  assert.deepEqual(computeH3KeyframeIndices(1, 124, { continueMode: true, continueFrames: 22 }), [123]);
  assert.deepEqual(computeH3KeyframeIndices(2, 124, { continueMode: true, continueFrames: 22 }), [62, 123]);
  // Custom frame below continueFrames gets clamped upward
  assert.deepEqual(
    computeH3KeyframeIndices(2, 124, { continueMode: true, continueFrames: 22, customFrames: [5, -1] }),
    [22, 123],
  );
  assert.equal(h3KeyframeRole(0, 124, true), '关键帧');
});

test('moveListItem reorders safely and SeedVR2 video profiles are complete', () => {
  assert.deepEqual(moveListItem(['a', 'b', 'c'], 1, -1), ['b', 'a', 'c']);
  assert.deepEqual(moveListItem(['a', 'b', 'c'], 0, -1), ['a', 'b', 'c']);
  assert.equal(SEEDVR2_VIDEO_PROFILES.length, 3);
  assert.ok(SEEDVR2_VIDEO_PROFILES.every((p) => p.values.upscale_max_dimension >= 1280));
});
