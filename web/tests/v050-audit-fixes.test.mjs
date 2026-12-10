import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { join } from 'node:path';
import { build } from 'esbuild';

const webRoot = fileURLToPath(new URL('..', import.meta.url));
const read = (rel) => readFileSync(join(webRoot, rel), 'utf8');

const bundled = await build({
  stdin: {
    contents: `
      export { parseMossLayoutPrompt, fitMossLayoutToCanvas } from './src/lib/moss-layout.ts';
      export { alignH3Length, computeH3KeyframeIndices } from './src/lib/h3-video.ts';
    `,
    resolveDir: webRoot,
    sourcefile: 'v050-audit-fixes-entry.ts',
    loader: 'ts',
  },
  bundle: true,
  format: 'esm',
  write: false,
  platform: 'node',
  define: { 'import.meta.env': '{}' },
  logLevel: 'silent',
});

const lib = await import(
  'data:text/javascript;base64,' + Buffer.from(bundled.outputFiles[0].text).toString('base64')
);

test('[P1-4] App memoizes NativeGalleryPanel callbacks and NativeGalleryPanel isolates callback props via refs', () => {
  const app = read('src/App.tsx');
  const gallery = read('src/components/NativeGalleryPanel.tsx');

  for (const fnName of [
    'handleInitialAssetConsumed',
    'handleGalleryPageChange',
    'handlePendingViewerTurnConsumed',
    'handleOpenNativeAsset',
    'handleFavoriteNativeAsset',
  ]) {
    assert.match(app, new RegExp(`const ${fnName} = useCallback\\(`), `App.tsx must memoize ${fnName}`);
  }

  const galleryJsx = app.slice(app.indexOf('<NativeGalleryPanel'), app.indexOf('/>', app.indexOf('<NativeGalleryPanel')) + 2);
  assert.match(galleryJsx, /onInitialAssetConsumed=\{handleInitialAssetConsumed\}/);
  assert.match(galleryJsx, /onPageChange=\{handleGalleryPageChange\}/);
  assert.match(galleryJsx, /onPendingViewerTurnConsumed=\{handlePendingViewerTurnConsumed\}/);
  assert.match(galleryJsx, /onOpen=\{handleOpenNativeAsset\}/);
  assert.match(galleryJsx, /onFavorite=\{handleFavoriteNativeAsset\}/);

  assert.match(gallery, /const onPageChangeRef = useRef\(onPageChange\);/);
  assert.match(gallery, /const onPendingViewerTurnConsumedRef = useRef\(onPendingViewerTurnConsumed\);/);
  assert.match(gallery, /const setCurrentPage = useCallback\([\s\S]*?onPageChangeRef\.current[\s\S]*?\}, \[\]\);/);

  const loadStart = gallery.indexOf('const load = useCallback(');
  const loadEnd = gallery.indexOf(']);', loadStart);
  const loadBlock = gallery.slice(loadStart, loadEnd + 3);
  assert.match(loadBlock, /onPendingViewerTurnConsumedRef\.current\?\.\(\)/);
  assert.doesNotMatch(loadBlock, /\bonPendingViewerTurnConsumed,/);
});

test('[P1-5] handlePickNativeOutput stores full-resolution blob URL instead of <=480px thumbnail', () => {
  const page = read('src/pages/NativeCreatePage.tsx');
  const start = page.indexOf('const handlePickNativeOutput = useCallback(');
  const end = page.indexOf('const handleUploadVideoFile = useCallback(', start);
  const block = page.slice(start, end);

  assert.match(block, /const nextBlobUrl = URL\.createObjectURL\(file\);/);
  assert.match(block, /const next = \{ \.\.\.prev, \[fieldKey\]: nextBlobUrl \};/);
  assert.doesNotMatch(block, /asset\.thumbnail_url \|\| asset\.content_url/);
  assert.match(block, /if \(oldUrl && oldUrl\.startsWith\('blob:'\)\) URL\.revokeObjectURL\(oldUrl\);/);
  assert.match(page, /collect\(uploadedThumbsRef\.current\);/);
  assert.match(page, /revokeAllThumbs\(\);/);
});

test('[P1-6] alpha mask re-edit preserves non-uploadedThumbs base URL and guards blob revocation', () => {
  const page = read('src/pages/NativeCreatePage.tsx');
  const uploadStart = page.indexOf('const handleUploadImageFile = useCallback(');
  const uploadEnd = page.indexOf('const handlePickNativeOutput = useCallback(', uploadStart);
  const uploadBlock = page.slice(uploadStart, uploadEnd);

  assert.match(uploadBlock, /preserveAlphaBaseUrl\?: string/);
  assert.match(uploadBlock, /const baseToPreserve = oldUrl \|\| options\.preserveAlphaBaseUrl;/);
  assert.match(uploadBlock, /alphaBaseThumbsRef\.current\[fieldKey\] = baseToPreserve;/);

  const maskModalIdx = page.indexOf('<MaskEditorModal');
  const maskModalBlock = page.slice(maskModalIdx, page.indexOf('/>', maskModalIdx) + 2);
  assert.match(
    maskModalBlock,
    /preserveAlphaBaseUrl:\s*maskEditorReq\.exportMode === 'alpha' \? maskEditorReq\.baseImageUrl : undefined/,
  );

  // Every URL.revokeObjectURL call in NativeCreatePage must be guarded by .startsWith('blob:')
  const revokeLines = page
    .split('\n')
    .map((line, i) => ({ line, idx: i }))
    .filter(({ line }) => line.includes('URL.revokeObjectURL('));
  assert.ok(revokeLines.length >= 4, 'expected multiple blob revocation sites in NativeCreatePage');
  for (const { idx } of revokeLines) {
    const context = page.split('\n').slice(Math.max(0, idx - 3), idx + 1).join('\n');
    assert.match(context, /\.startsWith\('blob:'\)/, `URL.revokeObjectURL near line ${idx + 1} must check blob: prefix`);
  }
});

test('[P1-7] NativeCreateResults "用作参考图" supports MiniMax H3 ref/keyframes/continue workflows', () => {
  const page = read('src/pages/NativeCreatePage.tsx');

  assert.match(page, /hasImageField=\{imageFields\.length > 0 \|\| Boolean\(h3Mode\)\}/);

  const fnStart = page.indexOf('const useOutputAsReference = useCallback(');
  const fnEnd = page.indexOf('const reuseRun = useCallback(', fnStart);
  const fnBlock = page.slice(fnStart, fnEnd);

  assert.match(fnBlock, /if \(!imageFields\.length && !h3Mode\) return;/);
  assert.match(fnBlock, /h3Mode === 'ref'/);
  assert.match(fnBlock, /h3Mode === 'keyframes' \|\| h3Mode === 'continue'/);
  assert.match(fnBlock, /handleUploadH3MediaFile\(file\)/);
  assert.match(fnBlock, /setFormValues\(\(prev\) =>/);
  assert.match(fnBlock, /computeH3KeyframeIndices\(/);
  assert.match(fnBlock, /alignH3Length\(/);

  // Verify H3 helper produces valid tail frame index for continue & multi-keyframe modes
  const safeLen = lib.alignH3Length(124);
  assert.deepEqual(
    lib.computeH3KeyframeIndices(1, safeLen, { continueMode: true, continueFrames: 5 }),
    [safeLen - 1],
  );
  assert.deepEqual(
    lib.computeH3KeyframeIndices(2, safeLen, { continueMode: false, customFrames: [0, null] }),
    [0, safeLen - 1],
  );
});

test('[P2-8] H3 keyframe frame-index input uses draft string state and clamps on blur/Enter instead of mid-typing', () => {
  const controls = read('src/components/NativeVideoControls.tsx');

  assert.match(controls, /const \[editingFrameDraft, setEditingFrameDraft\] = useState/);
  assert.match(controls, /function commitFrameDraft\(/);
  assert.match(controls, /onBlur=\{\(e\) => commitFrameDraft\(idx, e\.currentTarget\.value, minFrame, safeLength - 1\)\}/);
  assert.match(controls, /e\.key === 'Enter'/);
  assert.match(controls, /e\.key === 'Escape'/);

  // In onChange, only commit when already in range [minFrame, safeLength - 1]; never Math.max(minFrame, ...) inside onChange
  const inputIdx = controls.indexOf('placeholder={String(resolvedFrame)}');
  const onBlurIdx = controls.indexOf('onBlur=', inputIdx);
  const onChangeBlock = controls.slice(inputIdx, onBlurIdx);
  assert.doesNotMatch(onChangeBlock, /Math\.max\(minFrame/);
  assert.match(onChangeBlock, /rounded >= minFrame && rounded <= safeLength - 1/);
});

test('[P2-9] Hidden Monitor sub-tabs pause telemetry, recovery polling, and 1s live clock', () => {
  const app = read('src/App.tsx');
  const compute = read('src/pages/ComputePage.tsx');
  const telemetry = read('src/components/RuntimeTelemetryCard.tsx');
  const instanceCenter = read('src/components/InstanceCenter.tsx');

  assert.match(app, /recoveryPlans=\{recoveryPlans\}/);

  assert.match(compute, /<RuntimeTelemetryCard[\s\S]*?active=\{activeSubTab === 'instances'\}/);
  assert.match(compute, /<InstanceCenter[\s\S]*?active=\{activeSubTab === 'instances'\}/);
  assert.match(compute, /<InstanceCenter[\s\S]*?recoveryPlans=\{recoveryPlans\}/);

  assert.match(telemetry, /active = true/);
  assert.match(telemetry, /enabled:\s*active && shouldPollTelemetry/);

  assert.match(instanceCenter, /recoveryPlans\?: RecoveryPlan\[\];/);
  assert.match(instanceCenter, /active\?: boolean;/);
  assert.match(instanceCenter, /const hasParentRecoveryPlans = recoveryPlans !== undefined;/);
  assert.match(instanceCenter, /useSmartPoll\(refreshRecovery,\s*\{[\s\S]*?enabled:\s*active && !hasParentRecoveryPlans/);
  assert.doesNotMatch(instanceCenter, /setInterval\(\(\) => void refreshRecovery/);
  assert.match(instanceCenter, /if \(!active \|\| !needsLiveClock\) return;/);
  assert.match(instanceCenter, /visibilitychange/);
});

test('[P2-10] H3 refImages and keyframes use functional updaters to avoid stale-closure clobbering', () => {
  const controls = read('src/components/NativeVideoControls.tsx');
  const page = read('src/pages/NativeCreatePage.tsx');

  assert.match(controls, /onChangeKeyframes:\s*\(next:\s*H3KeyframeDraft\[\]\s*\|\s*\(\(prev:\s*H3KeyframeDraft\[\]\)\s*=>\s*H3KeyframeDraft\[\]\)\)\s*=>\s*void;/);
  assert.match(controls, /onChangeRefImages:\s*\(next:\s*string\[\]\s*\|\s*\(\(prev:\s*string\[\]\)\s*=>\s*string\[\]\)\)\s*=>\s*void;/);
  assert.match(controls, /onChangeRefImages\(\(prev\) => \[\.\.\.prev, \.\.\.uploadedNames\]\.slice\(0, maxItems\)\)/);
  assert.match(controls, /onChangeKeyframes\(\(prev\) => \[/);
  assert.match(controls, /onChangeRefImages\(\(prev\) => \[\.\.\.prev, name\]\.slice\(0, maxItems\)\)/);
  assert.match(controls, /onChangeKeyframes\(\(prev\) => \[\.\.\.prev, \{ image: name, frame_idx: null \}\]\.slice\(0, maxItems\)\)/);

  assert.match(page, /const updateH3Keyframes = useCallback\(/);
  assert.match(page, /const updateH3RefImages = useCallback\(/);
  assert.match(page, /onChangeKeyframes=\{updateH3Keyframes\}/);
  assert.match(page, /onChangeRefImages=\{updateH3RefImages\}/);

  const pasteStart = page.indexOf('const handleFormPaste = useCallback(');
  const pasteEnd = page.indexOf('const handleSubmit = useCallback(', pasteStart);
  const pasteBlock = page.slice(pasteStart, pasteEnd);
  assert.match(pasteBlock, /updateH3RefImages\(\(prev\) =>/);
  assert.match(pasteBlock, /updateH3Keyframes\(\(prev\) =>/);
  assert.doesNotMatch(pasteBlock, /patchFormValue\('h3_/);
});

test('[P2-11] MaskEditorModal and MossLayoutModal handle lostpointercapture and prevent duplicate resize move bubbling', () => {
  const maskModal = read('src/components/MaskEditorModal.tsx');
  const mossModal = read('src/components/MossLayoutModal.tsx');

  assert.match(maskModal, /const handleLostPointerCapture = \(/);
  assert.match(maskModal, /onLostPointerCapture=\{handleLostPointerCapture\}/);

  const onDragMoveStart = mossModal.indexOf('const onDragMove = (');
  const endDragStart = mossModal.indexOf('const endDrag = (', onDragMoveStart);
  const handleBoxKeyDownStart = mossModal.indexOf('const handleBoxKeyDown = (', endDragStart);
  const onDragMoveBlock = mossModal.slice(onDragMoveStart, endDragStart);
  const endDragBlock = mossModal.slice(endDragStart, handleBoxKeyDownStart);

  assert.match(onDragMoveBlock, /e\.stopPropagation\(\);/);
  assert.match(endDragBlock, /e\.stopPropagation\(\);/);

  const lostCaptureMatches = mossModal.match(/onLostPointerCapture=\{endDrag\}/g) || [];
  assert.equal(lostCaptureMatches.length, 5, 'box + 4 corner resize handles must all bind onLostPointerCapture={endDrag}');
});

test('[P2-12] MossLayoutModal.importJsonDraft auto-fits out-of-bounds layouts to canvas', () => {
  const mossModal = read('src/components/MossLayoutModal.tsx');
  const start = mossModal.indexOf('const importJsonDraft = () => {');
  const end = mossModal.indexOf('const applyAiOutputToCanvas =', start);
  const block = mossModal.slice(start, end);

  assert.match(block, /res\.outOfBounds/);
  assert.match(block, /fitMossLayoutToCanvas\(res\.draft, draft\.width, draft\.height\)/);

  // Behavioral check with out-of-bounds 2K coordinates imported into a 1K canvas
  const oversizedJson = JSON.stringify({
    bbox_coord_space: 'abs',
    bbox_format: 'xyxy',
    summary: { canvas: 'poster', meta: ['poster'], caption: 'Test poster' },
    items: [
      { label: 'character', caption: 'Hero', bbox: [100, 100, 1500, 2200] },
    ],
  });
  const parsed = lib.parseMossLayoutPrompt(oversizedJson, 832, 1248);
  assert.equal(parsed.ok, true);
  assert.equal(parsed.outOfBounds, true);
  const fitted = lib.fitMossLayoutToCanvas(parsed.draft, 832, 1248);
  const [x1, y1, x2, y2] = fitted.items[0].bbox;
  assert.ok(x1 >= 0 && y1 >= 0 && x2 <= 832 && y2 <= 1248, `expected fitted bbox within 832x1248, got ${fitted.items[0].bbox}`);
});

test('[P2-13] NativeCreatePage run-status polling uses AbortController, in-flight guard, sequence ID, and visibility pause', () => {
  const page = read('src/pages/NativeCreatePage.tsx');
  const start = page.indexOf('const statusPollSeqRef = useRef(0);');
  const end = page.indexOf('// Output actions', start);
  const block = page.slice(start, end);

  assert.match(block, /new AbortController\(\)/);
  assert.match(block, /getNativeCreateStatus\(ids, controller\.signal\)/);
  assert.match(block, /inFlight/);
  assert.match(block, /statusPollSeqRef\.current/);
  assert.match(block, /window\.setTimeout\(/);
  assert.doesNotMatch(block, /window\.setInterval\(/);
  assert.match(block, /visibilitychange/);
  assert.match(block, /document\.hidden/);
  assert.match(block, /controller\.abort\(\)/);
  assert.match(block, /run\.state === 'completed' && next\.state !== 'completed'/);
});

test('[P2-5] ModelDependencyItem uses unified searchSeqRef across search, URL resolve, hash resolve, and lookup close', () => {
  const item = read('src/components/ModelDependencyItem.tsx');

  const closeStart = item.indexOf('function closeLookup()');
  const closeEnd = item.indexOf('function copyText(', closeStart);
  const closeBlock = item.slice(closeStart, closeEnd);
  assert.match(closeBlock, /searchSeqRef\.current \+= 1;/);
  assert.match(closeBlock, /setLookup\(null\);/);

  const searchStart = item.indexOf('async function runSearch(');
  const resolveStart = item.indexOf('async function runResolve(', searchStart);
  const hashStart = item.indexOf('async function runHashResolve(', resolveStart);
  const platformStart = item.indexOf('function handlePlatformSelect(', hashStart);

  for (const [label, block] of [
    ['runSearch', item.slice(searchStart, resolveStart)],
    ['runResolve', item.slice(resolveStart, hashStart)],
    ['runHashResolve', item.slice(hashStart, platformStart)],
  ]) {
    assert.match(block, /const seq = \+\+searchSeqRef\.current;/, `${label} must capture monotonic seq`);
    const guards = block.match(/if \(searchSeqRef\.current !== seq\) return;/g) || [];
    assert.ok(guards.length >= 2, `${label} must guard both try and catch against stale seq`);
  }

  assert.doesNotMatch(item, /onClick=\{\(\) => setLookup\(null\)\}/);
  const closeClickMatches = item.match(/onClick=\{closeLookup\}/g) || [];
  assert.equal(closeClickMatches.length, 2, 'both search and resolve panel close buttons must call closeLookup');
});

test('[P2-6] GalleryViewer resets offload/imgbed modals on asset navigation, guards unmount, and App blocks arrow nav behind dialogs', () => {
  const viewer = read('src/components/GalleryViewer.tsx');
  const app = read('src/App.tsx');

  const resetEffectStart = viewer.indexOf('extractSeqRef.current += 1;\n    mossLaunchSeqRef.current += 1;');
  const resetEffectEnd = viewer.indexOf('}, [assetId, item.kind]);', resetEffectStart);
  const resetEffectBlock = viewer.slice(resetEffectStart, resetEffectEnd);

  assert.match(resetEffectBlock, /setOffloadModalOpen\(false\);/);
  assert.match(resetEffectBlock, /setOffloadAllowStripped\(false\);/);
  assert.match(resetEffectBlock, /setOffloadDeleteMode\(DEFAULT_DRIVE_DELETE_MODE\);/);
  assert.match(resetEffectBlock, /setImgbedModalOpen\(false\);/);

  const restoreStart = viewer.indexOf('async function handleRestoreNativeToDrive()');
  const offloadStart = viewer.indexOf('async function handleConfirmOffloadNativeDrive()', restoreStart);
  const dlModeStart = viewer.indexOf('const handleDownloadModeChange = useCallback(', offloadStart);
  const restoreBlock = viewer.slice(restoreStart, offloadStart);
  const offloadBlock = viewer.slice(offloadStart, dlModeStart);

  for (const [name, block] of [
    ['handleRestoreNativeToDrive', restoreBlock],
    ['handleConfirmOffloadNativeDrive', offloadBlock],
  ]) {
    const mountGuards = block.match(/if \(!viewerMountedRef\.current\) return;/g) || [];
    assert.ok(mountGuards.length >= 2, `${name} must guard post-await success and catch paths with viewerMountedRef`);
    assert.match(block, /if \(viewerMountedRef\.current\)/, `${name} must guard finally state updates`);
  }

  const keyStart = app.indexOf('function onKeyDown(e: KeyboardEvent)');
  const keyEnd = app.indexOf("window.addEventListener('keydown', onKeyDown);", keyStart);
  const keyBlock = app.slice(keyStart, keyEnd);

  assert.match(keyBlock, /hasOverlayDialog/);
  assert.match(keyBlock, /\[role="dialog"\]\[aria-modal="true"\]:not\(\[data-gallery-viewer-dialog="true"\]\)/);
  assert.match(keyBlock, /!typing && !hasOverlayDialog && state\.gs\.activeViewerItem/);
  assert.match(app, /data-gallery-viewer-dialog="true"/);
});
