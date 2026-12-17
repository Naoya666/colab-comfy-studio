import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { build } from 'esbuild';

const { outputFiles } = await build({
  stdin: {
    contents: `
      export * from './src/lib/native-external-adoption';
    `,
    resolveDir: process.cwd(),
    loader: 'ts',
  },
  bundle: true,
  platform: 'node',
  format: 'cjs',
  write: false,
  outfile: 'native-external-adoption-check.cjs',
});

const mod = { exports: {} };
new Function('require', 'module', 'exports', outputFiles[0].text)(
  createRequire(import.meta.url),
  mod,
  mod.exports,
);

const {
  createInitialAdoptionPanelState,
  onAdoptionAccountChange,
  onAdoptionDiscoverStart,
  onAdoptionDiscoverSuccess,
  onAdoptionDiscoverError,
  onAdoptionCandidateExpired,
  selectAdoptionCandidate,
  buildAdoptionConfirmCopy,
} = mod.exports;

const sampleResponseSingle = (accountId = 'acc-1') => ({
  account_id: accountId,
  account_alias: '十五',
  drive_account_id: 'drv-1',
  drive_account_alias: '主盘',
  checked_at: '2026-12-17T12:00:00Z',
  expires_at: '2026-12-17T12:02:00Z',
  ttl_seconds: 120,
  native_slot_conflict: null,
  items: [
    {
      candidate_id: 'v1.9999999999.0123456789abcdef.0123456789abcdef.0123456789abcdef0123456789abcdef',
      endpoint_hint: '…7f2a',
      spec: { variant: 'VARIANT_GPU', accelerator: 'L4', shape: 'SHAPE_STANDARD' },
      spec_label: 'L4',
      memory_tier: '标准内存',
      started_at: null,
      eligible: true,
      reason_code: null,
      reason_message: null,
    },
  ],
});

// A1: Never pre-select even when there is only 1 eligible runtime.
let state = createInitialAdoptionPanelState('acc-1');
assert.equal(state.selectedCandidateId, null);
const start1 = onAdoptionDiscoverStart(state);
state = onAdoptionDiscoverSuccess(start1.state, start1.seq, sampleResponseSingle('acc-1'));
assert.equal(state.selectedCandidateId, null, 'must never pre-select even with a single eligible card');
assert.equal(state.confirmOpen, false);

// Explicit selection works for eligible item only.
state = selectAdoptionCandidate(state, state.result.items[0].candidate_id);
assert.equal(state.selectedCandidateId, state.result.items[0].candidate_id);

// A1: Rapid account switch discards late response from previous account and clears selection + confirm dialog.
const startOld = onAdoptionDiscoverStart(state);
let switched = onAdoptionAccountChange(startOld.state, 'acc-2');
assert.equal(switched.selectedCandidateId, null);
assert.equal(switched.confirmOpen, false);
assert.equal(switched.result, null);
const afterLate = onAdoptionDiscoverSuccess(switched, startOld.seq, sampleResponseSingle('acc-1'));
assert.equal(afterLate.accountId, 'acc-2');
assert.equal(afterLate.result, null, 'late response from old account must be discarded');

// A1: Refresh clears prior selection and closes confirm dialog.
const start2 = onAdoptionDiscoverStart({ ...state, confirmOpen: true });
assert.equal(start2.state.selectedCandidateId, null);
assert.equal(start2.state.confirmOpen, false);

// A1: Candidate expiry clears selection and closes confirm dialog.
const expired = onAdoptionCandidateExpired({ ...state, confirmOpen: true });
assert.equal(expired.expired, true);
assert.equal(expired.selectedCandidateId, null);
assert.equal(expired.confirmOpen, false);
const trySelectExpired = selectAdoptionCandidate(expired, state.result.items[0].candidate_id);
assert.equal(trySelectExpired.selectedCandidateId, null, 'cannot select an expired candidate');

// A2: Ineligible items cannot be selected; error is never disguised as empty list.
const errStart = onAdoptionDiscoverStart(createInitialAdoptionPanelState('acc-1'));
const errState = onAdoptionDiscoverError(errStart.state, errStart.seq, 'Colab 上游 503');
assert.equal(errState.error, 'Colab 上游 503');
assert.equal(errState.result, null, 'error must not fabricate an empty list');

const mixedStart = onAdoptionDiscoverStart(createInitialAdoptionPanelState('acc-1'));
const mixedState = onAdoptionDiscoverSuccess(mixedStart.state, mixedStart.seq, {
  ...sampleResponseSingle('acc-1'),
  items: [
    {
      candidate_id: null,
      endpoint_hint: '…1111',
      spec: { variant: 'VARIANT_CPU', accelerator: 'NONE', shape: 'SHAPE_STANDARD' },
      spec_label: 'CPU',
      memory_tier: '标准内存',
      started_at: null,
      eligible: false,
      reason_code: 'RUNTIME_NOT_GPU',
      reason_message: '非 GPU 实例',
    },
  ],
});
assert.equal(selectAdoptionCandidate(mixedState, 'fake-id').selectedCandidateId, null);

// Confirmation copy matches spec wording.
const copy = buildAdoptionConfirmCopy({ accountLabel: '十五', specLabel: 'L4', endpointHint: '…7f2a' });
assert.match(copy.lead, /将接管「十五」的 L4（…7f2a）/);
assert.match(copy.warning, /接管生效后，即使启动失败，Studio 也会管理并最终释放整台虚拟机/);

// Static contract checks on NativeExternalAdoptionPanel.tsx & NativeComfyPage.tsx:
// 1) No localStorage/sessionStorage persistence of candidates/proxy credentials in adoption panel.
// 2) No background polling (useSmartPoll) for external runtime discovery.
// 3) Required UI badges and release-unverified alert exist.
const panelSrc = readFileSync('src/components/NativeExternalAdoptionPanel.tsx', 'utf8');
assert.doesNotMatch(panelSrc, /localStorage|sessionStorage/, 'adoption panel must not persist credentials/candidates in Web Storage');
assert.doesNotMatch(panelSrc, /useSmartPoll/, 'external runtime discovery must not run background polling');
assert.match(panelSrc, /完全接管并启动/);
assert.match(panelSrc, /请在同一 Google 账号的 Colab 网页连接 GPU，再回来刷新/);

const pageSrc = readFileSync('src/pages/NativeComfyPage.tsx', 'utf8');
assert.match(pageSrc, /外部接管 · 完全管理/);
assert.match(pageSrc, /释放待确认，Colab 可能仍在计费/);
assert.match(pageSrc, /接管外部实例/);
assert.match(pageSrc, /instance_id: standbyInstance\.instance_id/, 'standby retry must target the original instance');

console.log('native-external-adoption UI contract checks passed');
