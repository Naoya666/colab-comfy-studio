import test from 'node:test';
import assert from 'node:assert/strict';

import {
  formatRateDeltaPct,
  formatRateOptionSuffix,
  formatRateSourceTag,
} from '../src/lib/rate-format.ts';

test('formatRateSourceTag distinguishes recent dynamic, stale historical, live, and reference rates', () => {
  assert.equal(
    formatRateSourceTag({ rate_source: 'dynamic', rate_sample_count: 5, rate_stale_window: false }),
    '近期实测 · 5次',
  );
  assert.equal(
    formatRateSourceTag({
      rate_source: 'dynamic',
      rate_sample_count: 2,
      rate_stale_window: true,
      rate_latest_local_date: '2026-10-12',
    }),
    '历史实测 · 2026-10-12',
  );
  assert.equal(formatRateSourceTag({ rate_source: 'reference' }), '参考');
  assert.equal(formatRateSourceTag({ rate_source: 'live' }), '实时');
  assert.equal(formatRateSourceTag({ rate_source: 'fallback' }), '兜底');
  assert.equal(formatRateSourceTag(null), '');
});

test('formatRateOptionSuffix produces compact labels for dropdown options', () => {
  assert.equal(formatRateOptionSuffix({ rate_source: 'dynamic', rate_stale_window: false }), '近期实测');
  assert.equal(
    formatRateOptionSuffix({ rate_source: 'dynamic', rate_stale_window: true, rate_latest_local_date: '2026-10-12' }),
    '历史实测 10-12',
  );
  assert.equal(formatRateOptionSuffix({ rate_source: 'reference' }), '参考');
});

test('formatRateDeltaPct formats percentage deltas cleanly', () => {
  assert.equal(formatRateDeltaPct(0.7378), '+74%');
  assert.equal(formatRateDeltaPct(-0.12), '-12%');
  assert.equal(formatRateDeltaPct(0.002), '持平');
  assert.equal(formatRateDeltaPct(null), null);
});
