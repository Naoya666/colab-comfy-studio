import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';

import {
  formatHourlyRateOption,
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

test('formatHourlyRateOption formats 2-decimal CU/h with source tag and unknown fallback', () => {
  assert.equal(
    formatHourlyRateOption(2.3783, { rate_source: 'dynamic', rate_stale_window: false }),
    '2.38 CU/h（近期实测）',
  );
  assert.equal(
    formatHourlyRateOption(14.5, { rate_source: 'reference' }),
    '14.50 CU/h（参考）',
  );
  assert.equal(formatHourlyRateOption(null, null), '估算费率未知');
});

test('ImageReverseModal renders hourly rate labels on Colab spec options', () => {
  const modalPath = path.resolve(import.meta.dirname, '../src/components/ImageReverseModal.tsx');
  const src = fs.readFileSync(modalPath, 'utf8');
  assert.match(src, /formatHourlyRateOption\(item\.hourly_rate,\s*item\)/);
});

test('formatRateDeltaPct formats percentage deltas cleanly', () => {
  assert.equal(formatRateDeltaPct(0.7378), '+74%');
  assert.equal(formatRateDeltaPct(-0.12), '-12%');
  assert.equal(formatRateDeltaPct(0.002), '持平');
  assert.equal(formatRateDeltaPct(null), null);
});
