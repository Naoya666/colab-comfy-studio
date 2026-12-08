import assert from 'node:assert/strict';
import { test } from 'node:test';
import { readFileSync } from 'node:fs';
import {
  computeRenewalPreview,
  DEFAULT_RENEWAL_MINUTES,
  formatRemainingDuration,
  parseEpochSeconds,
  RENEWAL_PRESETS,
} from '../src/lib/instance-renewal.ts';

test('RENEWAL_PRESETS exposes 10min, 30min, and 1h presets with 30min default', () => {
  assert.deepEqual(
    RENEWAL_PRESETS.map((item) => item.minutes),
    [10, 30, 60],
  );
  assert.equal(DEFAULT_RENEWAL_MINUTES, 30);
});

test('computeRenewalPreview extends from max(now, currentIdle) for creation pool without hard deadline', () => {
  const preview = computeRenewalPreview({
    idleDeadline: 2000,
    hardDeadline: null,
    nowSec: 1500,
    addMinutes: 30,
    extendHardDeadline: false,
  });
  assert.equal(preview.valid, true);
  assert.equal(preview.baseEpoch, 2000);
  assert.equal(preview.rawTargetEpoch, 3800);
  assert.equal(preview.effectiveIdleEpoch, 3800);
  assert.equal(preview.exceedsHardDeadline, false);
  assert.equal(preview.willClampToHard, false);
  assert.equal(preview.hasNoEffect, false);
});

test('computeRenewalPreview clamps to hard deadline by default and supports opt-in hard extension', () => {
  const clamped = computeRenewalPreview({
    idleDeadline: 8200,
    hardDeadline: 9000,
    nowSec: 8000,
    addMinutes: 30,
    extendHardDeadline: false,
  });
  assert.equal(clamped.exceedsHardDeadline, true);
  assert.equal(clamped.willClampToHard, true);
  assert.equal(clamped.rawTargetEpoch, 10000);
  assert.equal(clamped.effectiveIdleEpoch, 9000);
  assert.equal(clamped.effectiveHardEpoch, 9000);
  assert.equal(clamped.hasNoEffect, false);

  const atCapNoOptIn = computeRenewalPreview({
    idleDeadline: 9000,
    hardDeadline: 9000,
    nowSec: 8500,
    addMinutes: 30,
    extendHardDeadline: false,
  });
  assert.equal(atCapNoOptIn.exceedsHardDeadline, true);
  assert.equal(atCapNoOptIn.hasNoEffect, true);

  const extended = computeRenewalPreview({
    idleDeadline: 9000,
    hardDeadline: 9000,
    nowSec: 8500,
    addMinutes: 30,
    extendHardDeadline: true,
  });
  assert.equal(extended.exceedsHardDeadline, true);
  assert.equal(extended.willClampToHard, false);
  assert.equal(extended.hasNoEffect, false);
  assert.equal(extended.effectiveIdleEpoch, 10800);
  assert.equal(extended.effectiveHardEpoch, 10800);
  assert.equal(extended.hardExtendedByMinutes, 30);
});

test('parseEpochSeconds and formatRemainingDuration handle epoch, ISO strings, and nulls', () => {
  assert.equal(parseEpochSeconds(1700000000), 1700000000);
  assert.equal(parseEpochSeconds('2026-12-08T06:00:00Z'), Date.parse('2026-12-08T06:00:00Z') / 1000);
  assert.equal(parseEpochSeconds(null), null);
  assert.equal(formatRemainingDuration(null, 1000), '未设置');
  assert.equal(formatRemainingDuration(1045, 1000), '剩余 45 秒');
  assert.equal(formatRemainingDuration(1320, 1000), '剩余 5 分 20 秒');
  assert.equal(formatRemainingDuration(5200, 1000), '剩余 1 小时 10 分钟');
});

test('InstanceCenter and InstanceWorkbench wire renewal UI labels and payload', () => {
  const center = readFileSync('src/components/InstanceCenter.tsx', 'utf8');
  assert.match(center, /RENEWAL_PRESETS/);
  assert.match(center, /extend_mode:\s*'extend'/);
  assert.match(center, /extend_hard_deadline:\s*shouldExtendHard/);
  assert.match(center, /确认续期/);
  assert.match(center, /空闲回收/);
  assert.match(center, /同时顺延会话硬上限/);

  const workbench = readFileSync('src/components/InstanceWorkbench.tsx', 'utf8');
  assert.match(workbench, /<span>续期<\/span>/);
  assert.doesNotMatch(workbench, /<span>延长保留<\/span>/);
});
