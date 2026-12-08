import assert from 'node:assert/strict';
import { test } from 'node:test';
import { readFileSync } from 'node:fs';

test('InstanceWorkbench implements Plan B operations and diagnostics console tabs and actions', () => {
  const source = readFileSync('src/components/InstanceWorkbench.tsx', 'utf8');
  assert.match(source, /实例运维与诊断台/);
  assert.match(source, /概览与监控/);
  assert.match(source, /任务与产物/);
  assert.match(source, /日志与事件/);
  assert.match(source, /缓存与环境/);
  assert.match(source, /getInstanceInspector/);
  assert.match(source, /freeNativeMemory/);
  assert.match(source, /restartNativeComfy/);
  assert.match(source, /getNativeLocalStorage/);
  assert.match(source, /cleanupNativeLocalStorage/);
  assert.match(source, /生命周期与 CU 成本/);
  assert.match(source, /域转移轨迹/);
  assert.match(source, /复制日志/);
});

test('InstanceCenter unifies detail and workbench entry and keeps modals mounted', () => {
  const source = readFileSync('src/components/InstanceCenter.tsx', 'utf8');
  assert.match(source, /运维台/);
  assert.match(source, /历史诊断/);
  assert.match(source, /onTransfer=\{\(inst\) => void openTransferModal\(inst\)\}/);
  assert.match(source, /onRetain=\{\(inst\) =>/);
  assert.match(source, /onStop=\{\(inst\) =>/);
  assert.doesNotMatch(source, /查看详情/);
});

test('gpu-api exports getInstanceInspector and restartNativeComfy with safe routes', () => {
  const source = readFileSync('src/lib/gpu-api.ts', 'utf8');
  assert.match(source, /export const getInstanceInspector = \(instanceId: string, refreshTelemetry = false/);
  assert.match(source, /\/api\/gpu\/instances\/\$\{encodeURIComponent\(instanceId\)\}\/inspector/);
  assert.match(source, /export const restartNativeComfy = \(instanceId: string, idempotencyKey: string\)/);
  assert.match(source, /\/api\/gpu\/native\/restart/);
});
