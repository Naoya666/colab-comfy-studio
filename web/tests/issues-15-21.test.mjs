import test from 'node:test';
import assert from 'node:assert/strict';
import { fileURLToPath } from 'node:url';
import { build } from 'esbuild';

const bundled = await build({
  stdin: {
    contents: `
      export { selectActivationProjectId, projectOptionLabel } from './src/lib/project-label.ts';
      export { resolveInstanceSubmission } from './src/lib/instance-submission.ts';
      export { workflowTitle, workflowUsage } from './src/lib/workflow-copy.ts';
      export { formatDuration, timingRows } from './src/lib/job-history.ts';
      export { taskStatusNote } from './src/lib/job-detail-copy.ts';
    `,
    resolveDir: fileURLToPath(new URL('..', import.meta.url)),
    sourcefile: 'issues-15-21-entry.ts',
    loader: 'ts',
  },
  bundle: true,
  format: 'esm',
  write: false,
  platform: 'node',
  logLevel: 'silent',
});
const {
  selectActivationProjectId,
  projectOptionLabel,
  resolveInstanceSubmission,
  workflowTitle,
  workflowUsage,
  formatDuration,
  timingRows,
  taskStatusNote,
} = await import('data:text/javascript;base64,' + Buffer.from(bundled.outputFiles[0].text).toString('base64'));

test('project selection keeps the selected project instead of the first or a mock project', () => {
  const projects = [
    { id: 'mock-a', title: '回归验收（MOCK）' },
    { id: 'colab', title: 'colab' },
    { id: 'mock-b', title: '回归验收（MOCK）' },
  ];
  assert.equal(selectActivationProjectId(projects, 'colab'), 'colab');
  assert.equal(selectActivationProjectId(projects, ''), '');
  assert.equal(selectActivationProjectId(projects, 'missing'), '');
  assert.equal(projectOptionLabel(projects[0], projects), '回归验收（MOCK） · mock-a');
  assert.equal(projectOptionLabel(projects[1], projects), 'colab');
});

test('a released machine blocks submission and keeps the selected account', () => {
  const instances = [
    { id: 'dead', state: 'released', account_id: 'acct-user', instance_label: '旧机器' },
    { id: 'reclaimed', state: 'retained_idle', runtime_deleted: true, account_id: 'acct-user' },
    { id: 'live', state: 'ready', account_id: 'acct-other', instance_label: '另一台' },
  ];
  const blocked = resolveInstanceSubmission({ accountId: 'acct-user', instanceId: 'dead' }, instances);
  assert.equal(blocked.ok, false);
  assert.equal(blocked.instanceId, null);
  assert.equal(blocked.accountId, 'acct-user');
  assert.match(blocked.message, /没有提交/);
  assert.match(blocked.message, /没有换账号/);
  assert.equal(resolveInstanceSubmission({ accountId: 'acct-user', instanceId: 'reclaimed' }, instances).ok, false);

  const automatic = resolveInstanceSubmission({ accountId: 'acct-user', instanceId: null }, instances);
  assert.equal(automatic.ok, true);
  assert.equal(automatic.allocation, 'auto');
  assert.equal(automatic.accountId, 'acct-user');
  assert.equal(automatic.instanceId, null);

  const reusable = resolveInstanceSubmission({ accountId: 'acct-other', instanceId: 'live' }, instances);
  assert.equal(reusable.ok, true);
  assert.equal(reusable.allocation, 'existing');
  assert.equal(reusable.instanceId, 'live');
});

test('workflow names stay readable while the stable key remains available', () => {
  const workflow = { workflow_key: 'minimax-h3-i2v', manifest: { title: 'MiniMax H3 图生视频（带声音）', description: '上传首帧。' } };
  assert.equal(workflowTitle(workflow), 'MiniMax H3 图生视频（带声音）');
  assert.match(workflowUsage(workflow), /首帧/);
  assert.equal(workflowTitle({ workflow_key: 'demo-mock' }), '离线演示');
  assert.match(workflowUsage({ workflow_key: 'demo-mock' }), /不扣费/);
  assert.equal(workflow.workflow_key, 'minimax-h3-i2v');
});

test('stage timings keep fractional seconds and separate a finished task from publication', () => {
  assert.equal(formatDuration(122.4), '2分2.4秒');
  assert.equal(formatDuration(29.1), '29.1秒');
  assert.equal(formatDuration(40), '40秒');
  const rows = timingRows({ timings: { sampling: 224.4, restore_weights: 122.4, comfy_start: 29.1 } });
  assert.deepEqual(rows.map((row) => row.key), ['restore_weights', 'comfy_start', 'sampling']);
  assert.equal(rows[0].value, '2分2.4秒');
  assert.match(taskStatusNote({ state: 'completed', workflow_smoke: false }), /不表示工作流已经发布/);
  assert.match(taskStatusNote({ state: 'completed', workflow_smoke: true }), /冒烟/);
});
