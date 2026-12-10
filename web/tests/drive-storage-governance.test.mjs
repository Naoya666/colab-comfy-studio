import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { join } from 'node:path';
import { build } from 'esbuild';

const webRoot = fileURLToPath(new URL('..', import.meta.url));
const read = (rel) => readFileSync(join(webRoot, rel), 'utf8');

async function loadHelpers() {
  const bundle = await build({
    stdin: {
      contents: `
        export { parseHashRoute, formatHashRoute } from './src/lib/route-state.ts';
        export { buildQuotaBarModel, resolveTrashDisplayTime, remainingPreviewSeconds, DEFAULT_DRIVE_DELETE_MODE } from './src/lib/drive-storage.ts';
      `,
      resolveDir: webRoot,
      loader: 'ts',
    },
    bundle: true,
    format: 'esm',
    write: false,
    platform: 'neutral',
  });
  const code = bundle.outputFiles[0].text;
  return import(`data:text/javascript;base64,${Buffer.from(code).toString('base64')}`);
}

test('Phase 1: route-state supports storage tab and focus deep links without breaking existing routes', async () => {
  const { parseHashRoute, formatHashRoute } = await loadHelpers();

  const driveTrash = parseHashRoute('#/settings/storage?tab=drive&focus=trash');
  assert.equal(driveTrash.tab, '设置');
  assert.equal(driveTrash.settingsSection, 'storage');
  assert.equal(driveTrash.storageTab, 'drive');
  assert.equal(driveTrash.storageFocus, 'trash');
  assert.equal(formatHashRoute(driveTrash), '#/settings/storage?tab=drive&focus=trash');

  const localTab = parseHashRoute('#/settings/storage?tab=local');
  assert.equal(localTab.settingsSection, 'storage');
  assert.equal(localTab.storageTab, 'local');
  assert.equal(localTab.storageFocus, undefined);
  assert.equal(formatHashRoute(localTab), '#/settings/storage?tab=local');

  const plainStorage = parseHashRoute('#/settings/storage');
  assert.equal(plainStorage.settingsSection, 'storage');
  assert.equal(plainStorage.storageTab, undefined);
  assert.equal(formatHashRoute(plainStorage), '#/settings/storage');
});

test('Phase 1: buildQuotaBarModel separates Drive vs total account usage and computes warning/danger tones', async () => {
  const { buildQuotaBarModel, resolveTrashDisplayTime } = await loadHelpers();

  const warnModel = buildQuotaBarModel({
    quota: { limit: 1000, usage: 880, usage_in_drive: 700, usage_in_drive_trash: 120 },
    studio_total_quota_bytes: 500,
    trash_summary: {
      verified_cleanable_bytes: 100,
      verified_cleanable_quota_bytes: 100,
      verified_cleanable_count: 2,
      restricted_bytes: 0,
      restricted_quota_bytes: 0,
      restricted_count: 0,
      studio_visible_trash_bytes: 100,
      studio_visible_trash_quota_bytes: 100,
      truncated: false,
    },
    unclassified_usage_bytes: 280,
    other_google_services_bytes: 180,
  });
  assert.equal(warnModel.hasLimit, true);
  assert.equal(warnModel.usagePercent, 88);
  assert.equal(warnModel.tone, 'warn');
  assert.equal(warnModel.driveUsage, 700);
  assert.equal(warnModel.otherServicesBytes, 180);
  assert.equal(warnModel.freeBytes, 120);

  const dangerModel = buildQuotaBarModel({
    quota: { limit: 1000, usage: 960, usage_in_drive: 960, usage_in_drive_trash: 0 },
    studio_total_quota_bytes: 900,
    trash_summary: {
      verified_cleanable_bytes: 0,
      verified_cleanable_quota_bytes: 0,
      verified_cleanable_count: 0,
      restricted_bytes: 0,
      restricted_quota_bytes: 0,
      restricted_count: 0,
      studio_visible_trash_bytes: 0,
      studio_visible_trash_quota_bytes: 0,
      truncated: false,
    },
  });
  assert.equal(dangerModel.tone, 'danger');

  assert.deepEqual(
    resolveTrashDisplayTime({ trashed_at: null, modified_at: '2026-12-01T10:00:00Z' }),
    { iso: '2026-12-01T10:00:00Z', label: '最后修改时间' },
  );
  assert.deepEqual(
    resolveTrashDisplayTime({ trashed_at: '2026-12-02T10:00:00Z', modified_at: '2026-12-01T10:00:00Z' }),
    { iso: '2026-12-02T10:00:00Z', label: '移入回收站' },
  );
});

test('Phase 1: SettingsPage, DriveStorageGovernance, NativeGalleryPanel, and GpuStatusPopover wire Drive storage UI', () => {
  const settingsPage = read('src/pages/SettingsPage.tsx');
  const driveGov = read('src/components/DriveStorageGovernance.tsx');
  const gallery = read('src/components/NativeGalleryPanel.tsx');
  const popover = read('src/components/GpuStatusPopover.tsx');

  assert.match(settingsPage, /<DriveStorageGovernance\b/);
  assert.match(settingsPage, /<LocalStorageGovernance\b/);
  assert.match(settingsPage, /Google Drive 存储/);
  assert.match(settingsPage, /本地磁盘与数据库/);

  assert.match(driveGov, /不会自动静默回退到其他账号/);
  assert.match(driveGov, /扫描已达分页上限/);
  assert.match(driveGov, /已核验可清空普通文件/);
  assert.match(driveGov, /受限 \/ 不可自动清空/);

  assert.match(gallery, /按体积从大到小/);
  assert.match(gallery, /filtered_total_bytes/);
  assert.match(popover, /Google Drive 空间预警/);
});

test('Phase 2: preview_id countdown, default trash delete mode, reconcile button, and ModelDetailDrawer 3-state offload', async () => {
  const { remainingPreviewSeconds, DEFAULT_DRIVE_DELETE_MODE } = await loadHelpers();

  assert.equal(DEFAULT_DRIVE_DELETE_MODE, 'trash');
  const now = Date.parse('2026-12-10T02:00:00Z');
  assert.equal(remainingPreviewSeconds('2026-12-10T02:10:00Z', now), 600);
  assert.equal(remainingPreviewSeconds('2026-12-10T01:59:59Z', now), 0);

  const modal = read('src/components/DriveCleanupConfirmModal.tsx');
  const driveGov = read('src/components/DriveStorageGovernance.tsx');
  const drawer = read('src/components/ModelDetailDrawer.tsx');

  assert.match(modal, /预演批次/);
  assert.match(modal, /已过期，请重新预演/);
  assert.match(modal, /移入回收站（默认推荐）/);
  assert.match(modal, /永久删除（立即释放 Drive 配额）/);

  assert.match(driveGov, /确认无引用/);
  assert.match(driveGov, /引用未知/);
  assert.match(driveGov, /立即对账/);
  assert.match(driveGov, /一键清空可清理文件/);

  assert.match(drawer, /释放 Drive 文件（保留条目）/);
  assert.match(drawer, /offloadSingleModelRemote/);
  assert.match(drawer, /确认无引用/);
  assert.match(drawer, /引用未知/);
});

test('Phase 3: DriveStorageGovernance, NativeGalleryPanel, and GalleryViewer wire stripped separation and drive_offloaded badges & restore', () => {
  const driveGov = read('src/components/DriveStorageGovernance.tsx');
  const gallery = read('src/components/NativeGalleryPanel.tsx');
  const viewer = read('src/components/GalleryViewer.tsx');

  assert.match(driveGov, /const \[offloadAllowStripped, setOffloadAllowStripped\] = useState\(false\)/);
  assert.match(driveGov, /单独确认：包含去元数据（stripped）副本/);
  assert.match(driveGov, /Top 50 大文件/);
  assert.match(driveGov, /按保留天数清理未收藏作品/);

  assert.match(gallery, /仅图床托管/);
  assert.match(gallery, /无工作流副本/);
  assert.match(gallery, /按存储位置筛选/);

  assert.match(viewer, /拉回 Google Drive/);
  assert.match(viewer, /释放 Drive 原图/);
  assert.match(viewer, /restoreNativeOutputToDrive/);
  assert.match(viewer, /独立确认（去元数据副本）/);
});

test('Phase 4: Misc governance module and cross-entry deep links preserve existing entrypoints', () => {
  const driveGov = read('src/components/DriveStorageGovernance.tsx');
  const modelBreakdown = read('src/components/ModelStorageBreakdown.tsx');
  const workspaceMgr = read('src/components/NativeWorkspaceManager.tsx');

  assert.match(driveGov, /native-comfy\/input\//);
  assert.match(driveGov, /其他 Studio 残留目录/);
  assert.match(driveGov, /清空环境缓存/);
  assert.match(driveGov, /清理孤立插件归档/);
  assert.match(driveGov, /在线运行保护/);

  assert.match(modelBreakdown, /#\/settings\/storage\?tab=drive&focus=models/);
  assert.match(modelBreakdown, /前往空间治理/);

  assert.match(workspaceMgr, /#\/settings\/storage\?tab=drive&focus=misc/);
  assert.match(workspaceMgr, /前往全局 Drive 空间治理/);
});
