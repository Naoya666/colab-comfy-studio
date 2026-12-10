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
        export {
          buildQuotaBarModel,
          resolveTrashDisplayTime,
          remainingPreviewSeconds,
          DEFAULT_DRIVE_DELETE_MODE,
          deleteAllNativeEnvCaches,
          cleanupNativeOrphanPluginArchives,
          executeDriveCleanup,
        } from './src/lib/drive-storage.ts';
        export {
          applyNativeOutputPatches,
          applyNativeOutputPatchSingle,
        } from './src/hooks/useGalleryState.ts';
      `,
      resolveDir: webRoot,
      loader: 'ts',
    },
    bundle: true,
    format: 'esm',
    write: false,
    platform: 'neutral',
    define: { 'import.meta.env': '{}' },
    plugins: [
      {
        name: 'stub-react',
        setup(b) {
          b.onResolve({ filter: /^react$/ }, () => ({ path: 'react', namespace: 'stub' }));
          b.onLoad({ filter: /.*/, namespace: 'stub' }, () => ({
            contents: 'export const useCallback = (f) => f; export const useMemo = (f) => f(); export const useState = (v) => [v, () => {}];',
          }));
        },
      },
    ],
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
  assert.match(driveGov, /可清空普通文件/);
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
  assert.match(driveGov, /一键清空 \(\{cleanableItems\.length\}\)/);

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

test('Audit P1-1: ConfirmDialog separates confirmDisabled from busy to prevent modal traps', () => {
  const feedback = read('src/components/Feedback.tsx');
  const cleanupModal = read('src/components/DriveCleanupConfirmModal.tsx');
  const viewer = read('src/components/GalleryViewer.tsx');

  assert.match(feedback, /confirmDisabled\?: boolean;/);
  assert.match(feedback, /confirmDisabled = false,/);
  assert.match(feedback, /if \(e\.key === 'Escape' && !busy\)/);
  assert.match(feedback, /if \(!busy\) onCancel\(\)/);
  assert.match(feedback, /aria-label="关闭"/);
  assert.match(feedback, /disabled=\{busy \|\| confirmDisabled\} onClick=\{onConfirm\}/);
  assert.match(feedback, /\{busy \? '处理中…' : confirmLabel\}/);

  assert.match(cleanupModal, /busy=\{busy \|\| repreviewBusy\}/);
  assert.match(cleanupModal, /confirmDisabled=\{expired \|\| preview\.item_count === 0\}/);
  assert.doesNotMatch(cleanupModal, /busy=\{busy \|\| repreviewBusy \|\| expired/);

  assert.match(viewer, /busy=\{offloadingDrive\}/);
  assert.match(viewer, /confirmDisabled=\{nativeImgBedIsStripped && !offloadAllowStripped\}/);
  assert.doesNotMatch(viewer, /busy=\{offloadingDrive \|\| \(nativeImgBedIsStripped/);
});

test('Audit P1-2: env-cache & orphan plugin cleanup send explicit account_id and require confirmation', async () => {
  const {
    deleteAllNativeEnvCaches,
    cleanupNativeOrphanPluginArchives,
  } = await loadHelpers();

  const calls = [];
  const origFetch = globalThis.fetch;
  const origWindow = globalThis.window;
  globalThis.window = { setTimeout, clearTimeout, dispatchEvent: () => {} };
  globalThis.fetch = async (url, init = {}) => {
    calls.push({ url: String(url), method: init.method, body: init.body ? JSON.parse(String(init.body)) : null });
    return new Response(JSON.stringify({ ok: true, data: { deleted_files: 2, deleted_count: 1, freed_bytes: 1024, keep_history: 3 } }), {
      status: 200,
      headers: { 'Content-Type': 'application/json' },
    });
  };
  try {
    await deleteAllNativeEnvCaches('acct-secondary');
    await deleteAllNativeEnvCaches();
    await cleanupNativeOrphanPluginArchives(5, 'acct-secondary');
    await cleanupNativeOrphanPluginArchives(3);
  } finally {
    globalThis.fetch = origFetch;
    if (origWindow === undefined) delete globalThis.window;
    else globalThis.window = origWindow;
  }

  assert.equal(calls.length, 4);
  assert.equal(calls[0].url, '/api/gpu/native/workspace/env-cache');
  assert.equal(calls[0].method, 'DELETE');
  assert.deepEqual(calls[0].body, { all: true, account_id: 'acct-secondary' });
  assert.deepEqual(calls[1].body, { all: true });
  assert.equal(calls[2].url, '/api/gpu/native/workspace/orphan-objects/cleanup');
  assert.equal(calls[2].method, 'POST');
  assert.deepEqual(calls[2].body, { keep_history: 5, dry_run: false, account_id: 'acct-secondary' });
  assert.deepEqual(calls[3].body, { keep_history: 3, dry_run: false });

  const driveGov = read('src/components/DriveStorageGovernance.tsx');
  assert.match(driveGov, /const requestWsCleanup = \(kind: 'env_cache' \| 'orphan_plugins'\) =>/);
  assert.match(driveGov, /if \(!targetAccountId\) \{/);
  assert.match(driveGov, /const wsCleanupBusyRef = useRef\(false\);/);
  assert.match(driveGov, /if \(!pendingWsCleanup \|\| wsCleanupBusyRef\.current\) return;/);
  assert.match(driveGov, /deleteAllNativeEnvCaches\(target\.accountId\)/);
  assert.match(driveGov, /cleanupNativeOrphanPluginArchives\(3, target\.accountId\)/);
  assert.match(driveGov, /<ConfirmDialog[\s\S]*?open=\{Boolean\(pendingWsCleanup\)\}/);
  assert.match(driveGov, /目标账号「\$\{pendingWsCleanup\.accountLabel\}」\(\$\{pendingWsCleanup\.accountId\}\)/);
});

test('Audit P1-3: restoreNativeOutputToDrive replaces old file ID & URLs and bumps nativeRefreshToken on offload/restore', async () => {
  const {
    applyNativeOutputPatches,
    applyNativeOutputPatchSingle,
  } = await loadHelpers();

  const oldAsset = {
    id: 'old_drive_id_1',
    filename: 'gen.png',
    subfolder: '',
    path: 'gen.png',
    mime: 'image/png',
    size: 1024,
    thumbnail_url: '/api/gpu/native/outputs/old_drive_id_1/thumbnail',
    content_url: '/api/gpu/native/outputs/old_drive_id_1/content',
    favorite: true,
    storage_state: 'drive_offloaded',
    offloaded_at: '2026-12-09T00:00:00Z',
    offload_upload_mode: 'original',
  };
  const otherAsset = {
    ...oldAsset,
    id: 'other_id_2',
    filename: 'other.png',
    storage_state: 'on_drive',
    offloaded_at: null,
    offload_upload_mode: null,
  };
  const restoredAsset = {
    ...oldAsset,
    id: 'new_drive_id_99',
    content_url: '/api/gpu/native/outputs/new_drive_id_99/content',
    thumbnail_url: '/api/gpu/native/outputs/new_drive_id_99/thumbnail?v=new_drive_id_99',
    storage_state: 'on_drive',
    offloaded_at: null,
    offload_upload_mode: null,
  };

  const patchedViewer = applyNativeOutputPatchSingle(oldAsset, [restoredAsset], 'old_drive_id_1');
  assert.equal(patchedViewer?.id, 'new_drive_id_99');
  assert.equal(patchedViewer?.storage_state, 'on_drive');
  assert.equal(patchedViewer?.content_url, '/api/gpu/native/outputs/new_drive_id_99/content');
  assert.equal(patchedViewer?.thumbnail_url, '/api/gpu/native/outputs/new_drive_id_99/thumbnail?v=new_drive_id_99');

  const patchedList = applyNativeOutputPatches([oldAsset, otherAsset], [restoredAsset], 'old_drive_id_1');
  assert.equal(patchedList[0].id, 'new_drive_id_99');
  assert.equal(patchedList[0].storage_state, 'on_drive');
  assert.equal(patchedList[1].id, 'other_id_2');

  const viewer = read('src/components/GalleryViewer.tsx');
  const app = read('src/App.tsx');
  const galleryState = read('src/hooks/useGalleryState.ts');

  assert.match(viewer, /const nextId = res\.new_file_id \|\| oldId;/);
  assert.match(viewer, /content_url: `\/api\/gpu\/native\/outputs\/\$\{encodedNextId\}\/content`/);
  assert.match(viewer, /thumbnail_url: `\/api\/gpu\/native\/outputs\/\$\{encodedNextId\}\/thumbnail\?v=/);
  assert.match(viewer, /\{ previousId: oldId, refreshGallery: true \}/);
  assert.match(viewer, /\{ previousId: snapAsset\.id, refreshGallery: true \}/);

  assert.match(app, /onNativeAssetUpdated=\{\(updated, opts\) =>[\s\S]*?gs\.patchNativeOutputs\(\[updated\], \{[\s\S]*?previousId: opts\?\.previousId,[\s\S]*?refresh: opts\?\.refreshGallery,/);
  assert.match(galleryState, /if \(opts\?\.refresh\) \{[\s\S]*?setNativeRefreshToken\(\(n\) => n \+ 1\);/);
});

test('Audit P2-4: DriveStorageGovernance refreshes sequentially, aborts stale loads, and reuses stable Idempotency-Key with ref lock', async () => {
  const { executeDriveCleanup } = await loadHelpers();

  const headersSeen = [];
  const origFetch = globalThis.fetch;
  const origWindow = globalThis.window;
  globalThis.window = { setTimeout, clearTimeout, dispatchEvent: () => {} };
  globalThis.fetch = async (_url, init = {}) => {
    const hdrs = new Headers(init.headers);
    headersSeen.push(hdrs.get('Idempotency-Key'));
    return new Response(JSON.stringify({ ok: true, data: { job_id: 'job-1', state: 'completed', items: [] } }), {
      status: 200,
      headers: { 'Content-Type': 'application/json' },
    });
  };
  try {
    await executeDriveCleanup('prev-123', 'cleanup-prev-123-stable');
    await executeDriveCleanup('prev-123', { idempotencyKey: 'cleanup-prev-123-stable' });
  } finally {
    globalThis.fetch = origFetch;
    if (origWindow === undefined) delete globalThis.window;
    else globalThis.window = origWindow;
  }
  assert.deepEqual(headersSeen, ['cleanup-prev-123-stable', 'cleanup-prev-123-stable']);

  const driveGov = read('src/components/DriveStorageGovernance.tsx');
  assert.match(driveGov, /const loadAbortRef = useRef<AbortController \| null>\(null\);/);
  assert.match(driveGov, /const loadSeqRef = useRef\(0\);/);
  assert.match(driveGov, /loadAbortRef\.current\?\.abort\(\);/);
  assert.match(driveGov, /const seq = \+\+loadSeqRef\.current;/);

  // Verify sequential overview refresh before parallel secondary fetches
  const refreshIdx = driveGov.indexOf('if (isRefresh) {');
  const elseIdx = driveGov.indexOf('} else {', refreshIdx);
  const refreshBlock = driveGov.slice(refreshIdx, elseIdx);
  const overviewPos = refreshBlock.indexOf('await getDriveStorageOverview(');
  const promiseAllPos = refreshBlock.indexOf('await Promise.all([');
  assert.ok(overviewPos >= 0 && promiseAllPos > overviewPos, 'refresh: true must await overview before parallel secondary fetches');
  assert.match(refreshBlock, /if \(signal\.aborted \|\| seq !== loadSeqRef\.current\) return false;/);

  // Verify stable Idempotency-Key & synchronous executeBusyRef lock
  assert.match(driveGov, /const \[pendingIdempotencyKey, setPendingIdempotencyKey\] = useState<string>\(''\);/);
  assert.match(driveGov, /const executeBusyRef = useRef\(false\);/);
  assert.match(driveGov, /setPendingIdempotencyKey\(createIdempotencyKey\(`cleanup-\$\{prev\.preview_id\}`\)\);/);
  assert.match(driveGov, /if \(!pendingPreview \|\| executeBusyRef\.current\) return;/);
  assert.match(driveGov, /const idemKey = pendingIdempotencyKey \|\| `cleanup-\$\{pendingPreview\.preview_id\}`;/);
  assert.match(driveGov, /executeDriveCleanup\(pendingPreview\.preview_id, idemKey\)/);
});
