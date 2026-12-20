import { apiFetch } from './gpu-api';

export interface DriveQuotaInfo {
  limit?: number | null;
  usage?: number | null;
  usage_in_drive?: number | null;
  usage_in_drive_trash?: number | null;
}

export interface DriveStorageCategory {
  key: string;
  label: string;
  description: string;
  bytes: number;
  quota_bytes: number;
  count: number;
}

export interface DriveTrashSummary {
  verified_cleanable_bytes: number;
  verified_cleanable_quota_bytes: number;
  verified_cleanable_count: number;
  restricted_bytes: number;
  restricted_quota_bytes: number;
  restricted_count: number;
  studio_visible_trash_bytes: number;
  studio_visible_trash_quota_bytes: number;
  unattributed_trash_bytes?: number | null;
  truncated: boolean;
}

export interface DriveTrashItem {
  id: string;
  name: string;
  path: string;
  mime: string;
  size: number;
  quota_bytes: number;
  parents: string[];
  trashed_at?: string | null;
  modified_at?: string | null;
  display_time?: string | null;
  display_time_source: 'trashed_at' | 'modified_at';
  explicitly_trashed: boolean;
  owned_by_me: boolean;
  can_delete: boolean;
  can_untrash: boolean;
  proven_via: 'parent_chain' | 'studio_index' | 'none';
  restricted_code?: string;
  restricted_reason?: string;
}

export interface DriveStorageSnapshotSummary {
  scanned_at?: number | null;
  quota?: DriveQuotaInfo | null;
  usage_percent?: number | null;
  studio_total_bytes: number;
  studio_total_quota_bytes: number;
  verified_cleanable_trash_bytes: number;
  verified_cleanable_trash_quota_bytes: number;
  verified_cleanable_trash_count: number;
  truncated: boolean;
}

export interface DriveStorageAccountItem {
  account_id: string;
  alias: string;
  enabled: boolean;
  archived: boolean;
  connected: boolean;
  usable: boolean;
  unusable_code?: string | null;
  auth_state: string;
  auth_subreason?: string | null;
  is_default_model_library: boolean;
  is_recommended: boolean;
  dependents: Array<{ account_id: string; alias: string }>;
  snapshot?: DriveStorageSnapshotSummary | null;
  legacy_default?: boolean;
}

export interface DriveQuotaAlert {
  account_id: string;
  alias: string;
  usage_percent: number;
  level: 'warning' | 'danger';
  usage?: number | null;
  limit?: number | null;
  usage_in_drive_trash?: number | null;
  verified_cleanable_trash_bytes: number;
  scanned_at?: number | null;
}

export interface DriveStorageAccountsResponse {
  accounts: DriveStorageAccountItem[];
  recommended_account_id?: string | null;
  recommended_account_alias?: string | null;
  quota_alerts: DriveQuotaAlert[];
}

export interface DriveStorageDiagnostics {
  cleanable_trash_bytes: number;
  cleanable_trash_quota_bytes: number;
  cleanable_trash_count: number;
  models_other_bytes: number;
  models_other_count: number;
  native_outputs_bytes: number;
  native_outputs_count: number;
  native_input_bytes: number;
  native_input_count: number;
  env_and_plugins_bytes: number;
  env_and_plugins_count: number;
  studio_other_bytes: number;
  studio_other_count: number;
}

export interface DriveStorageOverview {
  schema: number;
  connected: boolean;
  account_id?: string | null;
  account_alias?: string | null;
  owner_folder_id?: string | null;
  cached_at?: number | null;
  scanned_at?: number | null;
  from_cache?: boolean;
  snapshot_missing?: boolean;
  quota?: DriveQuotaInfo | null;
  studio_total_bytes: number;
  studio_total_quota_bytes: number;
  studio_file_count: number;
  unclassified_usage_bytes?: number | null;
  other_google_services_bytes?: number | null;
  truncated: boolean;
  active_truncated?: boolean;
  trash_truncated?: boolean;
  categories: DriveStorageCategory[];
  trash_summary: DriveTrashSummary;
  diagnostics: DriveStorageDiagnostics;
  detail_counts?: Record<string, number>;
  delegated_from?: string;
  delegated_from_alias?: string;
  message?: string;
}

export interface DriveStorageTrashResponse {
  connected: boolean;
  account_id?: string | null;
  account_alias?: string | null;
  owner_folder_id?: string | null;
  scanned_at?: number | null;
  from_cache?: boolean;
  truncated: boolean;
  quota_trash_bytes?: number | null;
  summary: DriveTrashSummary;
  cleanable: DriveTrashItem[];
  restricted: DriveTrashItem[];
  message?: string;
}

export interface QuotaBarSegment {
  key: 'studio_active' | 'studio_trash' | 'unclassified' | 'free';
  label: string;
  bytes: number;
  percent: number;
}

export interface QuotaBarModel {
  hasLimit: boolean;
  usagePercent: number | null;
  tone: 'normal' | 'warn' | 'danger';
  totalUsage: number | null;
  driveUsage: number | null;
  otherServicesBytes: number | null;
  limit: number | null;
  freeBytes: number | null;
  segments: QuotaBarSegment[];
}

export function buildQuotaBarModel(overview: Pick<
  DriveStorageOverview,
  'quota' | 'studio_total_quota_bytes' | 'trash_summary' | 'unclassified_usage_bytes' | 'other_google_services_bytes'
> | null): QuotaBarModel {
  const quota = overview?.quota ?? null;
  const limit = quota?.limit != null && quota.limit > 0 ? quota.limit : null;
  const totalUsage = quota?.usage != null ? Math.max(0, quota.usage) : null;
  const driveUsage = quota?.usage_in_drive != null ? Math.max(0, quota.usage_in_drive) : null;
  const otherServicesBytes = overview?.other_google_services_bytes != null
    ? Math.max(0, overview.other_google_services_bytes)
    : (totalUsage != null && driveUsage != null ? Math.max(0, totalUsage - driveUsage) : null);

  if (limit == null || totalUsage == null) {
    return {
      hasLimit: false,
      usagePercent: null,
      tone: 'normal',
      totalUsage,
      driveUsage,
      otherServicesBytes,
      limit,
      freeBytes: null,
      segments: [],
    };
  }

  const usagePercent = Math.min(100, Math.round((totalUsage / limit) * 1000) / 10);
  const tone: 'normal' | 'warn' | 'danger' = usagePercent >= 95 ? 'danger' : usagePercent >= 85 ? 'warn' : 'normal';
  const studioActive = Math.max(0, overview?.studio_total_quota_bytes ?? 0);
  const studioTrash = Math.max(0, overview?.trash_summary?.verified_cleanable_quota_bytes ?? 0);
  const unclassified = Math.max(
    0,
    overview?.unclassified_usage_bytes ?? Math.max(0, totalUsage - studioActive - studioTrash),
  );
  const freeBytes = Math.max(0, limit - totalUsage);

  const clampedActive = Math.min(studioActive, limit);
  const clampedTrash = Math.min(studioTrash, Math.max(0, limit - clampedActive));
  const clampedUnclassified = Math.min(unclassified, Math.max(0, limit - clampedActive - clampedTrash));
  const clampedFree = Math.max(0, limit - clampedActive - clampedTrash - clampedUnclassified);

  const segments: QuotaBarSegment[] = [
    { key: 'studio_active', label: 'AI-Studio 活跃数据', bytes: studioActive, percent: (clampedActive / limit) * 100 },
    { key: 'studio_trash', label: 'Studio 回收站（可清空）', bytes: studioTrash, percent: (clampedTrash / limit) * 100 },
    { key: 'unclassified', label: '其他 Google 服务或未归类占用', bytes: unclassified, percent: (clampedUnclassified / limit) * 100 },
    { key: 'free', label: '剩余可用空间', bytes: freeBytes, percent: (clampedFree / limit) * 100 },
  ];

  return {
    hasLimit: true,
    usagePercent,
    tone,
    totalUsage,
    driveUsage,
    otherServicesBytes,
    limit,
    freeBytes,
    segments,
  };
}

export function resolveTrashDisplayTime(item: Pick<DriveTrashItem, 'trashed_at' | 'modified_at'>): {
  iso: string | null;
  label: string;
} {
  if (item.trashed_at) {
    return { iso: item.trashed_at, label: '移入回收站' };
  }
  if (item.modified_at) {
    return { iso: item.modified_at, label: '最后修改时间' };
  }
  return { iso: null, label: '时间未知' };
}

export function listDriveStorageAccounts(signal?: AbortSignal) {
  return apiFetch<DriveStorageAccountsResponse>('/api/gpu/storage/drive/accounts', { cache: 'no-store', signal }, 15000);
}

export function getDriveStorageOverview(
  opts: { accountId?: string | null; refresh?: boolean; cachedOnly?: boolean } = {},
  signal?: AbortSignal,
) {
  const params = new URLSearchParams();
  if (opts.accountId) params.set('account_id', opts.accountId);
  if (opts.refresh) params.set('refresh', 'true');
  if (opts.cachedOnly) params.set('cached_only', 'true');
  const qs = params.toString();
  return apiFetch<DriveStorageOverview>(
    `/api/gpu/storage/drive/overview${qs ? `?${qs}` : ''}`,
    { cache: 'no-store', signal },
    opts.refresh ? 60000 : 30000,
  );
}

export function getDriveStorageTrash(
  opts: { accountId?: string | null; refresh?: boolean } = {},
  signal?: AbortSignal,
) {
  const params = new URLSearchParams();
  if (opts.accountId) params.set('account_id', opts.accountId);
  if (opts.refresh) params.set('refresh', 'true');
  const qs = params.toString();
  return apiFetch<DriveStorageTrashResponse>(
    `/api/gpu/storage/drive/trash${qs ? `?${qs}` : ''}`,
    { cache: 'no-store', signal },
    opts.refresh ? 60000 : 30000,
  );
}

// ---------------------------------------------------------------------------
// Phase 2-4 Governance Types & API Clients
// ---------------------------------------------------------------------------

export type DriveDeleteMode = 'trash' | 'permanent';
export const DEFAULT_DRIVE_DELETE_MODE: DriveDeleteMode = 'trash';

export type ModelReferenceState = 'referenced' | 'unreferenced' | 'unknown';

export type DriveCleanupAction =
  | 'trash_empty'
  | 'trash_delete'
  | 'trash_restore'
  | 'models_offload_remote'
  | 'models_delete'
  | 'models_other_cleanup'
  | 'outputs_unfavorited_by_age'
  | 'outputs_offload_imgbed'
  | 'outputs_by_selection'
  | 'outputs_offload_single'
  | 'native_input_cleanup'
  | 'studio_other_cleanup';

export interface DriveWildFileItem {
  id: string;
  name: string;
  path: string;
  top_dir?: string;
  sub_dir?: string;
  mime: string;
  size: number;
  quota_bytes: number;
  modified_at?: string | null;
}

export interface DriveModelGovernanceItem {
  id: string;
  display_name: string;
  filename: string;
  relative_path: string;
  model_type: string;
  architecture?: string | null;
  state: string;
  version: number;
  size: number;
  managed_file: boolean;
  drive_file_id?: string | null;
  drive_account_id?: string | null;
  external_source?: { url: string; status?: string } | null;
  has_external_source: boolean;
  reference_state: ModelReferenceState;
  reference_count: number;
  active_references: Array<{ workflow_id: string; source: string; path: string }>;
  archived_references: Array<{ workflow_id: string; source: string; path: string }>;
  reference_unknown_reason?: string | null;
  can_offload_remote: boolean;
  offload_blocked_reason?: string | null;
  active_download: boolean;
  created_at?: string | null;
}

export interface DriveModelsGovernanceResponse {
  connected: boolean;
  account_id?: string | null;
  account_alias?: string | null;
  scanned_at?: number | null;
  reference_scan: {
    scan_complete: boolean;
    reference_analysis_incomplete?: boolean;
    unknown_reason?: string | null;
    incomplete_reasons?: string[];
    scanned_workflow_count?: number;
    truncated?: boolean;
    failed_workflows?: Array<{ path: string; reason: string }>;
    manual_review_workflows?: string[];
    missing_key_ids?: string[];
    missing_key_count?: number;
    corrupt_count?: number;
    conflict_count?: number;
    missing_key_workflows?: Array<{ path: string; source?: string; key_id?: string | null; reason: string }>;
    corrupt_workflows?: Array<{ path: string; source?: string; status?: string; reason: string }>;
    conflict_workflows?: Array<{ path: string; source?: string; reason: string }>;
  };
  models: DriveModelGovernanceItem[];
  models_other: DriveWildFileItem[];
  summary: {
    total_models: number;
    on_drive_count: number;
    on_drive_bytes: number;
    remote_only_count: number;
    unreferenced_count: number;
    unreferenced_bytes: number;
    unknown_ref_count: number;
    offloadable_count: number;
    offloadable_bytes: number;
    models_other_count: number;
    models_other_bytes: number;
    runtime_active?: boolean;
    runtime_warning?: string | null;
  };
}

export interface DriveCleanupPreview {
  migration_job_id?: string;
  preview_id: string;
  expires_at: string;
  ttl_seconds: number;
  account_id?: string | null;
  account_alias?: string | null;
  action: DriveCleanupAction;
  delete_mode: DriveDeleteMode;
  releases_quota_immediately: boolean;
  item_count: number;
  estimated_bytes: number;
  estimated_quota_bytes: number;
  protected_skipped_count: number;
  stripped_excluded_count?: number;
  stripped_included_count?: number;
  encrypted_excluded_count?: number;
  warnings: string[];
  samples: Array<{ id: string; label: string; bytes: number; upload_mode?: string }>;
  blocked_items?: Array<{ id: string; reason: string }>;
}

export interface DriveCleanupJobItem {
  id: string;
  state: 'pending' | 'in_progress' | 'succeeded' | 'skipped' | 'failed' | 'uncertain_reconcile';
  target_id: string;
  drive_file_id: string;
  label: string;
  bytes: number;
  quota_bytes: number;
  remote_op?: string;
  attempt_count: number;
  last_error?: string | null;
  skip_reason?: string | null;
  reconcile_note?: string | null;
}

export interface DriveCleanupJob {
  job_id: string;
  preview_id: string;
  account_id?: string | null;
  account_alias?: string | null;
  action: DriveCleanupAction;
  delete_mode: DriveDeleteMode;
  state: 'queued' | 'running' | 'reconciling' | 'completed' | 'completed_with_errors' | 'needs_reconcile' | 'failed';
  total_count: number;
  processed_count: number;
  succeeded_count: number;
  skipped_count: number;
  failed_count: number;
  uncertain_count: number;
  freed_bytes: number;
  freed_quota_bytes: number;
  started_at?: string | null;
  finished_at?: string | null;
  error_summary?: string | null;
  items: DriveCleanupJobItem[];
}

export function remainingPreviewSeconds(expiresAt: string | null | undefined, nowMs = Date.now()): number {
  if (!expiresAt) return 0;
  const parsed = Date.parse(expiresAt);
  if (!Number.isFinite(parsed)) return 0;
  return Math.max(0, Math.floor((parsed - nowMs) / 1000));
}

export function createIdempotencyKey(prefix: string): string {
  const rand = typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function'
    ? crypto.randomUUID()
    : `${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 10)}`;
  return `${prefix}-${rand}`.slice(0, 180);
}

export function getDriveStorageModels(
  opts: { accountId?: string | null; refresh?: boolean } = {},
  signal?: AbortSignal,
) {
  const params = new URLSearchParams();
  if (opts.accountId) params.set('account_id', opts.accountId);
  if (opts.refresh) params.set('refresh', 'true');
  const qs = params.toString();
  return apiFetch<DriveModelsGovernanceResponse>(
    `/api/gpu/storage/drive/models${qs ? `?${qs}` : ''}`,
    { cache: 'no-store', signal },
    opts.refresh ? 60000 : 30000,
  );
}

export function previewDriveCleanup(body: {
  account_id?: string | null;
  action: DriveCleanupAction;
  delete_mode?: DriveDeleteMode;
  params?: Record<string, unknown>;
  physical_account?: boolean;
  migration_job_id?: string | null;
}) {
  return apiFetch<DriveCleanupPreview>(
    '/api/gpu/storage/drive/cleanup/preview',
    {
      method: 'POST',
      body: JSON.stringify({
        account_id: body.account_id || undefined,
        action: body.action,
        delete_mode: body.delete_mode || DEFAULT_DRIVE_DELETE_MODE,
        params: body.params || {},
        ...(body.physical_account ? { physical_account: true } : {}),
        ...(body.migration_job_id ? { migration_job_id: body.migration_job_id } : {}),
      }),
    },
    60000,
  );
}

export function executeDriveCleanup(
  previewId: string,
  opts: string | {
    idempotencyKey?: string;
    migration?: { migration_job_id: string; account_id: string; selected_file_ids: string[] };
  } = {},
) {
  const explicitKey = typeof opts === 'string' ? opts : opts.idempotencyKey;
  const idem = explicitKey || createIdempotencyKey(`cleanup-${previewId}`);
  return apiFetch<DriveCleanupJob>(
    '/api/gpu/storage/drive/cleanup/execute',
    {
      method: 'POST',
      headers: { 'Idempotency-Key': idem },
      body: JSON.stringify({
        preview_id: previewId,
        confirmed: true,
        ...(typeof opts !== 'string' ? opts.migration : undefined),
      }),
    },
    120000,
  );
}

export function getDriveCleanupJob(jobId: string, signal?: AbortSignal) {
  return apiFetch<DriveCleanupJob>(
    `/api/gpu/storage/drive/cleanup/jobs/${encodeURIComponent(jobId)}`,
    { cache: 'no-store', signal },
    30000,
  );
}

export function reconcileDriveCleanupJob(jobId: string) {
  return apiFetch<DriveCleanupJob>(
    `/api/gpu/storage/drive/cleanup/jobs/${encodeURIComponent(jobId)}/reconcile`,
    { method: 'POST' },
    60000,
  );
}

export function offloadSingleModelRemote(
  modelId: string,
  body: {
    expected_account_id?: string | null;
    expected_drive_file_id: string;
    expected_version: number;
    delete_mode?: DriveDeleteMode;
    confirmed: true;
  },
) {
  return apiFetch<DriveCleanupJob>(
    `/api/gpu/model-library/${encodeURIComponent(modelId)}/offload-remote`,
    {
      method: 'POST',
      headers: { 'Idempotency-Key': createIdempotencyKey(`model-offload-${modelId}`) },
      body: JSON.stringify({
        ...body,
        delete_mode: body.delete_mode || DEFAULT_DRIVE_DELETE_MODE,
      }),
    },
    60000,
  );
}

export interface DriveOutputsSummary {
  connected: boolean;
  account_id?: string | null;
  account_alias?: string | null;
  owner_folder_id?: string | null;
  scanned_at?: number | null;
  totals: {
    drive_count: number;
    drive_bytes: number;
    image_count: number;
    image_bytes: number;
    video_count: number;
    video_bytes: number;
    favorited_count: number;
    favorited_bytes: number;
    unfavorited_count: number;
    unfavorited_bytes: number;
    imgbed_original_count: number;
    imgbed_original_bytes: number;
    imgbed_stripped_count: number;
    imgbed_stripped_bytes: number;
    offloaded_count: number;
    offloaded_original_bytes: number;
  };
  by_month: Array<{ month: string; count: number; bytes: number; image_count: number; video_count: number }>;
  by_workflow: Array<{ workflow_key: string; workflow_title: string; count: number; bytes: number }>;
  by_subfolder: Array<{ subfolder: string; count: number; bytes: number }>;
  top_largest: Array<{
    id: string;
    filename: string;
    subfolder: string;
    path: string;
    mime: string;
    size: number;
    favorite: boolean;
    modified_at?: string | null;
    workflow_key?: string | null;
    workflow_title?: string;
    imgbed_mode?: 'original' | 'stripped' | null;
    thumbnail_url: string;
  }>;
}

export function getDriveStorageOutputsSummary(
  opts: { accountId?: string | null; refresh?: boolean } = {},
  signal?: AbortSignal,
) {
  const params = new URLSearchParams();
  if (opts.accountId) params.set('account_id', opts.accountId);
  if (opts.refresh) params.set('refresh', 'true');
  const qs = params.toString();
  return apiFetch<DriveOutputsSummary>(
    `/api/gpu/storage/drive/outputs/summary${qs ? `?${qs}` : ''}`,
    { cache: 'no-store', signal },
    opts.refresh ? 60000 : 30000,
  );
}

export function offloadSingleNativeOutput(
  fileId: string,
  body: {
    expected_account_id?: string | null;
    expected_drive_file_id: string;
    delete_mode?: DriveDeleteMode;
    allow_stripped?: boolean;
    confirmed: true;
  },
) {
  return apiFetch<DriveCleanupJob>(
    `/api/gpu/native/outputs/${encodeURIComponent(fileId)}/offload-drive`,
    {
      method: 'POST',
      headers: { 'Idempotency-Key': createIdempotencyKey(`output-offload-${fileId}`) },
      body: JSON.stringify({
        ...body,
        delete_mode: body.delete_mode || DEFAULT_DRIVE_DELETE_MODE,
        allow_stripped: Boolean(body.allow_stripped),
      }),
    },
    60000,
  );
}

export function restoreNativeOutputToDrive(fileId: string) {
  return apiFetch<{
    restored: boolean;
    already_restored?: boolean;
    old_file_id: string;
    new_file_id: string;
    reused_existing_upload?: boolean;
    upload_mode?: 'original' | 'stripped';
  }>(
    `/api/gpu/native/outputs/${encodeURIComponent(fileId)}/restore-drive`,
    { method: 'POST' },
    90000,
  );
}

export interface DriveMiscGovernanceResponse {
  connected: boolean;
  account_id?: string | null;
  account_alias?: string | null;
  scanned_at?: number | null;
  runtime_active: boolean;
  runtime_protection_reason?: string | null;
  native_input: {
    total_count: number;
    total_bytes: number;
    items: DriveWildFileItem[];
  };
  studio_other: {
    total_count: number;
    total_bytes: number;
    by_subdir: Array<{ sub_dir: string; count: number; bytes: number; quota_bytes: number }>;
    items: DriveWildFileItem[];
  };
  env_cache: { count: number; bytes: number; quota_bytes?: number };
  plugins: { count: number; bytes: number; quota_bytes?: number };
}

export function getDriveStorageMisc(
  opts: { accountId?: string | null; refresh?: boolean } = {},
  signal?: AbortSignal,
) {
  const params = new URLSearchParams();
  if (opts.accountId) params.set('account_id', opts.accountId);
  if (opts.refresh) params.set('refresh', 'true');
  const qs = params.toString();
  return apiFetch<DriveMiscGovernanceResponse>(
    `/api/gpu/storage/drive/misc${qs ? `?${qs}` : ''}`,
    { cache: 'no-store', signal },
    opts.refresh ? 60000 : 30000,
  );
}

export function deleteAllNativeEnvCaches(accountId?: string) {
  const normalizedAccountId = accountId?.trim() || undefined;
  return apiFetch<{ deleted_files: number; freed_bytes: number }>(
    '/api/gpu/native/workspace/env-cache',
    {
      method: 'DELETE',
      body: JSON.stringify({
        all: true,
        ...(normalizedAccountId ? { account_id: normalizedAccountId } : {}),
      }),
    },
    60000,
  );
}

export function cleanupNativeOrphanPluginArchives(keepHistory = 3, accountId?: string) {
  const normalizedAccountId = accountId?.trim() || undefined;
  return apiFetch<{ deleted_count: number; freed_bytes: number; keep_history: number }>(
    '/api/gpu/native/workspace/orphan-objects/cleanup',
    {
      method: 'POST',
      body: JSON.stringify({
        keep_history: keepHistory,
        dry_run: false,
        ...(normalizedAccountId ? { account_id: normalizedAccountId } : {}),
      }),
    },
    60000,
  );
}
