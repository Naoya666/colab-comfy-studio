import { apiFetch } from './gpu-api';
import type { DriveEncryptionReauthState } from './drive-encryption-api';

export type DriveMigrationPreset = 'privacy_isolation' | 'capacity_switch';
export type DriveMigrationEncryptionMode = 'preserve' | 'encrypt_plaintext_only' | 'reencrypt_all';
export type DriveMigrationTransport = 'local' | 'colab_cpu';
export type DriveMigrationSourceDisposition = 'keep' | 'trash_after_verify';
export type DriveMigrationOutputsFilter = 'all' | 'favorites' | 'none';
export type DriveMigrationModelsWithSourcePolicy = 'convert_to_remote_only' | 'copy_files' | 'skip';

export interface DriveMigrationCapabilities {
  stage: string;
  preview_enabled: boolean;
  copy_enabled: boolean;
  copy_only_mode: boolean;
  cutover_enabled: boolean;
  extended_assets_enabled: boolean;
  colab_cpu_enabled: boolean;
  source_trash_enabled: boolean;
  permanent_delete_enabled: boolean;
}

export interface DriveMigrationAccountEncryptionInfo {
  enabled: boolean;
  ever_enabled: boolean;
  vault_initialized: boolean;
  active_key_id: string | null;
  input_sync_policy: string | null;
  policy_version: number;
}

export interface DriveMigrationAccountEntry {
  account_id: string;
  alias: string;
  enabled: boolean;
  own_drive_connected: boolean;
  own_drive_auth_state: string;
  own_drive_auth_subreason?: string | null;
  compute_drive_delegated_to?: string | null;
  is_independent_storage: boolean;
  is_default_storage: boolean;
  drive_dependents: Array<{ account_id: string; alias?: string } | string>;
  encryption: DriveMigrationAccountEncryptionInfo;
  can_be_source: boolean;
  can_be_target: boolean;
  colab_connected: boolean;
  allow_allocation: boolean;
  colab_cpu_qualified: boolean;
  confidential_channel_supported: boolean;
  allows_cpu_spec: boolean;
  cu_guard_eligible: boolean;
  colab_ineligible_reasons: string[];
}

export interface DriveMigrationColabAccountEval {
  account_id: string;
  alias: string;
  qualified: boolean;
  enabled: boolean;
  allow_allocation: boolean;
  allows_cpu_spec: boolean;
  colab_connected: boolean;
  confidential_channel_supported: boolean;
  cu_guard_eligible: boolean;
  excluded_from_auto_select: boolean;
  preferred_target: boolean;
  ineligible_reasons: string[];
}

export interface DriveMigrationColabCpuStatus {
  available: boolean;
  runtime_available: boolean;
  capability_enabled: boolean;
  recommended_account_id: string | null;
  selected_account_id?: string | null;
  selected_account_alias?: string | null;
  selection_blocker?: { code: string; message: string } | null;
  selection_warnings?: Array<{ code: string; message: string }>;
  accounts: DriveMigrationColabAccountEval[];
}

export interface DriveMigrationDatasetSummary {
  id: string;
  name: string;
  drive_account_id: string | null;
  item_count: number;
}

export interface DriveMigrationActiveGuard {
  owner_id: string;
  job_id: string;
  source_account_id: string;
  target_account_id: string;
  subdir: string;
  guard_phase: string;
}

export interface DriveMigrationEligibilityResponse {
  subdir: string;
  capabilities: DriveMigrationCapabilities;
  colab_cpu: DriveMigrationColabCpuStatus;
  default_storage_account_id: string | null;
  resolved_default_storage_account_id: string | null;
  active_guard: DriveMigrationActiveGuard | null;
  accounts: DriveMigrationAccountEntry[];
  datasets?: DriveMigrationDatasetSummary[];
  reauth?: DriveEncryptionReauthState;
}

export interface DriveMigrationIncludeScope {
  native_workspace: boolean;
  native_plugins: boolean;
  outputs_filter: DriveMigrationOutputsFilter;
  native_input: boolean;
  models_unlinked: boolean;
  models_with_source_policy: DriveMigrationModelsWithSourcePolicy;
  datasets: boolean;
  dataset_ids: string[];
}

export interface DriveMigrationOptionsDraft {
  encryption_mode: DriveMigrationEncryptionMode;
  include_scope: DriveMigrationIncludeScope;
  transport: DriveMigrationTransport;
  colab_account_id: string | null;
  small_file_local_threshold_mb: number;
  rebind_source_account_delegation: boolean;
  rebind_account_ids: string[];
  switch_default_storage: boolean;
  source_disposition: DriveMigrationSourceDisposition;
  target_new_write_encryption: boolean | null;
  confirm_target_config_impact: boolean;
}

export interface DriveMigrationDiagnostic {
  code: string;
  message: string;
  [key: string]: unknown;
}

export interface DriveMigrationColabTrustBoundary {
  transport: 'colab_cpu';
  requires_explicit_consent: boolean;
  requires_recent_reauth: boolean;
  effective_colab_account_id: string | null;
  effective_colab_account_alias: string | null;
  exclusive_instance_only: boolean;
  forbids_idle_instance_reuse: boolean;
  forbids_external_adopted: boolean;
  forbids_multi_account_rotation: boolean;
  confidential_channel: string;
  refresh_tokens_delivered: boolean;
  target_access_token_delivered: boolean;
  source_access_token_delivered: boolean;
  source_oauth_scope: string;
  source_access_token_ttl_seconds: number;
  single_file_readonly_guaranteed: boolean;
  target_upload_session_uri_delivered: boolean;
  target_upload_session_max_lifetime_seconds: number;
  master_key_delivery_policy: string;
  master_key_notice: string;
  plaintext_and_key_exposure_notice: string;
  source_token_notice: string;
}

export interface DriveMigrationEstimates {
  total_files: number;
  local_files_count: number;
  colab_cpu_files_count: number;
  reused_files_count: number;
  total_source_bytes: number;
  estimated_target_bytes: number;
  required_target_bytes_with_headroom: number;
  plaintext_landing_bytes: number;
  plaintext_landing_by_bucket: Record<string, number>;
  staging_peak_bytes: number;
  vps_staging_peak_bytes: number;
  colab_staging_peak_bytes: number;
  vps_disk_free_bytes: number | null;
  estimated_download_bytes: number;
  estimated_upload_bytes: number;
  estimated_vps_download_bytes: number;
  estimated_vps_upload_bytes: number;
  estimated_colab_download_bytes: number;
  estimated_colab_upload_bytes: number;
  estimated_readback_bytes: number;
  estimated_retry_allowance_bytes: number;
  bucket_counts: Record<string, number>;
  bucket_bytes: Record<string, number>;
}

export interface DriveMigrationPreviewResponse {
  preview_id: string | null;
  can_proceed: boolean;
  expires_at: string | null;
  snapshot_digest: string | null;
  blockers: DriveMigrationDiagnostic[];
  warnings: DriveMigrationDiagnostic[];
  scope: Record<string, unknown> & { topology?: { rebind_account_ids: string[] } };
  options: { include_scope?: { outputs_filter: DriveMigrationOutputsFilter } };
  trust_boundary: DriveMigrationColabTrustBoundary | null;
  estimates: DriveMigrationEstimates;
  capabilities: DriveMigrationCapabilities;
}

export interface MigrationValidation {
  jobId: string;
  targetAccountId: string;
}

export interface DriveMigrationJob {
  id: string;
  owner_id: string;
  preview_id: string;
  source_account_id: string;
  target_account_id: string;
  subdir: string;
  phase_mode: string;
  state: string;
  paused_from_state: string | null;
  version: number;
  lease_epoch: number;
  available_actions: string[];
  options: Record<string, unknown>;
  topology: Record<string, unknown>;
  progress: Record<string, unknown>;
  key_prep: {
    keys_ready: boolean;
    planned_import_key_ids: string[];
    imported_key_ids: string[];
    added_readonly_key_ids: string[];
    target_active_key_id: string | null;
  };
  cutover_committed_at: string | null;
  cutover_summary: Record<string, unknown>;
  validation: Record<string, unknown>;
  finalization: Record<string, unknown>;
  created_at: string;
  updated_at: string;
  replayed?: boolean;
}

export interface DriveMigrationJobItem {
  id: string;
  preview_id: string;
  job_id: string | null;
  old_file_id: string;
  bucket: string;
  category: string | null;
  group_id: string | null;
  source_relpath: string | null;
  source_size: number | null;
  source_encrypted: boolean;
  source_key_id: string | null;
  target_path: string | null;
  new_file_id: string | null;
  target_size: number | null;
  target_key_id: string | null;
  plain_size: number | null;
  plain_sha256: string | null;
  target_origin: string | null;
  effective_transport: string | null;
  checkpoint: string;
  state: string;
  error_code: string | null;
  error_message: string | null;
  cleanup_eligible: boolean;
  trash_evidence?: {
    state?: string | null;
    trashed_by_job?: boolean;
    eligible_for_permanent_delete?: boolean | null;
    trashed_at?: string | null;
    permanently_deleted_at?: string | null;
    reason?: string | null;
  } | null;
  created_at: string;
  updated_at: string;
}

export interface DriveMigrationTransportPreviewResponse {
  preview_id: string | null;
  can_proceed: boolean;
  expires_at: string | null;
  snapshot_digest: string | null;
  job_id: string;
  expected_job_version: number;
  blockers: DriveMigrationDiagnostic[];
  warnings: DriveMigrationDiagnostic[];
  options: Record<string, unknown>;
  trust_boundary: DriveMigrationColabTrustBoundary | null;
  estimates: Record<string, unknown>;
}

export interface DriveMigrationCutoverPreviewResponse {
  preview_id: string | null;
  can_proceed: boolean;
  expires_at: string | null;
  manifest_digest: string | null;
  blockers: DriveMigrationDiagnostic[];
  warnings: DriveMigrationDiagnostic[];
  diff: {
    skipped_file_count: number;
    rebind_account_ids: string[];
    will_switch_default_storage: boolean;
  };
  target_encryption_config?: Record<string, unknown>;
}

export interface DriveMigrationCleanupCandidate {
  item_id: string | null;
  old_file_id?: string | null;
  new_file_id?: string | null;
  bucket?: string | null;
  label?: string | null;
  staged_name?: string | null;
  size: number;
  quota_bytes?: number;
}

export interface DriveMigrationCleanupPreviewResponse {
  preview_id: string;
  job_id: string;
  action: 'target_staged' | 'source_trash';
  source_account_id?: string;
  target_account_id?: string;
  expires_at: string;
  snapshot_digest: string;
  eligible_count: number;
  eligible_bytes: number;
  eligible_items: DriveMigrationCleanupCandidate[];
  retained_items: Array<Record<string, unknown>>;
  restricted_items?: Array<Record<string, unknown>>;
  unknown_items?: Array<Record<string, unknown>>;
  already_trashed_items?: Array<Record<string, unknown>>;
  folder_candidates?: Array<Record<string, unknown>>;
  trash_auto_delete_notice?: string;
  restore_warning_notice?: string;
}

export interface DriveMigrationSourceDispositionEntry {
  item_id: string | null;
  old_file_id: string;
  new_file_id: string | null;
  bucket: string;
  label: string;
  size: number;
  quota_bytes: number;
  target_origin?: string | null;
  trashed_at?: string | null;
  permanently_deleted_at?: string | null;
  can_permanently_delete?: boolean;
  still_using_quota?: boolean;
  quota_state?: string;
  reason?: string;
  state?: string;
}

export interface DriveMigrationSourceCleanupReport {
  job_id: string;
  job_state: string;
  source_account_id: string;
  target_account_id: string;
  generated_at: string;
  counts: {
    trashed: number;
    still_using_quota: number;
    permanently_deleted: number;
    retained: number;
    restricted: number;
    unknown: number;
  };
  bytes: {
    trashed_bytes: number;
    still_using_quota_bytes: number;
    permanently_deleted_bytes: number;
    retained_bytes: number;
    restricted_bytes: number;
    unknown_bytes: number;
  };
  trashed: DriveMigrationSourceDispositionEntry[];
  still_using_quota: DriveMigrationSourceDispositionEntry[];
  permanently_deleted: DriveMigrationSourceDispositionEntry[];
  retained: DriveMigrationSourceDispositionEntry[];
  restricted: DriveMigrationSourceDispositionEntry[];
  unknown: DriveMigrationSourceDispositionEntry[];
  trash_auto_delete_notice: string;
  restore_warning_notice: string;
}

export const TERMINAL_ACCOUNT_MIGRATION_STATES = new Set([
  'completed',
  'completed_with_errors',
  'cancelled',
  'failed',
  'copy_verified',
]);

export const PLAINTEXT_ASSETS_EXCEPTION_NOTICE =
  '模型权重、插件清单与归档、训练数据集均按普通文件搬运，三种加密模式都不会加密这些内容；预演清单将逐类展示明文落盘量。';

export const EXTERNAL_MODEL_SOURCE_RISK_NOTICE =
  '转为仅云端索引（convert_to_remote_only）仅校验当前外部直链可访问，无法保证未来外链永久可用；源权重不会进入搬家回收清单。';

export function createAccountMigrationIdempotencyKey(prefix = 'acct-mig'): string {
  const suffix =
    typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function'
      ? crypto.randomUUID()
      : `${Date.now()}-${Math.random().toString(16).slice(2, 10)}`;
  return `${prefix}-${suffix}`;
}

export function buildPresetOptions(preset: DriveMigrationPreset): DriveMigrationOptionsDraft {
  return {
    encryption_mode: preset === 'privacy_isolation' ? 'reencrypt_all' : 'preserve',
    include_scope: {
      native_workspace: true,
      native_plugins: true,
      outputs_filter: 'all',
      native_input: false,
      models_unlinked: true,
      models_with_source_policy: 'convert_to_remote_only',
      datasets: false,
      dataset_ids: [],
    },
    transport: 'local',
    colab_account_id: null,
    small_file_local_threshold_mb: 4,
    rebind_source_account_delegation: true,
    rebind_account_ids: [],
    switch_default_storage: true,
    source_disposition: 'keep',
    target_new_write_encryption: null,
    confirm_target_config_impact: false,
  };
}

export function accountMigrationStateLabel(state: string): string {
  switch (state) {
    case 'queued':
      return '排队等待中';
    case 'preparing':
      return '准备密钥与暂存';
    case 'running':
      return '逐文件传输校验中';
    case 'paused':
      return '已安全暂停';
    case 'awaiting_cutover':
      return '复制完成 · 等待确认切流';
    case 'publishing':
      return '隔离发布目标文件中';
    case 'cutting_over':
      return '提交单事务切流中';
    case 'validating':
      return '待确认验收';
    case 'repair_required':
      return '需修复与复核';
    case 'awaiting_cleanup':
      return '已验收 · 待确认源盘回收';
    case 'trashing_source':
      return '正在回收源盘文件';
    case 'copy_verified':
      return '隔离复制验证完成';
    case 'completed':
      return '已完成';
    case 'completed_with_errors':
      return '已完成（含待对账或异常项）';
    case 'cancelling':
      return '正在取消';
    case 'cancelled':
      return '已取消';
    case 'failed':
      return '已失败';
    default:
      return state;
  }
}

export function accountMigrationBucketLabel(bucket: string): string {
  switch (bucket) {
    case 'native_workspace':
      return '原生工作区与配置';
    case 'native_plugins':
      return '插件清单与归档';
    case 'native_outputs':
      return '原生作品与附属';
    case 'native_input':
      return '历史输入素材';
    case 'models_unlinked':
      return '私有权重与自训 LoRA';
    case 'models_with_source':
      return '有外链模型';
    case 'datasets':
      return '训练数据集';
    default:
      return bucket;
  }
}

export function accountMigrationProgressPercent(progress?: Record<string, unknown> | null): number {
  if (!progress) return 0;
  const totalBytes = Number(progress.source_bytes_total || 0);
  const doneBytes = Number(progress.source_bytes_completed || 0);
  const totalItems = Number(progress.total_items || 0);
  const doneItems = Number(progress.completed_items || 0);
  if (totalBytes > 0) {
    return Math.max(0, Math.min(100, Math.round((doneBytes / totalBytes) * 100)));
  }
  if (totalItems > 0) {
    return Math.max(0, Math.min(100, Math.round((doneItems / totalItems) * 100)));
  }
  return 0;
}

export function inferWizardStepForJob(job: DriveMigrationJob | null): 1 | 2 | 3 | 4 | 5 {
  if (!job) return 1;
  const st = job.state;
  if (
    st === 'validating'
    || st === 'awaiting_cleanup'
    || st === 'trashing_source'
    || st === 'completed'
    || st === 'completed_with_errors'
    || (st === 'repair_required' && Boolean(job.cutover_committed_at))
  ) {
    return 5;
  }
  return 4;
}

export function getAccountMigrationEligibility(
  opts?: { subdir?: string; signal?: AbortSignal },
): Promise<DriveMigrationEligibilityResponse> {
  const qs = opts?.subdir ? `?subdir=${encodeURIComponent(opts.subdir)}` : '';
  return apiFetch<DriveMigrationEligibilityResponse>(
    `/api/drive/account-migration/eligibility${qs}`,
    { method: 'GET', cache: 'no-store', signal: opts?.signal },
  );
}

export function previewAccountMigration(body: {
  source_account_id: string;
  target_account_id: string;
  options: DriveMigrationOptionsDraft;
  subdir?: string;
  signal?: AbortSignal;
}): Promise<DriveMigrationPreviewResponse> {
  const { signal, ...payload } = body;
  return apiFetch<DriveMigrationPreviewResponse>(
    '/api/drive/account-migration/preview',
    {
      method: 'POST',
      cache: 'no-store',
      body: JSON.stringify(payload),
      signal,
    },
    30 * 60 * 1000,
  );
}

export function createAccountMigrationJob(body: {
  preview_id: string;
  confirmed: boolean;
  idempotency_key: string;
  confirm_key_import?: boolean;
  confirm_colab_trust_boundary?: boolean;
  target_new_write_encryption?: boolean | null;
  confirm_target_config_impact?: boolean;
}): Promise<DriveMigrationJob> {
  const { idempotency_key, ...payload } = body;
  return apiFetch<DriveMigrationJob>(
    '/api/drive/account-migration/jobs',
    {
      method: 'POST',
      cache: 'no-store',
      headers: { 'Idempotency-Key': idempotency_key },
      body: JSON.stringify(payload),
    },
    120000,
  );
}

export function listAccountMigrationJobs(opts?: {
  limit?: number;
  offset?: number;
  signal?: AbortSignal;
}): Promise<{ total: number; limit: number; offset: number; items: DriveMigrationJob[] }> {
  const params = new URLSearchParams();
  if (typeof opts?.limit === 'number') params.set('limit', String(opts.limit));
  if (typeof opts?.offset === 'number') params.set('offset', String(opts.offset));
  const qs = params.toString();
  return apiFetch(
    `/api/drive/account-migration/jobs${qs ? `?${qs}` : ''}`,
    { method: 'GET', cache: 'no-store', signal: opts?.signal },
  );
}

export function getAccountMigrationJob(jobId: string, signal?: AbortSignal): Promise<DriveMigrationJob> {
  return apiFetch<DriveMigrationJob>(
    `/api/drive/account-migration/jobs/${encodeURIComponent(jobId)}`,
    { method: 'GET', cache: 'no-store', signal },
  );
}

export function listAccountMigrationJobItems(
  jobId: string,
  opts?: { bucket?: string; state?: string; limit?: number; offset?: number; signal?: AbortSignal },
): Promise<{ job_id: string; total: number; limit: number; offset: number; items: DriveMigrationJobItem[] }> {
  const params = new URLSearchParams();
  if (opts?.bucket) params.set('bucket', opts.bucket);
  if (opts?.state) params.set('state', opts.state);
  if (typeof opts?.limit === 'number') params.set('limit', String(opts.limit));
  if (typeof opts?.offset === 'number') params.set('offset', String(opts.offset));
  const qs = params.toString();
  return apiFetch(
    `/api/drive/account-migration/jobs/${encodeURIComponent(jobId)}/items${qs ? `?${qs}` : ''}`,
    { method: 'GET', cache: 'no-store', signal: opts?.signal },
  );
}

export function pauseAccountMigrationJob(
  jobId: string,
  opts?: { expectedVersion?: number; idempotencyKey?: string },
): Promise<DriveMigrationJob> {
  const idem = opts?.idempotencyKey || createAccountMigrationIdempotencyKey(`pause-${jobId}`);
  return apiFetch<DriveMigrationJob>(
    `/api/drive/account-migration/jobs/${encodeURIComponent(jobId)}/pause`,
    {
      method: 'POST',
      cache: 'no-store',
      headers: { 'Idempotency-Key': idem },
      body: JSON.stringify(opts?.expectedVersion != null ? { expected_version: opts.expectedVersion } : {}),
    },
  );
}

export function previewAccountMigrationTransport(
  jobId: string,
  body: {
    transport: DriveMigrationTransport;
    colab_account_id?: string | null;
    small_file_local_threshold_mb?: number;
  },
): Promise<DriveMigrationTransportPreviewResponse> {
  return apiFetch<DriveMigrationTransportPreviewResponse>(
    `/api/drive/account-migration/jobs/${encodeURIComponent(jobId)}/transport-preview`,
    {
      method: 'POST',
      cache: 'no-store',
      body: JSON.stringify(body),
    },
    60000,
  );
}

export function resumeAccountMigrationJob(
  jobId: string,
  opts?: {
    expectedVersion?: number;
    transportPreviewId?: string | null;
    confirmColabTrustBoundary?: boolean;
    idempotencyKey?: string;
  },
): Promise<DriveMigrationJob> {
  const idem = opts?.idempotencyKey || createAccountMigrationIdempotencyKey(`resume-${jobId}`);
  const payload: Record<string, unknown> = {};
  if (opts?.expectedVersion != null) payload.expected_version = opts.expectedVersion;
  if (opts?.transportPreviewId) payload.transport_preview_id = opts.transportPreviewId;
  if (opts?.confirmColabTrustBoundary) payload.confirm_colab_trust_boundary = true;
  return apiFetch<DriveMigrationJob>(
    `/api/drive/account-migration/jobs/${encodeURIComponent(jobId)}/resume`,
    {
      method: 'POST',
      cache: 'no-store',
      headers: { 'Idempotency-Key': idem },
      body: JSON.stringify(payload),
    },
  );
}

export function retryFailedAccountMigrationJob(
  jobId: string,
  opts?: { expectedVersion?: number; idempotencyKey?: string },
): Promise<DriveMigrationJob> {
  const idem = opts?.idempotencyKey || createAccountMigrationIdempotencyKey(`retry-${jobId}`);
  return apiFetch<DriveMigrationJob>(
    `/api/drive/account-migration/jobs/${encodeURIComponent(jobId)}/retry-failed`,
    {
      method: 'POST',
      cache: 'no-store',
      headers: { 'Idempotency-Key': idem },
      body: JSON.stringify(opts?.expectedVersion != null ? { expected_version: opts.expectedVersion } : {}),
    },
  );
}

export function cancelAccountMigrationJob(
  jobId: string,
  opts?: { expectedVersion?: number; idempotencyKey?: string },
): Promise<DriveMigrationJob> {
  const idem = opts?.idempotencyKey || createAccountMigrationIdempotencyKey(`cancel-${jobId}`);
  return apiFetch<DriveMigrationJob>(
    `/api/drive/account-migration/jobs/${encodeURIComponent(jobId)}/cancel`,
    {
      method: 'POST',
      cache: 'no-store',
      headers: { 'Idempotency-Key': idem },
      body: JSON.stringify(opts?.expectedVersion != null ? { expected_version: opts.expectedVersion } : {}),
    },
    120000,
  );
}

export function previewAccountMigrationCutover(
  jobId: string,
  body?: {
    excluded_groups?: string[];
    excluded_file_ids?: string[];
    excluded_offloaded_file_ids?: string[];
    target_new_write_encryption?: boolean | null;
    confirm_target_config_impact?: boolean;
  },
): Promise<DriveMigrationCutoverPreviewResponse> {
  return apiFetch<DriveMigrationCutoverPreviewResponse>(
    `/api/drive/account-migration/jobs/${encodeURIComponent(jobId)}/cutover-preview`,
    {
      method: 'POST',
      cache: 'no-store',
      body: JSON.stringify(body || {}),
    },
    120000,
  );
}

export function executeAccountMigrationCutover(
  jobId: string,
  body: {
    preview_id: string;
    confirmed: boolean;
    expected_version?: number;
    idempotency_key?: string;
  },
): Promise<DriveMigrationJob> {
  const idem = body.idempotency_key || createAccountMigrationIdempotencyKey(`cutover-${jobId}`);
  return apiFetch<DriveMigrationJob>(
    `/api/drive/account-migration/jobs/${encodeURIComponent(jobId)}/cutover`,
    {
      method: 'POST',
      cache: 'no-store',
      headers: { 'Idempotency-Key': idem },
      body: JSON.stringify({
        preview_id: body.preview_id,
        confirmed: body.confirmed,
        ...(body.expected_version != null ? { expected_version: body.expected_version } : {}),
      }),
    },
    300000,
  );
}

export function validateAccountMigrationJob(
  jobId: string,
  opts?: { expectedVersion?: number; idempotencyKey?: string },
): Promise<DriveMigrationJob> {
  const idem = opts?.idempotencyKey || createAccountMigrationIdempotencyKey(`validate-${jobId}`);
  return apiFetch<DriveMigrationJob>(
    `/api/drive/account-migration/jobs/${encodeURIComponent(jobId)}/validate`,
    {
      method: 'POST',
      cache: 'no-store',
      headers: { 'Idempotency-Key': idem },
      body: JSON.stringify(opts?.expectedVersion != null ? { expected_version: opts.expectedVersion } : {}),
    },
    120000,
  );
}

export function acceptAccountMigrationJob(
  jobId: string,
  opts?: { abandonSourceCleanup?: boolean; expectedVersion?: number; idempotencyKey?: string },
): Promise<DriveMigrationJob> {
  const idem = opts?.idempotencyKey || createAccountMigrationIdempotencyKey(`accept-${jobId}`);
  return apiFetch<DriveMigrationJob>(
    `/api/drive/account-migration/jobs/${encodeURIComponent(jobId)}/accept`,
    {
      method: 'POST',
      cache: 'no-store',
      headers: { 'Idempotency-Key': idem },
      body: JSON.stringify({
        abandon_source_cleanup: Boolean(opts?.abandonSourceCleanup),
        ...(opts?.expectedVersion != null ? { expected_version: opts.expectedVersion } : {}),
      }),
    },
  );
}

export function previewAccountMigrationCleanup(
  jobId: string,
  action: 'target_staged' | 'source_trash',
): Promise<DriveMigrationCleanupPreviewResponse> {
  return apiFetch<DriveMigrationCleanupPreviewResponse>(
    `/api/drive/account-migration/jobs/${encodeURIComponent(jobId)}/cleanup-preview`,
    {
      method: 'POST',
      cache: 'no-store',
      body: JSON.stringify({ action }),
    },
    120000,
  );
}

export function executeAccountMigrationCleanup(
  jobId: string,
  body: {
    action: 'target_staged' | 'source_trash';
    preview_id: string;
    confirmed: boolean;
    selected_file_ids?: string[];
    cleanup_empty_created_dirs?: boolean;
    expected_version?: number;
    idempotency_key?: string;
  },
): Promise<Record<string, unknown>> {
  const idem = body.idempotency_key || createAccountMigrationIdempotencyKey(`cleanup-${body.action}-${jobId}`);
  const { idempotency_key: _unused, ...payload } = body;
  return apiFetch<Record<string, unknown>>(
    `/api/drive/account-migration/jobs/${encodeURIComponent(jobId)}/cleanup`,
    {
      method: 'POST',
      cache: 'no-store',
      headers: { 'Idempotency-Key': idem },
      body: JSON.stringify(payload),
    },
    300000,
  );
}

export function reconcileAccountMigrationSourceCleanup(
  jobId: string,
): Promise<{
  job_id: string;
  reconciled_trashed: string[];
  reconciled_active: string[];
  reconciled_external: string[];
  still_unknown: string[];
  report: DriveMigrationSourceCleanupReport;
  job?: DriveMigrationJob | null;
}> {
  return apiFetch(
    `/api/drive/account-migration/jobs/${encodeURIComponent(jobId)}/cleanup-reconcile`,
    { method: 'POST', cache: 'no-store' },
    120000,
  );
}

export function getAccountMigrationSourceCleanupReport(
  jobId: string,
  signal?: AbortSignal,
): Promise<DriveMigrationSourceCleanupReport> {
  return apiFetch<DriveMigrationSourceCleanupReport>(
    `/api/drive/account-migration/jobs/${encodeURIComponent(jobId)}/source-cleanup-report`,
    { method: 'GET', cache: 'no-store', signal },
    60000,
  );
}
