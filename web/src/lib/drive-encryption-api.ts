import { apiFetch } from './gpu-api';

export type DriveEncryptionInputPolicy = 'encrypted' | 'ephemeral';
export type DriveEncryptionKeyState = 'pending' | 'active' | 'decrypt_only';
export type DriveEncryptionMigrationDirection = 'encrypt' | 'rekey' | 'decrypt';
export type DriveEncryptionMigrationCategory =
  | 'output'
  | 'workflow'
  | 'archived'
  | 'warmup'
  | 'input'
  | 'user';
export type DriveEncryptionHistoryInputMode = 'keep' | 'encrypt' | 'trash';
export type DriveEncryptionMigrationJobState =
  | 'queued'
  | 'running'
  | 'paused'
  | 'completed'
  | 'partial'
  | 'failed'
  | 'cancelled';
export type DriveEncryptionMigrationAction = 'pause' | 'resume' | 'retry-failed' | 'cancel';

export const DRIVE_ENCRYPTION_MIGRATION_CATEGORIES: readonly DriveEncryptionMigrationCategory[] = [
  'output',
  'workflow',
  'archived',
  'warmup',
  'input',
  'user',
] as const;

export const PLAINTEXT_EXPOSURE_WARNING =
  '明文解密回滚会重新将作品、工作流与配置的文件名、内容、提示词及预览图暴露给 Google Drive；回滚期间冻结写入，未完成回滚前不会自动关闭双读或降级剩余密文。';

export const TRUST_BOUNDARY_NOTICE = 'Google Drive 客户端加密，VPS 和运行中的可信 Colab 可解密';

export const OFFLINE_DECRYPT_COMMANDS = [
  'python scripts/cgs_decrypt.py inspect --key-file current.key --input ./downloaded/',
  'python scripts/cgs_decrypt.py verify --key-file current.key --key-file old.key --input ./downloaded/',
  'python scripts/cgs_decrypt.py decrypt --key-file current.key --key-file old.key --input ./downloaded/ --output ./restored/',
] as const;

export interface DriveEncryptionKeyVersion {
  key_id: string;
  state: DriveEncryptionKeyState;
  created_at: string;
  backup_confirmed_at: string | null;
  backup_confirmed: boolean;
}

export interface DriveEncryptionScope {
  owner_id: string;
  drive_account_id: string;
  drive_account_alias: string | null;
  native_drive_subdir: string;
  scope_digest: string;
}

export interface DriveEncryptionReauthState {
  recent: boolean;
  expires_in_seconds: number;
  max_age_seconds: number;
  auth_method: string | null;
  password_enabled: boolean;
  oidc_enabled: boolean;
}

export interface DriveEncryptionActiveJobSummary {
  id: string;
  direction: 'encrypt' | 'rekey' | 'decrypt' | string;
  state: string;
  policy_version: number;
  target_key_id: string | null;
  progress: Record<string, unknown>;
  created_at: string | null;
  updated_at: string | null;
}

export interface DriveEncryptionStatus {
  connected: boolean;
  scope: DriveEncryptionScope | null;
  enabled: boolean;
  input_sync_policy: DriveEncryptionInputPolicy;
  policy_version: number;
  ever_enabled: boolean;
  vault_present: boolean;
  vault_error: string | null;
  vault_error_message: string | null;
  active_key_id: string | null;
  keys: DriveEncryptionKeyVersion[];
  missing_key_ids: string[];
  active_migration_job: DriveEncryptionActiveJobSummary | null;
  idle: boolean;
  blocking_reason: string | null;
  updated_at: string | null;
  reauth: DriveEncryptionReauthState;
}

export interface DriveEncryptionGenerateKeyResult {
  scope_digest: string;
  key: DriveEncryptionKeyVersion;
  backup_filename: string;
  backup_content: string;
  policy_version: number;
}

export interface DriveEncryptionDiscardPendingResult {
  scope_digest: string;
  discarded_key_ids: string[];
}

export interface DriveEncryptionImportKeyResult {
  scope_digest: string;
  key: DriveEncryptionKeyVersion;
  already_existed: boolean;
  active_key_id: string | null;
}

export interface DriveEncryptionConfirmBackupResult {
  scope_digest: string;
  key: DriveEncryptionKeyVersion;
}

export interface DriveEncryptionScopeOptions {
  accountId?: string | null;
  subdir?: string | null;
}

export interface DriveEncryptionConfigPatch extends DriveEncryptionScopeOptions {
  expected_policy_version: number;
  confirmed: boolean;
  enabled?: boolean;
  input_sync_policy?: DriveEncryptionInputPolicy;
  active_key_id?: string;
}

export interface DriveEncryptionMigrationCategoryStats {
  count: number;
  plain_bytes: number;
  estimated_extra_cloud_bytes: number;
  already_target_count: number;
}

export interface DriveEncryptionMigrationBlockingReason {
  code: string;
  message: string;
}

export interface DriveEncryptionMigrationConflict {
  reason: string;
  category?: string;
  relpath?: string;
  file_id?: string;
  file_ids?: string[];
  plaintext_file_id?: string;
  encrypted_file_id?: string;
  superseded_by_file_id?: string;
  message: string;
}

export interface DriveEncryptionMigrationEmptyDir {
  category: string;
  folder_id: string;
  parent_id: string | null;
  relpath: string;
}

export interface DriveEncryptionMigrationPreview {
  preview_id: string;
  scope: DriveEncryptionScope;
  direction: DriveEncryptionMigrationDirection;
  policy_version: number;
  target_key_id: string | null;
  categories: DriveEncryptionMigrationCategory[];
  history_input_mode: DriveEncryptionHistoryInputMode;
  pagination_complete: boolean;
  confirmable: boolean;
  blocking_reasons: DriveEncryptionMigrationBlockingReason[];
  total_files: number;
  total_plain_bytes: number;
  estimated_extra_cloud_bytes: number;
  skipped_history_input_count: number;
  per_category: Record<string, DriveEncryptionMigrationCategoryStats>;
  conflicts: DriveEncryptionMigrationConflict[];
  missing_keys: Array<{ key_id: string; count: number; categories?: string[] }>;
  unreadable_files: Array<{ file_id: string; category?: string; status?: string; relpath?: string; message?: string }>;
  empty_dirs: DriveEncryptionMigrationEmptyDir[];
  quota: {
    limit: number | null;
    usage: number | null;
    usage_in_drive: number | null;
    usage_in_trash: number | null;
    available: number | null;
    sufficient: boolean;
  };
  vps_disk: {
    free_bytes: number;
    max_single_file_required_bytes: number;
    safety_margin_bytes: number;
    sufficient: boolean;
  };
  warnings: string[];
  created_at: string;
  expires_at: string;
}

export interface DriveEncryptionMigrationItem {
  id: string;
  job_id: string;
  category: string;
  action: string;
  old_file_id: string;
  source_version: string | null;
  source_parent_id: string | null;
  new_file_id: string | null;
  target_version: string | null;
  target_path: string | null;
  relpath: string | null;
  plain_size: number;
  plain_sha256: string | null;
  target_size: number | null;
  confirmed_offset: number;
  checkpoint: string;
  state: 'pending' | 'in_progress' | 'done' | 'failed' | 'conflict' | 'skipped' | 'cancelled' | string;
  error_code: string | null;
  error_message: string | null;
  created_at: string | null;
  updated_at: string | null;
}

export interface DriveEncryptionMigrationProgress {
  total_items: number;
  pending_items: number;
  in_progress_items: number;
  completed_items: number;
  failed_items: number;
  conflict_items: number;
  skipped_items: number;
  cancelled_items: number;
  total_plain_bytes: number;
  completed_plain_bytes: number;
  pause_reason?: string | null;
  pause_message?: string | null;
  empty_dirs_trashed?: string[];
  empty_dirs_skipped?: string[];
  remaining_plaintext_warning?: string | null;
  trash_retention_notice?: string | null;
}

export interface DriveEncryptionMigrationJob {
  id: string;
  owner_id: string;
  account_id: string;
  subdir: string;
  direction: DriveEncryptionMigrationDirection;
  preview_id: string;
  policy_version: number;
  target_key_id: string | null;
  state: DriveEncryptionMigrationJobState;
  resumable: boolean;
  progress: DriveEncryptionMigrationProgress;
  created_at: string | null;
  updated_at: string | null;
  items?: DriveEncryptionMigrationItem[];
}

export interface DriveEncryptionMigrationPreviewRequest extends DriveEncryptionScopeOptions {
  signal?: AbortSignal;
  direction: DriveEncryptionMigrationDirection;
  categories?: DriveEncryptionMigrationCategory[];
  history_input_mode?: DriveEncryptionHistoryInputMode;
}

export interface DriveEncryptionMigrationStartRequest extends DriveEncryptionScopeOptions {
  preview_id: string;
  confirmed: boolean;
  idempotency_key: string;
  confirm_plaintext_exposure?: boolean;
  confirm_trash_history_input?: boolean;
  confirm_trash_empty_dirs?: boolean;
  empty_dir_ids?: string[];
  selected_file_ids?: string[];
}

function buildScopeQuery(options?: DriveEncryptionScopeOptions): string {
  const params = new URLSearchParams();
  if (options?.accountId && options.accountId.trim()) params.set('account_id', options.accountId.trim());
  if (options?.subdir && options.subdir.trim()) params.set('subdir', options.subdir.trim());
  const q = params.toString();
  return q ? `?${q}` : '';
}

function withScopeBody(
  body: Record<string, unknown>,
  options?: DriveEncryptionScopeOptions,
): Record<string, unknown> {
  const out: Record<string, unknown> = { ...body };
  if (options?.accountId && options.accountId.trim()) out.account_id = options.accountId.trim();
  if (options?.subdir && options.subdir.trim()) out.subdir = options.subdir.trim();
  return out;
}

export function getDriveEncryptionStatus(
  options?: DriveEncryptionScopeOptions & { signal?: AbortSignal },
): Promise<DriveEncryptionStatus> {
  return apiFetch<DriveEncryptionStatus>(
    `/api/drive/encryption/status${buildScopeQuery(options)}`,
    { method: 'GET', cache: 'no-store', signal: options?.signal },
  );
}

export function generateDriveEncryptionKey(
  options?: DriveEncryptionScopeOptions & { replacePending?: boolean },
): Promise<DriveEncryptionGenerateKeyResult> {
  return apiFetch<DriveEncryptionGenerateKeyResult>(
    '/api/drive/encryption/keys/generate',
    {
      method: 'POST',
      cache: 'no-store',
      body: JSON.stringify(
        withScopeBody({ replace_pending: Boolean(options?.replacePending) }, options),
      ),
    },
  );
}

export function discardPendingDriveEncryptionKey(
  options?: DriveEncryptionScopeOptions & { keyId?: string | null },
): Promise<DriveEncryptionDiscardPendingResult> {
  const payload: Record<string, unknown> = {};
  if (options?.keyId && options.keyId.trim()) payload.key_id = options.keyId.trim();
  return apiFetch<DriveEncryptionDiscardPendingResult>(
    '/api/drive/encryption/keys/discard-pending',
    {
      method: 'POST',
      cache: 'no-store',
      body: JSON.stringify(withScopeBody(payload, options)),
    },
  );
}

export function importDriveEncryptionKey(
  backupContent: string,
  options?: DriveEncryptionScopeOptions,
): Promise<DriveEncryptionImportKeyResult> {
  return apiFetch<DriveEncryptionImportKeyResult>(
    '/api/drive/encryption/keys/import',
    {
      method: 'POST',
      cache: 'no-store',
      body: JSON.stringify(withScopeBody({ backup_content: backupContent }, options)),
    },
  );
}

export function confirmDriveEncryptionBackup(
  keyId: string,
  backupContent: string,
  options?: DriveEncryptionScopeOptions,
): Promise<DriveEncryptionConfirmBackupResult> {
  return apiFetch<DriveEncryptionConfirmBackupResult>(
    '/api/drive/encryption/keys/confirm-backup',
    {
      method: 'POST',
      cache: 'no-store',
      body: JSON.stringify(withScopeBody({ key_id: keyId, backup_content: backupContent }, options)),
    },
  );
}

export function updateDriveEncryptionConfig(
  patch: DriveEncryptionConfigPatch,
): Promise<DriveEncryptionStatus> {
  const body: Record<string, unknown> = {
    expected_policy_version: patch.expected_policy_version,
    confirmed: patch.confirmed,
  };
  if (typeof patch.enabled === 'boolean') body.enabled = patch.enabled;
  if (patch.input_sync_policy) body.input_sync_policy = patch.input_sync_policy;
  if (patch.active_key_id) body.active_key_id = patch.active_key_id;
  return apiFetch<DriveEncryptionStatus>(
    '/api/drive/encryption/config',
    {
      method: 'PATCH',
      cache: 'no-store',
      body: JSON.stringify(withScopeBody(body, patch)),
    },
  );
}

export function previewDriveEncryptionMigration(
  req: DriveEncryptionMigrationPreviewRequest,
): Promise<DriveEncryptionMigrationPreview> {
  const body: Record<string, unknown> = {
    direction: req.direction,
    history_input_mode: req.history_input_mode || 'keep',
  };
  if (req.categories !== undefined) {
    body.categories = req.categories;
  }
  return apiFetch<DriveEncryptionMigrationPreview>(
    '/api/drive/encryption/migrate/preview',
    {
      method: 'POST',
      cache: 'no-store',
      body: JSON.stringify(withScopeBody(body, req)),
      signal: req.signal,
    },
    // Recursive listing and header reads can take minutes for a large workspace.
    30 * 60 * 1000,
  );
}

export function startDriveEncryptionMigration(
  req: DriveEncryptionMigrationStartRequest,
): Promise<DriveEncryptionMigrationJob> {
  const body: Record<string, unknown> = {
    preview_id: req.preview_id,
    confirmed: req.confirmed,
  };
  if (req.confirm_plaintext_exposure) body.confirm_plaintext_exposure = true;
  if (req.confirm_trash_history_input) body.confirm_trash_history_input = true;
  if (req.confirm_trash_empty_dirs) body.confirm_trash_empty_dirs = true;
  if (req.empty_dir_ids && req.empty_dir_ids.length > 0) body.empty_dir_ids = req.empty_dir_ids;
  if (req.selected_file_ids !== undefined) {
    body.selected_file_ids = req.selected_file_ids;
  }
  return apiFetch<DriveEncryptionMigrationJob>(
    '/api/drive/encryption/migrate/start',
    {
      method: 'POST',
      cache: 'no-store',
      headers: {
        'Idempotency-Key': req.idempotency_key,
      },
      body: JSON.stringify(withScopeBody(body, req)),
    },
  );
}

export function listDriveEncryptionMigrationJobs(
  options?: DriveEncryptionScopeOptions & { limit?: number; signal?: AbortSignal },
): Promise<{ jobs: DriveEncryptionMigrationJob[] }> {
  const params = new URLSearchParams();
  if (options?.accountId && options.accountId.trim()) params.set('account_id', options.accountId.trim());
  if (options?.subdir && options.subdir.trim()) params.set('subdir', options.subdir.trim());
  if (typeof options?.limit === 'number' && Number.isFinite(options.limit)) {
    params.set('limit', String(Math.max(1, Math.min(100, Math.round(options.limit)))));
  }
  const q = params.toString();
  return apiFetch<{ jobs: DriveEncryptionMigrationJob[] }>(
    `/api/drive/encryption/migrate/jobs${q ? `?${q}` : ''}`,
    { method: 'GET', cache: 'no-store', signal: options?.signal },
  );
}

export function getDriveEncryptionMigrationJob(
  jobId: string,
  options?: { includeItems?: boolean; signal?: AbortSignal },
): Promise<DriveEncryptionMigrationJob> {
  const includeItems = options?.includeItems !== false;
  const q = includeItems ? '' : '?include_items=false';
  return apiFetch<DriveEncryptionMigrationJob>(
    `/api/drive/encryption/migrate/jobs/${encodeURIComponent(jobId)}${q}`,
    { method: 'GET', cache: 'no-store', signal: options?.signal },
  );
}

export function controlDriveEncryptionMigrationJob(
  jobId: string,
  action: DriveEncryptionMigrationAction,
): Promise<DriveEncryptionMigrationJob> {
  return apiFetch<DriveEncryptionMigrationJob>(
    `/api/drive/encryption/migrate/jobs/${encodeURIComponent(jobId)}/${action}`,
    {
      method: 'POST',
      cache: 'no-store',
    },
  );
}

// ---------------------------------------------------------------------------
// Pure UI / Validation Helpers (no browser storage of raw key material)
// ---------------------------------------------------------------------------

const HEX32_RE = /^[0-9a-f]{32}$/;

export function getPendingKeyVersion(
  status: DriveEncryptionStatus | null,
): DriveEncryptionKeyVersion | null {
  if (!status) return null;
  return status.keys.find((item) => item.state === 'pending') ?? null;
}

export function getConfirmedActivatableKeys(
  status: DriveEncryptionStatus | null,
): DriveEncryptionKeyVersion[] {
  if (!status) return [];
  return status.keys.filter((item) => item.backup_confirmed);
}

export function canEnableDriveEncryption(
  status: DriveEncryptionStatus | null,
): { allowed: boolean; reason: string | null } {
  if (!status) return { allowed: false, reason: '正在加载加密配置状态' };
  if (!status.connected) return { allowed: false, reason: '请先在「账号与授权」连接 Google Drive 账号' };
  if (status.vault_error) {
    return {
      allowed: false,
      reason: status.vault_error_message || '密钥环异常，已阻止开启或修改加密模式',
    };
  }
  if (!status.idle) {
    return {
      allowed: false,
      reason: status.blocking_reason || '当前存在活跃会话或迁移任务，请先排空并关闭后再切换配置',
    };
  }
  const confirmedKeys = getConfirmedActivatableKeys(status);
  if (confirmedKeys.length === 0) {
    return {
      allowed: false,
      reason: '请先生成主密钥、下载 .key 备份文件并重新上传完成回填确认，才能开启客户端加密',
    };
  }
  return { allowed: true, reason: null };
}

export function parseLocalKeyFilePreview(
  raw: string,
): { valid: boolean; keyId?: string; error?: string } {
  const trimmed = raw.trim();
  if (!trimmed) return { valid: false, error: '备份文件内容为空' };
  let parsed: unknown;
  try {
    parsed = JSON.parse(trimmed);
  } catch {
    return { valid: false, error: '备份文件不是有效的 JSON 格式' };
  }
  if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) {
    return { valid: false, error: '备份文件根节点必须为 JSON 对象' };
  }
  const obj = parsed as Record<string, unknown>;
  if (obj.format !== 'CGS-VAULT-KEY-1') {
    return { valid: false, error: '不支持的密钥文件格式（预期 CGS-VAULT-KEY-1）' };
  }
  if (typeof obj.key_id !== 'string' || !HEX32_RE.test(obj.key_id)) {
    return { valid: false, error: '密钥文件 key_id 必须为 32 位小写十六进制指纹' };
  }
  if (typeof obj.key !== 'string' || !obj.key.trim()) {
    return { valid: false, error: '密钥文件缺少 key 字段' };
  }
  return { valid: true, keyId: obj.key_id };
}

export function keyStateLabel(state: DriveEncryptionKeyState): string {
  switch (state) {
    case 'active':
      return '当前活动';
    case 'decrypt_only':
      return '历史只读解密';
    case 'pending':
      return '待确认备份';
  }
}

export function triggerKeyFileDownload(filename: string, content: string): void {
  const safeName = filename.replace(/[^a-zA-Z0-9._-]/g, '_') || 'cgs-drive-key.key';
  const blob = new Blob([content], { type: 'application/json;charset=utf-8' });
  const url = URL.createObjectURL(blob);
  try {
    const link = document.createElement('a');
    link.href = url;
    link.download = safeName;
    link.rel = 'noopener noreferrer';
    link.style.display = 'none';
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
  } finally {
    // Immediately revoke in-memory object URL so key material is not retained.
    URL.revokeObjectURL(url);
  }
}

export type EncryptionBadgeKind = 'encrypted' | 'missing_key' | 'corrupt' | 'conflict';
export type EncryptionBadgeTone = 'encrypted' | 'warn' | 'danger';

export interface EncryptionBadgeInfo {
  kind: EncryptionBadgeKind;
  tone: EncryptionBadgeTone;
  label: string;
  shortLabel: string;
  title: string;
  keyId?: string | null;
}

export function describeEncryptionBadge(item: {
  encrypted?: boolean;
  readable?: boolean;
  encrypted_status?: string | null;
  encryption_status?: string | null;
  key_id?: string | null;
  encrypted_error?: string | null;
  conflict?: boolean;
  conflict_reason?: string | null;
  parse_error?: string | null;
}): EncryptionBadgeInfo | null {
  const status = String(item.encryption_status ?? item.encrypted_status ?? '').trim().toLowerCase();
  const keyId = typeof item.key_id === 'string' && item.key_id.trim() ? item.key_id.trim() : null;
  const shortKid = keyId ? keyId.slice(0, 8) : null;

  if (
    item.conflict
    || status === 'conflict'
    || status === 'property_conflict'
    || status === 'category_conflict'
  ) {
    const detail = item.conflict_reason || item.encrypted_error || item.parse_error || '存在明密文或属性冲突，已隔离保护';
    return {
      kind: 'conflict',
      tone: 'danger',
      label: '冲突',
      shortLabel: '冲突',
      title: detail,
      keyId,
    };
  }

  if (status === 'missing_key') {
    const label = shortKid ? `缺钥 · ${shortKid}` : '缺钥';
    const detail = item.encrypted_error
      || item.parse_error
      || (keyId ? `缺少解密密钥（指纹：${keyId}），请在「设置 → Google Drive 客户端加密」导入对应 .key 备份` : '缺少解密密钥');
    return {
      kind: 'missing_key',
      tone: 'warn',
      label,
      shortLabel: label,
      title: detail,
      keyId,
    };
  }

  if (
    item.readable === false
    || (status !== '' && status !== 'ok' && status !== 'plaintext')
  ) {
    const isLegacy = status === 'legacy_x25519' || status === 'unsupported_version';
    const label = isLegacy ? '不兼容密文' : '损坏';
    const detail = item.encrypted_error
      || item.parse_error
      || (isLegacy ? `密文版本或格式不兼容（${status}），已隔离保护` : '密文头部或内容验解失败，已隔离保护');
    return {
      kind: 'corrupt',
      tone: 'danger',
      label,
      shortLabel: label,
      title: detail,
      keyId,
    };
  }

  if (item.encrypted) {
    return {
      kind: 'encrypted',
      tone: 'encrypted',
      label: '已加密',
      shortLabel: '已加密',
      title: keyId ? `Google Drive 客户端加密（密钥指纹：${keyId}）` : 'Google Drive 客户端加密',
      keyId,
    };
  }

  return null;
}

export function isReferenceAnalysisIncomplete(
  scan?: { scan_complete?: boolean; reference_analysis_incomplete?: boolean } | null,
): boolean {
  if (!scan) return false;
  if (typeof scan.reference_analysis_incomplete === 'boolean') {
    return scan.reference_analysis_incomplete;
  }
  return scan.scan_complete === false;
}

export function requiresImgBedPlaintextExportConfirmation(
  assets: Array<{ encrypted?: boolean; readable?: boolean }>,
): { required: boolean; encryptedCount: number } {
  let encryptedCount = 0;
  for (const item of assets) {
    if (item.encrypted && item.readable !== false) {
      encryptedCount += 1;
    }
  }
  return { required: encryptedCount > 0, encryptedCount };
}

// ---------------------------------------------------------------------------
// Phase 4d: Migration UI Gate, Progress & Formatting Helpers
// ---------------------------------------------------------------------------

export function generateMigrationIdempotencyKey(direction: DriveEncryptionMigrationDirection): string {
  const suffix =
    typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function'
      ? crypto.randomUUID()
      : `${Date.now()}-${Math.random().toString(16).slice(2, 10)}`;
  return `drive-enc-${direction}-${suffix}`;
}

export function formatMigrationBytes(bytes: number | null | undefined): string {
  if (bytes === null || bytes === undefined || !Number.isFinite(bytes)) return '未知';
  const abs = Math.max(0, bytes);
  if (abs < 1024) return `${Math.round(abs)} B`;
  const units = ['KiB', 'MiB', 'GiB', 'TiB'];
  let val = abs / 1024;
  let idx = 0;
  while (val >= 1024 && idx < units.length - 1) {
    val /= 1024;
    idx += 1;
  }
  return `${val >= 100 ? val.toFixed(0) : val >= 10 ? val.toFixed(1) : val.toFixed(2)} ${units[idx]}`;
}

export function migrationDirectionLabel(direction: DriveEncryptionMigrationDirection | string): string {
  switch (direction) {
    case 'encrypt':
      return '存量加密迁移';
    case 'rekey':
      return '密钥轮换重加密';
    case 'decrypt':
      return '明文解密回滚';
    default:
      return direction;
  }
}

export function migrationCategoryLabel(category: DriveEncryptionMigrationCategory | string): string {
  switch (category) {
    case 'output':
      return '作品与附属文件 (output/)';
    case 'workflow':
      return '画布工作流 (workflows/)';
    case 'archived':
      return '归档工作流 (workflows-archived/)';
    case 'warmup':
      return 'API / 预热工作流 (warmup/)';
    case 'input':
      return '历史参考图输入 (input/)';
    case 'user':
      return '用户配置 (user/)';
    default:
      return category;
  }
}

export function migrationJobStateLabel(state: DriveEncryptionMigrationJobState | string): string {
  switch (state) {
    case 'queued':
      return '排队中';
    case 'running':
      return '执行中';
    case 'paused':
      return '已暂停';
    case 'completed':
      return '已完成';
    case 'partial':
      return '部分完成';
    case 'failed':
      return '失败';
    case 'cancelled':
      return '已取消';
    default:
      return state;
  }
}

export function isActiveMigrationJobState(state: string | null | undefined): boolean {
  return state === 'queued' || state === 'running' || state === 'paused';
}

export function migrationProgressPercent(progress?: Partial<DriveEncryptionMigrationProgress> | null): number {
  if (!progress) return 0;
  const totalBytes = Number(progress.total_plain_bytes || 0);
  const doneBytes = Number(progress.completed_plain_bytes || 0);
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

export function canPreviewMigrationDirection(
  status: DriveEncryptionStatus | null,
  direction: DriveEncryptionMigrationDirection,
): { allowed: boolean; reason: string | null } {
  if (!status) return { allowed: false, reason: '正在加载加密配置状态' };
  if (!status.connected) return { allowed: false, reason: '请先连接 Google Drive 账号' };
  if (status.vault_error) {
    return {
      allowed: false,
      reason: status.vault_error_message || '密钥环异常，已阻止存量迁移与回滚',
    };
  }
  const activeKey = status.keys.find((k) => k.key_id === status.active_key_id) ?? null;
  if (direction === 'encrypt') {
    if (!status.enabled) {
      return { allowed: false, reason: '请先开启客户端加密主开关（让新写入遵循加密策略），再执行存量加密迁移' };
    }
    if (!activeKey || !activeKey.backup_confirmed) {
      return { allowed: false, reason: '请先完成当前活动主密钥的 .key 备份回填确认，才能执行存量加密迁移' };
    }
    return { allowed: true, reason: null };
  }
  if (direction === 'rekey') {
    if (!activeKey || !activeKey.backup_confirmed) {
      return { allowed: false, reason: '请先生成、确认备份并激活新版本主密钥，再执行密钥轮换重加密' };
    }
    return { allowed: true, reason: null };
  }
  // direction === 'decrypt'
  if (!status.vault_present || status.keys.length === 0) {
    return { allowed: false, reason: '当前作用域尚未存在可用的解密密钥，无法执行明文解密回滚' };
  }
  return { allowed: true, reason: null };
}

export function canStartMigrationFromPreview(options: {
  status: DriveEncryptionStatus | null;
  preview: DriveEncryptionMigrationPreview | null;
  selectedCategories?: DriveEncryptionMigrationCategory[];
  historyInputMode?: DriveEncryptionHistoryInputMode;
  confirmed: boolean;
  confirmPlaintextExposure: boolean;
  confirmTrashHistoryInput: boolean;
  selectedEmptyDirIds: string[];
  confirmTrashEmptyDirs: boolean;
}): { allowed: boolean; reason: string | null } {
  const {
    status,
    preview,
    confirmed,
    confirmPlaintextExposure,
    confirmTrashHistoryInput,
    selectedEmptyDirIds,
    confirmTrashEmptyDirs,
  } = options;
  if (!status || !preview) return { allowed: false, reason: '请先运行迁移预览' };
  const { selectedCategories, historyInputMode } = options;
  if (
    status.scope?.scope_digest !== preview.scope.scope_digest
    || status.policy_version !== preview.policy_version
    || (selectedCategories && (
      selectedCategories.length !== preview.categories.length
      || selectedCategories.some((cat) => !preview.categories.includes(cat))
    ))
    || (preview.direction === 'encrypt' && historyInputMode && historyInputMode !== preview.history_input_mode)
  ) {
    return { allowed: false, reason: '迁移范围或策略已变化，请重新预览并确认' };
  }
  const dirGate = canPreviewMigrationDirection(status, preview.direction);
  if (!dirGate.allowed) return dirGate;
  if (!status.idle) {
    return {
      allowed: false,
      reason: status.blocking_reason || '当前存在活跃会话、清理或进行中迁移任务，无法启动新迁移',
    };
  }
  if (!preview.pagination_complete || !preview.confirmable) {
    return {
      allowed: false,
      reason:
        preview.blocking_reasons[0]?.message
        || '当前预览存在未解决的阻塞项或分页不完整，禁止确认启动迁移',
    };
  }
  if (preview.total_files === 0 && selectedEmptyDirIds.length === 0) {
    return { allowed: false, reason: '预览清单中没有待迁移的文件或选中的遗留空目录' };
  }
  if (preview.direction === 'decrypt') {
    if (!status.reauth?.recent) {
      return {
        allowed: false,
        reason: '明文解密回滚属于高敏感操作，请先在上方完成本人近期身份重认证',
      };
    }
    if (!confirmPlaintextExposure) {
      return {
        allowed: false,
        reason: '请先勾选确认「明文内容与文件名将重新暴露给 Google Drive」风险提示',
      };
    }
  }
  const hasTrashInput =
    preview.direction === 'encrypt'
    && preview.history_input_mode === 'trash'
    && (preview.per_category.input?.count ?? 0) > 0;
  if (hasTrashInput && !confirmTrashHistoryInput) {
    return {
      allowed: false,
      reason: '将历史明文 input/ 移入回收站需要勾选独立显式清理授权',
    };
  }
  if (selectedEmptyDirIds.length > 0 && !confirmTrashEmptyDirs) {
    return {
      allowed: false,
      reason: '清理选中的遗留空明文目录需要单独勾选确认',
    };
  }
  if (!confirmed) {
    return { allowed: false, reason: '请先勾选确认本次迁移范围与回收站规则' };
  }
  return { allowed: true, reason: null };
}
