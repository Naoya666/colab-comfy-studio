import { apiFetch } from './gpu-api';

export type DriveEncryptionInputPolicy = 'encrypted' | 'ephemeral';
export type DriveEncryptionKeyState = 'pending' | 'active' | 'decrypt_only';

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
