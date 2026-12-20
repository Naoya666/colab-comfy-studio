import { useCallback, useEffect, useMemo, useRef, useState, type ChangeEvent, type FormEvent } from 'react';
import {
  AlertTriangle,
  ArrowLeftRight,
  CheckCircle2,
  Download,
  KeyRound,
  Lock,
  RefreshCw,
  ShieldAlert,
  ShieldCheck,
  Terminal,
  Trash2,
  Upload,
} from 'lucide-react';
import type { GpuAccount } from './AccountDirectory';
import type { DriveMigrationPreset } from '../lib/drive-account-migration-api';
import { useDriveReauth } from '../lib/use-drive-reauth';
import { DriveEncryptionMigration } from './DriveEncryptionMigration';
import { Card, Segmented } from './ui';
import {
  OFFLINE_DECRYPT_COMMANDS,
  TRUST_BOUNDARY_NOTICE,
  canEnableDriveEncryption,
  confirmDriveEncryptionBackup,
  discardPendingDriveEncryptionKey,
  generateDriveEncryptionKey,
  getConfirmedActivatableKeys,
  getDriveEncryptionStatus,
  getPendingKeyVersion,
  importDriveEncryptionKey,
  keyStateLabel,
  parseLocalKeyFilePreview,
  triggerKeyFileDownload,
  updateDriveEncryptionConfig,
  type DriveEncryptionInputPolicy,
  type DriveEncryptionStatus,
} from '../lib/drive-encryption-api';
import { apiMessage, buildOidcLoginUrl, reauthSession } from '../lib/gpu-api';
import { formatDateTime } from '../lib/ui-helpers';
import styles from '../gpu.module.css';

interface OneTimeBackupBuffer {
  keyId: string;
  filename: string;
  content: string;
  downloaded: boolean;
}

export function DriveEncryptionSettings({
  canEdit,
  compact = false,
  accounts = [],
  onOpenAccounts,
  onOpenAccountMigration,
}: {
  canEdit: boolean;
  compact?: boolean;
  accounts?: GpuAccount[];
  onOpenAccounts?: () => void;
  onOpenAccountMigration?: (opts?: { sourceAccountId?: string; preset?: DriveMigrationPreset }) => void;
}) {
  const driveAccounts = useMemo(
    () =>
      accounts.filter(
        (acc) => !acc.archived && acc.enabled !== false && Boolean(acc.authorization?.drive?.connected),
      ),
    [accounts],
  );

  const [selectedAccountId, setSelectedAccountId] = useState<string>('');
  const [statusResponse, setStatusData] = useState<DriveEncryptionStatus | null>(null);
  const { recent: reauthRecent, checkReauthError } = useDriveReauth(statusResponse?.reauth);
  const statusData = useMemo(() => statusResponse?.reauth?.recent && !reauthRecent
    ? { ...statusResponse, reauth: { ...statusResponse.reauth, recent: false, expires_in_seconds: 0 } }
    : statusResponse, [statusResponse, reauthRecent]);
  const [loading, setLoading] = useState(true);
  const [busyAction, setBusyAction] = useState<string>('');
  const [notice, setNotice] = useState('');
  const [error, setError] = useState('');

  // Inline password re-authentication state (never persisted)
  const [reauthPassword, setReauthPassword] = useState('');
  const [reauthBusy, setReauthBusy] = useState(false);

  // Ephemeral in-memory buffer for newly generated one-time .key backup (cleared on unmount/confirm)
  const [oneTimeBackup, setOneTimeBackup] = useState<OneTimeBackupBuffer | null>(null);
  const [confirmTargetKeyId, setConfirmTargetKeyId] = useState<string | null>(null);

  // Editable config draft
  const [draftEnabled, setDraftEnabled] = useState(false);
  const [draftInputPolicy, setDraftInputPolicy] = useState<DriveEncryptionInputPolicy>('encrypted');
  const [draftActiveKeyId, setDraftActiveKeyId] = useState<string>('');
  const [draftConfirmed, setDraftConfirmed] = useState(false);

  const confirmFileInputRef = useRef<HTMLInputElement>(null);
  const importFileInputRef = useRef<HTMLInputElement>(null);

  // Always clear ephemeral backup material when leaving the view.
  useEffect(() => () => {
    setOneTimeBackup(null);
    setReauthPassword('');
  }, []);

  const syncDraftFromStatus = useCallback((next: DriveEncryptionStatus) => {
    setStatusData(next);
    setDraftEnabled(Boolean(next.enabled));
    setDraftInputPolicy(next.input_sync_policy || 'encrypted');
    const confirmed = getConfirmedActivatableKeys(next);
    setDraftActiveKeyId(next.active_key_id || confirmed[0]?.key_id || '');
    setDraftConfirmed(false);
  }, []);

  const refreshStatus = useCallback(
    async (accountOverride?: string) => {
      setLoading(true);
      setError('');
      try {
        const targetAcc = accountOverride !== undefined ? accountOverride : selectedAccountId;
        const data = await getDriveEncryptionStatus({
          accountId: targetAcc || undefined,
        });
        syncDraftFromStatus(data);
      } catch (cause) {
        setError(apiMessage(cause));
      } finally {
        setLoading(false);
      }
    },
    [selectedAccountId, syncDraftFromStatus],
  );

  useEffect(() => {
    void refreshStatus();
  }, [refreshStatus]);

  const effectiveAccountId = selectedAccountId || statusData?.scope?.drive_account_id || undefined;
  const pendingKey = useMemo(() => getPendingKeyVersion(statusData), [statusData]);
  const confirmedKeys = useMemo(() => getConfirmedActivatableKeys(statusData), [statusData]);
  const enableGate = useMemo(() => canEnableDriveEncryption(statusData), [statusData]);
  const canMutate = canEdit && reauthRecent && !busyAction;

  const configDirty = useMemo(() => {
    if (!statusData) return false;
    const currentActive = statusData.active_key_id || '';
    const targetActive = draftActiveKeyId || currentActive;
    return (
      draftEnabled !== statusData.enabled
      || draftInputPolicy !== statusData.input_sync_policy
      || (Boolean(targetActive) && targetActive !== currentActive)
    );
  }, [statusData, draftEnabled, draftInputPolicy, draftActiveKeyId]);

  async function handlePasswordReauth(event: FormEvent) {
    event.preventDefault();
    if (!reauthPassword.trim() || reauthBusy) return;
    setReauthBusy(true);
    setError('');
    setNotice('');
    try {
      const res = await reauthSession(reauthPassword);
      setReauthPassword('');
      setNotice(`已完成近期身份重认证（有效约 ${Math.max(1, Math.round(res.reauth_expires_in / 60))} 分钟）。`);
      await refreshStatus();
    } catch (cause) {
      checkReauthError(cause);
      setError(apiMessage(cause));
    } finally {
      setReauthBusy(false);
    }
  }

  async function handleGenerateKey(replacePending: boolean) {
    if (!canMutate) return;
    setBusyAction('generate');
    setError('');
    setNotice('');
    try {
      const res = await generateDriveEncryptionKey({
        accountId: effectiveAccountId,
        replacePending,
      });
      setOneTimeBackup({
        keyId: res.key.key_id,
        filename: res.backup_filename,
        content: res.backup_content,
        downloaded: false,
      });
      setNotice(`已生成待确认主密钥 ${res.key.key_id.slice(0, 12)}…，请立即下载 .key 备份并重新上传完成回填确认。`);
      await refreshStatus();
    } catch (cause) {
      checkReauthError(cause);
      setError(apiMessage(cause));
    } finally {
      setBusyAction('');
    }
  }

  async function handleDiscardPending(keyId?: string) {
    if (!canMutate) return;
    setBusyAction('discard');
    setError('');
    setNotice('');
    try {
      const res = await discardPendingDriveEncryptionKey({
        accountId: effectiveAccountId,
        keyId,
      });
      setOneTimeBackup(null);
      setNotice(
        res.discarded_key_ids.length > 0
          ? `已废弃 ${res.discarded_key_ids.length} 个未激活的待确认密钥。`
          : '当前没有待确认密钥需要废弃。',
      );
      await refreshStatus();
    } catch (cause) {
      checkReauthError(cause);
      setError(apiMessage(cause));
    } finally {
      setBusyAction('');
    }
  }

  function handleDownloadOneTimeBackup() {
    if (!oneTimeBackup) return;
    triggerKeyFileDownload(oneTimeBackup.filename, oneTimeBackup.content);
    setOneTimeBackup((prev) => (prev ? { ...prev, downloaded: true } : null));
    setNotice(`已触发下载 ${oneTimeBackup.filename}。请保存在独立安全位置（禁止上传到受保护的 Google Drive），随后在下方重新选择该文件完成回填校验。`);
  }

  function triggerConfirmUpload(keyId: string) {
    setConfirmTargetKeyId(keyId);
    if (confirmFileInputRef.current) {
      confirmFileInputRef.current.value = '';
      confirmFileInputRef.current.click();
    }
  }

  async function handleConfirmFileSelected(event: ChangeEvent<HTMLInputElement>) {
    const file = event.target.files?.[0];
    event.target.value = '';
    const targetKeyId = confirmTargetKeyId || pendingKey?.key_id || oneTimeBackup?.keyId;
    if (!file || !targetKeyId) return;

    setBusyAction('confirm');
    setError('');
    setNotice('');
    try {
      const raw = await file.text();
      const preview = parseLocalKeyFilePreview(raw);
      if (!preview.valid) {
        setError(preview.error || '所选备份文件格式无效');
        return;
      }
      if (preview.keyId !== targetKeyId) {
        setError(`备份文件指纹（${preview.keyId?.slice(0, 12)}…）与目标密钥（${targetKeyId.slice(0, 12)}…）不一致`);
        return;
      }
      const res = await confirmDriveEncryptionBackup(targetKeyId, raw, {
        accountId: effectiveAccountId,
      });
      if (oneTimeBackup?.keyId === targetKeyId) {
        setOneTimeBackup(null);
      }
      setNotice(`密钥 ${res.key.key_id.slice(0, 12)}… 备份回填校验通过，现可激活或开启客户端加密。`);
      await refreshStatus();
    } catch (cause) {
      checkReauthError(cause);
      setError(apiMessage(cause));
    } finally {
      setBusyAction('');
      setConfirmTargetKeyId(null);
    }
  }

  async function handleImportFileSelected(event: ChangeEvent<HTMLInputElement>) {
    const file = event.target.files?.[0];
    event.target.value = '';
    if (!file) return;

    setBusyAction('import');
    setError('');
    setNotice('');
    try {
      const raw = await file.text();
      const preview = parseLocalKeyFilePreview(raw);
      if (!preview.valid) {
        setError(preview.error || '导入的密钥文件格式无效');
        return;
      }
      const res = await importDriveEncryptionKey(raw, {
        accountId: effectiveAccountId,
      });
      setNotice(
        res.already_existed
          ? `密钥 ${res.key.key_id.slice(0, 12)}… 已存在于当前作用域密钥环中，未改动活动版本。`
          : `已导入历史/恢复密钥 ${res.key.key_id.slice(0, 12)}…（状态：历史只读解密，未自动替换当前活动版本）。`,
      );
      await refreshStatus();
    } catch (cause) {
      checkReauthError(cause);
      setError(apiMessage(cause));
    } finally {
      setBusyAction('');
    }
  }

  async function handleSaveConfig() {
    if (!statusData || !canMutate || !draftConfirmed) return;
    setBusyAction('config');
    setError('');
    setNotice('');
    try {
      const targetActiveKeyId =
        draftActiveKeyId && draftActiveKeyId !== (statusData.active_key_id || '')
          ? draftActiveKeyId
          : undefined;
      const updated = await updateDriveEncryptionConfig({
        accountId: effectiveAccountId,
        expected_policy_version: statusData.policy_version,
        confirmed: true,
        enabled: draftEnabled,
        input_sync_policy: draftInputPolicy,
        active_key_id: targetActiveKeyId,
      });
      syncDraftFromStatus(updated);
      setNotice(
        updated.enabled
          ? `已启用客户端加密（策略版本 v${updated.policy_version}，输入策略：${updated.input_sync_policy === 'ephemeral' ? '仅本次会话' : '加密同步'}）。`
          : `已保存加密配置（当前状态：关闭，策略版本 v${updated.policy_version}）。`,
      );
    } catch (cause) {
      checkReauthError(cause);
      setError(apiMessage(cause));
    } finally {
      setBusyAction('');
    }
  }

  const headerPill = !statusData ? (
    <span className="pill">加载中…</span>
  ) : !statusData.connected ? (
    <span className="pill">未连接 Drive</span>
  ) : statusData.vault_error ? (
    <span className="pill danger">密钥环异常</span>
  ) : statusData.enabled ? (
    <span className="pill solid">已开启</span>
  ) : (
    <span className="pill">默认关闭</span>
  );

  return (
    <Card
      className={styles.workspaceWide}
      icon={<ShieldCheck size={17} strokeWidth={1.6} aria-hidden />}
      title="Google Drive 客户端加密（.cgsenc v1）"
      aside={
        <div style={{ display: 'inline-flex', alignItems: 'center', gap: 8 }}>
          {headerPill}
          {canEdit && onOpenAccountMigration && (
            <button
              type="button"
              className="button secondary small"
              onClick={() =>
                onOpenAccountMigration({
                  sourceAccountId: statusData?.scope?.drive_account_id || selectedAccountId || undefined,
                  preset: 'privacy_isolation',
                })
              }
            >
              <ArrowLeftRight size={13} strokeWidth={1.6} aria-hidden />
              <span>跨账号搬家</span>
            </button>
          )}
          <button
            type="button"
            className="button ghost small"
            disabled={loading || Boolean(busyAction)}
            onClick={() => void refreshStatus()}
            aria-label="刷新加密配置状态"
          >
            <RefreshCw size={14} strokeWidth={1.6} aria-hidden />
            {!compact && <span>刷新</span>}
          </button>
        </div>
      }
    >
      <div className={styles.stack} style={{ gap: 14 }}>
        {/* 信任边界明确说明（规范 §1.2 & §9.3 强制要求） */}
        <div
          role="note"
          style={{
            padding: '10px 12px',
            borderRadius: 10,
            border: '1px solid var(--line-strong, rgba(255,255,255,0.14))',
            background: 'var(--bg-subtle, rgba(255,255,255,0.03))',
            display: 'grid',
            gap: 6,
          }}
        >
          <div style={{ display: 'flex', alignItems: 'center', gap: 8, fontWeight: 600 }}>
            <Lock size={15} strokeWidth={1.7} aria-hidden />
            <span>{TRUST_BOUNDARY_NOTICE}</span>
          </div>
          <p className="muted small" style={{ margin: 0, lineHeight: 1.55 }}>
            对 Google Drive 隐藏受保护作品/工作流/配置的内容、真实路径、文件名、提示词、缩略图与业务标签；Drive 仍可见实例子目录、类别、月份、对象大小、数量与密钥指纹。模型权重继续直拉去重；切换开关不会自动删除已有明文、回收站副本或外部图床副本。
          </p>
        </div>

        {/* 多 Drive 账号作用域切换 */}
        {driveAccounts.length > 1 && (
          <div style={{ display: 'flex', flexWrap: 'wrap', alignItems: 'center', gap: 10 }}>
            <label htmlFor="drive-enc-account-select" className="small muted">
              目标 Drive 账号作用域：
            </label>
            <select
              id="drive-enc-account-select"
              value={selectedAccountId}
              disabled={loading || Boolean(busyAction)}
              onChange={(e) => {
                setSelectedAccountId(e.target.value);
                setOneTimeBackup(null);
              }}
              style={{ maxWidth: 280 }}
            >
              <option value="">默认主 Drive 账号</option>
              {driveAccounts.map((acc) => (
                <option key={acc.account_id} value={acc.account_id}>
                  {acc.alias || acc.account_id}
                </option>
              ))}
            </select>
          </div>
        )}

        {statusData?.scope && (
          <div className="muted small" style={{ display: 'flex', flexWrap: 'wrap', gap: 12 }}>
            <span>账号：{statusData.scope.drive_account_alias || statusData.scope.drive_account_id}</span>
            <span>子目录：<code>{statusData.scope.native_drive_subdir}</code></span>
            <span>策略版本：<code>v{statusData.policy_version}</code></span>
            <span>作用域摘要：<code>{statusData.scope.scope_digest.slice(0, 12)}…</code></span>
          </div>
        )}

        {error && <p className="status error" role="alert" style={{ margin: 0 }}>{error}</p>}
        {notice && <p className="status ok" role="status" style={{ margin: 0 }}>{notice}</p>}

        {/* 未连接 Drive */}
        {statusData && !statusData.connected && (
          <div style={{ display: 'flex', flexWrap: 'wrap', alignItems: 'center', justifyContent: 'space-between', gap: 10 }}>
            <p className="muted small" style={{ margin: 0 }}>
              尚未连接可用的 Google Drive 账号。请先完成 Google Drive 授权后再配置客户端加密。
            </p>
            {onOpenAccounts && (
              <button type="button" className="button secondary small" onClick={onOpenAccounts}>
                前往账号与授权
              </button>
            )}
          </div>
        )}

        {/* 密钥环异常 / 缺钥 / 活跃会话拦截告警 */}
        {statusData?.vault_error && (
          <div className="status error" role="alert" style={{ margin: 0, display: 'grid', gap: 4 }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: 6, fontWeight: 600 }}>
              <ShieldAlert size={15} strokeWidth={1.7} aria-hidden />
              <span>密钥环异常（{statusData.vault_error}）</span>
            </div>
            <span>{statusData.vault_error_message || '已触发 fail-closed 保护，禁止自动重建或静默回退为明文。'}</span>
          </div>
        )}

        {statusData && statusData.connected && !statusData.idle && (
          <div className="status warn" role="status" style={{ margin: 0, display: 'flex', alignItems: 'center', gap: 8 }}>
            <AlertTriangle size={15} strokeWidth={1.7} aria-hidden />
            <span>{statusData.blocking_reason || '当前存在活跃会话或进行中迁移，切换开关/输入策略/轮换已临时禁用。'}</span>
          </div>
        )}

        {statusData && statusData.missing_key_ids.length > 0 && (
          <div className="status warn" role="status" style={{ margin: 0, display: 'grid', gap: 4 }}>
            <strong>检测到缺失的历史解密密钥：</strong>
            <span className="small">
              {statusData.missing_key_ids.join(', ')}（请通过下方「导入历史 / 灾难恢复密钥」补齐，缺钥对象不会被自动清理或覆盖）
            </span>
          </div>
        )}

        {/* 近期重新认证门槛 */}
        {statusData && statusData.connected && !reauthRecent && canEdit && (
          <div
            style={{
              padding: '12px',
              borderRadius: 10,
              border: '1px solid var(--line-strong, rgba(255,255,255,0.16))',
              display: 'grid',
              gap: 10,
            }}
          >
            <div style={{ display: 'flex', alignItems: 'center', gap: 8, fontWeight: 600 }}>
              <KeyRound size={15} strokeWidth={1.7} aria-hidden />
              <span>高敏感操作需完成本人近期重新认证</span>
            </div>
            <p className="muted small" style={{ margin: 0 }}>
              生成/导入密钥、备份确认与切换加密模式要求最近 {Math.max(1, Math.round((statusData.reauth.max_age_seconds || 300) / 60))} 分钟内完成交互式身份验证。
            </p>
            {statusData.reauth.auth_method === 'api_token' ? (
              <p className="muted small" style={{ margin: 0 }}>
                当前使用静态 API Token 访问，无法执行密钥管理操作，请使用浏览器交互式登录。
              </p>
            ) : statusData.reauth.password_enabled ? (
              <form onSubmit={(e) => void handlePasswordReauth(e)} style={{ display: 'flex', flexWrap: 'wrap', gap: 8, alignItems: 'center' }}>
                <input
                  type="password"
                  autoComplete="current-password"
                  placeholder="输入工作台管理员密码完成重认证"
                  value={reauthPassword}
                  disabled={reauthBusy}
                  onChange={(e) => setReauthPassword(e.target.value)}
                  style={{ minWidth: 220, flex: '1 1 220px' }}
                />
                <button type="submit" className="button small" disabled={reauthBusy || !reauthPassword.trim()}>
                  {reauthBusy ? '验证中…' : '验证身份'}
                </button>
              </form>
            ) : statusData.reauth.oidc_enabled ? (
              <div>
                <a
                  className="button small"
                  href={buildOidcLoginUrl('/api/auth/oidc/login', '#/settings/storage?tab=drive', true)}
                >
                  前往单点登录重新认证
                </a>
              </div>
            ) : null}
          </div>
        )}

        {/* 1. 密钥生成与备份回填确认向导 */}
        {statusData && statusData.connected && (
          <section
            aria-label="主密钥生成与备份确认"
            style={{
              padding: '12px',
              borderRadius: 10,
              border: '1px solid var(--line, rgba(255,255,255,0.1))',
              display: 'grid',
              gap: 10,
            }}
          >
            <div style={{ display: 'flex', flexWrap: 'wrap', alignItems: 'center', justifyContent: 'space-between', gap: 8 }}>
              <div>
                <strong style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}>
                  <KeyRound size={15} strokeWidth={1.7} aria-hidden />
                  主密钥生成与备份确认向导
                </strong>
                <p className="muted small" style={{ margin: '2px 0 0' }}>
                  新密钥生成后处于 <code>pending</code> 状态，必须下载 <code>.key</code> 备份并重新上传完成完整回填校验后才可激活与启用加密。
                </p>
              </div>
              <div style={{ display: 'flex', flexWrap: 'wrap', gap: 8 }}>
                {!pendingKey ? (
                  <button
                    type="button"
                    className="button small"
                    disabled={!canMutate || Boolean(statusData.vault_error)}
                    onClick={() => void handleGenerateKey(false)}
                  >
                    <KeyRound size={14} strokeWidth={1.6} aria-hidden />
                    {busyAction === 'generate' ? '生成中…' : statusData.keys.length > 0 ? '生成新版本密钥（用于轮换）' : '生成主密钥'}
                  </button>
                ) : (
                  <>
                    <button
                      type="button"
                      className="button secondary small"
                      disabled={!canMutate}
                      onClick={() => void handleGenerateKey(true)}
                    >
                      废弃并重新生成
                    </button>
                    <button
                      type="button"
                      className="button ghost small"
                      disabled={!canMutate}
                      onClick={() => void handleDiscardPending(pendingKey.key_id)}
                    >
                      <Trash2 size={14} strokeWidth={1.6} aria-hidden />
                      废弃待确认密钥
                    </button>
                  </>
                )}
              </div>
            </div>

            {oneTimeBackup && (
              <div
                style={{
                  padding: '10px 12px',
                  borderRadius: 8,
                  border: '1px dashed var(--line-strong, rgba(255,255,255,0.25))',
                  display: 'grid',
                  gap: 8,
                }}
              >
                <div className="small">
                  <strong>步骤 1/2 · 一次性密钥备份（仅暂存于当前页面内存，不会写入浏览器本地存储）：</strong>{' '}
                  <code>{oneTimeBackup.keyId}</code>
                </div>
                <p className="muted small" style={{ margin: 0 }}>
                  备份文件包含明文主密钥，请妥善保存在独立安全位置（如密码管理器/离线盘），<strong>切勿上传到受保护的 Google Drive</strong>。
                </p>
                <div style={{ display: 'flex', flexWrap: 'wrap', gap: 8 }}>
                  <button type="button" className="button small" onClick={handleDownloadOneTimeBackup}>
                    <Download size={14} strokeWidth={1.6} aria-hidden />
                    下载 {oneTimeBackup.filename}
                  </button>
                  <button
                    type="button"
                    className="button secondary small"
                    disabled={!canMutate}
                    onClick={() => triggerConfirmUpload(oneTimeBackup.keyId)}
                  >
                    <Upload size={14} strokeWidth={1.6} aria-hidden />
                    步骤 2/2 · 重新上传 .key 校验确认
                  </button>
                  <button
                    type="button"
                    className="button ghost small"
                    onClick={() => setOneTimeBackup(null)}
                  >
                    清除页面暂存
                  </button>
                </div>
              </div>
            )}

            {pendingKey && !oneTimeBackup && (
              <div style={{ display: 'flex', flexWrap: 'wrap', alignItems: 'center', justifyContent: 'space-between', gap: 8 }}>
                <span className="small">
                  待确认密钥：<code>{pendingKey.key_id}</code>（{pendingKey.backup_confirmed ? '已完成备份确认，可在下方激活' : '尚未完成备份回填确认'}）
                </span>
                {!pendingKey.backup_confirmed && (
                  <button
                    type="button"
                    className="button secondary small"
                    disabled={!canMutate}
                    onClick={() => triggerConfirmUpload(pendingKey.key_id)}
                  >
                    <Upload size={14} strokeWidth={1.6} aria-hidden />
                    上传 .key 完成回填确认
                  </button>
                )}
              </div>
            )}
          </section>
        )}

        {/* 2. 主开关、输入策略与活动版本配置（备份确认前禁用启用开关） */}
        {statusData && statusData.connected && (
          <section
            aria-label="客户端加密开关与输入策略"
            style={{
              padding: '12px',
              borderRadius: 10,
              border: '1px solid var(--line, rgba(255,255,255,0.1))',
              display: 'grid',
              gap: 12,
            }}
          >
            <div style={{ display: 'flex', flexWrap: 'wrap', alignItems: 'center', justifyContent: 'space-between', gap: 10 }}>
              <div>
                <strong>客户端加密主开关（默认关闭）</strong>
                <p className="muted small" style={{ margin: '2px 0 0' }}>
                  启用后新生成的作品、工作流、配置按 <code>.cgsenc</code> v1 加密上云；关闭后继续明密文双读，已有密文的编辑/改名/归档保持加密。
                </p>
              </div>
              <label style={{ display: 'inline-flex', alignItems: 'center', gap: 8, cursor: enableGate.allowed ? 'pointer' : 'not-allowed' }}>
                <input
                  type="checkbox"
                  aria-label="启用 Google Drive 客户端加密"
                  checked={draftEnabled}
                  disabled={!canMutate || (!draftEnabled && !enableGate.allowed)}
                  onChange={(e) => setDraftEnabled(e.target.checked)}
                />
                <span className="small">{draftEnabled ? '开启加密写入' : '保持明文（关闭）'}</span>
              </label>
            </div>

            {!enableGate.allowed && enableGate.reason && (
              <p className="muted small" style={{ margin: 0 }}>
                启用限制：{enableGate.reason}
              </p>
            )}

            <div style={{ display: 'grid', gap: 6 }}>
              <span className="small" style={{ fontWeight: 600 }}>参考图输入同步策略（input/）</span>
              <Segmented<DriveEncryptionInputPolicy>
                ariaLabel="参考图输入同步策略"
                value={draftInputPolicy}
                onChange={setDraftInputPolicy}
                options={[
                  {
                    value: 'encrypted',
                    label: '加密同步（默认）',
                    sub: '沿用 512 MiB 启动 / 2 GiB 后台明文预算',
                    disabled: !canMutate,
                  },
                  {
                    value: 'ephemeral',
                    label: '仅本次会话',
                    sub: '跳过输入上云与恢复，退租清空本地输入',
                    disabled: !canMutate,
                  },
                ]}
              />
            </div>

            {confirmedKeys.length > 0 && (
              <div style={{ display: 'flex', flexWrap: 'wrap', alignItems: 'center', gap: 10 }}>
                <label htmlFor="drive-enc-active-key-select" className="small" style={{ fontWeight: 600 }}>
                  活动写入密钥版本：
                </label>
                <select
                  id="drive-enc-active-key-select"
                  value={draftActiveKeyId}
                  disabled={!canMutate}
                  onChange={(e) => setDraftActiveKeyId(e.target.value)}
                  style={{ maxWidth: 360 }}
                >
                  {confirmedKeys.map((k) => (
                    <option key={k.key_id} value={k.key_id}>
                      {k.key_id}（{keyStateLabel(k.state)}）
                    </option>
                  ))}
                </select>
              </div>
            )}

            <label style={{ display: 'inline-flex', alignItems: 'flex-start', gap: 8, cursor: 'pointer' }}>
              <input
                type="checkbox"
                checked={draftConfirmed}
                disabled={!canMutate || !configDirty}
                onChange={(e) => setDraftConfirmed(e.target.checked)}
              />
              <span className="small muted">
                我已理解「{TRUST_BOUNDARY_NOTICE}」的信任边界，并确认在无活跃会话与迁移任务的情况下提交本次加密配置变更。
              </span>
            </label>

            <div style={{ display: 'flex', flexWrap: 'wrap', alignItems: 'center', justifyContent: 'space-between', gap: 8 }}>
              <span className="muted small">
                切换开关与策略版本后，可在下方「存量文件加密迁移 / 高级操作」执行预检、批量加密、换钥或解密回滚。
              </span>
              <button
                type="button"
                className="button small"
                disabled={
                  !canMutate
                  || !configDirty
                  || !draftConfirmed
                  || (draftEnabled && !enableGate.allowed)
                  || !statusData.idle
                }
                onClick={() => void handleSaveConfig()}
              >
                <CheckCircle2 size={14} strokeWidth={1.6} aria-hidden />
                {busyAction === 'config' ? '提交中…' : '应用加密配置'}
              </button>
            </div>
          </section>
        )}

        {/* 3. 存量加密迁移、换钥重加密与明文解密回滚（Phase 4d） */}
        {statusData && statusData.connected && (
          <DriveEncryptionMigration
            key={statusData.scope?.scope_digest}
            statusData={statusData}
            onAuthError={checkReauthError}
            canEdit={canEdit}
            effectiveAccountId={effectiveAccountId}
            onRefreshStatus={() => refreshStatus()}
          />
        )}

        {/* 4. 历史密钥版本列表与导入恢复 */}
        {statusData && statusData.connected && (
          <section
            aria-label="密钥版本与导入恢复"
            style={{
              padding: '12px',
              borderRadius: 10,
              border: '1px solid var(--line, rgba(255,255,255,0.1))',
              display: 'grid',
              gap: 10,
            }}
          >
            <div style={{ display: 'flex', flexWrap: 'wrap', alignItems: 'center', justifyContent: 'space-between', gap: 8 }}>
              <div>
                <strong>密钥版本与灾难恢复导入</strong>
                <p className="muted small" style={{ margin: '2px 0 0' }}>
                  导入历史或灾难恢复 <code>.key</code> 文件不会自动替换当前活动密钥；历史版本仅用于只读解密，绝不自动删除。
                </p>
              </div>
              <button
                type="button"
                className="button secondary small"
                disabled={!canMutate || statusData.vault_error === 'vault_corrupt' || statusData.vault_error === 'vault_security_error'}
                onClick={() => {
                  if (importFileInputRef.current) {
                    importFileInputRef.current.value = '';
                    importFileInputRef.current.click();
                  }
                }}
              >
                <Upload size={14} strokeWidth={1.6} aria-hidden />
                {busyAction === 'import' ? '导入中…' : '导入 .key 备份'}
              </button>
            </div>

            {statusData.keys.length === 0 ? (
              <p className="muted small" style={{ margin: 0 }}>当前作用域尚未初始化任何主密钥版本。</p>
            ) : (
              <div style={{ display: 'grid', gap: 8 }}>
                {statusData.keys.map((item) => (
                  <div
                    key={item.key_id}
                    style={{
                      display: 'flex',
                      flexWrap: 'wrap',
                      alignItems: 'center',
                      justifyContent: 'space-between',
                      gap: 8,
                      padding: '8px 10px',
                      borderRadius: 8,
                      background: 'var(--bg-subtle, rgba(255,255,255,0.03))',
                    }}
                  >
                    <div style={{ display: 'grid', gap: 2 }}>
                      <div style={{ display: 'flex', flexWrap: 'wrap', alignItems: 'center', gap: 6 }}>
                        <code>{item.key_id}</code>
                        <span className={item.state === 'active' ? 'pill solid' : 'pill'}>
                          {keyStateLabel(item.state)}
                        </span>
                        <span className={item.backup_confirmed ? 'pill' : 'pill danger'}>
                          {item.backup_confirmed ? '备份已确认' : '未确认备份'}
                        </span>
                      </div>
                      <span className="muted small">
                        创建：{formatDateTime(item.created_at)}
                        {item.backup_confirmed_at ? ` · 确认：${formatDateTime(item.backup_confirmed_at)}` : ''}
                      </span>
                    </div>
                    {!item.backup_confirmed && (
                      <button
                        type="button"
                        className="button secondary small"
                        disabled={!canMutate}
                        onClick={() => triggerConfirmUpload(item.key_id)}
                      >
                        <Upload size={14} strokeWidth={1.6} aria-hidden />
                        回填确认
                      </button>
                    )}
                  </div>
                ))}
              </div>
            )}
          </section>
        )}

        {/* 4. 离线恢复工具说明（scripts/cgs_decrypt.py） */}
        <details className="foldable" open={!compact && Boolean(statusData?.enabled)}>
          <summary>
            <span style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}>
              <Terminal size={14} strokeWidth={1.6} aria-hidden />
              独立离线恢复工具说明（scripts/cgs_decrypt.py）
            </span>
          </summary>
          <div className="foldContent" style={{ display: 'grid', gap: 8 }}>
            <p className="muted small" style={{ margin: 0, lineHeight: 1.55 }}>
              仅依赖 Python 标准库与 <code>cryptography</code>，无需 Studio 控制面、网络、数据库或 Drive 凭据。凭下载的密文与各版本 <code>.key</code> 备份即可离线校验与按原目录结构恢复：
            </p>
            <pre
              style={{
                margin: 0,
                padding: '10px 12px',
                borderRadius: 8,
                overflowX: 'auto',
                fontSize: '0.78rem',
                lineHeight: 1.55,
                background: 'var(--bg-subtle, rgba(0,0,0,0.22))',
              }}
            >
              {OFFLINE_DECRYPT_COMMANDS.join('\n')}
            </pre>
          </div>
        </details>

        {/* Hidden file inputs for in-memory .key reading */}
        <input
          ref={confirmFileInputRef}
          type="file"
          accept=".key,.json,application/json"
          style={{ display: 'none' }}
          aria-label="选择备份密钥文件完成回填确认"
          onChange={(e) => void handleConfirmFileSelected(e)}
        />
        <input
          ref={importFileInputRef}
          type="file"
          accept=".key,.json,application/json"
          style={{ display: 'none' }}
          aria-label="选择历史或恢复密钥文件导入"
          onChange={(e) => void handleImportFileSelected(e)}
        />
      </div>
    </Card>
  );
}
