import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { AlertTriangle, HardDrive, Loader2, RefreshCw, Search, ShieldAlert } from 'lucide-react';
import type { GpuAccount } from './AccountDirectory';
import type { ModelStorage } from './NativeModelSettings';
import {
  adoptExternalNativeRuntime,
  apiMessage,
  listExternalNativeRuntimes,
  type CuAccountOverview,
  type NativeAdoptResponse,
} from '../lib/gpu-api';
import {
  buildAdoptionConfirmCopy,
  createInitialAdoptionPanelState,
  onAdoptionAccountChange,
  onAdoptionCandidateExpired,
  onAdoptionDiscoverError,
  onAdoptionDiscoverStart,
  onAdoptionDiscoverSuccess,
  selectAdoptionCandidate,
  type ExternalAdoptionPanelState,
  type ExternalRuntimeItem,
  type ExternalRuntimeSlotConflict,
} from '../lib/native-external-adoption';
import { cuNumber } from '../lib/ui-helpers';
import styles from '../gpu.module.css';

function formatClockTime(iso?: string | null): string {
  if (!iso) return '未知';
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return '未知';
  return date.toLocaleTimeString('zh-CN', { hour12: false, hour: '2-digit', minute: '2-digit', second: '2-digit' });
}

function formatStartedAt(iso?: string | null): string {
  if (!iso) return '未知';
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return '未知';
  return date.toLocaleString('zh-CN', {
    hour12: false,
    month: '2-digit',
    day: '2-digit',
    hour: '2-digit',
    minute: '2-digit',
  });
}

function isColabAccountConnected(account: GpuAccount): boolean {
  if (account.archived) return false;
  if (account.authorization?.colab?.connected === true) return true;
  if (account.colab_auth_state === 'healthy') return true;
  if (account.colab?.status === 'connected' || account.colab_status === 'connected') return true;
  return account.status === 'connected';
}

export interface NativeExternalAdoptionPanelProps {
  accounts: GpuAccount[];
  balances?: CuAccountOverview[];
  initialAccountId: string;
  storage: ModelStorage | null;
  idleMinutes: string;
  runtimeMinutes: string;
  validTimeouts: boolean;
  validStorage: boolean;
  configured: boolean;
  externalConflict?: ExternalRuntimeSlotConflict | null;
  onAdopted: (result: NativeAdoptResponse) => void;
  onCancelMode: () => void;
  onOpenCompute?: () => void;
  onCancelRecovery?: () => void;
  onStopStandby?: (instanceId: string) => void;
  onOpenSettings?: () => void;
}

export function NativeExternalAdoptionPanel({
  accounts,
  balances,
  initialAccountId,
  storage,
  idleMinutes,
  runtimeMinutes,
  validTimeouts,
  validStorage,
  configured,
  externalConflict,
  onAdopted,
  onCancelMode,
  onOpenCompute,
  onCancelRecovery,
  onStopStandby,
  onOpenSettings,
}: NativeExternalAdoptionPanelProps) {
  // Never filter by the normal form's last selected GPU model.
  const adoptableAccounts = useMemo(
    () => accounts.filter(a => !a.archived && isColabAccountConnected(a)),
    [accounts],
  );

  const resolvedInitialAccount = useMemo(() => {
    if (initialAccountId && adoptableAccounts.some(a => a.account_id === initialAccountId)) {
      return initialAccountId;
    }
    return '';
  }, [initialAccountId, adoptableAccounts]);

  const [panel, setPanel] = useState<ExternalAdoptionPanelState>(() =>
    createInitialAdoptionPanelState(resolvedInitialAccount),
  );
  const [submitting, setSubmitting] = useState(false);
  const [submitError, setSubmitError] = useState('');
  const [remainingSec, setRemainingSec] = useState<number | null>(null);

  const panelRef = useRef(panel);
  panelRef.current = panel;
  const abortRef = useRef<AbortController | null>(null);
  const confirmDialogRef = useRef<HTMLDialogElement>(null);
  const submittingRef = useRef(false);
  const idempotencyRef = useRef<{ signature: string; key: string }>({ signature: '', key: crypto.randomUUID() });

  useEffect(() => {
    return () => {
      abortRef.current?.abort();
    };
  }, []);

  // Sync dialog open/close with panel.confirmOpen cleanly.
  useEffect(() => {
    const dialog = confirmDialogRef.current;
    if (!dialog) return;
    if (panel.confirmOpen) {
      if (!dialog.open) dialog.showModal();
    } else if (dialog.open) {
      dialog.close();
    }
  }, [panel.confirmOpen]);

  // Countdown to candidate expiry; clear selection & close confirm dialog when expired.
  useEffect(() => {
    const expiresAtIso = panel.result?.expires_at;
    if (!expiresAtIso) {
      setRemainingSec(null);
      return;
    }
    const expiresMs = Date.parse(expiresAtIso);
    if (Number.isNaN(expiresMs)) {
      setRemainingSec(null);
      return;
    }
    const update = () => {
      const rem = Math.max(0, Math.ceil((expiresMs - Date.now()) / 1000));
      setRemainingSec(rem);
      if (rem <= 0) {
        setPanel(prev => onAdoptionCandidateExpired(prev));
      }
    };
    update();
    const timer = window.setInterval(update, 1000);
    return () => window.clearInterval(timer);
  }, [panel.result?.expires_at]);

  const selectedAccount = useMemo(
    () => adoptableAccounts.find(a => a.account_id === panel.accountId) || null,
    [adoptableAccounts, panel.accountId],
  );

  const selectedBalance = useMemo(
    () => balances?.find(b => b.account_id === panel.accountId),
    [balances, panel.accountId],
  );

  const driveWorkspaceLabel = useMemo(() => {
    if (panel.result && panel.result.account_id === panel.accountId) {
      if (panel.result.drive_account_alias) return panel.result.drive_account_alias;
      if (panel.result.drive_account_id) {
        const matched = accounts.find(a => a.account_id === panel.result?.drive_account_id);
        return matched?.alias || panel.result.drive_account_id;
      }
      return '未绑定可用 Google Drive';
    }
    if (!selectedAccount) return '—';
    const delegatedAlias =
      selectedAccount.authorization?.drive?.delegated_alias
      || selectedAccount.drive_account_alias;
    if (delegatedAlias) return delegatedAlias;
    const driveId =
      selectedAccount.authorization?.drive?.delegated_to
      || selectedAccount.drive_account_id;
    if (driveId) {
      const matched = accounts.find(a => a.account_id === driveId);
      return matched?.alias || driveId;
    }
    if (selectedAccount.authorization?.drive?.connected || selectedAccount.drive_auth_state === 'healthy') {
      return `${selectedAccount.alias}（本号 Drive）`;
    }
    return '未绑定可用 Google Drive';
  }, [accounts, panel.accountId, panel.result, selectedAccount]);

  const selectedItem: ExternalRuntimeItem | null = useMemo(() => {
    if (!panel.selectedCandidateId || !panel.result || panel.expired) return null;
    return panel.result.items.find(item => item.eligible && item.candidate_id === panel.selectedCandidateId) || null;
  }, [panel.selectedCandidateId, panel.result, panel.expired]);

  const activeConflict = externalConflict || panel.result?.native_slot_conflict || null;

  const handleAccountSelect = (nextId: string) => {
    abortRef.current?.abort();
    abortRef.current = null;
    setSubmitError('');
    setPanel(prev => onAdoptionAccountChange(prev, nextId));
  };

  const handleDiscover = useCallback(async () => {
    const targetAccountId = panelRef.current.accountId;
    if (!targetAccountId) {
      setPanel(prev => ({ ...prev, error: '请先选择一个具体的 Google 算力账号' }));
      return;
    }
    abortRef.current?.abort();
    const controller = new AbortController();
    abortRef.current = controller;
    setSubmitError('');

    let seq = 0;
    setPanel(prev => {
      const started = onAdoptionDiscoverStart(prev);
      seq = started.seq;
      return started.state;
    });

    try {
      const response = await listExternalNativeRuntimes(targetAccountId, controller.signal);
      if (controller.signal.aborted) return;
      setPanel(prev => onAdoptionDiscoverSuccess(prev, seq, response));
    } catch (cause) {
      if (controller.signal.aborted) return;
      setPanel(prev => onAdoptionDiscoverError(prev, seq, apiMessage(cause)));
    }
  }, []);

  const openConfirmDialog = () => {
    if (!selectedItem || !panel.accountId || panel.expired || activeConflict || !configured || !validTimeouts || !validStorage) {
      return;
    }
    setSubmitError('');
    setPanel(prev => ({ ...prev, confirmOpen: true }));
  };

  const closeConfirmDialog = () => {
    if (submittingRef.current) return;
    setPanel(prev => ({ ...prev, confirmOpen: false }));
  };

  const handleConfirmAdopt = async () => {
    if (submittingRef.current || !selectedItem?.candidate_id || !panel.accountId || !storage || !validTimeouts || !validStorage) {
      return;
    }
    if (panel.expired) {
      setPanel(prev => onAdoptionCandidateExpired(prev));
      return;
    }
    const payload = {
      account_id: panel.accountId,
      candidate_id: selectedItem.candidate_id,
      confirm_full_control: true as const,
      retain_idle_minutes: Number(idleMinutes),
      max_runtime_minutes: Number(runtimeMinutes),
      model_storage_mode: 'local' as const,
      cache_gb: storage.cache_gb,
      cache_max_age_minutes: storage.cache_max_age_minutes,
    };
    const reqSig = JSON.stringify(payload);
    if (idempotencyRef.current.signature !== reqSig) {
      idempotencyRef.current = { signature: reqSig, key: crypto.randomUUID() };
    }

    submittingRef.current = true;
    setSubmitting(true);
    setSubmitError('');
    try {
      const result = await adoptExternalNativeRuntime(payload, idempotencyRef.current.key);
      idempotencyRef.current = { signature: '', key: crypto.randomUUID() };
      setPanel(prev => ({ ...prev, confirmOpen: false, selectedCandidateId: null }));
      onAdopted(result);
    } catch (cause) {
      const msg = apiMessage(cause);
      setSubmitError(msg);
      const code = (cause as { code?: string } | null)?.code;
      if (code === 'CANDIDATE_EXPIRED' || code === 'CANDIDATE_STALE' || code === 'CANDIDATE_INVALID') {
        setPanel(prev => ({ ...prev, selectedCandidateId: null, confirmOpen: false, expired: code === 'CANDIDATE_EXPIRED' }));
      } else {
        setPanel(prev => ({ ...prev, confirmOpen: false }));
      }
    } finally {
      submittingRef.current = false;
      setSubmitting(false);
    }
  };

  const confirmCopy = useMemo(() => {
    if (!selectedItem) return null;
    return buildAdoptionConfirmCopy({
      accountLabel: selectedAccount?.alias || panel.result?.account_alias || panel.accountId,
      specLabel: selectedItem.spec_label || '未知 GPU',
      endpointHint: selectedItem.endpoint_hint,
    });
  }, [selectedItem, selectedAccount?.alias, panel.result?.account_alias, panel.accountId]);

  const canOpenConfirm = Boolean(
    selectedItem
    && !panel.expired
    && !panel.loading
    && !submitting
    && !activeConflict
    && configured
    && validTimeouts
    && validStorage
    && storage,
  );

  return (
    <div className={styles.adoptPanel} role="region" aria-label="接管外部 Colab 实例">
      <div className={styles.adoptPanelHead}>
        <div>
          <strong>接管外部 Colab 实例</strong>
          <p className="muted small">
            从你在 Colab 网页打开的空白 GPU 实例中手动单选一台，由 Studio 完全接管并启动 ComfyUI（不申请新 GPU）。
          </p>
        </div>
        <button type="button" className="button secondary" onClick={onCancelMode} disabled={submitting}>
          返回普通启动
        </button>
      </div>

      {activeConflict && (
        <div className={styles.recoveryBanner} data-tone="warn" role="alert">
          <div className={styles.recoveryBannerBody}>
            <div className={styles.recoveryBannerTitle}>
              <ShieldAlert size={15} aria-hidden />
              <strong>当前原生槽位被占用，暂不可接管外部实例</strong>
            </div>
            <p className="muted small">{activeConflict.message}</p>
          </div>
          <div className="actions">
            {activeConflict.action === 'cancel_recovery' && onCancelRecovery && (
              <button type="button" className="button secondary" onClick={onCancelRecovery}>
                取消自动恢复
              </button>
            )}
            {activeConflict.action === 'stop_standby' && activeConflict.instance_id && onStopStandby && (
              <button
                type="button"
                className="button secondary"
                onClick={() => onStopStandby(activeConflict.instance_id!)}
              >
                停止待命卡
              </button>
            )}
            {onOpenCompute && (
              <button type="button" className="button secondary" onClick={onOpenCompute}>
                前往运行监控
              </button>
            )}
          </div>
        </div>
      )}

      <div className={styles.adoptAccountRow}>
        <label className="field">
          目标 Google 算力账号（须手动指定）
          <select
            aria-label="选择接管的目标算力账号"
            value={panel.accountId}
            disabled={submitting}
            onChange={e => handleAccountSelect(e.target.value)}
          >
            <option value="">请选择具体算力账号…</option>
            {adoptableAccounts.map(acc => {
              const bal = balances?.find(b => b.account_id === acc.account_id);
              const balSuffix =
                bal && bal.balance != null && !bal.error ? ` · ${cuNumber(bal.balance)} CU` : '';
              return (
                <option key={acc.account_id} value={acc.account_id}>
                  {acc.alias}
                  {balSuffix}
                </option>
              );
            })}
          </select>
        </label>
        <div className={styles.adoptDiscoverActions}>
          <button
            type="button"
            className="button secondary"
            disabled={!panel.accountId || panel.loading || submitting}
            onClick={() => void handleDiscover()}
          >
            {panel.loading ? <Loader2 size={14} className={styles.spin} aria-hidden /> : (panel.result ? <RefreshCw size={14} aria-hidden /> : <Search size={14} aria-hidden />)}
            {panel.loading ? '查找中…' : (panel.result ? '刷新外部实例' : '查找外部实例')}
          </button>
        </div>
      </div>

      {!panel.accountId && (
        <p className="muted small">请先选择一个已绑定 Colab CLI 授权的 Google 算力账号，再点击「查找外部实例」。</p>
      )}

      {panel.accountId && (
        <div className={styles.adoptWorkspaceMeta}>
          <span>
            <HardDrive size={13} aria-hidden /> 关联 Drive 工作区：<strong>{driveWorkspaceLabel}</strong>
          </span>
          {selectedBalance?.balance != null && !selectedBalance.error && (
            <span className="muted small">当前余额：{cuNumber(selectedBalance.balance)} CU</span>
          )}
          {onOpenSettings && driveWorkspaceLabel === '未绑定可用 Google Drive' && (
            <button type="button" className="button secondary" onClick={onOpenSettings}>
              前往账号设置
            </button>
          )}
        </div>
      )}

      {panel.error && (
        <p className="status error" role="alert">
          {panel.error}
        </p>
      )}

      {submitError && (
        <p className="status error" role="alert">
          {submitError}
        </p>
      )}

      {panel.result && (
        <div className={styles.adoptResultsBox}>
          <div className={styles.adoptResultsHead}>
            <span className="muted small">
              查询时间：{formatClockTime(panel.result.checked_at)}
              {remainingSec !== null && (
                panel.expired
                  ? ' · 候选列表已过期，请刷新后重新选择'
                  : ` · 候选有效期剩余 ${remainingSec} 秒`
              )}
            </span>
            <button
              type="button"
              className="button secondary"
              disabled={panel.loading || submitting}
              onClick={() => void handleDiscover()}
            >
              <RefreshCw size={13} aria-hidden />
              刷新
            </button>
          </div>

          {panel.result.items.length === 0 ? (
            <p className="status" role="status">
              未发现可接管的外部实例。请在同一 Google 账号的 Colab 网页连接 GPU，再回来刷新。
            </p>
          ) : (
            <>
              <div className={styles.adoptCandidateList} role="radiogroup" aria-label="外部 Colab 实例列表">
                {panel.result.items.map((item, idx) => {
                  const isSelected = Boolean(
                    item.eligible && item.candidate_id && panel.selectedCandidateId === item.candidate_id && !panel.expired,
                  );
                  const disabled = !item.eligible || !item.candidate_id || panel.expired || submitting;
                  return (
                    <label
                      key={`${item.endpoint_hint}-${idx}`}
                      className={styles.adoptCandidateRow}
                      data-selected={isSelected ? 'true' : undefined}
                      data-disabled={disabled ? 'true' : undefined}
                    >
                      <input
                        type="radio"
                        name="native-external-runtime-candidate"
                        checked={isSelected}
                        disabled={disabled}
                        onChange={() => {
                          setSubmitError('');
                          setPanel(prev => selectAdoptionCandidate(prev, item.candidate_id));
                        }}
                      />
                      <div className={styles.adoptCandidateMain}>
                        <div className={styles.adoptCandidateTop}>
                          <strong>{item.spec_label || '未知'}</strong>
                          <span className={styles.adoptCandidateHint}>尾号 {item.endpoint_hint || '未知'}</span>
                          <span className={styles.adoptCandidateTag} data-tone={item.eligible && !panel.expired ? 'ok' : 'muted'}>
                            {panel.expired ? '已过期' : (item.eligible ? '可接管' : '不可选')}
                          </span>
                        </div>
                        <div className={styles.adoptCandidateMeta}>
                          <span>内存档位：{item.memory_tier || '未知'}</span>
                          <span>启动时间：{formatStartedAt(item.started_at)}</span>
                        </div>
                        {!item.eligible && (item.reason_message || item.reason_code) && (
                          <p className={styles.adoptCandidateReason}>
                            {item.reason_message || item.reason_code}
                          </p>
                        )}
                      </div>
                    </label>
                  );
                })}
              </div>
              <p className="muted small">
                请核对 GPU 型号与尾号；无法辨认目标时，请先回到 Colab 网页核对后再选择。系统不会预选任何实例。
              </p>
            </>
          )}
        </div>
      )}

      <div className={styles.adoptSubmitBar}>
        <button
          type="button"
          className="button"
          disabled={!canOpenConfirm}
          onClick={openConfirmDialog}
        >
          {submitting ? '正在提交接管…' : '接管并启动'}
        </button>
      </div>

      <dialog
        ref={confirmDialogRef}
        className={`nativeRestartDialog ${styles.adoptConfirmDialog}`}
        aria-labelledby="native-adopt-confirm-title"
        aria-describedby="native-adopt-confirm-desc"
        onCancel={e => {
          e.preventDefault();
          closeConfirmDialog();
        }}
      >
        <h2 id="native-adopt-confirm-title">
          <AlertTriangle size={17} aria-hidden /> 确认完全接管外部实例
        </h2>
        {selectedItem && confirmCopy && (
          <div id="native-adopt-confirm-desc" className={styles.adoptConfirmBody}>
            <p>{confirmCopy.lead}</p>
            <dl className={styles.adoptConfirmSummary}>
              <div>
                <dt>算力账号</dt>
                <dd>{selectedAccount?.alias || panel.result?.account_alias || panel.accountId}</dd>
              </div>
              <div>
                <dt>目标实例</dt>
                <dd>{selectedItem.spec_label || '未知'}（{selectedItem.endpoint_hint}）</dd>
              </div>
              <div>
                <dt>内存档位</dt>
                <dd>{selectedItem.memory_tier || '未知'}</dd>
              </div>
              <div>
                <dt>Drive 工作区</dt>
                <dd>{driveWorkspaceLabel}</dd>
              </div>
              <div>
                <dt>空闲回收 / 会话上限</dt>
                <dd>{idleMinutes} 分钟 / {runtimeMinutes} 分钟</dd>
              </div>
            </dl>
            <p className={styles.adoptConfirmWarning}>{confirmCopy.warning}</p>
          </div>
        )}
        <div className="actions">
          <button
            type="button"
            className="button secondary"
            autoFocus
            disabled={submitting}
            onClick={closeConfirmDialog}
          >
            取消
          </button>
          <button
            type="button"
            className="button danger"
            disabled={submitting || !selectedItem || panel.expired}
            onClick={() => void handleConfirmAdopt()}
          >
            {submitting ? '正在提交…' : '完全接管并启动'}
          </button>
        </div>
      </dialog>
    </div>
  );
}
