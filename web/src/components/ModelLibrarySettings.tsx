import { useEffect, useState } from 'react';
import { Cpu, HardDrive, KeyRound, X } from 'lucide-react';
import { apiFetch, apiMessage } from '../lib/gpu-api';
import {
  ACCOUNT_STRATEGY_OPTIONS,
  DEFAULT_TRANSFER_ACCOUNT_STRATEGY,
  decodeAccountSelectValue,
  encodeAccountSelectValue,
  normalizeAccountStrategy,
  shouldShowAutoStrategies,
  type AccountBalanceLike,
  type AccountSelectionStrategy,
} from '../lib/account-selection';
import { AccountSelectOptions } from './AccountSelectOptions';
import { accountAllowsAllocationSpec } from '../lib/account-allocations';
import { useBodyScrollLock } from '../lib/modal-scroll-lock';
import { libraryApi, type ModelTransferMode, type ModelTransferSettings } from '../lib/model-library';
import styles from '../gpu.module.css';
import settingsStyles from './ModelLibrarySettings.module.css';

export type ModelStorageAccountOption = {
  id?: string;
  account_id?: string;
  alias?: string;
  archived?: boolean;
  enabled?: boolean;
  allow_allocation?: boolean;
  disallowed_allocations?: string[];
  active_instance_count?: number;
  active_instances?: number;
  authorization?: { colab?: { connected?: boolean } };
};

const SOURCE_META = [
  {
    key: 'huggingface',
    label: 'Hugging Face Token',
    placeholder: 'hf_...（访问受限仓库或提升速率时填写）',
  },
  {
    key: 'civitai',
    label: 'Civitai API Key',
    placeholder: '在 Civitai 账号设置中生成（下载需登录模型时填写）',
  },
] as const;

function ModelSourceSettingsPanel({
  active,
  onSaved,
}: {
  active: boolean;
  onSaved?: (status: Record<string, boolean>) => void;
}) {
  const [status, setStatus] = useState<Record<string, boolean>>({});
  const [values, setValues] = useState<Record<string, string>>({});
  const [loading, setLoading] = useState(false);
  const [busyKey, setBusyKey] = useState('');
  const [message, setMessage] = useState('');
  const [error, setError] = useState('');

  useEffect(() => {
    if (!active) return;
    let alive = true;
    setLoading(true);
    setError('');
    setMessage('');
    void libraryApi<Record<string, boolean>>('/source-settings')
      .then((next) => {
        if (!alive) return;
        setStatus(next);
        onSaved?.(next);
      })
      .catch((e) => {
        if (alive) setError(apiMessage(e));
      })
      .finally(() => {
        if (alive) setLoading(false);
      });
    return () => { alive = false; };
  }, [active]);

  async function saveToken(sourceKey: string, label: string) {
    const token = (values[sourceKey] || '').trim();
    if (!token || busyKey) return;
    setBusyKey(sourceKey);
    setError('');
    setMessage('');
    try {
      const next = await libraryApi<Record<string, boolean>>(`/source-settings/${sourceKey}`, { token }, 'PUT');
      setStatus(next);
      onSaved?.(next);
      setValues((curr) => ({ ...curr, [sourceKey]: '' }));
      setMessage(`${label} 已加密保存`);
    } catch (e) {
      setError(apiMessage(e));
    } finally {
      setBusyKey('');
    }
  }

  async function clearToken(sourceKey: string, label: string) {
    if (busyKey) return;
    setBusyKey(sourceKey);
    setError('');
    setMessage('');
    try {
      const next = await libraryApi<Record<string, boolean>>(`/source-settings/${sourceKey}`, { token: '' }, 'PUT');
      setStatus(next);
      onSaved?.(next);
      setValues((curr) => ({ ...curr, [sourceKey]: '' }));
      setMessage(`${label} 已清除`);
    } catch (e) {
      setError(apiMessage(e));
    } finally {
      setBusyKey('');
    }
  }

  return (
    <div className={settingsStyles.modelSourceList}>
      {SOURCE_META.map(({ key, label, placeholder }) => {
        const configured = Boolean(status[key]);
        const inputVal = values[key] || '';
        const isBusy = busyKey === key;
        return (
          <div key={key} className={settingsStyles.modelSourceItem}>
            <div className={settingsStyles.modelSourceHead}>
              <span>{label}</span>
              <span className={`pill ${configured ? 'solid' : ''}`}>
                {loading && !configured ? '读取中…' : configured ? '已配置（已脱敏）' : '未配置'}
              </span>
            </div>
            <label className="field">
              <input
                type="password"
                autoComplete="new-password"
                aria-label={label}
                disabled={Boolean(busyKey)}
                value={inputVal}
                placeholder={configured ? '已加密保存，输入新值可覆盖' : placeholder}
                onChange={(e) => {
                  setValues((curr) => ({ ...curr, [key]: e.target.value }));
                  setMessage('');
                  setError('');
                }}
              />
            </label>
            <div className="actions">
              <button
                type="button"
                className="button secondary small"
                disabled={Boolean(busyKey) || !inputVal.trim()}
                onClick={() => void saveToken(key, label)}
              >
                {isBusy ? '保存中…' : '保存凭据'}
              </button>
              <button
                type="button"
                className="button ghost small"
                disabled={Boolean(busyKey) || !configured}
                onClick={() => void clearToken(key, label)}
              >
                清除
              </button>
            </div>
          </div>
        );
      })}
      {message && <p className="status" role="status">{message}</p>}
      {error && <p className="status error" role="alert">{error}</p>}
    </div>
  );
}

function ModelStorageSettingsPanel({
  active,
  accounts: suppliedAccounts,
}: {
  active: boolean;
  accounts?: ModelStorageAccountOption[];
}) {
  const [accounts, setAccounts] = useState<ModelStorageAccountOption[]>(suppliedAccounts || []);
  const [account, setAccount] = useState('');
  const [savedAccount, setSavedAccount] = useState('');
  const [loading, setLoading] = useState(false);
  const [busy, setBusy] = useState(false);
  const [message, setMessage] = useState('');
  const [error, setError] = useState('');

  useEffect(() => {
    if (suppliedAccounts) setAccounts(suppliedAccounts);
  }, [suppliedAccounts]);

  useEffect(() => {
    if (!active) return;
    let alive = true;
    setLoading(true);
    setError('');
    setMessage('');
    const reqs = suppliedAccounts
      ? Promise.all([Promise.resolve(suppliedAccounts), libraryApi<{ account_id?: string }>('/storage-settings')])
      : Promise.all([
          apiFetch<ModelStorageAccountOption[]>('/api/gpu/accounts'),
          libraryApi<{ account_id?: string }>('/storage-settings'),
        ]);
    void reqs
      .then(([a, s]) => {
        if (!alive) return;
        setAccounts(a);
        const current = s.account_id || '';
        setAccount(current);
        setSavedAccount(current);
      })
      .catch((e) => {
        if (alive) setError(apiMessage(e));
      })
      .finally(() => {
        if (alive) setLoading(false);
      });
    return () => { alive = false; };
  }, [active, suppliedAccounts]);

  async function saveStorage() {
    if (busy) return;
    setBusy(true);
    setError('');
    setMessage('');
    try {
      await libraryApi('/storage-settings', { account_id: account || null }, 'PUT');
      setSavedAccount(account);
      setMessage('存储账号已保存');
    } catch (e) {
      setError(apiMessage(e));
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className={styles.stack} style={{ gap: 10 }}>
      <label className="field">
        长期存储账号
        <select
          value={account}
          disabled={loading || busy}
          onChange={(e) => {
            setAccount(e.target.value);
            setMessage('');
            setError('');
          }}
        >
          <option value="">历史默认 Drive 账号</option>
          {accounts.map((a) => (
            <option key={a.account_id || a.id} value={a.account_id || a.id}>
              {a.alias || a.account_id || a.id}
            </option>
          ))}
        </select>
      </label>
      <p className="muted small">
        所有 GPU 账号共享此模型库。已有模型后禁止直接切换存储账号，防止索引指向另一块 Drive。
      </p>
      <div className="actions">
        <button
          type="button"
          className="button secondary small"
          disabled={loading || busy || account === savedAccount}
          onClick={() => void saveStorage()}
        >
          {busy ? '保存中…' : '保存存储账号'}
        </button>
      </div>
      {message && <p className="status" role="status">{message}</p>}
      {error && <p className="status error" role="alert">{error}</p>}
    </div>
  );
}

export function ModelSourceSettings({ id, defaultOpen = false }: { id?: string; defaultOpen?: boolean } = {}) {
  const [open, setOpen] = useState(defaultOpen);
  useEffect(() => { if (defaultOpen) setOpen(true); }, [defaultOpen]);
  return (
    <details id={id} className="foldable" open={open} onToggle={(e) => setOpen(e.currentTarget.open)}>
      <summary>模型下载源凭据</summary>
      <div className="foldContent">
        <ModelSourceSettingsPanel active={open} />
      </div>
    </details>
  );
}

export function ModelStorageSettings({
  id,
  defaultOpen = false,
  accounts,
}: {
  id?: string;
  defaultOpen?: boolean;
  accounts?: ModelStorageAccountOption[];
} = {}) {
  const [open, setOpen] = useState(defaultOpen);
  useEffect(() => { if (defaultOpen) setOpen(true); }, [defaultOpen]);
  return (
    <details id={id} className="foldable" open={open} onToggle={(e) => setOpen(e.currentTarget.open)}>
      <summary>模型库 Drive 存储账号</summary>
      <div className="foldContent">
        <ModelStorageSettingsPanel active={open} accounts={accounts} />
      </div>
    </details>
  );
}

const DEFAULT_TRANSFER_SETTINGS: ModelTransferSettings = {
  mode: 'local',
  small_file_filter_enabled: false,
  small_file_threshold_mb: 200,
  account_id: null,
  account_selection_strategy: DEFAULT_TRANSFER_ACCOUNT_STRATEGY,
};

function ModelTransferSettingsPanel({
  active,
  accounts: suppliedAccounts,
  balances,
  onSaved,
}: {
  active: boolean;
  accounts?: ModelStorageAccountOption[];
  balances?: AccountBalanceLike[];
  onSaved?: (next: ModelTransferSettings) => void;
}) {
  const [accounts, setAccounts] = useState<ModelStorageAccountOption[]>(suppliedAccounts || []);
  const [mode, setMode] = useState<ModelTransferMode>('local');
  const [smallEnabled, setSmallEnabled] = useState(false);
  const [thresholdText, setThresholdText] = useState('200');
  const [accountId, setAccountId] = useState('');
  const [accountStrategy, setAccountStrategy] = useState<AccountSelectionStrategy>(DEFAULT_TRANSFER_ACCOUNT_STRATEGY);
  const accountReady = (account: ModelStorageAccountOption) =>
    !account.archived
    && account.enabled !== false
    && account.allow_allocation !== false
    && accountAllowsAllocationSpec(account, 'CPU')
    && account.authorization?.colab?.connected === true;
  const readyAccounts = accounts.filter(accountReady);
  const showAutoStrategies = shouldShowAutoStrategies(readyAccounts.length);
  const effectiveAccountId = accountId || (!showAutoStrategies && readyAccounts.length === 1 ? (readyAccounts[0].account_id || readyAccounts[0].id || '') : '');
  const invalidTransferBinding = accounts.length > 0 && Boolean(accountId && !accounts.some(account =>
    (account.account_id || account.id) === accountId && accountReady(account)));
  const [saved, setSaved] = useState<ModelTransferSettings>(DEFAULT_TRANSFER_SETTINGS);
  const [loading, setLoading] = useState(false);
  const [busy, setBusy] = useState(false);
  const [message, setMessage] = useState('');
  const [error, setError] = useState('');

  useEffect(() => {
    if (suppliedAccounts) setAccounts(suppliedAccounts);
  }, [suppliedAccounts]);

  useEffect(() => {
    if (!active) return;
    let alive = true;
    setLoading(true);
    setError('');
    setMessage('');
    const reqs = suppliedAccounts
      ? Promise.all([Promise.resolve(suppliedAccounts), libraryApi<ModelTransferSettings>('/transfer-settings')])
      : Promise.all([
          apiFetch<ModelStorageAccountOption[]>('/api/gpu/accounts'),
          libraryApi<ModelTransferSettings>('/transfer-settings'),
        ]);
    void reqs
      .then(([a, cfg]) => {
        if (!alive) return;
        setAccounts(a);
        const normalized: ModelTransferSettings = {
          mode: cfg.mode === 'colab_cpu' ? 'colab_cpu' : 'local',
          small_file_filter_enabled: Boolean(cfg.small_file_filter_enabled),
          small_file_threshold_mb: Number.isInteger(cfg.small_file_threshold_mb) && cfg.small_file_threshold_mb >= 1
            ? cfg.small_file_threshold_mb
            : 200,
          account_id: cfg.account_id || null,
          account_selection_strategy: normalizeAccountStrategy(
            cfg.account_selection_strategy,
            DEFAULT_TRANSFER_ACCOUNT_STRATEGY,
          ),
        };
        setSaved(normalized);
        setMode(normalized.mode);
        setSmallEnabled(normalized.small_file_filter_enabled);
        setThresholdText(String(normalized.small_file_threshold_mb));
        setAccountId(normalized.account_id || '');
        setAccountStrategy(normalized.account_selection_strategy || DEFAULT_TRANSFER_ACCOUNT_STRATEGY);
      })
      .catch((e) => {
        if (alive) setError(apiMessage(e));
      })
      .finally(() => {
        if (alive) setLoading(false);
      });
    return () => { alive = false; };
  }, [active, suppliedAccounts]);

  const parsedThreshold = Number.parseInt(thresholdText.trim(), 10);
  const thresholdValid = Number.isInteger(parsedThreshold) && parsedThreshold >= 1 && parsedThreshold <= 102400;
  const dirty = (
    mode !== saved.mode
    || smallEnabled !== saved.small_file_filter_enabled
    || (thresholdValid ? parsedThreshold : -1) !== saved.small_file_threshold_mb
    || (accountId || null) !== saved.account_id
    || accountStrategy !== (saved.account_selection_strategy || DEFAULT_TRANSFER_ACCOUNT_STRATEGY)
  );

  async function saveTransfer() {
    if (busy) return;
    if (!thresholdValid) {
      setError('小文件过滤阈值请输入 1 至 102400 之间的整数（MB）');
      return;
    }
    setBusy(true);
    setError('');
    setMessage('');
    try {
      const next = await libraryApi<ModelTransferSettings>(
        '/transfer-settings',
        {
          mode,
          small_file_filter_enabled: smallEnabled,
          small_file_threshold_mb: parsedThreshold,
          account_id: accountId || null,
          account_selection_strategy: accountStrategy,
        },
        'PUT',
      );
      setSaved(next);
      setMode(next.mode);
      setSmallEnabled(next.small_file_filter_enabled);
      setThresholdText(String(next.small_file_threshold_mb));
      setAccountId(next.account_id || '');
      setAccountStrategy(normalizeAccountStrategy(next.account_selection_strategy, DEFAULT_TRANSFER_ACCOUNT_STRATEGY));
      setMessage('下载方式设置已保存');
      onSaved?.(next);
    } catch (e) {
      setError(apiMessage(e));
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className={styles.stack} style={{ gap: 10 }}>
      <label className="field">
        全局下载与校验方式
        <select
          aria-label="全局下载与校验方式"
          value={mode}
          disabled={loading || busy}
          onChange={(e) => {
            setMode(e.target.value === 'colab_cpu' ? 'colab_cpu' : 'local');
            setMessage('');
            setError('');
          }}
        >
          <option value="local">本机下载（默认，不消耗 CU）</option>
          <option value="colab_cpu">Colab CPU 云端下载（~0.07 CU/h，零服务器流量）</option>
        </select>
      </label>

      {mode === 'colab_cpu' ? (
        <>
          <p className="muted small">
            下载与需要读取字节的校验任务将按顺序在 Colab 标准 CPU 实例上执行，直接上传至模型库 Drive，队列清空后保留 2 分钟短空闲窗口自动释放。
          </p>

          <label className={styles.checkboxRow}>
            <input
              type="checkbox"
              checked={smallEnabled}
              disabled={loading || busy}
              onChange={(e) => {
                setSmallEnabled(e.target.checked);
                setMessage('');
                setError('');
              }}
            />
            <span>启用小文件过滤（小于等于阈值时忽略云端设置，直接走本机下载与校验）</span>
          </label>

          {smallEnabled && (
            <label className="field">
              小文件阈值（MB，≤ 此值走本机）
              <div className={settingsStyles.modelThresholdRow}>
                <input
                  type="number"
                  min={1}
                  max={102400}
                  step={1}
                  aria-label="小文件过滤阈值（MB）"
                  disabled={loading || busy}
                  value={thresholdText}
                  onChange={(e) => {
                    setThresholdText(e.target.value);
                    setMessage('');
                    setError('');
                  }}
                />
                <span className="muted small">MB（未知大小时仍走 Colab CPU）</span>
              </div>
            </label>
          )}

          <label className="field">
            下载专用账号
            <select
              aria-label="下载专用账号"
              value={effectiveAccountId ? effectiveAccountId : encodeAccountSelectValue(null, accountStrategy, DEFAULT_TRANSFER_ACCOUNT_STRATEGY)}
              disabled={loading || busy}
              onChange={(e) => {
                const decoded = decodeAccountSelectValue(e.target.value, accountStrategy);
                setAccountId(decoded.accountId || '');
                if (!decoded.accountId) setAccountStrategy(decoded.strategy);
                setMessage('');
                setError('');
              }}
            >
              <AccountSelectOptions
                accounts={readyAccounts.map((a) => ({ ...a, keyId: a.account_id || a.id || '' }))}
                eligibleCount={readyAccounts.length}
                selectedAccountId={effectiveAccountId || null}
                selectedStrategy={accountStrategy}
                defaultStrategy={DEFAULT_TRANSFER_ACCOUNT_STRATEGY}
                balances={balances}
                invalidAccountLabel={invalidTransferBinding ? `${accounts.find(account => (account.account_id || account.id) === accountId)?.alias || accountId}（不可用）` : null}
                forceShowAutoOption={!effectiveAccountId && readyAccounts.length === 0}
              />
            </select>
          </label>
          {!effectiveAccountId && showAutoStrategies && (
            <p className="muted small">
              {ACCOUNT_STRATEGY_OPTIONS.find((item) => item.value === accountStrategy)?.shortHint}
            </p>
          )}
          {invalidTransferBinding && <p className="status error" role="alert">下载专用账号不可用。请选择健康账号，或<button type="button" className="button secondary" onClick={() => { setAccountId(''); setAccountStrategy(DEFAULT_TRANSFER_ACCOUNT_STRATEGY); }}>跟随自动账号池</button></p>}
        </>
      ) : (
        <p className="muted small">
          由当前服务器按 16 MiB 分块流式直传 Google Drive，宿主机零磁盘占用且不消耗 Colab CU；如需节省服务器出口流量，可切换为 Colab CPU 云端下载。
        </p>
      )}

      <div className="actions">
        <button
          type="button"
          className="button secondary small"
          disabled={loading || busy || !dirty}
          onClick={() => void saveTransfer()}
        >
          {busy ? '保存中…' : '保存下载设置'}
        </button>
      </div>
      {message && <p className="status" role="status">{message}</p>}
      {error && <p className="status error" role="alert">{error}</p>}
    </div>
  );
}

export function ModelLibrarySettingsDialog({
  open,
  accounts,
  balances,
  onClose,
  onTransferSettingsSaved,
  onSourceSettingsSaved,
}: {
  open: boolean;
  accounts?: ModelStorageAccountOption[];
  balances?: AccountBalanceLike[];
  onClose: () => void;
  onTransferSettingsSaved?: (next: ModelTransferSettings) => void;
  onSourceSettingsSaved?: (status: Record<string, boolean>) => void;
}) {
  useBodyScrollLock(open);

  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        e.stopPropagation();
        onClose();
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [open, onClose]);

  if (!open) return null;

  return (
    <div className={styles.dialogBackdrop} role="presentation" onClick={onClose}>
      <section
        className={`${styles.dialog} ${settingsStyles.modelSettingsDialog}`}
        role="dialog"
        aria-modal="true"
        aria-label="模型库设置"
        onClick={(e) => e.stopPropagation()}
      >
        <div className={styles.cardHead}>
          <h2>模型库设置</h2>
          <button type="button" className={styles.iconGhost} aria-label="关闭" onClick={onClose}>
            <X size={18} aria-hidden />
          </button>
        </div>

        <section className={settingsStyles.modelSettingsSection} aria-label="模型下载与校验方式">
          <div className={settingsStyles.modelSettingsSectionHead}>
            <h3>
              <Cpu size={15} strokeWidth={1.7} aria-hidden />
              模型下载与校验方式
            </h3>
          </div>
          <ModelTransferSettingsPanel
            active={open}
            accounts={accounts}
            balances={balances}
            onSaved={onTransferSettingsSaved}
          />
        </section>

        <section className={settingsStyles.modelSettingsSection} aria-label="模型库 Drive 存储账号">
          <div className={settingsStyles.modelSettingsSectionHead}>
            <h3>
              <HardDrive size={15} strokeWidth={1.7} aria-hidden />
              模型库 Drive 存储账号
            </h3>
          </div>
          <ModelStorageSettingsPanel active={open} accounts={accounts} />
        </section>

        <section className={settingsStyles.modelSettingsSection} aria-label="模型下载源凭据">
          <div className={settingsStyles.modelSettingsSectionHead}>
            <h3>
              <KeyRound size={15} strokeWidth={1.7} aria-hidden />
              模型下载源凭据
            </h3>
          </div>
          <p className="muted small">
            下载或搜索受限的 Hugging Face 仓库、Civitai 里站（civitai.red）及 NSFW / 需登录模型时自动携带凭据，服务端加密保存。
          </p>
          <ModelSourceSettingsPanel active={open} onSaved={onSourceSettingsSaved} />
        </section>
      </section>
    </div>
  );
}
