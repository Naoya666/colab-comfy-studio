import { useCallback, useEffect, useMemo, useRef, useState, type FormEvent } from 'react';
import {
  Activity,
  Archive,
  ArchiveRestore,
  ArrowLeftRight,
  HardDrive,
  KeyRound,
  MoreHorizontal,
  Pencil,
  RefreshCw,
  SlidersHorizontal,
  Trash2,
  Unlink,
  X,
  Zap,
} from 'lucide-react';
import {
  apiMessage,
  archiveGoogleAccount,
  checkAccountAuth,
  getAccountBindings,
  replaceGoogleAccount,
  unarchiveGoogleAccount,
  type AccountBinding,
  type AccountBindings,
  type ColabRestQuotaSnapshot,
  type CredentialAuthState,
  completeColabCliAuth,
  completeGoogleAccountAuth,
  createGoogleAccount,
  deleteGoogleAccount,
  disconnectGoogleAccount,
  disconnectGoogleAccountPurpose,
  getGoogleAccounts,
  getGpuSpecOrder,
  importColabCliCredentials,
  startColabCliAuth,
  startGoogleAccountAuth,
  updateGoogleAccount,
  type CuAccountOverview,
} from '../lib/gpu-api';
import type {
  ColabCliAuthCompleteResponse,
  ColabCliAuthStartResponse,
  ColabCliImportRequest,
  GoogleAuthChannel,
  GoogleWebOAuthCompleteResponse,
  GoogleWebOAuthPurpose,
  GoogleWebOAuthStartResponse,
} from '../lib/v020-types';
import { cuNumber, formatDateTime } from '../lib/ui-helpers';
import { validateAccountAlias } from '../lib/account-selection';
import {
  DEFAULT_ALLOCATION_GPUS,
  buildAccountAllocationOptions,
  normalizeDisallowedAllocations,
} from '../lib/account-allocations';
import { useBodyScrollLock } from '../lib/modal-scroll-lock';
import { ColabCliAuthDialog } from './ColabCliAuthDialog';
import { GoogleWebOAuthDialog } from './GoogleWebOAuthDialog';
import styles from './v020.module.css';

export type AccountStatus = 'connected' | 'needs_reauth' | 'disabled' | 'error' | string;
export type AuthorizationStatus = 'connected' | 'needs_reauth' | 'disabled' | 'error' | 'not_connected' | string;

export interface GpuAccount {
  account_id: string;
  alias: string;
  status: AccountStatus;
  archived?: boolean;
  archived_at?: string;
  replaced_by_account_id?: string | null;
  colab_auth_state?: CredentialAuthState;
  colab_rest_auth_state?: CredentialAuthState;
  colab_rest_connected?: boolean;
  rest_quota?: ColabRestQuotaSnapshot | null;
  drive_auth_state?: CredentialAuthState;
  colab?: { status?: AuthorizationStatus; scopes?: string[]; checked_at?: string; expires_at?: string; auth_channel?: GoogleAuthChannel | null };
  drive?: { status?: AuthorizationStatus; scopes?: string[]; checked_at?: string; expires_at?: string };
  colab_status?: AuthorizationStatus;
  drive_status?: AuthorizationStatus;
  drive_account_id?: string | null;
  drive_account_alias?: string | null;
  drive_dependents?: string[];
  authorization?: {
    colab?: {
      connected?: boolean;
      auth_state?: CredentialAuthState;
      auth_subreason?: string | null;
      delegated_reauth_required?: boolean;
      auth_error_code?: string | null;
      configured?: boolean;
      expires_at?: string | number | null;
      message?: string;
      auth_channel?: GoogleAuthChannel | null;
      cli_available?: boolean;
    };
    colab_rest?: {
      connected?: boolean;
      auth_state?: CredentialAuthState;
      auth_subreason?: string | null;
      auth_error_code?: string | null;
      configured?: boolean;
      expires_at?: string | number | null;
      message?: string;
      auth_channel?: GoogleAuthChannel | null;
      gcp_project_number?: string | null;
      rest_quota?: ColabRestQuotaSnapshot | null;
    };
    drive?: {
      connected?: boolean;
      auth_state?: CredentialAuthState;
      auth_subreason?: string | null;
      delegated_reauth_required?: boolean;
      auth_error_code?: string | null;
      configured?: boolean;
      expires_at?: string | number | null;
      message?: string;
      auth_channel?: GoogleAuthChannel | null;
      delegated_to?: string;
      delegated_alias?: string;
    };
  };
  allow_allocation?: boolean;
  disallowed_allocations?: string[];
  eligible_gpus?: string[];
  eligible_gpus_checked_at?: number | null;
  enabled?: boolean;
  budget?: number | Record<string, unknown> | null;
  budget_limit?: number | null;
  strategy?: string;
  instance_count?: number;
  active_instance_count?: number;
  active_instances?: number;
  active_tasks?: number;
  last_checked_at?: string;
  last_error?: string;
  email_masked?: string;
  [key: string]: unknown;
}

export interface GpuInstance {
  /** Backend presents the durable resource id as `id`; instance_id is legacy input compatibility. */
  id?: string;
  instance_id?: string;
  instance_label?: string;
  label?: string;
  account_id?: string | null;
  account_alias_snapshot?: string;
  provider?: 'mock' | 'colab' | string;
  instance_pool?: 'native' | 'creation' | 'ephemeral' | 'reverse' | 'cpu_transfer' | 'training' | string;
  state?: string;
  active_mode?: 'idle' | 'headless' | 'native_webui' | string;
  training_active?: boolean;
  train_run_id?: string | null;
  fizgig_session_id?: string | null;
  soft_deadline_epoch?: number | null;
  actual_spec?: { variant?: string; accelerator?: string; shape?: string; [key: string]: unknown } | null;
  version?: number;
  lifecycle?: string;
  retention_mode?: string;
  retain_idle_minutes?: number | null;
  gpu_reported?: string;
  runtime_spec_requested?: { accelerator?: string; variant?: string; [key: string]: unknown } | null;
  runtime_spec_reported?: string | Record<string, unknown> | null;
  creation_runtime?: Record<string, unknown> | null;
  current_job_id?: string | null;
  current_job_title?: string;
  created_at?: string;
  last_seen_at?: string;
  retained_until?: string | null;
  runtime_deleted?: boolean;
  remote_delete_source?: string | null;
  idle_deadline_at?: string | null;
  hard_deadline_at?: string | null;
  estimated_units?: number | null;
  actual_units?: number | null;
  unit_rate?: number | null;
  verified?: boolean;
  runtime_verified?: boolean;
  last_error_code?: string;
  last_error?: string;
  recovery_group_id?: string | null;
  recovery_generation?: number | null;
  parent_instance_id?: string | null;
  replaced_by_instance_id?: string | null;
  recovery_plan_id?: string | null;
  recovery_source?: string | null;
  venv_isolated?: boolean;
  model_transfer?: boolean;
  current_model_task_id?: string | null;
  current_model_filename?: string | null;
  vm_allocated_at?: number | null;
  domain_generation?: number;
  transfer_state?: {
    transfer_id?: string;
    from_pool?: string;
    to_pool?: string;
    phase?: string;
    transfer_job_id?: string;
    native_bootstrap_job_id?: string;
    started_at?: number | null;
    completed_at?: number | null;
    error_code?: string | null;
    error_message?: string | null;
  } | null;
  transfer_history?: Array<{
    transfer_id: string;
    from_pool: string;
    to_pool: string;
    started_at?: number | null;
    completed_at?: number | null;
    transfer_job_id?: string;
    domain_generation?: number;
  }>;
  native_bootstrap_failed?: boolean;
  native_bootstrap_error?: string | null;
  ephemeral_standby?: boolean;
  quarantine_reason?: string | null;
  [key: string]: unknown;
}

export interface GpuInstanceJob {
  id: string;
  title?: string;
  state?: string;
  progress?: number;
  created_at?: string;
  updated_at?: string;
  account_alias_snapshot?: string;
  [key: string]: unknown;
}

export interface GpuInstanceEvent {
  id?: string;
  event_type?: string;
  state?: string;
  message?: string;
  created_at?: string;
  [key: string]: unknown;
}

export interface AccountDirectoryApi {
  getGpuAccounts: () => Promise<GpuAccount[]>;
  createGpuAccount: (body: { alias: string; enabled?: boolean; allow_allocation?: boolean }, idempotencyKey: string) => Promise<GpuAccount>;
  updateGpuAccount: (accountId: string, patch: Record<string, unknown>, idempotencyKey: string) => Promise<GpuAccount>;
  disconnectGpuAccount: (
    accountId: string,
    idempotencyKey: string,
    confirmActiveStop: boolean,
    revokeRemote?: boolean,
  ) => Promise<unknown>;
  disconnectGpuAccountPurpose: (
    accountId: string,
    body: { purpose: 'colab' | 'colab_rest' | 'drive'; revoke_remote?: boolean; confirm_project_scope_revoke?: boolean },
    idempotencyKey?: string,
  ) => Promise<{
    account_id: string;
    purpose: string;
    disconnected: boolean;
    remote_confirmed?: boolean;
    revoke_remote?: boolean;
    status?: string;
    shared_project_notice?: string;
  }>;
  deleteGpuAccount: (
    accountId: string,
    idempotencyKey: string,
    revokeRemote?: boolean,
  ) => Promise<{ account_id?: string; deleted?: boolean; cleared_defaults?: string[] }>;
  startGpuAccountAuth: (
    accountId: string,
    purpose: GoogleWebOAuthPurpose,
    idempotencyKey: string,
  ) => Promise<GoogleWebOAuthStartResponse | string>;
  completeGpuAccountAuth: (
    accountId: string,
    purpose: GoogleWebOAuthPurpose,
    body: { callback_url?: string; code?: string; state?: string },
    idempotencyKey: string,
  ) => Promise<GoogleWebOAuthCompleteResponse>;
  startColabCliAuth: (accountId: string, idempotencyKey: string) => Promise<ColabCliAuthStartResponse>;
  completeColabCliAuth: (
    accountId: string,
    body: { state: string; code: string },
    idempotencyKey: string,
  ) => Promise<ColabCliAuthCompleteResponse>;
  importColabCliCredentials: (
    accountId: string,
    body: ColabCliImportRequest,
    idempotencyKey: string,
  ) => Promise<ColabCliAuthCompleteResponse>;
}

export interface AccountDirectoryProps {
  /** Optional externally loaded list. When supplied it is kept in sync with the view. */
  accounts?: GpuAccount[];
  /** When true, parent already fetched accounts; skip redundant initial GET /api/gpu/accounts on mount. */
  accountsLoaded?: boolean;
  balances?: CuAccountOverview[];
  api?: Partial<AccountDirectoryApi>;
  onAccountsChange?: (accounts: GpuAccount[]) => void;
  /** Hide inner section title when embedded inside a parent Card that already provides a heading. */
  hideTitle?: boolean;
  onOpenAccountMigration?: (opts?: { sourceAccountId?: string }) => void;
}

let idSequence = 0;
function newIdempotencyKey(prefix: string): string {
  idSequence += 1;
  return `${prefix}-${Date.now().toString(36)}-${idSequence.toString(36)}`;
}

function listPayload(value: unknown): GpuAccount[] {
  if (Array.isArray(value)) return value as GpuAccount[];
  if (value && typeof value === 'object') {
    const record = value as Record<string, unknown>;
    for (const key of ['accounts', 'items', 'data']) if (Array.isArray(record[key])) return record[key] as GpuAccount[];
  }
  return [];
}

function accountPayload(value: unknown): GpuAccount {
  if (value && typeof value === 'object' && 'account_id' in value) return value as GpuAccount;
  if (value && typeof value === 'object' && 'data' in value) return accountPayload((value as Record<string, unknown>).data);
  return value as GpuAccount;
}

const defaultAccountApi: AccountDirectoryApi = {
  getGpuAccounts: async () => listPayload(await getGoogleAccounts()),
  createGpuAccount: async (body, key) => accountPayload(await createGoogleAccount(body, key)),
  updateGpuAccount: async (accountId, patch, key) => accountPayload(await updateGoogleAccount(accountId, patch as Parameters<typeof updateGoogleAccount>[1], key)),
  disconnectGpuAccount: (accountId, key, _confirmActiveStop, revokeRemote) =>
    disconnectGoogleAccount(accountId, key, typeof revokeRemote === 'boolean' ? { revoke_remote: revokeRemote } : undefined),
  disconnectGpuAccountPurpose: (accountId, body, key) =>
    disconnectGoogleAccountPurpose(accountId, body, key),
  deleteGpuAccount: (accountId, key, revokeRemote) =>
    deleteGoogleAccount(accountId, key, typeof revokeRemote === 'boolean' ? { revoke_remote: revokeRemote } : undefined),
  startGpuAccountAuth: (accountId, purpose, key) => startGoogleAccountAuth(accountId, purpose, key),
  completeGpuAccountAuth: (accountId, purpose, body, key) => completeGoogleAccountAuth(accountId, purpose, body, key),
  startColabCliAuth: (accountId, key) => startColabCliAuth(accountId, key),
  completeColabCliAuth: (accountId, body, key) => completeColabCliAuth(accountId, body, key),
  importColabCliCredentials: (accountId, body, key) => importColabCliCredentials(accountId, body, key),
};

function authStatus(account: GpuAccount, purpose: 'colab' | 'colab_rest' | 'drive'): AuthorizationStatus {
  const authorization = account.authorization?.[purpose];
  if (authorization?.auth_state === 'client_misconfigured') return 'client_misconfigured';
  if (authorization?.auth_state === 'reauth_required' || authorization?.message) return 'needs_reauth';
  if (authorization) return authorization.connected ? 'connected' : 'not_connected';
  if (purpose === 'colab_rest') {
    if (account.colab_rest_auth_state === 'client_misconfigured') return 'client_misconfigured';
    if (account.colab_rest_auth_state === 'reauth_required') return 'needs_reauth';
    return account.colab_rest_connected ? 'connected' : 'not_connected';
  }
  return account[purpose]?.status || account[`${purpose}_status`] || 'not_connected';
}

function accountRestQuota(account: GpuAccount): ColabRestQuotaSnapshot | null {
  return account.rest_quota || account.authorization?.colab_rest?.rest_quota || null;
}

function formatCooldownRemaining(untilEpoch: number | null | undefined): string | null {
  if (!untilEpoch) return null;
  const rem = Math.ceil(untilEpoch - Date.now() / 1000);
  if (rem <= 0) return null;
  if (rem < 60) return `${rem}s`;
  const mins = Math.ceil(rem / 60);
  return `${mins}m`;
}

function colabChannel(account: GpuAccount): GoogleAuthChannel | null {
  return account.authorization?.colab?.auth_channel || account.colab?.auth_channel || null;
}

function channelLabel(channel: GoogleAuthChannel | null): string | null {
  if (channel === 'colab_cli') return 'Colab CLI';
  if (channel === 'web_oauth') return 'Web OAuth';
  return null;
}

function statusLabel(status: string): string {
  return ({ connected: '已连接', needs_reauth: '需重新授权', archived: '已归档', disabled: '已停用', error: '错误', client_misconfigured: 'OAuth 配置异常', not_connected: '未连接' } as Record<string, string>)[status] || status;
}

function activeCount(account: GpuAccount): number {
  return Number(account.active_instance_count ?? account.active_instances ?? 0);
}

function checkedAt(account: GpuAccount): string {
  const value = account.last_checked_at || account.colab?.checked_at || account.drive?.checked_at;
  if (!value) return '尚未检查';
  const date = new Date(value);
  return Number.isNaN(date.getTime()) ? String(value) : date.toLocaleString();
}

function shortCheckedAt(account: GpuAccount): string {
  const value = account.last_checked_at || account.colab?.checked_at || account.drive?.checked_at;
  if (!value) return '尚未检查';
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return String(value);
  const now = new Date();
  const hh = String(date.getHours()).padStart(2, '0');
  const mm = String(date.getMinutes()).padStart(2, '0');
  const sameDay =
    date.getFullYear() === now.getFullYear() &&
    date.getMonth() === now.getMonth() &&
    date.getDate() === now.getDate();
  return sameDay ? `${hh}:${mm} 检查` : `${date.getMonth() + 1}/${date.getDate()} ${hh}:${mm} 检查`;
}

export function AccountDirectory({
  accounts: suppliedAccounts,
  accountsLoaded = false,
  balances = [],
  api,
  onAccountsChange,
  hideTitle = false,
  onOpenAccountMigration,
}: AccountDirectoryProps) {
  const accountApi = useMemo(() => ({ ...defaultAccountApi, ...api }), [api]);
  const [accounts, setAccounts] = useState<GpuAccount[]>(suppliedAccounts || []);
  const [alias, setAlias] = useState('');
  const [editingId, setEditingId] = useState<string | null>(null);
  const [editAlias, setEditAlias] = useState('');
  const [openMenuId, setOpenMenuId] = useState<string | null>(null);
  const [configuringAccountId, setConfiguringAccountId] = useState<string | null>(null);
  const [cliAuthAccount, setCliAuthAccount] = useState<GpuAccount | null>(null);
  const [webOAuthTarget, setWebOAuthTarget] = useState<{ account: GpuAccount; purpose: GoogleWebOAuthPurpose } | null>(null);
  const [disconnecting, setDisconnecting] = useState<GpuAccount | null>(null);
  const [disconnectRevokeRemote, setDisconnectRevokeRemote] = useState(true);
  const [disconnectingPurpose, setDisconnectingPurpose] = useState<{ account: GpuAccount; purpose: 'colab_rest' } | null>(null);
  const [purposeRevokeRemote, setPurposeRevokeRemote] = useState(false);
  const [confirmProjectScopeRevoke, setConfirmProjectScopeRevoke] = useState(false);
  const [deleting, setDeleting] = useState<GpuAccount | null>(null);
  const [deleteRevokeRemote, setDeleteRevokeRemote] = useState(true);
  const [lifecycle, setLifecycle] = useState<{ account: GpuAccount; action: 'archive' | 'replace' } | null>(null);
  const [bindings, setBindings] = useState<AccountBindings | null>(null);
  const [targetId, setTargetId] = useState('');
  const [newAlias, setNewAlias] = useState('');
  const [archiveSource, setArchiveSource] = useState(false);
  const [copySettings, setCopySettings] = useState(true);
  const [clearBindings, setClearBindings] = useState(false);
  const [migrateKinds, setMigrateKinds] = useState<AccountBinding['kind'][]>([]);
  const [lifecycleError, setLifecycleError] = useState('');
  useBodyScrollLock(Boolean(configuringAccountId || disconnecting || disconnectingPurpose || deleting || lifecycle));
  const [busy, setBusy] = useState<string | null>(null);
  const [status, setStatus] = useState('');
  const [error, setError] = useState('');
  const [orderedGpus, setOrderedGpus] = useState<string[]>([...DEFAULT_ALLOCATION_GPUS]);
  const keyRef = useRef<Record<string, string>>({});
  const loadRef = useRef(false);

  useEffect(() => {
    const controller = new AbortController();
    void getGpuSpecOrder(controller.signal)
      .then((order) => {
        const names: string[] = [];
        for (const item of order?.ordered_specs || []) {
          const acc = typeof item?.accelerator === 'string' ? item.accelerator.trim().toUpperCase() : '';
          if (acc && acc !== 'NONE' && !names.includes(acc)) names.push(acc);
        }
        if (names.length > 0) setOrderedGpus(names);
      })
      .catch(() => {
        // Fallback to DEFAULT_ALLOCATION_GPUS when settings endpoint is unavailable.
      });
    return () => controller.abort();
  }, []);

  const replaceAccounts = useCallback((next: GpuAccount[]) => {
    setAccounts(next);
    onAccountsChange?.(next);
  }, [onAccountsChange]);

  const refresh = useCallback(async () => {
    if (loadRef.current) return;
    loadRef.current = true;
    setError('');
    try {
      replaceAccounts(await accountApi.getGpuAccounts());
    } catch (cause) {
      setError(apiMessage(cause));
    } finally {
      loadRef.current = false;
    }
  }, [accountApi, replaceAccounts]);

  const skipInitialRefresh = useRef(accountsLoaded);
  useEffect(() => {
    if (suppliedAccounts) setAccounts(suppliedAccounts);
  }, [suppliedAccounts]);
  useEffect(() => {
    if (skipInitialRefresh.current) {
      skipInitialRefresh.current = false;
      return;
    }
    void refresh();
  }, [refresh]);

  useEffect(() => {
    if (!openMenuId) return;
    const onPointerDown = (event: PointerEvent) => {
      const target = event.target as HTMLElement | null;
      if (target?.closest('[data-account-menu]')) return;
      setOpenMenuId(null);
    };
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === 'Escape') setOpenMenuId(null);
    };
    document.addEventListener('pointerdown', onPointerDown);
    document.addEventListener('keydown', onKeyDown);
    return () => {
      document.removeEventListener('pointerdown', onPointerDown);
      document.removeEventListener('keydown', onKeyDown);
    };
  }, [openMenuId]);

  useEffect(() => {
    if (!configuringAccountId) return;
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === 'Escape' && !busy) setConfiguringAccountId(null);
    };
    document.addEventListener('keydown', onKeyDown);
    return () => document.removeEventListener('keydown', onKeyDown);
  }, [configuringAccountId, busy]);

  const configuringAccount = useMemo(
    () => (configuringAccountId ? accounts.find((item) => item.account_id === configuringAccountId) || null : null),
    [accounts, configuringAccountId],
  );

  const driveCandidates = useMemo(
    () => accounts.filter((item) => !item.archived && !item.drive_account_id && authStatus(item, 'drive') === 'connected'),
    [accounts],
  );

  function keyFor(operation: string): string {
    return keyRef.current[operation] ||= newIdempotencyKey(operation);
  }
  function finishKey(operation: string) { delete keyRef.current[operation]; }

  async function openLifecycle(account: GpuAccount, action: 'archive' | 'replace') {
    setLifecycle({ account, action });
    setBindings(null);
    setTargetId('');
    setNewAlias('');
    setArchiveSource(false);
    setCopySettings(true);
    setClearBindings(false);
    setLifecycleError('');
    try {
      const inventory = await getAccountBindings(account.account_id);
      setBindings(inventory);
      setMigrateKinds([...new Set(inventory.bindings.filter(item => item.supports_auto_pool).map(item => item.kind))]);
    } catch (cause) {
      setLifecycleError(apiMessage(cause));
    }
  }

  async function probeAccount(account: GpuAccount, purpose: 'colab' | 'colab_rest' | 'drive') {
    setBusy(`check-${account.account_id}`);
    setError('');
    setStatus('');
    try {
      const targetAccountId = (purpose === 'drive' ? account.authorization?.drive?.delegated_to : undefined) || account.account_id;
      const result = await checkAccountAuth(targetAccountId, purpose);
      if (purpose === 'colab_rest') {
        const restCheck = result.checks?.colab_rest;
        if (result.colab_rest_ok) {
          const tier = restCheck?.subscription_tier ? `（${restCheck.subscription_tier}）` : '';
          setStatus(`官方 REST API 通道检测通过${tier}。`);
        } else {
          setError(restCheck?.probe_error || '官方 REST API 通道检测未通过，请确认已在 GCP 启用 Colaboratory API 并检查授权状态。');
        }
      } else {
        setStatus((purpose === 'colab' ? result.colab_ok : result.drive_ok) ? '连接检测通过。' : '连接检测未通过，请查看账号状态。');
      }
      await refresh();
    } catch (cause) {
      setError(apiMessage(cause));
    } finally {
      setBusy(null);
    }
  }

  async function submitLifecycle() {
    if (!lifecycle) return;
    const { account, action } = lifecycle;
    setBusy(`${action}-${account.account_id}`);
    setLifecycleError('');
    try {
      if (action === 'archive') {
        await archiveGoogleAccount(account.account_id, clearBindings);
      } else {
        const migrate = [...new Set(migrateKinds)];
        const copy = Boolean(targetId) && copySettings;
        const operation = `account-replace-${account.account_id}-${targetId}-${migrate.join(',')}-${archiveSource}-${copy}`;
        await replaceGoogleAccount(account.account_id, {
          target_account_id: targetId || null, migrate_kinds: migrate, archive_source: archiveSource,
          copy_account_settings: { drive_account_id: copy, allow_allocation: copy, workflows: copy },
        }, keyFor(operation));
        finishKey(operation);
      }
      setLifecycle(null);
      setStatus(action === 'archive' ? '账号已归档。' : '账号绑定已迁移。');
      await refresh();
    } catch (cause) {
      setLifecycleError(apiMessage(cause));
    } finally {
      setBusy(null);
    }
  }

  async function createReplacement() {
    const aliasErr = validateAccountAlias(newAlias);
    if (aliasErr) {
      setLifecycleError(aliasErr);
      return;
    }
    const operation = `replacement-create-${newAlias.trim()}`;
    setBusy(operation);
    setLifecycleError('');
    try {
      const account = await accountApi.createGpuAccount({ alias: newAlias.trim(), enabled: true, allow_allocation: true }, keyFor(operation));
      finishKey(operation);
      setTargetId(account.account_id);
      setNewAlias('');
      await refresh();
      setCliAuthAccount(account);
    } catch (cause) {
      setLifecycleError(apiMessage(cause));
    } finally {
      setBusy(null);
    }
  }

  async function unarchive(account: GpuAccount) {
    setBusy(`unarchive-${account.account_id}`);
    setError('');
    try {
      await unarchiveGoogleAccount(account.account_id);
      await refresh();
      setStatus('账号已取消归档。请重新授权并启用。');
    } catch (cause) {
      setError(apiMessage(cause));
    } finally {
      setBusy(null);
    }
  }

  async function createAccount(event: FormEvent) {
    event.preventDefault();
    const nextAlias = alias.trim();
    if (!nextAlias || busy) return;
    const aliasErr = validateAccountAlias(nextAlias);
    if (aliasErr) {
      setError(aliasErr);
      return;
    }
    const operation = 'account-create';
    setBusy(operation); setError(''); setStatus('正在创建账号目录…');
    try {
      const created = await accountApi.createGpuAccount({ alias: nextAlias }, keyFor(operation));
      replaceAccounts([...accounts, created]);
      setAlias(''); finishKey(operation); setStatus(`已创建「${created.alias || nextAlias}」，推荐点击「Colab CLI 授权（推荐）」连接算力，并为至少一个账号授权 Drive。`);
    } catch (cause) {
      setError(apiMessage(cause)); setStatus('创建未确认；再次重试会复用同一幂等键。');
    } finally { setBusy(null); }
  }

  async function updateAccount(account: GpuAccount, patch: Record<string, unknown>, operation: string, success: string) {
    if (busy) return;
    setBusy(operation); setError(''); setStatus('正在保存账号设置…');
    try {
      const updated = await accountApi.updateGpuAccount(account.account_id, patch, keyFor(operation));
      replaceAccounts(accounts.map((item) => item.account_id === account.account_id ? updated : item));
      finishKey(operation); setStatus(success);
    } catch (cause) {
      setError(apiMessage(cause)); setStatus('保存未确认；再次重试会复用同一幂等键。');
    } finally { setBusy(null); }
  }

  const refreshAccountSnapshot = useCallback(async (accountId: string): Promise<GpuAccount | null> => {
    const latest = await accountApi.getGpuAccounts();
    replaceAccounts(latest);
    return latest.find((item) => item.account_id === accountId) || null;
  }, [accountApi, replaceAccounts]);

  function authorize(account: GpuAccount, purpose: GoogleWebOAuthPurpose) {
    if (busy) return;
    setOpenMenuId(null);
    setConfiguringAccountId(null);
    setError('');
    setWebOAuthTarget({ account, purpose });
  }

  function openDisconnectPurpose(account: GpuAccount, purpose: 'colab_rest') {
    setPurposeRevokeRemote(false);
    setConfirmProjectScopeRevoke(false);
    setDisconnectingPurpose({ account, purpose });
  }

  async function submitDisconnectPurpose() {
    if (!disconnectingPurpose || busy) return;
    const { account, purpose } = disconnectingPurpose;
    if (purposeRevokeRemote && !confirmProjectScopeRevoke) {
      setError('请先勾选确认项目级远端撤销风险后再继续。');
      return;
    }
    const operation = `account-disconnect-${purpose}-${account.account_id}-${purposeRevokeRemote ? 'revoke' : 'local'}`;
    setBusy(operation);
    setError('');
    setStatus('正在解绑官方 REST API 通道…');
    try {
      const res = await accountApi.disconnectGpuAccountPurpose(
        account.account_id,
        {
          purpose,
          revoke_remote: purposeRevokeRemote,
          ...(purposeRevokeRemote ? { confirm_project_scope_revoke: true } : {}),
        },
        keyFor(operation),
      );
      finishKey(operation);
      setDisconnectingPurpose(null);
      await refresh();
      setStatus(
        res.shared_project_notice
          || (purposeRevokeRemote
            ? `已解除并远端吊销「${account.alias || '该账号'}」的官方 REST API 授权。`
            : `已从本地清除「${account.alias || '该账号'}」的官方 REST API 凭据（同项目 Drive 授权不受影响）。`),
      );
    } catch (cause) {
      setError(apiMessage(cause));
      setStatus('解绑未确认；再次重试会复用同一幂等键。');
    } finally {
      setBusy(null);
    }
  }

  function driveDependentsOf(account: GpuAccount): string[] {
    if (Array.isArray(account.drive_dependents) && account.drive_dependents.length > 0) {
      return account.drive_dependents;
    }
    return accounts
      .filter((item) => item.account_id !== account.account_id && item.drive_account_id === account.account_id)
      .map((item) => item.alias || item.account_id.slice(0, 8));
  }

  function hasOwnAuthorization(account: GpuAccount): boolean {
    const colab = authStatus(account, 'colab');
    const colabRest = authStatus(account, 'colab_rest');
    const drive = authStatus(account, 'drive');
    const hasDelegatedDrive = Boolean(account.drive_account_id || account.authorization?.drive?.delegated_to);
    const hasOwnColab = colab === 'connected' || colab === 'needs_reauth';
    const hasOwnRest = colabRest === 'connected' || colabRest === 'needs_reauth';
    const hasOwnDrive = !hasDelegatedDrive && (drive === 'connected' || drive === 'needs_reauth');
    return hasOwnColab || hasOwnRest || hasOwnDrive;
  }

  function openDisconnect(account: GpuAccount) {
    setDisconnectRevokeRemote(colabChannel(account) !== 'colab_cli');
    setDisconnecting(account);
  }

  function openDelete(account: GpuAccount) {
    setDeleteRevokeRemote(colabChannel(account) !== 'colab_cli');
    setDeleting(account);
  }

  async function disconnect() {
    const account = disconnecting;
    if (!account || busy) return;
    const operation = `account-disconnect-${account.account_id}-${disconnectRevokeRemote ? 'revoke' : 'local'}`;
    setBusy(operation); setError(''); setStatus('正在请求解除授权…');
    try {
      await accountApi.disconnectGpuAccount(
        account.account_id,
        keyFor(operation),
        activeCount(account) > 0,
        disconnectRevokeRemote,
      );
      finishKey(operation); setDisconnecting(null);
      await refresh();
      setStatus(
        disconnectRevokeRemote
          ? `已解除并吊销「${account.alias || '该账号'}」的 Google 授权；如需移除卡片可点击删除。`
          : `已仅从本站移除「${account.alias || '该账号'}」的本地授权凭据（未吊销 Google 远端令牌）。`,
      );
    } catch (cause) {
      setError(apiMessage(cause)); setStatus('解除授权未确认；再次重试会复用同一幂等键。');
    } finally { setBusy(null); }
  }

  async function removeAccount() {
    const account = deleting;
    if (!account || busy) return;
    const operation = `account-delete-${account.account_id}-${deleteRevokeRemote ? 'revoke' : 'local'}`;
    setBusy(operation); setError(''); setStatus('正在删除账号…');
    try {
      const result = await accountApi.deleteGpuAccount(
        account.account_id,
        keyFor(operation),
        deleteRevokeRemote,
      );
      replaceAccounts(accounts.filter((item) => item.account_id !== account.account_id));
      finishKey(operation); setDeleting(null);
      const cleared = result?.cleared_defaults?.length
        ? `（已自动清空 ${result.cleared_defaults.join('、')} 的默认账号）`
        : '';
      const revokeNote = hasOwnAuthorization(account) && !deleteRevokeRemote ? '（仅本地移除，未吊销 Google 远端令牌）' : '';
      setStatus(`已删除账号「${account.alias || '未命名账号'}」${cleared}${revokeNote}，历史任务与账单不受影响。`);
    } catch (cause) {
      setError(apiMessage(cause)); setStatus('删除未确认；再次重试会复用同一幂等键。');
    } finally { setBusy(null); }
  }

  return (
    <section className={styles.directory} aria-label="Google 账号目录">
      {hideTitle ? (
        <div className={styles.toolbar}>
          <p className={styles.muted}>Colab 算力推荐使用 <strong>Colab CLI 授权</strong>（免开 GCP Colaboratory API，支持自用与异地交付授权码）；Google Drive 需通过下方自建 Web OAuth 应用授权，多算力号可复用同一个 Drive 账号。</p>
          <div style={{ display: 'inline-flex', alignItems: 'center', gap: 8, flex: 'none' }}>
            {onOpenAccountMigration && (
              <button
                type="button"
                className="button secondary small"
                onClick={() => onOpenAccountMigration()}
              >
                <ArrowLeftRight size={14} aria-hidden />
                跨账号数据搬家
              </button>
            )}
            <button type="button" className={styles.iconButton} onClick={() => void refresh()} disabled={Boolean(busy)} aria-label="刷新账号" title="刷新账号"><RefreshCw size={16} aria-hidden /></button>
          </div>
        </div>
      ) : (
        <>
          <header className={styles.sectionHeader}>
            <div><p className={styles.eyebrow}>设置 · 单一账号入口</p><h2>账号目录</h2></div>
            <div style={{ display: 'inline-flex', alignItems: 'center', gap: 8 }}>
              {onOpenAccountMigration && (
                <button
                  type="button"
                  className="button secondary small"
                  onClick={() => onOpenAccountMigration()}
                >
                  <ArrowLeftRight size={14} aria-hidden />
                  跨账号数据搬家
                </button>
              )}
              <button type="button" className={styles.iconButton} onClick={() => void refresh()} disabled={Boolean(busy)} aria-label="刷新账号"><RefreshCw size={16} aria-hidden /></button>
            </div>
          </header>
          <p className={styles.muted}>Colab 算力推荐使用 <strong>Colab CLI 授权</strong>（免开 GCP Colaboratory API，支持自用与异地交付授权码）；Google Drive 需通过下方自建 Web OAuth 应用授权，多算力号可复用同一个 Drive 账号。</p>
        </>
      )}
      {status && <p className={styles.status} role="status">{status}</p>}
      {error && <p className={styles.error} role="alert">{error}</p>}

      <form className={styles.createRow} onSubmit={createAccount}>
        <label className={styles.srOnly} htmlFor="new-gpu-account-alias">新账号别名</label>
        <input id="new-gpu-account-alias" value={alias} onChange={(event) => setAlias(event.target.value)} placeholder="例如：主账号 或 Colab算力号" maxLength={80} />
        <button type="submit" className={styles.button} disabled={!alias.trim() || Boolean(busy)}>新增账号</button>
      </form>

      {!accounts.length ? (
        <div className={styles.empty}><strong>还没有账号目录</strong><span>先新增别名，再用「Colab CLI 授权（推荐）」连接算力，并为 Drive 账号授权。</span></div>
      ) : <div className={styles.accountGrid}>
        {accounts.filter(account => !account.archived).map((account) => {
          const balance = balances.find(row => row.account_id === account.account_id);
          const active = activeCount(account);
          const colab = authStatus(account, 'colab');
          const colabRest = authStatus(account, 'colab_rest');
          const restQuota = accountRestQuota(account);
          const restCooldownText = formatCooldownRemaining(restQuota?.active_cooldown_until);
          const drive = authStatus(account, 'drive');
          const channel = colabChannel(account);
          const channelText = channelLabel(channel);
          const hasCliBase = colab === 'connected' && channel === 'colab_cli';
          const isLegacyWebOAuthPrimary = colab === 'connected' && channel === 'web_oauth';
          const delegatedAlias = account.drive_account_alias || account.authorization?.drive?.delegated_alias;
          const dependents = driveDependentsOf(account);
          const isDriveOnly = colab !== 'connected' && drive === 'connected' && !delegatedAlias;
          const isUnconnected = colab !== 'connected' && drive !== 'connected' && !delegatedAlias;
          const isDisabled = account.enabled === false;
          const isBusy = busy?.includes(account.account_id) || false;
          const menuOpen = openMenuId === account.account_id;
          const canCheck = colab === 'connected' || (drive === 'connected' && !delegatedAlias);
          const hasOtherDrive = driveCandidates.some((item) => item.account_id !== account.account_id);

          const statusText = isDisabled
            ? '已停用'
            : isDriveOnly && account.status === 'connected'
              ? '仅 Drive'
              : statusLabel(account.status);
          const statusTone = isDisabled
            ? ''
            : account.status === 'error' || account.status === 'needs_reauth'
              ? styles.bad
              : isDriveOnly && account.status === 'connected'
                ? styles.driveOnly
                : account.status === 'connected'
                  ? styles.connectedSoft
                  : '';

          const allocationPreview = colab === 'connected'
            ? (() => {
              const { keys, detected } = buildAccountAllocationOptions(account, orderedGpus);
              const disallowed = normalizeDisallowedAllocations(account.disallowed_allocations);
              const disallowedSet = new Set(disallowed);
              const allowedCount = keys.filter((k) => !disallowedSet.has(k)).length;
              return { keys, detected, disallowedSet, allowedCount, hasDisallowed: disallowed.length > 0 };
            })()
            : null;

          return (
            <article
              className={`${styles.accountCard} ${menuOpen ? styles.accountCardMenuOpen : ''}`}
              key={account.account_id}
            >
              <div className={styles.cardTop}>
                <div className={styles.minWidth}>
                  {editingId === account.account_id ? (
                    <div className={styles.inlineEdit}>
                      <input
                        value={editAlias}
                        onChange={(event) => setEditAlias(event.target.value)}
                        autoFocus
                        aria-label="账号别名"
                      />
                      <button
                        type="button"
                        className={styles.button}
                        disabled={!editAlias.trim() || Boolean(busy)}
                        onClick={() => {
                          const aliasErr = validateAccountAlias(editAlias);
                          if (aliasErr) {
                            setError(aliasErr);
                            return;
                          }
                          void updateAccount(account, { alias: editAlias.trim() }, `account-rename-${account.account_id}`, '账号别名已更新。');
                          setEditingId(null);
                        }}
                      >
                        保存
                      </button>
                      <button type="button" className={styles.buttonSecondary} onClick={() => setEditingId(null)}>取消</button>
                    </div>
                  ) : (
                    <>
                      <h3>{account.alias || '未命名账号'}</h3>
                      {colab === 'connected' ? (
                        <div className={styles.accountMetricLine}>
                          <strong className={styles.accountBalanceValue}>{cuNumber(balance?.balance)} CU</strong>
                          <span>今日 {cuNumber(balance?.today_actual_cu)} CU</span>
                          {balance?.below_floor && <span className={styles.warningInline}>已触及底线</span>}
                          {balance?.error && <span className={styles.muted}>最近查询失败</span>}
                          {balance?.balance != null && !balance.below_floor && !balance.error && (
                            <span className={styles.muted}>底线正常</span>
                          )}
                        </div>
                      ) : isDriveOnly ? (
                        <p className={styles.accountSubtext}>Google Drive 已连接（模型库、缓存与原生输出盘）</p>
                      ) : (
                        <p className={styles.accountSubtext}>
                          {balance?.balance_stale
                            ? `最后余额 ${cuNumber(balance.balance)} CU · 已暂停更新`
                            : '尚未连接 Colab 算力'}
                        </p>
                      )}
                    </>
                  )}
                </div>

                <div className={styles.cardTopRight}>
                  <span className={`${styles.badge} ${statusTone}`}>
                    {account.status === 'connected' && !isDisabled && (
                      <span className={styles.statusDot} aria-hidden />
                    )}
                    {statusText}
                  </span>

                  <div className={styles.accountMenuWrap} data-account-menu>
                    <button
                      type="button"
                      className={styles.menuTrigger}
                      aria-label={`更多操作：${account.alias || '未命名账号'}`}
                      aria-haspopup="menu"
                      aria-expanded={menuOpen}
                      disabled={Boolean(busy)}
                      onClick={() => setOpenMenuId((prev) => (prev === account.account_id ? null : account.account_id))}
                    >
                      <MoreHorizontal size={16} strokeWidth={1.9} aria-hidden />
                    </button>

                    {menuOpen && (
                      <div className={styles.accountMenu} role="menu">
                        <button
                          type="button"
                          role="menuitem"
                          className={styles.menuItem}
                          onClick={() => {
                            setOpenMenuId(null);
                            setConfiguringAccountId(account.account_id);
                          }}
                        >
                          <SlidersHorizontal size={14} strokeWidth={1.8} aria-hidden />
                          <span>配置策略与存储</span>
                        </button>
                        {canCheck && (
                          <button
                            type="button"
                            role="menuitem"
                            className={styles.menuItem}
                            onClick={() => {
                              setOpenMenuId(null);
                              void probeAccount(account, colab === 'connected' ? 'colab' : 'drive');
                            }}
                          >
                            <Activity size={14} strokeWidth={1.8} aria-hidden />
                            <span>检测连接</span>
                          </button>
                        )}
                        <button
                          type="button"
                          role="menuitem"
                          className={styles.menuItem}
                          onClick={() => {
                            setOpenMenuId(null);
                            setCliAuthAccount(account);
                          }}
                        >
                          <KeyRound size={14} strokeWidth={1.8} aria-hidden />
                          <span>{colab === 'connected' && channel === 'colab_cli' ? '重新 CLI 授权' : 'Colab CLI 授权'}</span>
                        </button>
                        {hasCliBase && (
                          <button
                            type="button"
                            role="menuitem"
                            className={styles.menuItem}
                            onClick={() => {
                              setOpenMenuId(null);
                              authorize(account, 'colab_rest');
                            }}
                          >
                            <Zap size={14} strokeWidth={1.8} aria-hidden />
                            <span>{colabRest === 'connected' ? '重新授权官方 REST API' : '绑定官方 REST API'}</span>
                          </button>
                        )}
                        {colabRest === 'connected' && (
                          <button
                            type="button"
                            role="menuitem"
                            className={styles.menuItem}
                            onClick={() => {
                              setOpenMenuId(null);
                              void probeAccount(account, 'colab_rest');
                            }}
                          >
                            <Activity size={14} strokeWidth={1.8} aria-hidden />
                            <span>检测官方 REST API</span>
                          </button>
                        )}
                        {(colabRest === 'connected' || colabRest === 'needs_reauth') && (
                          <button
                            type="button"
                            role="menuitem"
                            className={styles.menuItem}
                            onClick={() => {
                              setOpenMenuId(null);
                              openDisconnectPurpose(account, 'colab_rest');
                            }}
                          >
                            <Unlink size={14} strokeWidth={1.8} aria-hidden />
                            <span>解绑官方 REST API</span>
                          </button>
                        )}
                        <button
                          type="button"
                          role="menuitem"
                          className={styles.menuItem}
                          onClick={() => {
                            setOpenMenuId(null);
                            void authorize(account, 'drive');
                          }}
                        >
                          <HardDrive size={14} strokeWidth={1.8} aria-hidden />
                          <span>{drive === 'connected' && !delegatedAlias ? '重新授权 Drive' : '授权独立 Drive'}</span>
                        </button>
                        <button
                          type="button"
                          role="menuitem"
                          className={styles.menuItem}
                          onClick={() => {
                            setOpenMenuId(null);
                            setEditingId(account.account_id);
                            setEditAlias(account.alias || '');
                          }}
                        >
                          <Pencil size={14} strokeWidth={1.8} aria-hidden />
                          <span>改名</span>
                        </button>
                        <div className={styles.menuDivider} role="separator" />
                        <button
                          type="button"
                          role="menuitem"
                          className={styles.menuItem}
                          onClick={() => {
                            setOpenMenuId(null);
                            void openLifecycle(account, 'archive');
                          }}
                        >
                          <Archive size={14} strokeWidth={1.8} aria-hidden />
                          <span>归档账号</span>
                        </button>
                        {hasOwnAuthorization(account) && (
                          <button
                            type="button"
                            role="menuitem"
                            className={styles.menuItem}
                            onClick={() => {
                              setOpenMenuId(null);
                              openDisconnect(account);
                            }}
                          >
                            <Unlink size={14} strokeWidth={1.8} aria-hidden />
                            <span>解除授权</span>
                          </button>
                        )}
                        <button
                          type="button"
                          role="menuitem"
                          className={`${styles.menuItem} ${styles.menuItemDanger}`}
                          onClick={() => {
                            setOpenMenuId(null);
                            openDelete(account);
                          }}
                        >
                          <Trash2 size={14} strokeWidth={1.8} aria-hidden />
                          <span>删除账号</span>
                        </button>
                      </div>
                    )}
                  </div>
                </div>
              </div>

              {account.last_error && <p className={styles.warning}>{account.last_error}</p>}

              {isLegacyWebOAuthPrimary && (
                <div className={styles.standbyAlert} role="alert">
                  <strong>该账号主槽位为旧版实验性 Web OAuth，请先完成 Colab CLI 授权作为底座，再在「官方 REST API」栏独立绑定。</strong>
                  <div className={styles.cardActions}>
                    <button type="button" className={styles.buttonSecondary} disabled={Boolean(busy)} onClick={() => setCliAuthAccount(account)}>
                      升级为 Colab CLI 底座
                    </button>
                  </div>
                </div>
              )}

              {(['colab', 'colab_rest', 'drive'] as const).map(purpose => {
                const auth = account.authorization?.[purpose];
                const reason = auth?.auth_subreason;
                if (!reason) return null;
                const revoked = reason === 'token_expired_or_revoked';
                const configuration = reason === 'oauth_client_misconfigured';
                const purposeName = purpose === 'colab' ? 'Colab CLI' : purpose === 'colab_rest' ? '官方 REST API' : 'Google Drive';
                return <div key={purpose} className={revoked ? styles.quarantineAlert : styles.standbyAlert} role="alert">
                  <strong>{purposeName} · {auth.message}{auth.auth_error_code ? `（${auth.auth_error_code}）` : ''}{purpose === 'colab' ? ' · 已暂停采样与调度' : ''}</strong>
                  {purpose === 'drive' && 'delegated_reauth_required' in auth && auth.delegated_reauth_required && colab === 'connected' &&
                    <span>共享 Drive 账号需要处理，本账号 Colab 算力可用。</span>}
                  <div className={styles.cardActions}>
                    {configuration
                      ? <a className={styles.buttonSecondary} href="#/settings" onClick={event => {
                        event.preventDefault();
                        const details = document.querySelector<HTMLDetailsElement>('#google-oauth-config');
                        if (details) { details.open = true; details.scrollIntoView({ block: 'start' }); }
                      }}>检查 OAuth 配置</a>
                      : <button type="button" className={styles.buttonSecondary} disabled={Boolean(busy)} onClick={() => {
                        if (purpose === 'colab') setCliAuthAccount(account);
                        else authorize(account, purpose);
                      }}>{purpose === 'colab' ? '重新 CLI 授权 / 导入' : '重新授权'}</button>}
                    {revoked && purpose !== 'colab_rest' && <button type="button" className={styles.buttonSecondary} disabled={Boolean(busy)} onClick={() => void openLifecycle(account, 'replace')}>一键换号迁移</button>}
                    <button type="button" className={styles.buttonSecondary} disabled={Boolean(busy)} onClick={() => void probeAccount(account, purpose)}>检测连接</button>
                  </div>
                </div>;
              })}

              {colab === 'connected' && allocationPreview ? (
                <div className={styles.allocationPreview} aria-label="可分配算力摘要">
                  <div className={styles.allocationPreviewHead}>
                    <span className={styles.allocationScopeTitle}>
                      可分配算力
                      <span className={styles.allocationScopeMeta}>
                        {isDisabled
                          ? '已停用'
                          : account.allow_allocation !== true
                            ? '已关闭分配'
                            : allocationPreview.hasDisallowed
                              ? `已允许 ${allocationPreview.allowedCount}/${allocationPreview.keys.length}`
                              : '全部允许'}
                      </span>
                    </span>
                    <button
                      type="button"
                      className={styles.cardConfigBtn}
                      disabled={Boolean(busy)}
                      onClick={() => setConfiguringAccountId(account.account_id)}
                    >
                      <SlidersHorizontal size={13} strokeWidth={1.8} aria-hidden />
                      <span>配置</span>
                    </button>
                  </div>

                  {isDisabled ? (
                    <p className={styles.allocationPreviewNote}>账号已停用，不会参与任何新任务。</p>
                  ) : account.allow_allocation !== true ? (
                    <p className={styles.allocationPreviewNote}>已关闭算力分配，不会参与任何新任务（自动与手动均不可选）。</p>
                  ) : (
                    <>
                      <div className={styles.gpuTagList}>
                        {allocationPreview.keys.map((keyName) => {
                          const allowed = !allocationPreview.disallowedSet.has(keyName);
                          return (
                            <span
                              key={keyName}
                              className={allowed ? styles.gpuTag : styles.gpuTagOff}
                              title={allowed ? `允许自动分配 ${keyName}` : `已禁止自动分配 ${keyName}`}
                            >
                              {keyName}
                            </span>
                          );
                        })}
                      </div>
                      {!allocationPreview.detected && (
                        <p className={styles.allocationScopeHint}>暂按全局卡型展示，可在「··· → 检测连接」中同步可用 GPU</p>
                      )}
                    </>
                  )}
                </div>
              ) : isUnconnected ? (
                <div className={styles.setupActions}>
                  <button
                    type="button"
                    className={styles.button}
                    disabled={Boolean(busy)}
                    onClick={() => setCliAuthAccount(account)}
                  >
                    Colab CLI 授权
                  </button>
                  <button
                    type="button"
                    className={styles.buttonSecondary}
                    disabled={Boolean(busy)}
                    onClick={() => {
                      if (hasOtherDrive) setConfiguringAccountId(account.account_id);
                      else void authorize(account, 'drive');
                    }}
                  >
                    {hasOtherDrive ? '配置 Drive' : '授权独立 Drive'}
                  </button>
                </div>
              ) : (
                <div className={styles.storageSummaryRow}>
                  <span className={styles.muted}>
                    {isDriveOnly
                      ? dependents.length > 0
                        ? `已被 ${dependents.length} 个账号复用（${dependents.join('、')}）`
                        : '可供其他算力账号复用此网盘'
                      : delegatedAlias
                        ? `已复用「${delegatedAlias}」网盘，未连接 Colab 算力`
                        : '仅用于存储或待连接算力'}
                  </span>
                  <button
                    type="button"
                    className={styles.cardConfigBtn}
                    disabled={Boolean(busy)}
                    onClick={() => setConfiguringAccountId(account.account_id)}
                  >
                    <SlidersHorizontal size={13} strokeWidth={1.8} aria-hidden />
                    <span>配置</span>
                  </button>
                </div>
              )}

              {(hasCliBase || colabRest !== 'not_connected') && (
                <div className={styles.restChannelStrip} aria-label="官方 REST API 通道状态">
                  <div className={styles.restChannelHead}>
                    <span className={styles.allocationScopeTitle}>
                      <Zap size={13} strokeWidth={1.8} aria-hidden />
                      <span>官方 REST API</span>
                      <span className={styles.allocationScopeMeta}>
                        {colabRest === 'connected'
                          ? '已连接 · 额外抢卡通道'
                          : colabRest === 'needs_reauth'
                            ? '需重新授权'
                            : colabRest === 'client_misconfigured'
                              ? 'OAuth 配置异常'
                              : '未绑定'}
                      </span>
                    </span>
                    <div className={styles.restChannelActions}>
                      {colabRest === 'connected' ? (
                        <>
                          <button
                            type="button"
                            className={styles.cardConfigBtn}
                            disabled={Boolean(busy)}
                            onClick={() => void probeAccount(account, 'colab_rest')}
                          >
                            检测
                          </button>
                          <button
                            type="button"
                            className={styles.cardConfigBtn}
                            disabled={Boolean(busy)}
                            onClick={() => openDisconnectPurpose(account, 'colab_rest')}
                          >
                            解绑
                          </button>
                        </>
                      ) : hasCliBase ? (
                        <button
                          type="button"
                          className={styles.cardConfigBtn}
                          disabled={Boolean(busy)}
                          onClick={() => authorize(account, 'colab_rest')}
                        >
                          {colabRest === 'not_connected' ? '绑定 REST API' : '重新授权'}
                        </button>
                      ) : null}
                    </div>
                  </div>
                  {colabRest === 'connected' && restQuota ? (
                    <div className={styles.restQuotaLine}>
                      <span>4h 成功 {restQuota.window_4h_succeeded} · 尝试 {restQuota.window_4h_attempts}（参考 {restQuota.window_4h_limit}）</span>
                      <span>24h 成功 {restQuota.window_24h_succeeded} · 尝试 {restQuota.window_24h_attempts}（参考 {restQuota.window_24h_limit}）</span>
                      {restCooldownText && (
                        <span className={styles.warningInline}>
                          429 {restQuota.active_cooldown_scope === 'project' ? '项目' : '账号'}冷却中（约 {restCooldownText}）
                        </span>
                      )}
                    </div>
                  ) : colabRest === 'not_connected' ? (
                    <p className={styles.allocationPreviewNote}>可选独立官方抢卡通道（需在自建 GCP Web OAuth 启用 Colaboratory API，同号绑定）。</p>
                  ) : null}
                </div>
              )}

              <div className={styles.cardFooterMeta}>
                <div className={styles.cardMetaItems}>
                  {colab === 'connected' && channelText && <span>{channelText}</span>}
                  {colabRest === 'connected' && <span>官方 REST API</span>}
                  {colab === 'connected' && (
                    <span>
                      {delegatedAlias
                        ? `Drive 复用「${delegatedAlias}」`
                        : drive === 'connected'
                          ? dependents.length > 0
                            ? `独立 Drive · 供 ${dependents.length} 个账号复用`
                            : '独立 Drive'
                          : '未配置 Drive'}
                    </span>
                  )}
                  {account.email_masked && <span>{account.email_masked}</span>}
                  {active > 0 && <span className={styles.warningInline}>活动资源 {active}</span>}
                </div>
                <span className={styles.cardCheckTime} title={checkedAt(account)}>
                  {isBusy ? '处理中…' : shortCheckedAt(account)}
                </span>
              </div>
            </article>
          );
        })}
      </div>}

      {accounts.some(account => account.archived) && (
        <details className={`foldable ${styles.archivedFold}`}>
          <summary>
            <span className={styles.archivedSummaryTitle}>
              <Archive size={15} strokeWidth={1.7} aria-hidden />
              <span>已归档账号</span>
              <span className="pill">{accounts.filter(account => account.archived).length}</span>
            </span>
          </summary>
          <div className={`foldContent ${styles.archivedList}`}>
            {accounts.filter(account => account.archived).map(account => (
              <div key={account.account_id} className={styles.archivedRow}>
                <div className={styles.archivedMeta}>
                  <div className={styles.archivedHead}>
                    <strong className={styles.archivedAlias}>{account.alias}</strong>
                    <span className={styles.archivedTag}>已归档</span>
                  </div>
                  {account.archived_at && (
                    <span
                      className={styles.archivedTime}
                      title={new Date(account.archived_at).toLocaleString()}
                    >
                      归档于 {formatDateTime(account.archived_at)}
                    </span>
                  )}
                </div>
                <button
                  type="button"
                  className={`${styles.buttonSecondary} ${styles.archivedRestoreBtn}`}
                  disabled={Boolean(busy)}
                  onClick={() => void unarchive(account)}
                >
                  <ArchiveRestore size={14} strokeWidth={1.7} aria-hidden />
                  取消归档
                </button>
              </div>
            ))}
          </div>
        </details>
      )}

      {lifecycle && !cliAuthAccount && (
        <div className={styles.sheetBackdrop} role="presentation" onClick={() => !busy && setLifecycle(null)}>
          <section className={styles.sheet} role="dialog" aria-modal="true" aria-labelledby="account-lifecycle-title" onClick={event => event.stopPropagation()}>
            <h3 id="account-lifecycle-title">{lifecycle.action === 'archive' ? '归档' : '迁移'}「{lifecycle.account.alias}」</h3>
            {lifecycleError && <p className="status error" role="alert">{lifecycleError}</p>}
            {!bindings && !lifecycleError && <p role="status">正在读取账号绑定…</p>}
            {bindings && <>
              {(bindings.active_instances > 0 || bindings.active_leases > 0) && <p className={styles.warning}>
                {bindings.active_instances} 台活动实例、{bindings.active_leases} 条活动租约。
                {bindings.quarantined_auth_lost_instances > 0 ? '请在实例中心重新授权清理或核销后归档。' : '请先确认释放后归档。'}
              </p>}
              {bindings.bindings.length === 0 && <p className={styles.muted}>无默认账号绑定。</p>}
              {bindings.bindings.map(item => <div key={item.record_id}>
                {lifecycle.action === 'replace' && !item.block_reason && (item.supports_auto_pool || targetId) ? (
                  <label className={styles.toggleRow}>
                    <input type="checkbox" checked={migrateKinds.includes(item.kind)} onChange={event =>
                      setMigrateKinds(values => event.target.checked
                        ? [...new Set([...values, item.kind])]
                        : values.filter(value => value !== item.kind))
                    } />{item.label}
                  </label>
                ) : <p className={item.blocking ? styles.warning : styles.muted}>{item.label}{item.block_reason ? ` · ${item.block_reason}` : ''}</p>}
              </div>)}
              {lifecycle.action === 'replace' ? <>
                <label className="field">目标账号
                  <select value={targetId} onChange={event => {
                    setTargetId(event.target.value);
                    if (!event.target.value) setMigrateKinds(values => values.filter(kind => bindings.bindings.some(item => item.kind === kind && item.supports_auto_pool)));
                  }}>
                    <option value="">跟随自动账号池</option>
                    {accounts.filter(account => account.account_id !== lifecycle.account.account_id && !account.archived && account.enabled !== false)
                      .map(account => <option key={account.account_id} value={account.account_id}
                        disabled={account.account_id !== targetId && authStatus(account, 'colab') !== 'connected' && (Boolean(account.drive_account_id) || authStatus(account, 'drive') !== 'connected')}>
                        {account.alias} · {authStatus(account, 'colab') === 'connected' ? 'Colab 已连接' : 'Colab 未就绪'}
                      </option>)}
                  </select>
                </label>
                <div className={styles.inlineEdit}>
                  <input aria-label="新账号别名" placeholder="新账号别名" value={newAlias} onChange={event => setNewAlias(event.target.value)} />
                  <button type="button" className={styles.buttonSecondary} disabled={!newAlias.trim() || Boolean(busy)} onClick={() => void createReplacement()}>新建并授权 / 导入</button>
                </div>
                {targetId && <label className={styles.toggleRow}><input type="checkbox" checked={copySettings} onChange={event => setCopySettings(event.target.checked)} />继承共享 Drive、分配开关、项目和工作流</label>}
                <label className={styles.toggleRow}><input type="checkbox" checked={archiveSource} onChange={event => setArchiveSource(event.target.checked)} />迁移后归档旧账号</label>
              </> : <>
                <p className={styles.muted}>归档会清除本地授权，保留任务、实例和用量历史。</p>
                {bindings.bindings.some(item => item.supports_auto_pool) && <label className={styles.toggleRow}>
                  <input type="checkbox" checked={clearBindings} onChange={event => setClearBindings(event.target.checked)} />将绑定切回自动账号池
                </label>}
              </>}
            </>}
            <div className={styles.cardActions}>
              <button type="button" className={styles.buttonSecondary} disabled={Boolean(busy)} onClick={() => setLifecycle(null)}>取消</button>
              <button type="button" className={styles.button} disabled={!bindings || Boolean(busy)
                || ((lifecycle.action === 'archive' || archiveSource) && Boolean(bindings.active_instances || bindings.active_leases
                  || bindings.bindings.some(item => item.block_reason || (item.kind === 'drive_dependents' && (lifecycle.action === 'archive' || !migrateKinds.includes(item.kind))))))
                || (lifecycle.action === 'replace' && !migrateKinds.length && !archiveSource)}
                onClick={() => void submitLifecycle()}>{lifecycle.action === 'archive' ? '确认归档' : '确认迁移'}</button>
            </div>
          </section>
        </div>
      )}

      {configuringAccount && (() => {
        const account = configuringAccount;
        const colab = authStatus(account, 'colab');
        const drive = authStatus(account, 'drive');
        const channelText = channelLabel(colabChannel(account));
        const delegatedAlias = account.drive_account_alias || account.authorization?.drive?.delegated_alias;
        const balance = balances.find((row) => row.account_id === account.account_id);
        const { keys, detected } = buildAccountAllocationOptions(account, orderedGpus);
        const disallowed = normalizeDisallowedAllocations(account.disallowed_allocations);
        const disallowedSet = new Set(disallowed);
        const allowedCount = keys.filter((k) => !disallowedSet.has(k)).length;
        const hasDisallowed = disallowed.length > 0;
        const isBusy = busy?.includes(account.account_id) || false;

        const toggleKey = (keyName: string) => {
          const currentlyAllowed = !disallowedSet.has(keyName);
          if (currentlyAllowed && allowedCount <= 1) {
            setError('至少保留一项可分配算力；如需全部禁止，请关闭「允许分配」。');
            return;
          }
          const nextDisallowed = currentlyAllowed
            ? [...disallowed, keyName]
            : disallowed.filter((item) => item !== keyName);
          void updateAccount(
            account,
            { disallowed_allocations: nextDisallowed },
            `account-alloc-scope-${account.account_id}-${nextDisallowed.join(',') || 'all'}`,
            currentlyAllowed ? `已禁止该账号新分配 ${keyName}。` : `已恢复该账号分配 ${keyName}。`,
          );
        };

        return (
          <div className={styles.sheetBackdrop} role="presentation" onClick={() => !busy && setConfiguringAccountId(null)}>
            <section
              className={`${styles.sheet} ${styles.configSheet}`}
              role="dialog"
              aria-modal="true"
              aria-labelledby="account-config-title"
              onClick={(event) => event.stopPropagation()}
            >
              <div className={styles.configSheetHeader}>
                <div className={styles.minWidth}>
                  <h3 id="account-config-title">配置「{account.alias || '未命名账号'}」</h3>
                  <p className={styles.muted}>
                    {colab === 'connected'
                      ? `${channelText || 'Colab'} 已连接 · 余额 ${cuNumber(balance?.balance)} CU`
                      : drive === 'connected'
                        ? '仅 Google Drive 已连接'
                        : '尚未连接算力'}
                  </p>
                </div>
                <button
                  type="button"
                  className={styles.iconButton}
                  aria-label="关闭配置弹窗"
                  disabled={Boolean(busy)}
                  onClick={() => setConfiguringAccountId(null)}
                >
                  <X size={16} aria-hidden />
                </button>
              </div>

              {error && <p className={styles.error} role="alert">{error}</p>}

              <div className={styles.configSection}>
                <span className={styles.configSectionLabel}>使用与分配</span>
                <div className={styles.togglePair}>
                  <label className={styles.toggleRow}>
                    <input
                      type="checkbox"
                      checked={account.enabled !== false}
                      disabled={Boolean(busy)}
                      onChange={(event) => void updateAccount(
                        account,
                        { enabled: event.target.checked },
                        `account-enabled-${account.account_id}`,
                        event.target.checked ? '账号已启用。' : '账号已停用，不会分配新任务。',
                      )}
                    />
                    <span>允许使用</span>
                  </label>
                  <label className={styles.toggleRow}>
                    <input
                      type="checkbox"
                      checked={account.allow_allocation === true}
                      disabled={Boolean(busy) || account.enabled === false}
                      onChange={(event) => void updateAccount(
                        account,
                        { allow_allocation: event.target.checked },
                        `account-allocation-${account.account_id}`,
                        event.target.checked ? '已允许新任务分配。' : '已禁止新任务分配。',
                      )}
                    />
                    <span>允许分配</span>
                  </label>
                </div>
              </div>

              {colab === 'connected' && account.enabled !== false && account.allow_allocation === true && (
                <div className={styles.configSection} aria-label="可分配算力规格">
                  <div className={styles.allocationScopeHead}>
                    <span className={styles.configSectionLabel}>
                      可分配算力
                      <span className={styles.allocationScopeMeta}>
                        {hasDisallowed ? `已允许 ${allowedCount}/${keys.length}` : '全部允许'}
                      </span>
                    </span>
                    {hasDisallowed && (
                      <button
                        type="button"
                        className={styles.allocationScopeReset}
                        disabled={Boolean(busy)}
                        onClick={() => void updateAccount(
                          account,
                          { disallowed_allocations: [] },
                          `account-alloc-scope-${account.account_id}-all`,
                          '已恢复该账号分配全部可用算力。',
                        )}
                      >
                        全部允许
                      </button>
                    )}
                  </div>
                  <div className={styles.allocationPills}>
                    {keys.map((keyName) => {
                      const allowed = !disallowedSet.has(keyName);
                      return (
                        <button
                          key={keyName}
                          type="button"
                          aria-pressed={allowed}
                          disabled={Boolean(busy)}
                          className={allowed ? styles.allocationPill : `${styles.allocationPill} ${styles.allocationPillOff}`}
                          title={allowed ? `点击禁止该账号新分配 ${keyName}` : `点击恢复该账号分配 ${keyName}`}
                          onClick={() => toggleKey(keyName)}
                        >
                          {allowed ? '✓' : '×'} {keyName}
                        </button>
                      );
                    })}
                  </div>
                  {!detected && (
                    <p className={styles.allocationScopeHint}>暂按全局卡型展示，点「检测连接」可同步该账号可用 GPU</p>
                  )}
                </div>
              )}

              <div className={styles.configSection}>
                <span className={styles.configSectionLabel}>Google Drive 存储来源</span>
                {(accounts.filter((item) => !item.archived).length > 1 || Boolean(account.drive_account_id)) && (
                  <select
                    aria-label="Drive 存储来源"
                    value={account.drive_account_id || ''}
                    disabled={Boolean(busy)}
                    onChange={(event) => {
                      const target = event.target.value || null;
                      void updateAccount(
                        account,
                        { drive_account_id: target },
                        `account-drive-source-${account.account_id}`,
                        target ? '已切换为复用指定账号的 Drive 存储。' : '已切换为使用本账号独立 Drive。',
                      );
                    }}
                  >
                    <option value="">本账号独立 Drive</option>
                    {accounts
                      .filter((item) => {
                        if (item.account_id === account.account_id) return false;
                        if (account.drive_account_id && item.account_id === account.drive_account_id) return true;
                        return !item.archived && !item.drive_account_id && authStatus(item, 'drive') === 'connected';
                      })
                      .map((item) => {
                        const itemDriveStatus = authStatus(item, 'drive');
                        const disconnectedNote = itemDriveStatus !== 'connected' ? `（${statusLabel(itemDriveStatus)}）` : '';
                        return (
                          <option key={item.account_id} value={item.account_id}>
                            复用：{item.alias || item.account_id.slice(0, 8)}{disconnectedNote}
                          </option>
                        );
                      })}
                  </select>
                )}
                <div className={styles.configDriveStatus}>
                  <p className={styles.muted}>
                    {delegatedAlias
                      ? `已复用「${delegatedAlias}」网盘（${statusLabel(drive)}），无需单独授权。`
                      : drive === 'connected'
                        ? '本账号独立 Drive 已连接，作为模型库、缓存与原生输出盘。'
                        : '当前未连接独立 Drive，可选择复用已有 Drive 账号，或为本账号单独授权。'}
                  </p>
                  {!delegatedAlias && (
                    <button
                      type="button"
                      className={styles.buttonSecondary}
                      disabled={Boolean(busy)}
                      onClick={() => void authorize(account, 'drive')}
                    >
                      {drive === 'connected' ? '重新授权 Drive' : '授权独立 Drive'}
                    </button>
                  )}
                </div>
              </div>

              <div className={styles.sheetActions}>
                {isBusy && <span className={styles.muted}>保存中…</span>}
                <button
                  type="button"
                  className={styles.button}
                  disabled={Boolean(busy)}
                  onClick={() => setConfiguringAccountId(null)}
                >
                  完成
                </button>
              </div>
            </section>
          </div>
        );
      })()}

      {cliAuthAccount && (
        <ColabCliAuthDialog
          account={accounts.find((item) => item.account_id === cliAuthAccount.account_id) || cliAuthAccount}
          driveCandidates={accounts.filter(
            (item) =>
              !item.archived &&
              item.account_id !== cliAuthAccount.account_id &&
              !item.drive_account_id &&
              authStatus(item, 'drive') === 'connected',
          )}
          cliAvailable={cliAuthAccount.authorization?.colab?.cli_available !== false}
          onStart={accountApi.startColabCliAuth}
          onComplete={accountApi.completeColabCliAuth}
          onImport={accountApi.importColabCliCredentials}
          onBindDrive={async (targetAccountId, driveAccountId) => {
            const target = accounts.find((item) => item.account_id === targetAccountId) || cliAuthAccount;
            await updateAccount(
              target,
              { drive_account_id: driveAccountId },
              `account-drive-source-${targetAccountId}`,
              '已绑定 Drive 存储来源。',
            );
          }}
          onCompleted={refresh}
          onClose={() => setCliAuthAccount(null)}
        />
      )}

      {webOAuthTarget && (
        <GoogleWebOAuthDialog
          account={accounts.find((item) => item.account_id === webOAuthTarget.account.account_id) || webOAuthTarget.account}
          purpose={webOAuthTarget.purpose}
          onStart={accountApi.startGpuAccountAuth}
          onComplete={accountApi.completeGpuAccountAuth}
          onCheckStatus={() => refreshAccountSnapshot(webOAuthTarget.account.account_id)}
          onCompleted={refresh}
          onClose={() => setWebOAuthTarget(null)}
        />
      )}

      {disconnectingPurpose && (
        <div className={styles.sheetBackdrop} role="presentation" onClick={() => !busy && setDisconnectingPurpose(null)}>
          <section className={styles.sheet} role="dialog" aria-modal="true" aria-labelledby="disconnect-purpose-title" onClick={(event) => event.stopPropagation()}>
            <h3 id="disconnect-purpose-title">确认解绑「{disconnectingPurpose.account.alias}」的官方 REST API 通道？</h3>
            <p className={styles.muted}>
              默认仅清除本站保存的官方 REST API 凭据，不影响同账号的 Colab CLI 算力底座与 Google Drive 存储授权。
            </p>
            <div className={styles.revokeChoice}>
              <label className={styles.toggleRow}>
                <input
                  type="checkbox"
                  checked={purposeRevokeRemote}
                  disabled={Boolean(busy)}
                  onChange={(event) => {
                    setPurposeRevokeRemote(event.target.checked);
                    if (!event.target.checked) setConfirmProjectScopeRevoke(false);
                  }}
                />
                <span>同时向 Google 远端吊销 OAuth 令牌（不推荐）</span>
              </label>
              <p className={styles.muted}>
                由于官方 REST API 与 Google Drive 共用同一个自建 GCP Web OAuth 应用，Google 的远端吊销属于<strong>项目级撤销</strong>：一旦勾选远端吊销，同一 Google 账号在该 GCP 项目下的 <strong>Drive 授权也会一并失效</strong>。
              </p>
              {purposeRevokeRemote && (
                <label className={styles.toggleRow}>
                  <input
                    type="checkbox"
                    checked={confirmProjectScopeRevoke}
                    disabled={Boolean(busy)}
                    onChange={(event) => setConfirmProjectScopeRevoke(event.target.checked)}
                  />
                  <span className={styles.warningInline}>我已知晓项目级远端撤销可能同时使同 GCP 项目下的 Drive 授权失效，确认继续。</span>
                </label>
              )}
            </div>
            <div className={styles.sheetActions}>
              <button type="button" className={styles.buttonSecondary} onClick={() => setDisconnectingPurpose(null)} disabled={Boolean(busy)}>取消</button>
              <button
                type="button"
                className={styles.buttonDanger}
                onClick={() => void submitDisconnectPurpose()}
                disabled={Boolean(busy) || (purposeRevokeRemote && !confirmProjectScopeRevoke)}
              >
                {purposeRevokeRemote ? '确认并远端吊销' : '仅清除本地凭据'}
              </button>
            </div>
          </section>
        </div>
      )}

      {disconnecting && (
        <div className={styles.sheetBackdrop} role="presentation" onClick={() => !busy && setDisconnecting(null)}>
          <section className={styles.sheet} role="dialog" aria-modal="true" aria-labelledby="disconnect-title" onClick={(event) => event.stopPropagation()}>
            <h3 id="disconnect-title">确认解除「{disconnecting.alias}」的授权？</h3>
            {activeCount(disconnecting) > 0 ? (
              <p className={styles.warning}>检测到 {activeCount(disconnecting)} 个活动实例/任务。解除前必须由服务端执行安全停机检查；若仍无法安全停机，操作会失败，历史记录不会丢失。</p>
            ) : (
              <p className={styles.muted}>解除后账号卡片会保留为「未连接」状态，不会删除历史任务与作品。</p>
            )}
            <div className={styles.revokeChoice}>
              <label className={styles.toggleRow}>
                <input
                  type="checkbox"
                  checked={disconnectRevokeRemote}
                  disabled={Boolean(busy)}
                  onChange={(event) => setDisconnectRevokeRemote(event.target.checked)}
                />
                <span>同时向 Google 远端吊销令牌</span>
              </label>
              <p className={styles.muted}>
                {colabChannel(disconnecting) === 'colab_cli'
                  ? '检测到此账号使用 Colab CLI 凭据：默认不勾选（仅从本站移除），避免误将第三方交付或本机复用的 CLI 令牌在 Google 侧作废。'
                  : '勾选后将请求 Google 吊销本站持有的刷新令牌；不勾选则仅清除本站加密凭据。'}
              </p>
            </div>
            <div className={styles.sheetActions}>
              <button type="button" className={styles.buttonSecondary} onClick={() => setDisconnecting(null)} disabled={Boolean(busy)}>取消</button>
              <button type="button" className={styles.buttonDanger} onClick={() => void disconnect()} disabled={Boolean(busy)}>{activeCount(disconnecting) ? '确认安全检查后解除' : '确认解除授权'}</button>
            </div>
          </section>
        </div>
      )}

      {deleting && (() => {
        const deps = driveDependentsOf(deleting);
        const active = activeCount(deleting);
        const blocked = deps.length > 0 || active > 0;
        const ownAuth = hasOwnAuthorization(deleting);
        return (
          <div className={styles.sheetBackdrop} role="presentation" onClick={() => !busy && setDeleting(null)}>
            <section className={styles.sheet} role="dialog" aria-modal="true" aria-labelledby="delete-account-title" onClick={(event) => event.stopPropagation()}>
              <h3 id="delete-account-title">确认删除账号「{deleting.alias}」？</h3>
              {deps.length > 0 && (
                <p className={styles.warning}>
                  无法删除：以下账号正在复用此账号的 Google Drive 存储 —— <strong>{deps.join('、')}</strong>。请先将它们的「Drive 存储来源」切换为其他账号或本账号独立 Drive 后再删除。
                </p>
              )}
              {active > 0 && (
                <p className={styles.warning}>
                  无法删除：检测到 {active} 个活动实例/任务，请先在「算力」页停止并确认释放后再删除。
                </p>
              )}
              {!blocked && (
                <>
                  <p className={styles.muted}>
                    {ownAuth
                      ? '将清除此账号在本站的 Google 授权并从账号目录中移除。历史任务、作品和 CU 账单不会丢失。'
                      : '将从账号目录中移除此账号，历史任务、作品和 CU 账单不会丢失。'}
                  </p>
                  {ownAuth && (
                    <div className={styles.revokeChoice}>
                      <label className={styles.toggleRow}>
                        <input
                          type="checkbox"
                          checked={deleteRevokeRemote}
                          disabled={Boolean(busy)}
                          onChange={(event) => setDeleteRevokeRemote(event.target.checked)}
                        />
                        <span>同时向 Google 远端吊销令牌</span>
                      </label>
                      <p className={styles.muted}>
                        {colabChannel(deleting) === 'colab_cli'
                          ? '检测到 Colab CLI 凭据：默认不勾选（仅从本站移除），不影响卖家或本机 colab-cli 继续使用。'
                          : '勾选后会在删除前向 Google 请求吊销刷新令牌。'}
                      </p>
                    </div>
                  )}
                </>
              )}
              <div className={styles.sheetActions}>
                <button type="button" className={styles.buttonSecondary} onClick={() => setDeleting(null)} disabled={Boolean(busy)}>取消</button>
                <button type="button" className={styles.buttonDanger} onClick={() => void removeAccount()} disabled={Boolean(busy) || blocked}>
                  确认删除账号
                </button>
              </div>
            </section>
          </div>
        );
      })()}
    </section>
  );
}

export { defaultAccountApi };
