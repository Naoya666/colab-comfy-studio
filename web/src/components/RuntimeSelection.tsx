import type { CuAccount, Provider } from '../lib/gpu-api';
import {
  ACCOUNT_STRATEGY_OPTIONS,
  DEFAULT_GPU_ACCOUNT_STRATEGY,
  decodeAccountSelectValue,
  encodeAccountSelectValue,
  normalizeAccountStrategy,
  shouldShowAutoStrategies,
  type AccountSelectionStrategy,
} from '../lib/account-selection';
import {
  accountAllocationDisabledReason,
  accountAllowsAllocationSpec,
  normalizeAllocationKey,
} from '../lib/account-allocations';
import { compareGpuSpecs, DEFAULT_GPU_SPEC_ORDER, type GpuSpecKey } from '../lib/gpu-spec-order';
import { instanceSpecObject } from '../lib/domain-transfer';
import { instanceIdentity, instanceMachineLabel, instanceReusable, isCreationPoolInstance } from '../lib/instance-submission';
import type { GpuAccount, GpuInstance } from './AccountDirectory';
import { AccountSelectOptions } from './AccountSelectOptions';
import { formatInstanceTime } from '../lib/instance-time';
import { gpuLabel } from '../lib/gpu-label';
import styles from './v020.module.css';

export type RuntimeLifecycle = 'save' | 'batch' | 'smart' | 'retain';

export interface RuntimeSelectionValue {
  accountId: string | null;
  accountSelectionStrategy?: AccountSelectionStrategy;
  instanceId: string | null;
  lifecycle: RuntimeLifecycle;
  retainIdleMinutes: number;
}

export interface RuntimeSelectionProps {
  value: RuntimeSelectionValue;
  accounts: GpuAccount[];
  balances?: CuAccount[];
  instances: GpuInstance[];
  provider: Provider;
  targetSpec?: Record<string, unknown> | string | null;
  gpuOrder?: readonly GpuSpecKey[];
  showInstances?: boolean;
  onChange: (value: RuntimeSelectionValue) => void;
}

const lifecycleLabels: Record<RuntimeLifecycle, string> = {
  save: '节省：任务结束后释放',
  batch: '批次：兼容任务复用',
  smart: '智能：短暂空闲保留',
  retain: '保留：继续使用此机器',
};

function accountStatus(account: GpuAccount): string {
  return account.status || 'unknown';
}

function instanceId(instance: GpuInstance): string {
  return instanceIdentity(instance);
}

export function isAccountSelectable(account: GpuAccount): boolean {
  const colabConnected = account.authorization?.colab?.connected === true || account.colab?.status === 'connected' || account.colab_status === 'connected';
  return !account.archived && account.enabled !== false && account.allow_allocation === true && accountStatus(account) === 'connected' && colabConnected;
}

function instanceLabel(instance: GpuInstance): string {
  const cutoff = instance.hard_deadline_at || instance.idle_deadline_at;
  return `${instance.instance_label || instance.label || instanceId(instance)} · ${gpuLabel(instance)} · ${instance.state || '状态未知'}${cutoff ? ` · 截止 ${formatInstanceTime(cutoff)}` : ''}`;
}

export function instanceCompatibleWithTargetSpec(
  instance: GpuInstance,
  targetSpec: Record<string, unknown> | string | null | undefined,
  gpuOrder: readonly GpuSpecKey[] = DEFAULT_GPU_SPEC_ORDER,
): boolean {
  if (!targetSpec) return true;
  if (typeof targetSpec === 'string') {
    const targetKey = normalizeAllocationKey(targetSpec);
    if (!targetKey) return true;
    const actualKey = normalizeAllocationKey(
      instanceSpecObject(instance) || instance.gpu_reported || null,
    );
    if (!actualKey) return false;
    if (actualKey === targetKey) return true;
    const cmp = compareGpuSpecs(
      { variant: 'VARIANT_GPU', accelerator: actualKey, shape: 'SHAPE_STANDARD' },
      { variant: 'VARIANT_GPU', accelerator: targetKey, shape: 'SHAPE_STANDARD' },
      gpuOrder,
    );
    return cmp === 'equal' || cmp === 'higher';
  }
  const actualObj = instanceSpecObject(instance);
  if (!actualObj) return false;
  const cmp = compareGpuSpecs(actualObj, targetSpec, gpuOrder);
  return cmp === 'equal' || cmp === 'higher';
}

export function hasReusableCreationInstanceForSpec(
  instances: readonly GpuInstance[],
  accountId: string,
  targetSpec: Record<string, unknown> | string | null | undefined,
  gpuOrder: readonly GpuSpecKey[] = DEFAULT_GPU_SPEC_ORDER,
): boolean {
  return instances.some(
    (inst) =>
      isCreationPoolInstance(inst)
      && inst.account_id === accountId
      && instanceReusable(inst)
      && instanceCompatibleWithTargetSpec(inst, targetSpec, gpuOrder),
  );
}

export function RuntimeSelection({ value, accounts, balances, instances, provider, targetSpec, gpuOrder = DEFAULT_GPU_SPEC_ORDER, showInstances = true, onChange }: RuntimeSelectionProps) {
  const creationPool = instances.filter((instance) => isCreationPoolInstance(instance));
  const targetSpecKey = provider === 'colab' ? normalizeAllocationKey(targetSpec) : null;
  const hasReusableForAccount = (accountId: string) =>
    hasReusableCreationInstanceForSpec(creationPool, accountId, targetSpec, gpuOrder);
  const isAccountUsableForSpec = (account: GpuAccount) => {
    if (!isAccountSelectable(account)) return false;
    if (!targetSpecKey) return true;
    return accountAllowsAllocationSpec(account, targetSpecKey) || hasReusableForAccount(account.account_id);
  };
  const baseSelectableAccounts = accounts.filter(isAccountSelectable);
  const selectableAccounts = accounts.filter(isAccountUsableForSpec);
  const showAutoStrategies = shouldShowAutoStrategies(selectableAccounts.length);
  const strategy = normalizeAccountStrategy(value.accountSelectionStrategy, DEFAULT_GPU_ACCOUNT_STRATEGY);
  const effectiveAccountId = value.accountId || (selectableAccounts.length === 1 ? selectableAccounts[0].account_id : null);
  const selectedAccount = accounts.find((account) => account.account_id === effectiveAccountId);
  const sameAccount = creationPool.filter((instance) => !effectiveAccountId || instance.account_id === effectiveAccountId);
  const reusableInstances = sameAccount.filter((instance) => instanceReusable(instance));
  const staleInstance = value.instanceId ? sameAccount.find((instance) => instanceId(instance) === value.instanceId && !instanceReusable(instance)) : undefined;
  const candidateInstances = staleInstance ? [...reusableInstances, staleInstance] : reusableInstances;
  const selectedInstance = candidateInstances.find((instance) => instanceId(instance) === value.instanceId);
  const hasAccounts = selectableAccounts.length > 0;
  const pinnedSpecDisabledReason = selectedAccount && targetSpecKey && isAccountSelectable(selectedAccount) && !isAccountUsableForSpec(selectedAccount)
    ? `当前账号「${selectedAccount.alias || selectedAccount.account_id}」不允许分配 ${targetSpecKey}，且没有可复用的兼容机器；请切换其他账号或在账号目录中开启。`
    : '';
  const accountReason = !accounts.length
    ? '尚未加载账号。'
    : !hasAccounts
      ? (baseSelectableAccounts.length > 0 && targetSpecKey
          ? `没有允许分配 ${targetSpecKey} 的可用账号；请前往设置中的账号目录开启。`
          : '没有已连接且允许分配的账号；请先在设置中的账号目录完成授权。')
      : pinnedSpecDisabledReason;
  const instanceReason = value.instanceId && (!selectedInstance || !instanceReusable(selectedInstance)) ? '所选机器已释放或不能复用。提交前会停下来，不会静默改用其他账号。' : '';
  const showInstanceRow = showInstances && (candidateInstances.length > 0 || Boolean(instanceReason));
  const strategyMeta = !effectiveAccountId && showAutoStrategies
    ? ACCOUNT_STRATEGY_OPTIONS.find((item) => item.value === strategy)
    : undefined;
  const selectValue = effectiveAccountId
    ? effectiveAccountId
    : encodeAccountSelectValue(null, strategy, DEFAULT_GPU_ACCOUNT_STRATEGY);

  function update(patch: Partial<RuntimeSelectionValue>) {
    onChange({ ...value, ...patch });
  }

  function changeAccount(rawValue: string) {
    const decoded = decodeAccountSelectValue(rawValue, strategy);
    update({
      accountId: decoded.accountId,
      accountSelectionStrategy: decoded.accountId ? strategy : decoded.strategy,
      instanceId: null,
    });
  }

  const visibleAccounts = accounts.filter((a) => !a.archived);
  const invalidAccountLabel = effectiveAccountId && !visibleAccounts.some((a) => a.account_id === effectiveAccountId)
    ? `${selectedAccount?.alias || effectiveAccountId}（不可用）`
    : null;

  return (
    <section className={styles.selection} aria-label="运行选择">
      <div className={styles.selectionPanel}>
        <div>
          <p className={styles.eyebrow}>运行设置</p>
          <h3>{showInstanceRow ? '选择账号与机器' : '选择账号与策略'}</h3>
        </div>
        <div className={styles.selectionRow}>
          <label htmlFor="runtime-account">账号
            <select id="runtime-account" value={selectValue} onChange={(event) => changeAccount(event.target.value)} disabled={!hasAccounts}>
              <AccountSelectOptions
                accounts={visibleAccounts.map((account) => {
                  const baseOk = isAccountSelectable(account);
                  const specReason = baseOk && targetSpecKey ? accountAllocationDisabledReason(account, targetSpecKey) : undefined;
                  const reusableOnly = Boolean(specReason && hasReusableForAccount(account.account_id));
                  return {
                    ...account,
                    keyId: account.account_id,
                    disabled: !baseOk || (Boolean(specReason) && !reusableOnly),
                    statusSuffix: !baseOk
                      ? accountStatus(account)
                      : reusableOnly
                        ? `${specReason}，仅可复用已有机器`
                        : specReason,
                  };
                })}
                eligibleCount={selectableAccounts.length}
                selectedAccountId={effectiveAccountId}
                selectedStrategy={strategy}
                defaultStrategy={DEFAULT_GPU_ACCOUNT_STRATEGY}
                balances={balances}
                invalidAccountLabel={invalidAccountLabel}
                forceShowAutoOption={!effectiveAccountId && selectableAccounts.length === 0}
              />
            </select>
          </label>
          {strategyMeta && <span className={styles.selectionHint}>{strategyMeta.label}：{strategyMeta.shortHint}</span>}
          {accountReason && <span className={styles.selectionHint}>{accountReason}</span>}
        </div>
        {showInstanceRow && <div className={styles.selectionRow}>
          <label htmlFor="runtime-instance">机器
            <select id="runtime-instance" value={value.instanceId || ''} onChange={(event) => update({ instanceId: event.target.value || null })}>
              <option value="">自动分配兼容机器</option>
              {candidateInstances.map((instance) => <option key={instanceId(instance)} value={instanceId(instance)} disabled={!instanceReusable(instance)}>{instanceReusable(instance) ? instanceLabel(instance) : `${instanceMachineLabel(instance)} · 不能复用`}</option>)}
            </select>
          </label>
          {selectedAccount && <span className={styles.selectionHint}>当前账号：{selectedAccount.alias}。指定机器时不会静默切换到其他账号。</span>}
          {instanceReason && <span className={styles.selectionHint}>{instanceReason}</span>}
        </div>}
        <div className={styles.selectionRow}>
          <label htmlFor="runtime-lifecycle">任务完成后的策略
            <select id="runtime-lifecycle" value={value.lifecycle} onChange={(event) => update({ lifecycle: event.target.value as RuntimeLifecycle })}>
              {(Object.keys(lifecycleLabels) as RuntimeLifecycle[]).map((lifecycle) => <option key={lifecycle} value={lifecycle}>{lifecycleLabels[lifecycle]}</option>)}
            </select>
          </label>
        </div>
        {(value.lifecycle === 'smart' || value.lifecycle === 'retain') && <div className={styles.selectionRow}>
          <label htmlFor="retain-idle-minutes">空闲保留时间（分钟）
            <input id="retain-idle-minutes" type="number" min={1} step={1} value={value.retainIdleMinutes} onChange={(event) => update({ retainIdleMinutes: Number(event.target.value) })} />
          </label>
          <p className={styles.cuHint}>保留期间仍会累计站内估算 CU；官方实际扣费来源未知，不显示为 0，也不承诺 Colab 永久在线。硬截止仍由服务端控制。</p>
        </div>}
        {provider === 'mock' && <p className={styles.selectionHint}>Mock 只用于离线验收，不会启动真实 GPU 或消耗 CU。</p>}
      </div>
    </section>
  );
}
