import {
  ACCOUNT_STRATEGY_OPTIONS,
  DEFAULT_GPU_ACCOUNT_STRATEGY,
  encodeAccountSelectValue,
  formatAccountOptionLabel,
  shouldShowAutoStrategies,
  type AccountBalanceLike,
  type AccountOptionLike,
  type AccountSelectionStrategy,
} from '../lib/account-selection';

export interface AccountSelectOptionItem extends AccountOptionLike {
  keyId: string;
  disabled?: boolean;
  statusSuffix?: string;
}

export function AccountSelectOptions({
  accounts,
  eligibleCount,
  selectedAccountId,
  selectedStrategy,
  defaultStrategy = DEFAULT_GPU_ACCOUNT_STRATEGY,
  balances,
  invalidAccountLabel,
  forceShowAutoOption = false,
  explicitOnly = false,
}: {
  accounts: AccountSelectOptionItem[];
  eligibleCount: number;
  selectedAccountId: string | null | undefined;
  selectedStrategy?: AccountSelectionStrategy | null;
  defaultStrategy?: AccountSelectionStrategy;
  balances?: AccountBalanceLike[];
  invalidAccountLabel?: string | null;
  /** Keep current auto strategy selectable while accounts are still loading or when persisted config uses auto mode. */
  forceShowAutoOption?: boolean;
  explicitOnly?: boolean;
}) {
  const showAllStrategies = !explicitOnly && shouldShowAutoStrategies(eligibleCount);
  const balanceMap = new Map((balances || []).map((row) => [row.account_id, row]));

  const renderAccountOption = (item: AccountSelectOptionItem) => (
    <option key={item.keyId} value={item.keyId} disabled={item.disabled}>
      {formatAccountOptionLabel(item, {
        balance: balanceMap.get(item.keyId) || null,
        statusSuffix: item.statusSuffix,
      })}
    </option>
  );

  if (showAllStrategies) {
    return (
      <>
        <optgroup label="自动策略">
          {ACCOUNT_STRATEGY_OPTIONS.map((strategy) => (
            <option
              key={strategy.value}
              value={encodeAccountSelectValue(null, strategy.value, defaultStrategy)}
            >
              {strategy.label}
            </option>
          ))}
        </optgroup>
        <optgroup label="指定账号">
          {invalidAccountLabel && selectedAccountId && (
            <option value={selectedAccountId}>{invalidAccountLabel}</option>
          )}
          {accounts.map(renderAccountOption)}
        </optgroup>
      </>
    );
  }

  return (
    <>
      {explicitOnly && !selectedAccountId && <option value="" disabled>请选择算力账号</option>}
      {!explicitOnly && forceShowAutoOption && !selectedAccountId && (
        <option value={encodeAccountSelectValue(null, selectedStrategy, defaultStrategy)}>
          自动选择（{ACCOUNT_STRATEGY_OPTIONS.find((s) => s.value === (selectedStrategy || defaultStrategy))?.label || '智能调度'}）
        </option>
      )}
      {invalidAccountLabel && selectedAccountId && (
        <option value={selectedAccountId}>{invalidAccountLabel}</option>
      )}
      {accounts.map(renderAccountOption)}
    </>
  );
}
