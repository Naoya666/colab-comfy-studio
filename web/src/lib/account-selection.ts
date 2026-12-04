export type AccountSelectionStrategy = 'smart' | 'round_robin' | 'max_balance' | 'idle_first';

export const DEFAULT_GPU_ACCOUNT_STRATEGY: AccountSelectionStrategy = 'smart';
export const DEFAULT_TRANSFER_ACCOUNT_STRATEGY: AccountSelectionStrategy = 'idle_first';

export interface AccountStrategyMeta {
  value: AccountSelectionStrategy;
  label: string;
  shortHint: string;
}

export const ACCOUNT_STRATEGY_OPTIONS: readonly AccountStrategyMeta[] = [
  {
    value: 'smart',
    label: '智能调度',
    shortHint: '优先空闲号中余额最多的；若都有实例，选实例最少且余额最多的',
  },
  {
    value: 'round_robin',
    label: '轮询',
    shortHint: '多账号依次轮换',
  },
  {
    value: 'max_balance',
    label: '余额最多',
    shortHint: '严格仅使用余额最多的账号，自动排队抢卡也不切换账号',
  },
  {
    value: 'idle_first',
    label: '空闲优先',
    shortHint: '优先使用空闲账号，多个空闲账号时轮询',
  },
] as const;

export const RESERVED_ACCOUNT_ALIASES: readonly string[] = ACCOUNT_STRATEGY_OPTIONS.map((item) => item.label);

const VALID_STRATEGIES = new Set<string>(ACCOUNT_STRATEGY_OPTIONS.map((item) => item.value));
const RESERVED_ALIAS_SET = new Set<string>(RESERVED_ACCOUNT_ALIASES);
const AUTO_VALUE_PREFIX = 'auto:';

export function isReservedAccountAlias(alias: string | null | undefined): boolean {
  if (typeof alias !== 'string') return false;
  return RESERVED_ALIAS_SET.has(alias.trim());
}

export function validateAccountAlias(alias: string | null | undefined): string | null {
  const trimmed = typeof alias === 'string' ? alias.trim() : '';
  if (!trimmed) return '账号别名不能为空';
  if (RESERVED_ALIAS_SET.has(trimmed)) {
    return `账号别名不能使用保留策略名称（${RESERVED_ACCOUNT_ALIASES.join('、')}）`;
  }
  return null;
}

export function normalizeAccountStrategy(
  value: unknown,
  fallback: AccountSelectionStrategy = DEFAULT_GPU_ACCOUNT_STRATEGY,
): AccountSelectionStrategy {
  if (typeof value === 'string' && VALID_STRATEGIES.has(value.trim())) {
    return value.trim() as AccountSelectionStrategy;
  }
  return fallback;
}

export function accountStrategyLabel(
  strategy: AccountSelectionStrategy | null | undefined,
  fallback: AccountSelectionStrategy = DEFAULT_GPU_ACCOUNT_STRATEGY,
): string {
  const norm = normalizeAccountStrategy(strategy, fallback);
  return ACCOUNT_STRATEGY_OPTIONS.find((item) => item.value === norm)?.label || '智能调度';
}

export function shouldShowAutoStrategies(eligibleCount: number): boolean {
  return eligibleCount >= 2;
}

export function encodeAccountSelectValue(
  accountId: string | null | undefined,
  strategy: AccountSelectionStrategy | null | undefined,
  fallback: AccountSelectionStrategy = DEFAULT_GPU_ACCOUNT_STRATEGY,
): string {
  const cleaned = typeof accountId === 'string' ? accountId.trim() : '';
  if (cleaned) return cleaned;
  return `${AUTO_VALUE_PREFIX}${normalizeAccountStrategy(strategy, fallback)}`;
}

export function decodeAccountSelectValue(
  value: string,
  fallback: AccountSelectionStrategy = DEFAULT_GPU_ACCOUNT_STRATEGY,
): { accountId: string | null; strategy: AccountSelectionStrategy } {
  const trimmed = (value || '').trim();
  if (!trimmed) {
    return { accountId: null, strategy: fallback };
  }
  if (trimmed.startsWith(AUTO_VALUE_PREFIX)) {
    return {
      accountId: null,
      strategy: normalizeAccountStrategy(trimmed.slice(AUTO_VALUE_PREFIX.length), fallback),
    };
  }
  return { accountId: trimmed, strategy: fallback };
}

export interface AccountOptionLike {
  account_id?: string;
  id?: string;
  alias?: string;
  active_instance_count?: number;
  active_instances?: number;
}

export interface AccountBalanceLike {
  account_id: string;
  balance?: number | null;
  error?: string | null;
  below_floor?: boolean;
}

export function formatAccountOptionLabel(
  account: AccountOptionLike,
  options?: {
    balance?: AccountBalanceLike | null;
    statusSuffix?: string;
    showIdleState?: boolean;
  },
): string {
  const base = (account.alias || account.account_id || account.id || '').trim() || '未命名账号';
  const parts: string[] = [base];
  const bal = options?.balance;
  if (bal && bal.balance != null && Number.isFinite(bal.balance) && !bal.error) {
    const formatted = Math.abs(bal.balance) >= 100
      ? bal.balance.toFixed(1)
      : bal.balance.toFixed(2).replace(/\.?0+$/, '');
    parts.push(`${formatted} CU`);
  }
  if (bal?.below_floor) {
    parts.push('触及底线');
  }
  const active = Number(account.active_instance_count ?? account.active_instances ?? 0);
  if (options?.showIdleState !== false && (account.active_instance_count !== undefined || account.active_instances !== undefined)) {
    parts.push(active > 0 ? `运行中 ${active} 台` : '空闲');
  }
  if (options?.statusSuffix) {
    parts.push(options.statusSuffix);
  }
  return parts.join(' · ');
}
