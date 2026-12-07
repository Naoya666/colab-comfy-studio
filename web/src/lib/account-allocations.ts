export const DEFAULT_ALLOCATION_GPUS = ['T4', 'L4', 'A100', 'G4', 'H100'] as const;

export interface AccountAllocationLike {
  disallowed_allocations?: readonly string[] | null;
  eligible_gpus?: readonly string[] | null;
}

const ALLOCATION_KEY_RE = /^[A-Z0-9][A-Z0-9_-]{0,31}$/;

export function normalizeAllocationKey(value: unknown): string | null {
  if (value == null) return null;
  if (typeof value === 'string') {
    let cleaned = value.trim().toUpperCase();
    if (!cleaned) return null;
    const colonIdx = cleaned.indexOf(':');
    if (colonIdx >= 0) cleaned = cleaned.slice(0, colonIdx).trim();
    if (cleaned === 'NONE' || cleaned === 'CPU' || cleaned === 'VARIANT_CPU') return 'CPU';
    if (cleaned.startsWith('VARIANT_')) cleaned = cleaned.slice('VARIANT_'.length);
    return ALLOCATION_KEY_RE.test(cleaned) ? cleaned : null;
  }
  if (typeof value === 'object') {
    const obj = value as Record<string, unknown>;
    const inner = obj.key && typeof obj.key === 'object' ? (obj.key as Record<string, unknown>) : obj;
    const variant = String(inner.variant ?? '').trim().toUpperCase();
    const accel = String(inner.accelerator ?? inner.gpu ?? '').trim().toUpperCase();
    if (variant === 'CPU' || variant === 'VARIANT_CPU') return 'CPU';
    if (!variant && (accel === 'NONE' || accel === 'CPU')) return 'CPU';
    if (accel && accel !== 'NONE') return normalizeAllocationKey(accel);
  }
  return null;
}

export function normalizeDisallowedAllocations(list?: readonly string[] | null): string[] {
  if (!Array.isArray(list)) return [];
  const out: string[] = [];
  const seen = new Set<string>();
  for (const item of list) {
    const key = normalizeAllocationKey(item);
    if (key && !seen.has(key)) {
      seen.add(key);
      out.push(key);
    }
  }
  return out;
}

export function accountAllowsAllocationSpec(account: AccountAllocationLike | null | undefined, spec: unknown): boolean {
  if (!account) return true;
  const key = normalizeAllocationKey(spec);
  if (!key) return true;
  const disallowed = normalizeDisallowedAllocations(account.disallowed_allocations);
  return !disallowed.includes(key);
}

export function accountAllocationDisabledReason(account: AccountAllocationLike | null | undefined, spec: unknown): string | undefined {
  if (!account || accountAllowsAllocationSpec(account, spec)) return undefined;
  const key = normalizeAllocationKey(spec);
  return key ? `未允许分配 ${key}` : '未允许分配所选算力';
}

export function buildAccountAllocationOptions(
  account: AccountAllocationLike,
  orderedGpuNames?: readonly string[],
): { keys: string[]; detected: boolean } {
  const orderList = (orderedGpuNames && orderedGpuNames.length > 0 ? orderedGpuNames : DEFAULT_ALLOCATION_GPUS)
    .map((name) => normalizeAllocationKey(name))
    .filter((name): name is string => Boolean(name && name !== 'CPU'));
  const orderIndex = new Map<string, number>();
  orderList.forEach((name, idx) => {
    if (!orderIndex.has(name)) orderIndex.set(name, idx);
  });

  const detectedRaw = Array.isArray(account.eligible_gpus)
    ? account.eligible_gpus
        .map((name) => normalizeAllocationKey(name))
        .filter((name): name is string => Boolean(name && name !== 'CPU'))
    : [];
  const detected = detectedRaw.length > 0;

  const baseGpus = detected ? detectedRaw : orderList;
  const disallowed = normalizeDisallowedAllocations(account.disallowed_allocations).filter((k) => k !== 'CPU');
  const uniqueGpus = Array.from(new Set([...baseGpus, ...disallowed]));

  uniqueGpus.sort((a, b) => {
    const ai = orderIndex.get(a);
    const bi = orderIndex.get(b);
    if (ai !== undefined && bi !== undefined) return ai - bi;
    if (ai !== undefined) return -1;
    if (bi !== undefined) return 1;
    return a.localeCompare(b);
  });

  return { keys: ['CPU', ...uniqueGpus], detected };
}
