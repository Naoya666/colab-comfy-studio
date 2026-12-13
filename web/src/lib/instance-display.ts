import type { GpuAccount } from '../components/AccountDirectory';
import type { GpuInstanceSummary } from './gpu-api';

export type InstancePool = 'native' | 'reverse' | 'cpu_transfer' | 'training';

export function instanceIdOfCard(instance: Pick<GpuInstanceSummary, 'id' | 'instance_id'> | null | undefined): string {
  if (!instance) return '';
  return instance.id || instance.instance_id || '';
}

export function instanceSpecObject(
  instance: Pick<GpuInstanceSummary, 'runtime_spec_reported' | 'runtime_spec_requested'> | null | undefined,
): Record<string, unknown> | null {
  if (!instance) return null;
  const raw = (instance.runtime_spec_reported || instance.runtime_spec_requested) as Record<string, unknown> | null | undefined;
  if (!raw || typeof raw !== 'object') return null;
  const inner = raw.key && typeof raw.key === 'object' ? (raw.key as Record<string, unknown>) : raw;
  return inner && typeof inner === 'object' ? inner : null;
}

export function isCpuInstance(
  instance: Pick<GpuInstanceSummary, 'runtime_spec_reported' | 'runtime_spec_requested' | 'instance_pool'> | null | undefined,
): boolean {
  if (!instance) return false;
  if (instance.instance_pool === 'cpu_transfer') return true;
  const spec = instanceSpecObject(instance);
  if (!spec) return false;
  const variant = String(spec.variant || '').toUpperCase();
  return variant === 'CPU' || variant === 'VARIANT_CPU';
}

export function domainBadgeLabel(
  instanceOrPool: Partial<GpuInstanceSummary> | string | null | undefined,
): string {
  if (typeof instanceOrPool === 'string' || instanceOrPool == null) {
    const norm = String(instanceOrPool || '').toLowerCase();
    if (norm === 'training') return '炼丹池';
    if (norm === 'reverse' || norm === 'image_reverse') return '图片反推';
    if (norm === 'cpu_transfer' || norm === 'ephemeral') return 'CPU 传输';
    return '原生 ComfyUI';
  }
  if (isCpuInstance(instanceOrPool)) return 'CPU 传输';
  const norm = String(instanceOrPool.instance_pool || '').toLowerCase();
  if (norm === 'training') {
    if (instanceOrPool.active_mode === 'native_webui') return '原生 Fizgig';
    if (instanceOrPool.active_mode === 'headless') return '轻炼丹';
    return '炼丹池';
  }
  if (norm === 'reverse' || norm === 'image_reverse') return '图片反推';
  if (norm === 'cpu_transfer' || norm === 'ephemeral') return 'CPU 传输';
  return '原生 ComfyUI';
}

export function domainBadgeTone(
  instanceOrPool: Partial<GpuInstanceSummary> | string | null | undefined,
): 'native' | 'reverse' | 'cpu' | 'training' {
  if (typeof instanceOrPool === 'string' || instanceOrPool == null) {
    const norm = String(instanceOrPool || '').toLowerCase();
    if (norm === 'training') return 'training';
    if (norm === 'cpu_transfer' || norm === 'ephemeral') return 'cpu';
    if (norm === 'reverse' || norm === 'image_reverse') return 'reverse';
    return 'native';
  }
  if (isCpuInstance(instanceOrPool)) return 'cpu';
  const norm = String(instanceOrPool.instance_pool || '').toLowerCase();
  if (norm === 'training') return 'training';
  if (norm === 'cpu_transfer' || norm === 'ephemeral') return 'cpu';
  if (norm === 'reverse' || norm === 'image_reverse') return 'reverse';
  return 'native';
}

export function formatVmElapsed(
  vmAllocatedAt: string | number | null | undefined,
  nowSec = Math.floor(Date.now() / 1000),
): string {
  if (vmAllocatedAt == null || vmAllocatedAt === '') return '—';
  let epochSec: number;
  if (typeof vmAllocatedAt === 'number') {
    epochSec = vmAllocatedAt > 1e12 ? Math.floor(vmAllocatedAt / 1000) : vmAllocatedAt;
  } else {
    const num = Number(vmAllocatedAt);
    if (Number.isFinite(num)) {
      epochSec = num > 1e12 ? Math.floor(num / 1000) : num;
    } else {
      const parsed = Date.parse(vmAllocatedAt);
      if (!Number.isFinite(parsed)) return '—';
      epochSec = Math.floor(parsed / 1000);
    }
  }
  const elapsed = Math.max(0, Math.floor(nowSec - epochSec));
  if (!Number.isFinite(elapsed)) return '—';
  const h = Math.floor(elapsed / 3600);
  const m = Math.floor((elapsed % 3600) / 60);
  const s = elapsed % 60;
  if (h > 0) return `${h}h ${m}m`;
  if (m > 0) return `${m}m ${s}s`;
  return `${s}s`;
}

export function isAccountSelectable(account: GpuAccount): boolean {
  const colabConnected =
    account.authorization?.colab?.connected === true
    || account.colab?.status === 'connected'
    || account.colab_status === 'connected';
  const status = account.status || 'unknown';
  return !account.archived && account.enabled !== false && account.allow_allocation === true && status === 'connected' && colabConnected;
}
