import { useCallback, useState } from 'react';
import { Database, Flame, Terminal } from 'lucide-react';
import type { TrainSubTab } from '../lib/route-state';
import type { CuAccountOverview } from '../lib/gpu-api';
import {
  getTrainingSlot,
  type FizgigMountedLoraRef,
  type TrainingSlotStatus,
} from '../lib/train-api';
import { useSmartPoll } from '../lib/smart-poll';
import type { GpuAccount } from '../components/AccountDirectory';
import { DatasetWorkbench } from '../components/DatasetWorkbench';
import { FizgigWorkbench } from '../components/FizgigWorkbench';
import { TrainingStatusStrip } from '../components/TrainingStatusStrip';
import { TrainRunsPanel } from '../components/TrainRunsPanel';
import { Segmented } from '../components/ui';
import styles from '../components/TrainStudio.module.css';

export function TrainStudioPage({
  subTab,
  onSubTabChange,
  datasetId,
  onDatasetIdChange,
  runId = '',
  onRunIdChange,
  accounts = [],
  balances,
  adminRole = false,
  onOpenSettings,
  externalRepairLora = null,
  onConsumeExternalRepairLora,
  onOpenGallery,
  onOpenInstanceCenter,
  onTryLoraInCreate,
  onRefreshInstances,
  onToast,
}: {
  subTab: TrainSubTab;
  onSubTabChange: (next: TrainSubTab) => void;
  datasetId: string;
  onDatasetIdChange: (id: string) => void;
  runId?: string;
  onRunIdChange?: (id: string) => void;
  accounts?: GpuAccount[];
  balances?: CuAccountOverview[];
  adminRole?: boolean;
  onOpenSettings?: () => void;
  externalRepairLora?: FizgigMountedLoraRef | null;
  onConsumeExternalRepairLora?: () => void;
  onOpenGallery?: () => void;
  onOpenInstanceCenter?: () => void;
  onTryLoraInCreate?: (modelName: string) => void;
  onRefreshInstances?: () => void;
  onToast?: (message: string, tone?: 'info' | 'success' | 'warning' | 'error') => void;
}) {
  const [slot, setSlot] = useState<TrainingSlotStatus | null>(null);
  const [localRunId, setLocalRunId] = useState(runId);
  const [pendingRepairLora, setPendingRepairLora] = useState<FizgigMountedLoraRef | null>(null);

  const effectiveRepairLora = externalRepairLora || pendingRepairLora;
  const consumeRepairLora = useCallback(() => {
    if (externalRepairLora) onConsumeExternalRepairLora?.();
    else setPendingRepairLora(null);
  }, [externalRepairLora, onConsumeExternalRepairLora]);

  const effectiveRunId = onRunIdChange ? runId : localRunId;
  const setEffectiveRunId = useCallback((nextId: string) => {
    if (onRunIdChange) onRunIdChange(nextId);
    else setLocalRunId(nextId);
  }, [onRunIdChange]);

  const pollSlot = useCallback(async (signal?: AbortSignal) => {
    try {
      const next = await getTrainingSlot();
      if (!signal?.aborted) setSlot(next);
    } catch {
      // keep last known slot state on transient error
    }
  }, []);

  useSmartPoll(pollSlot, {
    enabled: true,
    active: Boolean(slot?.occupied),
    activeMs: 4000,
    idleMs: 12000,
  });

  const handleRefreshSlot = useCallback(() => {
    void pollSlot();
    onRefreshInstances?.();
  }, [pollSlot, onRefreshInstances]);

  const handleOpenFizgig = useCallback((loraToMount?: FizgigMountedLoraRef) => {
    if (loraToMount) setPendingRepairLora(loraToMount);
    onSubTabChange('fizgig');
  }, [onSubTabChange]);

  const handleOpenRunDetail = useCallback((targetRunId: string) => {
    setEffectiveRunId(targetRunId);
    onSubTabChange('runs');
  }, [setEffectiveRunId, onSubTabChange]);

  return (
    <div className={styles.trainShell} data-train-studio>
      {/* Top Persistent Training Compute Status Strip (shared across all 3 sub-views) */}
      <TrainingStatusStrip
        slot={slot}
        onRefresh={handleRefreshSlot}
        onOpenFizgigTab={() => onSubTabChange('fizgig')}
        onOpenRunDetail={handleOpenRunDetail}
        onOpenInstanceCenter={onOpenInstanceCenter}
        onToast={onToast}
      />

      {/* Sub-tab Switcher */}
      <div className={styles.subTabBar}>
        <Segmented<TrainSubTab>
          ariaLabel="炼丹工作台子视图"
          value={subTab}
          onChange={onSubTabChange}
          options={[
            { value: 'datasets', label: '数据集工作台', icon: <Database size={15} strokeWidth={1.6} aria-hidden /> },
            { value: 'runs', label: '轻炼丹与产物', icon: <Flame size={15} strokeWidth={1.6} aria-hidden /> },
            { value: 'fizgig', label: '原生 Fizgig', icon: <Terminal size={15} strokeWidth={1.6} aria-hidden /> },
          ]}
        />
      </div>

      {subTab === 'datasets' && (
        <DatasetWorkbench
          selectedDatasetId={datasetId}
          onSelectDataset={onDatasetIdChange}
          onOpenGallery={onOpenGallery}
          onToast={onToast}
        />
      )}

      {subTab === 'runs' && (
        <TrainRunsPanel
          accounts={accounts}
          balances={balances}
          slot={slot}
          selectedRunId={effectiveRunId}
          onSelectRunId={setEffectiveRunId}
          onRefreshSlot={handleRefreshSlot}
          onOpenFizgig={handleOpenFizgig}
          onOpenInstanceCenter={onOpenInstanceCenter}
          onTryLoraInCreate={onTryLoraInCreate}
          onToast={onToast}
        />
      )}

      {subTab === 'fizgig' && (
        <FizgigWorkbench
          accounts={accounts}
          balances={balances}
          adminRole={adminRole}
          onOpenSettings={onOpenSettings}
          slot={slot}
          pendingRepairLora={effectiveRepairLora}
          onConsumePendingRepairLora={consumeRepairLora}
          onRefreshSlot={handleRefreshSlot}
          onOpenInstanceCenter={onOpenInstanceCenter}
          onTryLoraInCreate={onTryLoraInCreate}
          onToast={onToast}
        />
      )}
    </div>
  );
}
