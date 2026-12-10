import { Database, Flame, Terminal } from 'lucide-react';
import type { TrainSubTab } from '../lib/route-state';
import { DatasetWorkbench } from '../components/DatasetWorkbench';
import { Segmented } from '../components/ui';
import styles from '../components/TrainStudio.module.css';

export function TrainStudioPage({
  subTab,
  onSubTabChange,
  datasetId,
  onDatasetIdChange,
  onOpenGallery,
  onToast,
}: {
  subTab: TrainSubTab;
  onSubTabChange: (next: TrainSubTab) => void;
  datasetId: string;
  onDatasetIdChange: (id: string) => void;
  onOpenGallery?: () => void;
  onToast?: (message: string, tone?: 'info' | 'success' | 'warning' | 'error') => void;
}) {
  return (
    <div className={styles.trainShell} data-train-studio>
      {/* Top Training Compute Status Strip */}
      <div className={styles.statusStrip} aria-label="炼丹算力状态条">
        <div className={styles.statusStripLeft}>
          <span className={styles.statusDot} aria-hidden />
          <div className="small">
            <strong>炼丹算力池（training）</strong>
            <span className="muted"> · 当前无活跃训练实例（0 CU/h，阶段 1 数据集工作台零 GPU 运行）</span>
          </div>
        </div>
      </div>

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
        <div className={styles.placeholderCard}>
          <Flame size={28} strokeWidth={1.5} className="muted" aria-hidden />
          <strong>轻炼丹与产物库（阶段 2 开放）</strong>
          <p className="muted small" style={{ maxWidth: 440, margin: 0 }}>
            当前已完成阶段 1.1 数据集工作台；待大 ZIP 导入导出、Colab 批量打标及 Fizgig 双形态 PoC 验收后，将在此提供 Anima / Krea-2 / MOSS-Image 三层配方、在线 Loss 曲线、可控早停续训与网格挑丹入库。
          </p>
          <button type="button" className="button secondary small" onClick={() => onSubTabChange('datasets')}>
            前往数据集工作台
          </button>
        </div>
      )}

      {subTab === 'fizgig' && (
        <div className={styles.placeholderCard}>
          <Terminal size={28} strokeWidth={1.5} className="muted" aria-hidden />
          <strong>原生 Fizgig 交互工作台（阶段 2 开放）</strong>
          <p className="muted small" style={{ maxWidth: 440, margin: 0 }}>
            阶段 2 将经 Native SSH 隧道与 Studio 鉴权反代直连原生 Fizgig WebUI，支持 Heatmaps、Repair Studio 分块修丹与 Sidecar 自动同步回 Drive。
          </p>
          <button type="button" className="button secondary small" onClick={() => onSubTabChange('datasets')}>
            先准备数据集
          </button>
        </div>
      )}
    </div>
  );
}
