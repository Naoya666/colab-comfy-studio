import { useCallback, useEffect, useState } from 'react';
import { Cloud, Download, Globe } from 'lucide-react';
import {
  apiMessage,
  getModelDownloadPriority,
  MODEL_DOWNLOAD_PRIORITY_EVENT,
  saveModelDownloadPriority,
  type ModelDownloadPriority,
} from '../lib/gpu-api';
import { Card, Segmented } from './ui';
import styles from '../gpu.module.css';

const PRIORITY_LABEL: Record<ModelDownloadPriority, string> = {
  drive_first: '云盘优先',
  external_first: '外链优先',
};

export function ModelDownloadPrioritySettings({ canEdit }: { canEdit: boolean }) {
  const [priority, setPriority] = useState<ModelDownloadPriority>('drive_first');
  const [loaded, setLoaded] = useState(false);
  const [busy, setBusy] = useState(false);
  const [status, setStatus] = useState('');
  const [error, setError] = useState('');

  const load = useCallback(async () => {
    setError('');
    try {
      const data = await getModelDownloadPriority();
      setPriority(data.priority === 'external_first' ? 'external_first' : 'drive_first');
      setLoaded(true);
    } catch (cause) {
      setError(apiMessage(cause));
    }
  }, []);

  useEffect(() => {
    void load();
    const onChanged = (event: Event) => {
      const detail = (event as CustomEvent<ModelDownloadPriority>).detail;
      if (detail === 'drive_first' || detail === 'external_first') {
        setPriority(detail);
        setLoaded(true);
      }
    };
    window.addEventListener(MODEL_DOWNLOAD_PRIORITY_EVENT, onChanged);
    return () => window.removeEventListener(MODEL_DOWNLOAD_PRIORITY_EVENT, onChanged);
  }, [load]);

  async function select(next: ModelDownloadPriority) {
    if (!canEdit || busy || next === priority) return;
    setBusy(true);
    setError('');
    setStatus('');
    try {
      const saved = await saveModelDownloadPriority(next);
      const resolved = saved.priority === 'external_first' ? 'external_first' : 'drive_first';
      setPriority(resolved);
      setLoaded(true);
      setStatus(
        saved.live_synced
          ? `已切换为「${PRIORITY_LABEL[resolved]}」，并热同步至当前运行中的原生实例（对新任务与排队中模型立即生效）。`
          : `已切换为「${PRIORITY_LABEL[resolved]}」，支持热生效（对新任务与排队中模型生效，不中断正在下载的文件）。`,
      );
    } catch (cause) {
      setError(apiMessage(cause));
    } finally {
      setBusy(false);
    }
  }

  return (
    <Card
      icon={<Download size={17} strokeWidth={1.6} aria-hidden />}
      title="模型下载优先级"
      aside={loaded ? <span className="pill solid">{PRIORITY_LABEL[priority]}</span> : undefined}
    >
      <p className="muted small">
        控制 Colab 拉取模型时的优先来源（统一作用于原生 ComfyUI、创作模式与图片反推）。首选来源失败会自动回退至另一来源；已在当前实例本地缓存的模型始终优先命中。
      </p>
      <div className={styles.stack} style={{ gap: 8 }}>
        <Segmented<ModelDownloadPriority>
          ariaLabel="模型下载优先级"
          value={priority}
          onChange={(next) => void select(next)}
          options={[
            {
              value: 'drive_first',
              label: '云盘优先',
              sub: 'Google Drive → 外链回退',
              disabled: !canEdit || busy,
              icon: <Cloud size={15} strokeWidth={1.7} aria-hidden />,
            },
            {
              value: 'external_first',
              label: '外链优先',
              sub: '抱脸 / C站 / 外链 → 云盘回退',
              disabled: !canEdit || busy,
              icon: <Globe size={15} strokeWidth={1.7} aria-hidden />,
            },
          ]}
        />
        <p className="muted small">
          支持热修改，无需重启实例：修改后对新任务和排队中（pending）的模型立即生效，不会强行中断正在传输的单个文件。
        </p>
      </div>
      {status && <p className="status" role="status">{status}</p>}
      {error && <p className="status error" role="alert">{error}</p>}
    </Card>
  );
}
