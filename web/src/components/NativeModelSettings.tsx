import { useEffect } from 'react';

export type ModelStorage = {
  model_storage_mode: 'local';
  cache_gb: number;
  cache_max_age_minutes: number;
};

export function NativeModelSettings({ value, onChange }: {
  value: ModelStorage;
  onChange: (value: ModelStorage) => void;
}) {
  useEffect(() => {
    if (value.model_storage_mode !== 'local') {
      onChange({ ...value, model_storage_mode: 'local' });
    }
  }, [value, onChange]);

  return (
    <div className="field">
      <span>模型存储与 Drive 同步</span>
      <p className="muted small">
        本地 SSD 模式（按需 6 路并发下载 + 自动 LRU 空间清理）；工作流、参考图、生成作品与自定义节点通过 Google Drive API v3 自动增量持久化。
      </p>
    </div>
  );
}
