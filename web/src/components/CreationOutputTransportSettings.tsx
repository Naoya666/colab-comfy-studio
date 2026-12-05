import { useCallback, useEffect, useState } from 'react';
import { FileImage, Lock, ShieldCheck } from 'lucide-react';
import {
  apiMessage,
  CREATION_OUTPUT_TRANSPORT_EVENT,
  getCreationOutputTransport,
  saveCreationOutputTransport,
  type CreationOutputTransportMode,
} from '../lib/gpu-api';
import { Card, Segmented } from './ui';
import styles from '../gpu.module.css';

const MODE_LABEL: Record<CreationOutputTransportMode, string> = {
  binary: '二进制传输',
  e2ee: '端到端加密',
};

export function CreationOutputTransportSettings({ canEdit }: { canEdit: boolean }) {
  const [mode, setMode] = useState<CreationOutputTransportMode>('binary');
  const [e2eeAvailable, setE2eeAvailable] = useState(true);
  const [driveStorageEnabled, setDriveStorageEnabled] = useState(false);
  const [loaded, setLoaded] = useState(false);
  const [busy, setBusy] = useState(false);
  const [status, setStatus] = useState('');
  const [error, setError] = useState('');

  const load = useCallback(async () => {
    setError('');
    try {
      const data = await getCreationOutputTransport();
      setMode(data.mode === 'e2ee' ? 'e2ee' : 'binary');
      setE2eeAvailable(data.e2ee_available !== false);
      setDriveStorageEnabled(Boolean(data.drive_storage_enabled));
      setLoaded(true);
    } catch (cause) {
      setError(apiMessage(cause));
    }
  }, []);

  useEffect(() => {
    void load();
    const onChanged = (event: Event) => {
      const detail = (event as CustomEvent<CreationOutputTransportMode>).detail;
      if (detail === 'binary' || detail === 'e2ee') {
        setMode(detail);
        setLoaded(true);
      }
    };
    window.addEventListener(CREATION_OUTPUT_TRANSPORT_EVENT, onChanged);
    return () => window.removeEventListener(CREATION_OUTPUT_TRANSPORT_EVENT, onChanged);
  }, [load]);

  async function select(next: CreationOutputTransportMode) {
    if (!canEdit || busy || next === mode) return;
    if (next === 'e2ee' && !e2eeAvailable) return;
    setBusy(true);
    setError('');
    setStatus('');
    try {
      const saved = await saveCreationOutputTransport(next);
      const resolved: CreationOutputTransportMode = saved.mode === 'e2ee' ? 'e2ee' : 'binary';
      setMode(resolved);
      setE2eeAvailable(saved.e2ee_available !== false);
      setDriveStorageEnabled(Boolean(saved.drive_storage_enabled));
      setLoaded(true);
      setStatus(
        resolved === 'e2ee'
          ? '已切换为「端到端加密传输」，新启动的创作任务将在 Colab 侧使用 X25519 + AES-256-GCM 加密后回传至 VPS 解密。'
          : '已切换为「二进制传输（默认）」，新启动的创作任务将恢复原有传输方式。',
      );
    } catch (cause) {
      setError(apiMessage(cause));
    } finally {
      setBusy(false);
    }
  }

  return (
    <Card
      icon={<ShieldCheck size={17} strokeWidth={1.6} aria-hidden />}
      title="创作模式出图传输"
      aside={loaded ? <span className="pill solid">{MODE_LABEL[mode]}</span> : undefined}
    >
      <p className="muted small">
        控制创作模式（含批量任务与 Creation API）从 Colab 实例回传生成图片/视频到 VPS 的传输方式。修改后对新启动的任务立即生效，不影响正在运行的任务。
      </p>
      <div className={styles.stack} style={{ gap: 8 }}>
        <Segmented<CreationOutputTransportMode>
          ariaLabel="创作模式出图传输方式"
          value={mode}
          onChange={(next) => void select(next)}
          options={[
            {
              value: 'binary',
              label: '二进制传输（默认）',
              sub: '原有分块直传 · 经 TLS 通道',
              disabled: !canEdit || busy,
              icon: <FileImage size={15} strokeWidth={1.7} aria-hidden />,
            },
            {
              value: 'e2ee',
              label: '端到端加密传输',
              sub: 'Colab 加密 → VPS 解密 · X25519 + AES-256-GCM',
              disabled: !canEdit || busy || !e2eeAvailable,
              icon: <Lock size={15} strokeWidth={1.7} aria-hidden />,
            },
          ]}
        />
        {!e2eeAvailable && (
          <p className="status error" role="alert">
            当前服务端未配置 ENCRYPTION_KEY 或加密依赖不可用，暂无法启用端到端加密传输。
          </p>
        )}
        {mode === 'e2ee' && driveStorageEnabled && (
          <p className="muted small">
            提示：当前已开启 Google Drive 云端备份（GPU_STORAGE=drive）。端到端加密仅保护 Colab → VPS 传输阶段，图片在 VPS 解密入库后仍会明文上传至 Drive。
          </p>
        )}
        <p className="muted small">
          端到端加密会为每次执行生成独立的 X25519 密钥对：仅将公钥下发至 Colab，加密完成后立即清除 Colab 临时明文；私钥仅存于 VPS 并在解密校验后自动销毁。原生 ComfyUI 如需端到端加密，请直接使用 Native SSH 模式。
        </p>
      </div>
      {status && <p className="status" role="status">{status}</p>}
      {error && <p className="status error" role="alert">{error}</p>}
    </Card>
  );
}
