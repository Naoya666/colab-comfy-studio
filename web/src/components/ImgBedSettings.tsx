import { useCallback, useEffect, useState } from 'react';
import { Cloud, Plug, Save, Trash2, CheckCircle2 } from 'lucide-react';
import {
  apiMessage,
  getImgBedSettings,
  saveImgBedSettings,
  testImgBedSettings,
  type ImgBedSettings as ImgBedSettingsData,
} from '../lib/gpu-api';
import { formatImgBedFullPath } from '../lib/imgbed';
import { formatDateTime } from '../lib/ui-helpers';
import { Card } from './ui';
import { ConfirmDialog } from './Feedback';
import styles from '../gpu.module.css';

const CHANNEL_OPTIONS = [
  { value: '', label: '默认（跟随图床后台设置 / 自动重试）' },
  { value: 'cfr2', label: 'Cloudflare R2 (cfr2)' },
  { value: 's3', label: 'S3 兼容存储 (s3)' },
  { value: 'telegram', label: 'Telegram (telegram)' },
  { value: 'webdav', label: 'WebDAV (webdav)' },
  { value: 'discord', label: 'Discord (discord)' },
  { value: 'huggingface', label: 'Hugging Face (huggingface)' },
] as const;

export function ImgBedSettings({ canEdit }: { canEdit: boolean }) {
  const [saved, setSaved] = useState<ImgBedSettingsData | null>(null);
  const [baseUrl, setBaseUrl] = useState('');
  const [apiTokenInput, setApiTokenInput] = useState('');
  const [defaultRootFolder, setDefaultRootFolder] = useState('colab-studio');
  const [uploadChannel, setUploadChannel] = useState('');
  const [channelName, setChannelName] = useState('');
  const [serverCompress, setServerCompress] = useState(false);

  const [busy, setBusy] = useState(false);
  const [testing, setTesting] = useState(false);
  const [confirmDisconnect, setConfirmDisconnect] = useState(false);
  const [status, setStatus] = useState('');
  const [error, setError] = useState('');

  const apply = useCallback((cfg: ImgBedSettingsData) => {
    setSaved(cfg);
    setBaseUrl(cfg.base_url || '');
    setApiTokenInput('');
    setDefaultRootFolder(cfg.default_root_folder ?? 'colab-studio');
    setUploadChannel(cfg.upload_channel || '');
    setChannelName(cfg.channel_name || '');
    setServerCompress(Boolean(cfg.server_compress));
  }, []);

  useEffect(() => {
    let alive = true;
    getImgBedSettings()
      .then((cfg) => { if (alive) apply(cfg); })
      .catch((cause) => { if (alive) setError(apiMessage(cause)); });
    return () => { alive = false; };
  }, [apply]);

  const hasToken = Boolean(apiTokenInput.trim()) || Boolean(saved?.api_token_configured);
  const canSaveOrTest = Boolean(baseUrl.trim()) && hasToken;

  async function handleTest() {
    if (!canEdit || testing || !canSaveOrTest) return;
    setTesting(true);
    setError('');
    setStatus('');
    try {
      const res = await testImgBedSettings({
        base_url: baseUrl.trim(),
        ...(apiTokenInput.trim() ? { api_token: apiTokenInput.trim() } : {}),
      });
      setStatus(`连接成功：已连通 ${res.base_url}（检测到 ${res.directory_count ?? 0} 个目录）`);
      if (saved?.configured) {
        setSaved((curr) => (curr ? { ...curr, last_checked: res.checked_at } : curr));
      }
    } catch (cause) {
      setError(apiMessage(cause));
    } finally {
      setTesting(false);
    }
  }

  async function handleSave() {
    if (!canEdit || busy || !canSaveOrTest) return;
    setBusy(true);
    setError('');
    setStatus('');
    try {
      const next = await saveImgBedSettings({
        base_url: baseUrl.trim(),
        ...(apiTokenInput.trim() ? { api_token: apiTokenInput.trim() } : {}),
        default_root_folder: defaultRootFolder.trim(),
        upload_channel: uploadChannel,
        channel_name: channelName.trim(),
        server_compress: serverCompress,
      });
      apply(next);
      setStatus('CloudFlare-ImgBed 图床配置已加密保存。');
    } catch (cause) {
      setError(apiMessage(cause));
    } finally {
      setBusy(false);
    }
  }

  async function handleDisconnect() {
    if (!canEdit || busy) return;
    setBusy(true);
    setError('');
    setStatus('');
    try {
      const next = await saveImgBedSettings({ disconnect: true });
      apply(next);
      setConfirmDisconnect(false);
      setStatus('已断开 CloudFlare-ImgBed 图床配置（已有作品外链记录仍保留）。');
    } catch (cause) {
      setError(apiMessage(cause));
    } finally {
      setBusy(false);
    }
  }

  const rootPreview = formatImgBedFullPath(defaultRootFolder, '');

  return (
    <Card
      icon={<Cloud size={17} strokeWidth={1.6} aria-hidden />}
      title="CloudFlare-ImgBed 图床"
      aside={
        saved?.configured
          ? <span className="pill solid"><CheckCircle2 size={12} aria-hidden />已配置</span>
          : <span className="pill">未配置</span>
      }
    >
      <p className="muted small">
        适配上游最新版 <strong>MarSeventh/CloudFlare-ImgBed</strong>。用于从作品库手动或批量上传图片做云端留存与分享外链，本地原图仍保留在设备中（可随时在「存储与维护」中的「安全空间清理」释放原图并保留缩略图）。
      </p>

      <div className={styles.stack}>
        <label className="field">
          <span>图床站点地址</span>
          <input
            type="url"
            placeholder="https://img.example.com"
            value={baseUrl}
            disabled={!canEdit || busy}
            onChange={(e) => setBaseUrl(e.target.value)}
          />
          <small className="muted">填写你的 CloudFlare-ImgBed 站点根地址（不含 /upload）。</small>
        </label>

        <label className="field">
          <span>
            API Token
            {saved?.api_token_configured && (
              <span className="muted small" style={{ marginLeft: 8 }}>
                已保存：{saved.api_token_hint || '****'}（留空则保持不变）
              </span>
            )}
          </span>
          <input
            type="password"
            autoComplete="new-password"
            placeholder={saved?.api_token_configured ? '留空保持当前已保存的 API Token' : '填写 CloudFlare-ImgBed 后台生成的 API Token'}
            value={apiTokenInput}
            disabled={!canEdit || busy}
            onChange={(e) => setApiTokenInput(e.target.value)}
          />
          <small className="muted">
            在图床后台创建 API Token 时请勾选 <code>upload</code>、<code>list</code>、<code>manage</code>、<code>delete</code> 四项权限，后端将加密保存，不暴露给浏览器。
          </small>
        </label>

        <label className="field">
          <span>默认上传根目录</span>
          <input
            type="text"
            placeholder="colab-studio"
            value={defaultRootFolder}
            disabled={!canEdit || busy}
            onChange={(e) => setDefaultRootFolder(e.target.value)}
          />
          <small className="muted">
            作品详情与批量上传时的只读根目录前缀，当前生效路径：<code>{rootPreview}</code>（例如上传到项目将保存为 <code>{formatImgBedFullPath(defaultRootFolder, '项目名')}</code>）。留空则直接传到图床根目录 <code>/</code>。
          </small>
        </label>

        <details className="foldable">
          <summary>高级上传选项（上传渠道与服务端压缩）</summary>
          <div className={`foldContent ${styles.stack}`}>
            <label className="field">
              <span>上传渠道（uploadChannel，可选）</span>
              <select
                value={uploadChannel}
                disabled={!canEdit || busy}
                onChange={(e) => setUploadChannel(e.target.value)}
              >
                {CHANNEL_OPTIONS.map((opt) => (
                  <option key={opt.value} value={opt.value}>{opt.label}</option>
                ))}
              </select>
              <small className="muted">如在图床配置了 R2 / S3 / WebDAV 等渠道且不希望先走 Telegram，可在此显式指定。</small>
            </label>

            <label className="field">
              <span>指定渠道名称（channelName，可选）</span>
              <input
                type="text"
                placeholder="留空使用该渠道默认配置"
                value={channelName}
                disabled={!canEdit || busy}
                onChange={(e) => setChannelName(e.target.value)}
              />
            </label>

            <label className={styles.checkboxRow}>
              <input
                type="checkbox"
                checked={serverCompress}
                disabled={!canEdit || busy}
                onChange={(e) => setServerCompress(e.target.checked)}
              />
              <span>
                允许图床服务端压缩（<code>serverCompress</code>）
                <small className="muted" style={{ display: 'block' }}>
                  默认关闭，避免图床二次压缩或转码导致原图画质下降及 PNG 工作流元数据丢失。
                </small>
              </span>
            </label>
          </div>
        </details>

        {saved?.last_checked && (
          <p className="muted small">最近连通检测：{formatDateTime(saved.last_checked * 1000)}</p>
        )}

        {error && <p className="status error" role="alert">{error}</p>}
        {status && <p className="status" role="status">{status}</p>}

        {canEdit ? (
          <div className="actions">
            <button
              type="button"
              className="button secondary small"
              disabled={testing || busy || !canSaveOrTest}
              onClick={() => void handleTest()}
            >
              <Plug size={14} aria-hidden />
              {testing ? '测试中…' : '测试连接'}
            </button>
            <button
              type="button"
              className="button small"
              disabled={busy || testing || !canSaveOrTest}
              onClick={() => void handleSave()}
            >
              <Save size={14} aria-hidden />
              {busy ? '保存中…' : '保存配置'}
            </button>
            {saved?.configured && (
              <button
                type="button"
                className="button danger small"
                disabled={busy || testing}
                onClick={() => setConfirmDisconnect(true)}
              >
                <Trash2 size={14} aria-hidden />断开配置
              </button>
            )}
          </div>
        ) : (
          <p className="muted small">仅管理员可修改图床配置。</p>
        )}
      </div>

      <ConfirmDialog
        open={confirmDisconnect}
        title="断开 CloudFlare-ImgBed 图床配置？"
        description="将清除已保存的站点地址与 API Token。不会删除图床上已上传的文件，作品库中已记录的外链也会保留。"
        confirmLabel="确认断开"
        danger
        busy={busy}
        onCancel={() => setConfirmDisconnect(false)}
        onConfirm={() => void handleDisconnect()}
      />
    </Card>
  );
}
