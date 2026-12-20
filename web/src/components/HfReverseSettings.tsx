import { useCallback, useEffect, useState } from 'react';
import { CheckCircle2, Cloud, Plug, RotateCcw, Save } from 'lucide-react';
import { apiMessage } from '../lib/api-client';
import {
  getHfReverseSettings,
  saveHfReverseSettings,
  testHfReverseSettings,
  type HfReverseSettings as HfReverseSettingsData,
} from '../lib/reverse-api';
import { formatDateTime } from '../lib/ui-helpers';
import { Card } from './ui';
import styles from '../gpu.module.css';

export function HfReverseSettings({ canEdit }: { canEdit: boolean }) {
  const [saved, setSaved] = useState<HfReverseSettingsData | null>(null);
  const [spaceUrl, setSpaceUrl] = useState('');
  const [tokenInput, setTokenInput] = useState('');
  const [clearToken, setClearToken] = useState(false);

  const [busy, setBusy] = useState(false);
  const [testing, setTesting] = useState(false);
  const [status, setStatus] = useState('');
  const [error, setError] = useState('');

  const apply = useCallback((cfg: HfReverseSettingsData) => {
    setSaved(cfg);
    setSpaceUrl(cfg.space_url || '');
    setTokenInput('');
    setClearToken(false);
  }, []);

  useEffect(() => {
    let alive = true;
    getHfReverseSettings()
      .then((cfg) => { if (alive) apply(cfg); })
      .catch((cause) => { if (alive) setError(apiMessage(cause)); });
    return () => { alive = false; };
  }, [apply]);

  async function handleTest() {
    if (!canEdit || testing) return;
    setTesting(true);
    setError('');
    setStatus('');
    try {
      const res = await testHfReverseSettings({
        space_url: spaceUrl.trim(),
        ...(tokenInput.trim() ? { hf_token: tokenInput.trim() } : {}),
        ...(clearToken && !tokenInput.trim() ? { clear_token: true } : {}),
      });
      setStatus(`连接成功：已连通 ${res.runtime_url}（检测到 /predict 接口）`);
      if (saved && (saved.space_url || '') === spaceUrl.trim() && !tokenInput.trim() && !clearToken) {
        setSaved((curr) => (curr ? { ...curr, last_checked: res.checked_at } : curr));
      }
    } catch (cause) {
      setError(apiMessage(cause));
    } finally {
      setTesting(false);
    }
  }

  async function handleSave() {
    if (!canEdit || busy) return;
    setBusy(true);
    setError('');
    setStatus('');
    try {
      const next = await saveHfReverseSettings({
        space_url: spaceUrl.trim(),
        ...(tokenInput.trim() ? { hf_token: tokenInput.trim() } : {}),
        ...(clearToken && !tokenInput.trim() ? { clear_token: true } : {}),
      });
      apply(next);
      setStatus(
        next.is_custom_space || next.hf_token_configured
          ? 'Hugging Face Space 云端反推配置已加密保存。'
          : '已切换为官方默认 SmilingWolf/wd-tagger（免配置开箱即用）。',
      );
    } catch (cause) {
      setError(apiMessage(cause));
    } finally {
      setBusy(false);
    }
  }

  async function handleReset() {
    if (!canEdit || busy) return;
    setBusy(true);
    setError('');
    setStatus('');
    try {
      const next = await saveHfReverseSettings({ reset_defaults: true });
      apply(next);
      setStatus('已恢复官方默认 SmilingWolf/wd-tagger 并清除已保存的 HF Token。');
    } catch (cause) {
      setError(apiMessage(cause));
    } finally {
      setBusy(false);
    }
  }

  const hasCustomOrToken = Boolean(saved?.is_custom_space || saved?.hf_token_configured);
  const targetChanged = Boolean(
    saved
    && (spaceUrl.trim() || saved.default_space_url) !== (saved.space_url || saved.default_space_url),
  );

  return (
    <Card
      icon={<Cloud size={17} strokeWidth={1.6} aria-hidden />}
      title="Hugging Face Space 云端反推（WD14）"
      aside={
        saved?.is_custom_space
          ? <span className="pill solid"><CheckCircle2 size={12} aria-hidden />自定义 Space</span>
          : <span className="pill">官方默认 · 开箱即用</span>
      }
    >
      <p className="muted small">
        用于图片反推页的「云端免费（HF Space）」模式，无需开启 Colab CPU 即可运行 WD14 v3 标签反推（0 CU）。默认直接使用官方{' '}
        <strong>SmilingWolf/wd-tagger</strong>；如遇高峰排队或使用私有 Duplicate Space，可在此填写自定义 Space 地址与可选 HF Token。
      </p>

      <div className={styles.stack}>
        <label className="field">
          Space 地址（留空即使用官方默认）
          <input
            type="text"
            placeholder={saved?.default_space_url || 'https://huggingface.co/spaces/SmilingWolf/wd-tagger'}
            value={spaceUrl}
            disabled={!canEdit || busy}
            onChange={(e) => setSpaceUrl(e.target.value)}
          />
          <small className="muted">
            支持填写 <code>owner/space</code>、<code>https://huggingface.co/spaces/owner/space</code> 或直连 <code>https://*.hf.space</code>。
            当前生效：<code>{spaceUrl.trim() || saved?.default_space_url || 'https://huggingface.co/spaces/SmilingWolf/wd-tagger'}</code>
          </small>
        </label>

        <label className="field">
          HF Token（选填，后端加密存储）
          <input
            type="password"
            autoComplete="new-password"
            placeholder={
              saved?.hf_token_configured
                ? (
                  targetChanged
                    ? '已变更 Space 地址：请重新填写目标 Token，或勾选下方清除旧 Token'
                    : `已配置（${saved.hf_token_hint || '****'}），留空保持不变`
                )
                : 'hf_...（访问私有 Space 或缓解限流时选填）'
            }
            value={tokenInput}
            disabled={!canEdit || busy}
            onChange={(e) => {
              setTokenInput(e.target.value);
              if (e.target.value.trim()) setClearToken(false);
            }}
          />
          {saved?.hf_token_configured && !tokenInput.trim() && (
            <label className={styles.checkRow}>
              <input
                type="checkbox"
                checked={clearToken}
                disabled={!canEdit || busy}
                onChange={(e) => setClearToken(e.target.checked)}
              />
              保存时清除已存储的 HF Token
            </label>
          )}
        </label>

        {saved?.last_checked && (
          <p className="muted small">最近连通性测试：{formatDateTime(saved.last_checked)}</p>
        )}

        {error && <p role="alert" className="status error">{error}</p>}
        {status && <p role="status" className="status ok">{status}</p>}

        <div className={styles.reverseActions}>
          <button
            type="button"
            className="button secondary small"
            disabled={!canEdit || testing || busy}
            onClick={() => void handleTest()}
          >
            <Plug size={14} aria-hidden />
            {testing ? '正在测试…' : '测试连接'}
          </button>
          <button
            type="button"
            className="button small"
            disabled={!canEdit || busy || testing}
            onClick={() => void handleSave()}
          >
            <Save size={14} aria-hidden />
            {busy ? '正在保存…' : '保存配置'}
          </button>
          {hasCustomOrToken && (
            <button
              type="button"
              className="button ghost small"
              disabled={!canEdit || busy || testing}
              onClick={() => void handleReset()}
            >
              <RotateCcw size={14} aria-hidden />
              恢复官方默认
            </button>
          )}
        </div>
      </div>
    </Card>
  );
}
