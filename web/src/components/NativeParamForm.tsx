import { useState } from 'react';
import {
  Check,
  Dices,
  Image as ImageIcon,
  ImagePlus,
  Loader2,
  Shuffle,
  X,
} from 'lucide-react';
import { assetUrl, type GalleryAsset } from '../lib/gpu-api';
import { friendlyHint, friendlyLabel } from '../lib/labels';
import type { NativeFormField } from '../lib/native-create-api';
import { InfoTip } from './ui';
import orgStyles from './WorkflowOrganizer.module.css';
import styles from '../gpu.module.css';

export function NativeParamForm({
  fields,
  values,
  onChange,
  randomizeSeed,
  onRandomizeSeedChange,
  lastUsedSeed,
  disabled = false,
}: {
  fields: NativeFormField[];
  values: Record<string, unknown>;
  onChange: (key: string, value: unknown) => void;
  randomizeSeed?: boolean;
  onRandomizeSeedChange?: (next: boolean) => void;
  lastUsedSeed?: number | null;
  disabled?: boolean;
}) {
  if (!fields.length) return null;

  return (
    <div className={styles.paramList}>
      {fields.map((field) => {
        const val = values[field.key] !== undefined ? values[field.key] : field.default;
        const label = friendlyLabel(field.input_name, field.label || field.input_name);
        const hint = field.tooltip || friendlyHint(field.input_name);
        const hasRange = (field.kind === 'int' || field.kind === 'float')
          && (field.min !== undefined || field.max !== undefined);
        const isPrimarySeed = field.key === 'seed' && field.kind === 'seed';

        if (field.kind === 'bool') {
          return (
            <div className={styles.paramField} key={field.key}>
              <label className={styles.checkRow}>
                <input
                  type="checkbox"
                  disabled={disabled}
                  checked={Boolean(val)}
                  onChange={(e) => onChange(field.key, e.target.checked)}
                />
                <span>{label}</span>
                {field.pinned && <span className={orgStyles.miniBadge}>自定义</span>}
              </label>
              {hint && <span className={styles.hint}>{hint}</span>}
            </div>
          );
        }

        if (field.kind === 'seed') {
          const isRandom = isPrimarySeed ? Boolean(randomizeSeed) : Number(val) < 0;
          return (
            <div className={styles.paramField} key={field.key}>
              <div className={styles.paramLabel}>
                <label htmlFor={`native-param-${field.key}`}>{label}</label>
                <span className={styles.paramLabelRight}>
                  {hint && <InfoTip label={`${label}说明`} text={hint} />}
                </span>
              </div>
              <div className={styles.inlineForm} style={{ flexWrap: 'wrap' }}>
                <input
                  id={`native-param-${field.key}`}
                  type="number"
                  inputMode="numeric"
                  disabled={disabled || (isPrimarySeed && isRandom)}
                  value={isPrimarySeed && isRandom ? -1 : Number(val ?? field.default ?? 0)}
                  onChange={(e) => onChange(field.key, e.target.value === '' ? -1 : Number(e.target.value))}
                />
                {isPrimarySeed && onRandomizeSeedChange ? (
                  <button
                    type="button"
                    className={`button small ${isRandom ? '' : 'secondary'}`}
                    disabled={disabled}
                    title={isRandom ? '当前每次生成自动随机种子，点击改为固定种子' : '当前使用固定种子，点击改为每次随机'}
                    onClick={() => onRandomizeSeedChange(!isRandom)}
                  >
                    <Dices size={14} aria-hidden />
                    {isRandom ? '每次随机' : '固定种子'}
                  </button>
                ) : (
                  <button
                    type="button"
                    className="button secondary small"
                    disabled={disabled}
                    title="填入随机种子"
                    onClick={() => onChange(field.key, Math.floor(Math.random() * 1_000_000_000_000))}
                  >
                    <Shuffle size={14} aria-hidden />随机
                  </button>
                )}
                {isPrimarySeed && lastUsedSeed != null && (
                  <button
                    type="button"
                    className="button secondary small"
                    disabled={disabled}
                    title={`复用上次生成的种子：${lastUsedSeed}`}
                    onClick={() => {
                      onRandomizeSeedChange?.(false);
                      onChange(field.key, lastUsedSeed);
                    }}
                  >
                    上次种子
                  </button>
                )}
              </div>
              <span className={styles.hint}>
                {isPrimarySeed && isRandom
                  ? '每次出图自动生成新种子；切到「固定种子」可锁定复现同一构图。'
                  : '填 -1 表示随机；相同种子与参数可复现相近画面。'}
              </span>
            </div>
          );
        }

        if (field.kind === 'select' && field.options?.length) {
          const currentStr = String(val ?? field.default ?? '');
          const options = field.options.includes(currentStr) || !currentStr
            ? field.options
            : [currentStr, ...field.options];
          return (
            <div className={styles.paramField} key={field.key}>
              <div className={styles.paramLabel}>
                <label htmlFor={`native-param-${field.key}`}>
                  {label}
                  {field.pinned && <span className={orgStyles.miniBadge} style={{ marginLeft: 6 }}>自定义</span>}
                </label>
                {hint && <InfoTip label={`${label}说明`} text={hint} />}
              </div>
              <select
                id={`native-param-${field.key}`}
                disabled={disabled}
                value={currentStr}
                onChange={(e) => onChange(field.key, e.target.value)}
              >
                {options.map((opt) => (
                  <option key={opt} value={opt}>{opt}</option>
                ))}
              </select>
            </div>
          );
        }

        if (field.kind === 'textarea') {
          return (
            <div className={styles.paramField} key={field.key}>
              <div className={styles.paramLabel}>
                <label htmlFor={`native-param-${field.key}`}>
                  {label}
                  {field.pinned && <span className={orgStyles.miniBadge} style={{ marginLeft: 6 }}>自定义</span>}
                </label>
                {hint && <InfoTip label={`${label}说明`} text={hint} />}
              </div>
              <textarea
                id={`native-param-${field.key}`}
                rows={2}
                disabled={disabled}
                value={String(val ?? '')}
                onChange={(e) => onChange(field.key, e.target.value)}
              />
            </div>
          );
        }

        if (field.kind === 'int' || field.kind === 'float') {
          const numVal = val === '' || val == null ? '' : Number(val);
          const showSlider = field.section === 'lora'
            || (field.min !== undefined && field.max !== undefined && (field.max - field.min) <= 150 && field.key !== 'width' && field.key !== 'height');
          return (
            <div className={styles.paramField} key={field.key}>
              <div className={styles.paramLabel}>
                <label htmlFor={`native-param-${field.key}`}>
                  {label}
                  {field.pinned && <span className={orgStyles.miniBadge} style={{ marginLeft: 6 }}>自定义</span>}
                </label>
                <span className={styles.paramLabelRight}>
                  {hasRange && <small className="muted">范围 {field.min ?? 0} ~ {field.max ?? '∞'}</small>}
                  {hint && <InfoTip label={`${label}说明`} text={hint} />}
                </span>
              </div>
              {showSlider ? (
                <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
                  <input
                    type="range"
                    disabled={disabled}
                    min={field.min}
                    max={field.max}
                    step={field.step ?? (field.kind === 'float' ? 0.05 : 1)}
                    value={typeof numVal === 'number' && !Number.isNaN(numVal) ? numVal : Number(field.default ?? field.min ?? 0)}
                    onChange={(e) => onChange(field.key, Number(e.target.value))}
                    style={{ flex: 1, minWidth: 0, minHeight: 'auto', padding: 0, border: 0 }}
                  />
                  <input
                    id={`native-param-${field.key}`}
                    type="number"
                    inputMode="decimal"
                    disabled={disabled}
                    min={field.min}
                    max={field.max}
                    step={field.step ?? (field.kind === 'float' ? 0.05 : 1)}
                    value={numVal}
                    onChange={(e) => onChange(field.key, e.target.value === '' ? '' : Number(e.target.value))}
                    style={{ width: 82, flex: 'none', textAlign: 'center', fontVariantNumeric: 'tabular-nums' }}
                  />
                </div>
              ) : (
                <input
                  id={`native-param-${field.key}`}
                  type="number"
                  inputMode={field.kind === 'int' ? 'numeric' : 'decimal'}
                  disabled={disabled}
                  min={field.min}
                  max={field.max}
                  step={field.step ?? (field.kind === 'float' ? 0.1 : 1)}
                  value={numVal}
                  onChange={(e) => onChange(field.key, e.target.value === '' ? '' : Number(e.target.value))}
                />
              )}
            </div>
          );
        }

        return (
          <div className={styles.paramField} key={field.key}>
            <div className={styles.paramLabel}>
              <label htmlFor={`native-param-${field.key}`}>
                {label}
                {field.pinned && <span className={orgStyles.miniBadge} style={{ marginLeft: 6 }}>自定义</span>}
              </label>
              {hint && <InfoTip label={`${label}说明`} text={hint} />}
            </div>
            <input
              id={`native-param-${field.key}`}
              type="text"
              disabled={disabled}
              value={String(val ?? '')}
              onChange={(e) => onChange(field.key, e.target.value)}
            />
          </div>
        );
      })}
    </div>
  );
}

export function NativeImageFieldsForm({
  fields,
  values,
  uploadedThumbs,
  uploadingFieldKey,
  gallery,
  nativeOnlineReady,
  onUploadFile,
  onPickStudioAsset,
  onClearField,
}: {
  fields: NativeFormField[];
  values: Record<string, unknown>;
  uploadedThumbs: Record<string, string>;
  uploadingFieldKey: string;
  gallery: GalleryAsset[];
  nativeOnlineReady: boolean;
  onUploadFile: (fieldKey: string, file: File) => void;
  onPickStudioAsset: (fieldKey: string, asset: GalleryAsset) => void;
  onClearField: (fieldKey: string) => void;
}) {
  const [openPickerKey, setOpenPickerKey] = useState<string | null>(null);
  const [dragKey, setDragKey] = useState<string | null>(null);

  if (!fields.length) return null;
  const imageAssets = gallery.filter((g) => (g.mime || '').startsWith('image/') && g.local_offloaded !== true);

  return (
    <div className={styles.paramList}>
      {fields.map((f) => {
        const currentVal = String(values[f.key] ?? f.default ?? '');
        const thumb = uploadedThumbs[f.key];
        const busy = uploadingFieldKey === f.key;
        const dragging = dragKey === f.key;
        return (
          <div
            key={f.key}
            className={styles.paramField}
            onDragOver={(e) => {
              e.preventDefault();
              setDragKey(f.key);
            }}
            onDragLeave={() => setDragKey((prev) => (prev === f.key ? null : prev))}
            onDrop={(e) => {
              e.preventDefault();
              setDragKey(null);
              const file = e.dataTransfer.files?.[0];
              if (file && file.type.startsWith('image/')) onUploadFile(f.key, file);
            }}
          >
            <div className={styles.paramLabel}>
              <label>{f.label}</label>
              <span className="muted small">节点 #{f.node_id}</span>
            </div>
            <div
              style={{
                display: 'flex',
                alignItems: 'center',
                gap: 10,
                padding: '9px 10px',
                border: `1px ${dragging ? 'solid var(--text)' : 'dashed var(--line-strong)'}`,
                borderRadius: 'var(--r-md)',
                background: dragging ? 'var(--card-2)' : 'var(--bg)',
                flexWrap: 'wrap',
              }}
            >
              <div
                style={{
                  width: 52,
                  height: 52,
                  borderRadius: 8,
                  overflow: 'hidden',
                  border: '1px solid var(--line)',
                  background: 'var(--card-2)',
                  display: 'grid',
                  placeItems: 'center',
                  flex: 'none',
                }}
              >
                {thumb ? (
                  <img src={thumb} alt="" style={{ width: '100%', height: '100%', objectFit: 'cover', display: 'block' }} />
                ) : (
                  <ImageIcon size={20} className="muted" aria-hidden />
                )}
              </div>
              <div style={{ flex: '1 1 150px', minWidth: 0 }}>
                <div style={{ fontSize: '0.82rem', fontWeight: 500, wordBreak: 'break-all' }}>
                  {currentVal || '未选择参考图（支持拖拽或 Ctrl+V 粘贴）'}
                </div>
                {!nativeOnlineReady && (
                  <span className={styles.hint}>上传新参考图需先启动原生 ComfyUI 实例</span>
                )}
              </div>
              <div className="actions" style={{ gap: 6 }}>
                <label className="button secondary small" style={{ cursor: busy ? 'wait' : 'pointer' }}>
                  {busy ? <Loader2 size={13} className={styles.spin} aria-hidden /> : <ImagePlus size={13} aria-hidden />}
                  上传图片
                  <input
                    type="file"
                    hidden
                    accept="image/png,image/jpeg,image/webp"
                    disabled={busy}
                    onChange={(e) => {
                      const file = e.target.files?.[0];
                      e.target.value = '';
                      if (file) onUploadFile(f.key, file);
                    }}
                  />
                </label>
                {imageAssets.length > 0 && (
                  <button
                    type="button"
                    className="button secondary small"
                    disabled={busy}
                    onClick={() => setOpenPickerKey((prev) => (prev === f.key ? null : f.key))}
                  >
                    从作品库选
                  </button>
                )}
                {thumb && (
                  <button
                    type="button"
                    className="button ghost small"
                    title="重置为工作流默认图"
                    onClick={() => onClearField(f.key)}
                  >
                    <X size={13} aria-hidden />
                  </button>
                )}
              </div>
            </div>
            {openPickerKey === f.key && (
              <div className={styles.refGrid} style={{ marginTop: 4 }}>
                {imageAssets.slice(0, 24).map((asset) => {
                  const active = thumb === assetUrl(asset, true);
                  return (
                    <button
                      key={asset.id}
                      type="button"
                      className={styles.refItem}
                      data-on={active}
                      title={asset.filename || asset.id}
                      onClick={() => {
                        setOpenPickerKey(null);
                        onPickStudioAsset(f.key, asset);
                      }}
                    >
                      <img src={assetUrl(asset, true)} alt="" loading="lazy" />
                      {active && (
                        <span className={styles.refCheck}>
                          <Check size={11} aria-hidden />
                        </span>
                      )}
                    </button>
                  );
                })}
              </div>
            )}
          </div>
        );
      })}
    </div>
  );
}
