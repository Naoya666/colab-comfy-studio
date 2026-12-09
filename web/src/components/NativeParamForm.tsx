import { useState } from 'react';
import {
  Brush,
  Check,
  Dices,
  Image as ImageIcon,
  ImagePlus,
  Loader2,
  Shuffle,
  X,
} from 'lucide-react';
import { getNativeOutputs, type NativeOutputAsset } from '../lib/gpu-api';
import { friendlyHint, friendlyLabel } from '../lib/labels';
import { buildNativeInputViewUrl, type NativeFormField } from '../lib/native-create-api';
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
  const defaultByKey = new Map<string, unknown>();
  for (const f of fields) defaultByKey.set(f.key, f.default);

  const visibleFields = fields.filter((field) => {
    if (!field.visible_when) return true;
    const depKey = field.visible_when.key;
    const curVal = values[depKey] !== undefined ? values[depKey] : defaultByKey.get(depKey);
    return curVal === field.visible_when.equals;
  });

  if (!visibleFields.length) return null;

  return (
    <div className={styles.paramList}>
      {visibleFields.map((field) => {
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
                  <option key={opt} value={opt}>{field.option_labels?.[opt] || opt}</option>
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
              {field.quick_values && field.quick_values.length > 0 && (
                <div className="actions" style={{ gap: 6, marginTop: 6, flexWrap: 'wrap' }}>
                  {field.quick_values.map((qv) => {
                    const active = typeof numVal === 'number' && Math.abs(numVal - qv) < 1e-4;
                    const chipLabel =
                      field.key === 'upscale_factor' || field.key === 'scale_by'
                        ? `${qv}×`
                        : field.key === 'upscale_max_dimension' || field.key === 'largest_size'
                          ? (qv % 1024 === 0 ? `${qv / 1024}K (${qv})` : `${qv}px`)
                          : field.key === 'target_megapixels'
                            ? `${qv} MP`
                            : field.key === 'seedvr2_temporal_size' || field.key === 'length'
                              ? `${qv} 帧`
                              : field.key === 'seedvr2_tile_size'
                                ? `${qv}px`
                                : String(qv);
                    return (
                      <button
                        key={qv}
                        type="button"
                        className={`button small ${active ? '' : 'secondary'}`}
                        disabled={disabled}
                        onClick={() => onChange(field.key, qv)}
                      >
                        {chipLabel}
                      </button>
                    );
                  })}
                </div>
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

export interface MaskEditorLaunchRequest {
  fieldKey: string;
  baseImageUrl: string;
  existingMaskUrl: string | null;
  exportMode: 'bw_image' | 'alpha';
  title: string;
}

export function NativeImageFieldsForm({
  fields,
  values,
  uploadedThumbs,
  uploadingFieldKey,
  nativeOnlineReady,
  onUploadFile,
  onPickNativeOutput,
  onClearField,
  onOpenMaskEditor,
}: {
  fields: NativeFormField[];
  values: Record<string, unknown>;
  uploadedThumbs: Record<string, string>;
  uploadingFieldKey: string;
  nativeOnlineReady: boolean;
  onUploadFile: (fieldKey: string, file: File) => void;
  onPickNativeOutput: (fieldKey: string, asset: NativeOutputAsset) => void;
  onClearField: (fieldKey: string) => void;
  onOpenMaskEditor?: (req: MaskEditorLaunchRequest) => void;
}) {
  const [openPickerKey, setOpenPickerKey] = useState<string | null>(null);
  const [dragKey, setDragKey] = useState<string | null>(null);
  const [nativeImages, setNativeImages] = useState<NativeOutputAsset[] | null>(null);
  const [loadingNative, setLoadingNative] = useState(false);

  if (!fields.length) return null;

  const resolveFieldPreviewUrl = (fieldKey: string): string | null => {
    if (uploadedThumbs[fieldKey]) return uploadedThumbs[fieldKey];
    if (!nativeOnlineReady) return null;
    const rawVal = String(values[fieldKey] ?? '');
    return buildNativeInputViewUrl(rawVal);
  };

  const fallbackBaseKey = fields.find((item) => item.image_role !== 'mask')?.key || null;

  async function togglePicker(fieldKey: string) {
    if (openPickerKey === fieldKey) {
      setOpenPickerKey(null);
      return;
    }
    setOpenPickerKey(fieldKey);
    if (nativeImages === null && !loadingNative) {
      setLoadingNative(true);
      try {
        const page = await getNativeOutputs({ mediaType: 'image', limit: 24 });
        setNativeImages((page.items || []).filter((item) => (item.mime || '').startsWith('image/')));
      } catch {
        setNativeImages([]);
      } finally {
        setLoadingNative(false);
      }
    }
  }

  return (
    <div className={styles.paramList}>
      {fields.map((f) => {
        const currentVal = String(values[f.key] ?? f.default ?? '');
        const thumb = resolveFieldPreviewUrl(f.key);
        const busy = uploadingFieldKey === f.key;
        const dragging = dragKey === f.key;
        const isMaskSlot = f.image_role === 'mask';
        const isAlphaMaskSlot = f.mask_mode === 'alpha';
        const baseKey = f.base_image_key || fallbackBaseKey;
        const baseImageUrl = isMaskSlot
          ? (baseKey ? resolveFieldPreviewUrl(baseKey) : null)
          : isAlphaMaskSlot
            ? thumb
            : null;
        const canOpenMaskEditor = Boolean(onOpenMaskEditor && (isMaskSlot || isAlphaMaskSlot));
        const hasMaskDrawn = Boolean(isMaskSlot && thumb);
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
              <label>
                {f.label}
                {isMaskSlot && (
                  <span className={orgStyles.miniBadge} style={{ marginLeft: 6 }}>
                    蒙版槽位
                  </span>
                )}
                {isAlphaMaskSlot && (
                  <span className={orgStyles.miniBadge} style={{ marginLeft: 6 }}>
                    支持 Alpha 蒙版
                  </span>
                )}
              </label>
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
                  {currentVal || (isMaskSlot ? '尚未涂抹或上传蒙版' : '未选择参考图（支持拖拽或 Ctrl+V 粘贴）')}
                </div>
                {!nativeOnlineReady ? (
                  <span className={styles.hint}>上传图片或保存涂抹蒙版需先启动原生 ComfyUI 实例</span>
                ) : isMaskSlot && !baseImageUrl ? (
                  <span className={styles.hint}>请先上传或选择待重绘原图，再点击「画笔涂抹蒙版」</span>
                ) : null}
              </div>
              <div className="actions" style={{ gap: 6, flexWrap: 'wrap' }}>
                {canOpenMaskEditor && (
                  <button
                    type="button"
                    className={`button small ${isMaskSlot && !hasMaskDrawn ? '' : 'secondary'}`}
                    disabled={busy || !baseImageUrl || !nativeOnlineReady}
                    title={
                      !nativeOnlineReady
                        ? '请先启动原生 ComfyUI 实例'
                        : !baseImageUrl
                          ? '请先上传待重绘原图'
                          : isAlphaMaskSlot
                            ? '在原图上涂抹局部重绘区域并写入 Alpha 蒙版'
                            : '在原图上用画笔涂抹局部重绘区域，自动导出黑白蒙版'
                    }
                    onClick={() => {
                      if (!baseImageUrl || !onOpenMaskEditor) return;
                      onOpenMaskEditor({
                        fieldKey: f.key,
                        baseImageUrl,
                        existingMaskUrl: isMaskSlot ? thumb : null,
                        exportMode: isAlphaMaskSlot ? 'alpha' : 'bw_image',
                        title: isAlphaMaskSlot ? `编辑 Alpha 重绘蒙版 · ${f.label}` : `画笔涂抹蒙版 · ${f.label}`,
                      });
                    }}
                  >
                    <Brush size={13} aria-hidden />
                    {isAlphaMaskSlot ? '编辑蒙版' : hasMaskDrawn ? '重涂蒙版' : '画笔涂抹蒙版'}
                  </button>
                )}
                <label className="button secondary small" style={{ cursor: busy ? 'wait' : 'pointer' }}>
                  {busy ? <Loader2 size={13} className={styles.spin} aria-hidden /> : <ImagePlus size={13} aria-hidden />}
                  {isMaskSlot ? '上传蒙版' : '上传图片'}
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
                {!isMaskSlot && (
                  <button
                    type="button"
                    className="button secondary small"
                    disabled={busy}
                    onClick={() => void togglePicker(f.key)}
                  >
                    从原生作品选
                  </button>
                )}
                {uploadedThumbs[f.key] && (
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
              loadingNative ? (
                <p className="muted small" style={{ margin: '6px 0 0' }}>正在读取 Google Drive 原生作品…</p>
              ) : (nativeImages || []).length === 0 ? (
                <p className="muted small" style={{ margin: '6px 0 0' }}>原生作品库（Drive）暂无可选图片。</p>
              ) : (
                <div className={styles.refGrid} style={{ marginTop: 4 }}>
                  {(nativeImages || []).slice(0, 24).map((asset) => {
                    const thumbSrc = asset.thumbnail_url || asset.content_url;
                    const active = thumb === thumbSrc;
                    return (
                      <button
                        key={asset.id}
                        type="button"
                        className={styles.refItem}
                        data-on={active}
                        title={asset.filename || asset.id}
                        onClick={() => {
                          setOpenPickerKey(null);
                          onPickNativeOutput(f.key, asset);
                        }}
                      >
                        <img src={thumbSrc} alt="" loading="lazy" />
                        {active && (
                          <span className={styles.refCheck}>
                            <Check size={11} aria-hidden />
                          </span>
                        )}
                      </button>
                    );
                  })}
                </div>
              )
            )}
          </div>
        );
      })}
    </div>
  );
}
