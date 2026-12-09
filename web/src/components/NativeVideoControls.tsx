import { useState } from 'react';
import {
  ArrowDown,
  ArrowUp,
  Check,
  Film,
  Image as ImageIcon,
  ImagePlus,
  Loader2,
  Play,
  Sparkles,
  Upload,
  X,
} from 'lucide-react';
import { getNativeOutputs, type NativeOutputAsset } from '../lib/gpu-api';
import {
  H3_CONTINUE_FRAME_OPTIONS,
  H3_DURATIONS,
  H3_RESOLUTIONS,
  SEEDVR2_VIDEO_PROFILES,
  VIDEO_CRF_OPTIONS,
  alignH3Length,
  computeH3KeyframeIndices,
  h3KeyframeRole,
  h3ResolutionForOrientation,
  h3TimingForSeconds,
  moveListItem,
  type H3KeyframeDraft,
  type H3Mode,
  type SeedVR2VideoProfilePreset,
} from '../lib/h3-video';
import {
  buildNativeInputViewUrl,
  type NativeFormField,
} from '../lib/native-create-api';
import orgStyles from './WorkflowOrganizer.module.css';
import styles from '../gpu.module.css';

export function NativeVideoFieldsForm({
  fields,
  values,
  uploadedPreviews,
  uploadingFieldKey,
  nativeOnlineReady,
  onUploadFile,
  onPickNativeOutput,
  onClearField,
}: {
  fields: NativeFormField[];
  values: Record<string, unknown>;
  uploadedPreviews: Record<string, string>;
  uploadingFieldKey: string;
  nativeOnlineReady: boolean;
  onUploadFile: (fieldKey: string, file: File) => void;
  onPickNativeOutput: (fieldKey: string, asset: NativeOutputAsset) => void;
  onClearField: (fieldKey: string) => void;
}) {
  const [openPickerKey, setOpenPickerKey] = useState<string | null>(null);
  const [dragKey, setDragKey] = useState<string | null>(null);
  const [nativeVideos, setNativeVideos] = useState<NativeOutputAsset[] | null>(null);
  const [loadingNative, setLoadingNative] = useState(false);

  if (!fields.length) return null;

  const resolveVideoPreviewUrl = (fieldKey: string): string | null => {
    if (uploadedPreviews[fieldKey]) return uploadedPreviews[fieldKey];
    if (!nativeOnlineReady) return null;
    return buildNativeInputViewUrl(String(values[fieldKey] ?? ''));
  };

  async function togglePicker(fieldKey: string) {
    if (openPickerKey === fieldKey) {
      setOpenPickerKey(null);
      return;
    }
    setOpenPickerKey(fieldKey);
    if (nativeVideos === null && !loadingNative) {
      setLoadingNative(true);
      try {
        const page = await getNativeOutputs({ mediaType: 'video', limit: 24 });
        setNativeVideos((page.items || []).filter((item) => (item.mime || '').startsWith('video/')));
      } catch {
        setNativeVideos([]);
      } finally {
        setLoadingNative(false);
      }
    }
  }

  return (
    <div className={styles.paramList}>
      {fields.map((f) => {
        const currentVal = String(values[f.key] ?? f.default ?? '');
        const previewUrl = resolveVideoPreviewUrl(f.key);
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
              if (file && (file.type.startsWith('video/') || /\.(mp4|webm|mov|mkv)$/i.test(file.name))) {
                onUploadFile(f.key, file);
              }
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
                padding: '10px 12px',
                border: `1px ${dragging ? 'solid var(--text)' : 'dashed var(--line-strong)'}`,
                borderRadius: 'var(--r-md)',
                background: dragging ? 'var(--card-2)' : 'var(--bg)',
                flexWrap: 'wrap',
              }}
            >
              <div
                style={{
                  width: 84,
                  height: 54,
                  borderRadius: 8,
                  overflow: 'hidden',
                  border: '1px solid var(--line)',
                  background: 'var(--card-2)',
                  display: 'grid',
                  placeItems: 'center',
                  flex: 'none',
                }}
              >
                {previewUrl ? (
                  <video
                    src={previewUrl}
                    muted
                    playsInline
                    preload="metadata"
                    style={{ width: '100%', height: '100%', objectFit: 'cover', display: 'block' }}
                  />
                ) : (
                  <Film size={20} className="muted" aria-hidden />
                )}
              </div>
              <div style={{ flex: '1 1 160px', minWidth: 0 }}>
                <div style={{ fontSize: '0.82rem', fontWeight: 500, wordBreak: 'break-all' }}>
                  {currentVal || '未选择源视频（支持 MP4 / WebM / MOV / MKV 拖拽）'}
                </div>
                {!nativeOnlineReady ? (
                  <span className={styles.hint}>上传源视频需先启动原生 ComfyUI 实例</span>
                ) : (
                  <span className={styles.hint}>支持本地上传（≤128 MiB）或直接从原生作品库选取已生成的视频</span>
                )}
              </div>
              <div className="actions" style={{ gap: 6, flexWrap: 'wrap' }}>
                <label className="button secondary small" style={{ cursor: busy ? 'wait' : 'pointer' }}>
                  {busy ? <Loader2 size={13} className={styles.spin} aria-hidden /> : <Upload size={13} aria-hidden />}
                  上传视频
                  <input
                    type="file"
                    hidden
                    accept="video/mp4,video/webm,video/quicktime,video/x-matroska,.mp4,.webm,.mov,.mkv"
                    disabled={busy}
                    onChange={(e) => {
                      const file = e.target.files?.[0];
                      e.target.value = '';
                      if (file) onUploadFile(f.key, file);
                    }}
                  />
                </label>
                <button
                  type="button"
                  className="button secondary small"
                  disabled={busy}
                  onClick={() => void togglePicker(f.key)}
                >
                  从原生作品选
                </button>
                {uploadedPreviews[f.key] && (
                  <button
                    type="button"
                    className="button ghost small"
                    title="重置为默认视频"
                    onClick={() => onClearField(f.key)}
                  >
                    <X size={13} aria-hidden />
                  </button>
                )}
              </div>
            </div>
            {previewUrl && (
              <video
                src={previewUrl}
                controls
                playsInline
                preload="metadata"
                style={{
                  width: '100%',
                  maxHeight: 220,
                  borderRadius: 'var(--r-md)',
                  border: '1px solid var(--line)',
                  background: '#000',
                  marginTop: 6,
                }}
              />
            )}
            {openPickerKey === f.key && (
              loadingNative ? (
                <p className="muted small" style={{ margin: '6px 0 0' }}>正在读取 Google Drive 原生视频作品…</p>
              ) : (nativeVideos || []).length === 0 ? (
                <p className="muted small" style={{ margin: '6px 0 0' }}>原生作品库（Drive）暂无可选视频。</p>
              ) : (
                <div className={styles.refGrid} style={{ marginTop: 6 }}>
                  {(nativeVideos || []).slice(0, 24).map((asset) => {
                    const active = previewUrl === asset.content_url;
                    const thumbSrc = asset.thumbnail_url;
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
                        {thumbSrc ? (
                          <img src={thumbSrc} alt="" loading="lazy" />
                        ) : (
                          <video src={asset.content_url} preload="metadata" muted playsInline />
                        )}
                        <span
                          style={{
                            position: 'absolute',
                            left: 4,
                            bottom: 4,
                            display: 'inline-flex',
                            alignItems: 'center',
                            gap: 2,
                            padding: '1px 5px',
                            borderRadius: 999,
                            background: 'rgba(0,0,0,0.68)',
                            color: '#fff',
                            fontSize: '0.68rem',
                          }}
                        >
                          <Play size={9} aria-hidden />
                          视频
                        </span>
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

export function NativeH3MediaPanel({
  mode,
  length,
  continueFrames,
  maxItems,
  keyframes,
  refImages,
  thumbByRemoteName,
  uploading,
  nativeOnlineReady,
  onUploadFile,
  onPickNativeAsset,
  onChangeKeyframes,
  onChangeRefImages,
  onInsertPictureToken,
}: {
  mode: H3Mode;
  length: number;
  continueFrames: number;
  maxItems: number;
  keyframes: H3KeyframeDraft[];
  refImages: string[];
  thumbByRemoteName: Record<string, string>;
  uploading: boolean;
  nativeOnlineReady: boolean;
  onUploadFile: (file: File) => Promise<string | null>;
  onPickNativeAsset: (asset: NativeOutputAsset) => Promise<string | null>;
  onChangeKeyframes: (next: H3KeyframeDraft[] | ((prev: H3KeyframeDraft[]) => H3KeyframeDraft[])) => void;
  onChangeRefImages: (next: string[] | ((prev: string[]) => string[])) => void;
  onInsertPictureToken?: (token: string) => void;
}) {
  const [pickerOpen, setPickerOpen] = useState(false);
  const [dragging, setDragging] = useState(false);
  const [nativeImages, setNativeImages] = useState<NativeOutputAsset[] | null>(null);
  const [loadingNative, setLoadingNative] = useState(false);
  const [editingFrameDraft, setEditingFrameDraft] = useState<{ idx: number; image: string; value: string } | null>(null);

  const isRefMode = mode === 'ref';
  const isContinueMode = mode === 'continue';
  const safeLength = alignH3Length(length);
  const currentCount = isRefMode ? refImages.length : keyframes.length;
  const canAddMore = currentCount < maxItems;

  const computedIndices = isRefMode
    ? []
    : computeH3KeyframeIndices(keyframes.length, safeLength, {
        continueMode: isContinueMode,
        continueFrames,
        customFrames: keyframes.some((k) => k.frame_idx != null) ? keyframes.map((k) => k.frame_idx) : null,
      });

  const resolvePreview = (name: string): string | null => {
    if (thumbByRemoteName[name]) return thumbByRemoteName[name];
    if (!nativeOnlineReady) return null;
    return buildNativeInputViewUrl(name);
  };

  async function togglePicker() {
    if (pickerOpen) {
      setPickerOpen(false);
      return;
    }
    setPickerOpen(true);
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

  async function handleAddFiles(fileList: FileList | File[]) {
    const files = Array.from(fileList).filter((f) => f.type.startsWith('image/'));
    if (!files.length) return;
    const room = Math.max(0, maxItems - currentCount);
    const slice = files.slice(0, room);
    if (!slice.length) return;

    const uploadedNames: string[] = [];
    for (const file of slice) {
      const name = await onUploadFile(file);
      if (name) uploadedNames.push(name);
    }
    if (!uploadedNames.length) return;

    if (isRefMode) {
      onChangeRefImages((prev) => [...prev, ...uploadedNames].slice(0, maxItems));
    } else {
      onChangeKeyframes((prev) => [
        ...prev,
        ...uploadedNames.map((img) => ({ image: img, frame_idx: null })),
      ].slice(0, maxItems));
    }
  }

  async function handlePickAsset(asset: NativeOutputAsset) {
    if (!canAddMore) return;
    const name = await onPickNativeAsset(asset);
    if (!name) return;
    if (isRefMode) {
      onChangeRefImages((prev) => [...prev, name].slice(0, maxItems));
    } else {
      onChangeKeyframes((prev) => [...prev, { image: name, frame_idx: null }].slice(0, maxItems));
    }
  }

  function commitFrameDraft(idx: number, raw: string, minFrame: number, maxFrame: number) {
    setEditingFrameDraft((curr) => (curr?.idx === idx ? null : curr));
    const trimmed = raw.trim();
    if (trimmed === '') {
      onChangeKeyframes((prev) =>
        prev.map((item, i) => (i === idx ? { ...item, frame_idx: null } : item)),
      );
      return;
    }
    const parsed = Number(trimmed);
    const nextVal = Number.isFinite(parsed)
      ? Math.max(minFrame, Math.min(maxFrame, Math.round(parsed)))
      : null;
    onChangeKeyframes((prev) =>
      prev.map((item, i) => (i === idx ? { ...item, frame_idx: nextVal } : item)),
    );
  }

  const helperText = isRefMode
    ? '支持 1~9 张参考图，按顺序对应提示词中的 <Picture 1> ~ <Picture 9>（点击徽标可快速插入提示词）。'
    : isContinueMode
      ? `可选追加 0~${maxItems} 张目标关键帧/尾帧引导后半段走向；留空则完全按上一段视频尾段惯性自由续写。`
      : '上传 1 张 = 纯首帧 I2V；2 张 = 首尾帧平滑过渡；3~9 张 = 自动沿时间轴插入 MiniMaxH3AddGuide 锚定（支持手工改帧号）。';

  return (
    <div
      className={styles.paramList}
      onDragOver={(e) => {
        e.preventDefault();
        setDragging(true);
      }}
      onDragLeave={() => setDragging(false)}
      onDrop={(e) => {
        e.preventDefault();
        setDragging(false);
        if (e.dataTransfer.files?.length) void handleAddFiles(e.dataTransfer.files);
      }}
    >
      <p className="muted small" style={{ margin: 0 }}>{helperText}</p>

      {currentCount > 0 && (
        <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
          {isRefMode
            ? refImages.map((imgName, idx) => {
                const thumb = resolvePreview(imgName);
                const token = `<Picture ${idx + 1}>`;
                return (
                  <div
                    key={`${imgName}-${idx}`}
                    style={{
                      display: 'flex',
                      alignItems: 'center',
                      gap: 10,
                      padding: '8px 10px',
                      border: '1px solid var(--line)',
                      borderRadius: 'var(--r-md)',
                      background: 'var(--bg)',
                      flexWrap: 'wrap',
                    }}
                  >
                    <div
                      style={{
                        width: 48,
                        height: 48,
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
                        <img src={thumb} alt="" style={{ width: '100%', height: '100%', objectFit: 'cover' }} />
                      ) : (
                        <ImageIcon size={18} className="muted" aria-hidden />
                      )}
                    </div>
                    <div style={{ flex: '1 1 140px', minWidth: 0 }}>
                      <div style={{ display: 'flex', alignItems: 'center', gap: 6, flexWrap: 'wrap' }}>
                        <button
                          type="button"
                          className="button secondary small"
                          style={{ padding: '2px 7px', minHeight: 'auto', fontSize: '0.74rem' }}
                          title={`将 ${token} 插入正向提示词`}
                          onClick={() => onInsertPictureToken?.(token)}
                        >
                          {token}
                        </button>
                        <span className="muted small" style={{ wordBreak: 'break-all' }}>{imgName}</span>
                      </div>
                    </div>
                    <div className="actions" style={{ gap: 4 }}>
                      <button
                        type="button"
                        className="button ghost small"
                        disabled={idx === 0}
                        title="上移"
                        onClick={() => onChangeRefImages((prev) => moveListItem(prev, idx, -1))}
                      >
                        <ArrowUp size={13} aria-hidden />
                      </button>
                      <button
                        type="button"
                        className="button ghost small"
                        disabled={idx === refImages.length - 1}
                        title="下移"
                        onClick={() => onChangeRefImages((prev) => moveListItem(prev, idx, 1))}
                      >
                        <ArrowDown size={13} aria-hidden />
                      </button>
                      <button
                        type="button"
                        className="button ghost small"
                        title="移除"
                        onClick={() => onChangeRefImages((prev) => prev.filter((_, i) => i !== idx))}
                      >
                        <X size={13} aria-hidden />
                      </button>
                    </div>
                  </div>
                );
              })
            : keyframes.map((kf, idx) => {
                const thumb = resolvePreview(kf.image);
                const resolvedFrame = computedIndices[idx] ?? 0;
                const role = h3KeyframeRole(resolvedFrame, safeLength, isContinueMode);
                const minFrame = isContinueMode ? Math.min(safeLength - 1, Math.max(1, continueFrames)) : 0;
                return (
                  <div
                    key={`${kf.image}-${idx}`}
                    style={{
                      display: 'flex',
                      alignItems: 'center',
                      gap: 10,
                      padding: '8px 10px',
                      border: '1px solid var(--line)',
                      borderRadius: 'var(--r-md)',
                      background: 'var(--bg)',
                      flexWrap: 'wrap',
                    }}
                  >
                    <div
                      style={{
                        width: 48,
                        height: 48,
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
                        <img src={thumb} alt="" style={{ width: '100%', height: '100%', objectFit: 'cover' }} />
                      ) : (
                        <ImageIcon size={18} className="muted" aria-hidden />
                      )}
                    </div>
                    <div style={{ flex: '1 1 150px', minWidth: 0 }}>
                      <div style={{ display: 'flex', alignItems: 'center', gap: 6, flexWrap: 'wrap' }}>
                        <span className={orgStyles.miniBadge}>{role}</span>
                        <span className="muted small">第 {resolvedFrame} 帧（{(resolvedFrame / 24).toFixed(2)}s）</span>
                      </div>
                      <div className="muted small" style={{ wordBreak: 'break-all', marginTop: 2 }}>{kf.image}</div>
                    </div>
                    <label
                      style={{
                        display: 'inline-flex',
                        alignItems: 'center',
                        gap: 4,
                        fontSize: '0.75rem',
                        color: 'var(--muted)',
                      }}
                      title={`可选手动指定锚定帧号（范围 ${minFrame} ~ ${safeLength - 1}），留空自动均分`}
                    >
                      <span>帧号</span>
                      <input
                        type="number"
                        inputMode="numeric"
                        min={minFrame}
                        max={safeLength - 1}
                        placeholder={String(resolvedFrame)}
                        value={
                          editingFrameDraft && editingFrameDraft.idx === idx && editingFrameDraft.image === kf.image
                            ? editingFrameDraft.value
                            : (kf.frame_idx ?? '')
                        }
                        onFocus={() => {
                          setEditingFrameDraft({
                            idx,
                            image: kf.image,
                            value: kf.frame_idx == null ? '' : String(kf.frame_idx),
                          });
                        }}
                        onChange={(e) => {
                          const raw = e.target.value;
                          setEditingFrameDraft({ idx, image: kf.image, value: raw });
                          const trimmed = raw.trim();
                          if (trimmed === '') {
                            onChangeKeyframes((prev) =>
                              prev.map((item, i) => (i === idx ? { ...item, frame_idx: null } : item)),
                            );
                            return;
                          }
                          const parsed = Number(trimmed);
                          if (Number.isFinite(parsed)) {
                            const rounded = Math.round(parsed);
                            if (rounded >= minFrame && rounded <= safeLength - 1) {
                              onChangeKeyframes((prev) =>
                                prev.map((item, i) => (i === idx ? { ...item, frame_idx: rounded } : item)),
                              );
                            }
                          }
                        }}
                        onBlur={(e) => commitFrameDraft(idx, e.currentTarget.value, minFrame, safeLength - 1)}
                        onKeyDown={(e) => {
                          if (e.key === 'Enter') {
                            e.preventDefault();
                            commitFrameDraft(idx, e.currentTarget.value, minFrame, safeLength - 1);
                            e.currentTarget.blur();
                          } else if (e.key === 'Escape') {
                            setEditingFrameDraft(null);
                            e.currentTarget.blur();
                          }
                        }}
                        style={{ width: 66, padding: '4px 6px', minHeight: 'auto', textAlign: 'center' }}
                      />
                    </label>
                    <div className="actions" style={{ gap: 4 }}>
                      <button
                        type="button"
                        className="button ghost small"
                        disabled={idx === 0}
                        title="上移"
                        onClick={() => {
                          setEditingFrameDraft(null);
                          onChangeKeyframes((prev) => moveListItem(prev, idx, -1));
                        }}
                      >
                        <ArrowUp size={13} aria-hidden />
                      </button>
                      <button
                        type="button"
                        className="button ghost small"
                        disabled={idx === keyframes.length - 1}
                        title="下移"
                        onClick={() => {
                          setEditingFrameDraft(null);
                          onChangeKeyframes((prev) => moveListItem(prev, idx, 1));
                        }}
                      >
                        <ArrowDown size={13} aria-hidden />
                      </button>
                      <button
                        type="button"
                        className="button ghost small"
                        title="移除"
                        onClick={() => {
                          setEditingFrameDraft(null);
                          onChangeKeyframes((prev) => prev.filter((_, i) => i !== idx));
                        }}
                      >
                        <X size={13} aria-hidden />
                      </button>
                    </div>
                  </div>
                );
              })}
        </div>
      )}

      <div
        style={{
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'space-between',
          gap: 8,
          padding: '10px 12px',
          border: `1px ${dragging ? 'solid var(--text)' : 'dashed var(--line-strong)'}`,
          borderRadius: 'var(--r-md)',
          background: dragging ? 'var(--card-2)' : 'var(--bg)',
          flexWrap: 'wrap',
        }}
      >
        <span className="muted small">
          已选 {currentCount} / {maxItems} 张
          {!nativeOnlineReady ? '（上传图片需先启动原生 ComfyUI 实例）' : ' · 支持多选拖拽或 Ctrl+V 粘贴'}
        </span>
        <div className="actions" style={{ gap: 6, flexWrap: 'wrap' }}>
          <label
            className="button secondary small"
            style={{ cursor: uploading || !canAddMore ? 'not-allowed' : 'pointer', opacity: canAddMore ? 1 : 0.55 }}
          >
            {uploading ? <Loader2 size={13} className={styles.spin} aria-hidden /> : <ImagePlus size={13} aria-hidden />}
            {isRefMode ? '添加参考图' : '添加关键帧'}
            <input
              type="file"
              hidden
              multiple
              accept="image/png,image/jpeg,image/webp"
              disabled={uploading || !canAddMore}
              onChange={(e) => {
                if (e.target.files?.length) void handleAddFiles(e.target.files);
                e.target.value = '';
              }}
            />
          </label>
          <button
            type="button"
            className="button secondary small"
            disabled={uploading || !canAddMore}
            onClick={() => void togglePicker()}
          >
            从原生作品选
          </button>
        </div>
      </div>

      {pickerOpen && (
        loadingNative ? (
          <p className="muted small" style={{ margin: '4px 0 0' }}>正在读取 Google Drive 原生作品…</p>
        ) : (nativeImages || []).length === 0 ? (
          <p className="muted small" style={{ margin: '4px 0 0' }}>原生作品库（Drive）暂无可选图片。</p>
        ) : (
          <div className={styles.refGrid} style={{ marginTop: 4 }}>
            {(nativeImages || []).slice(0, 24).map((asset) => {
              const thumbSrc = asset.thumbnail_url || asset.content_url;
              return (
                <button
                  key={asset.id}
                  type="button"
                  className={styles.refItem}
                  disabled={!canAddMore || uploading}
                  title={`添加到列表：${asset.filename || asset.id}`}
                  onClick={() => void handlePickAsset(asset)}
                >
                  <img src={thumbSrc} alt="" loading="lazy" />
                </button>
              );
            })}
          </div>
        )
      )}
    </div>
  );
}

export function NativeH3VideoConfigSection({
  mode,
  width,
  height,
  length,
  continueFrames,
  videoCrf,
  hasSaveVideo,
  onChangeWidthHeight,
  onChangeLength,
  onChangeContinueFrames,
  onChangeVideoCrf,
}: {
  mode: H3Mode;
  width: number;
  height: number;
  length: number;
  continueFrames: string;
  videoCrf: string;
  hasSaveVideo: boolean;
  onChangeWidthHeight: (w: number, h: number) => void;
  onChangeLength: (len: number) => void;
  onChangeContinueFrames: (cf: string) => void;
  onChangeVideoCrf: (crf: string) => void;
}) {
  const isPortrait = height >= width;
  const alignedLen = alignH3Length(length);
  const actualSec = alignedLen / 24;

  return (
    <div className={styles.paramList}>
      {/* Resolution + Orientation */}
      <div className={styles.paramField}>
        <div className={styles.paramLabel}>
          <label>H3 推荐分辨率（32 像素对齐）</label>
          <div className="actions" style={{ gap: 4 }}>
            <button
              type="button"
              className={`button small ${!isPortrait ? '' : 'secondary'}`}
              onClick={() => {
                if (isPortrait) onChangeWidthHeight(height, width);
              }}
            >
              横屏 16:9
            </button>
            <button
              type="button"
              className={`button small ${isPortrait ? '' : 'secondary'}`}
              onClick={() => {
                if (!isPortrait) onChangeWidthHeight(height, width);
              }}
            >
              竖屏 9:16
            </button>
          </div>
        </div>
        <div className="actions" style={{ gap: 6, flexWrap: 'wrap' }}>
          {H3_RESOLUTIONS.map((preset) => {
            const target = h3ResolutionForOrientation(preset, isPortrait);
            const active = width === target.width && height === target.height;
            return (
              <button
                key={preset.id}
                type="button"
                className={`button small ${active ? '' : 'secondary'}`}
                onClick={() => onChangeWidthHeight(target.width, target.height)}
              >
                {preset.label}（{target.width}×{target.height}）
              </button>
            );
          })}
        </div>
      </div>

      {/* Duration pills -> 17k+5 */}
      <div className={styles.paramField}>
        <div className={styles.paramLabel}>
          <label>视频时长（自动对齐 17k+5 帧 · 24fps）</label>
          <span className="pill">{alignedLen} 帧 · {actualSec.toFixed(2)}s</span>
        </div>
        <div className="actions" style={{ gap: 6, flexWrap: 'wrap' }}>
          {H3_DURATIONS.map((sec) => {
            const timing = h3TimingForSeconds(sec, 24);
            const active = alignedLen === timing.length;
            return (
              <button
                key={sec}
                type="button"
                className={`button small ${active ? '' : 'secondary'}`}
                onClick={() => onChangeLength(timing.length)}
              >
                {sec}s（{timing.length} 帧）
              </button>
            );
          })}
        </div>
      </div>

      {/* Continue overlap frames */}
      {mode === 'continue' && (
        <div className={styles.paramField}>
          <div className={styles.paramLabel}>
            <label>尾段惯性重叠帧数</label>
            <span className="muted small">提取上一段末尾帧与音频锚定</span>
          </div>
          <div className="actions" style={{ gap: 6, flexWrap: 'wrap' }}>
            {H3_CONTINUE_FRAME_OPTIONS.map((opt) => (
              <button
                key={opt.value}
                type="button"
                className={`button small ${continueFrames === opt.value ? '' : 'secondary'}`}
                onClick={() => onChangeContinueFrames(opt.value)}
              >
                {opt.label}
              </button>
            ))}
          </div>
        </div>
      )}

      {/* SaveVideo H.264 CRF */}
      {hasSaveVideo && (
        <div className={styles.paramField}>
          <div className={styles.paramLabel}>
            <label>导出编码画质（H.264 CRF）</label>
            <span className="muted small">数值越低越锐利</span>
          </div>
          <div className="actions" style={{ gap: 6, flexWrap: 'wrap' }}>
            {VIDEO_CRF_OPTIONS.map((opt) => (
              <button
                key={opt.value}
                type="button"
                className={`button small ${videoCrf === opt.value ? '' : 'secondary'}`}
                title={opt.label}
                onClick={() => onChangeVideoCrf(opt.value)}
              >
                {opt.shortLabel}
              </button>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}

export function SeedVR2VideoProfileBar({
  values,
  onApplyProfile,
}: {
  values: Record<string, unknown>;
  onApplyProfile: (profile: SeedVR2VideoProfilePreset) => void;
}) {
  return (
    <div className={styles.paramList}>
      <div className={styles.paramLabel}>
        <label style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}>
          <Sparkles size={14} aria-hidden />
          一键超分档位（自动配置目标分辨率、模型与时序分块）
        </label>
      </div>
      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(175px, 1fr))', gap: 8 }}>
        {SEEDVR2_VIDEO_PROFILES.map((prof) => {
          const active =
            values.upscale_mode === prof.values.upscale_mode
            && Number(values.upscale_max_dimension) === prof.values.upscale_max_dimension
            && String(values.seedvr2_model || '') === prof.values.seedvr2_model
            && Number(values.seedvr2_temporal_size) === prof.values.seedvr2_temporal_size;
          return (
            <button
              key={prof.id}
              type="button"
              onClick={() => onApplyProfile(prof)}
              style={{
                textAlign: 'left',
                padding: '10px 12px',
                borderRadius: 'var(--r-md)',
                border: `1px solid ${active ? 'var(--text)' : 'var(--line)'}`,
                background: active ? 'var(--card-2)' : 'var(--bg)',
                cursor: 'pointer',
                display: 'flex',
                flexDirection: 'column',
                gap: 4,
              }}
            >
              <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 6 }}>
                <strong style={{ fontSize: '0.84rem' }}>{prof.title}</strong>
                <span className={orgStyles.miniBadge}>{prof.badge}</span>
              </div>
              <span className="muted small">{prof.subtitle}</span>
            </button>
          );
        })}
      </div>
    </div>
  );
}
