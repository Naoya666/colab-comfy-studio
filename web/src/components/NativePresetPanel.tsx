import { useEffect, useMemo, useRef, useState } from 'react';
import {
  ChevronDown,
  Image as ImageIcon,
  ImageOff,
  Save,
  Search,
  Star,
  Trash2,
  X,
} from 'lucide-react';
import { assetUrl, type GalleryAsset } from '../lib/gpu-api';
import { isFixedPromptActive, type FixedPromptConfig } from '../lib/fixed-prompts';
import type { NativeWorkflowPreset } from '../lib/native-create-api';
import { useBodyScrollLock } from '../lib/modal-scroll-lock';
import styles from '../gpu.module.css';

function summarizePresetBadges(preset: NativeWorkflowPreset): string[] {
  const badges: string[] = [];
  const v = preset.values || {};
  if (typeof v.width === 'number' && typeof v.height === 'number') {
    badges.push(`${v.width}×${v.height}`);
  }
  if (typeof v.steps === 'number') {
    badges.push(`${v.steps}步`);
  }
  if (typeof v.cfg === 'number') {
    badges.push(`CFG ${v.cfg}`);
  }
  if (typeof v.sampler_name === 'string' && v.sampler_name) {
    badges.push(v.sampler_name);
  }
  if (
    preset.fixed_prompts
    && (isFixedPromptActive(preset.fixed_prompts.positive) || isFixedPromptActive(preset.fixed_prompts.negative))
  ) {
    badges.push('含固定词');
  }
  if (preset.include_main_prompt) {
    badges.push('含主提示词');
  }
  return badges.slice(0, 4);
}

function isPresetDirty(
  preset: NativeWorkflowPreset,
  currentValues: Record<string, unknown>,
  currentFixed: FixedPromptConfig,
): boolean {
  const pVals = preset.values || {};
  for (const [k, v] of Object.entries(pVals)) {
    if (!preset.include_main_prompt && (k === 'positive_prompt' || k === 'negative_prompt')) {
      continue;
    }
    if (k === 'seed') continue;
    if (String(currentValues[k] ?? '') !== String(v ?? '')) {
      return true;
    }
  }
  const pPos = preset.fixed_prompts?.positive;
  const cPos = currentFixed.positive;
  if (
    Boolean(pPos?.enabled) !== Boolean(cPos.enabled)
    || (pPos?.text || '') !== (cPos.text || '')
  ) {
    return true;
  }
  return false;
}

export function NativePresetPanel({
  presets,
  values,
  fixedPrompts,
  gallery,
  disabled = false,
  selectedPresetId,
  onSelectPresetId,
  onApplyPreset,
  onSavePreset,
  onUpdatePreset,
  onToggleStarPreset,
  onClearPresetCover,
  onRequestDeletePreset,
}: {
  presets: NativeWorkflowPreset[];
  values: Record<string, unknown>;
  fixedPrompts: FixedPromptConfig;
  gallery: GalleryAsset[];
  disabled?: boolean;
  selectedPresetId: string;
  onSelectPresetId: (id: string) => void;
  onApplyPreset: (preset: NativeWorkflowPreset) => void;
  onSavePreset: (name: string, includeMainPrompt: boolean) => void;
  onUpdatePreset: (preset: NativeWorkflowPreset, includeMainPrompt: boolean) => void;
  onToggleStarPreset: (preset: NativeWorkflowPreset, nextStarred: boolean) => void;
  onClearPresetCover: (preset: NativeWorkflowPreset) => void;
  onRequestDeletePreset: (preset: NativeWorkflowPreset) => void;
}) {
  const [query, setQuery] = useState('');
  const [onlyStarred, setOnlyStarred] = useState(false);
  const [dropdownOpen, setDropdownOpen] = useState(false);
  const [presetName, setPresetName] = useState('');
  const [includeMainPrompt, setIncludeMainPrompt] = useState(false);
  const [brokenCovers, setBrokenCovers] = useState<Set<string>>(() => new Set());
  const [lightboxUrl, setLightboxUrl] = useState<string | null>(null);

  const pickerRef = useRef<HTMLDivElement>(null);
  const galleryById = useMemo(() => new Map(gallery.map((g) => [g.id, g])), [gallery]);

  useBodyScrollLock(Boolean(lightboxUrl));

  useEffect(() => {
    if (!dropdownOpen) return;
    const onPointerDown = (e: PointerEvent) => {
      if (pickerRef.current && !pickerRef.current.contains(e.target as Node)) {
        setDropdownOpen(false);
      }
    };
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setDropdownOpen(false);
    };
    document.addEventListener('pointerdown', onPointerDown);
    window.addEventListener('keydown', onKeyDown);
    return () => {
      document.removeEventListener('pointerdown', onPointerDown);
      window.removeEventListener('keydown', onKeyDown);
    };
  }, [dropdownOpen]);

  const sortedPresets = useMemo(
    () =>
      [...presets].sort((a, b) => {
        if (a.starred !== b.starred) return a.starred ? -1 : 1;
        return (b.updated_at || 0) - (a.updated_at || 0) || a.name.localeCompare(b.name);
      }),
    [presets],
  );

  const starCount = useMemo(() => sortedPresets.filter((p) => p.starred).length, [sortedPresets]);

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    return sortedPresets.filter((p) => {
      if (onlyStarred && !p.starred) return false;
      if (q && !p.name.toLowerCase().includes(q)) return false;
      return true;
    });
  }, [sortedPresets, onlyStarred, query]);

  const activePreset = useMemo(
    () => sortedPresets.find((p) => p.id === selectedPresetId) || null,
    [sortedPresets, selectedPresetId],
  );

  const dirty = useMemo(
    () => (activePreset ? isPresetDirty(activePreset, values, fixedPrompts) : false),
    [activePreset, values, fixedPrompts],
  );

  function coverUrlOf(preset: NativeWorkflowPreset, thumb = true): string | null {
    if (!preset.cover_asset_id || brokenCovers.has(preset.cover_asset_id)) return null;
    const asset = galleryById.get(preset.cover_asset_id);
    if (!asset) return null;
    return assetUrl(asset, thumb);
  }

  const activeCoverThumb = activePreset ? coverUrlOf(activePreset, true) : null;
  const activeCoverFull = activePreset ? coverUrlOf(activePreset, false) : null;

  function handleSaveNew() {
    const name = presetName.trim();
    if (!name || disabled) return;
    onSavePreset(name, includeMainPrompt);
    setPresetName('');
  }

  return (
    <>
      <details className={`foldable ${styles.presetBox}`}>
        <summary className={styles.presetSummary}>
          <span className={styles.presetSummaryLeft}>
            <span>参数预设</span>
            <span className={styles.presetSummaryMeta}>
              {presets.length > 0 ? `${presets.length} 套` : '未保存'}
            </span>
          </span>
          {activePreset && (
            <span className={styles.presetSummaryActive}>
              {activePreset.starred && <Star size={12} fill="currentColor" aria-hidden />}
              <span className={styles.presetSummaryName}>{activePreset.name}</span>
              {dirty && <span className={styles.presetDirtyDot} title="当前表单参数相对该预设已有改动" />}
            </span>
          )}
        </summary>

        <div className={`foldContent ${styles.presetBody}`}>
          {presets.length > 0 && (
            <div className={styles.presetSearchRow}>
              <div className={styles.presetSearchBox}>
                <Search size={13} className="muted" aria-hidden />
                <input
                  type="text"
                  placeholder="搜索预设名称…"
                  value={query}
                  onChange={(e) => setQuery(e.target.value)}
                />
                {query && (
                  <button type="button" className="button ghost small" aria-label="清空搜索" onClick={() => setQuery('')}>
                    <X size={12} aria-hidden />
                  </button>
                )}
              </div>
              {starCount > 0 && (
                <button
                  type="button"
                  className={styles.presetFilterBtn}
                  data-active={onlyStarred}
                  onClick={() => setOnlyStarred((v) => !v)}
                >
                  <Star size={12} fill={onlyStarred ? 'currentColor' : 'none'} aria-hidden />
                  星标 ({starCount})
                </button>
              )}
            </div>
          )}

          {presets.length > 0 && (
            <div className={styles.presetPicker} ref={pickerRef}>
              <button
                type="button"
                className={styles.presetTrigger}
                disabled={disabled}
                aria-expanded={dropdownOpen}
                onClick={() => setDropdownOpen((o) => !o)}
              >
                <span className={styles.presetTriggerBody}>
                  {activeCoverThumb && (
                    <img
                      className={styles.presetTriggerThumb}
                      src={activeCoverThumb}
                      alt=""
                      onError={() => {
                        if (activePreset?.cover_asset_id) {
                          setBrokenCovers((prev) => new Set(prev).add(activePreset.cover_asset_id!));
                        }
                      }}
                    />
                  )}
                  {activePreset ? (
                    <span className={styles.presetTriggerName}>
                      {activePreset.starred && <Star size={12} className={styles.presetStarIco} fill="currentColor" aria-hidden />}
                      {activePreset.name}
                    </span>
                  ) : (
                    <span className={styles.presetTriggerPlaceholder}>选择一套已保存的参数预设…</span>
                  )}
                </span>
                <span className={styles.presetTriggerRight}>
                  <span className={styles.presetCountPill}>{filtered.length}</span>
                  <ChevronDown size={14} aria-hidden />
                </span>
              </button>

              {dropdownOpen && (
                <div className={styles.presetDropdown} role="listbox">
                  {activePreset && (
                    <button
                      type="button"
                      className={`${styles.presetOpt} ${styles.presetOptClear}`}
                      onClick={() => {
                        onSelectPresetId('');
                        setDropdownOpen(false);
                      }}
                    >
                      取消当前选中预设
                    </button>
                  )}
                  {filtered.length === 0 ? (
                    <p className={styles.presetOptEmpty}>没有匹配的预设</p>
                  ) : (
                    filtered.map((p) => {
                      const thumb = coverUrlOf(p, true);
                      const badges = summarizePresetBadges(p);
                      const isActive = p.id === selectedPresetId;
                      return (
                        <button
                          key={p.id}
                          type="button"
                          className={styles.presetOpt}
                          data-active={isActive}
                          onClick={() => {
                            onSelectPresetId(p.id);
                            onApplyPreset(p);
                            setDropdownOpen(false);
                          }}
                        >
                          {thumb ? (
                            <img
                              className={styles.presetOptThumb}
                              src={thumb}
                              alt=""
                              onError={() => {
                                if (p.cover_asset_id) {
                                  setBrokenCovers((prev) => new Set(prev).add(p.cover_asset_id!));
                                }
                              }}
                            />
                          ) : (
                            <span className={styles.presetOptThumb} style={{ display: 'grid', placeItems: 'center' }}>
                              <ImageIcon size={14} className="muted" aria-hidden />
                            </span>
                          )}
                          <span className={styles.presetOptMain}>
                            <span className={styles.presetOptTop}>
                              {p.starred && <Star size={12} className={styles.presetStarIco} fill="currentColor" aria-hidden />}
                              <span className={styles.presetOptName}>{p.name}</span>
                            </span>
                            {badges.length > 0 && (
                              <span className={styles.presetOptMeta}>{badges.join(' · ')}</span>
                            )}
                          </span>
                        </button>
                      );
                    })
                  )}
                </div>
              )}
            </div>
          )}

          {activePreset && (
            <div className={styles.presetSelectedCard}>
              {activeCoverThumb && (
                <div className={styles.presetCoverBox}>
                  <button
                    type="button"
                    className={styles.presetCoverThumbBtn}
                    title="点击放大查看预设封面"
                    onClick={() => setLightboxUrl(activeCoverFull || activeCoverThumb)}
                  >
                    <img src={activeCoverThumb} alt="" />
                  </button>
                  <div className={styles.presetCoverMeta}>
                    <span className={styles.presetCoverName}>{activePreset.name}</span>
                    <span className={styles.presetCoverHint}>{summarizePresetBadges(activePreset).join(' · ') || '已保存参数'}</span>
                  </div>
                  <button
                    type="button"
                    className={styles.presetMiniBtn}
                    title="清除预设封面"
                    onClick={() => onClearPresetCover(activePreset)}
                  >
                    <ImageOff size={12} aria-hidden />清封面
                  </button>
                </div>
              )}
              <div className={styles.presetActions}>
                <button
                  type="button"
                  className={`${styles.presetMiniBtn} ${styles.presetMiniPrimary}`}
                  disabled={disabled}
                  onClick={() => onUpdatePreset(activePreset, includeMainPrompt)}
                >
                  <Save size={12} aria-hidden />覆盖更新
                </button>
                <button
                  type="button"
                  className={styles.presetMiniBtn}
                  data-active={activePreset.starred}
                  disabled={disabled}
                  onClick={() => onToggleStarPreset(activePreset, !activePreset.starred)}
                >
                  <Star size={12} fill={activePreset.starred ? 'currentColor' : 'none'} aria-hidden />
                  {activePreset.starred ? '取消星标' : '星标'}
                </button>
                <button
                  type="button"
                  className={`${styles.presetMiniBtn} ${styles.presetMiniDanger}`}
                  disabled={disabled}
                  onClick={() => onRequestDeletePreset(activePreset)}
                >
                  <Trash2 size={12} aria-hidden />删除
                </button>
              </div>
            </div>
          )}

          <div className={styles.inlineForm}>
            <input
              type="text"
              maxLength={80}
              disabled={disabled}
              placeholder="将当前参数另存为新预设…"
              value={presetName}
              onChange={(e) => setPresetName(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === 'Enter') {
                  e.preventDefault();
                  handleSaveNew();
                }
              }}
            />
            <button
              type="button"
              className="button secondary small"
              disabled={disabled || !presetName.trim()}
              onClick={handleSaveNew}
            >
              <Save size={13} aria-hidden />保存预设
            </button>
          </div>
          <label className={styles.checkRow} style={{ fontSize: '0.78rem', color: 'var(--muted)' }}>
            <input
              type="checkbox"
              checked={includeMainPrompt}
              onChange={(e) => setIncludeMainPrompt(e.target.checked)}
            />
            <span>同时保存当前主提示词（默认仅保存分辨率、采样参数与固定提示词）</span>
          </label>
        </div>
      </details>

      {lightboxUrl && (
        <div className={styles.dialogBackdrop} role="presentation" onClick={() => setLightboxUrl(null)}>
          <div className={styles.dialog} style={{ maxWidth: 680 }} role="dialog" aria-modal="true" onClick={(e) => e.stopPropagation()}>
            <div className={styles.cardHead}>
              <h2>预设封面预览</h2>
              <button type="button" className="iconButton" aria-label="关闭" onClick={() => setLightboxUrl(null)}>
                <X size={16} aria-hidden />
              </button>
            </div>
            <img src={lightboxUrl} alt="" style={{ width: '100%', maxHeight: '72dvh', objectFit: 'contain', borderRadius: 10 }} />
          </div>
        </div>
      )}
    </>
  );
}
