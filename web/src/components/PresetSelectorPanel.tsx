import { useEffect, useMemo, useRef, useState } from 'react';
import {
  ChevronDown,
  Image as ImageIcon,
  ImageOff,
  Save,
  Search,
  Sparkles,
  Star,
  Trash2,
  X,
} from 'lucide-react';
import type { GalleryAsset, GpuManifest, GpuPreset, GpuWorkflow } from '../lib/gpu-api';
import type { FixedPromptConfig } from '../lib/fixed-prompts';
import {
  filterPresetEntries,
  findSimilarPresets,
  isPresetDirty,
  presetCoverUrl,
  presetsForWorkflow,
  summarizePresetBadges,
} from '../lib/preset-utils';
import { useBodyScrollLock } from '../lib/modal-scroll-lock';
import styles from '../gpu.module.css';

export interface PresetSelectorPanelProps {
  presets: GpuPreset[];
  activeWorkflow: GpuWorkflow | null | undefined;
  workflows: GpuWorkflow[];
  manifest: GpuManifest | null;
  params: Record<string, unknown>;
  fixedPrompts: FixedPromptConfig;
  promptKey: string;
  gallery: GalleryAsset[];
  draftReady: boolean;
  selectedPresetId: string;
  onSelectPresetId: (id: string) => void;
  onApplyPreset: (preset: GpuPreset) => void;
  onSavePreset: (name: string, includeMainPrompt: boolean) => void;
  onUpdatePreset?: (preset: GpuPreset, includeMainPrompt: boolean) => void;
  onToggleStarPreset?: (preset: GpuPreset, nextStarred: boolean) => void;
  onClearPresetCover?: (preset: GpuPreset) => void;
  onRequestDeletePreset?: (preset: GpuPreset) => void;
}

export function PresetSelectorPanel({
  presets,
  activeWorkflow,
  workflows,
  manifest,
  params,
  fixedPrompts,
  promptKey,
  gallery,
  draftReady,
  selectedPresetId,
  onSelectPresetId,
  onApplyPreset,
  onSavePreset,
  onUpdatePreset,
  onToggleStarPreset,
  onClearPresetCover,
  onRequestDeletePreset,
}: PresetSelectorPanelProps) {
  const [query, setQuery] = useState('');
  const [onlyStarred, setOnlyStarred] = useState(false);
  const [dropdownOpen, setDropdownOpen] = useState(false);
  const [similarOpen, setSimilarOpen] = useState(false);
  const [presetName, setPresetName] = useState('');
  const [includeMainPrompt, setIncludeMainPrompt] = useState(false);
  const [brokenCovers, setBrokenCovers] = useState<Set<string>>(() => new Set());
  const [lightboxUrl, setLightboxUrl] = useState<string | null>(null);

  const pickerRef = useRef<HTMLDivElement>(null);

  const familyEntries = useMemo(
    () => presetsForWorkflow(presets, activeWorkflow, workflows),
    [presets, activeWorkflow, workflows],
  );
  const starCount = useMemo(
    () => familyEntries.filter((e) => e.preset.starred).length,
    [familyEntries],
  );
  const coverCount = useMemo(
    () => familyEntries.filter((e) => Boolean(e.preset.cover_asset_id) && !brokenCovers.has(e.preset.cover_asset_id!)).length,
    [familyEntries, brokenCovers],
  );
  const filteredEntries = useMemo(
    () => filterPresetEntries(familyEntries, { query, onlyStarred, promptKey }),
    [familyEntries, query, onlyStarred, promptKey],
  );

  const selectedEntry = useMemo(
    () => familyEntries.find((e) => e.preset.id === selectedPresetId) || null,
    [familyEntries, selectedPresetId],
  );
  const selectedPreset = selectedEntry?.preset || null;

  const dirty = useMemo(
    () => isPresetDirty(selectedPreset, params, fixedPrompts, manifest, promptKey),
    [selectedPreset, params, fixedPrompts, manifest, promptKey],
  );

  const similarMatches = useMemo(() => {
    if (!similarOpen || !selectedPreset) return [];
    return findSimilarPresets(selectedPreset, familyEntries.map((e) => e.preset), 6, promptKey);
  }, [similarOpen, selectedPreset, familyEntries, promptKey]);

  useEffect(() => {
    if (!selectedPreset) {
      setSimilarOpen(false);
      setIncludeMainPrompt(false);
    } else {
      setIncludeMainPrompt(
        Boolean(selectedPreset.overrides && Object.prototype.hasOwnProperty.call(selectedPreset.overrides, promptKey)),
      );
    }
  }, [selectedPreset, promptKey]);

  useBodyScrollLock(Boolean(lightboxUrl));

  useEffect(() => {
    if (!dropdownOpen) return;
    function onDocClick(event: MouseEvent) {
      if (pickerRef.current && !pickerRef.current.contains(event.target as Node)) {
        setDropdownOpen(false);
      }
    }
    function onDocKey(event: KeyboardEvent) {
      if (event.key === 'Escape') setDropdownOpen(false);
    }
    document.addEventListener('click', onDocClick);
    document.addEventListener('keydown', onDocKey);
    return () => {
      document.removeEventListener('click', onDocClick);
      document.removeEventListener('keydown', onDocKey);
    };
  }, [dropdownOpen]);

  useEffect(() => {
    if (!lightboxUrl) return;
    function onKey(event: KeyboardEvent) {
      if (event.key === 'Escape') setLightboxUrl(null);
    }
    document.addEventListener('keydown', onKey);
    return () => document.removeEventListener('keydown', onKey);
  }, [lightboxUrl]);

  function markCoverBroken(assetId: string) {
    setBrokenCovers((curr) => {
      if (curr.has(assetId)) return curr;
      const next = new Set(curr);
      next.add(assetId);
      return next;
    });
  }

  function coverThumbOf(preset: GpuPreset | null | undefined): string | null {
    if (!preset?.cover_asset_id || brokenCovers.has(preset.cover_asset_id)) return null;
    return presetCoverUrl(preset, gallery, true);
  }

  function coverFullOf(preset: GpuPreset | null | undefined): string | null {
    if (!preset?.cover_asset_id || brokenCovers.has(preset.cover_asset_id)) return null;
    return presetCoverUrl(preset, gallery, false);
  }

  function choosePreset(preset: GpuPreset) {
    setDropdownOpen(false);
    onSelectPresetId(preset.id);
    onApplyPreset(preset);
  }

  const selectedCoverThumb = coverThumbOf(selectedPreset);
  const selectedCoverFull = coverFullOf(selectedPreset);
  const selectedBadges = selectedEntry ? summarizePresetBadges(selectedEntry, promptKey) : [];

  return (
    <>
      <details className={`foldable ${styles.presetBox}`}>
        <summary className={styles.presetSummary}>
          <span className={styles.presetSummaryLeft}>
            <span>参数预设</span>
            {familyEntries.length > 0 && (
              <span className={styles.presetSummaryMeta}>
                {familyEntries.length} 套
                {starCount > 0 ? ` · ★${starCount}` : ''}
                {coverCount > 0 ? ` · 封面${coverCount}` : ''}
              </span>
            )}
          </span>
          {selectedPreset && (
            <span className={styles.presetSummaryActive}>
              <span className={styles.presetSummaryName}>
                {selectedPreset.starred ? '★ ' : ''}
                {selectedPreset.name}
              </span>
              {dirty && <span className={styles.presetDirtyDot} title="当前参数或固定词相对该预设已有改动">已修改</span>}
            </span>
          )}
        </summary>

        <div className={`foldContent ${styles.presetBody}`}>
          {/* 搜索与收藏筛选 */}
          {familyEntries.length > 0 && (
            <div className={styles.presetSearchRow}>
              <label className={styles.presetSearchBox}>
                <Search size={13} aria-hidden />
                <input
                  type="search"
                  aria-label="搜索预设"
                  placeholder="搜预设名或固定提示词…"
                  value={query}
                  disabled={!draftReady}
                  onChange={(e) => setQuery(e.target.value)}
                  onKeyDown={(e) => {
                    if (e.nativeEvent.isComposing || e.keyCode === 229) return;
                    if (e.key === 'Enter' && filteredEntries.length === 1) {
                      e.preventDefault();
                      choosePreset(filteredEntries[0].preset);
                    }
                  }}
                />
              </label>
              <button
                type="button"
                className={styles.presetFilterBtn}
                data-active={onlyStarred}
                aria-pressed={onlyStarred}
                disabled={!draftReady}
                title="仅显示已收藏置顶的预设"
                onClick={() => setOnlyStarred((v) => !v)}
              >
                <Star size={12} fill={onlyStarred ? 'currentColor' : 'none'} aria-hidden />
                <span>收藏 ({starCount})</span>
              </button>
            </div>
          )}

          {/* 自定义可搜索预设选择器 */}
          <div className={styles.presetPicker} ref={pickerRef}>
            <button
              type="button"
              className={styles.presetTrigger}
              data-open={dropdownOpen}
              aria-expanded={dropdownOpen}
              disabled={!draftReady || (!familyEntries.length && !selectedPreset)}
              onClick={() => setDropdownOpen((v) => !v)}
            >
              <span className={styles.presetTriggerBody}>
                {selectedPreset ? (
                  <>
                    {selectedCoverThumb && (
                      <img
                        className={styles.presetTriggerThumb}
                        src={selectedCoverThumb}
                        alt=""
                        loading="lazy"
                        onError={() => selectedPreset.cover_asset_id && markCoverBroken(selectedPreset.cover_asset_id)}
                      />
                    )}
                    {selectedPreset.starred && <Star size={13} fill="currentColor" className={styles.presetStarIco} aria-hidden />}
                    <span className={styles.presetTriggerName}>{selectedPreset.name}</span>
                    {selectedEntry?.compatibility === 'family' && selectedEntry.sourceVersion && (
                      <span className={styles.presetVerPill}>v{selectedEntry.sourceVersion}</span>
                    )}
                    {dirty && <span className={styles.presetDirtyDot}>已修改</span>}
                  </>
                ) : (
                  <span className={styles.presetTriggerPlaceholder}>
                    {onlyStarred && filteredEntries.length === 0
                      ? '暂无收藏预设'
                      : familyEntries.length === 0
                        ? '当前工作流还没有预设'
                        : filteredEntries.length === 0
                          ? '没有匹配的预设'
                          : '选择已存参数预设…'}
                  </span>
                )}
              </span>
              <span className={styles.presetTriggerRight}>
                {familyEntries.length > 0 && <span className={styles.presetCountPill}>{filteredEntries.length} 套</span>}
                <ChevronDown size={14} aria-hidden className={dropdownOpen ? styles.chevOpen : styles.chev} />
              </span>
            </button>

            {dropdownOpen && (
              <div className={styles.presetDropdown} role="listbox" aria-label="参数预设列表">
                {selectedPreset && (
                  <button
                    type="button"
                    className={`${styles.presetOpt} ${styles.presetOptClear}`}
                    onClick={() => {
                      setDropdownOpen(false);
                      onSelectPresetId('');
                    }}
                  >
                    <span className={styles.presetOptMain}>
                      <span className={styles.presetOptName}>取消选中预设（保留当前表单）</span>
                    </span>
                  </button>
                )}

                {filteredEntries.length === 0 ? (
                  <div className={styles.presetOptEmpty}>
                    {onlyStarred
                      ? '还没有收藏的预设，选中任意预设后点「收藏置顶」'
                      : '没有匹配的预设'}
                  </div>
                ) : (
                  filteredEntries.map((entry) => {
                    const p = entry.preset;
                    const thumb = coverThumbOf(p);
                    const badges = summarizePresetBadges(entry, promptKey);
                    const isActive = p.id === selectedPresetId;
                    return (
                      <button
                        key={p.id}
                        type="button"
                        role="option"
                        aria-selected={isActive}
                        className={styles.presetOpt}
                        data-active={isActive}
                        onClick={() => choosePreset(p)}
                      >
                        <span className={styles.presetOptMain}>
                          <span className={styles.presetOptTop}>
                            {p.starred && <Star size={12} fill="currentColor" className={styles.presetStarIco} aria-hidden />}
                            <span className={styles.presetOptName}>{p.name}</span>
                          </span>
                          {badges.length > 0 && (
                            <span className={styles.presetOptMeta}>{badges.join(' · ')}</span>
                          )}
                        </span>
                        {thumb && (
                          <img
                            className={styles.presetOptThumb}
                            src={thumb}
                            alt=""
                            loading="lazy"
                            decoding="async"
                            onError={() => p.cover_asset_id && markCoverBroken(p.cover_asset_id)}
                          />
                        )}
                      </button>
                    );
                  })
                )}
              </div>
            )}
          </div>

          {/* 选中预设详情、封面与操作行 */}
          {selectedPreset && (
            <div className={styles.presetSelectedCard}>
              <div className={styles.presetActions}>
                {onToggleStarPreset && (
                  <button
                    type="button"
                    className={styles.presetMiniBtn}
                    data-active={Boolean(selectedPreset.starred)}
                    disabled={!draftReady}
                    title={selectedPreset.starred ? '取消星标收藏' : '星标后排在列表最前面'}
                    onClick={() => onToggleStarPreset(selectedPreset, !selectedPreset.starred)}
                  >
                    <Star size={12} fill={selectedPreset.starred ? 'currentColor' : 'none'} aria-hidden />
                    <span>{selectedPreset.starred ? '已收藏' : '收藏置顶'}</span>
                  </button>
                )}
                {familyEntries.length > 1 && (
                  <button
                    type="button"
                    className={styles.presetMiniBtn}
                    data-active={similarOpen}
                    disabled={!draftReady}
                    title="按固定词与提示词重合度找出最相似的预设"
                    onClick={() => setSimilarOpen((v) => !v)}
                  >
                    <Sparkles size={12} aria-hidden />
                    <span>找相似</span>
                  </button>
                )}
                {selectedPreset.cover_asset_id && onClearPresetCover && (
                  <button
                    type="button"
                    className={styles.presetMiniBtn}
                    disabled={!draftReady}
                    title="移除该预设的预览封面"
                    onClick={() => onClearPresetCover(selectedPreset)}
                  >
                    <ImageOff size={12} aria-hidden />
                    <span>清封面</span>
                  </button>
                )}
                {onUpdatePreset && (
                  <button
                    type="button"
                    className={`${styles.presetMiniBtn} ${dirty ? styles.presetMiniPrimary : ''}`}
                    disabled={!draftReady}
                    title={
                      selectedEntry?.compatibility === 'family'
                        ? '用当前参数覆盖此预设并同步迁移至当前工作流版本'
                        : '用当前参数与固定提示词覆盖此预设'
                    }
                    onClick={() => onUpdatePreset(selectedPreset, includeMainPrompt)}
                  >
                    <Save size={12} aria-hidden />
                    <span>{dirty ? '保存改动' : '更新'}</span>
                  </button>
                )}
                {onRequestDeletePreset && (
                  <button
                    type="button"
                    className={`${styles.presetMiniBtn} ${styles.presetMiniDanger}`}
                    title="删除此预设"
                    onClick={() => onRequestDeletePreset(selectedPreset)}
                  >
                    <Trash2 size={12} aria-hidden />
                    <span>删除</span>
                  </button>
                )}
              </div>

              <div className={styles.presetCoverBox}>
                {selectedCoverThumb ? (
                  <>
                    <button
                      type="button"
                      className={styles.presetCoverThumbBtn}
                      title="点击查看大图封面"
                      onClick={() => setLightboxUrl(selectedCoverFull || selectedCoverThumb)}
                    >
                      <img
                        src={selectedCoverThumb}
                        alt={selectedPreset.name}
                        decoding="async"
                        onError={() => selectedPreset.cover_asset_id && markCoverBroken(selectedPreset.cover_asset_id)}
                      />
                    </button>
                    <div className={styles.presetCoverMeta}>
                      <strong className={styles.presetCoverName}>{selectedPreset.name}</strong>
                      {selectedBadges.length > 0 && (
                        <span className="muted small">{selectedBadges.join(' · ')}</span>
                      )}
                      <span className="muted small">点击封面放大 · 可在出图结果中更换封面</span>
                    </div>
                  </>
                ) : (
                  <div className={styles.presetCoverHint}>
                    <ImageIcon size={14} aria-hidden />
                    <span>生成满意图片后，可在右侧结果预览或画廊查看器中点「设为预设封面」绑定效果图。</span>
                  </div>
                )}
              </div>

              {similarOpen && (
                <div className={styles.presetSimilarBox}>
                  <div className={styles.presetSimilarHead}>
                    <span>相似预设（基于提示词重合度）</span>
                    <button type="button" className={styles.linkButton} onClick={() => setSimilarOpen(false)}>收起</button>
                  </div>
                  {similarMatches.length === 0 ? (
                    <p className="muted small" style={{ margin: 0 }}>暂未在当前工作流的其余预设中发现重合提示词。</p>
                  ) : (
                    <div className={styles.presetSimilarList}>
                      {similarMatches.map((m) => {
                        const thumb = coverThumbOf(m.preset);
                        const preview = m.shared.slice(0, 4).join(', ') + (m.shared.length > 4 ? ` 等 ${m.shared.length} 项` : '');
                        return (
                          <button
                            key={m.preset.id}
                            type="button"
                            className={styles.presetSimilarItem}
                            onClick={() => {
                              if (onlyStarred && !m.preset.starred) setOnlyStarred(false);
                              setQuery('');
                              choosePreset(m.preset);
                            }}
                          >
                            {thumb ? (
                              <img
                                className={styles.presetSimilarThumb}
                                src={thumb}
                                alt=""
                                loading="lazy"
                                onError={() => {
                                  if (m.preset.cover_asset_id) markCoverBroken(m.preset.cover_asset_id);
                                }}
                              />
                            ) : (
                              <span className={styles.presetSimilarThumbEmpty}><ImageIcon size={13} aria-hidden /></span>
                            )}
                            <span className={styles.presetSimilarInfo}>
                              <span className={styles.presetSimilarTop}>
                                <strong>{m.preset.starred ? '★ ' : ''}{m.preset.name}</strong>
                                <span className={styles.presetSimilarScore}>{m.score}%</span>
                              </span>
                              <span className={styles.presetSimilarShared}>重合 {m.shared.length} 词：{preview}</span>
                            </span>
                          </button>
                        );
                      })}
                    </div>
                  )}
                </div>
              )}
            </div>
          )}

          {/* 另存为新预设 */}
          <div className={styles.presetSaveSection}>
            <div className={styles.inlineForm}>
              <input
                aria-label="新预设名称"
                placeholder="给当前参数起个名字"
                value={presetName}
                disabled={!draftReady}
                onChange={(e) => setPresetName(e.target.value)}
                onKeyDown={(e) => {
                  if (e.nativeEvent.isComposing || e.keyCode === 229) return;
                  if (e.key === 'Enter' && presetName.trim() && draftReady) {
                    e.preventDefault();
                    onSavePreset(presetName.trim(), includeMainPrompt);
                    setPresetName('');
                  }
                }}
              />
              <button
                className="button secondary"
                type="button"
                disabled={!presetName.trim() || !draftReady}
                onClick={() => {
                  onSavePreset(presetName.trim(), includeMainPrompt);
                  setPresetName('');
                }}
              >
                另存为
              </button>
            </div>
            <label className={styles.checkRow}>
              <input
                type="checkbox"
                checked={includeMainPrompt}
                disabled={!draftReady}
                onChange={(e) => setIncludeMainPrompt(e.target.checked)}
              />
              <span className="small muted">同时保存当前主提示词（默认仅保存固定提示词与尺寸/生成参数）</span>
            </label>
          </div>
        </div>
      </details>

      {lightboxUrl && (
        <div
          className={styles.dialogBackdrop}
          role="presentation"
          onClick={() => setLightboxUrl(null)}
        >
          <div
            className={styles.presetLightbox}
            role="dialog"
            aria-modal="true"
            aria-label="预设封面大图预览"
            onClick={(e) => e.stopPropagation()}
          >
            <div className={styles.cardHead}>
              <strong>{selectedPreset ? `预设封面 · ${selectedPreset.name}` : '预设封面预览'}</strong>
              <button
                type="button"
                className={styles.iconGhost}
                aria-label="关闭"
                onClick={() => setLightboxUrl(null)}
              >
                <X size={18} aria-hidden />
              </button>
            </div>
            <img
              className={styles.presetLightboxImg}
              src={lightboxUrl}
              alt={selectedPreset?.name || '预设封面'}
              onError={() => {
                if (selectedCoverThumb && lightboxUrl !== selectedCoverThumb) {
                  setLightboxUrl(selectedCoverThumb);
                } else {
                  if (selectedPreset?.cover_asset_id) markCoverBroken(selectedPreset.cover_asset_id);
                  setLightboxUrl(null);
                }
              }}
            />
          </div>
        </div>
      )}
    </>
  );
}
