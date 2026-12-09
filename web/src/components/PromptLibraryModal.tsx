import { useEffect, useMemo, useRef, useState } from 'react';
import {
  ArrowDown,
  ArrowUp,
  BookOpen,
  Check,
  ChevronLeft,
  Dices,
  FolderPlus,
  Image as ImageIcon,
  Layers,
  LayoutGrid,
  Plus,
  RefreshCw,
  Save,
  SlidersHorizontal,
  Star,
  Trash2,
  Upload,
  X,
} from 'lucide-react';
import { BUILTIN_PROMPT_GROUPS, type BuiltinTagKind } from '../data/builtin-prompts';
import type { GalleryAsset } from '../lib/gpu-api';
import {
  addPromptFavorite,
  createWildcardType,
  deletePromptFavorite,
  deletePromptFavoriteCategory,
  deleteWildcardCard,
  deleteWildcardType,
  fetchPromptFavorites,
  fetchWildcardCards,
  fetchWildcardTypes,
  previewWildcardExpansion,
  reorderWildcardTypes,
  savePromptLibraryMeta,
  saveWildcardCard,
  setWildcardCoverFromAsset,
  uploadWildcardCover,
  type FavoritePromptItem,
  type PromptLibraryMeta,
  type WildcardCard,
} from '../lib/prompt-library-api';
import {
  formatTagForDialect,
  type ArtistPrefixMode,
  type PromptDialect,
} from '../lib/prompt-dialect';
import { useBodyScrollLock } from '../lib/modal-scroll-lock';
import { invalidateWildcardAutocompleteCache } from './PromptAutocompleteInput';
import styles from './PromptLibraryModals.module.css';

interface PromptLibraryModalProps {
  targetLabel: string;
  initialTab?: 'prompts' | 'wildcards';
  initialDialect: PromptDialect;
  gallery?: GalleryAsset[];
  onAppend: (tags: string[]) => void;
  onReplace: (tags: string[]) => void;
  onClose: () => void;
  onToast?: (message: string, tone?: 'info' | 'success' | 'error') => void;
}

interface RenderPromptTag {
  en: string;
  zh: string;
  kind?: BuiltinTagKind;
  isFavorite?: boolean;
}

export function PromptLibraryModal({
  targetLabel,
  initialTab = 'prompts',
  initialDialect,
  gallery = [],
  onAppend,
  onReplace,
  onClose,
  onToast,
}: PromptLibraryModalProps) {
  useBodyScrollLock(true);

  const [tab, setTab] = useState<'prompts' | 'wildcards'>(initialTab);
  const [dialect, setDialect] = useState<PromptDialect>(initialDialect);
  // 方言适配：在自然语言模式下默认不显示 Booru 质量/画师词，但提供明显开关随时展示
  const [showNonAdapted, setShowNonAdapted] = useState<boolean>(initialDialect === 'anima');
  const [artistPrefix, setArtistPrefix] = useState<ArtistPrefixMode>('@');
  const [escapeParens, setEscapeParens] = useState<boolean>(initialDialect === 'anima');

  // --- Tab 1: Prompt library + favorites ---
  const [favorites, setFavorites] = useState<FavoritePromptItem[]>([]);
  const [meta, setMeta] = useState<PromptLibraryMeta>({
    hidden_tags: [],
    hidden_categories: [],
    category_order: [],
    categories: [],
  });
  const [activeCat, setActiveCat] = useState<string>(BUILTIN_PROMPT_GROUPS[0]?.name || '画质画风');
  const [search, setSearch] = useState('');
  const [selectedTags, setSelectedTags] = useState<Array<{ raw: string; isArtist: boolean }>>([]);
  const [addingFav, setAddingFav] = useState(false);
  const [favText, setFavText] = useState('');
  const [favZh, setFavZh] = useState('');
  const [favCat, setFavCat] = useState('默认');
  const [newCatOpen, setNewCatOpen] = useState(false);
  const [newCatName, setNewCatName] = useState('');

  // --- Tab 2: Wildcards card library ---
  const [wcTypes, setWcTypes] = useState<string[]>([]);
  const [wcActiveType, setWcActiveType] = useState<string>('');
  const [wcCards, setWcCards] = useState<WildcardCard[]>([]);
  const [wcLoading, setWcLoading] = useState(false);
  const [wcSearch, setWcSearch] = useState('');
  const [wcNewTypeOpen, setWcNewTypeOpen] = useState(false);
  const [wcNewTypeName, setWcNewTypeName] = useState('');
  const [wcSelectedTokens, setWcSelectedTokens] = useState<string[]>([]);
  const [wcEditName, setWcEditName] = useState('');
  const [wcEditTags, setWcEditTags] = useState('');
  const [wcEditOrigName, setWcEditOrigName] = useState('');
  const [wcEditCoverUrl, setWcEditCoverUrl] = useState('');
  const [wcSaving, setWcSaving] = useState(false);
  const [wcPreviewResult, setWcPreviewResult] = useState<string>('');
  const [wcShowAssetPicker, setWcShowAssetPicker] = useState(false);
  const [mobileSettingsOpen, setMobileSettingsOpen] = useState(false);
  const [mobileCatSheetOpen, setMobileCatSheetOpen] = useState(false);
  const [wcMobileEditorOpen, setWcMobileEditorOpen] = useState(false);
  const coverFileRef = useRef<HTMLInputElement>(null);

  const isMobileDetail = tab === 'wildcards' && wcMobileEditorOpen;

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        if (mobileCatSheetOpen) {
          setMobileCatSheetOpen(false);
        } else if (mobileSettingsOpen) {
          setMobileSettingsOpen(false);
        } else if (isMobileDetail && window.matchMedia('(max-width: 900px)').matches) {
          setWcMobileEditorOpen(false);
        } else {
          onClose();
        }
      }
    };
    document.addEventListener('keydown', onKey);
    return () => document.removeEventListener('keydown', onKey);
  }, [mobileCatSheetOpen, mobileSettingsOpen, isMobileDetail, onClose]);

  useEffect(() => {
    setShowNonAdapted(dialect === 'anima');
    setEscapeParens(dialect === 'anima');
  }, [dialect]);

  useEffect(() => {
    let alive = true;
    void fetchPromptFavorites()
      .then((res) => {
        if (!alive) return;
        setFavorites(res.items || []);
        if (res.meta) setMeta(res.meta);
      })
      .catch(() => { /* ignore */ });
    return () => { alive = false; };
  }, []);

  async function refreshWildcardTypes(preferredType?: string) {
    setWcLoading(true);
    try {
      const res = await fetchWildcardTypes();
      const types = res.types || [];
      setWcTypes(types);
      const nextType = preferredType && types.includes(preferredType)
        ? preferredType
        : (wcActiveType && types.includes(wcActiveType) ? wcActiveType : (types[0] || ''));
      setWcActiveType(nextType);
      if (nextType) {
        const cardsRes = await fetchWildcardCards(nextType);
        setWcCards(cardsRes.cards || []);
      } else {
        setWcCards([]);
      }
      invalidateWildcardAutocompleteCache();
    } catch (err) {
      onToast?.(err instanceof Error ? err.message : '读取 Wildcards 失败', 'error');
    } finally {
      setWcLoading(false);
    }
  }

  useEffect(() => {
    if (tab === 'wildcards' && wcTypes.length === 0) {
      void refreshWildcardTypes();
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [tab]);

  async function selectWcType(t: string) {
    setWcActiveType(t);
    setWcLoading(true);
    try {
      const res = await fetchWildcardCards(t);
      setWcCards(res.cards || []);
    } catch (err) {
      onToast?.(err instanceof Error ? err.message : '加载卡片失败', 'error');
    } finally {
      setWcLoading(false);
    }
  }

  const allGroups = useMemo(() => {
    const builtinMap = new Map<string, RenderPromptTag[]>();
    for (const grp of BUILTIN_PROMPT_GROUPS) {
      builtinMap.set(
        grp.name,
        grp.tags.map((tuple) => ({
          en: tuple[0],
          zh: tuple[1],
          kind: tuple[2],
        })),
      );
    }
    const favMap = new Map<string, RenderPromptTag[]>();
    for (const c of meta.categories || []) {
      if (!builtinMap.has(c) && !favMap.has(c)) favMap.set(c, []);
    }
    for (const f of favorites) {
      const target = builtinMap.has(f.category) ? builtinMap.get(f.category)! : (favMap.get(f.category) || []);
      if (!builtinMap.has(f.category) && !favMap.has(f.category)) favMap.set(f.category, target);
      if (!target.some((x) => x.en === f.text)) {
        target.unshift({ en: f.text, zh: f.zh || '', isFavorite: true });
      }
    }
    const result: Array<{ name: string; tags: RenderPromptTag[]; isCustom: boolean }> = [];
    for (const [name, tags] of favMap.entries()) {
      result.push({ name, tags, isCustom: true });
    }
    for (const [name, tags] of builtinMap.entries()) {
      result.push({ name, tags, isCustom: false });
    }
    return result;
  }, [favorites, meta.categories]);

  const currentGroup = useMemo(
    () => allGroups.find((g) => g.name === activeCat) || allGroups[0],
    [allGroups, activeCat],
  );

  const { visibleTags, hiddenByDialectCount } = useMemo(() => {
    const src = currentGroup?.tags || [];
    const q = search.trim().toLowerCase();
    let hiddenCount = 0;
    const out: RenderPromptTag[] = [];
    for (const t of src) {
      const isBooruSpecific = t.kind === 'booru_quality' || t.kind === 'artist';
      if (dialect === 'natural' && isBooruSpecific && !showNonAdapted) {
        hiddenCount += 1;
        continue;
      }
      if (q && !t.en.toLowerCase().includes(q) && !t.zh.toLowerCase().includes(q)) {
        continue;
      }
      out.push(t);
    }
    return { visibleTags: out, hiddenByDialectCount: hiddenCount };
  }, [currentGroup, search, dialect, showNonAdapted]);

  function isTagSelected(en: string): boolean {
    return selectedTags.some((x) => x.raw === en);
  }

  function toggleTagSelection(tag: RenderPromptTag) {
    setSelectedTags((prev) =>
      prev.some((x) => x.raw === tag.en)
        ? prev.filter((x) => x.raw !== tag.en)
        : [...prev, { raw: tag.en, isArtist: tag.kind === 'artist' }],
    );
  }

  function formatSelectedForOutput(): string[] {
    return selectedTags
      .map((item) =>
        formatTagForDialect(item.raw, {
          dialect,
          isArtist: item.isArtist,
          artistPrefix,
          escapeParens,
        }),
      )
      .filter(Boolean);
  }

  async function handleAddFavorite() {
    const text = favText.trim();
    if (!text) return;
    try {
      const res = await addPromptFavorite(text, favCat.trim() || activeCat || '默认', favZh.trim());
      setFavorites(res.items || []);
      setFavText('');
      setFavZh('');
      setAddingFav(false);
      onToast?.('已收藏到提示词库', 'success');
    } catch (err) {
      onToast?.(err instanceof Error ? err.message : '收藏失败', 'error');
    }
  }

  async function handleDeleteFavorite(text: string) {
    try {
      const res = await deletePromptFavorite(text);
      setFavorites(res.items || []);
    } catch (err) {
      onToast?.(err instanceof Error ? err.message : '删除收藏失败', 'error');
    }
  }

  async function handleCreatePromptCategory() {
    const name = newCatName.trim();
    if (!name) return;
    const nextCats = Array.from(new Set([...(meta.categories || []), name]));
    try {
      const saved = await savePromptLibraryMeta({ categories: nextCats });
      setMeta(saved);
      setActiveCat(name);
      setNewCatName('');
      setNewCatOpen(false);
    } catch (err) {
      onToast?.(err instanceof Error ? err.message : '新建分类失败', 'error');
    }
  }

  async function handleDeleteCustomCategory(name: string) {
    try {
      const res = await deletePromptFavoriteCategory(name);
      setFavorites(res.items || []);
      if (res.meta) setMeta(res.meta);
      if (activeCat === name) setActiveCat(BUILTIN_PROMPT_GROUPS[0]?.name || '画质画风');
    } catch (err) {
      onToast?.(err instanceof Error ? err.message : '删除分类失败', 'error');
    }
  }

  // --- Wildcards Actions ---
  async function handleCreateWcType() {
    const name = wcNewTypeName.trim();
    if (!name) return;
    try {
      const res = await createWildcardType(name);
      setWcNewTypeName('');
      setWcNewTypeOpen(false);
      await refreshWildcardTypes(res.types.includes(name) ? name : undefined);
      onToast?.(`已新建卡片分类「${name}」`, 'success');
    } catch (err) {
      onToast?.(err instanceof Error ? err.message : '新建分类失败', 'error');
    }
  }

  async function handleDeleteWcType(t: string) {
    try {
      await deleteWildcardType(t);
      await refreshWildcardTypes();
      onToast?.(`已删除卡片分类「${t}」`, 'info');
    } catch (err) {
      onToast?.(err instanceof Error ? err.message : '删除分类失败', 'error');
    }
  }

  async function handleMoveWcType(index: number, delta: -1 | 1) {
    const nextIdx = index + delta;
    if (nextIdx < 0 || nextIdx >= wcTypes.length) return;
    const next = [...wcTypes];
    const [moved] = next.splice(index, 1);
    next.splice(nextIdx, 0, moved);
    setWcTypes(next);
    try {
      await reorderWildcardTypes(next);
    } catch { /* ignore */ }
  }

  function startEditCard(card?: WildcardCard) {
    if (card) {
      setWcEditName(card.name);
      setWcEditOrigName(card.name);
      setWcEditTags(card.tags);
      setWcEditCoverUrl(card.has_cover ? card.cover_url : '');
      setWcPreviewResult('');
    } else {
      setWcEditName('');
      setWcEditOrigName('');
      setWcEditTags('');
      setWcEditCoverUrl('');
      setWcPreviewResult('');
    }
    setWcShowAssetPicker(false);
  }

  async function handleSaveWcCard() {
    const targetType = wcActiveType.trim();
    const name = wcEditName.trim();
    if (!targetType) {
      onToast?.('请先新建或选择一个卡片分类', 'error');
      return;
    }
    if (!name) {
      onToast?.('卡片名称不能为空', 'error');
      return;
    }
    setWcSaving(true);
    try {
      await saveWildcardCard(targetType, name, wcEditTags);
      if (wcEditOrigName && wcEditOrigName !== name) {
        await deleteWildcardCard(targetType, wcEditOrigName).catch(() => {});
      }
      setWcEditOrigName(name);
      await selectWcType(targetType);
      invalidateWildcardAutocompleteCache();
      onToast?.(`已保存卡片 __${targetType}/${name}__`, 'success');
    } catch (err) {
      onToast?.(err instanceof Error ? err.message : '保存卡片失败', 'error');
    } finally {
      setWcSaving(false);
    }
  }

  async function handleDeleteWcCard(card: WildcardCard) {
    try {
      await deleteWildcardCard(card.type, card.name);
      setWcSelectedTokens((prev) => prev.filter((x) => x !== card.token));
      if (wcEditOrigName === card.name) startEditCard();
      await selectWcType(card.type);
      invalidateWildcardAutocompleteCache();
      onToast?.(`已删除卡片「${card.name}」`, 'info');
    } catch (err) {
      onToast?.(err instanceof Error ? err.message : '删除卡片失败', 'error');
    }
  }

  async function handleUploadCover(file: File) {
    const name = (wcEditOrigName || wcEditName).trim();
    if (!wcActiveType || !name) {
      onToast?.('请先保存卡片再上传封面', 'error');
      return;
    }
    try {
      const res = await uploadWildcardCover(wcActiveType, name, file);
      setWcEditCoverUrl(res.cover_url);
      await selectWcType(wcActiveType);
      invalidateWildcardAutocompleteCache();
      onToast?.('封面已更新', 'success');
    } catch (err) {
      onToast?.(err instanceof Error ? err.message : '上传封面失败', 'error');
    }
  }

  async function handlePickGalleryCover(assetId: string) {
    const name = (wcEditOrigName || wcEditName).trim();
    if (!wcActiveType || !name) {
      onToast?.('请先保存卡片再设置封面', 'error');
      return;
    }
    try {
      const res = await setWildcardCoverFromAsset(wcActiveType, name, assetId);
      setWcEditCoverUrl(res.cover_url);
      setWcShowAssetPicker(false);
      await selectWcType(wcActiveType);
      invalidateWildcardAutocompleteCache();
      onToast?.('已用画廊图片设为封面', 'success');
    } catch (err) {
      onToast?.(err instanceof Error ? err.message : '设置封面失败', 'error');
    }
  }

  async function handlePreviewWildcards(sampleToken?: string) {
    const source = sampleToken || (wcActiveType && wcEditOrigName ? `__${wcActiveType}/${wcEditOrigName}__` : wcEditTags);
    if (!source.trim()) return;
    try {
      const res = await previewWildcardExpansion(source);
      setWcPreviewResult(res.expanded || '(空)');
    } catch (err) {
      onToast?.(err instanceof Error ? err.message : '抽卡预览失败', 'error');
    }
  }

  const filteredWcCards = useMemo(() => {
    const q = wcSearch.trim().toLowerCase();
    if (!q) return wcCards;
    return wcCards.filter(
      (c) => c.name.toLowerCase().includes(q) || c.tags.toLowerCase().includes(q),
    );
  }, [wcCards, wcSearch]);

  const imageAssets = useMemo(
    () => gallery.filter((a) => !a.mime || a.mime.startsWith('image/')).slice(0, 24),
    [gallery],
  );

  return (
    <div
      className={styles.backdrop}
      role="dialog"
      aria-modal="true"
      aria-label="提示词库与 Wildcards 卡片库"
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div className={styles.modal} data-mobile-detail={isMobileDetail}>
        {/* Header */}
        <div className={styles.header}>
          <div className={styles.headerTop}>
            <div className={styles.headerTitleGroup}>
              {isMobileDetail && (
                <button
                  type="button"
                  className={styles.mobileBackBtn}
                  onClick={() => setWcMobileEditorOpen(false)}
                >
                  <ChevronLeft size={16} aria-hidden />
                  返回
                </button>
              )}
              <span className={styles.title}>
                <BookOpen size={17} aria-hidden />
                <span className={`${styles.titleText} ${styles.desktopOnly}`}>
                  提示词 &amp; Wildcards 卡片库
                </span>
                <span className={`${styles.titleText} ${styles.mobileOnly}`}>
                  {isMobileDetail
                    ? (wcEditOrigName ? `编辑 · ${wcEditOrigName}` : '新建 Wildcard 卡片')
                    : '提示词 & Wildcards'}
                </span>
              </span>
            </div>

            <div className={styles.mobileHeaderActions}>
              <button
                type="button"
                className={styles.mobileSettingsBtn}
                data-active={mobileSettingsOpen}
                aria-label="方言与过滤设置"
                aria-expanded={mobileSettingsOpen}
                onClick={() => {
                  setMobileCatSheetOpen(false);
                  setMobileSettingsOpen((v) => !v);
                }}
              >
                <SlidersHorizontal size={13} aria-hidden />
                <span>{dialect === 'anima' ? 'Booru' : 'MOSS'}</span>
              </button>
              <button type="button" className={styles.closeBtn} aria-label="关闭" onClick={onClose}>
                <X size={16} />
              </button>
            </div>
          </div>

          <div className={styles.tabBar} role="tablist">
            <button
              type="button"
              role="tab"
              aria-selected={tab === 'prompts'}
              className={styles.tabBtn}
              data-active={tab === 'prompts'}
              onClick={() => {
                setTab('prompts');
                setWcMobileEditorOpen(false);
                setMobileCatSheetOpen(false);
              }}
            >
              <BookOpen size={14} aria-hidden />
              提示词库
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={tab === 'wildcards'}
              className={styles.tabBtn}
              data-active={tab === 'wildcards'}
              onClick={() => {
                setTab('wildcards');
                setWcMobileEditorOpen(false);
                setMobileCatSheetOpen(false);
              }}
            >
              <Layers size={14} aria-hidden />
              Wildcards 卡片库
            </button>
          </div>
          <span className={`pill ${styles.desktopOnly}`}>目标：{targetLabel}</span>

          <div className={styles.headerRight}>
            <div className={styles.dialectGroup} role="group" aria-label="模型方言模式">
              <button
                type="button"
                className={styles.dialectBtn}
                data-active={dialect === 'anima'}
                onClick={() => setDialect('anima')}
              >
                Anima / Booru
              </button>
              <button
                type="button"
                className={styles.dialectBtn}
                data-active={dialect === 'natural'}
                onClick={() => setDialect('natural')}
              >
                Krea2 / MOSS
              </button>
            </div>

            {tab === 'prompts' && dialect === 'natural' && (
              <label className={styles.toggleChip} data-active={showNonAdapted}>
                <input
                  type="checkbox"
                  checked={showNonAdapted}
                  onChange={(e) => setShowNonAdapted(e.target.checked)}
                />
                <span>
                  显示 Booru/画师词
                  {!showNonAdapted && hiddenByDialectCount > 0 ? ` (+${hiddenByDialectCount})` : ''}
                </span>
              </label>
            )}

            <button type="button" className={styles.closeBtn} aria-label="关闭" onClick={onClose}>
              <X size={16} />
            </button>
          </div>
        </div>

        {/* Mobile Settings Popover */}
        {mobileSettingsOpen && (
          <div
            className={styles.mobileSettingsOverlay}
            onClick={(e) => {
              if (e.target === e.currentTarget) setMobileSettingsOpen(false);
            }}
          >
            <div className={styles.mobileSettingsSheet}>
              <div className={styles.mobileSettingsHead}>
                <span>方言与过滤设置</span>
                <span className="pill">目标：{targetLabel}</span>
                <button
                  type="button"
                  className={styles.closeBtn}
                  aria-label="收起设置"
                  onClick={() => setMobileSettingsOpen(false)}
                >
                  <X size={15} />
                </button>
              </div>

              <div className={styles.settingsGroup}>
                <span className={styles.settingsLabel}>模型方言模式</span>
                <div className={styles.dialectGroup} role="group" aria-label="模型方言模式">
                  <button
                    type="button"
                    className={styles.dialectBtn}
                    data-active={dialect === 'anima'}
                    onClick={() => setDialect('anima')}
                  >
                    Anima / Booru
                  </button>
                  <button
                    type="button"
                    className={styles.dialectBtn}
                    data-active={dialect === 'natural'}
                    onClick={() => setDialect('natural')}
                  >
                    Krea2 / MOSS
                  </button>
                </div>
              </div>

              {tab === 'prompts' && dialect === 'natural' && (
                <div className={styles.settingsGroup}>
                  <span className={styles.settingsLabel}>词条显示过滤</span>
                  <div className={styles.settingsRow}>
                    <label className={styles.toggleChip} data-active={showNonAdapted}>
                      <input
                        type="checkbox"
                        checked={showNonAdapted}
                        onChange={(e) => setShowNonAdapted(e.target.checked)}
                      />
                      <span>
                        显示 Booru/画师词
                        {!showNonAdapted && hiddenByDialectCount > 0 ? ` (+${hiddenByDialectCount})` : ''}
                      </span>
                    </label>
                  </div>
                </div>
              )}

              {tab === 'prompts' && dialect === 'anima' && (
                <div className={styles.settingsGroup}>
                  <span className={styles.settingsLabel}>Booru 输出格式</span>
                  <div className={styles.settingsRow}>
                    <select
                      className={styles.selectInput}
                      style={{ flex: 1 }}
                      aria-label="画师前缀"
                      value={artistPrefix}
                      onChange={(e) => setArtistPrefix(e.target.value as ArtistPrefixMode)}
                    >
                      <option value="@">画师前缀: @xxx (Anima)</option>
                      <option value="artist:">画师前缀: artist:xxx</option>
                      <option value="by ">画师前缀: by xxx</option>
                      <option value="none">画师无前缀</option>
                    </select>
                    <label className={styles.toggleChip} data-active={escapeParens}>
                      <input
                        type="checkbox"
                        checked={escapeParens}
                        onChange={(e) => setEscapeParens(e.target.checked)}
                      />
                      <span>括号转义 \( \)</span>
                    </label>
                  </div>
                </div>
              )}
            </div>
          </div>
        )}

        {/* Mobile All-Categories Overlay (Prompt Library & Wildcards) */}
        {mobileCatSheetOpen && (
          <div
            className={styles.mobileSettingsOverlay}
            onClick={(e) => {
              if (e.target === e.currentTarget) setMobileCatSheetOpen(false);
            }}
          >
            <div className={styles.mobileSettingsSheet}>
              <div className={styles.mobileSettingsHead}>
                <span>
                  {tab === 'prompts'
                    ? `选择提示词分类 (${allGroups.length})`
                    : `选择卡片分类 (${wcTypes.length})`}
                </span>
                <div className={styles.btnRow}>
                  <button
                    type="button"
                    className="button secondary small"
                    onClick={() => {
                      setMobileCatSheetOpen(false);
                      if (tab === 'prompts') setNewCatOpen(true);
                      else setWcNewTypeOpen(true);
                    }}
                  >
                    <Plus size={12} aria-hidden />
                    新建分类
                  </button>
                  <button
                    type="button"
                    className={styles.closeBtn}
                    aria-label="关闭分类列表"
                    onClick={() => setMobileCatSheetOpen(false)}
                  >
                    <X size={15} />
                  </button>
                </div>
              </div>

              {tab === 'prompts' ? (
                <div className={styles.catAllGrid}>
                  {allGroups.map((g) => (
                    <div
                      key={g.name}
                      className={styles.catAllItem}
                      data-active={g.name === currentGroup?.name}
                    >
                      <button
                        type="button"
                        className={styles.catAllItemMain}
                        onClick={() => {
                          setActiveCat(g.name);
                          setMobileCatSheetOpen(false);
                        }}
                      >
                        <span className={styles.catAllBtnLabel}>
                          {g.isCustom ? `⭐ ${g.name}` : g.name}
                        </span>
                        <span className={styles.catAllBtnCount}>{g.tags.length}</span>
                      </button>
                      {g.isCustom && (
                        <button
                          type="button"
                          className={styles.catAllDeleteBtn}
                          aria-label={`删除自定义分类 ${g.name}`}
                          title="删除自定义分类"
                          onClick={() => void handleDeleteCustomCategory(g.name)}
                        >
                          <Trash2 size={12} aria-hidden />
                        </button>
                      )}
                    </div>
                  ))}
                </div>
              ) : wcTypes.length === 0 ? (
                <p className="muted small">暂无卡片分类，可点击右上角「新建分类」。</p>
              ) : (
                <div className={styles.catAllGrid}>
                  {wcTypes.map((t) => (
                    <div
                      key={t}
                      className={styles.catAllItem}
                      data-active={t === wcActiveType}
                    >
                      <button
                        type="button"
                        className={styles.catAllItemMain}
                        onClick={() => {
                          void selectWcType(t);
                          setMobileCatSheetOpen(false);
                        }}
                      >
                        <span className={styles.catAllBtnLabel}>{t}</span>
                      </button>
                      <button
                        type="button"
                        className={styles.catAllDeleteBtn}
                        aria-label={`删除卡片分类 ${t}`}
                        title="删除分类"
                        onClick={() => void handleDeleteWcType(t)}
                      >
                        <Trash2 size={12} aria-hidden />
                      </button>
                    </div>
                  ))}
                </div>
              )}
            </div>
          </div>
        )}

        {tab === 'prompts' ? (
          <>
            <div className={styles.subBar}>
              <input
                type="text"
                className={styles.searchInput}
                value={search}
                onChange={(e) => setSearch(e.target.value)}
                placeholder="搜索当前分类的中英文提示词…"
              />
              {dialect === 'anima' && (
                <span className={styles.desktopOnly} style={{ display: 'inline-flex', gap: 8, alignItems: 'center' }}>
                  <select
                    className={styles.selectInput}
                    aria-label="画师前缀"
                    value={artistPrefix}
                    onChange={(e) => setArtistPrefix(e.target.value as ArtistPrefixMode)}
                  >
                    <option value="@">画师前缀: @xxx (Anima)</option>
                    <option value="artist:">画师前缀: artist:xxx</option>
                    <option value="by ">画师前缀: by xxx</option>
                    <option value="none">画师无前缀</option>
                  </select>
                  <label className={styles.toggleChip} data-active={escapeParens}>
                    <input
                      type="checkbox"
                      checked={escapeParens}
                      onChange={(e) => setEscapeParens(e.target.checked)}
                    />
                    <span>括号转义 \( \)</span>
                  </label>
                </span>
              )}
              <button
                type="button"
                className="button secondary small"
                onClick={() => {
                  setFavCat(activeCat || '默认');
                  setAddingFav((v) => !v);
                }}
              >
                <Star size={14} aria-hidden />
                <span className={styles.desktopOnly}>收藏提示词</span>
                <span className={styles.mobileOnly}>收藏</span>
              </button>
            </div>

            {addingFav && (
              <div className={styles.subBar} data-wrap-mobile="true">
                <input
                  type="text"
                  className={styles.searchInput}
                  placeholder="英文或自定义提示词（如 cinematic rim light）"
                  value={favText}
                  onChange={(e) => setFavText(e.target.value)}
                />
                <input
                  type="text"
                  className={styles.searchInput}
                  style={{ maxWidth: 200 }}
                  placeholder="中文备注（可选）"
                  value={favZh}
                  onChange={(e) => setFavZh(e.target.value)}
                />
                <input
                  type="text"
                  className={styles.searchInput}
                  style={{ maxWidth: 150 }}
                  placeholder="分类名"
                  value={favCat}
                  onChange={(e) => setFavCat(e.target.value)}
                />
                <button type="button" className="button small" onClick={() => void handleAddFavorite()}>
                  <Check size={14} aria-hidden />
                  保存
                </button>
                <button type="button" className="button secondary small" onClick={() => setAddingFav(false)}>
                  取消
                </button>
              </div>
            )}

            {newCatOpen && (
              <div className={styles.subBar}>
                <input
                  type="text"
                  className={styles.searchInput}
                  placeholder="输入新分类名称…"
                  value={newCatName}
                  onChange={(e) => setNewCatName(e.target.value)}
                  onKeyDown={(e) => {
                    if (e.key === 'Enter') void handleCreatePromptCategory();
                  }}
                  autoFocus
                />
                <button
                  type="button"
                  className="button small"
                  onClick={() => void handleCreatePromptCategory()}
                >
                  确定
                </button>
                <button
                  type="button"
                  className="button secondary small"
                  onClick={() => {
                    setNewCatOpen(false);
                    setNewCatName('');
                  }}
                >
                  取消
                </button>
              </div>
            )}

            <div className={styles.bodySidebar}>
              <div className={styles.sidebarBarWrap}>
                <aside className={styles.sidebar} aria-label="提示词分类">
                  {allGroups.map((g) => (
                    <button
                      key={g.name}
                      type="button"
                      className={styles.sideItem}
                      data-active={g.name === currentGroup?.name}
                      onClick={() => setActiveCat(g.name)}
                    >
                      <span>{g.isCustom ? `⭐ ${g.name}` : g.name}</span>
                      <span className={styles.sideActions}>
                        <span className={styles.sideItemCount}>{g.tags.length}</span>
                        {g.isCustom && (
                          <span
                            role="button"
                            tabIndex={0}
                            className={styles.miniIconBtn}
                            title="删除自定义分类"
                            onClick={(e) => {
                              e.stopPropagation();
                              void handleDeleteCustomCategory(g.name);
                            }}
                            onKeyDown={(e) => {
                              if (e.key === 'Enter' || e.key === ' ') {
                                e.stopPropagation();
                                void handleDeleteCustomCategory(g.name);
                              }
                            }}
                          >
                            <Trash2 size={12} />
                          </span>
                        )}
                      </span>
                    </button>
                  ))}
                  <button
                    type="button"
                    className={styles.sideItem}
                    onClick={() => setNewCatOpen((v) => !v)}
                  >
                    <span><Plus size={13} style={{ verticalAlign: -2 }} /> 新建分类</span>
                  </button>
                </aside>
                <button
                  type="button"
                  className={styles.catExpandBtn}
                  aria-label="展开全部提示词分类"
                  aria-expanded={mobileCatSheetOpen}
                  onClick={() => {
                    setMobileSettingsOpen(false);
                    setMobileCatSheetOpen((v) => !v);
                  }}
                >
                  <LayoutGrid size={13} aria-hidden />
                  <span>全部</span>
                </button>
              </div>

              <div className={styles.mainPane}>
                <div className={styles.scrollPane}>
                  {dialect === 'natural' && !showNonAdapted && hiddenByDialectCount > 0 && (
                    <div className={styles.infoBanner}>
                      <span>
                        当前为 <strong>Krea 2 / MOSS 自然语言模式</strong>，已默认收起 {hiddenByDialectCount} 条 Booru 质量/评分/画师词条，避免污染自然语言编码器。
                      </span>
                      <button
                        type="button"
                        className="button secondary small"
                        onClick={() => setShowNonAdapted(true)}
                      >
                        显示这 {hiddenByDialectCount} 条词条
                      </button>
                    </div>
                  )}

                  <div className={styles.tagWrap}>
                    {visibleTags.map((tag) => {
                      const selected = isTagSelected(tag.en);
                      const isMismatch =
                        dialect === 'natural' && (tag.kind === 'booru_quality' || tag.kind === 'artist');
                      return (
                        <button
                          key={tag.en}
                          type="button"
                          className={styles.tagChip}
                          data-selected={selected}
                          data-dialect-mismatch={isMismatch}
                          onClick={() => toggleTagSelection(tag)}
                        >
                          <span>{tag.en}</span>
                          {tag.zh ? <span className={styles.tagChipZh}>{tag.zh}</span> : null}
                          {tag.kind === 'artist' ? <span className={styles.tagChipMeta}>画师</span> : null}
                          {tag.kind === 'booru_quality' ? <span className={styles.tagChipMeta}>Booru</span> : null}
                          {tag.isFavorite && (
                            <span
                              role="button"
                              tabIndex={0}
                              className={styles.miniIconBtn}
                              title="取消收藏"
                              onClick={(e) => {
                                e.stopPropagation();
                                void handleDeleteFavorite(tag.en);
                              }}
                              onKeyDown={(e) => {
                                if (e.key === 'Enter' || e.key === ' ') {
                                  e.stopPropagation();
                                  void handleDeleteFavorite(tag.en);
                                }
                              }}
                            >
                              <X size={12} />
                            </span>
                          )}
                        </button>
                      );
                    })}
                    {visibleTags.length === 0 && (
                      <p className="muted small">当前筛选条件下没有匹配的提示词。</p>
                    )}
                  </div>
                </div>
              </div>
            </div>

            <div className={styles.footer}>
              <div className={styles.basketChips} data-empty={selectedTags.length === 0}>
                {selectedTags.length === 0 ? (
                  <span className={`muted small ${styles.footerEmptyHint}`}>
                    点击上方词条多选，然后追加或覆盖填入「{targetLabel}」。
                  </span>
                ) : (
                  selectedTags.map((item) => (
                    <span key={item.raw} className={styles.basketItem}>
                      <span>
                        {formatTagForDialect(item.raw, {
                          dialect,
                          isArtist: item.isArtist,
                          artistPrefix,
                          escapeParens,
                        })}
                      </span>
                      <button
                        type="button"
                        className={styles.miniIconBtn}
                        onClick={() => setSelectedTags((prev) => prev.filter((x) => x.raw !== item.raw))}
                      >
                        <X size={11} />
                      </button>
                    </span>
                  ))
                )}
              </div>
              <div className={styles.btnRow}>
                <button
                  type="button"
                  className="button secondary small"
                  disabled={selectedTags.length === 0}
                  onClick={() => setSelectedTags([])}
                >
                  清空
                </button>
                <button
                  type="button"
                  className="button secondary small"
                  disabled={selectedTags.length === 0}
                  onClick={() => {
                    onReplace(formatSelectedForOutput());
                    onClose();
                  }}
                >
                  覆盖填入
                </button>
                <button
                  type="button"
                  className={`button small ${styles.footerPrimaryBtn}`}
                  disabled={selectedTags.length === 0}
                  onClick={() => {
                    onAppend(formatSelectedForOutput());
                    onClose();
                  }}
                >
                  追加选中 ({selectedTags.length})
                </button>
              </div>
            </div>
          </>
        ) : (
          /* Tab 2: Wildcards Card Library (Full Dynamic Expansion) */
          <>
            <div className={styles.subBar}>
              <input
                type="text"
                className={styles.searchInput}
                value={wcSearch}
                onChange={(e) => setWcSearch(e.target.value)}
                placeholder="搜索卡片名称或内容…"
              />
              {wcActiveType && (
                <span className={styles.desktopOnly} style={{ display: 'inline-flex', gap: 8, alignItems: 'center' }}>
                  <button
                    type="button"
                    className="button secondary small"
                    onClick={() => {
                      onAppend([`__${wcActiveType}/随机__`]);
                      onToast?.(`已插入动态随机抽卡 __${wcActiveType}/随机__`, 'success');
                    }}
                  >
                    <Dices size={14} aria-hidden />
                    插入 __随机__
                  </button>
                  <button
                    type="button"
                    className="button secondary small"
                    onClick={() => {
                      onAppend([`__${wcActiveType}/顺序__`]);
                      onToast?.(`已插入动态顺序轮换 __${wcActiveType}/顺序__`, 'success');
                    }}
                  >
                    <RefreshCw size={14} aria-hidden />
                    插入 __顺序__
                  </button>
                </span>
              )}
              <button
                type="button"
                className="button small"
                onClick={() => {
                  startEditCard();
                  setWcMobileEditorOpen(true);
                }}
              >
                <Plus size={14} aria-hidden />
                新建卡片
              </button>
            </div>

            {wcNewTypeOpen && (
              <div className={styles.subBar}>
                <input
                  type="text"
                  className={styles.searchInput}
                  placeholder="新卡片分类名（如：服装、画风）"
                  value={wcNewTypeName}
                  onChange={(e) => setWcNewTypeName(e.target.value)}
                  onKeyDown={(e) => {
                    if (e.key === 'Enter') void handleCreateWcType();
                  }}
                  autoFocus
                />
                <button type="button" className="button small" onClick={() => void handleCreateWcType()}>
                  新建
                </button>
                <button
                  type="button"
                  className="button secondary small"
                  onClick={() => {
                    setWcNewTypeOpen(false);
                    setWcNewTypeName('');
                  }}
                >
                  取消
                </button>
              </div>
            )}

            <div className={styles.wcBodySplit}>
              {/* Left: Wildcard categories */}
              <div className={styles.sidebarBarWrap}>
                <aside className={styles.sidebar} aria-label="Wildcards 分类">
                  {wcTypes.map((t, idx) => (
                    <button
                      key={t}
                      type="button"
                      className={styles.sideItem}
                      data-active={t === wcActiveType}
                      onClick={() => void selectWcType(t)}
                    >
                      <span style={{ overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>{t}</span>
                      <span className={styles.sideActions}>
                        {idx > 0 && (
                          <span
                            role="button"
                            tabIndex={0}
                            className={styles.miniIconBtn}
                            title="上移"
                            onClick={(e) => {
                              e.stopPropagation();
                              void handleMoveWcType(idx, -1);
                            }}
                          >
                            <ArrowUp size={11} />
                          </span>
                        )}
                        {idx < wcTypes.length - 1 && (
                          <span
                            role="button"
                            tabIndex={0}
                            className={styles.miniIconBtn}
                            title="下移"
                            onClick={(e) => {
                              e.stopPropagation();
                              void handleMoveWcType(idx, 1);
                            }}
                          >
                            <ArrowDown size={11} />
                          </span>
                        )}
                        <span
                          role="button"
                          tabIndex={0}
                          className={styles.miniIconBtn}
                          title="删除分类"
                          onClick={(e) => {
                            e.stopPropagation();
                            void handleDeleteWcType(t);
                          }}
                        >
                          <Trash2 size={11} />
                        </span>
                      </span>
                    </button>
                  ))}
                  <button
                    type="button"
                    className={styles.sideItem}
                    onClick={() => setWcNewTypeOpen((v) => !v)}
                  >
                    <span><FolderPlus size={13} style={{ verticalAlign: -2 }} /> 新建分类</span>
                  </button>
                </aside>
                <button
                  type="button"
                  className={styles.catExpandBtn}
                  aria-label="展开全部卡片分类"
                  aria-expanded={mobileCatSheetOpen}
                  onClick={() => {
                    setMobileSettingsOpen(false);
                    setMobileCatSheetOpen((v) => !v);
                  }}
                >
                  <LayoutGrid size={13} aria-hidden />
                  <span>全部</span>
                </button>
              </div>

              {/* Center: Card grid */}
              <div className={styles.mainPane}>
                <div className={styles.scrollPane}>
                  {wcActiveType && (
                    <div className={`${styles.btnRow} ${styles.mobileOnly}`} style={{ marginBottom: 8 }}>
                      <button
                        type="button"
                        className="button secondary small"
                        onClick={() => {
                          onAppend([`__${wcActiveType}/随机__`]);
                          onToast?.(`已插入动态随机抽卡 __${wcActiveType}/随机__`, 'success');
                        }}
                      >
                        <Dices size={14} aria-hidden />
                        插入 __随机__
                      </button>
                      <button
                        type="button"
                        className="button secondary small"
                        onClick={() => {
                          onAppend([`__${wcActiveType}/顺序__`]);
                          onToast?.(`已插入动态顺序轮换 __${wcActiveType}/顺序__`, 'success');
                        }}
                      >
                        <RefreshCw size={14} aria-hidden />
                        插入 __顺序__
                      </button>
                    </div>
                  )}
                  <div className={styles.infoBanner}>
                    <span>
                      提示词中写入 <code>__分类/卡片__</code>、<code>__分类/随机__</code> 或 <code>__分类/顺序__</code>，后端会在提交给 ComfyUI 前自动展开（批量出图时每张独立抽卡）。多行卡片每次随机抽 1 行。
                    </span>
                  </div>
                  {wcLoading ? (
                    <p className="muted small">加载中…</p>
                  ) : !wcActiveType ? (
                    <p className="muted small">还没有卡片分类，先点击「新建分类」创建你的第一组 Wildcards。</p>
                  ) : filteredWcCards.length === 0 ? (
                    <p className="muted small">当前分类「{wcActiveType}」下暂无卡片，可点击「新建卡片」创建并保存。</p>
                  ) : (
                    <div className={styles.gridCards}>
                      {filteredWcCards.map((card) => {
                        const selected = wcSelectedTokens.includes(card.token);
                        return (
                          <div
                            key={card.token}
                            className={styles.visualCard}
                            data-active={selected || wcEditOrigName === card.name}
                            onClick={() => {
                              startEditCard(card);
                              setWcMobileEditorOpen(true);
                            }}
                          >
                            <div className={`${styles.cardMedia} ${styles.cardMediaSquare}`}>
                              {card.has_cover ? (
                                <img src={card.cover_url} alt={card.name} loading="lazy" />
                              ) : (
                                <div className={styles.cardFallback}>
                                  {card.tags.replace(/\s+/g, ' ').slice(0, 60) || '(空卡片)'}
                                </div>
                              )}
                              <span className={styles.cardBadge}>
                                {card.line_count > 1 ? `${card.line_count} 行抽卡` : '单行'}
                              </span>
                            </div>
                            <div className={styles.cardCaption}>
                              <strong>{card.name}</strong>
                              <small>{card.token}</small>
                              <div className={styles.btnRow} style={{ marginTop: 4 }}>
                                <button
                                  type="button"
                                  className="button secondary small"
                                  style={{ padding: '2px 6px', fontSize: '0.7rem' }}
                                  onClick={(e) => {
                                    e.stopPropagation();
                                    setWcSelectedTokens((prev) =>
                                      prev.includes(card.token)
                                        ? prev.filter((x) => x !== card.token)
                                        : [...prev, card.token],
                                    );
                                  }}
                                >
                                  {selected ? '已选' : '选中'}
                                </button>
                                <button
                                  type="button"
                                  className="button secondary small"
                                  style={{ padding: '2px 6px', fontSize: '0.7rem' }}
                                  title="直接展开第一行/全部词条插入"
                                  onClick={(e) => {
                                    e.stopPropagation();
                                    const firstLine = card.tags
                                      .split('\n')
                                      .map((s) => s.trim())
                                      .find((s) => s && !s.startsWith('#'));
                                    if (firstLine) {
                                      onAppend([firstLine]);
                                      onToast?.(`已展开填入「${card.name}」`, 'success');
                                    }
                                  }}
                                >
                                  展开
                                </button>
                                <button
                                  type="button"
                                  className={styles.miniIconBtn}
                                  title="删除卡片"
                                  onClick={(e) => {
                                    e.stopPropagation();
                                    void handleDeleteWcCard(card);
                                  }}
                                >
                                  <Trash2 size={12} />
                                </button>
                              </div>
                            </div>
                          </div>
                        );
                      })}
                    </div>
                  )}
                </div>
              </div>

              {/* Right: Card editor */}
              <div className={styles.wcEditorPane}>
                <div className={styles.sectionLabel}>
                  <span>{wcEditOrigName ? `编辑卡片 · ${wcEditOrigName}` : '新建 Wildcard 卡片'}</span>
                  {wcActiveType ? <span className="pill">{wcActiveType}</span> : null}
                </div>

                <div className={styles.coverPreviewBox}>
                  {wcEditCoverUrl ? (
                    <img src={wcEditCoverUrl} alt="封面预览" />
                  ) : (
                    <span>暂无封面图（保存卡片后可上传或从画廊选图）</span>
                  )}
                </div>

                <div className={styles.btnRow}>
                  <input
                    ref={coverFileRef}
                    type="file"
                    accept="image/png,image/jpeg,image/webp,image/gif"
                    style={{ display: 'none' }}
                    onChange={(e) => {
                      const f = e.target.files?.[0];
                      if (f) void handleUploadCover(f);
                      e.target.value = '';
                    }}
                  />
                  <button
                    type="button"
                    className="button secondary small"
                    disabled={!wcEditOrigName}
                    onClick={() => coverFileRef.current?.click()}
                  >
                    <Upload size={13} aria-hidden />
                    上传封面
                  </button>
                  {imageAssets.length > 0 && (
                    <button
                      type="button"
                      className="button secondary small"
                      disabled={!wcEditOrigName}
                      onClick={() => setWcShowAssetPicker((v) => !v)}
                    >
                      <ImageIcon size={13} aria-hidden />
                      从画廊选图
                    </button>
                  )}
                </div>

                {wcShowAssetPicker && (
                  <div className={styles.assetPickGrid}>
                    {imageAssets.map((asset) => (
                      <button
                        key={asset.id}
                        type="button"
                        className={styles.assetPickBtn}
                        onClick={() => void handlePickGalleryCover(asset.id)}
                      >
                        <img
                          src={asset.thumbnail_url || asset.download_url || `/api/assets/${encodeURIComponent(asset.id)}/thumbnail`}
                          alt={asset.filename || ''}
                          loading="lazy"
                        />
                      </button>
                    ))}
                  </div>
                )}

                <div className={styles.fieldRow}>
                  <label htmlFor="wc-card-name">卡片名称</label>
                  <input
                    id="wc-card-name"
                    type="text"
                    placeholder="如：海边光影、泳装合集"
                    value={wcEditName}
                    onChange={(e) => setWcEditName(e.target.value)}
                  />
                </div>

                <div className={styles.fieldRow}>
                  <label htmlFor="wc-card-tags">提示词内容（每行一条，多行时每次生图随机抽 1 行，# 开头为注释）</label>
                  <textarea
                    id="wc-card-tags"
                    placeholder={'golden hour, warm sunlight, lens flare\nblue hour, neon reflections, moody rain'}
                    value={wcEditTags}
                    onChange={(e) => setWcEditTags(e.target.value)}
                  />
                </div>

                <div className={styles.btnRow}>
                  <button
                    type="button"
                    className="button small"
                    disabled={wcSaving || !wcActiveType}
                    onClick={() => void handleSaveWcCard()}
                  >
                    <Save size={14} aria-hidden />
                    {wcSaving ? '保存中…' : '保存卡片'}
                  </button>
                  <button
                    type="button"
                    className="button secondary small"
                    disabled={!wcEditOrigName}
                    onClick={() => void handlePreviewWildcards()}
                  >
                    <Dices size={14} aria-hidden />
                    抽卡预览
                  </button>
                </div>

                {wcPreviewResult && (
                  <div className={styles.promptBox}>
                    <div className="muted small" style={{ marginBottom: 4 }}>本次模拟抽卡展开结果：</div>
                    {wcPreviewResult}
                  </div>
                )}
              </div>
            </div>

            <div className={styles.footer} data-hide-mobile-detail="true">
              <div className={styles.basketChips} data-empty={wcSelectedTokens.length === 0}>
                {wcSelectedTokens.length === 0 ? (
                  <span className={`muted small ${styles.footerEmptyHint}`}>
                    勾选卡片后可批量插入动态抽卡标签，或在输入框直接敲 __ 联想插入。
                  </span>
                ) : (
                  wcSelectedTokens.map((tok) => (
                    <span key={tok} className={styles.basketItem}>
                      <span>{tok}</span>
                      <button
                        type="button"
                        className={styles.miniIconBtn}
                        onClick={() => setWcSelectedTokens((prev) => prev.filter((x) => x !== tok))}
                      >
                        <X size={11} />
                      </button>
                    </span>
                  ))
                )}
              </div>
              <div className={styles.btnRow}>
                <button
                  type="button"
                  className="button secondary small"
                  disabled={wcSelectedTokens.length === 0}
                  onClick={() => setWcSelectedTokens([])}
                >
                  清空
                </button>
                <button
                  type="button"
                  className={`button small ${styles.footerPrimaryBtn}`}
                  disabled={wcSelectedTokens.length === 0}
                  onClick={() => {
                    onAppend(wcSelectedTokens);
                    onClose();
                  }}
                >
                  插入动态卡片 ({wcSelectedTokens.length})
                </button>
              </div>
            </div>
          </>
        )}
      </div>
    </div>
  );
}
