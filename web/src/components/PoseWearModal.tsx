import { useEffect, useMemo, useRef, useState } from 'react';
import {
  ChevronLeft,
  Copy,
  Dices,
  LayoutGrid,
  Lock,
  Puzzle,
  RefreshCw,
  Search,
  ShoppingBasket,
  SlidersHorizontal,
  Unlock,
  X,
  Zap,
} from 'lucide-react';
import {
  drawPoseWearBlindbox,
  fetchPoseWearList,
  fetchPoseWearMeta,
  type PoseWearCatalogMeta,
  type PoseWearItem,
} from '../lib/prompt-library-api';
import { formatTagForDialect, type PromptDialect } from '../lib/prompt-dialect';
import { useBodyScrollLock } from '../lib/modal-scroll-lock';
import styles from './PromptLibraryModals.module.css';

interface PoseWearModalProps {
  targetLabel: string;
  initialDialect: PromptDialect;
  onAppend: (tags: string[]) => void;
  onReplace: (tags: string[]) => void;
  onClose: () => void;
  onToast?: (message: string, tone?: 'info' | 'success' | 'error') => void;
}

interface BasketEntry {
  uid: string;
  label: string;
  prompt: string;
}

interface SlotDef {
  key: string;
  label: string;
  defaultAnima: boolean;
  defaultNatural: boolean;
  adultOnly?: boolean;
}

const SLOT_DEFS: SlotDef[] = [
  { key: 'character', label: '👤 角色/人物', defaultAnima: true, defaultNatural: false },
  { key: 'poses', label: '🕺 姿势', defaultAnima: true, defaultNatural: true },
  { key: 'outfit', label: '👗 服装', defaultAnima: true, defaultNatural: true },
  { key: 'expressions', label: '😊 表情', defaultAnima: true, defaultNatural: true },
  { key: 'scenes', label: '🏞️ 场景', defaultAnima: false, defaultNatural: true },
  { key: 'lights', label: '💡 光影', defaultAnima: false, defaultNatural: true },
  { key: 'hair', label: '💇 发型', defaultAnima: false, defaultNatural: false },
  { key: 'body_parts', label: '🧬 身体部位', defaultAnima: false, defaultNatural: false },
  { key: 'camera', label: '🎥 镜头画幅', defaultAnima: false, defaultNatural: false },
  { key: 'accessories', label: '🧦 配饰鞋袜', defaultAnima: false, defaultNatural: false },
  { key: 'art_style', label: '🖌️ 质感媒介', defaultAnima: false, defaultNatural: false },
  { key: 'props', label: '🎸 道具', defaultAnima: false, defaultNatural: false },
  { key: 'furniture', label: '🪑 家具', defaultAnima: false, defaultNatural: false },
  { key: 'adult_props', label: '🎀 情趣道具 (18+)', defaultAnima: false, defaultNatural: false, adultOnly: true },
];

const CHAR_SERIES_OPTS: Array<[string, string]> = [
  ['all', '全部热门角色 (6100+)'],
  ['blue_archive', '蔚蓝档案'],
  ['genshin_impact', '原神'],
  ['honkai:_star_rail', '崩坏：星穹铁道'],
  ['arknights', '明日方舟'],
  ['azur_lane', '碧蓝航线'],
  ['umamusume', '赛马娘'],
  ['fate', 'FGO / Fate'],
  ['zenless_zone_zero', '绝区零'],
  ['wuthering_waves', '鸣潮'],
];

const LINEART_CATALOGS = new Set(['poses', 'depths', 'dynasties', 'expressions', 'furniture', 'lights', 'props', 'scenes']);

function buildPromptForDialect(rawPrompt: string, dialect: PromptDialect): string {
  const parts = String(rawPrompt || '')
    .split(',')
    .map((s) => s.trim())
    .filter(Boolean);
  return parts
    .map((p) =>
      formatTagForDialect(p, {
        dialect,
        escapeParens: dialect === 'anima',
      }),
    )
    .filter(Boolean)
    .join(', ');
}

function PoseThumb({
  src,
  alt,
  fallback,
  contain = false,
  badge,
}: {
  src: string;
  alt: string;
  fallback: string;
  contain?: boolean;
  badge?: string;
}) {
  const [failed, setFailed] = useState(false);
  useEffect(() => {
    setFailed(false);
  }, [src]);

  return (
    <div className={`${styles.cardMedia} ${contain ? styles.cardMediaContain : ''}`}>
      {src && !failed ? (
        <img src={src} alt={alt} loading="lazy" onError={() => setFailed(true)} />
      ) : (
        <div className={styles.cardFallback}>{fallback}</div>
      )}
      {badge ? <span className={`${styles.cardBadge} ${styles.cardBadgeBottom}`}>{badge}</span> : null}
    </div>
  );
}

export function PoseWearModal({
  targetLabel,
  initialDialect,
  onAppend,
  onReplace,
  onClose,
  onToast,
}: PoseWearModalProps) {
  useBodyScrollLock(true);

  const [activeTab, setActiveTab] = useState<'browse' | 'draw'>('browse');
  const [dialect, setDialect] = useState<PromptDialect>(initialDialect);
  // 方言适配：自然语言模式下默认不显示 Booru 专属分类（角色 / 全量词典），提供显式开关随时展示
  const [showBooruCatalogs, setShowBooruCatalogs] = useState<boolean>(initialDialect === 'anima');

  const [catalogs, setCatalogs] = useState<PoseWearCatalogMeta[]>([]);
  const [currentCatalog, setCurrentCatalog] = useState<string>('poses');
  const [currentSubCat, setCurrentSubCat] = useState<string>('');
  const [searchDraft, setSearchDraft] = useState<string>('');
  const [appliedQuery, setAppliedQuery] = useState<string>('');
  const [adultMode, setAdultMode] = useState<'all' | 'safe' | 'adult_only'>('all');
  const [page, setPage] = useState<number>(1);
  const [totalPages, setTotalPages] = useState<number>(1);
  const [totalItems, setTotalItems] = useState<number>(0);
  const [items, setItems] = useState<PoseWearItem[]>([]);
  const [loadingBrowse, setLoadingBrowse] = useState<boolean>(false);
  const [selectedItem, setSelectedItem] = useState<PoseWearItem | null>(null);
  const [selectedAngleIdx, setSelectedAngleIdx] = useState<number>(0);
  const [heroImgFailed, setHeroImgFailed] = useState<boolean>(false);
  const [lightbox, setLightbox] = useState<{ src: string; title: string } | null>(null);

  const [basket, setBasket] = useState<BasketEntry[]>([]);

  // --- Blindbox state ---
  const [charMode, setCharMode] = useState<'anime_char' | 'oc'>(initialDialect === 'anima' ? 'anime_char' : 'oc');
  const [charSeries, setCharSeries] = useState<string>('all');
  const [poseLib, setPoseLib] = useState<'poses' | 'depths'>('poses');
  const [peopleMode, setPeopleMode] = useState<'solo' | 'couple' | 'all'>('solo');
  const [outfitPool, setOutfitPool] = useState<'anime' | 'costumes' | 'dynasties'>(
    initialDialect === 'anima' ? 'anime' : 'costumes',
  );
  const [drawAdultMode, setDrawAdultMode] = useState<'all' | 'safe' | 'adult_only'>('all');
  const [slotEnabled, setSlotEnabled] = useState<Record<string, boolean>>(() =>
    Object.fromEntries(
      SLOT_DEFS.map((s) => [s.key, initialDialect === 'anima' ? s.defaultAnima : s.defaultNatural]),
    ),
  );
  const [slotLocked, setSlotLocked] = useState<Record<string, boolean>>({});
  const [slotData, setSlotData] = useState<Record<string, PoseWearItem>>({});
  const [drawLoading, setDrawLoading] = useState<boolean>(false);

  const [mobileSettingsOpen, setMobileSettingsOpen] = useState<boolean>(false);
  const [mobileCatSheetOpen, setMobileCatSheetOpen] = useState<boolean>(false);
  const [mobileDetailOpen, setMobileDetailOpen] = useState<boolean>(false);
  const [mobileBlindboxConfigOpen, setMobileBlindboxConfigOpen] = useState<boolean>(false);
  const catScrollRef = useRef<HTMLDivElement>(null);

  const isMobileDetail = activeTab === 'browse' && mobileDetailOpen && Boolean(selectedItem);
  const activeMobileFilterCount = (currentSubCat ? 1 : 0) + (adultMode !== 'all' ? 1 : 0);
  const enabledSlotCount = useMemo(
    () => SLOT_DEFS.filter((s) => slotEnabled[s.key]).length,
    [slotEnabled],
  );

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        if (lightbox) setLightbox(null);
        else if (mobileCatSheetOpen) setMobileCatSheetOpen(false);
        else if (mobileSettingsOpen) setMobileSettingsOpen(false);
        else if (isMobileDetail && window.matchMedia('(max-width: 900px)').matches) setMobileDetailOpen(false);
        else onClose();
      }
    };
    document.addEventListener('keydown', onKey);
    return () => document.removeEventListener('keydown', onKey);
  }, [lightbox, mobileCatSheetOpen, mobileSettingsOpen, isMobileDetail, onClose]);

  useEffect(() => {
    setShowBooruCatalogs(dialect === 'anima');
    if (dialect === 'natural') {
      setCharMode('oc');
      setOutfitPool('costumes');
    } else {
      setCharMode('anime_char');
      setOutfitPool('anime');
    }
  }, [dialect]);

  useEffect(() => {
    let alive = true;
    void fetchPoseWearMeta()
      .then((res) => {
        if (!alive) return;
        setCatalogs(res.catalogs || []);
      })
      .catch((err) => {
        onToast?.(err instanceof Error ? err.message : '加载搭配词库目录失败', 'error');
      });
    return () => { alive = false; };
  }, [onToast]);

  const visibleCatalogs = useMemo(() => {
    if (dialect === 'anima' || showBooruCatalogs) return catalogs;
    return catalogs.filter((c) => !c.booru_specific);
  }, [catalogs, dialect, showBooruCatalogs]);

  const hiddenCatalogCount = useMemo(
    () => (dialect === 'natural' && !showBooruCatalogs ? catalogs.filter((c) => c.booru_specific).length : 0),
    [catalogs, dialect, showBooruCatalogs],
  );

  useEffect(() => {
    if (!visibleCatalogs.length) return;
    if (!visibleCatalogs.some((c) => c.key === currentCatalog)) {
      setCurrentCatalog(visibleCatalogs[0].key);
      setCurrentSubCat('');
      setPage(1);
    }
  }, [visibleCatalogs, currentCatalog]);

  useEffect(() => {
    const activeEl = catScrollRef.current?.querySelector<HTMLElement>('[data-active="true"]');
    activeEl?.scrollIntoView({ behavior: 'smooth', inline: 'center', block: 'nearest' });
  }, [currentCatalog, visibleCatalogs.length]);

  const activeCatalogMeta = useMemo(
    () => catalogs.find((c) => c.key === currentCatalog) || null,
    [catalogs, currentCatalog],
  );

  useEffect(() => {
    if (activeTab !== 'browse') return;
    let alive = true;
    setLoadingBrowse(true);
    void fetchPoseWearList({
      catalog: currentCatalog,
      cat: currentSubCat,
      q: appliedQuery,
      adult: adultMode,
      page,
      limit: 20,
    })
      .then((res) => {
        if (!alive) return;
        setItems(res.items || []);
        setTotalItems(res.total || 0);
        setTotalPages(res.total_pages || 1);
        setPage(res.page || 1);
        if (res.items?.length) {
          setSelectedItem((prev) => (prev && res.items.some((x) => x.id === prev.id) ? prev : res.items[0]));
        } else {
          setSelectedItem(null);
        }
      })
      .catch((err) => {
        if (alive) onToast?.(err instanceof Error ? err.message : '查询搭配词库失败', 'error');
      })
      .finally(() => {
        if (alive) setLoadingBrowse(false);
      });
    return () => { alive = false; };
  }, [activeTab, currentCatalog, currentSubCat, appliedQuery, adultMode, page, onToast]);

  useEffect(() => {
    setSelectedAngleIdx(0);
    setHeroImgFailed(false);
  }, [selectedItem?.id]);

  const activeAngle = selectedItem?.angles?.[selectedAngleIdx] || null;
  const computedPrompt = useMemo(() => {
    if (!selectedItem) return '';
    let base = selectedItem.prompt || '';
    if (activeAngle?.en && !base.toLowerCase().includes(activeAngle.en.toLowerCase())) {
      base = base ? `${base}, ${activeAngle.en}` : activeAngle.en;
    }
    return buildPromptForDialect(base, dialect);
  }, [selectedItem, activeAngle, dialect]);

  const activeHeroUrl = activeAngle?.full_url || activeAngle?.thumb_url || selectedItem?.full_url || selectedItem?.thumb_url || '';

  function addToBasket(uid: string, label: string, prompt: string) {
    if (!prompt.trim()) return;
    setBasket((prev) => {
      if (prev.some((x) => x.uid === uid)) return prev;
      return [...prev, { uid, label, prompt }];
    });
    onToast?.(`已加入搭配篮：${label}`, 'success');
  }

  async function handleDrawAll(singleSlotKey?: string) {
    const targetSlots = singleSlotKey
      ? [singleSlotKey]
      : SLOT_DEFS.filter((s) => slotEnabled[s.key] && !slotLocked[s.key]).map((s) => s.key);
    if (!targetSlots.length) {
      onToast?.('请至少勾选一个未锁定的槽位', 'info');
      return;
    }
    setDrawLoading(true);
    try {
      const exclude = Object.values(slotData)
        .map((x) => x.id)
        .filter(Boolean);
      const res = await drawPoseWearBlindbox({
        slots: targetSlots,
        char_mode: charMode,
        char_series: charSeries,
        pose_lib: poseLib,
        people: peopleMode,
        outfit: outfitPool,
        adult: drawAdultMode,
        exclude,
      });
      setSlotData((prev) => ({ ...prev, ...(res.slots || {}) }));
    } catch (err) {
      onToast?.(err instanceof Error ? err.message : '盲盒抽取失败', 'error');
    } finally {
      setDrawLoading(false);
    }
  }

  const blindboxPrompts = useMemo(() => {
    const out: string[] = [];
    for (const def of SLOT_DEFS) {
      if (!slotEnabled[def.key]) continue;
      const item = slotData[def.key];
      if (!item?.prompt) continue;
      const formatted = buildPromptForDialect(item.prompt, dialect);
      if (formatted) out.push(formatted);
    }
    return out;
  }, [slotEnabled, slotData, dialect]);

  const totalCatalogCount = useMemo(() => catalogs.reduce((acc, c) => acc + c.total, 0), [catalogs]);
  const isTextOnlyCatalog = Boolean(
    selectedItem && !selectedItem.thumb_url && !(selectedItem.angles && selectedItem.angles.length > 0),
  );
  const isLineart = LINEART_CATALOGS.has(currentCatalog);

  return (
    <div
      className={styles.backdrop}
      role="dialog"
      aria-modal="true"
      aria-label="角色·姿势·服装·场景搭配词库"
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
                  onClick={() => setMobileDetailOpen(false)}
                >
                  <ChevronLeft size={16} aria-hidden />
                  返回
                </button>
              )}
              <span className={styles.title}>
                <Puzzle size={17} aria-hidden />
                <span className={`${styles.titleText} ${styles.desktopOnly}`}>
                  角色·姿势·服装·场景搭配词库
                </span>
                <span className={`${styles.titleText} ${styles.mobileOnly}`}>
                  {isMobileDetail ? (selectedItem?.title_zh || '词条详情') : '姿势·服装·场景词库'}
                </span>
              </span>
            </div>

            <div className={styles.mobileHeaderActions}>
              <button
                type="button"
                className={styles.mobileSettingsBtn}
                data-active={mobileSettingsOpen}
                aria-label="方言与筛选设置"
                aria-expanded={mobileSettingsOpen}
                onClick={() => {
                  setMobileCatSheetOpen(false);
                  setMobileSettingsOpen((v) => !v);
                }}
              >
                <SlidersHorizontal size={13} aria-hidden />
                <span>{dialect === 'anima' ? 'Booru' : 'MOSS'}</span>
                {activeTab === 'browse' && activeMobileFilterCount > 0 && (
                  <span className={styles.filterBadgeDot}>{activeMobileFilterCount}</span>
                )}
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
              aria-selected={activeTab === 'browse'}
              className={styles.tabBtn}
              data-active={activeTab === 'browse'}
              onClick={() => {
                setActiveTab('browse');
                setMobileDetailOpen(false);
                setMobileCatSheetOpen(false);
              }}
            >
              分类词库挑 ({totalCatalogCount > 1000 ? `${(totalCatalogCount / 10000).toFixed(1)}万+` : totalCatalogCount})
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={activeTab === 'draw'}
              className={styles.tabBtn}
              data-active={activeTab === 'draw'}
              onClick={() => {
                setActiveTab('draw');
                setMobileDetailOpen(false);
                setMobileCatSheetOpen(false);
              }}
            >
              <Dices size={14} aria-hidden />
              盲盒搭套装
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

            {activeTab === 'browse' && dialect === 'natural' && (
              <label className={styles.toggleChip} data-active={showBooruCatalogs}>
                <input
                  type="checkbox"
                  checked={showBooruCatalogs}
                  onChange={(e) => setShowBooruCatalogs(e.target.checked)}
                />
                <span>
                  显示角色/全量词典
                  {!showBooruCatalogs && hiddenCatalogCount > 0 ? ` (+${hiddenCatalogCount})` : ''}
                </span>
              </label>
            )}

            <button type="button" className={styles.closeBtn} aria-label="关闭" onClick={onClose}>
              <X size={16} />
            </button>
          </div>
        </div>

        {/* Mobile Settings & Filter Sheet */}
        {mobileSettingsOpen && (
          <div
            className={styles.mobileSettingsOverlay}
            onClick={(e) => {
              if (e.target === e.currentTarget) setMobileSettingsOpen(false);
            }}
          >
            <div className={styles.mobileSettingsSheet}>
              <div className={styles.mobileSettingsHead}>
                <span>方言与筛选设置</span>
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

              {activeTab === 'browse' && dialect === 'natural' && (
                <div className={styles.settingsGroup}>
                  <span className={styles.settingsLabel}>词库范围</span>
                  <div className={styles.settingsRow}>
                    <label className={styles.toggleChip} data-active={showBooruCatalogs}>
                      <input
                        type="checkbox"
                        checked={showBooruCatalogs}
                        onChange={(e) => setShowBooruCatalogs(e.target.checked)}
                      />
                      <span>
                        显示角色/全量词典
                        {!showBooruCatalogs && hiddenCatalogCount > 0 ? ` (+${hiddenCatalogCount})` : ''}
                      </span>
                    </label>
                  </div>
                </div>
              )}

              {activeTab === 'browse' && (
                <>
                  <div className={styles.settingsGroup}>
                    <span className={styles.settingsLabel}>分级筛选</span>
                    <div className={styles.dialectGroup} role="group" aria-label="分级筛选">
                      {([
                        ['all', '全部'],
                        ['safe', '全年龄'],
                        ['adult_only', '仅性感/R18'],
                      ] as const).map(([val, lbl]) => (
                        <button
                          key={val}
                          type="button"
                          className={styles.dialectBtn}
                          data-active={adultMode === val}
                          onClick={() => {
                            setAdultMode(val);
                            setPage(1);
                          }}
                        >
                          {lbl}
                        </button>
                      ))}
                    </div>
                  </div>

                  {(activeCatalogMeta?.cats?.length || 0) > 0 && (
                    <div className={styles.settingsGroup}>
                      <span className={styles.settingsLabel}>子分类筛选</span>
                      <select
                        className={styles.selectInput}
                        style={{ width: '100%' }}
                        aria-label="子分类筛选"
                        value={currentSubCat}
                        onChange={(e) => {
                          setCurrentSubCat(e.target.value);
                          setPage(1);
                        }}
                      >
                        <option value="">全部子分类</option>
                        {(activeCatalogMeta?.cats || []).map((c) => (
                          <option key={c} value={c}>{c}</option>
                        ))}
                      </select>
                    </div>
                  )}
                </>
              )}
            </div>
          </div>
        )}

        {/* Mobile All-Categories Overlay */}
        {mobileCatSheetOpen && activeTab === 'browse' && (
          <div
            className={styles.mobileSettingsOverlay}
            onClick={(e) => {
              if (e.target === e.currentTarget) setMobileCatSheetOpen(false);
            }}
          >
            <div className={styles.mobileSettingsSheet}>
              <div className={styles.mobileSettingsHead}>
                <span>选择分类 ({visibleCatalogs.length})</span>
                <button
                  type="button"
                  className={styles.closeBtn}
                  aria-label="关闭分类列表"
                  onClick={() => setMobileCatSheetOpen(false)}
                >
                  <X size={15} />
                </button>
              </div>
              <div className={styles.catAllGrid}>
                {visibleCatalogs.map((cat) => (
                  <button
                    key={cat.key}
                    type="button"
                    className={styles.catAllBtn}
                    data-active={cat.key === currentCatalog}
                    data-muted-hint={dialect === 'natural' && cat.booru_specific}
                    onClick={() => {
                      setCurrentCatalog(cat.key);
                      setCurrentSubCat('');
                      setPage(1);
                      setMobileDetailOpen(false);
                      setMobileCatSheetOpen(false);
                    }}
                  >
                    <span className={styles.catAllBtnLabel}>{cat.icon} {cat.label}</span>
                    <span className={styles.catAllBtnCount}>{cat.total}</span>
                  </button>
                ))}
              </div>
            </div>
          </div>
        )}

        {activeTab === 'browse' ? (
          <>
            {/* Catalog tabs: desktop wrap, mobile single-row scroll + expand all */}
            <div className={styles.catBarWrap}>
              <div className={styles.catBarScroll} ref={catScrollRef}>
                {visibleCatalogs.map((cat) => (
                  <button
                    key={cat.key}
                    type="button"
                    className={styles.pill}
                    data-active={cat.key === currentCatalog}
                    data-muted-hint={dialect === 'natural' && cat.booru_specific}
                    onClick={() => {
                      setCurrentCatalog(cat.key);
                      setCurrentSubCat('');
                      setPage(1);
                      setMobileDetailOpen(false);
                    }}
                  >
                    <span>{cat.icon} {cat.label} ({cat.total})</span>
                  </button>
                ))}
              </div>
              <button
                type="button"
                className={styles.catExpandBtn}
                aria-label="展开全部分类"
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

            {/* Search & Filters */}
            <div className={styles.subBar}>
              <input
                type="text"
                className={styles.searchInput}
                placeholder="搜索角色名/姿势/服装/场景（空格=且，|=或）…"
                value={searchDraft}
                onChange={(e) => setSearchDraft(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === 'Enter') {
                    setAppliedQuery(searchDraft.trim());
                    setPage(1);
                  }
                }}
              />
              <span className={styles.desktopOnly} style={{ display: 'inline-flex', gap: 8, alignItems: 'center' }}>
                <select
                  className={styles.selectInput}
                  aria-label="子分类筛选"
                  value={currentSubCat}
                  onChange={(e) => {
                    setCurrentSubCat(e.target.value);
                    setPage(1);
                  }}
                >
                  <option value="">全部子分类</option>
                  {(activeCatalogMeta?.cats || []).map((c) => (
                    <option key={c} value={c}>{c}</option>
                  ))}
                </select>
                <div className={styles.dialectGroup} role="group" aria-label="分级筛选">
                  {([
                    ['all', '全部'],
                    ['safe', '全年龄'],
                    ['adult_only', '仅性感/R18'],
                  ] as const).map(([val, lbl]) => (
                    <button
                      key={val}
                      type="button"
                      className={styles.dialectBtn}
                      data-active={adultMode === val}
                      onClick={() => {
                        setAdultMode(val);
                        setPage(1);
                      }}
                    >
                      {lbl}
                    </button>
                  ))}
                </div>
              </span>
              <button
                type="button"
                className="button small"
                onClick={() => {
                  setAppliedQuery(searchDraft.trim());
                  setPage(1);
                }}
              >
                <Search size={14} aria-hidden />
                搜索
              </button>
            </div>

            {/* Mobile active filter summary strip */}
            {activeMobileFilterCount > 0 && (
              <div className={styles.activeFilterStrip}>
                {currentSubCat && (
                  <button
                    type="button"
                    className={styles.activeFilterChip}
                    onClick={() => {
                      setCurrentSubCat('');
                      setPage(1);
                    }}
                  >
                    <span>子分类：{currentSubCat}</span>
                    <X size={11} aria-hidden />
                  </button>
                )}
                {adultMode !== 'all' && (
                  <button
                    type="button"
                    className={styles.activeFilterChip}
                    onClick={() => {
                      setAdultMode('all');
                      setPage(1);
                    }}
                  >
                    <span>{adultMode === 'safe' ? '仅全年龄' : '仅性感/R18'}</span>
                    <X size={11} aria-hidden />
                  </button>
                )}
              </div>
            )}

            {/* Split Grid + Detail */}
            <div className={styles.bodySplit}>
              <div className={styles.mainPane}>
                <div className={styles.scrollPane}>
                  <div className="muted small" style={{ marginBottom: 8 }}>
                    共匹配 {totalItems} 条 · 第 {page} / {totalPages} 页
                    {loadingBrowse ? ' · 加载中…' : ''}
                  </div>
                  {items.length === 0 && !loadingBrowse ? (
                    <p className="muted small">没有匹配的词条，试试换个关键词或切换分级。</p>
                  ) : isTextOnlyCatalog ? (
                    <div className={styles.gridCardsWide}>
                      {items.map((it) => (
                        <button
                          key={it.id}
                          type="button"
                          className={styles.textCard}
                          data-active={selectedItem?.id === it.id}
                          onClick={() => {
                            setSelectedItem(it);
                            setMobileDetailOpen(true);
                          }}
                        >
                          <strong>{it.title_zh}</strong>
                          <code>{it.prompt}</code>
                          <small>{[it.cat, it.line].filter(Boolean).join(' · ')}</small>
                        </button>
                      ))}
                    </div>
                  ) : (
                    <div className={styles.gridCards}>
                      {items.map((it) => (
                        <button
                          key={it.id}
                          type="button"
                          className={styles.visualCard}
                          data-active={selectedItem?.id === it.id}
                          onClick={() => {
                            setSelectedItem(it);
                            setMobileDetailOpen(true);
                          }}
                        >
                          <PoseThumb
                            src={it.thumb_url}
                            alt={it.title_zh}
                            fallback={it.prompt || it.title_zh}
                            contain={isLineart}
                            badge={it.cat || undefined}
                          />
                          <div className={styles.cardCaption}>
                            <strong title={it.title_zh}>{it.title_zh}</strong>
                            <small title={it.prompt}>{it.prompt}</small>
                          </div>
                        </button>
                      ))}
                    </div>
                  )}
                </div>

                <div className={styles.pager}>
                  <button
                    type="button"
                    className="button secondary small"
                    disabled={page <= 1 || loadingBrowse}
                    onClick={() => setPage((p) => Math.max(1, p - 1))}
                  >
                    上一页
                  </button>
                  <span>第 {page} / {totalPages} 页</span>
                  <button
                    type="button"
                    className="button secondary small"
                    disabled={page >= totalPages || loadingBrowse}
                    onClick={() => setPage((p) => Math.min(totalPages, p + 1))}
                  >
                    下一页
                  </button>
                </div>
              </div>

              <aside className={styles.detailPane}>
                {selectedItem ? (
                  <>
                    {activeHeroUrl && !heroImgFailed && (
                      <img
                        className={`${styles.detailHero} ${isLineart ? styles.detailHeroLight : ''}`}
                        src={activeHeroUrl}
                        alt={selectedItem.title_zh}
                        onError={() => setHeroImgFailed(true)}
                        onClick={() => setLightbox({ src: activeHeroUrl, title: selectedItem.title_zh })}
                      />
                    )}
                    <div>
                      <strong style={{ fontSize: '0.96rem' }}>{selectedItem.title_zh}</strong>
                      <div className="muted small" style={{ marginTop: 2 }}>
                        {[selectedItem.line, selectedItem.cat, selectedItem.id].filter(Boolean).join(' · ')}
                      </div>
                    </div>

                    {selectedItem.angles && selectedItem.angles.length > 0 && (
                      <div>
                        <div className={styles.sectionLabel} style={{ marginBottom: 6 }}>
                          <span>选择角度 / 变体 ({selectedItem.angles.length})</span>
                        </div>
                        <div className={styles.btnRow}>
                          {selectedItem.angles.map((ang, idx) => (
                            <button
                              key={`${ang.zh}-${idx}`}
                              type="button"
                              className={styles.pill}
                              data-active={idx === selectedAngleIdx}
                              onClick={() => {
                                setSelectedAngleIdx(idx);
                                setHeroImgFailed(false);
                              }}
                            >
                              {ang.zh || `角度 ${idx + 1}`}
                            </button>
                          ))}
                        </div>
                      </div>
                    )}

                    <div>
                      <div className={styles.sectionLabel} style={{ marginBottom: 6 }}>
                        <span>清洗后的英文提示词（{dialect === 'anima' ? 'Anima/Booru' : 'Krea2/MOSS'}）</span>
                      </div>
                      <div className={styles.promptBox}>{computedPrompt || '(无提示词)'}</div>
                    </div>

                    <div className={styles.btnRow}>
                      <button
                        type="button"
                        className="button small"
                        disabled={!computedPrompt}
                        onClick={() => {
                          onAppend([computedPrompt]);
                          onToast?.(`已追加到${targetLabel}`, 'success');
                        }}
                      >
                        <Zap size={14} aria-hidden />
                        直接追加
                      </button>
                      <button
                        type="button"
                        className="button secondary small"
                        disabled={!computedPrompt}
                        onClick={() =>
                          addToBasket(
                            `${selectedItem.id}:${selectedAngleIdx}`,
                            activeAngle?.zh ? `${selectedItem.title_zh}·${activeAngle.zh}` : selectedItem.title_zh,
                            computedPrompt,
                          )
                        }
                      >
                        <ShoppingBasket size={14} aria-hidden />
                        加入搭配篮
                      </button>
                      <button
                        type="button"
                        className="button secondary small"
                        disabled={!computedPrompt}
                        onClick={() => {
                          void navigator.clipboard?.writeText(computedPrompt);
                          onToast?.('已复制提示词', 'info');
                        }}
                      >
                        <Copy size={14} aria-hidden />
                        复制词
                      </button>
                    </div>
                  </>
                ) : (
                  <p className="muted small">点击左侧任意卡片查看详情与多角度变体。</p>
                )}
              </aside>
            </div>
          </>
        ) : (
          /* Tab 2: Blindbox Draw */
          <div className={styles.mainPane}>
            <div className={styles.blindboxMobileBar}>
              <button
                type="button"
                className="button small"
                style={{ flex: 1 }}
                disabled={drawLoading}
                onClick={() => {
                  setMobileBlindboxConfigOpen(false);
                  void handleDrawAll();
                }}
              >
                <Dices size={14} aria-hidden />
                {drawLoading ? '抽取中…' : '一键抽一套'}
              </button>
              <button
                type="button"
                className="button secondary small"
                aria-expanded={mobileBlindboxConfigOpen}
                onClick={() => setMobileBlindboxConfigOpen((v) => !v)}
              >
                <SlidersHorizontal size={13} aria-hidden />
                抽卡配置 ({enabledSlotCount})
              </button>
            </div>

            <div className={styles.blindboxConfigDesk} data-open={mobileBlindboxConfigOpen}>
              <div className={styles.subBar}>
                <select
                  className={styles.selectInput}
                  aria-label="人物模式"
                  value={charMode}
                  onChange={(e) => setCharMode(e.target.value as 'anime_char' | 'oc')}
                >
                  <option value="anime_char">热门二游动漫角色</option>
                  <option value="oc">原创人设 (OC)</option>
                </select>
                {charMode === 'anime_char' && (
                  <select
                    className={styles.selectInput}
                    aria-label="角色作品"
                    value={charSeries}
                    onChange={(e) => setCharSeries(e.target.value)}
                  >
                    {CHAR_SERIES_OPTS.map(([val, lbl]) => (
                      <option key={val} value={val}>{lbl}</option>
                    ))}
                  </select>
                )}
                <select
                  className={styles.selectInput}
                  aria-label="姿势库"
                  value={poseLib}
                  onChange={(e) => setPoseLib(e.target.value as 'poses' | 'depths')}
                >
                  <option value="poses">标准姿势 (288)</option>
                  <option value="depths">景深姿势 (288)</option>
                </select>
                <select
                  className={styles.selectInput}
                  aria-label="人数"
                  value={peopleMode}
                  onChange={(e) => setPeopleMode(e.target.value as 'solo' | 'couple' | 'all')}
                >
                  <option value="solo">单人</option>
                  <option value="couple">双人</option>
                  <option value="all">不限人数</option>
                </select>
                <select
                  className={styles.selectInput}
                  aria-label="服装池"
                  value={outfitPool}
                  onChange={(e) => setOutfitPool(e.target.value as 'anime' | 'costumes' | 'dynasties')}
                >
                  <option value="anime">二次元服装</option>
                  <option value="costumes">常规服装</option>
                  <option value="dynasties">古风服饰</option>
                </select>
                <select
                  className={styles.selectInput}
                  aria-label="分级"
                  value={drawAdultMode}
                  onChange={(e) => setDrawAdultMode(e.target.value as 'all' | 'safe' | 'adult_only')}
                >
                  <option value="all">全部分级</option>
                  <option value="safe">仅全年龄</option>
                  <option value="adult_only">仅性感/R18</option>
                </select>
                <button
                  type="button"
                  className={`button small ${styles.desktopOnly}`}
                  disabled={drawLoading}
                  onClick={() => void handleDrawAll()}
                >
                  <Dices size={14} aria-hidden />
                  {drawLoading ? '抽取中…' : '一键抽一套'}
                </button>
              </div>

              <div className={styles.catBar}>
                {SLOT_DEFS.map((slot) => (
                  <label
                    key={slot.key}
                    className={styles.toggleChip}
                    data-active={Boolean(slotEnabled[slot.key])}
                  >
                    <input
                      type="checkbox"
                      checked={Boolean(slotEnabled[slot.key])}
                      onChange={(e) =>
                        setSlotEnabled((prev) => ({ ...prev, [slot.key]: e.target.checked }))
                      }
                    />
                    <span>{slot.label}</span>
                  </label>
                ))}
              </div>
            </div>

            <div className={styles.scrollPane}>
              {Object.keys(slotData).length === 0 ? (
                <div className={styles.infoBanner}>
                  <span>
                    勾选上方想要搭配的槽位，点击 <strong>「一键抽一套」</strong> 自动组合角色、姿势、服装、表情、场景与光影。
                    {dialect === 'natural' ? '（自然语言模式下默认取消二游角色，你可以随时重新勾选）' : ''}
                  </span>
                </div>
              ) : (
                <>
                  <div className={styles.slotGrid}>
                    {SLOT_DEFS.filter((s) => slotEnabled[s.key] && slotData[s.key]).map((def) => {
                      const it = slotData[def.key];
                      const locked = Boolean(slotLocked[def.key]);
                      return (
                        <div key={def.key} className={styles.slotCard}>
                          <div className={styles.slotHead}>
                            <span>{def.label}</span>
                            <span className={styles.sideActions}>
                              <button
                                type="button"
                                className={styles.miniIconBtn}
                                title={locked ? '解锁' : '锁定此槽位'}
                                onClick={() => setSlotLocked((p) => ({ ...p, [def.key]: !locked }))}
                              >
                                {locked ? <Lock size={13} /> : <Unlock size={13} />}
                              </button>
                              <button
                                type="button"
                                className={styles.miniIconBtn}
                                title="单抽此项"
                                disabled={drawLoading}
                                onClick={() => void handleDrawAll(def.key)}
                              >
                                <RefreshCw size={13} />
                              </button>
                            </span>
                          </div>
                          {it.thumb_url && (
                            <img
                              className={styles.slotMedia}
                              src={it.thumb_url}
                              alt={it.title_zh}
                              onClick={() => setLightbox({ src: it.full_url || it.thumb_url, title: it.title_zh })}
                            />
                          )}
                          <strong style={{ fontSize: '0.84rem' }}>
                            {it.title_zh}{it.angle_zh ? ` · ${it.angle_zh}` : ''}
                          </strong>
                          <div className="muted small" style={{ fontFamily: 'monospace', wordBreak: 'break-word' }}>
                            {buildPromptForDialect(it.prompt, dialect)}
                          </div>
                        </div>
                      );
                    })}
                  </div>

                  {blindboxPrompts.length > 0 && (
                    <div style={{ marginTop: 14 }}>
                      <div className={styles.sectionLabel} style={{ marginBottom: 6 }}>
                        <span>盲盒整套合成提示词</span>
                        <div className={styles.btnRow}>
                          <button
                            type="button"
                            className="button secondary small"
                            onClick={() => {
                              onReplace(blindboxPrompts);
                              onClose();
                            }}
                          >
                            整套覆盖填入
                          </button>
                          <button
                            type="button"
                            className="button small"
                            onClick={() => {
                              onAppend(blindboxPrompts);
                              onClose();
                            }}
                          >
                            整套追加填入
                          </button>
                        </div>
                      </div>
                      <div className={styles.promptBox}>{blindboxPrompts.join(', ')}</div>
                    </div>
                  )}
                </>
              )}
            </div>
          </div>
        )}

        {/* Shared Basket Footer */}
        <div className={styles.footer}>
          <div className={styles.basketChips} data-empty={basket.length === 0}>
            {basket.length === 0 ? (
              <span className={`muted small ${styles.footerEmptyHint}`}>
                搭配篮为空：可在上方点「加入搭配篮」自由拼装姿势 + 服装 + 场景，或点「直接追加」立刻插入。
              </span>
            ) : (
              basket.map((entry) => (
                <span key={entry.uid} className={styles.basketItem}>
                  <span>{entry.label}</span>
                  <button
                    type="button"
                    className={styles.miniIconBtn}
                    onClick={() => setBasket((prev) => prev.filter((x) => x.uid !== entry.uid))}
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
              disabled={basket.length === 0}
              onClick={() => setBasket([])}
            >
              清空
            </button>
            <button
              type="button"
              className="button secondary small"
              disabled={basket.length === 0}
              onClick={() => {
                onReplace(basket.map((b) => b.prompt));
                onClose();
              }}
            >
              覆盖填入
            </button>
            <button
              type="button"
              className={`button small ${styles.footerPrimaryBtn}`}
              disabled={basket.length === 0}
              onClick={() => {
                onAppend(basket.map((b) => b.prompt));
                onClose();
              }}
            >
              追加搭配篮 ({basket.length})
            </button>
          </div>
        </div>
      </div>

      {lightbox && (
        <div className={styles.lightbox} onClick={() => setLightbox(null)}>
          <img src={lightbox.src} alt={lightbox.title} />
          <span>{lightbox.title} · 点击任意处或按 Esc 关闭</span>
        </div>
      )}
    </div>
  );
}
