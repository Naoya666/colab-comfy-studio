import { useEffect, useMemo, useRef, useState } from 'react';
import { ChevronLeft, Palette, Search, SlidersHorizontal, Sparkles, X } from 'lucide-react';
import {
  danbooruAutocomplete,
  danbooruSearch,
  type DanbooruAutocompleteItem,
  type DanbooruPost,
  type DanbooruTagItem,
} from '../lib/prompt-library-api';
import {
  formatTagForDialect,
  type ArtistPrefixMode,
  type PromptDialect,
} from '../lib/prompt-dialect';
import { useBodyScrollLock } from '../lib/modal-scroll-lock';
import styles from './PromptLibraryModals.module.css';

interface DanbooruModalProps {
  targetLabel: string;
  initialDialect: PromptDialect;
  onAppend: (tags: string[]) => void;
  onReplace: (tags: string[]) => void;
  onApplyArtistsToFixed?: (artists: string[]) => void;
  onClose: () => void;
  onToast?: (message: string, tone?: 'info' | 'success' | 'error') => void;
}

const QUICK_CHIPS: Array<{ label: string; query: string }> = [
  { label: '🔥 今日热门', query: '' },
  { label: '蔚蓝档案', query: 'blue_archive' },
  { label: '原神', query: 'genshin_impact' },
  { label: '女仆装', query: 'maid' },
  { label: '白丝', query: 'white_thighhighs' },
  { label: '水手服', query: 'serafuku' },
  { label: '海边蓝天', query: 'beach blue_sky' },
];

type GroupKey = 'artists' | 'characters' | 'copyrights' | 'general';

const GROUP_DEFS: Array<{ key: GroupKey; label: string; booruSpecific: boolean }> = [
  { key: 'artists', label: '🎨 画师', booruSpecific: true },
  { key: 'characters', label: '👤 角色', booruSpecific: true },
  { key: 'copyrights', label: '📚 作品', booruSpecific: true },
  { key: 'general', label: '✨ 画面与服装', booruSpecific: false },
];

export function DanbooruModal({
  targetLabel,
  initialDialect,
  onAppend,
  onReplace,
  onApplyArtistsToFixed,
  onClose,
  onToast,
}: DanbooruModalProps) {
  useBodyScrollLock(true);

  const [dialect, setDialect] = useState<PromptDialect>(initialDialect);
  // 方言适配：自然语言模式下默认不显示画师/角色/作品分组，但提供开关随时显示
  const [showBooruGroups, setShowBooruGroups] = useState<boolean>(initialDialect === 'anima');
  const [artistPrefix, setArtistPrefix] = useState<ArtistPrefixMode>('@');
  const [escapeParens, setEscapeParens] = useState<boolean>(initialDialect === 'anima');
  const [filterJunk, setFilterJunk] = useState<boolean>(true);

  const [queryDraft, setQueryDraft] = useState<string>('');
  const [appliedQuery, setAppliedQuery] = useState<string>('');
  const [rating, setRating] = useState<'all' | 'safe'>('safe');
  const [page, setPage] = useState<number>(1);
  const [posts, setPosts] = useState<DanbooruPost[]>([]);
  const [hasMore, setHasMore] = useState<boolean>(false);
  const [note, setNote] = useState<string>('');
  const [loading, setLoading] = useState<boolean>(false);
  const [errorMsg, setErrorMsg] = useState<string>('');

  const [acItems, setAcItems] = useState<DanbooruAutocompleteItem[]>([]);
  const [acOpen, setAcOpen] = useState<boolean>(false);
  const acTimerRef = useRef<number | null>(null);

  const [selectedPost, setSelectedPost] = useState<DanbooruPost | null>(null);
  const [checkedMap, setCheckedMap] = useState<Record<string, boolean>>({});
  const [lightbox, setLightbox] = useState<{ src: string; title: string } | null>(null);
  const [mobileSettingsOpen, setMobileSettingsOpen] = useState<boolean>(false);
  const [mobileDetailOpen, setMobileDetailOpen] = useState<boolean>(false);

  const isMobileDetail = mobileDetailOpen && Boolean(selectedPost);
  const activeMobileFilterCount = (rating === 'all' ? 1 : 0) + (!filterJunk ? 1 : 0);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        if (lightbox) setLightbox(null);
        else if (mobileSettingsOpen) setMobileSettingsOpen(false);
        else if (isMobileDetail && window.matchMedia('(max-width: 900px)').matches) setMobileDetailOpen(false);
        else onClose();
      }
    };
    document.addEventListener('keydown', onKey);
    return () => document.removeEventListener('keydown', onKey);
  }, [lightbox, mobileSettingsOpen, isMobileDetail, onClose]);

  useEffect(() => {
    setShowBooruGroups(dialect === 'anima');
    setEscapeParens(dialect === 'anima');
  }, [dialect]);

  useEffect(() => () => {
    if (acTimerRef.current !== null) window.clearTimeout(acTimerRef.current);
  }, []);

  useEffect(() => {
    let alive = true;
    setLoading(true);
    setErrorMsg('');
    void danbooruSearch({ q: appliedQuery, rating, page, limit: 18 })
      .then((res) => {
        if (!alive) return;
        setPosts(res.posts || []);
        setHasMore(Boolean(res.has_more));
        setNote(res.note || '');
        if (res.posts?.length) {
          setSelectedPost(res.posts[0]);
          if (res.posts.length === 1 && (/^https?:\/\//i.test(appliedQuery) || /^\d+$/.test(appliedQuery))) {
            setMobileDetailOpen(true);
          }
        } else {
          setSelectedPost(null);
          setMobileDetailOpen(false);
        }
      })
      .catch((err) => {
        if (alive) setErrorMsg(err instanceof Error ? err.message : '搜索 Danbooru 失败');
      })
      .finally(() => {
        if (alive) setLoading(false);
      });
    return () => { alive = false; };
  }, [appliedQuery, rating, page]);

  // Initialize checked tags whenever post or dialect changes
  useEffect(() => {
    if (!selectedPost) {
      setCheckedMap({});
      return;
    }
    const next: Record<string, boolean> = {};
    const includeCharAndCopy = dialect === 'anima';
    for (const t of selectedPost.artists) next[`artists:${t.raw}`] = false;
    for (const t of selectedPost.characters) next[`characters:${t.raw}`] = includeCharAndCopy;
    for (const t of selectedPost.copyrights) next[`copyrights:${t.raw}`] = includeCharAndCopy;
    for (const t of selectedPost.general) next[`general:${t.raw}`] = !(filterJunk && t.junk);
    setCheckedMap(next);
  }, [selectedPost, dialect, filterJunk]);

  function handleQueryInput(val: string) {
    setQueryDraft(val);
    if (acTimerRef.current !== null) window.clearTimeout(acTimerRef.current);
    const trimmed = val.trim();
    if (!trimmed || /^https?:\/\//i.test(trimmed) || /^\d+$/.test(trimmed)) {
      setAcOpen(false);
      setAcItems([]);
      return;
    }
    const lastTok = trimmed.split(/\s+/).pop() || '';
    if (!lastTok) {
      setAcOpen(false);
      return;
    }
    acTimerRef.current = window.setTimeout(() => {
      void danbooruAutocomplete(lastTok, 10)
        .then((res) => {
          setAcItems(res.items || []);
          setAcOpen((res.items || []).length > 0);
        })
        .catch(() => setAcOpen(false));
    }, 200);
  }

  function applyPreset(mode: 'general_only' | 'char_general' | 'all' | 'none') {
    if (!selectedPost) return;
    const next: Record<string, boolean> = {};
    for (const t of selectedPost.artists) next[`artists:${t.raw}`] = mode === 'all';
    for (const t of selectedPost.characters) next[`characters:${t.raw}`] = mode === 'char_general' || mode === 'all';
    for (const t of selectedPost.copyrights) next[`copyrights:${t.raw}`] = mode === 'char_general' || mode === 'all';
    for (const t of selectedPost.general) {
      next[`general:${t.raw}`] = mode !== 'none' && !(filterJunk && t.junk);
    }
    setCheckedMap(next);
    if ((mode === 'char_general' || mode === 'all') && dialect === 'natural') {
      setShowBooruGroups(true);
    }
  }

  function formatTagItem(group: GroupKey, item: DanbooruTagItem): string {
    return formatTagForDialect(item.tag, {
      dialect,
      isArtist: group === 'artists',
      artistPrefix,
      escapeParens,
    });
  }

  const selectedTagsOutput = useMemo(() => {
    if (!selectedPost) return [];
    const out: string[] = [];
    // Order: characters -> copyrights -> artists -> general (matches Anima recommended order)
    const order: GroupKey[] = ['characters', 'copyrights', 'artists', 'general'];
    for (const g of order) {
      for (const item of selectedPost[g]) {
        if (g === 'general' && filterJunk && item.junk) continue;
        if (!checkedMap[`${g}:${item.raw}`]) continue;
        const formatted = formatTagItem(g, item);
        if (formatted) out.push(formatted);
      }
    }
    return out;
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [selectedPost, checkedMap, dialect, artistPrefix, escapeParens, filterJunk]);

  const artistTagsOutput = useMemo(() => {
    if (!selectedPost) return [];
    return selectedPost.artists
      .map((item) => formatTagItem('artists', item))
      .filter(Boolean);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [selectedPost, dialect, artistPrefix, escapeParens]);

  const hiddenBooruGroupTagCount = useMemo(() => {
    if (!selectedPost || dialect === 'anima' || showBooruGroups) return 0;
    return selectedPost.artists.length + selectedPost.characters.length + selectedPost.copyrights.length;
  }, [selectedPost, dialect, showBooruGroups]);

  return (
    <div
      className={styles.backdrop}
      role="dialog"
      aria-modal="true"
      aria-label="Danbooru 搜图与抄作业"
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
                <Sparkles size={17} aria-hidden />
                <span className={`${styles.titleText} ${styles.desktopOnly}`}>
                  Danbooru 搜图 &amp; 抄作业
                </span>
                <span className={`${styles.titleText} ${styles.mobileOnly}`}>
                  {isMobileDetail ? `Post #${selectedPost?.id}` : 'Danbooru 搜图'}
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
                onClick={() => setMobileSettingsOpen((v) => !v)}
              >
                <SlidersHorizontal size={13} aria-hidden />
                <span>{dialect === 'anima' ? 'Booru' : 'MOSS'}</span>
                {activeMobileFilterCount > 0 && (
                  <span className={styles.filterBadgeDot}>{activeMobileFilterCount}</span>
                )}
              </button>
              <button type="button" className={styles.closeBtn} aria-label="关闭" onClick={onClose}>
                <X size={16} />
              </button>
            </div>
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

            {dialect === 'natural' && (
              <label className={styles.toggleChip} data-active={showBooruGroups}>
                <input
                  type="checkbox"
                  checked={showBooruGroups}
                  onChange={(e) => setShowBooruGroups(e.target.checked)}
                />
                <span>
                  显示画师/角色/作品
                  {!showBooruGroups && hiddenBooruGroupTagCount > 0 ? ` (+${hiddenBooruGroupTagCount})` : ''}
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

              <div className={styles.settingsGroup}>
                <span className={styles.settingsLabel}>搜图分级</span>
                <div className={styles.dialectGroup} role="group" aria-label="分级">
                  <button
                    type="button"
                    className={styles.dialectBtn}
                    data-active={rating === 'all'}
                    onClick={() => {
                      setRating('all');
                      setPage(1);
                    }}
                  >
                    全部
                  </button>
                  <button
                    type="button"
                    className={styles.dialectBtn}
                    data-active={rating === 'safe'}
                    onClick={() => {
                      setRating('safe');
                      setPage(1);
                    }}
                  >
                    全年龄
                  </button>
                </div>
              </div>

              <div className={styles.settingsGroup}>
                <span className={styles.settingsLabel}>标签过滤与格式</span>
                <div className={styles.settingsRow}>
                  <label className={styles.toggleChip} data-active={filterJunk}>
                    <input
                      type="checkbox"
                      checked={filterJunk}
                      onChange={(e) => setFilterJunk(e.target.checked)}
                    />
                    <span>过滤水印/文字杂项词</span>
                  </label>
                  {dialect === 'natural' && (
                    <label className={styles.toggleChip} data-active={showBooruGroups}>
                      <input
                        type="checkbox"
                        checked={showBooruGroups}
                        onChange={(e) => setShowBooruGroups(e.target.checked)}
                      />
                      <span>
                        显示画师/角色/作品
                        {!showBooruGroups && hiddenBooruGroupTagCount > 0 ? ` (+${hiddenBooruGroupTagCount})` : ''}
                      </span>
                    </label>
                  )}
                  {dialect === 'anima' && (
                    <>
                      <select
                        className={styles.selectInput}
                        style={{ flex: 1 }}
                        aria-label="画师前缀"
                        value={artistPrefix}
                        onChange={(e) => setArtistPrefix(e.target.value as ArtistPrefixMode)}
                      >
                        <option value="@">画师: @xxx (Anima)</option>
                        <option value="artist:">画师: artist:xxx</option>
                        <option value="by ">画师: by xxx</option>
                        <option value="none">画师无前缀</option>
                      </select>
                      <label className={styles.toggleChip} data-active={escapeParens}>
                        <input
                          type="checkbox"
                          checked={escapeParens}
                          onChange={(e) => setEscapeParens(e.target.checked)}
                        />
                        <span>括号转义</span>
                      </label>
                    </>
                  )}
                </div>
              </div>
            </div>
          </div>
        )}

        {/* Search bar */}
        <div className={styles.subBar}>
          <div className={styles.acWrap} style={{ flex: 1 }}>
            <input
              type="text"
              className={styles.searchInput}
              style={{ width: '100%' }}
              placeholder="输入关键词（中英文，如 芙宁娜、女仆、blue_archive）或粘贴 Danbooru 链接 / 帖子 ID…"
              value={queryDraft}
              onChange={(e) => handleQueryInput(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === 'Enter') {
                  setAcOpen(false);
                  setAppliedQuery(queryDraft.trim());
                  setPage(1);
                } else if (e.key === 'Escape') {
                  setAcOpen(false);
                }
              }}
            />
            {acOpen && acItems.length > 0 && (
              <div className={styles.acMenu}>
                {acItems.map((it) => (
                  <button
                    key={it.value}
                    type="button"
                    className={styles.acItem}
                    onMouseDown={(e) => {
                      e.preventDefault();
                      const parts = queryDraft.trim().split(/\s+/);
                      parts[parts.length - 1] = it.value;
                      const nextQ = parts.join(' ');
                      setQueryDraft(nextQ);
                      setAcOpen(false);
                      setAppliedQuery(nextQ);
                      setPage(1);
                    }}
                  >
                    <span className={styles.acItemMain}>
                      <span className={styles.acItemTag}>{it.value}</span>
                      {it.zh ? <span className={styles.acItemZh}>{it.zh}</span> : null}
                    </span>
                    <span className={styles.acItemRight}>
                      {it.count > 0 ? `${(it.count / 1000).toFixed(1)}k` : ''}
                    </span>
                  </button>
                ))}
              </div>
            )}
          </div>

          <div className={`${styles.dialectGroup} ${styles.desktopOnly}`} role="group" aria-label="分级">
            <button
              type="button"
              className={styles.dialectBtn}
              data-active={rating === 'all'}
              onClick={() => {
                setRating('all');
                setPage(1);
              }}
            >
              全部
            </button>
            <button
              type="button"
              className={styles.dialectBtn}
              data-active={rating === 'safe'}
              onClick={() => {
                setRating('safe');
                setPage(1);
              }}
            >
              全年龄
            </button>
          </div>

          <button
            type="button"
            className="button small"
            onClick={() => {
              setAcOpen(false);
              setAppliedQuery(queryDraft.trim());
              setPage(1);
            }}
          >
            <Search size={14} aria-hidden />
            <span className={styles.desktopOnly}>搜索 / 解析</span>
            <span className={styles.mobileOnly}>搜索</span>
          </button>
        </div>

        {/* Quick chips */}
        <div className={styles.catBar}>
          <span className="muted small">快捷：</span>
          {QUICK_CHIPS.map((chip) => (
            <button
              key={chip.label}
              type="button"
              className={styles.pill}
              data-active={appliedQuery === chip.query}
              onClick={() => {
                setQueryDraft(chip.query);
                setAppliedQuery(chip.query);
                setPage(1);
              }}
            >
              {chip.label}
            </button>
          ))}
        </div>

        {/* Main Split */}
        <div className={styles.bodySplit}>
          {/* Left: Posts Grid */}
          <div className={styles.mainPane}>
            <div className={styles.scrollPane}>
              <div className="muted small" style={{ marginBottom: 8 }}>
                第 {page} 页 · 本页 {posts.length} 张{note ? `（${note}）` : ''}
                {loading ? ' · 加载中…' : ''}
              </div>
              {errorMsg ? (
                <div className={styles.infoBanner}>
                  <span>{errorMsg}（如在本地部署无法直连，可在 .env 配置 PROMPT_LIBRARY_PROXY_URL）</span>
                </div>
              ) : posts.length === 0 && !loading ? (
                <p className="muted small">没有找到相关帖子，试试其它标签或放宽分级。</p>
              ) : (
                <div className={styles.gridCards}>
                  {posts.map((post) => (
                    <button
                      key={post.id}
                      type="button"
                      className={styles.visualCard}
                      data-active={selectedPost?.id === post.id}
                      onClick={() => {
                        setSelectedPost(post);
                        setMobileDetailOpen(true);
                      }}
                    >
                      <div className={styles.cardMedia}>
                        <img src={post.thumb_url} alt={`Post #${post.id}`} loading="lazy" />
                        <span className={styles.cardBadge}>
                          {post.rating === 'g' ? '全年龄' : post.rating.toUpperCase()}
                        </span>
                        <span className={`${styles.cardBadge} ${styles.cardBadgeBottom}`}>
                          ♥ {post.score}
                        </span>
                      </div>
                      <div className={styles.cardCaption}>
                        <strong>#{post.id}</strong>
                        <small>{post.width} × {post.height}</small>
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
                disabled={page <= 1 || loading}
                onClick={() => setPage((p) => Math.max(1, p - 1))}
              >
                上一页
              </button>
              <span>第 {page} 页</span>
              <button
                type="button"
                className="button secondary small"
                disabled={!hasMore || loading}
                onClick={() => setPage((p) => p + 1)}
              >
                下一页
              </button>
            </div>
          </div>

          {/* Right: Post Inspector */}
          <aside className={styles.detailPane}>
            {selectedPost ? (
              <>
                <div style={{ display: 'flex', gap: 12, alignItems: 'flex-start' }}>
                  <img
                    src={selectedPost.thumb_url}
                    alt={`Post #${selectedPost.id}`}
                    style={{
                      width: 88,
                      height: 112,
                      objectFit: 'cover',
                      borderRadius: 8,
                      border: '1px solid var(--line)',
                      cursor: 'zoom-in',
                      flexShrink: 0,
                    }}
                    onClick={() =>
                      setLightbox({
                        src: selectedPost.sample_url || selectedPost.thumb_url,
                        title: `Post #${selectedPost.id}`,
                      })
                    }
                  />
                  <div style={{ display: 'flex', flexDirection: 'column', gap: 6, minWidth: 0 }}>
                    <div style={{ display: 'flex', alignItems: 'center', gap: 6, flexWrap: 'wrap' }}>
                      <strong>Post #{selectedPost.id}</strong>
                      <span className="pill">{selectedPost.rating === 'g' ? '全年龄' : selectedPost.rating.toUpperCase()}</span>
                      <span className="muted small">{selectedPost.width}×{selectedPost.height} · ♥ {selectedPost.score}</span>
                    </div>
                    <div className={styles.btnRow}>
                      <button type="button" className="button secondary small" onClick={() => applyPreset('general_only')}>
                        只抄服装/画面
                      </button>
                      <button type="button" className="button secondary small" onClick={() => applyPreset('char_general')}>
                        角色+画面
                      </button>
                      <button type="button" className="button secondary small" onClick={() => applyPreset('all')}>
                        全选(含画师)
                      </button>
                      <button type="button" className="button secondary small" onClick={() => applyPreset('none')}>
                        清空
                      </button>
                      {onApplyArtistsToFixed && artistTagsOutput.length > 0 && (
                        <button
                          type="button"
                          className={`button secondary small ${styles.mobileOnly}`}
                          onClick={() => {
                            onApplyArtistsToFixed(artistTagsOutput);
                            onToast?.(`已将 ${artistTagsOutput.length} 位画师填入固定提示词`, 'success');
                          }}
                        >
                          <Palette size={13} aria-hidden />
                          画师入固定词 ({artistTagsOutput.length})
                        </button>
                      )}
                    </div>
                  </div>
                </div>

                <div className={`${styles.btnRow} ${styles.desktopOnly}`}>
                  <label className={styles.toggleChip} data-active={filterJunk}>
                    <input
                      type="checkbox"
                      checked={filterJunk}
                      onChange={(e) => setFilterJunk(e.target.checked)}
                    />
                    <span>过滤水印/文字杂项词</span>
                  </label>
                  {dialect === 'anima' && (
                    <>
                      <select
                        className={styles.selectInput}
                        style={{ height: 28, fontSize: '0.76rem' }}
                        aria-label="画师前缀"
                        value={artistPrefix}
                        onChange={(e) => setArtistPrefix(e.target.value as ArtistPrefixMode)}
                      >
                        <option value="@">画师: @xxx (Anima)</option>
                        <option value="artist:">画师: artist:xxx</option>
                        <option value="by ">画师: by xxx</option>
                        <option value="none">画师无前缀</option>
                      </select>
                      <label className={styles.toggleChip} data-active={escapeParens}>
                        <input
                          type="checkbox"
                          checked={escapeParens}
                          onChange={(e) => setEscapeParens(e.target.checked)}
                        />
                        <span>括号转义</span>
                      </label>
                    </>
                  )}
                </div>

                {dialect === 'natural' && !showBooruGroups && hiddenBooruGroupTagCount > 0 && (
                  <div className={styles.infoBanner} style={{ marginBottom: 0 }}>
                    <span>
                      当前为自然语言模式，已默认收起画师/角色/作品分组（共 {hiddenBooruGroupTagCount} 条）。
                    </span>
                    <button
                      type="button"
                      className="button secondary small"
                      onClick={() => setShowBooruGroups(true)}
                    >
                      展开显示
                    </button>
                  </div>
                )}

                {GROUP_DEFS.map((grp) => {
                  const list = selectedPost[grp.key].filter((t) => !(grp.key === 'general' && filterJunk && t.junk));
                  if (!list.length) return null;
                  if (dialect === 'natural' && grp.booruSpecific && !showBooruGroups) return null;
                  const checkedCount = list.filter((t) => checkedMap[`${grp.key}:${t.raw}`]).length;
                  const allChecked = checkedCount === list.length;

                  return (
                    <div
                      key={grp.key}
                      className={styles.groupCard}
                      data-dimmed={dialect === 'natural' && grp.booruSpecific}
                    >
                      <div className={styles.sectionLabel}>
                        <label style={{ display: 'inline-flex', alignItems: 'center', gap: 6, cursor: 'pointer' }}>
                          <input
                            type="checkbox"
                            checked={allChecked}
                            onChange={(e) => {
                              const flag = e.target.checked;
                              setCheckedMap((prev) => {
                                const next = { ...prev };
                                for (const t of list) next[`${grp.key}:${t.raw}`] = flag;
                                return next;
                              });
                            }}
                          />
                          <span>{grp.label}</span>
                        </label>
                        <span className="muted small">{checkedCount} / {list.length}</span>
                      </div>
                      <div className={styles.tagWrap}>
                        {list.map((t) => {
                          const key = `${grp.key}:${t.raw}`;
                          const checked = Boolean(checkedMap[key]);
                          return (
                            <button
                              key={key}
                              type="button"
                              className={styles.tagChip}
                              data-selected={checked}
                              data-dialect-mismatch={dialect === 'natural' && grp.booruSpecific}
                              onClick={() => setCheckedMap((prev) => ({ ...prev, [key]: !checked }))}
                            >
                              <span>{formatTagItem(grp.key, t)}</span>
                              {t.zh ? <span className={styles.tagChipZh}>{t.zh}</span> : null}
                            </button>
                          );
                        })}
                      </div>
                    </div>
                  );
                })}
              </>
            ) : (
              <p className="muted small">点击左侧任意缩略图查看并勾选要抄的提示词。</p>
            )}
          </aside>
        </div>

        {/* Footer */}
        <div className={styles.footer} data-hide-mobile-list="true">
          <span className={`muted small ${styles.footerMetaDesktop}`}>
            已选 {selectedTagsOutput.length} 条标签（{dialect === 'anima' ? 'Anima / Booru' : 'Krea2 / MOSS'} 格式）
          </span>
          <div className={styles.btnRow}>
            {onApplyArtistsToFixed && (
              <button
                type="button"
                className={`button secondary small ${styles.desktopOnly}`}
                disabled={artistTagsOutput.length === 0}
                onClick={() => {
                  onApplyArtistsToFixed(artistTagsOutput);
                  onToast?.(`已将 ${artistTagsOutput.length} 位画师填入固定提示词`, 'success');
                }}
              >
                <Palette size={14} aria-hidden />
                画师填入固定提示词 ({artistTagsOutput.length})
              </button>
            )}
            <button
              type="button"
              className="button secondary small"
              disabled={selectedTagsOutput.length === 0}
              onClick={() => {
                onReplace(selectedTagsOutput);
                onClose();
              }}
            >
              覆盖填入
            </button>
            <button
              type="button"
              className={`button small ${styles.footerPrimaryBtn}`}
              disabled={selectedTagsOutput.length === 0}
              onClick={() => {
                onAppend(selectedTagsOutput);
                onClose();
              }}
            >
              追加到{targetLabel} ({selectedTagsOutput.length})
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
