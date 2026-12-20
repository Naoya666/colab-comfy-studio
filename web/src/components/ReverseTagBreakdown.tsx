import { useEffect, useMemo, useState } from 'react';
import { ChevronDown, ChevronUp, Search } from 'lucide-react';
import {
  loadDanbooruTagDict,
  lookupDanbooruZh,
  ratingZhLabel,
} from '../lib/danbooru-tag-dict';
import {
  candidateFloorBounds,
  evaluateReverseTags,
  type EvaluatedReverseTag,
  type ReverseFilterOptions,
} from '../lib/reverse-tag-filter';
import type { ReverseRatingItem, ReverseResult } from '../lib/reverse-api';
import styles from '../gpu.module.css';

const COMPACT_GENERAL_LIMIT = 12;

export interface ReverseTagBreakdownProps {
  result: ReverseResult;
  mode: 'interactive' | 'readonly';
  showZh?: boolean;
  filterOptions?: ReverseFilterOptions;
  evaluatedTags?: EvaluatedReverseTag[];
  characterTags?: EvaluatedReverseTag[];
  generalTags?: EvaluatedReverseTag[];
  selectedCount?: number;
  onToggleTag?: (tagKey: string, nextSelected: boolean) => void;
}

function pctLabel(score: number): string {
  const pct = Math.round(score * 100);
  return `${Math.max(0, Math.min(100, pct))}%`;
}

function RatingSection({ ratings, showZh }: { ratings: ReverseRatingItem[]; showZh: boolean }) {
  if (!ratings.length) return null;
  const sorted = [...ratings].sort((a, b) => b.score - a.score);
  return (
    <section className={styles.reverseBreakdownSection} aria-label="分级评估">
      <div className={styles.reverseBreakdownHead}>
        <strong className="small">分级评估（全年龄 / 擦边 / R18）</strong>
      </div>
      <div className={styles.reverseRatingList}>
        {sorted.map((item) => {
          const zh = showZh ? ratingZhLabel(item.raw_tag || item.tag) : '';
          const width = Math.max(0, Math.min(100, item.score * 100));
          const tone = item.raw_tag === 'explicit'
            ? 'danger'
            : item.raw_tag === 'questionable'
              ? 'warn'
              : item.raw_tag === 'sensitive'
                ? 'accent'
                : 'ok';
          return (
            <div key={item.raw_tag || item.tag} className={styles.reverseRatingRow}>
              <span className={styles.reverseTagMain}>
                <span>{item.tag}</span>
                {zh && <span className={styles.reverseTagZh}>· {zh}</span>}
              </span>
              <span className={styles.reverseRatingBarTrack} aria-hidden="true">
                <span
                  className={styles.reverseRatingBarFill}
                  data-tone={tone}
                  style={{ width: `${width > 0 ? Math.max(width, 1.5) : 0}%` }}
                />
              </span>
              <span className={styles.reverseTagScore}>{pctLabel(item.score)}</span>
            </div>
          );
        })}
      </div>
    </section>
  );
}

function TagRow({
  entry,
  interactive,
  zh,
  onToggle,
}: {
  entry: EvaluatedReverseTag;
  interactive: boolean;
  zh: string | null;
  onToggle?: (key: string, nextSelected: boolean) => void;
}) {
  const width = Math.max(0, Math.min(100, entry.score * 100));
  const statusBadge = entry.manualState === true
    ? '手动保留'
    : entry.manualState === false
      ? '手动剔除'
      : entry.blockedByList && entry.meetsThreshold
        ? '已过滤'
        : !entry.selected && !entry.meetsThreshold
          ? '低于阈值'
          : '';

  const content = (
    <>
      <span className={styles.reverseTagMain}>
        {interactive && (
          <input
            type="checkbox"
            checked={entry.selected}
            tabIndex={-1}
            readOnly
            aria-hidden="true"
          />
        )}
        <span className={styles.reverseTagName}>{entry.displayTag}</span>
        {zh && <span className={styles.reverseTagZh}>· {zh}</span>}
        {statusBadge && <span className={styles.reverseTagBadge} data-blocked={entry.blockedByList ? 'true' : undefined}>{statusBadge}</span>}
      </span>
      <span className={styles.reverseTagBarTrack} aria-hidden="true">
        <span
          className={styles.reverseTagBarFill}
          data-selected={entry.selected ? 'true' : 'false'}
          style={{ width: `${Math.max(width, 2)}%` }}
        />
      </span>
      <span className={styles.reverseTagScore}>{pctLabel(entry.score)}</span>
    </>
  );

  if (interactive && onToggle) {
    return (
      <button
        type="button"
        className={`${styles.reverseTagRow} ${!entry.selected ? styles.reverseTagRowDimmed : ''}`}
        aria-pressed={entry.selected}
        onClick={() => onToggle(entry.key, !entry.selected)}
      >
        {content}
      </button>
    );
  }

  return (
    <div className={`${styles.reverseTagRow} ${styles.reverseTagRowStatic} ${!entry.selected ? styles.reverseTagRowDimmed : ''}`}>
      {content}
    </div>
  );
}

export function ReverseTagBreakdown({
  result,
  mode,
  showZh = true,
  filterOptions,
  characterTags: propCharTags,
  generalTags: propGenTags,
  selectedCount: propSelectedCount,
  onToggleTag,
}: ReverseTagBreakdownProps) {
  const [dict, setDict] = useState<Record<string, string> | null>(null);
  const [search, setSearch] = useState('');
  const [expanded, setExpanded] = useState(false);

  const hasTags = Boolean(result.tags && result.tags.length > 0);
  const hasRatings = Boolean(result.ratings && result.ratings.length > 0);

  useEffect(() => {
    if (!showZh || !hasTags) return;
    let alive = true;
    void loadDanbooruTagDict().then((loaded) => {
      if (alive) setDict(loaded);
    });
    return () => { alive = false; };
  }, [showZh, hasTags]);

  const fallbackEval = useMemo(() => {
    if (propCharTags && propGenTags) return null;
    const opts: ReverseFilterOptions = filterOptions || {
      generalThreshold: 0,
      characterThreshold: 0,
      keepRating: false,
      replaceUnderscores: true,
      blockedTagsText: '',
      blacklistEnabled: false,
      manualOverrides: {},
    };
    return evaluateReverseTags(result.tags, result.ratings, opts);
  }, [filterOptions, propCharTags, propGenTags, result.ratings, result.tags]);

  const characterTags = propCharTags ?? fallbackEval?.characterTags ?? [];
  const generalTags = propGenTags ?? fallbackEval?.generalTags ?? [];
  const selectedCount = propSelectedCount ?? fallbackEval?.selectedCount ?? 0;

  const bounds = useMemo(() => candidateFloorBounds(result), [result]);
  const totalCandidates = characterTags.length + generalTags.length;

  const filteredGeneral = useMemo(() => {
    const q = search.trim().toLowerCase();
    if (!q) return generalTags;
    return generalTags.filter((entry) => {
      if (entry.displayTag.toLowerCase().includes(q) || entry.rawTag.toLowerCase().includes(q)) return true;
      if (showZh && dict) {
        const zh = lookupDanbooruZh(dict, entry.rawTag, entry.displayTag);
        if (zh && zh.toLowerCase().includes(q)) return true;
      }
      return false;
    });
  }, [dict, generalTags, search, showZh]);

  if (!hasTags && !hasRatings) return null;

  const interactive = mode === 'interactive';
  const visibleGeneral = interactive || expanded
    ? filteredGeneral
    : filteredGeneral.slice(0, COMPACT_GENERAL_LIMIT);
  const hiddenCount = !interactive && !expanded
    ? Math.max(0, filteredGeneral.length - COMPACT_GENERAL_LIMIT)
    : 0;
  const selectedGeneralCount = generalTags.filter((item) => item.selected).length;

  return (
    <div className={styles.reverseBreakdownStack}>
      {bounds.truncated && (
        <p className={styles.reverseNotice} role="note">
          原提交阈值较低，实时调节仅覆盖置信度最高的前 {totalCandidates} 条候选标签（通用 ≥ {bounds.generalFloor.toFixed(2)} / 角色 ≥ {bounds.characterFloor.toFixed(2)}）；若未调整滑块，上方文本框保持完整原始结果。
        </p>
      )}
      {bounds.legacyOnlyMatched && interactive && (
        <p className="muted small" role="note">
          历史任务仅含当时已命中标签，调低阈值不会召回未保存的低分候选。
        </p>
      )}

      {hasRatings && <RatingSection ratings={result.ratings!} showZh={showZh} />}

      {characterTags.length > 0 && (
        <section className={styles.reverseBreakdownSection} aria-label="识别角色">
          <div className={styles.reverseBreakdownHead}>
            <strong className="small">识别角色（置信度）</strong>
            <span className="muted small">
              {interactive
                ? `已选 ${characterTags.filter((item) => item.selected).length} / 候选 ${characterTags.length}`
                : `${characterTags.length} 项`}
            </span>
          </div>
          <div className={styles.reverseTagList}>
            {characterTags.map((entry) => (
              <TagRow
                key={entry.key}
                entry={entry}
                interactive={interactive}
                zh={showZh ? lookupDanbooruZh(dict, entry.rawTag, entry.displayTag) : null}
                onToggle={onToggleTag}
              />
            ))}
          </div>
        </section>
      )}

      {generalTags.length > 0 && (
        <section className={styles.reverseBreakdownSection} aria-label="普通标签明细">
          <div className={styles.reverseBreakdownHead}>
            <strong className="small">
              普通标签明细（{interactive ? `已选 ${selectedGeneralCount} / 候选 ${generalTags.length}` : `${generalTags.length} 项`}）
            </strong>
            {interactive && (
              <label className={styles.reverseTagSearch}>
                <Search size={13} aria-hidden />
                <input
                  type="search"
                  aria-label="搜索标签"
                  placeholder="搜索中/英文标签"
                  value={search}
                  onChange={(e) => setSearch(e.target.value)}
                />
              </label>
            )}
          </div>
          {interactive && selectedCount === 0 && (
            <p className="muted small" role="status">
              当前阈值或过滤规则下无匹配标签，请调低阈值或放宽过滤词。
            </p>
          )}
          <div className={styles.reverseTagList}>
            {visibleGeneral.map((entry) => (
              <TagRow
                key={entry.key}
                entry={entry}
                interactive={interactive}
                zh={showZh ? lookupDanbooruZh(dict, entry.rawTag, entry.displayTag) : null}
                onToggle={onToggleTag}
              />
            ))}
            {filteredGeneral.length === 0 && search.trim() && (
              <p className="muted small">没有匹配「{search.trim()}」的候选标签</p>
            )}
          </div>
          {!interactive && filteredGeneral.length > COMPACT_GENERAL_LIMIT && (
            <button
              type="button"
              className="button ghost small"
              onClick={() => setExpanded((curr) => !curr)}
            >
              {expanded ? (
                <><ChevronUp size={13} aria-hidden />收起标签</>
              ) : (
                <><ChevronDown size={13} aria-hidden />展开全部 {filteredGeneral.length} 条（还有 {hiddenCount} 条）</>
              )}
            </button>
          )}
        </section>
      )}
    </div>
  );
}
