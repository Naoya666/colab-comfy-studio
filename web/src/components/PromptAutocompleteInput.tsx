import { useEffect, useRef, useState, type KeyboardEvent } from 'react';
import {
  fetchWildcardCards,
  fetchWildcardTypes,
  suggestPromptTags,
  type TagSuggestItem,
  type WildcardCard,
} from '../lib/prompt-library-api';
import { formatTagForDialect, type PromptDialect } from '../lib/prompt-dialect';
import styles from './PromptLibraryModals.module.css';

interface PromptAutocompleteInputProps {
  id?: string;
  ariaLabel: string;
  value: string;
  onChange: (next: string) => void;
  disabled?: boolean;
  placeholder?: string;
  rows?: number;
  dialect: PromptDialect;
  onSubmitShortcut?: () => void;
}

type SuggestKind = 'tag' | 'artist' | 'wildcard';

interface SuggestOption {
  key: string;
  kind: SuggestKind;
  label: string;
  zh: string;
  insertText: string;
  meta: string;
  thumb?: string;
}

const CATEGORY_LABELS: Record<number, string> = {
  0: '通用',
  1: '画师',
  3: '作品',
  4: '角色',
  5: '元信息',
};

let cachedWcIndex: { fetchedAt: number; items: Array<{ type: string; card?: WildcardCard; special?: '随机' | '顺序' }> } | null = null;

async function loadWildcardIndex(): Promise<Array<{ type: string; card?: WildcardCard; special?: '随机' | '顺序' }>> {
  const now = Date.now();
  if (cachedWcIndex && now - cachedWcIndex.fetchedAt < 15000) {
    return cachedWcIndex.items;
  }
  const { types } = await fetchWildcardTypes();
  const out: Array<{ type: string; card?: WildcardCard; special?: '随机' | '顺序' }> = [];
  const cardGroups = await Promise.all(
    types.map((t) => fetchWildcardCards(t).catch(() => ({ type: t, cards: [] }))),
  );
  for (const grp of cardGroups) {
    if (grp.cards.length > 0) {
      out.push({ type: grp.type, special: '随机' });
      out.push({ type: grp.type, special: '顺序' });
    }
    for (const c of grp.cards) {
      out.push({ type: grp.type, card: c });
    }
  }
  cachedWcIndex = { fetchedAt: now, items: out };
  return out;
}

export function invalidateWildcardAutocompleteCache(): void {
  cachedWcIndex = null;
}

function extractTokenAtCursor(text: string, cursor: number): {
  start: number;
  end: number;
  raw: string;
  mode: SuggestKind | null;
  query: string;
} {
  const safeCursor = Math.max(0, Math.min(cursor, text.length));
  let start = safeCursor;
  while (start > 0 && !/[,\n，]/.test(text[start - 1])) {
    start -= 1;
  }
  while (start < safeCursor && /\s/.test(text[start])) {
    start += 1;
  }
  let end = safeCursor;
  while (end < text.length && !/[,\n，]/.test(text[end])) {
    end += 1;
  }
  const raw = text.slice(start, safeCursor);
  if (!raw) return { start, end, raw: '', mode: null, query: '' };
  if (raw.startsWith('__')) {
    return { start, end, raw, mode: 'wildcard', query: raw.slice(2).replace(/__$/, '') };
  }
  if (raw.startsWith('@')) {
    return { start, end, raw, mode: 'artist', query: raw.slice(1) };
  }
  const hasCjk = /[\u4e00-\u9fff]/.test(raw);
  if ((hasCjk && raw.length >= 1) || (!hasCjk && raw.length >= 2)) {
    return { start, end, raw, mode: 'tag', query: raw };
  }
  return { start, end, raw, mode: null, query: '' };
}

function formatCount(n: number): string {
  if (!n) return '';
  if (n >= 10000) return `${(n / 1000).toFixed(0)}k`;
  if (n >= 1000) return `${(n / 1000).toFixed(1)}k`;
  return String(n);
}

export function PromptAutocompleteInput({
  id,
  ariaLabel,
  value,
  onChange,
  disabled = false,
  placeholder,
  rows = 3,
  dialect,
  onSubmitShortcut,
}: PromptAutocompleteInputProps) {
  const wrapRef = useRef<HTMLDivElement>(null);
  const taRef = useRef<HTMLTextAreaElement>(null);
  const reqSeqRef = useRef(0);
  const timerRef = useRef<number | null>(null);

  const [open, setOpen] = useState(false);
  const [activeIdx, setActiveIdx] = useState(0);
  const [options, setOptions] = useState<SuggestOption[]>([]);
  const [modeHint, setModeHint] = useState<SuggestKind>('tag');
  const [tokenSpan, setTokenSpan] = useState<{ start: number; end: number }>({ start: 0, end: 0 });

  useEffect(() => {
    function onDocPointer(e: PointerEvent) {
      if (wrapRef.current && !wrapRef.current.contains(e.target as Node)) {
        setOpen(false);
      }
    }
    document.addEventListener('pointerdown', onDocPointer);
    return () => document.removeEventListener('pointerdown', onDocPointer);
  }, []);

  useEffect(() => () => {
    if (timerRef.current !== null) window.clearTimeout(timerRef.current);
  }, []);

  function scheduleSuggest(nextText: string, cursorPos: number) {
    if (timerRef.current !== null) window.clearTimeout(timerRef.current);
    const info = extractTokenAtCursor(nextText, cursorPos);
    if (!info.mode) {
      setOpen(false);
      setOptions([]);
      return;
    }
    setTokenSpan({ start: info.start, end: info.end });
    setModeHint(info.mode);
    const seq = ++reqSeqRef.current;

    timerRef.current = window.setTimeout(async () => {
      try {
        if (info.mode === 'wildcard') {
          const all = await loadWildcardIndex();
          if (reqSeqRef.current !== seq) return;
          const q = info.query.trim().toLowerCase();
          const matched: SuggestOption[] = [];
          for (const row of all) {
            if (row.special) {
              const token = `__${row.type}/${row.special}__`;
              const hay = `${row.type} ${row.special} ${token}`.toLowerCase();
              if (!q || hay.includes(q)) {
                matched.push({
                  key: token,
                  kind: 'wildcard',
                  label: token,
                  zh: row.special === '随机' ? `每次出图随机抽一张「${row.type}」卡片` : `按顺序轮换「${row.type}」卡片`,
                  insertText: token,
                  meta: row.special === '随机' ? '🎲 随机' : '🔁 顺序',
                });
              }
            } else if (row.card) {
              const c = row.card;
              const hay = `${c.type} ${c.name} ${c.tags}`.toLowerCase();
              if (!q || hay.includes(q)) {
                matched.push({
                  key: c.token,
                  kind: 'wildcard',
                  label: c.token,
                  zh: c.tags.replace(/\s+/g, ' ').slice(0, 48),
                  insertText: c.token,
                  meta: c.line_count > 1 ? `${c.line_count} 行随机` : '单行卡片',
                  thumb: c.has_cover ? c.cover_url : undefined,
                });
              }
            }
            if (matched.length >= 16) break;
          }
          setOptions(matched);
          setActiveIdx(0);
          setOpen(matched.length > 0);
          return;
        }

        if (info.mode === 'artist') {
          if (info.query.trim().length < 1) {
            setOpen(false);
            return;
          }
          const res = await suggestPromptTags(info.query, { limit: 15, artistsOnly: true });
          if (reqSeqRef.current !== seq) return;
          const mapped: SuggestOption[] = res.items.map((it: TagSuggestItem) => {
            const insertText = formatTagForDialect(it.display, {
              dialect,
              isArtist: true,
              artistPrefix: dialect === 'anima' ? '@' : 'none',
              escapeParens: dialect === 'anima',
            });
            return {
              key: `a:${it.tag}`,
              kind: 'artist',
              label: insertText,
              zh: it.zh || it.display,
              insertText,
              meta: `画师 ${formatCount(it.count)}`.trim(),
            };
          });
          setOptions(mapped);
          setActiveIdx(0);
          setOpen(mapped.length > 0);
          return;
        }

        const res = await suggestPromptTags(info.query, { limit: 15 });
        if (reqSeqRef.current !== seq) return;
        const mapped: SuggestOption[] = res.items.map((it: TagSuggestItem) => {
          const isArt = it.category === 1;
          const insertText = formatTagForDialect(it.display, {
            dialect,
            isArtist: isArt,
            artistPrefix: dialect === 'anima' ? '@' : 'none',
            escapeParens: dialect === 'anima',
          });
          return {
            key: `t:${it.tag}`,
            kind: isArt ? 'artist' : 'tag',
            label: insertText,
            zh: it.zh || (it.alias ? `别名: ${it.alias}` : ''),
            insertText,
            meta: `${CATEGORY_LABELS[it.category] || '词条'} ${formatCount(it.count)}`.trim(),
          };
        });
        setOptions(mapped);
        setActiveIdx(0);
        setOpen(mapped.length > 0);
      } catch {
        if (reqSeqRef.current === seq) {
          setOpen(false);
          setOptions([]);
        }
      }
    }, info.mode === 'wildcard' ? 40 : 140);
  }

  function commitOption(opt: SuggestOption) {
    const before = value.slice(0, tokenSpan.start);
    const after = value.slice(tokenSpan.end);
    const needComma = !after.trimStart().startsWith(',');
    const suffix = after.length > 0 ? after : (needComma ? ', ' : '');
    const next = `${before}${opt.insertText}${suffix}`;
    onChange(next);
    setOpen(false);
    setOptions([]);
    const nextCursor = before.length + opt.insertText.length + (after.length === 0 && needComma ? 2 : 0);
    window.requestAnimationFrame(() => {
      if (taRef.current) {
        taRef.current.focus();
        taRef.current.setSelectionRange(nextCursor, nextCursor);
      }
    });
  }

  function handleKeyDown(e: KeyboardEvent<HTMLTextAreaElement>) {
    if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') {
      e.preventDefault();
      setOpen(false);
      onSubmitShortcut?.();
      return;
    }
    if (!open || !options.length) return;
    if (e.key === 'ArrowDown') {
      e.preventDefault();
      setActiveIdx((i) => (i + 1) % options.length);
    } else if (e.key === 'ArrowUp') {
      e.preventDefault();
      setActiveIdx((i) => (i - 1 + options.length) % options.length);
    } else if (e.key === 'Enter' || e.key === 'Tab') {
      e.preventDefault();
      commitOption(options[activeIdx] || options[0]);
    } else if (e.key === 'Escape') {
      e.preventDefault();
      setOpen(false);
    }
  }

  return (
    <div ref={wrapRef} className={styles.acWrap}>
      <textarea
        ref={taRef}
        id={id}
        aria-label={ariaLabel}
        value={value}
        disabled={disabled}
        placeholder={placeholder}
        rows={rows}
        onChange={(e) => {
          const next = e.target.value;
          onChange(next);
          scheduleSuggest(next, e.target.selectionStart ?? next.length);
        }}
        onKeyDown={handleKeyDown}
      />
      {open && options.length > 0 && (
        <div className={styles.acMenu} role="listbox" aria-label="提示词联想补全">
          <div className={styles.acHeader}>
            <span>
              {modeHint === 'wildcard'
                ? '🎲 Wildcards 卡片联想（__分类/卡片__）'
                : modeHint === 'artist'
                  ? `🎨 画师联想（${dialect === 'anima' ? 'Anima @前缀' : '自然语言'}）`
                  : '📖 中英双语词典补全（输入 @ 搜画师，__ 搜卡片）'}
            </span>
            <span>↑↓ 选择 · Tab/Enter 填入</span>
          </div>
          {options.map((opt, idx) => (
            <button
              key={opt.key}
              type="button"
              role="option"
              aria-selected={idx === activeIdx}
              className={styles.acItem}
              data-active={idx === activeIdx}
              onMouseDown={(e) => {
                e.preventDefault();
                commitOption(opt);
              }}
            >
              <span className={styles.acItemMain}>
                {opt.thumb ? <img className={styles.acThumb} src={opt.thumb} alt="" /> : null}
                <span className={styles.acItemTag}>{opt.label}</span>
                {opt.zh ? <span className={styles.acItemZh}>{opt.zh}</span> : null}
              </span>
              <span className={styles.acItemRight}>{opt.meta}</span>
            </button>
          ))}
        </div>
      )}
    </div>
  );
}
