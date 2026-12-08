import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  ChevronDown,
  Eye,
  EyeOff,
  FileText,
  Minus,
  Palette,
  Plus,
  RotateCcw,
  SlidersHorizontal,
  Sparkles,
  Tags,
  Trash2,
  Undo2,
  Wand2,
  X,
} from 'lucide-react';
import { loadDanbooruTagDict, lookupDanbooruZh } from '../lib/danbooru-tag-dict';
import type { TriggerWordChip } from '../lib/fixed-prompts';
import { translatePromptTags } from '../lib/prompt-library-api';
import {
  collapseBreaks,
  formatPromptTag,
  isLoraTag,
  isWildcardToken,
  joinPromptTags,
  normalizeTagCompareKey,
  parsePromptTag,
  splitPromptTags,
  tidyCleanDedupe,
  tidyExtractArtists,
  tidyNormalizeComfyWeights,
  tidyStripStyleBoilerplate,
  type PromptToken,
  type TidyResult,
} from '../lib/prompt-tags';
import styles from '../gpu.module.css';

const remoteZhCache = new Map<string, string>();
const remoteZhRequested = new Set<string>();

type CapsuleMode = 'weight' | 'mute' | 'delete';

interface FloatPos {
  idx: number;
  top: number;
  left: number;
  allowWeight: boolean;
  muted: boolean;
}

export interface TagCapsuleEditorProps {
  value: string;
  onChange: (next: string) => void;
  disabled?: boolean;
  storageKey?: string;
  scopeKey?: string;
  defaultOpen?: boolean;
  compact?: boolean;
  triggerWords?: TriggerWordChip[];
  onToast?: (message: string, tone?: 'info' | 'success' | 'error') => void;
}

function readOpenPref(storageKey: string | undefined, defaultOpen: boolean): boolean {
  if (!storageKey) return defaultOpen;
  try {
    const saved = localStorage.getItem(`studio-tag-capsules:${storageKey}`);
    if (saved === '1') return true;
    if (saved === '0') return false;
  } catch {
    /* ignore */
  }
  return defaultOpen;
}

function writeOpenPref(storageKey: string | undefined, open: boolean): void {
  if (!storageKey) return;
  try {
    localStorage.setItem(`studio-tag-capsules:${storageKey}`, open ? '1' : '0');
  } catch {
    /* ignore */
  }
}

export function TagCapsuleEditor({
  value,
  onChange,
  disabled = false,
  storageKey,
  scopeKey,
  defaultOpen = true,
  compact = false,
  triggerWords = [],
  onToast,
}: TagCapsuleEditorProps) {
  const [open, setOpen] = useState<boolean>(() => readOpenPref(storageKey, defaultOpen));
  const [mode, setMode] = useState<CapsuleMode>('weight');
  const [dict, setDict] = useState<Record<string, string> | null>(null);
  const [remoteZhVersion, setRemoteZhVersion] = useState(0);
  const [tidyOpen, setTidyOpen] = useState(false);
  const [undoStack, setUndoStack] = useState<string[]>([]);
  const [statusNote, setStatusNote] = useState('');
  const [editingIdx, setEditingIdx] = useState<number | null>(null);
  const [editingDraft, setEditingDraft] = useState('');
  const [adding, setAdding] = useState(false);
  const [addDraft, setAddDraft] = useState('');
  const [dragIdx, setDragIdx] = useState<number | null>(null);
  const [dropIdx, setDropIdx] = useState<number | null>(null);
  const [floatPos, setFloatPos] = useState<FloatPos | null>(null);

  const panelRef = useRef<HTMLDivElement>(null);
  const listRef = useRef<HTMLDivElement>(null);
  const tidyWrapRef = useRef<HTMLDivElement>(null);
  const floatOpsRef = useRef<HTMLDivElement>(null);
  const hideFloatTimerRef = useRef<number | null>(null);
  const statusTimerRef = useRef<number | null>(null);

  useEffect(() => {
    setUndoStack([]);
    setEditingIdx(null);
    setAdding(false);
    setFloatPos(null);
    setTidyOpen(false);
  }, [scopeKey]);

  useEffect(() => {
    if (!floatPos) return;
    const onPointerDown = (e: PointerEvent) => {
      const target = e.target as Node | null;
      if (!target) return;
      if (floatOpsRef.current?.contains(target)) return;
      if (panelRef.current?.contains(target) && (target as HTMLElement).closest?.('[data-tc-idx]')) return;
      setFloatPos(null);
    };
    document.addEventListener('pointerdown', onPointerDown);
    return () => document.removeEventListener('pointerdown', onPointerDown);
  }, [floatPos]);

  const tokens = useMemo(() => splitPromptTags(value), [value]);
  const parsedList = useMemo(
    () => tokens.map((tok) => (tok.kind === 'break' ? null : parsePromptTag(tok.raw))),
    [tokens],
  );
  const tagCount = useMemo(() => tokens.filter((t) => t.kind !== 'break').length, [tokens]);
  const mutedCount = useMemo(
    () => parsedList.filter((p) => Boolean(p?.muted)).length,
    [parsedList],
  );

  const triggerMap = useMemo(() => {
    const map = new Map<string, string[]>();
    for (const item of triggerWords) {
      const k = normalizeTagCompareKey(item.word);
      if (k) map.set(k, item.sources);
    }
    return map;
  }, [triggerWords]);

  useEffect(() => {
    if (!open || tagCount === 0 || dict) return;
    let alive = true;
    void loadDanbooruTagDict().then((loaded) => {
      if (alive) setDict(loaded);
    });
    return () => { alive = false; };
  }, [open, tagCount, dict]);

  useEffect(() => {
    if (!open || !dict || tagCount === 0) return;
    const missing: string[] = [];
    for (let i = 0; i < tokens.length; i += 1) {
      if (tokens[i].kind !== 'tag') continue;
      const content = parsedList[i]?.content || '';
      if (!content || isLoraTag(content) || isWildcardToken(content)) continue;
      if (/[\u4e00-\u9fff]/.test(content)) continue;
      if (lookupDanbooruZh(dict, content)) continue;
      const bare = content.replace(/^(?:artist:|by\s+|@)/i, '').trim();
      if (bare && lookupDanbooruZh(dict, bare)) continue;
      const key = normalizeTagCompareKey(content);
      if (!key || remoteZhRequested.has(key)) continue;
      remoteZhRequested.add(key);
      missing.push(content);
    }
    if (!missing.length) return;
    let alive = true;
    void translatePromptTags(missing)
      .then((res) => {
        let updated = false;
        for (const [k, zh] of Object.entries(res.translations || {})) {
          const nk = normalizeTagCompareKey(k);
          if (nk && zh) {
            remoteZhCache.set(nk, zh);
            updated = true;
          }
        }
        if (alive && updated) setRemoteZhVersion((v) => v + 1);
      })
      .catch(() => {
        /* fallback silently to bundled dict */
      });
    return () => { alive = false; };
  }, [open, dict, tagCount, tokens, parsedList]);

  useEffect(() => {
    if (!tidyOpen) return;
    function onDocClick(event: MouseEvent) {
      if (tidyWrapRef.current && !tidyWrapRef.current.contains(event.target as Node)) {
        setTidyOpen(false);
      }
    }
    function onDocKey(event: KeyboardEvent) {
      if (event.key === 'Escape') setTidyOpen(false);
    }
    document.addEventListener('click', onDocClick);
    document.addEventListener('keydown', onDocKey);
    return () => {
      document.removeEventListener('click', onDocClick);
      document.removeEventListener('keydown', onDocKey);
    };
  }, [tidyOpen]);

  useEffect(() => () => {
    if (hideFloatTimerRef.current !== null) window.clearTimeout(hideFloatTimerRef.current);
    if (statusTimerRef.current !== null) window.clearTimeout(statusTimerRef.current);
  }, []);

  const notify = useCallback((message: string, tone: 'info' | 'success' | 'error' = 'info') => {
    if (onToast) {
      onToast(message, tone);
      return;
    }
    setStatusNote(message);
    if (statusTimerRef.current !== null) window.clearTimeout(statusTimerRef.current);
    statusTimerRef.current = window.setTimeout(() => setStatusNote(''), 2800);
  }, [onToast]);

  const hideFloatOps = useCallback(() => {
    if (hideFloatTimerRef.current !== null) {
      window.clearTimeout(hideFloatTimerRef.current);
      hideFloatTimerRef.current = null;
    }
    setFloatPos(null);
  }, []);

  const scheduleHideFloatOps = useCallback(() => {
    if (hideFloatTimerRef.current !== null) window.clearTimeout(hideFloatTimerRef.current);
    hideFloatTimerRef.current = window.setTimeout(() => {
      setFloatPos(null);
      hideFloatTimerRef.current = null;
    }, 150);
  }, []);

  const cancelHideFloatOps = useCallback(() => {
    if (hideFloatTimerRef.current !== null) {
      window.clearTimeout(hideFloatTimerRef.current);
      hideFloatTimerRef.current = null;
    }
  }, []);

  const showFloatOpsFor = useCallback((chipEl: HTMLElement, idx: number, allowWeight: boolean, muted: boolean, isProse: boolean) => {
    if (disabled || mode !== 'weight' || editingIdx !== null) return;
    const panel = panelRef.current;
    if (!panel) return;
    cancelHideFloatOps();
    const panelRect = panel.getBoundingClientRect();
    const chipRect = chipEl.getBoundingClientRect();
    const opsW = allowWeight ? 114 : 62;
    const opsH = 28;
    let top = chipRect.top - panelRect.top - opsH - 4;
    if (top < 4) {
      top = chipRect.bottom - panelRect.top + 4;
    }
    let left = isProse
      ? chipRect.right - panelRect.left - opsW - 4
      : chipRect.left - panelRect.left + (chipRect.width - opsW) / 2;
    left = Math.max(4, Math.min(Math.max(4, panelRect.width - opsW - 4), left));
    setFloatPos({ idx, top: Math.round(top), left: Math.round(left), allowWeight, muted });
  }, [cancelHideFloatOps, disabled, editingIdx, mode]);

  const commitTokens = useCallback((nextTokens: PromptToken[]) => {
    onChange(joinPromptTags(collapseBreaks(nextTokens)));
  }, [onChange]);

  const mutateAt = useCallback((idx: number, updater: (tok: PromptToken) => PromptToken | null) => {
    if (disabled) return;
    const curr = splitPromptTags(value);
    if (idx < 0 || idx >= curr.length) return;
    const res = updater(curr[idx]);
    if (res === null) {
      curr.splice(idx, 1);
      hideFloatOps();
    } else {
      curr[idx] = res;
    }
    commitTokens(curr);
  }, [commitTokens, disabled, hideFloatOps, value]);

  const adjustWeight = useCallback((idx: number, delta: number) => {
    mutateAt(idx, (tok) => {
      if (tok.kind !== 'tag') return tok;
      const p = parsePromptTag(tok.raw);
      if (isLoraTag(p.content)) return tok;
      let nextW = Math.round((p.weight + delta) * 100) / 100;
      nextW = Math.max(0.1, Math.min(3.0, nextW));
      if (Math.abs(nextW - 1) < 0.005) nextW = 1;
      return { ...tok, raw: formatPromptTag({ content: p.content, weight: nextW, muted: p.muted }) };
    });
  }, [mutateAt]);

  const resetWeight = useCallback((idx: number) => {
    mutateAt(idx, (tok) => {
      if (tok.kind !== 'tag') return tok;
      const p = parsePromptTag(tok.raw);
      if (isLoraTag(p.content)) return tok;
      return { ...tok, raw: formatPromptTag({ content: p.content, weight: 1, muted: p.muted }) };
    });
  }, [mutateAt]);

  const toggleMute = useCallback((idx: number) => {
    mutateAt(idx, (tok) => {
      if (tok.kind === 'break') return tok;
      const p = parsePromptTag(tok.raw);
      const rawTrim = tok.raw.trim();
      if (p.muted) {
        const unwrapped = rawTrim.replace(/^\/\*/, '').replace(/\*\/$/, '').trim();
        return { ...tok, raw: unwrapped };
      }
      return { ...tok, raw: `/*${rawTrim}*/` };
    });
  }, [mutateAt]);

  const removeAt = useCallback((idx: number) => {
    mutateAt(idx, () => null);
  }, [mutateAt]);

  // 更新浮条里的 muted 状态与位置（若当前项仍在且换行/状态变动）
  useEffect(() => {
    if (!floatPos) return;
    const tok = tokens[floatPos.idx];
    const parsed = parsedList[floatPos.idx];
    if (!tok || tok.kind === 'break' || !parsed) {
      setFloatPos(null);
      return;
    }
    const chipEl = listRef.current?.querySelector<HTMLElement>(`[data-tc-idx="${floatPos.idx}"]`);
    const panel = panelRef.current;
    let nextTop = floatPos.top;
    let nextLeft = floatPos.left;
    const isProse = tok.kind === 'prose';
    const allowWeight = !isProse && !isLoraTag(parsed.content);
    if (chipEl && panel) {
      const panelRect = panel.getBoundingClientRect();
      const chipRect = chipEl.getBoundingClientRect();
      const opsW = allowWeight ? 114 : 62;
      const opsH = 28;
      let t = chipRect.top - panelRect.top - opsH - 4;
      if (t < 4) t = chipRect.bottom - panelRect.top + 4;
      let l = isProse
        ? chipRect.right - panelRect.left - opsW - 4
        : chipRect.left - panelRect.left + (chipRect.width - opsW) / 2;
      l = Math.max(4, Math.min(Math.max(4, panelRect.width - opsW - 4), l));
      nextTop = Math.round(t);
      nextLeft = Math.round(l);
    }
    if (
      floatPos.muted !== parsed.muted
      || floatPos.allowWeight !== allowWeight
      || floatPos.top !== nextTop
      || floatPos.left !== nextLeft
    ) {
      setFloatPos((curr) => (curr ? { ...curr, top: nextTop, left: nextLeft, allowWeight, muted: parsed.muted } : null));
    }
  }, [floatPos, parsedList, tokens]);

  function unmuteAll() {
    if (disabled) return;
    const curr = splitPromptTags(value);
    let restored = 0;
    const next = curr.map((tok) => {
      if (tok.kind === 'break') return tok;
      if (parsePromptTag(tok.raw).muted) {
        restored += 1;
        return { ...tok, raw: tok.raw.trim().replace(/^\/\*/, '').replace(/\*\/$/, '').trim() };
      }
      return tok;
    });
    if (restored > 0) {
      commitTokens(next);
      notify(`已恢复 ${restored} 个屏蔽标签`, 'success');
    }
  }

  function applyTidy(fn: (text: string) => TidyResult) {
    setTidyOpen(false);
    if (disabled) return;
    const before = value;
    const res = fn(before);
    if (!res.changed) {
      notify(res.message, 'info');
      return;
    }
    setUndoStack((prev) => [...prev.slice(-9), before]);
    onChange(res.text);
    hideFloatOps();
    notify(res.message, 'success');
  }

  function undoTidy() {
    setTidyOpen(false);
    if (disabled || undoStack.length === 0) return;
    const prev = undoStack[undoStack.length - 1];
    setUndoStack((stack) => stack.slice(0, -1));
    onChange(prev);
    hideFloatOps();
    notify('已撤销上次整理', 'info');
  }

  function startEdit(idx: number) {
    if (disabled || mode !== 'weight') return;
    const parsed = parsedList[idx];
    if (!parsed) return;
    hideFloatOps();
    setEditingIdx(idx);
    setEditingDraft(parsed.content);
  }

  function finishEdit(save: boolean) {
    if (editingIdx === null) return;
    const idx = editingIdx;
    const tok = tokens[idx];
    const parsed = parsedList[idx];
    setEditingIdx(null);
    if (!save || !tok || !parsed) return;
    const nextContent = editingDraft.trim();
    if (!nextContent) {
      removeAt(idx);
      return;
    }
    if (nextContent === parsed.content) return;
    mutateAt(idx, (cur) => ({
      ...cur,
      raw: formatPromptTag({
        content: nextContent,
        weight: cur.kind === 'prose' ? 1 : parsed.weight,
        muted: parsed.muted,
      }),
    }));
  }

  function finishAdd(save: boolean) {
    setAdding(false);
    const rawAdd = save ? addDraft.trim() : '';
    setAddDraft('');
    if (!rawAdd || disabled) return;
    const added = splitPromptTags(rawAdd);
    if (!added.length) return;
    const curr = splitPromptTags(value);
    commitTokens([...curr, ...added]);
  }

  function lookupZh(content: string): string | null {
    void remoteZhVersion;
    if (!content) return null;
    if (isWildcardToken(content)) return '动态抽卡';
    if (dict) {
      const direct = lookupDanbooruZh(dict, content);
      if (direct) return direct;
      if (/^(?:artist:|by\s+|@)/i.test(content)) {
        const bare = content.replace(/^(?:artist:|by\s+|@)/i, '').trim();
        const found = lookupDanbooruZh(dict, bare);
        if (found) return found;
      }
    }
    const nk = normalizeTagCompareKey(content);
    return (nk && remoteZhCache.get(nk)) || null;
  }

  function handleListDragOver(e: React.DragEvent<HTMLDivElement>) {
    if (dragIdx === null || disabled) return;
    e.preventDefault();
    if (e.dataTransfer) e.dataTransfer.dropEffect = 'move';
    const container = listRef.current;
    if (!container) return;
    const items = Array.from(container.querySelectorAll<HTMLElement>('[data-tc-idx]'));
    let targetIdx: number | null = null;
    for (const item of items) {
      const k = Number(item.dataset.tcIdx);
      if (k === dragIdx) continue;
      const r = item.getBoundingClientRect();
      const past = r.bottom <= e.clientY + 2
        || (e.clientY >= r.top && e.clientY <= r.bottom && r.left + r.width / 2 <= e.clientX);
      if (!past) {
        targetIdx = k;
        break;
      }
    }
    setDropIdx(targetIdx === null ? tokens.length : targetIdx);
  }

  function handleListDrop(e: React.DragEvent<HTMLDivElement>) {
    if (dragIdx === null || disabled) return;
    e.preventDefault();
    const from = dragIdx;
    const to = dropIdx;
    setDragIdx(null);
    setDropIdx(null);
    if (to === null || to === from || from < 0 || from >= tokens.length) return;
    const next = [...tokens];
    const [moved] = next.splice(from, 1);
    const dest = to > from ? to - 1 : to;
    if (dest === from) return;
    if (dest >= next.length) next.push(moved);
    else next.splice(dest, 0, moved);
    commitTokens(next);
  }

  function toggleOpen() {
    const next = !open;
    setOpen(next);
    writeOpenPref(storageKey, next);
    if (!next) {
      hideFloatOps();
      setTidyOpen(false);
    }
  }

  const MODE_DEFS: Array<{ id: CapsuleMode; label: string; title: string; icon: React.ReactNode }> = [
    {
      id: 'weight',
      label: '调权',
      title: '默认模式：悬停调权/屏蔽/删除，单击权重归 1，双击编辑，拖拽排序',
      icon: <SlidersHorizontal size={12} aria-hidden />,
    },
    {
      id: 'mute',
      label: '屏蔽',
      title: '快捷屏蔽模式：单击胶囊原位屏蔽或恢复（不删词，生图自动跳过）',
      icon: <EyeOff size={12} aria-hidden />,
    },
    {
      id: 'delete',
      label: '删除',
      title: '快捷删除模式：单击胶囊立即删除',
      icon: <Trash2 size={12} aria-hidden />,
    },
  ];

  return (
    <div
      ref={panelRef}
      className={`${styles.tcPanel} ${compact ? styles.tcPanelCompact : ''}`}
      data-open={open}
    >
      <div className={styles.tcBar}>
        <button
          type="button"
          className={styles.tcToggleBtn}
          aria-expanded={open}
          onClick={toggleOpen}
        >
          <ChevronDown size={14} aria-hidden className={open ? styles.chevOpen : styles.chev} />
          <Tags size={13} aria-hidden />
          <span>双语胶囊</span>
          <span className={styles.tcCount}>{tagCount}</span>
          {mutedCount > 0 && (
            <span className={styles.tcMutedBadge} title="这些标签已原位屏蔽，提交生图时会自动跳过">
              {mutedCount} 已屏蔽
            </span>
          )}
        </button>

        {open && (
          <div className={styles.tcTools}>
            <div className={styles.tcModes} role="group" aria-label="胶囊操作模式">
              {MODE_DEFS.map((def) => (
                <button
                  key={def.id}
                  type="button"
                  className={styles.tcModeBtn}
                  data-active={mode === def.id}
                  aria-pressed={mode === def.id}
                  disabled={disabled}
                  title={def.title}
                  onClick={() => {
                    setMode(def.id);
                    hideFloatOps();
                  }}
                >
                  {def.icon}
                  <span>{def.label}</span>
                </button>
              ))}
            </div>

            <div className={styles.tcTidyWrap} ref={tidyWrapRef}>
              <button
                type="button"
                className={styles.tcUtilBtn}
                disabled={disabled}
                aria-expanded={tidyOpen}
                title="提示词整理小魔杖：去重 / 统一 ComfyUI 权重 / 剥离画风 / 提取画师"
                onClick={(e) => {
                  e.stopPropagation();
                  setTidyOpen((curr) => !curr);
                }}
              >
                <Wand2 size={12} aria-hidden />
                <span>整理</span>
              </button>
              {tidyOpen && (
                <div className={styles.tcTidyMenu} role="menu">
                  <button type="button" className={styles.tcTidyItem} role="menuitem" onClick={() => applyTidy(tidyCleanDedupe)}>
                    <span className={styles.tcTidyTitle}>清洗并去重</span>
                    <span className={styles.tcTidyDesc}>规整中文标点与空格，删掉重复词</span>
                  </button>
                  <button type="button" className={styles.tcTidyItem} role="menuitem" onClick={() => applyTidy(tidyNormalizeComfyWeights)}>
                    <span className={styles.tcTidyTitle}>统一为 ComfyUI 权重</span>
                    <span className={styles.tcTidyDesc}>将 NAI :: / {'{}'} / [] / 多层括号转为 (词:1.2)</span>
                  </button>
                  <button type="button" className={styles.tcTidyItem} role="menuitem" onClick={() => applyTidy(tidyStripStyleBoilerplate)}>
                    <span className={styles.tcTidyTitle}>剥离画风与质量词</span>
                    <span className={styles.tcTidyDesc}>去掉画师、质量词与年代词，只留主体</span>
                  </button>
                  <button type="button" className={styles.tcTidyItem} role="menuitem" onClick={() => applyTidy(tidyExtractArtists)}>
                    <span className={styles.tcTidyTitle}>只提取画师标签</span>
                    <span className={styles.tcTidyDesc}>仅保留 artist: / by 画师词</span>
                  </button>
                  <div className={styles.tcTidySep} />
                  <button
                    type="button"
                    className={styles.tcTidyItem}
                    role="menuitem"
                    disabled={undoStack.length === 0}
                    onClick={undoTidy}
                  >
                    <span className={styles.tcTidyTitle}>
                      <Undo2 size={12} aria-hidden /> 撤销上次整理{undoStack.length > 0 ? ` (${undoStack.length})` : ''}
                    </span>
                    <span className={styles.tcTidyDesc}>恢复整理前的提示词（最多 10 步）</span>
                  </button>
                </div>
              )}
            </div>

            {mutedCount > 0 && (
              <button
                type="button"
                className={`${styles.tcUtilBtn} ${styles.tcUtilWarn}`}
                disabled={disabled}
                title="一键恢复全部原位屏蔽的标签"
                onClick={unmuteAll}
              >
                <RotateCcw size={12} aria-hidden />
                <span>取消屏蔽</span>
              </button>
            )}
          </div>
        )}
      </div>

      {open && (
        <>
          <div
            ref={listRef}
            className={styles.tcList}
            data-mode={mode}
            onScroll={hideFloatOps}
            onDragOver={handleListDragOver}
            onDrop={handleListDrop}
          >
            {tagCount === 0 && !adding && (
              <span className={styles.tcEmpty}>输入提示词后自动生成双语胶囊，支持 (tag:1.2) 调权、原位屏蔽与拖拽排序</span>
            )}

            {tokens.map((tok, idx) => {
              if (tok.kind === 'break') {
                return (
                  <span
                    key={`br-${idx}`}
                    className={styles.tcBreakPill}
                    title={mode === 'delete' ? '点击移除换行符' : '换行符（删除模式下可点击移除）'}
                    onClick={() => {
                      if (mode === 'delete' && !disabled) removeAt(idx);
                    }}
                  >
                    ↵
                  </span>
                );
              }

              const parsed = parsedList[idx]!;
              const isProse = tok.kind === 'prose';
              const isEditing = editingIdx === idx;
              const zh = isProse ? null : lookupZh(parsed.content);
              const loraSources = !isProse ? triggerMap.get(normalizeTagCompareKey(parsed.content)) : undefined;
              const isLoraTrigger = Boolean(loraSources?.length);
              const dropBefore = dropIdx === idx && dragIdx !== null && dragIdx !== idx;

              if (isEditing) {
                return (
                  <div key={`edit-${idx}`} className={`${styles.tcChip} ${styles.tcEditing} ${isProse ? styles.tcProse : ''}`}>
                    {isProse ? (
                      <textarea
                        className={`${styles.tcInput} ${styles.tcInputProse}`}
                        rows={3}
                        autoFocus
                        value={editingDraft}
                        onChange={(e) => setEditingDraft(e.target.value)}
                        onBlur={() => finishEdit(true)}
                        onKeyDown={(e) => {
                          if (e.key === 'Enter' && (e.ctrlKey || e.metaKey)) {
                            e.preventDefault();
                            finishEdit(true);
                          } else if (e.key === 'Escape') {
                            e.preventDefault();
                            finishEdit(false);
                          }
                        }}
                      />
                    ) : (
                      <input
                        className={styles.tcInput}
                        autoFocus
                        value={editingDraft}
                        placeholder="输入标签，回车保存"
                        onChange={(e) => setEditingDraft(e.target.value)}
                        onBlur={() => finishEdit(true)}
                        onKeyDown={(e) => {
                          if (e.nativeEvent.isComposing || e.keyCode === 229) return;
                          if (e.key === 'Enter') {
                            e.preventDefault();
                            finishEdit(true);
                          } else if (e.key === 'Escape') {
                            e.preventDefault();
                            finishEdit(false);
                          }
                        }}
                      />
                    )}
                  </div>
                );
              }

              const tipLines = [parsed.content];
              if (zh) tipLines.push(zh);
              if (isLoraTrigger && loraSources) tipLines.push(`LoRA 触发词：${loraSources.join('、')}`);
              if (parsed.muted) tipLines.push('已原位屏蔽（提交生图时自动跳过）');
              tipLines.push(
                isProse
                  ? '自然语言整段保护 · 双击编辑 · 屏蔽模式单击跳过'
                  : 'ComfyUI 权重 (tag:1.2) · 双击编辑 · 拖拽排序',
              );

              const allowWeight = !isProse && !isLoraTag(parsed.content);

              return (
                <div
                  key={`${idx}-${tok.raw}`}
                  data-tc-idx={idx}
                  tabIndex={disabled ? undefined : 0}
                  draggable={!disabled && mode === 'weight'}
                  className={[
                    styles.tcChip,
                    isProse ? styles.tcProse : '',
                    parsed.muted ? styles.tcMuted : '',
                    !parsed.muted && isLoraTrigger ? styles.tcLora : '',
                    !parsed.muted && !isLoraTrigger && parsed.isArtist ? styles.tcArtist : '',
                    !parsed.muted && parsed.weight > 1 ? styles.tcUp : '',
                    !parsed.muted && parsed.weight < 1 ? styles.tcDown : '',
                    dragIdx === idx ? styles.tcDragging : '',
                    dropBefore ? styles.tcDropBefore : '',
                  ].filter(Boolean).join(' ')}
                  title={tipLines.join('\n')}
                  onMouseEnter={(e) => showFloatOpsFor(e.currentTarget, idx, allowWeight, parsed.muted, isProse)}
                  onMouseLeave={scheduleHideFloatOps}
                  onFocus={(e) => showFloatOpsFor(e.currentTarget, idx, allowWeight, parsed.muted, isProse)}
                  onClick={(e) => {
                    if (disabled) return;
                    if (mode === 'mute') toggleMute(idx);
                    else if (mode === 'delete') removeAt(idx);
                    else if (mode === 'weight') {
                      if ((e.target as HTMLElement).closest(`.${styles.tcWeight}`)) return;
                      showFloatOpsFor(e.currentTarget, idx, allowWeight, parsed.muted, isProse);
                    }
                  }}
                  onKeyDown={(e) => {
                    if (disabled || mode !== 'weight') return;
                    if (e.key === '+' || e.key === '=') {
                      if (allowWeight) {
                        e.preventDefault();
                        adjustWeight(idx, 0.1);
                      }
                    } else if (e.key === '-' || e.key === '_') {
                      if (allowWeight) {
                        e.preventDefault();
                        adjustWeight(idx, -0.1);
                      }
                    } else if (e.key === 'Enter') {
                      e.preventDefault();
                      startEdit(idx);
                    } else if (e.key === 'Delete' || e.key === 'Backspace') {
                      e.preventDefault();
                      removeAt(idx);
                    } else if (e.key === 'Escape') {
                      hideFloatOps();
                    }
                  }}
                  onDoubleClick={(e) => {
                    if (disabled || mode !== 'weight') return;
                    if ((e.target as HTMLElement).closest(`.${styles.tcWeight}`)) return;
                    e.stopPropagation();
                    startEdit(idx);
                  }}
                  onDragStart={(e) => {
                    hideFloatOps();
                    setDragIdx(idx);
                    setDropIdx(null);
                    try {
                      e.dataTransfer.effectAllowed = 'move';
                      e.dataTransfer.setData('text/plain', String(idx));
                    } catch {
                      /* ignore */
                    }
                  }}
                  onDragEnd={() => {
                    setDragIdx(null);
                    setDropIdx(null);
                  }}
                >
                  <div className={styles.tcRow}>
                    {isProse ? (
                      <span className={styles.tcProseBadge}>
                        <FileText size={11} aria-hidden />自然语言
                      </span>
                    ) : parsed.muted ? (
                      <EyeOff size={11} className={styles.tcIco} aria-hidden />
                    ) : isLoraTrigger ? (
                      <Sparkles size={11} className={styles.tcIcoLora} aria-hidden />
                    ) : parsed.isArtist ? (
                      <Palette size={11} className={styles.tcIco} aria-hidden />
                    ) : null}
                    <span className={isProse ? styles.tcEnProse : styles.tcEn}>{parsed.content}</span>
                    {!isProse && parsed.weight !== 1 && (
                      <button
                        type="button"
                        className={`${styles.tcWeight} ${parsed.weight < 1 ? styles.tcWeightDown : ''}`}
                        title="点击重置权重为 1.0"
                        onClick={(e) => {
                          if (mode !== 'weight' || disabled) return;
                          e.stopPropagation();
                          resetWeight(idx);
                        }}
                      >
                        ×{parsed.weight}
                      </button>
                    )}
                  </div>
                  {zh && <div className={styles.tcZh}>{zh}</div>}
                </div>
              );
            })}

            {adding ? (
              <div className={`${styles.tcChip} ${styles.tcEditing} ${styles.tcAddEditing}`}>
                <input
                  className={styles.tcInput}
                  autoFocus
                  value={addDraft}
                  placeholder="输入标签回车（逗号可加多个）"
                  onChange={(e) => setAddDraft(e.target.value)}
                  onBlur={() => finishAdd(true)}
                  onKeyDown={(e) => {
                    if (e.nativeEvent.isComposing || e.keyCode === 229) return;
                    if (e.key === 'Enter') {
                      e.preventDefault();
                      finishAdd(true);
                    } else if (e.key === 'Escape') {
                      e.preventDefault();
                      finishAdd(false);
                    }
                  }}
                />
              </div>
            ) : !disabled ? (
              <button
                type="button"
                className={`${styles.tcChip} ${styles.tcAdd} ${dropIdx === tokens.length && dragIdx !== null ? styles.tcDropBefore : ''}`}
                title="添加新标签（回车确认，逗号分隔多个）"
                onClick={() => {
                  hideFloatOps();
                  setAdding(true);
                  setAddDraft('');
                }}
              >
                <Plus size={12} aria-hidden />添加
              </button>
            ) : null}
          </div>

          {statusNote && (
            <div className={styles.tcStatusNote} role="status">{statusNote}</div>
          )}

          {floatPos && mode === 'weight' && !disabled && (
            <div
              ref={floatOpsRef}
              className={styles.tcFloatOps}
              style={{ top: `${floatPos.top}px`, left: `${floatPos.left}px` }}
              onMouseEnter={cancelHideFloatOps}
              onMouseLeave={scheduleHideFloatOps}
              onDoubleClick={(e) => e.stopPropagation()}
            >
              {floatPos.allowWeight && (
                <>
                  <button
                    type="button"
                    className={styles.tcOpBtn}
                    title="降低权重 −0.1（按住 Shift −0.05）"
                    aria-label="降低权重"
                    onClick={(e) => {
                      e.stopPropagation();
                      adjustWeight(floatPos.idx, e.shiftKey ? -0.05 : -0.1);
                    }}
                  >
                    <Minus size={12} aria-hidden />
                  </button>
                  <button
                    type="button"
                    className={styles.tcOpBtn}
                    title="增加权重 +0.1（按住 Shift +0.05）"
                    aria-label="增加权重"
                    onClick={(e) => {
                      e.stopPropagation();
                      adjustWeight(floatPos.idx, e.shiftKey ? +0.05 : +0.1);
                    }}
                  >
                    <Plus size={12} aria-hidden />
                  </button>
                </>
              )}
              <button
                type="button"
                className={`${styles.tcOpBtn} ${floatPos.muted ? styles.tcOpActive : ''}`}
                title={floatPos.muted ? '取消屏蔽（恢复生效）' : '原位屏蔽（保留位置，生图跳过）'}
                aria-label={floatPos.muted ? '取消屏蔽' : '原位屏蔽'}
                onClick={(e) => {
                  e.stopPropagation();
                  toggleMute(floatPos.idx);
                }}
              >
                {floatPos.muted ? <Eye size={12} aria-hidden /> : <EyeOff size={12} aria-hidden />}
              </button>
              <button
                type="button"
                className={`${styles.tcOpBtn} ${styles.tcOpDel}`}
                title="删除此标签"
                aria-label="删除此标签"
                onClick={(e) => {
                  e.stopPropagation();
                  removeAt(floatPos.idx);
                }}
              >
                <X size={12} aria-hidden />
              </button>
            </div>
          )}
        </>
      )}
    </div>
  );
}
