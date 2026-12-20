import { normalizeDanbooruKey } from './danbooru-tag-dict';
import { joinPromptParts } from './fixed-prompts';
import type { ReverseRatingItem, ReverseResult, ReverseTagItem } from './reverse-api';

export const BLOCKED_TAGS_STORAGE_KEY = 'studio.reverse.blocked_tags.v1';

export const DEFAULT_BLOCKED_TAGS_TEXT =
  'mosaic censoring, bar censor, censored, light censor, heart censor, novel censor, watermark, signature, artist name, text, speech bubble';

export interface ReverseFilterOptions {
  generalThreshold: number;
  characterThreshold: number;
  generalMcut?: boolean;
  characterMcut?: boolean;
  generalMcutThreshold?: number | null;
  characterMcutThreshold?: number | null;
  generalFloor?: number;
  characterFloor?: number;
  keepRating: boolean;
  replaceUnderscores: boolean;
  blockedTagsText: string;
  blacklistEnabled: boolean;
  manualOverrides: Record<string, boolean>;
}

export interface EvaluatedReverseTag {
  key: string;
  rawTag: string;
  displayTag: string;
  category: 'general' | 'character' | 'rating';
  score: number;
  meetsThreshold: boolean;
  blockedByList: boolean;
  manualState: boolean | undefined;
  selected: boolean;
}

export interface ReverseFilterOutput {
  tagsText: string;
  selectedCount: number;
  autoFilteredCount: number;
  effectiveGeneralThreshold: number;
  effectiveCharacterThreshold: number;
  evaluatedTags: EvaluatedReverseTag[];
  characterTags: EvaluatedReverseTag[];
  generalTags: EvaluatedReverseTag[];
  ratingTags: EvaluatedReverseTag[];
}

export function computeMcutThreshold(
  scores: number[],
  floor?: number | null,
  minThreshold = 0,
): number | null {
  const valid = scores
    .filter((value) => typeof value === 'number' && Number.isFinite(value))
    .map((value) => Math.max(0, Math.min(1, value)))
    .sort((a, b) => b - a);
  if (!valid.length) return null;
  const seq = [...valid];
  if (typeof floor === 'number' && Number.isFinite(floor)) {
    const bound = Math.max(0, Math.min(1, floor));
    if (seq[seq.length - 1] > bound) {
      seq.push(bound);
    }
  }
  if (seq.length < 2) {
    return Number(Math.max(minThreshold, Math.min(1, seq[0])).toFixed(5));
  }
  let bestIdx = 0;
  let bestDiff = -1;
  for (let i = 0; i < seq.length - 1; i += 1) {
    const diff = seq[i] - seq[i + 1];
    if (diff > bestDiff) {
      bestDiff = diff;
      bestIdx = i;
    }
  }
  const thresh = (seq[bestIdx] + seq[bestIdx + 1]) / 2;
  return Number(Math.max(minThreshold, Math.min(1, thresh)).toFixed(5));
}

export function parseBlockedTags(raw: string): Set<string> {
  const result = new Set<string>();
  for (const part of (raw || '').split(/[,，\n;；]+/)) {
    const key = normalizeDanbooruKey(part);
    if (key) result.add(key);
  }
  return result;
}

export function readStoredBlockedTags(): string {
  try {
    const saved = window.localStorage.getItem(BLOCKED_TAGS_STORAGE_KEY);
    if (saved !== null) return saved;
  } catch {
    // ignore storage failures
  }
  return DEFAULT_BLOCKED_TAGS_TEXT;
}

export function writeStoredBlockedTags(value: string): void {
  try {
    window.localStorage.setItem(BLOCKED_TAGS_STORAGE_KEY, value);
  } catch {
    // ignore storage failures
  }
}

export function formatTagForDisplay(rawTag: string, replaceUnderscores: boolean): string {
  return replaceUnderscores ? rawTag.replace(/_/g, ' ') : rawTag.replace(/\s+/g, '_');
}

export function tagKeyOf(item: { raw_tag?: string | null; tag: string }): string {
  return normalizeDanbooruKey(item.raw_tag || item.tag);
}

export function evaluateReverseTags(
  tags: ReverseTagItem[] | null | undefined,
  ratings: ReverseRatingItem[] | null | undefined,
  options: ReverseFilterOptions,
): ReverseFilterOutput {
  const blocked = options.blacklistEnabled ? parseBlockedTags(options.blockedTagsText) : new Set<string>();
  const evaluatedTags: EvaluatedReverseTag[] = [];
  const characterTags: EvaluatedReverseTag[] = [];
  const generalTags: EvaluatedReverseTag[] = [];
  const ratingTags: EvaluatedReverseTag[] = [];
  let autoFilteredCount = 0;

  let effectiveGeneralThreshold = options.generalThreshold;
  let effectiveCharacterThreshold = options.characterThreshold;
  if (options.generalMcut) {
    if (typeof options.generalMcutThreshold === 'number' && Number.isFinite(options.generalMcutThreshold)) {
      effectiveGeneralThreshold = Math.max(0, Math.min(1, options.generalMcutThreshold));
    } else {
      const genScores = (tags || [])
        .filter((item) => (item.category || 'general') === 'general')
        .map((item) => item.score);
      const computed = computeMcutThreshold(genScores, options.generalFloor ?? 0.15, 0);
      if (computed !== null) effectiveGeneralThreshold = computed;
    }
  }
  if (options.characterMcut) {
    if (typeof options.characterMcutThreshold === 'number' && Number.isFinite(options.characterMcutThreshold)) {
      effectiveCharacterThreshold = Math.max(0, Math.min(1, options.characterMcutThreshold));
    } else {
      const charScores = (tags || [])
        .filter((item) => item.category === 'character')
        .map((item) => item.score);
      const computed = computeMcutThreshold(charScores, options.characterFloor ?? 0.15, 0.15);
      effectiveCharacterThreshold = computed !== null ? computed : Math.max(0.15, options.characterThreshold);
    }
  }

  for (const item of tags || []) {
    const rawTag = item.raw_tag || item.tag;
    const key = normalizeDanbooruKey(rawTag);
    if (!key) continue;
    const category = item.category || 'general';
    const threshold = category === 'character' ? effectiveCharacterThreshold : effectiveGeneralThreshold;
    const meetsThreshold = item.score >= threshold;
    const blockedByList = blocked.has(key);
    const manualState = Object.prototype.hasOwnProperty.call(options.manualOverrides, key)
      ? options.manualOverrides[key]
      : undefined;

    // Priority: manualOverrides > blockedTags > threshold
    let selected: boolean;
    if (manualState !== undefined) {
      selected = manualState;
    } else if (blockedByList) {
      selected = false;
    } else {
      selected = meetsThreshold;
    }
    if (meetsThreshold && blockedByList && manualState === undefined) {
      autoFilteredCount += 1;
    }

    const entry: EvaluatedReverseTag = {
      key,
      rawTag,
      displayTag: formatTagForDisplay(rawTag, options.replaceUnderscores),
      category,
      score: item.score,
      meetsThreshold,
      blockedByList,
      manualState,
      selected,
    };
    evaluatedTags.push(entry);
    if (category === 'character') characterTags.push(entry);
    else if (category === 'rating') ratingTags.push(entry);
    else generalTags.push(entry);
  }

  const selectedEntries: Array<{ displayTag: string; score: number }> = [];
  if (options.keepRating && Array.isArray(ratings)) {
    for (const r of ratings) {
      const rawTag = r.raw_tag || r.tag;
      const key = normalizeDanbooruKey(rawTag);
      const meetsThreshold = r.score >= effectiveGeneralThreshold;
      const blockedByList = blocked.has(key);
      const manualState = Object.prototype.hasOwnProperty.call(options.manualOverrides, key)
        ? options.manualOverrides[key]
        : undefined;
      let selected: boolean;
      if (manualState !== undefined) {
        selected = manualState;
      } else if (blockedByList) {
        selected = false;
      } else {
        selected = meetsThreshold;
      }
      if (meetsThreshold && blockedByList && manualState === undefined) {
        autoFilteredCount += 1;
      }
      if (selected) {
        selectedEntries.push({
          displayTag: formatTagForDisplay(rawTag, options.replaceUnderscores),
          score: r.score,
        });
      }
    }
  }

  for (const entry of evaluatedTags) {
    if (entry.selected) {
      selectedEntries.push({ displayTag: entry.displayTag, score: entry.score });
    }
  }

  selectedEntries.sort((a, b) => b.score - a.score);
  const tagsText = selectedEntries.map((item) => item.displayTag).join(', ');
  return {
    tagsText,
    selectedCount: selectedEntries.length,
    autoFilteredCount,
    effectiveGeneralThreshold,
    effectiveCharacterThreshold,
    evaluatedTags,
    characterTags,
    generalTags,
    ratingTags,
  };
}

export function candidateFloorBounds(result?: ReverseResult | null): {
  hasStructuredFloors: boolean;
  generalFloor: number;
  characterFloor: number;
  truncated: boolean;
  legacyOnlyMatched: boolean;
} {
  const hasGeneral = typeof result?.general_candidate_floor === 'number' && Number.isFinite(result.general_candidate_floor);
  const hasChar = typeof result?.character_candidate_floor === 'number' && Number.isFinite(result.character_candidate_floor);
  const hasGeneric = typeof result?.candidate_floor === 'number' && Number.isFinite(result.candidate_floor);
  const hasStructuredFloors = hasGeneral || hasChar || hasGeneric;
  const fallback = hasGeneric ? (result!.candidate_floor as number) : 0.15;
  return {
    hasStructuredFloors,
    generalFloor: hasGeneral ? (result!.general_candidate_floor as number) : fallback,
    characterFloor: hasChar ? (result!.character_candidate_floor as number) : fallback,
    truncated: Boolean(result?.candidates_truncated),
    legacyOnlyMatched: !hasStructuredFloors && Boolean(result?.tags && result.tags.length > 0),
  };
}

export function buildCombinedDualPrompt(captionText: string, tagsText: string): string {
  return joinPromptParts(captionText, tagsText, 'comma');
}

export function countBlacklistMatchesInResult(
  result: ReverseResult | null | undefined,
  generalThreshold: number,
  characterThreshold: number,
  keepRating: boolean,
  blockedTagsText: string,
): number {
  if (!result?.tags?.length) return 0;
  const evaluated = evaluateReverseTags(result.tags, result.ratings, {
    generalThreshold,
    characterThreshold,
    generalMcut: Boolean(result.general_mcut_applied),
    characterMcut: Boolean(result.character_mcut_applied),
    generalMcutThreshold: result.general_mcut_applied ? (result.effective_general_threshold ?? null) : null,
    characterMcutThreshold: result.character_mcut_applied ? (result.effective_character_threshold ?? null) : null,
    generalFloor: result.general_candidate_floor ?? result.candidate_floor ?? 0.15,
    characterFloor: result.character_candidate_floor ?? result.candidate_floor ?? 0.15,
    keepRating,
    replaceUnderscores: true,
    blockedTagsText,
    blacklistEnabled: true,
    manualOverrides: {},
  });
  return evaluated.autoFilteredCount;
}
