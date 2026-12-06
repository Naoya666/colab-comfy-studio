/**
 * Typed client for /api/prompt-library/* endpoints (suggest, translate, favorites, PoseWear, Danbooru, Wildcards).
 */
import { apiFetch, sessionToken } from './gpu-api';

export interface TagSuggestItem {
  tag: string;
  display: string;
  category: number; // 0=general, 1=artist, 3=copyright, 4=character, 5=meta
  count: number;
  alias: string;
  zh: string;
}

export interface FavoritePromptItem {
  text: string;
  category: string;
  zh?: string;
}

export interface PromptLibraryMeta {
  hidden_tags: string[];
  hidden_categories: string[];
  category_order: string[];
  categories: string[];
}

export interface PoseWearCatalogMeta {
  key: string;
  label: string;
  icon: string;
  booru_specific: boolean;
  total: number;
  adult_count: number;
  cats: string[];
}

export interface PoseWearAngle {
  zh: string;
  en: string;
  thumb_url: string;
  full_url: string;
}

export interface PoseWearItem {
  id: string;
  catalog: string;
  title_zh: string;
  desc_zh: string;
  cat: string;
  line: string;
  adult: boolean;
  prompt: string;
  thumb_url: string;
  full_url: string;
  angles: PoseWearAngle[];
  // Draw slot optional fields
  sub_zh?: string;
  badges?: string[];
  angle_zh?: string;
  mode?: string;
}

export interface PoseWearListResponse {
  catalog: string;
  total: number;
  page: number;
  total_pages: number;
  items: PoseWearItem[];
}

export interface DanbooruTagItem {
  raw: string;
  tag: string;
  zh: string;
  junk?: boolean;
}

export interface DanbooruPost {
  id: number;
  score: number;
  rating: string;
  width: number;
  height: number;
  thumb_url: string;
  sample_url: string;
  artists: DanbooruTagItem[];
  characters: DanbooruTagItem[];
  copyrights: DanbooruTagItem[];
  general: DanbooruTagItem[];
}

export interface DanbooruSearchResponse {
  mode: 'search' | 'post';
  posts: DanbooruPost[];
  page: number;
  has_more: boolean;
  note: string;
}

export interface DanbooruAutocompleteItem {
  value: string;
  label: string;
  zh: string;
  count: number;
}

export interface DanbooruQuickTag {
  id: string;
  label: string;
  query: string;
  builtin?: boolean;
}

export interface DanbooruQuickTagsResponse {
  items: DanbooruQuickTag[];
  is_custom: boolean;
}

export interface WildcardCard {
  type: string;
  name: string;
  tags: string;
  line_count: number;
  has_cover: boolean;
  cover_url: string;
  token: string;
}

export interface WildcardExpansion {
  token: string;
  category: string;
  card: string;
  value: string;
}

function postJson(body: unknown): RequestInit {
  return {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  };
}

export function suggestPromptTags(
  keyword: string,
  opts?: { limit?: number; artistsOnly?: boolean },
): Promise<{ keyword: string; items: TagSuggestItem[] }> {
  return apiFetch('/api/prompt-library/suggest', postJson({
    keyword,
    limit: opts?.limit ?? 18,
    artists_only: opts?.artistsOnly ?? false,
  }));
}

export function translatePromptTags(tags: string[]): Promise<{ translations: Record<string, string> }> {
  return apiFetch('/api/prompt-library/translate', postJson({ tags }));
}

export function fetchPromptFavorites(): Promise<{ items: FavoritePromptItem[]; meta: PromptLibraryMeta }> {
  return apiFetch('/api/prompt-library/favorites');
}

export function addPromptFavorite(
  text: string,
  category: string,
  zh = '',
): Promise<{ items: FavoritePromptItem[] }> {
  return apiFetch('/api/prompt-library/favorites', postJson({ text, category, zh }));
}

export function deletePromptFavorite(text: string): Promise<{ items: FavoritePromptItem[] }> {
  return apiFetch('/api/prompt-library/favorites/delete', postJson({ text }));
}

export function deletePromptFavoriteCategory(
  category: string,
): Promise<{ items: FavoritePromptItem[]; meta: PromptLibraryMeta }> {
  return apiFetch('/api/prompt-library/favorites/delete-category', postJson({ category }));
}

export function savePromptLibraryMeta(patch: Partial<PromptLibraryMeta>): Promise<PromptLibraryMeta> {
  return apiFetch('/api/prompt-library/meta', postJson(patch));
}

export function fetchPoseWearMeta(): Promise<{ catalogs: PoseWearCatalogMeta[] }> {
  return apiFetch('/api/prompt-library/posewear/meta');
}

export function fetchPoseWearList(params: {
  catalog: string;
  cat?: string;
  q?: string;
  adult?: 'all' | 'safe' | 'adult_only';
  page?: number;
  limit?: number;
}): Promise<PoseWearListResponse> {
  const qs = new URLSearchParams();
  qs.set('catalog', params.catalog);
  if (params.cat) qs.set('cat', params.cat);
  if (params.q) qs.set('q', params.q);
  if (params.adult) qs.set('adult', params.adult);
  if (params.page) qs.set('page', String(params.page));
  if (params.limit) qs.set('limit', String(params.limit));
  return apiFetch(`/api/prompt-library/posewear/list?${qs.toString()}`);
}

export function drawPoseWearBlindbox(params: {
  slots: string[];
  char_mode: 'anime_char' | 'oc';
  char_series: string;
  pose_lib: 'poses' | 'depths';
  people: 'solo' | 'couple' | 'all';
  outfit: 'anime' | 'costumes' | 'dynasties';
  adult: 'all' | 'safe' | 'adult_only';
  exclude?: string[];
}): Promise<{ slots: Record<string, PoseWearItem> }> {
  const qs = new URLSearchParams();
  qs.set('slots', params.slots.join(','));
  qs.set('char_mode', params.char_mode);
  qs.set('char_series', params.char_series);
  qs.set('pose_lib', params.pose_lib);
  qs.set('people', params.people);
  qs.set('outfit', params.outfit);
  qs.set('adult', params.adult);
  if (params.exclude?.length) qs.set('exclude', params.exclude.join(','));
  return apiFetch(`/api/prompt-library/posewear/draw?${qs.toString()}`);
}

export function danbooruAutocomplete(q: string, limit = 10): Promise<{ items: DanbooruAutocompleteItem[] }> {
  const qs = new URLSearchParams({ q, limit: String(limit) });
  return apiFetch(`/api/prompt-library/danbooru/autocomplete?${qs.toString()}`);
}

export function fetchDanbooruQuickTags(): Promise<DanbooruQuickTagsResponse> {
  return apiFetch('/api/prompt-library/danbooru/quick-tags');
}

export function addDanbooruQuickTag(label: string, query: string): Promise<DanbooruQuickTagsResponse> {
  return apiFetch('/api/prompt-library/danbooru/quick-tags', postJson({ label, query }));
}

export function deleteDanbooruQuickTag(tagId: string): Promise<DanbooruQuickTagsResponse> {
  return apiFetch(`/api/prompt-library/danbooru/quick-tags/${encodeURIComponent(tagId)}`, {
    method: 'DELETE',
  });
}

export function resetDanbooruQuickTags(): Promise<DanbooruQuickTagsResponse> {
  return apiFetch('/api/prompt-library/danbooru/quick-tags/reset', { method: 'POST' });
}

export function danbooruSearch(params: {
  q?: string;
  rating?: 'all' | 'safe';
  page?: number;
  limit?: number;
}): Promise<DanbooruSearchResponse> {
  const qs = new URLSearchParams();
  if (params.q) qs.set('q', params.q);
  if (params.rating) qs.set('rating', params.rating);
  if (params.page) qs.set('page', String(params.page));
  if (params.limit) qs.set('limit', String(params.limit));
  return apiFetch(`/api/prompt-library/danbooru/search?${qs.toString()}`, {}, 20000);
}

export function fetchWildcardTypes(): Promise<{ types: string[] }> {
  return apiFetch('/api/prompt-library/wildcards/types');
}

export function createWildcardType(type: string): Promise<{ created: boolean; types: string[] }> {
  return apiFetch('/api/prompt-library/wildcards/types', postJson({ type }));
}

export function deleteWildcardType(type: string): Promise<{ types: string[] }> {
  return apiFetch('/api/prompt-library/wildcards/types/delete', postJson({ type }));
}

export function reorderWildcardTypes(types: string[]): Promise<{ types: string[] }> {
  return apiFetch('/api/prompt-library/wildcards/types/reorder', postJson({ types }));
}

export function fetchWildcardCards(type: string): Promise<{ type: string; cards: WildcardCard[] }> {
  return apiFetch(`/api/prompt-library/wildcards/${encodeURIComponent(type)}/cards`);
}

export function saveWildcardCard(
  type: string,
  name: string,
  tags: string,
): Promise<{ card: { type: string; name: string; tags: string; token: string } }> {
  return apiFetch('/api/prompt-library/wildcards/cards', postJson({ type, name, tags }));
}

export function deleteWildcardCard(type: string, name: string): Promise<{ deleted: boolean }> {
  return apiFetch(`/api/prompt-library/wildcards/${encodeURIComponent(type)}/${encodeURIComponent(name)}`, {
    method: 'DELETE',
  });
}

export async function uploadWildcardCover(
  type: string,
  name: string,
  file: File,
): Promise<{ cover_url: string }> {
  const form = new FormData();
  form.append('file', file);
  const headers = new Headers();
  const token = sessionToken();
  if (token) headers.set('Authorization', `Bearer ${token}`);
  const resp = await fetch(
    `/api/prompt-library/wildcards/${encodeURIComponent(type)}/${encodeURIComponent(name)}/cover`,
    { method: 'POST', body: form, headers, credentials: 'same-origin' },
  );
  const json = await resp.json().catch(() => ({}));
  if (!resp.ok || json.error) {
    throw new Error(json?.error?.message || `上传封面失败 (${resp.status})`);
  }
  return json.data as { cover_url: string };
}

export function setWildcardCoverFromAsset(
  type: string,
  name: string,
  assetId: string,
): Promise<{ cover_url: string }> {
  return apiFetch(
    `/api/prompt-library/wildcards/${encodeURIComponent(type)}/${encodeURIComponent(name)}/cover-from-asset`,
    postJson({ asset_id: assetId }),
  );
}

export function previewWildcardExpansion(
  text: string,
): Promise<{ expanded: string; expansions: WildcardExpansion[] }> {
  return apiFetch('/api/prompt-library/wildcards/preview', postJson({ text }));
}
