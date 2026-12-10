import { apiFetch } from './gpu-api';

export type TrainTargetArch = 'anima' | 'krea2' | 'moss' | 'other';
export type TrainConceptType = 'style' | 'character' | 'concept' | 'general';

export interface TrainDataset {
  id: string;
  owner_id: string;
  state: string;
  version: number;
  name: string;
  description: string;
  target_arch: TrainTargetArch;
  concept_type: TrainConceptType;
  trigger_word: string;
  keep_tokens: number;
  rgba_bg_color: '#FFFFFF' | '#000000';
  drive_account_id: string;
  drive_folder_id: string | null;
  image_count: number;
  included_count: number;
  captioned_count: number;
  total_bytes: number;
  cover_item_id: string | null;
  cover_item_ids?: string[];
  cover_thumb_urls?: string[];
  default_caption_prompt: string;
  created_at: string;
  updated_at: string;
}

export interface TrainDatasetItem {
  id: string;
  dataset_id: string;
  sha256: string;
  state: string;
  version: number;
  filename: string;
  mime: string;
  width: number;
  height: number;
  size_bytes: number;
  drive_file_id: string;
  source_kind: string;
  source_account_id?: string | null;
  source_asset_id?: string | null;
  has_alpha?: boolean;
  included: boolean;
  caption: string;
  caption_source: string;
  caption_updated_at?: string | null;
  quality_warnings: string[];
  thumb_url: string;
  created_at: string;
  updated_at: string;
}

export interface TagFrequencyItem {
  tag: string;
  count: number;
  ratio: number;
}

export interface DatasetHealthSummary {
  total_images: number;
  included_count: number;
  excluded_count: number;
  captioned_count: number;
  uncaptioned_count: number;
  low_resolution_count: number;
  extreme_aspect_ratio_count: number;
  has_alpha_count: number;
}

export interface TrainDatasetDetail {
  dataset: TrainDataset;
  items: TrainDatasetItem[];
  pagination: {
    page: number;
    page_size: number;
    total: number;
    total_pages: number;
  };
  tag_frequencies: TagFrequencyItem[];
  health_summary: DatasetHealthSummary;
}

export interface GalleryImportPreviewItem {
  file_id: string;
  filename: string;
  mime: string;
  size: number;
  source_account_id: string | null;
  transfer_mode: 'drive_copy' | 'stream_forward' | 'blocked_cross_account' | 'unsupported';
  reason: string | null;
}

export interface GalleryImportPreview {
  dataset_id: string;
  dataset_drive_account_id: string;
  allow_cross_account_import: boolean;
  total_requested: number;
  eligible_count: number;
  same_account_count: number;
  cross_account_count: number;
  cross_account_bytes: number;
  blocked_cross_account_count: number;
  unsupported_count: number;
  can_import: boolean;
  items: GalleryImportPreviewItem[];
}

export interface GalleryImportResult {
  dataset: TrainDataset;
  imported_count: number;
  deduped_count: number;
  skipped_count: number;
  same_account_copied: number;
  cross_account_streamed: number;
  error_count: number;
  items: TrainDatasetItem[];
  errors: Array<{ file_id?: string; filename: string; code: string; message: string }>;
}

export interface LocalFilesImportResult {
  dataset: TrainDataset;
  imported_count: number;
  deduped_count: number;
  error_count: number;
  items: TrainDatasetItem[];
  errors: Array<{ filename: string; code: string; message: string }>;
}

export interface BatchCaptionEditResult {
  updated_count: number;
  skipped_count: number;
  updated_item_ids: string[];
  dataset: TrainDataset;
}

export async function listTrainDatasets(): Promise<TrainDataset[]> {
  const res = await apiFetch<{ datasets: TrainDataset[] }>('/api/gpu/train/datasets');
  return res.datasets || [];
}

export async function createTrainDataset(payload: {
  name: string;
  description?: string;
  target_arch?: TrainTargetArch;
  concept_type?: TrainConceptType;
  trigger_word?: string;
  keep_tokens?: number;
  rgba_bg_color?: '#FFFFFF' | '#000000';
}): Promise<TrainDataset> {
  return apiFetch<TrainDataset>('/api/gpu/train/datasets', {
    method: 'POST',
    body: JSON.stringify(payload),
  });
}

export async function getTrainDatasetDetail(
  datasetId: string,
  params: {
    page?: number;
    page_size?: number;
    q?: string;
    tag?: string;
    included?: boolean;
    captioned?: boolean;
    warning?: string;
  } = {},
): Promise<TrainDatasetDetail> {
  const qs = new URLSearchParams();
  if (params.page) qs.set('page', String(params.page));
  if (params.page_size) qs.set('page_size', String(params.page_size));
  if (params.q) qs.set('q', params.q);
  if (params.tag) qs.set('tag', params.tag);
  if (params.included !== undefined) qs.set('included', String(params.included));
  if (params.captioned !== undefined) qs.set('captioned', String(params.captioned));
  if (params.warning) qs.set('warning', params.warning);
  const suffix = qs.toString() ? `?${qs.toString()}` : '';
  return apiFetch<TrainDatasetDetail>(`/api/gpu/train/datasets/${encodeURIComponent(datasetId)}${suffix}`);
}

export async function updateTrainDataset(
  datasetId: string,
  patch: Partial<{
    name: string;
    description: string;
    target_arch: TrainTargetArch;
    concept_type: TrainConceptType;
    trigger_word: string;
    keep_tokens: number;
    rgba_bg_color: '#FFFFFF' | '#000000';
    default_caption_prompt: string;
  }>,
): Promise<TrainDataset> {
  return apiFetch<TrainDataset>(`/api/gpu/train/datasets/${encodeURIComponent(datasetId)}`, {
    method: 'PATCH',
    body: JSON.stringify(patch),
  });
}

export async function deleteTrainDataset(datasetId: string): Promise<{ deleted: boolean }> {
  return apiFetch<{ deleted: boolean }>(`/api/gpu/train/datasets/${encodeURIComponent(datasetId)}`, {
    method: 'DELETE',
  });
}

export async function uploadTrainDatasetFiles(
  datasetId: string,
  files: File[],
  inheritPrompt = false,
): Promise<LocalFilesImportResult> {
  const form = new FormData();
  for (const file of files) {
    form.append('files', file, file.name);
  }
  form.append('inherit_prompt', inheritPrompt ? 'true' : 'false');
  return apiFetch<LocalFilesImportResult>(
    `/api/gpu/train/datasets/${encodeURIComponent(datasetId)}/import/files`,
    { method: 'POST', body: form },
    120000,
  );
}

export async function previewGalleryDatasetImport(
  datasetId: string,
  fileIds: string[],
): Promise<GalleryImportPreview> {
  return apiFetch<GalleryImportPreview>(
    `/api/gpu/train/datasets/${encodeURIComponent(datasetId)}/import/gallery/preview`,
    { method: 'POST', body: JSON.stringify({ file_ids: fileIds }) },
    30000,
  );
}

export async function importGalleryToDataset(
  datasetId: string,
  fileIds: string[],
  inheritPrompt = false,
): Promise<GalleryImportResult> {
  return apiFetch<GalleryImportResult>(
    `/api/gpu/train/datasets/${encodeURIComponent(datasetId)}/import/gallery`,
    { method: 'POST', body: JSON.stringify({ file_ids: fileIds, inherit_prompt: inheritPrompt }) },
    180000,
  );
}

export async function updateTrainDatasetItem(
  datasetId: string,
  itemId: string,
  payload: { expected_version: number; caption?: string; included?: boolean },
): Promise<TrainDatasetItem> {
  return apiFetch<TrainDatasetItem>(
    `/api/gpu/train/datasets/${encodeURIComponent(datasetId)}/items/${encodeURIComponent(itemId)}`,
    { method: 'PATCH', body: JSON.stringify(payload) },
  );
}

export async function deleteTrainDatasetItem(
  datasetId: string,
  itemId: string,
): Promise<{ deleted: boolean; dataset: TrainDataset }> {
  return apiFetch<{ deleted: boolean; dataset: TrainDataset }>(
    `/api/gpu/train/datasets/${encodeURIComponent(datasetId)}/items/${encodeURIComponent(itemId)}`,
    { method: 'DELETE' },
  );
}

export async function batchEditDatasetCaptions(
  datasetId: string,
  payload: {
    action: 'prepend_trigger' | 'remove_tags' | 'find_replace' | 'append_prefix' | 'append_suffix' | 'set_included';
    item_ids?: string[];
    trigger_word?: string;
    tags?: string[];
    find?: string;
    replace?: string;
    text?: string;
    included?: boolean;
    case_sensitive?: boolean;
  },
): Promise<BatchCaptionEditResult> {
  return apiFetch<BatchCaptionEditResult>(
    `/api/gpu/train/datasets/${encodeURIComponent(datasetId)}/items/batch-caption-edit`,
    { method: 'POST', body: JSON.stringify(payload) },
  );
}
