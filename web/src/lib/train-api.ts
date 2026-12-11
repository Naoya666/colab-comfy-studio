import { ApiError, apiFetch, sessionToken } from './gpu-api';

const API_BASE = (import.meta.env?.VITE_API_BASE_URL as string | undefined) ?? '';
const DEFAULT_ZIP_CHUNK_BYTES = 16 * 1024 * 1024; // 16 MiB client chunk size (well within 64 MiB server & 100 MiB proxy limit)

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

// ── Chunked Resumable ZIP Import & Standard ZIP Export ────────────────────────

export type TrainDatasetImportState =
  | 'uploading_chunks'
  | 'queued'
  | 'processing'
  | 'completed'
  | 'failed'
  | 'cancelled'
  | 'expired';

export interface TrainDatasetImportChunkMeta {
  offset: number;
  size: number;
  sha256: string;
  received_at?: string;
}

export interface TrainDatasetImport {
  id: string;
  owner_id: string;
  dataset_id: string;
  state: TrainDatasetImportState;
  version: number;
  source_kind: string;
  filename: string;
  total_bytes: number;
  chunk_size_bytes: number;
  expected_chunk_count: number;
  received_chunks: Record<string, TrainDatasetImportChunkMeta>;
  received_bytes: number;
  expires_at?: number;
  reserved_disk_bytes?: number;
  total_entries: number;
  processed_count: number;
  imported_count: number;
  deduped_count: number;
  skipped_count: number;
  error_count: number;
  errors?: Array<{ filename: string; code: string; message: string }>;
  error_message?: string | null;
  created_at: string;
  updated_at: string;
}

export interface ZipUploadProgress {
  phase: 'init' | 'uploading' | 'completing';
  importRecord: TrainDatasetImport | null;
  uploadedChunks: number;
  totalChunks: number;
  uploadedBytes: number;
  totalBytes: number;
  currentChunkIdx?: number;
  attempt?: number;
}

// Pure-JS SHA-256 fallback for insecure HTTP contexts where `crypto.subtle` is absent
const SHA256_K = new Uint32Array([
  0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
  0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
  0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
  0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
  0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
  0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
  0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
  0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
]);

export function sha256FallbackHex(data: Uint8Array): string {
  const len = data.length;
  const bitLenHi = Math.floor((len * 8) / 0x100000000);
  const bitLenLo = (len * 8) >>> 0;
  const paddedLen = Math.ceil((len + 9) / 64) * 64;
  const buf = new Uint8Array(paddedLen);
  buf.set(data);
  buf[len] = 0x80;
  const view = new DataView(buf.buffer);
  view.setUint32(paddedLen - 8, bitLenHi, false);
  view.setUint32(paddedLen - 4, bitLenLo, false);

  let h0 = 0x6a09e667, h1 = 0xbb67ae85, h2 = 0x3c6ef372, h3 = 0xa54ff53a;
  let h4 = 0x510e527f, h5 = 0x9b05688c, h6 = 0x1f83d9ab, h7 = 0x5be0cd19;
  const w = new Uint32Array(64);

  for (let off = 0; off < paddedLen; off += 64) {
    for (let i = 0; i < 16; i++) w[i] = view.getUint32(off + i * 4, false);
    for (let i = 16; i < 64; i++) {
      const s0 = ((w[i - 15] >>> 7) | (w[i - 15] << 25)) ^ ((w[i - 15] >>> 18) | (w[i - 15] << 14)) ^ (w[i - 15] >>> 3);
      const s1 = ((w[i - 2] >>> 17) | (w[i - 2] << 15)) ^ ((w[i - 2] >>> 19) | (w[i - 2] << 13)) ^ (w[i - 2] >>> 10);
      w[i] = (w[i - 16] + s0 + w[i - 7] + s1) >>> 0;
    }
    let a = h0, b = h1, c = h2, d = h3, e = h4, f = h5, g = h6, h = h7;
    for (let i = 0; i < 64; i++) {
      const S1 = ((e >>> 6) | (e << 26)) ^ ((e >>> 11) | (e << 21)) ^ ((e >>> 25) | (e << 7));
      const ch = (e & f) ^ (~e & g);
      const t1 = (h + S1 + ch + SHA256_K[i] + w[i]) >>> 0;
      const S0 = ((a >>> 2) | (a << 30)) ^ ((a >>> 13) | (a << 19)) ^ ((a >>> 22) | (a << 10));
      const maj = (a & b) ^ (a & c) ^ (b & c);
      const t2 = (S0 + maj) >>> 0;
      h = g; g = f; f = e; e = (d + t1) >>> 0;
      d = c; c = b; b = a; a = (t1 + t2) >>> 0;
    }
    h0 = (h0 + a) >>> 0; h1 = (h1 + b) >>> 0; h2 = (h2 + c) >>> 0; h3 = (h3 + d) >>> 0;
    h4 = (h4 + e) >>> 0; h5 = (h5 + f) >>> 0; h6 = (h6 + g) >>> 0; h7 = (h7 + h) >>> 0;
  }

  return [h0, h1, h2, h3, h4, h5, h6, h7]
    .map((v) => v.toString(16).padStart(8, '0'))
    .join('');
}

export async function sha256Hex(buffer: ArrayBuffer): Promise<string> {
  if (globalThis.crypto?.subtle) {
    const digest = await globalThis.crypto.subtle.digest('SHA-256', buffer);
    return Array.from(new Uint8Array(digest))
      .map((b) => b.toString(16).padStart(2, '0'))
      .join('');
  }
  return sha256FallbackHex(new Uint8Array(buffer));
}

function makeIdempotencyKey(prefix: string): string {
  if (globalThis.crypto?.randomUUID) {
    return `${prefix}-${globalThis.crypto.randomUUID()}`;
  }
  return `${prefix}-${Date.now()}-${Math.random().toString(36).slice(2, 12)}`;
}

async function parseErrorResponse(response: Response): Promise<ApiError> {
  const text = await response.text().catch(() => '');
  let body: Record<string, unknown> = {};
  try {
    const parsed = text ? JSON.parse(text) : {};
    if (parsed && typeof parsed === 'object') body = parsed as Record<string, unknown>;
  } catch {
    body = {};
  }
  const errObj = body.error && typeof body.error === 'object'
    ? (body.error as Record<string, unknown>)
    : body;
  return new ApiError(
    String(errObj.message || `请求失败（${response.status}）`),
    response.status,
    String(errObj.code || 'HTTP_ERROR'),
    typeof body.request_id === 'string' ? body.request_id : undefined,
    errObj.detail,
  );
}

export async function initZipDatasetImport(
  datasetId: string,
  payload: {
    filename: string;
    total_bytes: number;
    chunk_size_bytes?: number;
    inherit_prompt?: boolean;
  },
  idempotencyKey = makeIdempotencyKey('zipimp'),
): Promise<TrainDatasetImport> {
  return apiFetch<TrainDatasetImport>(
    `/api/gpu/train/datasets/${encodeURIComponent(datasetId)}/import/zip/init`,
    {
      method: 'POST',
      headers: { 'Idempotency-Key': idempotencyKey },
      body: JSON.stringify(payload),
    },
    30000,
  );
}

export async function uploadZipDatasetChunk(
  datasetId: string,
  importId: string,
  chunkIdx: number,
  chunkBytes: ArrayBuffer,
  params: { offset: number; size: number; chunkSha256: string; signal?: AbortSignal },
  timeoutMs = 180000,
): Promise<TrainDatasetImport> {
  const qs = new URLSearchParams({
    offset: String(params.offset),
    size: String(params.size),
    chunk_sha256: params.chunkSha256,
  });
  const headers = new Headers({
    'Content-Type': 'application/octet-stream',
    'X-Chunk-Offset': String(params.offset),
    'X-Chunk-Size': String(params.size),
    'X-Chunk-Sha256': params.chunkSha256,
  });
  const token = sessionToken();
  if (token) headers.set('Authorization', `Bearer ${token}`);

  const controller = new AbortController();
  const timeout = globalThis.setTimeout(() => controller.abort(), timeoutMs);
  const onParentAbort = () => controller.abort();
  params.signal?.addEventListener('abort', onParentAbort, { once: true });

  let response: Response;
  try {
    response = await fetch(
      `${API_BASE}/api/gpu/train/datasets/${encodeURIComponent(datasetId)}/import/zip/${encodeURIComponent(importId)}/chunks/${chunkIdx}?${qs.toString()}`,
      {
        method: 'PUT',
        headers,
        body: chunkBytes,
        credentials: 'include',
        signal: controller.signal,
      },
    );
  } catch (err) {
    if (controller.signal.aborted) {
      throw new ApiError(
        params.signal?.aborted ? '上传已取消' : '分片上传超时或网络中断，可断点重试',
        0,
        params.signal?.aborted ? 'ABORTED' : 'NETWORK_TIMEOUT',
      );
    }
    throw err;
  } finally {
    globalThis.clearTimeout(timeout);
    params.signal?.removeEventListener('abort', onParentAbort);
  }

  if (!response.ok) {
    throw await parseErrorResponse(response);
  }
  const envelope = (await response.json()) as { data?: TrainDatasetImport };
  return (envelope.data ?? (envelope as unknown as TrainDatasetImport));
}

export async function completeZipDatasetImport(
  datasetId: string,
  importId: string,
): Promise<TrainDatasetImport> {
  return apiFetch<TrainDatasetImport>(
    `/api/gpu/train/datasets/${encodeURIComponent(datasetId)}/import/zip/${encodeURIComponent(importId)}/complete`,
    { method: 'POST', body: JSON.stringify({}) },
    60000,
  );
}

export async function listZipDatasetImports(datasetId: string): Promise<TrainDatasetImport[]> {
  const res = await apiFetch<{ imports: TrainDatasetImport[] }>(
    `/api/gpu/train/datasets/${encodeURIComponent(datasetId)}/imports`,
  );
  return res.imports || [];
}

export async function getZipDatasetImport(
  datasetId: string,
  importId: string,
): Promise<TrainDatasetImport> {
  return apiFetch<TrainDatasetImport>(
    `/api/gpu/train/datasets/${encodeURIComponent(datasetId)}/imports/${encodeURIComponent(importId)}`,
  );
}

export async function cancelZipDatasetImport(
  datasetId: string,
  importId: string,
): Promise<TrainDatasetImport> {
  return apiFetch<TrainDatasetImport>(
    `/api/gpu/train/datasets/${encodeURIComponent(datasetId)}/imports/${encodeURIComponent(importId)}`,
    { method: 'DELETE' },
  );
}

export async function uploadZipWithResume(options: {
  datasetId: string;
  file: Blob & { name?: string };
  filename?: string;
  inheritPrompt?: boolean;
  chunkSizeBytes?: number;
  existingImport?: TrainDatasetImport | null;
  maxRetriesPerChunk?: number;
  signal?: AbortSignal;
  onProgress?: (progress: ZipUploadProgress) => void;
}): Promise<TrainDatasetImport> {
  const {
    datasetId,
    file,
    inheritPrompt = false,
    chunkSizeBytes = DEFAULT_ZIP_CHUNK_BYTES,
    maxRetriesPerChunk = 3,
    signal,
    onProgress,
  } = options;
  const filename = options.filename || file.name || 'dataset.zip';

  let record = options.existingImport ?? null;
  if (!record) {
    onProgress?.({
      phase: 'init',
      importRecord: null,
      uploadedChunks: 0,
      totalChunks: Math.max(1, Math.ceil(file.size / chunkSizeBytes)),
      uploadedBytes: 0,
      totalBytes: file.size,
    });
    record = await initZipDatasetImport(datasetId, {
      filename,
      total_bytes: file.size,
      chunk_size_bytes: Math.min(chunkSizeBytes, file.size || chunkSizeBytes),
      inherit_prompt: inheritPrompt,
    });
  } else if (record.state === 'uploading_chunks') {
    // Refresh server-side received_chunks before resuming
    record = await getZipDatasetImport(datasetId, record.id);
  }

  const effectiveChunkSize = record.chunk_size_bytes;
  const totalChunks = record.expected_chunk_count;

  for (let idx = 0; idx < totalChunks; idx++) {
    if (signal?.aborted) {
      throw new ApiError('上传已取消', 0, 'ABORTED');
    }
    const existingMeta = record.received_chunks?.[String(idx)];
    const offset = idx * effectiveChunkSize;
    const end = Math.min(file.size, offset + effectiveChunkSize);
    const expectedSize = end - offset;

    if (existingMeta && existingMeta.size === expectedSize && existingMeta.offset === offset) {
      onProgress?.({
        phase: 'uploading',
        importRecord: record,
        uploadedChunks: Object.keys(record.received_chunks || {}).length,
        totalChunks,
        uploadedBytes: record.received_bytes || 0,
        totalBytes: record.total_bytes,
        currentChunkIdx: idx,
      });
      continue;
    }

    const sliceBuffer = await file.slice(offset, end).arrayBuffer();
    const chunkSha256 = await sha256Hex(sliceBuffer);

    let lastErr: unknown = null;
    for (let attempt = 1; attempt <= maxRetriesPerChunk; attempt++) {
      onProgress?.({
        phase: 'uploading',
        importRecord: record,
        uploadedChunks: Object.keys(record.received_chunks || {}).length,
        totalChunks,
        uploadedBytes: record.received_bytes || 0,
        totalBytes: record.total_bytes,
        currentChunkIdx: idx,
        attempt,
      });
      try {
        record = await uploadZipDatasetChunk(datasetId, record.id, idx, sliceBuffer, {
          offset,
          size: expectedSize,
          chunkSha256,
          signal,
        });
        lastErr = null;
        break;
      } catch (err) {
        lastErr = err;
        // Never retry user aborts or deterministic 4xx rejections (except 408/429)
        if (
          signal?.aborted
          || (err instanceof ApiError && err.code === 'ABORTED')
          || (err instanceof ApiError && err.status >= 400 && err.status < 500 && err.status !== 408 && err.status !== 429)
        ) {
          throw err;
        }
        if (attempt < maxRetriesPerChunk) {
          await new Promise((resolve) => globalThis.setTimeout(resolve, 400 * attempt));
        }
      }
    }
    if (lastErr) throw lastErr;

    onProgress?.({
      phase: 'uploading',
      importRecord: record,
      uploadedChunks: Object.keys(record.received_chunks || {}).length,
      totalChunks,
      uploadedBytes: record.received_bytes || 0,
      totalBytes: record.total_bytes,
      currentChunkIdx: idx,
    });
  }

  onProgress?.({
    phase: 'completing',
    importRecord: record,
    uploadedChunks: totalChunks,
    totalChunks,
    uploadedBytes: record.total_bytes,
    totalBytes: record.total_bytes,
  });

  return completeZipDatasetImport(datasetId, record.id);
}

export function extractFilenameFromContentDisposition(headerValue: string | null, fallback: string): string {
  if (!headerValue) return fallback;
  const starMatch = headerValue.match(/filename\*\s*=\s*UTF-8''([^;]+)/i);
  if (starMatch && starMatch[1]) {
    try {
      return decodeURIComponent(starMatch[1].trim());
    } catch {
      return starMatch[1].trim();
    }
  }
  const plainMatch = headerValue.match(/filename\s*=\s*"?([^";]+)"?/i);
  if (plainMatch && plainMatch[1]) {
    return plainMatch[1].trim();
  }
  return fallback;
}

export async function exportTrainDatasetZip(
  datasetId: string,
  options: { includeExcluded?: boolean; fallbackFilename?: string } = {},
): Promise<{ filename: string; size: number }> {
  const headers = new Headers({ 'Content-Type': 'application/json' });
  const token = sessionToken();
  if (token) headers.set('Authorization', `Bearer ${token}`);

  const response = await fetch(
    `${API_BASE}/api/gpu/train/datasets/${encodeURIComponent(datasetId)}/export-zip`,
    {
      method: 'POST',
      headers,
      body: JSON.stringify({ include_excluded: Boolean(options.includeExcluded) }),
      credentials: 'include',
    },
  );

  if (!response.ok) {
    throw await parseErrorResponse(response);
  }

  const blob = await response.blob();
  const filename = extractFilenameFromContentDisposition(
    response.headers.get('Content-Disposition'),
    options.fallbackFilename || `${datasetId}.zip`,
  );

  const url = URL.createObjectURL(blob);
  try {
    const a = document.createElement('a');
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
  } finally {
    globalThis.setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  return { filename, size: blob.size };
}

// ── Batch Dataset Captioning (Stage 1.3) ─────────────────────────────────────

export type CaptionEngineKey =
  | 'wd14-swinv2-v3'
  | 'wd14-eva02-large-v3'
  | 'qwen3-vl-8b-instruct-q4'
  | 'qwen25-vl-7b-captioner-relaxed-q4'
  | 'joycaption-beta-one-q4'
  | 'anima-dual'
  | 'hf_space_wd14'
  | 'llm_api';

export interface CaptionEngineOption {
  engine: CaptionEngineKey;
  label: string;
  kind: 'wd14' | 'vlm' | 'dual' | 'free_cloud';
  min_compute: 'cpu' | 'gpu' | 'cloud';
  min_vram_gb: number;
  recommended_spec: { variant: string; accelerator: string; shape: string };
  wd14_model_key: string | null;
  vlm_model_key: string | null;
  target_arches: string[];
  est_seconds_per_image: number;
  description: string;
}

export interface CaptionPromptTemplate {
  id: string;
  label: string;
  system_prompt: string;
  user_prompt: string;
}

export interface CaptionComputeOption {
  target_mode: 'create_new' | 'reuse_instance' | 'hf_space' | 'llm_api';
  target_instance_id?: string;
  instance_pool: string;
  borrowed_native?: boolean;
  effective_spec: { variant: string; accelerator: string; shape: string };
  accelerator?: string;
  account_id?: string | null;
  instance_label?: string | null;
  selectable: boolean;
  cached_model_hit?: boolean;
  hourly_rate?: number | null;
  rate_source?: string | null;
  estimated_minutes?: number;
  lifecycle?: 'save' | 'retain';
  retain_idle_minutes?: number;
  warning?: string | null;
  overkill_hint?: string | null;
  reason?: string;
  reason_code?: string;
  will_shorten_lifetime?: boolean;
  shortening_reasons?: string[];
  idle_deadline_at?: number | null;
  space_url?: string;
  llm_provider_id?: string | null;
  llm_provider_name?: string | null;
  llm_model?: string | null;
}

export interface CaptionPreviewResponse {
  dataset_id: string;
  engine: CaptionEngineKey;
  provider: string;
  target_summary: {
    mode: string;
    resume_from_run_id: string | null;
    retry_failed: boolean;
    target_count: number;
    total_included_count?: number;
    already_captioned_count?: number;
    skipped_completed_count?: number;
    held_conflict_count?: number;
    skipped_failed_count?: number;
    requeued_failed_count?: number;
    unacked_count?: number;
  };
  estimated_minutes: number;
  max_borrow_images: number;
  download_channel: string;
  recommendation: {
    target_mode: 'create_new' | 'reuse_instance' | 'hf_space' | 'llm_api';
    target_instance_id: string | null;
    reason: string;
  };
  create_new: CaptionComputeOption;
  reusable_instances: CaptionComputeOption[];
  engines: CaptionEngineOption[];
  prompt_templates: CaptionPromptTemplate[];
  dataset_default_prompt: string;
  llm_vision_providers?: Array<{ id: string; name: string; model: string }>;
}

export interface CaptionConflictItem {
  item_id: string;
  filename: string;
  seq: number;
  expected_version: number;
  conflict_version: number;
  live_version?: number;
  current_caption: string;
  live_caption?: string;
  stale_since_conflict?: boolean;
  proposed_caption: string;
  proposed_wd14_tags?: string | null;
  proposed_vlm_caption?: string | null;
  proposed_caption_source?: string;
  resolved: boolean;
  resolution?: 'accept_new' | 'keep_manual' | null;
  resolved_at?: string | null;
  thumb_url?: string;
}

export interface CaptionFailedItem {
  item_id: string;
  filename: string;
  seq: number;
  error: string;
}

export interface CaptionRunRecord {
  id: string;
  owner_id: string;
  dataset_id: string;
  job_id: string | null;
  state: 'queued' | 'running' | 'completed' | 'partial_interrupted' | 'cancelled' | 'failed';
  version: number;
  engine: CaptionEngineKey;
  engine_label?: string;
  provider?: string;
  overwrite_mode?: string;
  resume_from_run_id?: string | null;
  prompt_template?: string;
  target_mode?: string;
  borrowed_native?: boolean;
  acked_seq: number;
  final_seq: number | null;
  total_count: number;
  completed_count: number;
  conflict_count: number;
  failed_count: number;
  unacked_count: number;
  four_states: {
    total_count: number;
    completed_count: number;
    resolved_keep_manual_count: number;
    conflict_count: number;
    total_conflict_records: number;
    failed_count: number;
    unacked_count: number;
    unacked_item_ids: string[];
    failed_item_ids: string[];
    conflict_item_ids: string[];
  };
  conflict_items: CaptionConflictItem[];
  failed_items: CaptionFailedItem[];
  tail_log: string[];
  stage?: string | null;
  stage_progress?: number | null;
  stage_detail?: string | null;
  job_state?: string | null;
  job_stage?: string | null;
  job_stage_progress?: number | null;
  job_stage_detail?: string | null;
  job_error_code?: string | null;
  job_error_message?: string | null;
  cancel_requested?: boolean;
  can_resume?: boolean;
  created_at: string;
  updated_at: string;
}

export interface CaptionPreviewParams {
  engine: CaptionEngineKey;
  provider?: string;
  account_id?: string | null;
  lifecycle?: 'save' | 'retain';
  retain_idle_minutes?: number;
  overwrite_mode?: 'uncaptioned_only' | 'overwrite_all';
  item_ids?: string[];
  resume_from_run_id?: string | null;
  retry_failed?: boolean;
  llm_provider_id?: string | null;
}

export interface CaptionSubmitParams extends CaptionPreviewParams {
  target_mode: 'create_new' | 'reuse_instance' | 'hf_space' | 'llm_api';
  target_instance_id?: string | null;
  confirm_lifetime_shortening?: boolean;
  prompt_template?: string;
  custom_user_prompt?: string;
  save_prompt_to_dataset?: boolean;
  prepend_trigger?: boolean;
  wd14_general_threshold?: number;
  wd14_character_threshold?: number;
}

export async function previewDatasetCaption(
  datasetId: string,
  params: CaptionPreviewParams,
): Promise<CaptionPreviewResponse> {
  return apiFetch<CaptionPreviewResponse>(
    `/api/gpu/train/datasets/${encodeURIComponent(datasetId)}/caption/preview`,
    { method: 'POST', body: JSON.stringify(params) },
    30000,
  );
}

export async function submitDatasetCaptionJob(
  datasetId: string,
  params: CaptionSubmitParams,
  idempotencyKey: string,
): Promise<CaptionRunRecord> {
  return apiFetch<CaptionRunRecord>(
    `/api/gpu/train/datasets/${encodeURIComponent(datasetId)}/caption/jobs`,
    {
      method: 'POST',
      headers: { 'Idempotency-Key': idempotencyKey },
      body: JSON.stringify(params),
    },
    30000,
  );
}

export async function listDatasetCaptionRuns(datasetId: string, limit = 10): Promise<CaptionRunRecord[]> {
  const res = await apiFetch<{ runs: CaptionRunRecord[] }>(
    `/api/gpu/train/datasets/${encodeURIComponent(datasetId)}/caption/runs?limit=${limit}`,
  );
  return res.runs || [];
}

export async function getCaptionRun(runId: string): Promise<CaptionRunRecord> {
  return apiFetch<CaptionRunRecord>(`/api/gpu/train/caption/runs/${encodeURIComponent(runId)}`);
}

export async function resolveCaptionConflicts(
  runId: string,
  resolutions: Array<{ item_id: string; decision: 'accept_new' | 'keep_manual'; expected_version?: number }>,
): Promise<CaptionRunRecord & { accepted_count: number; kept_count: number; dataset: TrainDataset }> {
  return apiFetch<CaptionRunRecord & { accepted_count: number; kept_count: number; dataset: TrainDataset }>(
    `/api/gpu/train/caption/runs/${encodeURIComponent(runId)}/resolve-conflicts`,
    { method: 'POST', body: JSON.stringify({ resolutions }) },
    30000,
  );
}

export async function cancelCaptionJob(jobId: string): Promise<CaptionRunRecord> {
  return apiFetch<CaptionRunRecord>(
    `/api/gpu/train/caption/jobs/${encodeURIComponent(jobId)}/cancel`,
    { method: 'POST' },
    20000,
  );
}

// ── Stage 2: Light Training (`lora_train`), Native Fizgig & Artifact Promotion ─

export type TrainRunState =
  | 'queued'
  | 'running'
  | 'stopping'
  | 'completed'
  | 'stopped_early'
  | 'interrupted_resumable'
  | 'failed'
  | 'cancelled';

export type FizgigSessionState =
  | 'starting'
  | 'ready'
  | 'training'
  | 'suspended_for_headless'
  | 'closing'
  | 'closed'
  | 'failed';

export type TrainCheckpointState = 'uploading' | 'ready' | 'promoted' | 'cleaned' | 'upload_aborted';

export interface TrainBaseModelComponent {
  role: string;
  category: string;
  filename: string;
  label: string;
  repo_id?: string;
  repo_path?: string;
  revision?: string;
  download_url?: string;
  approx_gb?: number;
  optional?: boolean;
  default_enabled_headless?: boolean;
  default_enabled_native?: boolean;
  source_mode?: string;
  resolved_source?: 'external_url' | 'drive_library' | string;
  drive_file_id?: string | null;
  model_id?: string | null;
  model_library_id?: string | null;
  in_drive?: boolean;
  drive_ready?: boolean;
  is_override?: boolean;
  default_filename?: string;
  default_label?: string;
  prefs_key?: string;
  note?: string;
}

export interface TrainArchCatalogEntry {
  arch: string;
  cli_family: string;
  label: string;
  stage: 'p2' | 'p3' | string;
  available_headless: boolean;
  available_native: boolean;
  min_vram_gb: number;
  min_gpu: string;
  recommended_gpus: string[];
  description: string;
  components: Record<string, TrainBaseModelComponent>;
}

export interface TrainRecipeItem {
  id: string;
  name: string;
  arch: string;
  cli_family: string;
  concept_type: string;
  stage: 'p2' | 'p3' | string;
  available: boolean;
  summary: string;
  defaults: {
    network_type: 'lora' | 'lokr' | string;
    network_dim: number;
    network_alpha: number;
    learning_rate: number;
    optimizer: string;
    lr_scheduler: string;
    max_train_epochs: number;
    num_repeats: number;
    batch_size: number;
    save_every_n_epochs: number;
    sample_every_n_epochs: number;
    resolution: number;
    precision_mode: 'auto' | 'bf16' | 'int8' | 'nf4' | string;
    enable_dop: boolean;
    block_swap: number | 'auto' | string;
    save_state: boolean;
    keep_tokens: number;
    use_speed_lora_preview?: boolean;
    moss_lownoise_schedule?: string;
  };
  recommended_steps_range: [number, number];
}

export interface TrainCapabilityOption {
  value: string | number | boolean;
  enabled: boolean;
  reason?: string | null;
}

export interface TrainArchCapabilities {
  arch: string;
  cli_family?: string;
  gpu_accelerator: string;
  gpu_vram_gb: number;
  min_vram_gb: number;
  gpu_supported: boolean;
  gpu_unsupported_reason?: string | null;
  resolutions: TrainCapabilityOption[];
  precision_modes: TrainCapabilityOption[];
  effective_auto_precision: string;
  effective_auto_precision_note?: string | null;
  network_types: TrainCapabilityOption[];
  optimizers: TrainCapabilityOption[];
  lr_schedulers: TrainCapabilityOption[];
  dop_supported: boolean;
  force_precache?: boolean;
  supports_speed_lora_preview?: boolean;
  default_use_speed_lora_preview?: boolean;
  default_moss_lownoise_schedule?: string;
  block_swap_min: number;
  block_swap_max: number;
  recommended_resolution?: number;
  warnings?: string[];
}

export interface TrainRecipesResponse {
  recipes: TrainRecipeItem[];
  catalog: Record<string, TrainArchCatalogEntry>;
  base_model_catalog?: Record<string, TrainArchCatalogEntry>;
  capabilities: Record<string, Record<string, TrainArchCapabilities> | TrainArchCapabilities>;
  selected_capabilities?: Record<string, TrainArchCapabilities>;
  gpu_spec: { variant: string; accelerator: string; shape: string };
  fizgig_native_enabled?: boolean;
  pinned_commit?: string;
}

export interface BindBaseModelPresetResult {
  arch: string;
  mode: 'remote_only' | 'import_drive';
  bound_count: number;
  queued_count: number;
  already_ready_count: number;
  items: Array<{
    role: string;
    filename: string;
    model_id: string | null;
    state: string | null;
    task_id: string | null;
  }>;
  components: Record<string, TrainBaseModelComponent>;
}

export interface TrainSlotInstance {
  id: string;
  state: string;
  active_mode?: 'idle' | 'headless' | 'native_webui' | string;
  training_active?: boolean;
  account_id?: string | null;
  account_alias_snapshot?: string | null;
  gpu_reported?: string | null;
  spec?: { variant?: string; accelerator?: string; shape?: string } | null;
  actual_spec?: { variant?: string; accelerator?: string; shape?: string } | null;
  retention_mode?: string;
  retain_idle_minutes?: number | null;
  idle_deadline_at?: number | string | null;
  retained_until?: number | string | null;
  hard_deadline_at?: number | string | null;
  soft_deadline_epoch?: number | null;
  current_job_id?: string | null;
  train_run_id?: string | null;
  fizgig_session_id?: string | null;
  version?: number;
}

export interface TrainingSlotStatus {
  occupied: boolean;
  active_instance: TrainSlotInstance | null;
  active_instance_count: number;
  active_jobs: Array<{
    id: string;
    state: string;
    job_kind?: string;
    instance_id?: string | null;
    allocation_retry_active?: boolean;
  }>;
  hot_reusable_for_fizgig: boolean;
  hot_reusable_for_headless: boolean;
  active_run?: TrainRunRecord | null;
  active_session?: FizgigSessionRecord | null;
  live_cu_spent?: number;
  fizgig_native_enabled?: boolean;
}

export interface TrainEstimate {
  steps_per_epoch: number;
  total_steps: number;
  seconds_per_step: number;
  single_epoch_seconds: number;
  recommended_max_steps_per_epoch: number;
  exceeds_graceful_window: boolean;
  graceful_window_warning?: string | null;
  estimated_train_minutes: number;
  estimated_total_minutes: number;
  hourly_cu_rate: number | null;
  rate_source?: string | null;
  estimated_cu: number | null;
}

export interface TrainRunPreviewResponse {
  dataset: {
    id: string;
    name: string;
    included_count: number;
    captioned_count: number;
    trigger_word: string;
  };
  arch: string;
  recipe_id: string | null;
  requested_spec: { variant: string; accelerator: string; shape: string };
  base_models: Record<string, TrainBaseModelComponent>;
  config: Record<string, unknown>;
  capabilities: TrainArchCapabilities;
  runtime_params: Record<string, unknown>;
  estimate: TrainEstimate;
  slot: TrainingSlotStatus;
  can_hot_reuse: boolean;
  requires_suspend_webui: boolean;
  hot_reuse_reason?: string | null;
}

export interface TrainLossPoint {
  seq?: number;
  step: number;
  loss: number;
}

export interface TrainSampleEntry {
  prompt_index: number;
  prompt?: string | null;
  filename?: string | null;
  drive_file_id?: string | null;
  thumb_relpath?: string | null;
  kind?: 'sample' | 'heatmap' | string;
}

export interface TrainCheckpointRecord {
  id: string;
  owner_id: string;
  run_id: string;
  state: TrainCheckpointState;
  version: number;
  epoch: number | null;
  step: number | null;
  filename: string;
  lora_name?: string | null;
  artifact_origin?: 'headless_train' | 'repair_studio' | 'native_train' | string | null;
  drive_file_id?: string | null;
  size_bytes?: number | null;
  sha256?: string | null;
  promoted_model_id?: string | null;
  promoted_at?: string | null;
  cleaned_at?: string | null;
  samples?: TrainSampleEntry[];
  heatmaps?: TrainSampleEntry[];
  created_at: string;
  updated_at: string;
}

export interface TrainRunTelemetry {
  gpu_name?: string;
  vram_used_bytes?: number;
  vram_total_bytes?: number;
  ram_used_bytes?: number;
  ram_total_bytes?: number;
  ram_free_bytes?: number;
  disk_free_bytes?: number;
  disk_total_bytes?: number;
  disk_used_bytes?: number;
  sampled_at?: number;
}

export interface TrainRunRecord {
  id: string;
  owner_id: string;
  dataset_id: string | null;
  job_id: string | null;
  parent_run_id?: string | null;
  state: TrainRunState;
  version: number;
  name: string;
  run_mode: 'headless' | 'fizgig_native' | string;
  fizgig_session_id?: string | null;
  arch: string;
  recipe_id?: string | null;
  backend?: string;
  backend_commit?: string;
  trigger_word?: string;
  account_id?: string | null;
  drive_account_id?: string | null;
  instance_id?: string | null;
  requested_spec?: { key?: { variant?: string; accelerator?: string; shape?: string } } | { variant?: string; accelerator?: string; shape?: string } | null;
  actual_spec?: { variant?: string; accelerator?: string; shape?: string } | null;
  config?: Record<string, unknown>;
  runtime_params?: Record<string, unknown>;
  base_models?: Record<string, TrainBaseModelComponent>;
  progress?: {
    stage?: string;
    current_epoch?: number;
    total_epochs?: number;
    current_step?: number;
    total_steps?: number;
    loss_ema?: number | null;
    lr?: number | null;
    it_per_sec?: number | null;
  };
  telemetry?: TrainRunTelemetry | null;
  loss_history?: TrainLossPoint[];
  tail_log?: string[];
  stop_control?: {
    requested_mode?: 'save_and_stop' | 'force_abort' | null;
    requested_reason?: string | null;
    requested_at?: number | null;
    grace_deadline_epoch?: number | null;
    ack_at?: number | null;
    command_id?: string | null;
  };
  stop_reason?: string | null;
  error_code?: string | null;
  error_message?: string | null;
  cu_spent?: number;
  cu_baseline_at_start?: number;
  verified_states?: Array<{ epoch: number; drive_folder_id: string; verified_at?: string }>;
  latest_verified_state_epoch?: number | null;
  latest_verified_state_folder_id?: string | null;
  pinned_state_folder_id?: string | null;
  pending_state_cleanup?: string[];
  resume_from_epoch?: number | null;
  resume_from_run_id?: string | null;
  artifacts_cleaned?: boolean;
  artifacts_cleaned_at?: string | null;
  created_at: string;
  updated_at: string;
}

export interface TrainRunDetail extends TrainRunRecord {
  checkpoints: TrainCheckpointRecord[];
  job?: Record<string, unknown> | null;
  instance?: TrainSlotInstance | null;
}

export interface FizgigMountedLoraRef {
  source_kind: 'checkpoint' | 'model_library';
  id: string;
  run_id?: string;
  arch?: string;
  filename?: string;
  size_bytes?: number;
}

export interface FizgigSessionPreviewResponse {
  enabled: boolean;
  connection_mode: string;
  public_url: string;
  public_url_configured: boolean;
  arch_list: string[];
  requested_spec: { variant: string; accelerator: string; shape: string };
  hourly_cu_rate: number | null;
  rate_source?: string | null;
  mounted_datasets: Array<{ id: string; name: string; target_arch: string; included_count: number }>;
  mounted_base_models: Record<string, Record<string, TrainBaseModelComponent>>;
  extra_models?: TrainBaseModelComponent[];
  base_model_warnings?: string[];
  download_priority?: 'external_first' | 'drive_first';
  mounted_loras: FizgigMountedLoraRef[];
  sync_state_enabled: boolean;
  retain_idle_minutes: number;
  max_runtime_minutes: number;
  slot: TrainingSlotStatus;
  can_hot_reuse: boolean;
  hot_reuse_reason?: string | null;
  output_sync_notice: string;
}

export interface FizgigSessionRecord {
  id: string;
  owner_id: string;
  run_id: string;
  job_id: string | null;
  instance_id: string | null;
  lease_id?: string | null;
  state: FizgigSessionState;
  version: number;
  name: string;
  account_id?: string | null;
  drive_account_id?: string | null;
  arch_list: string[];
  mounted_dataset_ids: string[];
  mounted_loras: FizgigMountedLoraRef[];
  requested_spec?: { key?: { variant?: string; accelerator?: string; shape?: string } } | null;
  actual_spec?: { variant?: string; accelerator?: string; shape?: string } | null;
  sync_state_enabled: boolean;
  max_runtime_minutes: number;
  max_cu_budget?: number | null;
  remote_port?: number;
  training_active: boolean;
  last_proxy_activity_at?: string | null;
  pending_sync_files: number;
  synced_checkpoint_count: number;
  public_url?: string;
  close_reason?: string | null;
  instance?: TrainSlotInstance | null;
  created_at: string;
  updated_at: string;
}

export interface FizgigHandoffResponse {
  session_id: string;
  handoff_url: string;
  public_url: string;
  ticket: string;
  expires_in: number;
}

/** Submit one-time POST handoff ticket to Native Fizgig gateway in a new browser tab. */
export function submitFizgigHandoff(
  doc: Document,
  handoff: Pick<FizgigHandoffResponse, 'handoff_url' | 'ticket'>,
): void {
  let policy = doc.querySelector<HTMLMetaElement>('meta[name="referrer"]');
  if (!policy) {
    policy = doc.createElement('meta');
    policy.name = 'referrer';
    doc.head.append(policy);
  }
  policy.content = 'strict-origin-when-cross-origin';
  const form = doc.createElement('form');
  form.method = 'POST';
  form.action = handoff.handoff_url;
  form.target = '_blank';
  const input = doc.createElement('input');
  input.type = 'hidden';
  input.name = 'ticket';
  input.value = handoff.ticket;
  form.append(input);
  doc.body.append(form);
  form.submit();
  form.remove();
}

export function trainSampleThumbUrl(runId: string, ckptId: string, promptIdx: number): string {
  const token = sessionToken();
  const base = `${API_BASE}/api/gpu/train/runs/${encodeURIComponent(runId)}/samples/${encodeURIComponent(ckptId)}/${promptIdx}/thumb`;
  return token ? `${base}?token=${encodeURIComponent(token)}` : base;
}

export async function getTrainingSlot(): Promise<TrainingSlotStatus> {
  return apiFetch<TrainingSlotStatus>('/api/gpu/train/slot');
}

export async function getTrainRecipes(gpu?: string): Promise<TrainRecipesResponse> {
  const qs = gpu ? `?gpu=${encodeURIComponent(gpu)}` : '';
  return apiFetch<TrainRecipesResponse>(`/api/gpu/train/recipes${qs}`);
}

export async function bindTrainBaseModelPreset(
  arch: string,
  body: { mode?: 'remote_only' | 'import_drive'; include_optional?: boolean; roles?: string[] } = {},
): Promise<BindBaseModelPresetResult> {
  return apiFetch<BindBaseModelPresetResult>(
    `/api/gpu/train/presets/${encodeURIComponent(arch)}/bind-models`,
    { method: 'POST', body: JSON.stringify(body) },
    30000,
  );
}

export async function previewTrainRun(body: Record<string, unknown>): Promise<TrainRunPreviewResponse> {
  return apiFetch<TrainRunPreviewResponse>(
    '/api/gpu/train/runs/preview',
    { method: 'POST', body: JSON.stringify(body) },
    30000,
  );
}

export async function submitTrainRun(
  body: Record<string, unknown>,
  idempotencyKey = makeIdempotencyKey('trun'),
): Promise<TrainRunRecord> {
  return apiFetch<TrainRunRecord>(
    '/api/gpu/train/runs',
    {
      method: 'POST',
      headers: { 'Idempotency-Key': idempotencyKey },
      body: JSON.stringify(body),
    },
    60000,
  );
}

export async function listTrainRuns(datasetId?: string, limit = 50): Promise<TrainRunRecord[]> {
  const qs = new URLSearchParams({ limit: String(limit) });
  if (datasetId) qs.set('dataset_id', datasetId);
  const res = await apiFetch<{ runs: TrainRunRecord[] }>(`/api/gpu/train/runs?${qs.toString()}`);
  return res.runs || [];
}

export async function getTrainRunDetail(runId: string): Promise<TrainRunDetail> {
  return apiFetch<TrainRunDetail>(`/api/gpu/train/runs/${encodeURIComponent(runId)}`);
}

export async function stopTrainRun(
  runId: string,
  mode: 'save_and_stop' | 'force_abort' = 'save_and_stop',
): Promise<TrainRunRecord> {
  return apiFetch<TrainRunRecord>(
    `/api/gpu/train/runs/${encodeURIComponent(runId)}/stop`,
    { method: 'POST', body: JSON.stringify({ mode }) },
    20000,
  );
}

export async function resumeTrainRun(
  runId: string,
  body: {
    name?: string;
    account_id?: string | null;
    requested_spec?: Record<string, unknown> | null;
    max_train_epochs?: number;
    max_cu_budget?: number | null;
    post_completion_retention?: { mode: 'save' | 'retain'; idle_minutes: number };
    use_speed_lora_preview?: boolean;
    sample_every_n_epochs?: number;
    sample_prompts?: string[];
    moss_lownoise_schedule?: string;
  },
  idempotencyKey = makeIdempotencyKey('tresume'),
): Promise<TrainRunRecord> {
  return apiFetch<TrainRunRecord>(
    `/api/gpu/train/runs/${encodeURIComponent(runId)}/resume`,
    {
      method: 'POST',
      headers: { 'Idempotency-Key': idempotencyKey },
      body: JSON.stringify(body),
    },
    30000,
  );
}

export async function promoteTrainCheckpoint(
  runId: string,
  ckptId: string,
  body: {
    filename?: string;
    display_name?: string;
    relative_path?: string;
    trigger_words?: string[];
  } = {},
  idempotencyKey = makeIdempotencyKey('tpromote'),
): Promise<{ checkpoint: TrainCheckpointRecord; model: Record<string, unknown>; idempotent: boolean }> {
  return apiFetch<{ checkpoint: TrainCheckpointRecord; model: Record<string, unknown>; idempotent: boolean }>(
    `/api/gpu/train/runs/${encodeURIComponent(runId)}/checkpoints/${encodeURIComponent(ckptId)}/promote`,
    {
      method: 'POST',
      headers: { 'Idempotency-Key': idempotencyKey },
      body: JSON.stringify(body),
    },
    120000,
  );
}

export async function cleanupTrainRunArtifacts(
  runId: string,
  body: { delete_unpromoted_checkpoints: boolean; delete_state: boolean },
): Promise<{
  run_id: string;
  cleaned_checkpoint_ids: string[];
  cleaned_state_folder_ids: string[];
  freed_bytes: number;
  samples_preserved: boolean;
  promoted_models_preserved: boolean;
}> {
  return apiFetch(
    `/api/gpu/train/runs/${encodeURIComponent(runId)}/cleanup-artifacts`,
    { method: 'POST', body: JSON.stringify(body) },
    60000,
  );
}

export async function previewFizgigSession(body: Record<string, unknown>): Promise<FizgigSessionPreviewResponse> {
  return apiFetch<FizgigSessionPreviewResponse>(
    '/api/gpu/train/fizgig/sessions/preview',
    { method: 'POST', body: JSON.stringify(body) },
    30000,
  );
}

export async function startFizgigSession(
  body: Record<string, unknown>,
  idempotencyKey = makeIdempotencyKey('fzsess'),
): Promise<FizgigSessionRecord> {
  return apiFetch<FizgigSessionRecord>(
    '/api/gpu/train/fizgig/sessions',
    {
      method: 'POST',
      headers: { 'Idempotency-Key': idempotencyKey },
      body: JSON.stringify(body),
    },
    60000,
  );
}

export async function getActiveFizgigSession(): Promise<FizgigSessionRecord | null> {
  const res = await apiFetch<{ session: FizgigSessionRecord | null }>('/api/gpu/train/fizgig/sessions/active');
  return res.session || null;
}

export async function getFizgigSession(sessionId: string): Promise<FizgigSessionRecord> {
  return apiFetch<FizgigSessionRecord>(`/api/gpu/train/fizgig/sessions/${encodeURIComponent(sessionId)}`);
}

export async function issueFizgigHandoff(sessionId: string): Promise<FizgigHandoffResponse> {
  return apiFetch<FizgigHandoffResponse>(
    `/api/gpu/train/fizgig/sessions/${encodeURIComponent(sessionId)}/handoff`,
    { method: 'POST', body: JSON.stringify({}) },
    20000,
  );
}

export async function closeFizgigSession(sessionId: string, force = false): Promise<FizgigSessionRecord> {
  return apiFetch<FizgigSessionRecord>(
    `/api/gpu/train/fizgig/sessions/${encodeURIComponent(sessionId)}/close`,
    { method: 'POST', body: JSON.stringify({ force }) },
    30000,
  );
}

// ── Native Fizgig Setup Wizard ───────────────────────────────────────────────

export type FizgigEntryMode = 'domain' | 'port' | 'unconfigured';

export interface FizgigSetupPayload {
  enabled: boolean;
  entry_mode: FizgigEntryMode;
  configured: boolean;
  effective_public_url: string;
  has_db_override: boolean;
  updated_at: string | null;
  site_url: string;
  native_comfy_url: string;
  bind_port: number;
  suggested_port: number;
  pinned_commit: string;
  active_session_locked: boolean;
  listener: {
    active: boolean;
    host: string | null;
    port: number | null;
    error: string | null;
  };
  values: {
    public_url: string;
    listen_port: number | null;
    allow_lan: boolean;
  };
  sources: {
    public_url: string;
    listen_port: string;
  };
  prerequisites: {
    real_gpu_enabled: boolean;
    oauth_configured: boolean;
    total_accounts: number;
    eligible_accounts: number;
    colab_connected_accounts: number;
    ready_accounts: number;
    native_ssh_supported: boolean;
    cli_tunnel_ready_accounts: number;
    native_ssh_eligible_accounts: number;
    native_ssh_account_eligibility: Record<string, { eligible: boolean; reason_code: string | null }>;
    lora_training_enabled: boolean;
    fizgig_native_enabled: boolean;
    drive_storage_configured: boolean;
  };
}

export interface FizgigSetupDiagnoseCheck {
  id: string;
  label: string;
  status: 'pass' | 'warn' | 'fail' | 'skip';
  detail: string;
  hint?: string;
}

export interface FizgigSetupDiagnoseResult {
  ok: boolean;
  has_warnings: boolean;
  checks: FizgigSetupDiagnoseCheck[];
  checked_at: string;
}

export async function getFizgigSetup(): Promise<FizgigSetupPayload> {
  return apiFetch<FizgigSetupPayload>('/api/gpu/train/fizgig/setup');
}

export async function saveFizgigSetup(body: {
  entry_mode: 'domain' | 'port';
  public_url?: string;
  listen_port?: number | null;
  allow_lan?: boolean;
}): Promise<FizgigSetupPayload> {
  return apiFetch<FizgigSetupPayload>(
    '/api/gpu/train/fizgig/setup',
    { method: 'PUT', body: JSON.stringify(body) },
    30000,
  );
}

export async function clearFizgigSetup(): Promise<FizgigSetupPayload> {
  return apiFetch<FizgigSetupPayload>(
    '/api/gpu/train/fizgig/setup',
    { method: 'DELETE' },
    30000,
  );
}

export async function diagnoseFizgigSetup(): Promise<FizgigSetupDiagnoseResult> {
  return apiFetch<FizgigSetupDiagnoseResult>(
    '/api/gpu/train/fizgig/setup/diagnose',
    { method: 'POST', body: JSON.stringify({}) },
    30000,
  );
}
