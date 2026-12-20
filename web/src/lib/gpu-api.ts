import { fallbackImageFilename } from './clipboard-paste';
import type { GpuSpecKey } from './gpu-spec-order';
import type { FixedPromptConfig, PromptComposition } from './fixed-prompts';
import type {
  AccountRuntime,
  ColabCliAuthCompleteResponse,
  ColabCliAuthStartResponse,
  ColabCliImportRequest,
  GoogleAccount,
  GoogleAccountCreateRequest,
  GoogleAccountUpdateRequest,
  GoogleAuthChannel,
  GoogleAuthPurpose,
  GoogleWebOAuthCompleteResponse,
  GoogleWebOAuthStartResponse,
  GpuExecutionPolicyV020,
  GpuInstance,
  GpuInstanceFilters,
  GpuInstancePool,
  GpuJobRequestV020,
  GpuReuseAction,
  InstanceRetentionRequest,
  InstanceTransferHistoryItem,
  InstanceTransferState,
  RetentionMode,
  TransferInstanceRequest,
  TransferInstanceResponse,
  TransferPreviewResponse,
  TransferTargetPreview,
  Workbench,
  WorkbenchAction,
  WorkbenchActionRequest,
  WorkbenchActionResult,
} from './v020-types';

export type { GpuSpecKey } from './gpu-spec-order';
export type {
  AccountRuntime,
  ColabCliAuthCompleteResponse,
  ColabCliAuthStartResponse,
  ColabCliImportRequest,
  GoogleAccount,
  GoogleAccountCreateRequest,
  GoogleAccountUpdateRequest,
  GoogleAuthChannel,
  GoogleAuthPurpose,
  GoogleWebOAuthCompleteResponse,
  GoogleWebOAuthStartResponse,
  GpuInstance,
  GpuInstanceFilters,
  GpuInstancePool,
  GpuReuseAction,
  InstanceRetentionRequest,
  InstanceTransferHistoryItem,
  InstanceTransferState,
  RetentionMode,
  TransferInstanceRequest,
  TransferInstanceResponse,
  TransferPreviewResponse,
  TransferTargetPreview,
  Workbench,
  WorkbenchAction,
  WorkbenchActionRequest,
  WorkbenchActionResult,
} from './v020-types';

export type Provider = 'mock' | 'colab';
export type ParamType = 'string' | 'text' | 'integer' | 'number' | 'boolean' | 'image' | 'video' | 'file' | 'json' | 'object' | 'array' | string;

export interface ApiEnvelope<T> { data?: T; error?: { code?: string; message?: string; detail?: unknown } | string | null; request_id?: string; }
export interface GpuModel { model_id: string; display_name: string; enabled: boolean; reason?: string; [key: string]: unknown; }
export interface GpuOption { value: string | number | boolean; label?: string; }
export interface GpuParameter {
  id?: string;
  key?: string;
  name?: string;
  label?: string;
  type: ParamType;
  widget?: string;
  format?: string;
  json_schema?: Record<string, unknown>;
  json_serialize?: 'compact' | 'pretty' | string;
  json_prune_empty?: boolean;
  options?: Array<GpuOption | string | number | boolean>;
  default?: unknown;
  min?: number;
  max?: number;
  step?: number;
  group?: string;
  advanced?: boolean;
  required?: boolean;
  description?: string;
  [key: string]: unknown;
}
export type RateSource = 'live' | 'dynamic' | 'reference' | 'fallback' | null;
export interface GpuManifest {
  model_id?: string;
  title?: string;
  description?: string;
  parameters?: GpuParameter[] | Record<string, Omit<GpuParameter, 'id'>>;
  rate_source?: RateSource;
  rate_hourly?: number | null;
  static_reference_rate_hourly?: number | null;
  rate_sample_count?: number;
  rate_stale_window?: boolean;
  rate_latest_local_date?: string | null;
  rate_window_days?: number;
  [key: string]: unknown;
}
export interface WorkflowImportWeightSummary {
  total: number;
  huggingface: number;
  civitai: number;
  manual: number;
  drive: number;
  requires_rebind: boolean;
  rebind_models: WorkflowExportRebindModel[];
}
export interface WorkflowExportRebindModel {
  target: string;
  display_name: string;
  filename: string;
  source: 'civitai' | 'manual' | string;
  source_url?: string;
  sha256?: string;
}
export interface WorkflowExportSummary {
  workflow_key: string;
  workflow_version: string;
  model_id: string;
  has_model_metadata: boolean;
  total_weights: number;
  huggingface_weights: number;
  restored_huggingface_weights: number;
  civitai_weights: number;
  manual_rebind_weights: number;
  stripped_drive_ids: number;
  warnings: string[];
  rebind_models: WorkflowExportRebindModel[];
}
export interface WorkflowExportResponse {
  filename: string;
  bundle: Record<string, unknown>;
  summary: WorkflowExportSummary;
}
export interface WorkflowVersionConflictDetail {
  workflow_key: string;
  workflow_version: string;
  existing_state?: string;
  existing_versions: string[];
  suggested_version: string;
  suggested_workflow_key: string;
}
export interface GpuWorkflow {
  id: string;
  workflow_key: string;
  workflow_version: string | number;
  model_id: string;
  state: string;
  active?: boolean;
  manifest?: GpuManifest;
  title?: string;
  description?: string;
  model_auto_registered?: boolean;
  import_weight_summary?: WorkflowImportWeightSummary;
  [key: string]: unknown;
}
export interface GpuPreset {
  id: string;
  name: string;
  workflow_version_id: string;
  workflow_key?: string | null;
  workflow_version?: string | number | null;
  overrides: Record<string, unknown>;
  fixed_prompts?: FixedPromptConfig | null;
  starred?: boolean;
  cover_asset_id?: string | null;
  created_at?: string;
  updated_at?: string;
  [key: string]: unknown;
}
export interface FixedPromptsResponse extends FixedPromptConfig {
  project_id: string;
  workflow_id: string;
}
export type GpuExecutionPolicy = GpuExecutionPolicyV020;
export interface GpuJobRequest extends GpuJobRequestV020 { }
export interface GpuErrorDetails {
  error_code?: string | null;
  category?: string | null;
  phase?: string | null;
  http_status?: number | null;
  timeout_kind?: string | null;
  elapsed_seconds?: number | null;
  outcome?: string | null;
  reconciling?: boolean | null;
  reconciliation_result?: string | null;
  retry_attempt?: number | null;
}
export interface AllocationRetryHistoryItem {
  attempt: number;
  account_id?: string | null;
  account_alias?: string | null;
  spec?: GpuSpecKey | null;
  error_code?: string | null;
  error_message?: string | null;
  kind?: string | null;
  at?: number | null;
}
export interface AllocationRetryState {
  enabled?: boolean;
  active?: boolean;
  phase?: 'waiting' | 'allocating' | 'reconciling' | 'succeeded' | 'exhausted' | 'aborted' | 'cancelled' | string;
  attempt?: number;
  retries_used?: number;
  max_retries?: number;
  cu_unverified_retries?: number;
  cu_unverified_max_retries?: number;
  interval_seconds?: number;
  next_retry_at?: number | null;
  candidate_specs?: GpuSpecKey[];
  current_spec?: GpuSpecKey | null;
  current_account_id?: string | null;
  current_account_alias?: string | null;
  next_spec?: GpuSpecKey | null;
  next_account_id?: string | null;
  next_account_alias?: string | null;
  excluded_accounts?: Record<string, { alias?: string; code?: string; reason?: string }>;
  last_error_code?: string | null;
  last_error_message?: string | null;
  last_failed_spec?: GpuSpecKey | null;
  last_failed_account_id?: string | null;
  last_failed_account_alias?: string | null;
  stop_reason?: string | null;
  updated_at?: number | null;
  history?: AllocationRetryHistoryItem[];
}
export type ReverseStyle = 'english_detailed' | 'english_concise' | 'danbooru_tags' | 'chinese_detailed' | 'workflow_json';
export interface ReverseBinding {
  workflow_id: string;
  workflow_key?: string;
  workflow_version: string | number;
}
export interface ReverseTagItem {
  raw_tag?: string;
  tag: string;
  category?: 'general' | 'character' | 'rating';
  score: number;
}
export interface ReverseRatingItem {
  raw_tag?: string;
  tag: string;
  score: number;
}
export type ReverseProvider = Provider | 'hf_space' | 'llm_api';
export interface HfReverseSettings {
  default_space_url: string;
  space_url: string;
  effective_space_url: string;
  is_custom_space: boolean;
  hf_token_configured: boolean;
  hf_token_hint?: string | null;
  last_checked?: string | null;
}
export interface HfReverseSettingsSaveRequest {
  space_url?: string;
  hf_token?: string;
  clear_token?: boolean;
  reset_defaults?: boolean;
}
export interface HfReverseTestResult {
  space_url: string;
  runtime_url: string;
  api_prefix: string;
  has_predict: boolean;
  checked_at: string;
}
export interface ReverseRequestInfo {
  model_key: string;
  model_label: string;
  tag_model_key?: string | null;
  tag_model_label?: string | null;
  output_style: ReverseStyle;
  workflow_binding?: ReverseBinding | null;
  extra_instruction?: string;
  wd14_general_threshold?: number;
  wd14_character_threshold?: number;
  wd14_general_mcut?: boolean;
  wd14_character_mcut?: boolean;
  wd14_keep_rating?: boolean;
  wd14_replace_underscores?: boolean;
  source_summary?: {
    source_kind: 'upload' | 'url' | 'asset';
    source_host?: string;
    orig_width: number;
    orig_height: number;
    retained?: boolean;
    has_thumbnail?: boolean;
  };
  target_mode: 'create_new' | 'reuse_instance' | 'hf_space' | 'llm_api';
  effective_spec: GpuSpecKey;
  borrowed_native: boolean;
  hf_space_url?: string | null;
  hf_space_custom?: boolean;
  llm_provider_id?: string | null;
  llm_provider_version?: number | null;
  llm_provider_name?: string | null;
  llm_canonical_target?: string | null;
  llm_model?: string | null;
  llm_preset_id?: string | null;
  llm_preset_name?: string | null;
}
export interface ReverseResult {
  prompt_text: string;
  caption_text?: string | null;
  tags_text?: string | null;
  tag_model_key?: string | null;
  tag_model_label?: string | null;
  tag_engine?: string | null;
  engine?: string;
  model_key?: string;
  output_style?: ReverseStyle;
  format: 'text' | 'tags' | 'json' | 'dual';
  json_valid?: boolean | null;
  parsed_json?: unknown;
  tags?: ReverseTagItem[] | null;
  ratings?: ReverseRatingItem[] | null;
  candidate_floor?: number | null;
  general_candidate_floor?: number | null;
  character_candidate_floor?: number | null;
  effective_general_threshold?: number | null;
  effective_character_threshold?: number | null;
  general_mcut_applied?: boolean;
  character_mcut_applied?: boolean;
  candidates_truncated?: boolean;
  empty_at_threshold?: boolean;
  inference_seconds?: number;
  thinking?: string | null;
  usage?: { prompt_tokens?: number; completion_tokens?: number; total_tokens?: number } | null;
  llm_provider_name?: string | null;
  llm_model?: string | null;
  llm_preset_id?: string | null;
  llm_preset_name?: string | null;
  truncated?: boolean;
}
export function reverseJobThumbnailUrl(jobId: string): string {
  return `/api/gpu/reverse/jobs/${encodeURIComponent(jobId)}/thumbnail`;
}
export interface ReverseModel {
  model_key: string;
  label: string;
  family: 'wd14' | 'joycaption' | 'qwen_vl' | 'llm_api';
  engine?: string;
  min_compute?: string;
  min_vram_gb?: number;
  output_styles: ReverseStyle[];
}
export interface ReverseCatalog {
  models: ReverseModel[];
  specs: {
    key: GpuSpecKey;
    name?: string;
    hourly_rate?: number | null;
    rate_source?: RateSource;
    rate_sample_count?: number;
    rate_stale_window?: boolean;
    rate_latest_local_date?: string | null;
    eligible_models: string[];
  }[];
  spec_error?: string | null;
  hf_space?: HfReverseSettings;
  llm_vision_providers?: {
    id: string;
    name: string;
    version: number;
    canonical_target: string;
    model: string;
    supports_vision: boolean;
    state: string;
  }[];
  llm_defaults?: {
    default_vision_provider_id?: string | null;
    default_reverse_preset_id?: string | null;
    image_max_edge?: number;
  };
  llm_reverse_max_edge?: number;
}
export interface ReverseStage {
  staged_image_id: string;
  orig_width: number;
  orig_height: number;
  expires_at: number;
  thumbnail: string;
  embedded_prompt: { detected: boolean; prompt_text?: string; format?: string };
}
export interface ReverseSelection {
  model_key: string;
  tag_model_key?: string | null;
  provider: ReverseProvider;
  compute_spec: GpuSpecKey | null;
  account_id: string | null;
  account_selection_strategy?: 'smart' | 'round_robin' | 'max_balance' | 'idle_first' | null;
  lifecycle: 'save' | 'smart' | 'retain';
  retain_idle_minutes: number;
  max_runtime_minutes: number;
  llm_provider_id?: string | null;
  llm_preset_id?: string | null;
  expected_provider_version?: number | null;
  expected_target?: string | null;
  expected_model?: string | null;
}
export interface ReverseTarget {
  target_mode: ReverseRequestInfo['target_mode'];
  target_instance_id?: string;
  instance_pool: 'creation' | 'native' | 'hf_space' | 'llm_api';
  instance_label?: string;
  effective_spec?: GpuSpecKey;
  hourly_rate?: number | null;
  rate_source?: RateSource;
  rate_sample_count?: number;
  rate_stale_window?: boolean;
  rate_latest_local_date?: string | null;
  idle_deadline_at?: number | null;
  spec_relation?: 'match' | 'upgrade' | 'downgrade';
  cached_model_hit?: boolean;
  space_url?: string;
  is_custom_space?: boolean;
  hf_token_configured?: boolean;
  llm_provider_id?: string | null;
  llm_provider_version?: number | null;
  llm_provider_name?: string | null;
  llm_canonical_target?: string | null;
  llm_model?: string | null;
  effective_max_edge?: number;
  selectable: boolean;
  reason?: string;
  warning?: string;
  will_shorten_lifetime?: boolean;
  shortening_reasons?: string[];
}
export interface ReversePreview { create_new: ReverseTarget; reusable_instances: ReverseTarget[]; }
export interface ReverseSubmission extends ReverseSelection {
  staged_image_id: string;
  output_style: ReverseStyle;
  target_mode: ReverseTarget['target_mode'];
  target_instance_id: string | null;
  expected_space_url?: string;
  confirm_lifetime_shortening: boolean;
  workflow_id?: string;
  workflow_version?: string | number;
  extra_instruction: string;
  wd14_general_threshold: number;
  wd14_character_threshold: number;
  wd14_general_mcut?: boolean;
  wd14_character_mcut?: boolean;
  wd14_keep_rating: boolean;
  wd14_replace_underscores: boolean;
}
export const REVERSE_STYLE_LABELS: Record<ReverseStyle, string> = {
  english_detailed: '详细英文', english_concise: '简洁英文', danbooru_tags: 'Danbooru 标签',
  chinese_detailed: '详细中文', workflow_json: '工作流 JSON',
};
export function formatReverseModelLabel(request?: ReverseRequestInfo | GpuJobSummaryReverseRequest | null): string {
  if (!request) return '图片反推';
  const modelLabel = request.model_label || '图片反推';
  if (
    'tag_model_key' in request
    && request.tag_model_key
    && request.tag_model_key !== request.model_key
    && request.tag_model_label
  ) {
    return `${modelLabel} + ${request.tag_model_label}`;
  }
  if (!('tag_model_key' in request) && request.tag_model_label && request.tag_model_label !== modelLabel) {
    return `${modelLabel} + ${request.tag_model_label}`;
  }
  return modelLabel;
}
export function formatReverseStyleLabel(request?: ReverseRequestInfo | GpuJobSummaryReverseRequest | null): string {
  if (!request || !request.output_style) return '';
  const base = REVERSE_STYLE_LABELS[request.output_style] || request.output_style;
  const hasTagModel = ('tag_model_key' in request && Boolean(request.tag_model_key)) || Boolean(request.tag_model_label);
  return hasTagModel ? `${base} + Danbooru 标签` : base;
}

export interface GpuJobSummaryReverseRequest {
  model_key?: string;
  model_label?: string;
  tag_model_label?: string | null;
  output_style?: ReverseStyle;
  target_mode?: ReverseRequestInfo['target_mode'];
  effective_spec?: GpuSpecKey;
  borrowed_native?: boolean;
  hf_space_custom?: boolean;
  source_summary?: {
    has_thumbnail?: boolean;
  };
}

export interface GpuJobSummaryCaptionRequest {
  dataset_name?: string;
  engine?: string;
  engine_label?: string;
  effective_spec?: { variant?: string; accelerator?: string; shape?: string };
  borrowed_native?: boolean;
}

export interface GpuJobSummaryCaptionSummary {
  total_count?: number;
  acked_seq?: number;
}

export interface GpuJobSummaryTrainSummary {
  train_run_id?: string | null;
  fizgig_session_id?: string | null;
  run_name?: string | null;
  arch?: string | null;
  arch_list?: string[] | null;
  dataset_id?: string | null;
  resume_from_epoch?: number | null;
}

/** Allowlisted lightweight job summary returned by /api/gpu/overview and /api/gpu/history/jobs. */
export interface GpuJobSummary {
  id: string;
  job_id?: string;
  project_id?: string | null;
  account_id?: string | null;
  instance_id?: string | null;
  state?: string;
  created_at?: string;
  updated_at?: string;
  workflow_key?: string;
  workflow_version?: string | number;
  model_id?: string;
  job_kind?: string;
  provider?: ReverseProvider;
  mock?: boolean;
  system?: boolean;
  workflow_smoke?: boolean;
  progress?: number;
  stage?: string | null;
  stage_progress?: number | null;
  stage_detail?: string | null;
  batch_id?: string;
  queue_order?: number | null;
  prep?: boolean;
  lora_train?: boolean;
  fizgig_native?: boolean;
  train_run_id?: string | null;
  fizgig_session_id?: string | null;
  cancel_requested?: boolean;
  started_at?: string | null;
  completed_at?: string | null;
  execution_seconds?: number | null;
  error_code?: string | null;
  error_message?: string;
  account_alias_snapshot?: string | null;
  instance_label?: string | null;
  instance_state?: string | null;
  instance_deleted_reason?: string | null;
  instance_pool?: string | null;
  gpu_reported?: string | null;
  retained_until?: string | null;
  output_asset_ids?: string[];
  runtime_spec_requested?: { accelerator?: string; variant?: string; shape?: string } | null;
  allocation_retry?: AllocationRetryState | null;
  train_summary?: GpuJobSummaryTrainSummary | null;
  reverse_request?: GpuJobSummaryReverseRequest | null;
  caption_request?: GpuJobSummaryCaptionRequest | null;
  caption_summary?: GpuJobSummaryCaptionSummary | null;
}

/** Allowlisted lightweight instance summary returned by /api/gpu/overview and /api/gpu/history/instances. */
export interface GpuInstanceSummary {
  id?: string;
  instance_id?: string;
  project_id?: string | null;
  state?: string;
  version?: number;
  account_id?: string | null;
  account_alias_snapshot?: string | null;
  provider?: Provider | string;
  instance_pool?: GpuInstancePool;
  instance_label?: string | null;
  runtime_spec_requested?: { accelerator?: string; variant?: string; shape?: string; [key: string]: unknown } | null;
  runtime_spec_reported?: string | Record<string, unknown> | null;
  gpu_reported?: string | null;
  current_job_id?: string | null;
  lease_id?: string | null;
  hard_deadline_at?: string | number | null;
  idle_deadline_at?: string | number | null;
  retention_mode?: RetentionMode | string | null;
  retain_idle_minutes?: number | null;
  manual_stop_requested?: boolean;
  runtime_origin?: string | null;
  adopted_at?: string | null;
  adopted_endpoint_hint?: string | null;
  created_at?: string;
  updated_at?: string;
  last_seen_at?: string | null;
  runtime_deleted?: boolean;
  allocation_requested_at?: string | number | null;
  deletion_confirmed_at?: string | number | null;
  remote_delete_source?: string | null;
  recovery_group_id?: string | null;
  recovery_generation?: number | null;
  parent_instance_id?: string | null;
  replaced_by_instance_id?: string | null;
  recovery_plan_id?: string | null;
  recovery_source?: string | null;
  venv_isolated?: boolean;
  vm_allocated_at?: number | null;
  domain_generation?: number;
  transfer_state?: InstanceTransferState | null;
  native_bootstrap_failed?: boolean;
  native_bootstrap_error?: string | null;
  quarantine_reason?: string | null;
  model_transfer?: boolean;
  current_model_task_id?: string | null;
  current_model_filename?: string | null;
  auth_lost_at?: string | number | null;
  remote_delete_unconfirmed?: boolean;
  auth_loss_acknowledged_at?: string | number | null;
  active_mode?: 'idle' | 'headless' | 'native_webui' | string | null;
  training_active?: boolean;
  actual_spec?: { variant?: string; accelerator?: string; shape?: string } | null;
  soft_deadline_epoch?: number | null;
  fizgig_session_id?: string | null;
  train_run_id?: string | null;
  history_cleared_at?: string | null;
}

export interface GpuOverview {
  active_jobs_total: number;
  active_jobs_count: number;
  has_active_jobs: boolean;
  active_instances_count: number;
  has_active_instances: boolean;
  native_ready: boolean;
  recent_jobs: GpuJobSummary[];
  recent_instances: GpuInstanceSummary[];
  recent_limit: number;
  updated_at: string | null;
}

export interface CursorPage<T> {
  items: T[];
  next_cursor: string | null;
}

export interface HistoryJobsParams {
  limit?: number;
  cursor?: string | null;
  state?: string | null;
  active_only?: boolean;
  system?: 'all' | 'exclude' | 'only';
  include_cleared?: boolean;
}

export interface HistoryInstancesParams {
  limit?: number;
  cursor?: string | null;
  state?: string | null;
  active_only?: boolean;
  include_cleared?: boolean;
}

export interface GpuJob {
  id: string;
  job_id?: string;
  job_kind?: string;
  reverse_request?: ReverseRequestInfo;
  reverse_result?: ReverseResult;
  caption_run_id?: string;
  caption_request?: {
    dataset_id?: string;
    dataset_name?: string;
    engine?: string;
    engine_label?: string;
    borrowed_native?: boolean;
    total_count?: number;
    effective_spec?: { variant?: string; accelerator?: string; shape?: string };
  };
  caption_summary?: {
    dataset_id?: string;
    dataset_name?: string;
    engine?: string;
    engine_label?: string;
    total_count?: number;
    acked_seq?: number;
    completed_count?: number;
    conflict_count?: number;
    failed_count?: number;
  };
  train_run_id?: string | null;
  fizgig_session_id?: string | null;
  lora_train?: boolean;
  fizgig_native?: boolean;
  max_cu_budget?: number | null;
  reused_instance_id?: string | null;
  train_summary?: {
    train_run_id?: string | null;
    fizgig_session_id?: string | null;
    run_name?: string | null;
    arch?: string | null;
    arch_list?: string[] | null;
    dataset_id?: string | null;
    resume_from_epoch?: number | null;
  };
  cu_accounting_mode?: 'session_proportional' | 'native_session_reference' | 'external_free';
  borrowed_native_session_id?: string;
  estimated_reference_cu?: number | null;
  batch_id?: string;
  project_id?: string | null;
  model_id?: string;
  workflow_key?: string;
  workflow_version?: string | number;
  state?: string;
  provider?: ReverseProvider;
  params?: Record<string, unknown>;
  resolved_params?: Record<string, unknown>;
  prompt_composition?: PromptComposition | null;
  asset_ids?: string[];
  output_asset_ids?: string[];
  error?: string;
  error_code?: string | null;
  error_message?: string;
  error_details?: GpuErrorDetails | null;
  allocation_retry?: AllocationRetryState | null;
  auto_select_account?: boolean;
  retry_not_before_epoch?: number | null;
  message?: string;
  progress?: number;
  idempotency_key?: string;
  estimated_units?: number | null;
  actual_units?: number | null;
  actual_cu?: number | null;
  unit_rate?: number | null;
  account_id?: string | null;
  account_alias_snapshot?: string | null;
  instance_id?: string | null;
  instance_label?: string | null;
  instance_state?: string | null;
  instance_deleted_reason?: string | null;
  gpu_reported?: string | null;
  runtime_spec_requested?: { accelerator?: string; variant?: string; shape?: string } | null;
  retained_until?: string | null;
  runtime_deleted?: boolean | null;
  stage?: string | null;
  stage_progress?: number | null;
  stage_detail?: string | null;
  execution_seconds?: number | null;
  timings?: Record<string, number>;
  timing_details?: Record<string, { seconds?: number | null; source?: string; status?: string }>;
  system?: boolean;
  created_at?: string;
  updated_at?: string;
  events?: GpuEvent[];
  [key: string]: unknown;
}
export interface GpuEvent { id?: string; state?: string; event_type?: string; message?: string; progress?: number; created_at?: string; payload?: Record<string, unknown>; [key: string]: unknown; }
export type ImgBedUploadMode = 'original' | 'stripped';

export interface ImgBedAssetInfo {
  remote_id: string;
  url: string;
  url_prefix?: string;
  folder: string;
  root_folder?: string;
  sub_folder?: string;
  upload_mode: ImgBedUploadMode;
  uploaded_at?: string | null;
  base_url?: string;
}

export interface GalleryAsset {
  id: string;
  project_id: string;
  mime: string;
  filename?: string;
  thumbnail_url?: string;
  download_url?: string;
  favorite?: boolean;
  gpu_job_id?: string;
  source_job_id?: string;
  batch_id?: string;
  workflow_key?: string;
  workflow_version?: string | number;
  model_id?: string;
  resolved_seed?: number | null;
  prompt?: string;
  main_prompt?: string;
  negative_prompt?: string;
  gpu_reported?: string;
  created_at?: string;
  mock?: boolean;
  imgbed?: ImgBedAssetInfo | null;
  local_offloaded?: boolean;
  local_offloaded_at?: string | null;
  metadata?: Record<string, unknown>;
  [key: string]: unknown;
}
export type CredentialAuthState = 'healthy' | 'reauth_required' | 'client_misconfigured' | 'not_connected';

export interface CcuSnapshot {
  colab_auth_state?: CredentialAuthState;
  colab_auth_subreason?: string | null;
  balance_stale?: boolean;
  alias?: string | null;
  balance?: number | null;
  rate_hourly?: number | null;
  assignments?: number | null;
  sampled_at?: number | null;
  error?: string | null;
}
export interface CuAccountOverview extends CcuSnapshot {
  account_id: string;
  today_actual_cu: number;
  below_floor: boolean;
  colab_connected?: boolean;
}
export interface CuAccount extends CuAccountOverview {
  history_actual_cu: number;
}
export interface CuGuard {
  daily_limit_cu: number | null;
  min_balance_cu: number | null;
  status: 'ok' | 'soft_daily_limit' | 'hard_balance_floor';
  soft_tripped: boolean;
  hard_tripped_accounts: { account_id: string; alias: string | null; balance: number }[];
  message: string | null;
  daily_message: string | null;
}
export type CuSessionKind = 'single_job' | 'smart_reuse' | 'multi_domain' | 'native_comfy' | 'prep' | 'model_transfer' | 'smoke';
export interface CuSession {
  instance_id: string;
  account_id: string;
  session_kind: CuSessionKind;
  state: 'open' | 'reconciling' | 'closed';
  gpu_label: string;
  started_at: number;
  ended_at?: number | null;
  elapsed_minutes: number;
  actual_cu: number;
  estimated_cu: number | null;
  idle_cu: number;
  draining: boolean;
  domain_transfers?: Array<{ at: number; from_pool: string; to_pool: string }>;
  jobs: { job_id: string; workflow_key?: string | null; state: string; execution_seconds: number; actual_cu: number }[];
}
export interface CuDailyEntry {
  date: string;
  actual_cu: number;
  legacy_actual_cu?: number;
  sessions: number;
  images?: number;
}
export interface CuSessionsPage {
  sessions: CuSession[];
  total: number;
  total_actual_cu: number;
  limit: number;
  offset: number;
}
export interface CuDailyPage {
  days: CuDailyEntry[];
  total: number;
  total_actual_cu: number;
  total_sessions: number;
  total_images?: number;
  limit: number;
  offset: number;
}
export type CuBreakdownGroupBy = 'account' | 'gpu';
export interface CuBreakdownSeries {
  key: string;
  label: string;
  actual_cu: number;
  sessions: number;
  duration_minutes: number;
  share: number;
  values: number[];
  drillable: boolean;
  archived: boolean;
}
export interface CuBreakdownResponse {
  group_by: CuBreakdownGroupBy;
  granularity: 'hour' | 'day';
  range_start: string;
  range_end: string;
  clipped: boolean;
  buckets: string[];
  series: CuBreakdownSeries[];
  total_actual_cu: number;
  total_sessions: number;
  total_duration_minutes: number;
  ledger_total_cu: number;
  unattributed_cu: number;
}
export interface CcuBalance {
  usable_balance?: number | null;
  stale_balance?: number | null;
  total_balance: number | null;
  snapshots: Record<string, CcuSnapshot>;
  anomalies?: CcuAnomaly[];
  guard: CuGuard;
}
export interface UntrackedRuntimeDetail {
  endpoint: string;
  spec_label?: string | null;
  variant?: string | null;
  accelerator?: string | null;
  shape?: string | null;
  origin?: 'historical_orphan' | 'external' | string;
  matched_lease_id?: string | null;
  matched_instance_id?: string | null;
}
export interface CcuAnomaly {
  account_id: string;
  alias?: string | null;
  assignments?: number | null;
  managed_count?: number | null;
  untracked_count?: number | null;
  unlisted_count?: number | null;
  historical_orphan_count?: number | null;
  external_count?: number | null;
  kind?: 'historical_orphan' | 'idle_untracked' | 'external_parallel' | string | null;
  inventory_checked?: boolean;
  untracked_runtimes?: UntrackedRuntimeDetail[];
  balance?: number | null;
  rate?: number | null;
  first_seen?: number | null;
  last_seen?: number | null;
  resolved_at?: number | null;
}
export interface RecentNativeWorkflow {
  workflow_key?: string | null;
  workflow_title?: string | null;
  origin?: 'create' | 'canvas' | 'external' | string | null;
  api_key_name?: string | null;
  recorded_at?: number | null;
}
export interface GpuUsageOverview {
  local_date?: string;
  timezone?: string;
  today_actual_cu?: number;
  active_runtimes?: number;
  daily_limit?: number | null;
  recent_native_workflow?: RecentNativeWorkflow | null;
  guard?: CuGuard;
  accounts?: CuAccountOverview[];
  ccu?: {
    usable_balance?: number | null;
    stale_balance?: number | null;
    total_balance?: number | null;
    sampled_at?: number | null;
    snapshots?: Record<string, CcuSnapshot>;
    anomalies?: CcuAnomaly[];
  };
}
export interface GpuUsage extends GpuUsageOverview {
  history_actual_cu?: number;
  accounts?: CuAccount[];
  daily_history?: CuDailyEntry[];
  active_sessions?: CuSession[];
  recent_sessions?: CuSession[];
  recent_sessions_count?: number;
  recent_sessions_actual_cu?: number;
}
export interface GpuSettings { provider_default?: Provider; real_enabled?: boolean; google?: { colab?: { connected?: boolean; configured?: boolean; scopes?: string[] }; drive?: { connected?: boolean; configured?: boolean; scopes?: string[] } }; budget?: Record<string, unknown>; storage?: string; [key: string]: unknown; }
export interface ComputeSpec {
  id?: string;
  name?: string;
  provider?: Provider;
  gpu?: string;
  vram_gb?: number;
  available?: boolean;
  eligible?: boolean;
  key?: Record<string, unknown> | string;
  reason?: string;
  reference_rate_hourly?: number | null;
  rate_source?: RateSource;
  static_reference_rate_hourly?: number | null;
  rate_sample_count?: number;
  rate_stale_window?: boolean;
  rate_latest_local_date?: string | null;
  rate_window_days?: number;
  [key: string]: unknown;
}
export interface DynamicRateSample {
  instance_id?: string | null;
  account_id?: string | null;
  account_alias?: string | null;
  session_kind?: CuSessionKind | string;
  local_date?: string | null;
  started_at?: number | null;
  ended_at?: number | null;
  duration_minutes: number;
  actual_cu: number;
  rate_hourly: number;
  in_window: boolean;
}
export interface DynamicRateSpecItem {
  spec_id: string;
  spec_key: GpuSpecKey;
  label: string;
  effective_rate_hourly?: number | null;
  rate_source?: RateSource;
  dynamic_rate_hourly?: number | null;
  static_reference_rate_hourly?: number | null;
  delta_ratio?: number | null;
  sample_count: number;
  window_mode?: 'recent_30d' | 'historical_fallback' | null;
  stale_window: boolean;
  short_duration_fallback?: boolean;
  latest_ended_at?: number | null;
  latest_local_date?: string | null;
  reset_at?: number | null;
  samples: DynamicRateSample[];
}
export interface DynamicRatesOverview {
  window_days: number;
  max_samples: number;
  min_duration_minutes: number;
  preferred_min_duration_minutes?: number;
  computed_at: number;
  has_active_reset: boolean;
  specs: DynamicRateSpecItem[];
}
export interface WorkflowBundle { manifest: GpuManifest; api_graph: Record<string, unknown>; object_info: Record<string, unknown>; editable_graph?: Record<string, unknown>; }

const TOKEN_KEY = 'colab-gpu-studio-token';
const API_BASE = (import.meta.env?.VITE_API_BASE_URL as string | undefined) ?? '';

export class ApiError extends Error {
  constructor(message: string, public status = 0, public code = 'API_ERROR', public requestId?: string, public detail?: unknown) { super(message); this.name = 'ApiError'; }
}
function isRecord(value: unknown): value is Record<string, unknown> { return Boolean(value && typeof value === 'object' && !Array.isArray(value)); }
export function sessionToken(): string { try { return sessionStorage.getItem(TOKEN_KEY) || ''; } catch { return ''; } }
export function isLoggedIn(): boolean { return Boolean(sessionToken()); }
export function logout(): void {
  resetLegacyOverviewFallback();
  try { sessionStorage.removeItem(TOKEN_KEY); } catch { /* storage can be unavailable in private mode */ }
  if (typeof window !== 'undefined') window.dispatchEvent(new Event('gpu-auth-expired'));
}

export async function logoutSession(timeoutMs = 8000): Promise<void> {
  const headers = new Headers();
  const token = sessionToken();
  if (token) headers.set('Authorization', `Bearer ${token}`);
  const controller = new AbortController();
  const timeout = window.setTimeout(() => controller.abort(), timeoutMs);
  try {
    const response = await fetch(`${API_BASE}/api/auth/logout`, {
      method: 'POST',
      headers,
      credentials: 'include',
      signal: controller.signal,
    });
    const body: unknown = await response.json().catch((cause) => {
      if (controller.signal.aborted) throw cause;
      return undefined;
    });
    if (!response.ok) {
      const detail = isRecord(body) && isRecord(body.error) ? body.error.message : undefined;
      const message = typeof detail === 'string' && detail.trim()
        ? `${detail.trim()}（退出未确认，请重试）`
        : `退出登录失败（HTTP ${response.status}），服务端登录状态可能仍有效，请重试`;
      throw new ApiError(message, response.status, 'LOGOUT_FAILED');
    }
    if (response.redirected || !isRecord(body) || body.logged_out !== true) {
      throw new ApiError('服务端未确认退出登录，请重试', response.status, 'LOGOUT_UNCONFIRMED');
    }
  } catch (cause) {
    if (controller.signal.aborted) {
      throw new ApiError('退出登录超时，服务端登录状态可能仍有效，请重试', 0, 'LOGOUT_TIMEOUT');
    }
    if (cause instanceof ApiError) throw cause;
    throw new ApiError('无法连接服务，服务端登录状态可能仍有效，请重试退出', 0, 'LOGOUT_NETWORK_ERROR');
  } finally {
    window.clearTimeout(timeout);
  }
  logout();
}

/** GPU APIs use {data,error,request_id}; direct responses remain readable during backend rollout. */
export function unwrapGpuResponse<T>(value: ApiEnvelope<T> | T): T {
  if (!isRecord(value) || (!Object.prototype.hasOwnProperty.call(value, 'data') && !Object.prototype.hasOwnProperty.call(value, 'error'))) return value as T;
  const envelope = value as ApiEnvelope<T>;
  if (envelope.error) {
    const error = typeof envelope.error === 'string' ? { message: envelope.error } : envelope.error;
    throw new ApiError(error.message || 'GPU 服务请求失败', 200, error.code || 'GPU_API_ERROR', envelope.request_id, error.detail);
  }
  return envelope.data as T;
}

export async function apiFetch<T>(path: string, init: RequestInit = {}, timeoutMs = 15000): Promise<T> {
  const headers = new Headers(init.headers);
  if (init.body && !(init.body instanceof FormData)) headers.set('Content-Type', 'application/json');
  const token = sessionToken();
  if (token) headers.set('Authorization', `Bearer ${token}`);
  const controller = new AbortController();
  const timeout = window.setTimeout(() => controller.abort(), timeoutMs);
  const abortParent = () => controller.abort();
  init.signal?.addEventListener('abort', abortParent, { once: true });
  let response: Response;
  try {
    response = await fetch(`${API_BASE}${path}`, { ...init, headers, credentials: 'include', signal: controller.signal });
  } catch (cause) {
    if (controller.signal.aborted) throw new ApiError(init.signal?.aborted ? '请求已取消' : '请求超时或网络中断，请刷新后再试', 0, 'NETWORK_TIMEOUT');
    throw cause;
  } finally {
    window.clearTimeout(timeout);
    init.signal?.removeEventListener('abort', abortParent);
  }
  const text = await response.text();
  let body: unknown = undefined;
  try { body = text ? JSON.parse(text) : undefined; } catch { body = text; }
  if (!response.ok) {
    const data = isRecord(body) ? body : {};
    const error = isRecord(data.error) ? data.error : data;
    if (response.status === 401) logout();
    throw new ApiError(String(error.message || `请求失败（${response.status}）`), response.status, String(error.code || 'HTTP_ERROR'), typeof data.request_id === 'string' ? data.request_id : undefined, error.detail);
  }
  return unwrapGpuResponse<T>(body as ApiEnvelope<T> | T);
}
const post = (body: unknown): RequestInit => ({ method: 'POST', body: JSON.stringify(body) });
const write = (method: 'POST' | 'PATCH', body: unknown, idempotencyKey: string): RequestInit => ({
  method,
  headers: { 'Idempotency-Key': idempotencyKey },
  body: JSON.stringify(body),
});
export function apiMessage(error: unknown): string { return error instanceof Error ? error.message : '网络连接失败，请稍后重试'; }

export interface AuthConfig {
  oidc_enabled: boolean;
  provider_name: string;
  auto_redirect: boolean;
  password_enabled: boolean;
  login_url: string | null;
}

const DEFAULT_AUTH_CONFIG: AuthConfig = {
  oidc_enabled: false,
  provider_name: 'Authentik',
  auto_redirect: false,
  password_enabled: true,
  login_url: null,
};

export async function getAuthConfig(timeoutMs = 8000): Promise<AuthConfig> {
  const controller = new AbortController();
  const timeout = window.setTimeout(() => controller.abort(), timeoutMs);
  try {
    const response = await fetch(`${API_BASE}/api/auth/config`, {
      method: 'GET',
      credentials: 'include',
      signal: controller.signal,
    });
    if (!response.ok) return { ...DEFAULT_AUTH_CONFIG };
    const body: unknown = await response.json().catch(() => undefined);
    if (!isRecord(body)) return { ...DEFAULT_AUTH_CONFIG };
    const oidcEnabled = body.oidc_enabled === true;
    const providerName = typeof body.provider_name === 'string' && body.provider_name.trim()
      ? body.provider_name.trim()
      : 'Authentik';
    const loginUrl = typeof body.login_url === 'string' && body.login_url.trim()
      ? body.login_url.trim()
      : null;
    return {
      oidc_enabled: oidcEnabled && Boolean(loginUrl),
      provider_name: providerName,
      auto_redirect: oidcEnabled && Boolean(loginUrl) && body.auto_redirect === true,
      password_enabled: body.password_enabled !== false,
      login_url: oidcEnabled ? loginUrl : null,
    };
  } catch {
    return { ...DEFAULT_AUTH_CONFIG };
  } finally {
    window.clearTimeout(timeout);
  }
}

export async function restoreSession(timeoutMs = 8000): Promise<string | null> {
  const controller = new AbortController();
  const timeout = window.setTimeout(() => controller.abort(), timeoutMs);
  try {
    const response = await fetch(`${API_BASE}/api/auth/session`, {
      method: 'POST',
      credentials: 'include',
      signal: controller.signal,
    });
    if (!response.ok) return null;
    const body: unknown = await response.json().catch(() => undefined);
    if (!isRecord(body) || typeof body.access_token !== 'string' || !body.access_token) {
      return null;
    }
    try {
      sessionStorage.setItem(TOKEN_KEY, body.access_token);
    } catch {
      /* storage can be unavailable in private mode */
    }
    return body.access_token;
  } catch {
    return null;
  } finally {
    window.clearTimeout(timeout);
  }
}

export function buildOidcLoginUrl(loginUrl: string, nextPath = '/', reauthenticate = false): string {
  const base = `${API_BASE}${loginUrl}`;
  const params = new URLSearchParams();
  if (nextPath && nextPath !== '/') params.set('next', nextPath);
  if (reauthenticate) params.set('reauthenticate', 'true');
  const query = params.toString();
  if (!query) return base;
  const sep = base.includes('?') ? '&' : '?';
  return `${base}${sep}${query}`;
}

export async function login(password: string): Promise<string> {
  const result = await apiFetch<{ access_token?: string }>('/api/auth/login', post({ password }));
  if (!result.access_token) throw new ApiError('登录响应没有本站 access_token');
  sessionStorage.setItem(TOKEN_KEY, result.access_token);
  return result.access_token;
}

export async function reauthSession(password: string, timeoutMs = 10000): Promise<{ access_token: string; reauth_expires_in: number }> {
  const headers = new Headers({ 'Content-Type': 'application/json' });
  const token = sessionToken();
  if (token) headers.set('Authorization', `Bearer ${token}`);
  const controller = new AbortController();
  const timeout = window.setTimeout(() => controller.abort(), timeoutMs);
  let response: Response;
  try {
    response = await fetch(`${API_BASE}/api/auth/reauth`, {
      method: 'POST',
      headers,
      body: JSON.stringify({ password }),
      credentials: 'include',
      signal: controller.signal,
    });
  } catch (cause) {
    if (controller.signal.aborted) throw new ApiError('重认证请求超时，请重试', 0, 'NETWORK_TIMEOUT');
    throw cause;
  } finally {
    window.clearTimeout(timeout);
  }
  const text = await response.text();
  let body: unknown = undefined;
  try { body = text ? JSON.parse(text) : undefined; } catch { body = text; }
  if (!response.ok) {
    const data = isRecord(body) ? body : {};
    const error = isRecord(data.error) ? data.error : data;
    throw new ApiError(
      String(error.message || `重认证失败（${response.status}）`),
      response.status,
      String(error.code || 'REAUTH_FAILED'),
      typeof data.request_id === 'string' ? data.request_id : undefined,
      error.detail,
    );
  }
  if (!isRecord(body) || typeof body.access_token !== 'string' || !body.access_token) {
    throw new ApiError('重认证响应缺少有效会话令牌', response.status, 'REAUTH_INVALID_RESPONSE');
  }
  try {
    sessionStorage.setItem(TOKEN_KEY, body.access_token);
  } catch {
    /* storage can be unavailable in private mode */
  }
  return {
    access_token: body.access_token,
    reauth_expires_in: typeof body.reauth_expires_in === 'number' ? body.reauth_expires_in : 300,
  };
}
const LEGACY_TERMINAL_JOB_STATES = new Set([
  'completed', 'succeeded', 'failed', 'failed_final', 'cancelled', 'cancelled_local', 'blocked',
]);
const LEGACY_ACTIVE_INSTANCE_STATES = new Set([
  'requested', 'allocating', 'preparing', 'ready', 'busy', 'retained_idle',
  'transferring', 'releasing', 'quarantined', 'cleanup_pending', 'unknown',
]);
const LEGACY_NATIVE_READY_STATES = new Set(['ready', 'busy', 'retained_idle']);

const legacyRouteFallback = {
  overview: false,
  usageOverview: false,
  historyJobs: false,
  historyInstances: false,
};

export function resetLegacyOverviewFallback(): void {
  legacyRouteFallback.overview = false;
  legacyRouteFallback.usageOverview = false;
  legacyRouteFallback.historyJobs = false;
  legacyRouteFallback.historyInstances = false;
}

export function getLegacyOverviewFallbackState(): Readonly<typeof legacyRouteFallback> {
  return { ...legacyRouteFallback };
}

function isRouteMissingError(cause: unknown): boolean {
  return cause instanceof ApiError && (cause.status === 404 || cause.status === 405);
}

function isLegacySystemJob(job: Pick<GpuJobSummary, 'system' | 'workflow_key'>): boolean {
  if (job.system === true) return true;
  return String(job.workflow_key || '').startsWith('system/');
}

function isLegacyActiveJob(job: Pick<GpuJobSummary, 'state'>): boolean {
  const state = String(job.state || '').toLowerCase();
  return !state || !LEGACY_TERMINAL_JOB_STATES.has(state);
}

function isLegacyActiveInstance(instance: Pick<GpuInstanceSummary, 'state' | 'runtime_deleted'>): boolean {
  if (instance.runtime_deleted) return false;
  return LEGACY_ACTIVE_INSTANCE_STATES.has(String(instance.state || '').toLowerCase());
}

function isLegacyNativeReady(instance: Pick<GpuInstanceSummary, 'state' | 'runtime_deleted' | 'instance_pool'>): boolean {
  if (instance.runtime_deleted) return false;
  if (!LEGACY_NATIVE_READY_STATES.has(String(instance.state || '').toLowerCase())) return false;
  return String(instance.instance_pool || '').toLowerCase() === 'native';
}

function summaryTimestampMs(value?: string | number | null): number {
  if (value == null || value === '') return 0;
  if (typeof value === 'number') return Number.isFinite(value) ? (value < 1e12 ? value * 1000 : value) : 0;
  const parsed = Date.parse(value);
  return Number.isFinite(parsed) ? parsed : 0;
}

function summaryInstanceId(instance: Pick<GpuInstanceSummary, 'id' | 'instance_id'>): string {
  return String(instance.id || instance.instance_id || '');
}

function projectLegacyJobSummary(job: GpuJob): GpuJobSummary {
  const rev = job.reverse_request;
  const cap = job.caption_request;
  const capSum = job.caption_summary;
  const train = job.train_summary;
  return {
    id: job.id,
    job_id: job.job_id || job.id,
    project_id: job.project_id ?? null,
    account_id: job.account_id ?? null,
    instance_id: job.instance_id ?? null,
    state: job.state,
    created_at: job.created_at,
    updated_at: job.updated_at,
    workflow_key: job.workflow_key,
    workflow_version: job.workflow_version,
    model_id: job.model_id,
    job_kind: job.job_kind,
    provider: job.provider,
    mock: job.provider === 'mock',
    system: isLegacySystemJob(job),
    workflow_smoke: job.workflow_smoke === true,
    progress: job.progress,
    stage: job.stage ?? null,
    stage_progress: job.stage_progress ?? null,
    stage_detail: job.stage_detail ?? null,
    batch_id: job.batch_id,
    queue_order: typeof job.queue_order === 'number' ? job.queue_order : null,
    prep: job.prep === true ? true : undefined,
    lora_train: job.lora_train,
    fizgig_native: job.fizgig_native,
    train_run_id: job.train_run_id ?? null,
    fizgig_session_id: job.fizgig_session_id ?? null,
    cancel_requested: job.cancel_requested === true ? true : undefined,
    started_at: typeof job.started_at === 'string' ? job.started_at : null,
    completed_at: typeof job.completed_at === 'string' ? job.completed_at : null,
    execution_seconds: job.execution_seconds ?? null,
    error_code: job.error_code ?? null,
    error_message: job.error_message || job.error,
    account_alias_snapshot: job.account_alias_snapshot ?? null,
    instance_label: job.instance_label ?? null,
    instance_state: job.instance_state ?? null,
    instance_deleted_reason: job.instance_deleted_reason ?? null,
    instance_pool: typeof job.instance_pool === 'string' ? job.instance_pool : null,
    gpu_reported: job.gpu_reported ?? null,
    retained_until: job.retained_until ?? null,
    output_asset_ids: Array.isArray(job.output_asset_ids) ? job.output_asset_ids : [],
    runtime_spec_requested: job.runtime_spec_requested ?? null,
    allocation_retry: job.allocation_retry ?? null,
    train_summary: train ? {
      train_run_id: train.train_run_id ?? null,
      fizgig_session_id: train.fizgig_session_id ?? null,
      run_name: train.run_name ?? null,
      arch: train.arch ?? null,
      arch_list: train.arch_list ?? null,
      dataset_id: train.dataset_id ?? null,
      resume_from_epoch: train.resume_from_epoch ?? null,
    } : undefined,
    reverse_request: rev ? {
      model_key: rev.model_key,
      model_label: rev.model_label,
      tag_model_label: rev.tag_model_label ?? null,
      output_style: rev.output_style,
      target_mode: rev.target_mode,
      effective_spec: rev.effective_spec,
      borrowed_native: rev.borrowed_native,
      hf_space_custom: rev.hf_space_custom,
      source_summary: rev.source_summary?.has_thumbnail !== undefined
        ? { has_thumbnail: Boolean(rev.source_summary.has_thumbnail) }
        : undefined,
    } : undefined,
    caption_request: cap ? {
      dataset_name: cap.dataset_name,
      engine: cap.engine,
      engine_label: cap.engine_label,
      effective_spec: cap.effective_spec,
      borrowed_native: cap.borrowed_native,
    } : undefined,
    caption_summary: capSum ? {
      total_count: capSum.total_count,
      acked_seq: capSum.acked_seq,
    } : undefined,
  };
}

function projectLegacyInstanceSummary(instance: GpuInstance & { id?: string; instance_label?: string | null; updated_at?: string; lease_id?: string | null; remote_delete_source?: string | null; model_transfer?: boolean; current_model_task_id?: string | null; current_model_filename?: string | null; auth_lost_at?: string | number | null; remote_delete_unconfirmed?: boolean; auth_loss_acknowledged_at?: string | number | null; active_mode?: string | null; training_active?: boolean; actual_spec?: { variant?: string; accelerator?: string; shape?: string } | null; soft_deadline_epoch?: number | null; fizgig_session_id?: string | null; train_run_id?: string | null; history_cleared_at?: string | null; project_id?: string | null; allocation_requested_at?: string | number | null; deletion_confirmed_at?: string | number | null }): GpuInstanceSummary {
  const id = instance.id || instance.instance_id;
  return {
    id,
    instance_id: id,
    project_id: instance.project_id ?? null,
    state: instance.state,
    version: instance.version,
    account_id: instance.account_id ?? null,
    account_alias_snapshot: instance.account_alias_snapshot ?? null,
    provider: instance.provider,
    instance_pool: instance.instance_pool,
    instance_label: instance.instance_label ?? instance.label ?? null,
    runtime_spec_requested: instance.runtime_spec_requested ?? null,
    runtime_spec_reported: instance.runtime_spec_reported ?? null,
    gpu_reported: instance.gpu_reported ?? null,
    current_job_id: instance.current_job_id ?? null,
    lease_id: instance.lease_id ?? null,
    hard_deadline_at: instance.hard_deadline_at ?? null,
    idle_deadline_at: instance.idle_deadline_at ?? instance.retained_until ?? null,
    retention_mode: instance.retention_mode ?? instance.retention ?? null,
    retain_idle_minutes: instance.retain_idle_minutes ?? null,
    manual_stop_requested: instance.manual_stop_requested,
    created_at: instance.created_at,
    updated_at: instance.updated_at ?? instance.last_seen_at ?? instance.created_at,
    last_seen_at: instance.last_seen_at ?? null,
    runtime_deleted: instance.runtime_deleted,
    allocation_requested_at: instance.allocation_requested_at ?? null,
    deletion_confirmed_at: instance.deletion_confirmed_at ?? null,
    remote_delete_source: instance.remote_delete_source ?? null,
    recovery_group_id: instance.recovery_group_id ?? null,
    recovery_generation: instance.recovery_generation ?? null,
    parent_instance_id: instance.parent_instance_id ?? null,
    replaced_by_instance_id: instance.replaced_by_instance_id ?? null,
    recovery_plan_id: instance.recovery_plan_id ?? null,
    recovery_source: instance.recovery_source ?? null,
    venv_isolated: Boolean(instance.venv_isolated),
    vm_allocated_at: instance.vm_allocated_at ?? null,
    domain_generation: typeof instance.domain_generation === 'number' ? instance.domain_generation : 0,
    transfer_state: instance.transfer_state ?? null,
    native_bootstrap_failed: Boolean(instance.native_bootstrap_failed),
    native_bootstrap_error: instance.native_bootstrap_error ?? null,
    quarantine_reason: instance.quarantine_reason ?? null,
    model_transfer: instance.model_transfer,
    current_model_task_id: instance.current_model_task_id ?? null,
    current_model_filename: instance.current_model_filename ?? null,
    auth_lost_at: instance.auth_lost_at ?? null,
    remote_delete_unconfirmed: instance.remote_delete_unconfirmed,
    auth_loss_acknowledged_at: instance.auth_loss_acknowledged_at ?? null,
    active_mode: instance.active_mode ?? null,
    training_active: instance.training_active,
    actual_spec: instance.actual_spec ?? null,
    soft_deadline_epoch: instance.soft_deadline_epoch ?? null,
    fizgig_session_id: instance.fizgig_session_id ?? null,
    train_run_id: instance.train_run_id ?? null,
    history_cleared_at: instance.history_cleared_at ?? null,
  };
}

function parseLegacyCursorOffset(cursor?: string | null): number {
  if (!cursor) return 0;
  if (!cursor.startsWith('legacy:')) {
    throw new ApiError('无效的历史分页游标', 400, 'INVALID_CURSOR');
  }
  const offset = Number.parseInt(cursor.slice('legacy:'.length), 10);
  if (!Number.isSafeInteger(offset) || offset < 0) {
    throw new ApiError('无效的历史分页游标', 400, 'INVALID_CURSOR');
  }
  return offset;
}

function sliceLegacyCursorPage<T>(items: T[], limit: number, cursor?: string | null): CursorPage<T> {
  const safeLimit = Math.max(1, Math.min(100, Math.floor(limit || 20)));
  const offset = parseLegacyCursorOffset(cursor);
  const pageItems = items.slice(offset, offset + safeLimit);
  const nextOffset = offset + pageItems.length;
  return {
    items: pageItems,
    next_cursor: nextOffset < items.length ? `legacy:${nextOffset}` : null,
  };
}

function parseStateFilterList(state?: string | null): { mode: 'all' | 'active' | 'terminal' | 'exact'; states: Set<string> } {
  const cleaned = String(state || '').trim().toLowerCase();
  if (!cleaned || cleaned === 'all') return { mode: 'all', states: new Set() };
  if (cleaned === 'active') return { mode: 'active', states: new Set() };
  if (cleaned === 'terminal') return { mode: 'terminal', states: new Set() };
  const parts = cleaned.split(',').map((item) => item.trim()).filter(Boolean);
  return parts.length ? { mode: 'exact', states: new Set(parts) } : { mode: 'all', states: new Set() };
}

function buildLegacyOverview(jobs: GpuJob[], instances: GpuInstance[], recentLimit: number): GpuOverview {
  const capped = Math.max(1, Math.min(20, Math.floor(recentLimit || 20)));
  const jobSummaries = jobs.map(projectLegacyJobSummary);
  const instSummaries = instances.map((item) => projectLegacyInstanceSummary(item));
  const activeJobs = jobSummaries.filter(isLegacyActiveJob);
  const activeNonSystemJobs = activeJobs.filter((job) => !isLegacySystemJob(job));
  const activeInstances = instSummaries.filter(isLegacyActiveInstance);
  const nativeReady = instSummaries.some(isLegacyNativeReady);

  const recentJobs = [...jobSummaries]
    .sort((a, b) => (summaryTimestampMs(b.updated_at || b.created_at) - summaryTimestampMs(a.updated_at || a.created_at)) || b.id.localeCompare(a.id))
    .slice(0, capped);
  const recentInstances = [...instSummaries]
    .sort((a, b) => (summaryTimestampMs(b.updated_at || b.created_at) - summaryTimestampMs(a.updated_at || a.created_at)) || summaryInstanceId(b).localeCompare(summaryInstanceId(a)))
    .slice(0, capped);

  const latestTs = Math.max(
    0,
    ...recentJobs.map((j) => summaryTimestampMs(j.updated_at || j.created_at)),
    ...recentInstances.map((i) => summaryTimestampMs(i.updated_at || i.created_at)),
  );
  return {
    active_jobs_total: activeJobs.length,
    active_jobs_count: activeNonSystemJobs.length,
    has_active_jobs: activeJobs.length > 0,
    active_instances_count: activeInstances.length,
    has_active_instances: activeInstances.length > 0,
    native_ready: nativeReady,
    recent_jobs: recentJobs,
    recent_instances: recentInstances,
    recent_limit: capped,
    updated_at: latestTs > 0 ? new Date(latestTs).toISOString() : new Date().toISOString(),
  };
}

export async function getGpuOverview(recentLimit = 20, signal?: AbortSignal): Promise<GpuOverview> {
  const loadLegacy = async () => {
    const [jobs, instances] = await Promise.all([getGpuJobs(signal), listGpuInstances({}, signal)]);
    return buildLegacyOverview(jobs, instances, recentLimit);
  };
  if (legacyRouteFallback.overview) return loadLegacy();
  const query = recentLimit !== 20 ? `?recent_limit=${encodeURIComponent(String(recentLimit))}` : '';
  try {
    return await apiFetch<GpuOverview>(`/api/gpu/overview${query}`, { cache: 'no-store', signal });
  } catch (cause) {
    if (isRouteMissingError(cause)) {
      legacyRouteFallback.overview = true;
      return loadLegacy();
    }
    throw cause;
  }
}

export async function getGpuUsageOverview(signal?: AbortSignal): Promise<GpuUsageOverview> {
  if (legacyRouteFallback.usageOverview) return getGpuUsage(signal);
  try {
    return await apiFetch<GpuUsageOverview>('/api/gpu/overview/usage', { cache: 'no-store', signal });
  } catch (cause) {
    if (isRouteMissingError(cause)) {
      legacyRouteFallback.usageOverview = true;
      return getGpuUsage(signal);
    }
    throw cause;
  }
}

export async function listGpuHistoryJobs(
  params: HistoryJobsParams = {},
  signal?: AbortSignal,
): Promise<CursorPage<GpuJobSummary>> {
  const limit = params.limit ?? 20;
  const loadLegacy = async () => {
    const all = (await getGpuJobs(signal)).map(projectLegacyJobSummary);
    const parsedState = params.active_only ? { mode: 'active' as const, states: new Set<string>() } : parseStateFilterList(params.state);
    const systemMode = params.system || 'all';
    const filtered = all.filter((job) => {
      if (systemMode === 'exclude' && isLegacySystemJob(job)) return false;
      if (systemMode === 'only' && !isLegacySystemJob(job)) return false;
      if (parsedState.mode === 'active') return isLegacyActiveJob(job);
      if (parsedState.mode === 'terminal') return !isLegacyActiveJob(job);
      if (parsedState.mode === 'exact') return parsedState.states.has(String(job.state || '').toLowerCase());
      return true;
    }).sort((a, b) => (summaryTimestampMs(b.created_at) - summaryTimestampMs(a.created_at)) || b.id.localeCompare(a.id));
    return sliceLegacyCursorPage(filtered, limit, params.cursor);
  };
  if (legacyRouteFallback.historyJobs) return loadLegacy();
  const query = new URLSearchParams();
  if (params.limit != null) query.set('limit', String(params.limit));
  if (params.cursor) query.set('cursor', params.cursor);
  if (params.state) query.set('state', params.state);
  if (params.active_only) query.set('active_only', 'true');
  if (params.system && params.system !== 'all') query.set('system', params.system);
  if (params.include_cleared) query.set('include_cleared', 'true');
  const suffix = query.toString() ? `?${query.toString()}` : '';
  try {
    return await apiFetch<CursorPage<GpuJobSummary>>(`/api/gpu/history/jobs${suffix}`, { cache: 'no-store', signal });
  } catch (cause) {
    if (isRouteMissingError(cause)) {
      legacyRouteFallback.historyJobs = true;
      return loadLegacy();
    }
    throw cause;
  }
}

export async function listGpuHistoryInstances(
  params: HistoryInstancesParams = {},
  signal?: AbortSignal,
): Promise<CursorPage<GpuInstanceSummary>> {
  const limit = params.limit ?? 20;
  const loadLegacy = async () => {
    const all = (await listGpuInstances({}, signal)).map((item) => projectLegacyInstanceSummary(item));
    const parsedState = params.active_only ? { mode: 'active' as const, states: new Set<string>() } : parseStateFilterList(params.state);
    const filtered = all.filter((inst) => {
      if (parsedState.mode === 'active') return isLegacyActiveInstance(inst);
      if (parsedState.mode === 'terminal') return !isLegacyActiveInstance(inst);
      if (parsedState.mode === 'exact') return parsedState.states.has(String(inst.state || '').toLowerCase());
      return true;
    }).sort((a, b) => (summaryTimestampMs(b.created_at) - summaryTimestampMs(a.created_at)) || summaryInstanceId(b).localeCompare(summaryInstanceId(a)));
    return sliceLegacyCursorPage(filtered, limit, params.cursor);
  };
  if (legacyRouteFallback.historyInstances) return loadLegacy();
  const query = new URLSearchParams();
  if (params.limit != null) query.set('limit', String(params.limit));
  if (params.cursor) query.set('cursor', params.cursor);
  if (params.state) query.set('state', params.state);
  if (params.active_only) query.set('active_only', 'true');
  if (params.include_cleared) query.set('include_cleared', 'true');
  const suffix = query.toString() ? `?${query.toString()}` : '';
  try {
    return await apiFetch<CursorPage<GpuInstanceSummary>>(`/api/gpu/history/instances${suffix}`, { cache: 'no-store', signal });
  } catch (cause) {
    if (isRouteMissingError(cause)) {
      legacyRouteFallback.historyInstances = true;
      return loadLegacy();
    }
    throw cause;
  }
}

export async function listAllActiveGpuJobs(signal?: AbortSignal, maxPages = 10): Promise<GpuJobSummary[]> {
  const collected: GpuJobSummary[] = [];
  const seen = new Set<string>();
  let cursor: string | null = null;
  for (let pageIndex = 0; pageIndex < maxPages; pageIndex += 1) {
    const page = await listGpuHistoryJobs({ limit: 100, cursor, active_only: true, system: 'all' }, signal);
    for (const item of page.items) {
      if (!item.id || seen.has(item.id)) continue;
      seen.add(item.id);
      collected.push(item);
    }
    if (!page.next_cursor) break;
    cursor = page.next_cursor;
  }
  return collected;
}

export async function listAllActiveGpuInstances(signal?: AbortSignal, maxPages = 10): Promise<GpuInstanceSummary[]> {
  const collected: GpuInstanceSummary[] = [];
  const seen = new Set<string>();
  let cursor: string | null = null;
  for (let pageIndex = 0; pageIndex < maxPages; pageIndex += 1) {
    const page = await listGpuHistoryInstances({ limit: 100, cursor, active_only: true }, signal);
    for (const item of page.items) {
      const id = summaryInstanceId(item);
      if (!id || seen.has(id)) continue;
      seen.add(id);
      collected.push(item);
    }
    if (!page.next_cursor) break;
    cursor = page.next_cursor;
  }
  return collected;
}

export const getGpuJobs = (signal?: AbortSignal) =>
  apiFetch<GpuJob[]>('/api/gpu/jobs', { signal });
export const getGpuJob = (id: string, signal?: AbortSignal) =>
  apiFetch<GpuJob>(`/api/gpu/jobs/${encodeURIComponent(id)}`, { cache: 'no-store', signal });
export const cancelGpuJob = (id: string) => apiFetch<GpuJob>(`/api/gpu/jobs/${encodeURIComponent(id)}/cancel`, post({}));
export const getReverseCatalog = (
  provider: ReverseProvider,
  accountId: string,
  signal?: AbortSignal,
  accountSelectionStrategy?: string,
) =>
  apiFetch<ReverseCatalog>(
    `/api/gpu/reverse/catalog?${new URLSearchParams({
      provider,
      ...(accountId ? { account_id: accountId } : {}),
      ...(!accountId && accountSelectionStrategy ? { account_selection_strategy: accountSelectionStrategy } : {}),
    })}`,
    { signal },
    45000,
  );
export const stageReverseImage = (source: File | { source_kind: 'url'; url: string } | { source_kind: 'asset'; asset_id: string }) => {
  if (source instanceof File) {
    const form = new FormData();
    form.append('image', source, source.name || fallbackImageFilename(source.type));
    return apiFetch<ReverseStage>('/api/gpu/reverse/stage', { method: 'POST', body: form }, 45000);
  }
  return apiFetch<ReverseStage>('/api/gpu/reverse/stage', post(source), 45000);
};
export const deleteReverseStage = (id: string) =>
  apiFetch<{ deleted: boolean }>(`/api/gpu/reverse/stage/${encodeURIComponent(id)}`, { method: 'DELETE' });
export const previewReverseJob = (body: ReverseSelection) =>
  apiFetch<ReversePreview>('/api/gpu/reverse/preview', post(body), 60000);
export const createReverseJob = (body: ReverseSubmission, key: string) =>
  apiFetch<GpuJob>('/api/gpu/reverse/jobs', write('POST', body, key), 60000);
export const getReverseNativeSession = (jobId: string) =>
  apiFetch<{ id: string; state: string; gpu_label: string; started_at: number; ended_at?: number;
    actual_cu?: number | null; estimated_cu?: number | null }>(
    `/api/gpu/reverse/jobs/${encodeURIComponent(jobId)}/native-session`);
export const clearGpuJobHistory = (body: { scope?: 'all_terminal' | 'failed_cancelled' | 'mock'; job_ids?: string[]; include_system?: boolean } = {}) =>
  apiFetch<{ cleared: number; failed_ids?: string[]; failed_count?: number }>('/api/gpu/jobs/history/clear', post(body));
export const getGpuUsage = (signal?: AbortSignal) => apiFetch<GpuUsage>('/api/gpu/usage', { cache: 'no-store', signal });
export const saveCuGuard = (limits: Pick<CuGuard, 'daily_limit_cu' | 'min_balance_cu'>) =>
  apiFetch<CuGuard>('/api/gpu/cu/guard', { method: 'PUT', body: JSON.stringify(limits) });
export function getCuSessions({
  kind,
  date,
  startDate,
  endDate,
  accountId,
  gpuLabel,
  hideZeroClosed,
  limit,
  offset,
}: {
  kind: CuSessionKind | 'all';
  date?: string;
  startDate?: string;
  endDate?: string;
  accountId?: string;
  gpuLabel?: string;
  hideZeroClosed?: boolean;
  limit: number;
  offset: number;
}, signal?: AbortSignal) {
  const query = new URLSearchParams({ kind, limit: String(limit), offset: String(offset) });
  if (date) query.set('date', date);
  if (startDate) query.set('start_date', startDate);
  if (endDate) query.set('end_date', endDate);
  if (accountId) query.set('account_id', accountId);
  if (gpuLabel) query.set('gpu_label', gpuLabel);
  if (hideZeroClosed) query.set('hide_zero_closed', 'true');
  return apiFetch<CuSessionsPage>(`/api/gpu/cu/sessions?${query}`, { cache: 'no-store', signal });
}
export function getCuDaily({
  startDate,
  endDate,
  limit,
  offset,
}: {
  startDate?: string;
  endDate?: string;
  limit: number;
  offset: number;
}, signal?: AbortSignal) {
  const query = new URLSearchParams({ limit: String(limit), offset: String(offset) });
  if (startDate) query.set('start_date', startDate);
  if (endDate) query.set('end_date', endDate);
  return apiFetch<CuDailyPage>(`/api/gpu/cu/daily?${query}`, { cache: 'no-store', signal });
}
export function getCuBreakdown({
  groupBy,
  startDate,
  endDate,
}: {
  groupBy: CuBreakdownGroupBy;
  startDate?: string;
  endDate?: string;
}, signal?: AbortSignal) {
  const query = new URLSearchParams({ group_by: groupBy });
  if (startDate) query.set('start_date', startDate);
  if (endDate) query.set('end_date', endDate);
  return apiFetch<CuBreakdownResponse>(`/api/gpu/cu/breakdown?${query}`, { cache: 'no-store', signal });
}
export function getCuRates(options?: { refresh?: boolean }, signal?: AbortSignal) {
  const query = options?.refresh ? '?refresh=true' : '';
  return apiFetch<DynamicRatesOverview>(`/api/gpu/cu/rates${query}`, { cache: 'no-store', signal });
}
export function resetCuRates(specId?: string | null) {
  return apiFetch<DynamicRatesOverview>('/api/gpu/cu/rates/reset', post(specId ? { spec_id: specId } : {}));
}
export function recalculateCuRates(specId?: string | null, clearReset = true) {
  return apiFetch<DynamicRatesOverview>(
    '/api/gpu/cu/rates/recalculate',
    post({ ...(specId ? { spec_id: specId } : {}), clear_reset: clearReset }),
  );
}
export const queryCcuBalance = () => apiFetch<CcuBalance>('/api/gpu/compute/cu-balance', { cache: 'no-store' }, 60000);
export const getGpuSettings = () => apiFetch<GpuSettings>('/api/gpu/settings');
export const getGpuComputeSpecs = (provider: Provider, accountId?: string | null) => {
  const query = `provider=${encodeURIComponent(provider)}`;
  const bound = accountId ? `&account_id=${encodeURIComponent(accountId)}` : '';
  return apiFetch<ComputeSpec[]>(`/api/gpu/compute/specs?${query}${bound}`);
};
export async function startGoogleAuth(purpose: 'drive' | 'colab'): Promise<string> {
  const result = await apiFetch<{ authorization_url?: string }>('/api/gpu/auth/google/start', post({ purpose }));
  if (!result.authorization_url) throw new ApiError('Google OAuth 响应没有 authorization_url');
  return result.authorization_url;
}
export const disconnectGoogle = (purpose: 'drive' | 'colab') => apiFetch<Record<string, unknown>>('/api/gpu/auth/google/disconnect', post({ purpose }));

// v0.2.0 account/instance/workbench contract. All mutating calls receive the
// stable idempotency key from the caller; the client never generates one.
export const getGoogleAccounts = (signal?: AbortSignal) => apiFetch<GoogleAccount[]>('/api/gpu/accounts', { signal });
export const createGoogleAccount = (body: GoogleAccountCreateRequest, idempotencyKey: string) =>
  apiFetch<GoogleAccount>('/api/gpu/accounts', write('POST', body, idempotencyKey));
export const updateGoogleAccount = (accountId: string, body: GoogleAccountUpdateRequest, idempotencyKey: string) =>
  apiFetch<GoogleAccount>(`/api/gpu/accounts/${encodeURIComponent(accountId)}`, write('PATCH', body, idempotencyKey));
export const disconnectGoogleAccount = (
  accountId: string,
  idempotencyKey: string,
  options?: { revoke_remote?: boolean },
) =>
  apiFetch<GoogleAccount>(
    `/api/gpu/accounts/${encodeURIComponent(accountId)}/disconnect`,
    write('POST', options && typeof options.revoke_remote === 'boolean' ? { revoke_remote: options.revoke_remote } : {}, idempotencyKey),
  );
export const deleteGoogleAccount = (
  accountId: string,
  idempotencyKey: string,
  options?: { revoke_remote?: boolean },
) => {
  const suffix = options?.revoke_remote === false ? '?revoke_remote=false' : '';
  return apiFetch<{ account_id: string; deleted: boolean; remote_confirmed?: boolean; cleared_defaults?: string[] }>(
    `/api/gpu/accounts/${encodeURIComponent(accountId)}${suffix}`,
    { method: 'DELETE', headers: { 'Idempotency-Key': idempotencyKey } },
  );
};
export const startGoogleAccountAuth = (accountId: string, purpose: GoogleAuthPurpose, idempotencyKey: string) =>
  apiFetch<GoogleWebOAuthStartResponse>(
    `/api/gpu/accounts/${encodeURIComponent(accountId)}/auth/${purpose}/start`,
    write('POST', { purpose }, idempotencyKey),
  );
export const completeGoogleAccountAuth = (
  accountId: string,
  purpose: GoogleAuthPurpose,
  body: { callback_url?: string; code?: string; state?: string },
  idempotencyKey: string,
) =>
  apiFetch<GoogleWebOAuthCompleteResponse>(
    `/api/gpu/accounts/${encodeURIComponent(accountId)}/auth/${purpose}/complete`,
    write('POST', { purpose, ...body }, idempotencyKey),
  );
export const startColabCliAuth = (accountId: string, idempotencyKey: string) =>
  apiFetch<ColabCliAuthStartResponse>(
    `/api/gpu/accounts/${encodeURIComponent(accountId)}/auth/colab-cli/start`,
    write('POST', {}, idempotencyKey),
  );
export const completeColabCliAuth = (
  accountId: string,
  body: { state: string; code: string },
  idempotencyKey: string,
) =>
  apiFetch<ColabCliAuthCompleteResponse>(
    `/api/gpu/accounts/${encodeURIComponent(accountId)}/auth/colab-cli/complete`,
    write('POST', body, idempotencyKey),
  );
export const importColabCliCredentials = (
  accountId: string,
  body: ColabCliImportRequest,
  idempotencyKey: string,
) =>
  apiFetch<ColabCliAuthCompleteResponse>(
    `/api/gpu/accounts/${encodeURIComponent(accountId)}/auth/colab-cli/import`,
    write('POST', body, idempotencyKey),
  );
export interface AccountBinding {
  kind: 'creation_api' | 'native_api' | 'model_transfer' | 'drive_dependents' | 'model_library_storage';
  label: string;
  record_id: string;
  purpose: 'colab' | 'drive';
  supports_auto_pool: boolean;
  blocking: boolean;
  block_reason?: string;
  model_count?: number;
}
export interface AccountBindings {
  bindings: AccountBinding[];
  active_instances: number;
  active_leases: number;
  quarantined_auth_lost_instances: number;
}
const accountPath = (id: string) => `/api/gpu/accounts/${encodeURIComponent(id)}`;
export const getAccountBindings = (id: string) => apiFetch<AccountBindings>(`${accountPath(id)}/bindings`);
export const checkAccountAuth = (id: string, purpose: 'all' | 'colab' | 'drive' = 'all') =>
  apiFetch<{ colab_ok?: boolean; drive_ok?: boolean }>(`${accountPath(id)}/auth/check`, post({ purpose }));
export const archiveGoogleAccount = (id: string, clearBindings: boolean) =>
  apiFetch<{ archived: boolean }>(`${accountPath(id)}/archive`, post({ clear_bindings: clearBindings }));
export const unarchiveGoogleAccount = (id: string) =>
  apiFetch<{ archived: boolean }>(`${accountPath(id)}/unarchive`, post({}));
export const replaceGoogleAccount = (id: string, body: {
  target_account_id: string | null;
  migrate_kinds: AccountBinding['kind'][];
  copy_account_settings: { drive_account_id: boolean; allow_allocation: boolean; workflows: boolean };
  archive_source: boolean;
}, idempotencyKey: string) =>
  apiFetch<{ archived: boolean }>(`${accountPath(id)}/replace`, write('POST', body, idempotencyKey));
export const acknowledgeInstanceAuthLost = (id: string) =>
  apiFetch<GpuInstance>(`/api/gpu/instances/${encodeURIComponent(id)}/acknowledge-auth-lost`, post({}));

export const getAccountRuntimes = (accountId: string) =>
  apiFetch<AccountRuntime[]>(`/api/gpu/accounts/${encodeURIComponent(accountId)}/runtimes`);

export const listGpuInstances = (filters: GpuInstanceFilters = {}, signal?: AbortSignal) => {
  const query = new URLSearchParams();
  if (filters.state) query.set('state', filters.state);
  if (filters.account_id) query.set('account_id', filters.account_id);
  if (filters.provider) query.set('provider', filters.provider);
  const suffix = query.toString() ? `?${query.toString()}` : '';
  return apiFetch<GpuInstance[]>(`/api/gpu/instances${suffix}`, { signal });
};
export const getGpuInstance = (instanceId: string, signal?: AbortSignal) =>
  apiFetch<GpuInstance>(`/api/gpu/instances/${encodeURIComponent(instanceId)}`, { cache: 'no-store', signal });
export const clearGpuInstanceHistory = () =>
  apiFetch<{ cleared: number }>('/api/gpu/instances/history/clear', { method: 'POST' });
export const getInstanceJobs = (instanceId: string) =>
  apiFetch<GpuJob[]>(`/api/gpu/instances/${encodeURIComponent(instanceId)}/jobs`);
export const getInstanceEvents = (instanceId: string) =>
  apiFetch<GpuEvent[]>(`/api/gpu/instances/${encodeURIComponent(instanceId)}/events`);
export const setInstanceRetention = (instanceId: string, body: InstanceRetentionRequest, idempotencyKey: string) =>
  apiFetch<GpuInstance>(`/api/gpu/instances/${encodeURIComponent(instanceId)}/retention`, write('PATCH', body, idempotencyKey));
export const stopInstance = (instanceId: string, idempotencyKey: string) =>
  apiFetch<GpuInstance>(`/api/gpu/instances/${encodeURIComponent(instanceId)}/stop`, write('POST', { confirmed: true }, idempotencyKey));
export interface InstanceBillingJobCu {
  job_id?: string | null;
  workflow_key?: string | null;
  state?: string | null;
  execution_seconds?: number | null;
  actual_cu?: number | null;
}

export interface InstanceBillingSummary {
  found: boolean;
  state?: 'open' | 'closed' | 'reconciling' | string | null;
  session_kind?: string | null;
  local_date?: string | null;
  gpu_label?: string | null;
  started_at?: number | null;
  ended_at?: number | null;
  elapsed_minutes?: number | null;
  unit_rate?: number | null;
  rate_hourly?: number | null;
  actual_cu?: number | null;
  estimated_cu?: number | null;
  idle_cu?: number | null;
  attribution?: string | null;
  close_reason?: string | null;
  domain_transfers?: Array<{ at?: number | null; from_pool?: string; to_pool?: string }>;
  jobs?: InstanceBillingJobCu[];
}

export interface InstanceRuntimeSummary {
  pool: string;
  is_active: boolean;
  is_native_live: boolean;
  native_ready: boolean;
  native_restarting: boolean;
  native_draining: boolean;
  can_restart_native: boolean;
  native_storage_mode?: 'local' | string | null;
  native_cache_gb?: number | null;
  native_cache_max_age_minutes?: number | null;
  native_drive_sync?: NativeDriveSyncStatus | null;
  creation_runtime?: Record<string, unknown> | null;
  telemetry?: NativeTelemetry | null;
}

export interface InstanceInspectorEvent {
  id?: string;
  instance_id?: string;
  job_id?: string | null;
  state?: string | null;
  event_type?: string | null;
  source?: string | null;
  reason?: string | null;
  message?: string | null;
  created_at?: string | null;
}

export interface InstanceInspectorSummary {
  total_jobs: number;
  completed_jobs: number;
  failed_jobs: number;
  running_jobs: number;
  total_artifacts: number;
  total_events: number;
}

export interface InstanceInspectorResponse {
  instance: GpuInstance;
  billing: InstanceBillingSummary;
  runtime: InstanceRuntimeSummary;
  events: InstanceInspectorEvent[];
  recovery?: RecoveryPlan | null;
  summary: InstanceInspectorSummary;
}

export const getInstanceInspector = (instanceId: string, refreshTelemetry = false, signal?: AbortSignal) =>
  apiFetch<InstanceInspectorResponse>(
    `/api/gpu/instances/${encodeURIComponent(instanceId)}/inspector${refreshTelemetry ? '?refresh_telemetry=true' : ''}`,
    { cache: 'no-store', signal },
  );
export const restartNativeComfy = (instanceId: string, idempotencyKey: string) =>
  apiFetch<{ restart_id: string }>(
    '/api/gpu/native/restart',
    write('POST', { instance_id: instanceId }, idempotencyKey),
    40_000,
  );

// Short aliases keep the domain names usable from settings/compute pages.
export const getAccounts = getGoogleAccounts;
export const createAccount = createGoogleAccount;
export const updateAccount = updateGoogleAccount;
export const disconnectAccount = disconnectGoogleAccount;
export const deleteAccount = deleteGoogleAccount;
export const startAccountAuth = startGoogleAccountAuth;
export const listInstances = listGpuInstances;
export const getInstance = getGpuInstance;
export const listInstanceJobs = getInstanceJobs;
export const listInstanceEvents = getInstanceEvents;
export const stopGpuCompute = () => apiFetch<Record<string, unknown>>('/api/gpu/admin/compute/stop', post({}));

export async function uploadAsset(file: File, onProgress?: (progress: number) => void): Promise<GalleryAsset> {
  const body = new FormData(); body.append('file', file);
  const token = sessionToken();
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest(); xhr.open('POST', `${API_BASE}/api/assets`); xhr.withCredentials = true;
    if (token) xhr.setRequestHeader('Authorization', `Bearer ${token}`);
    xhr.upload.onprogress = (event) => { if (event.lengthComputable) onProgress?.(Math.round(event.loaded / event.total * 100)); };
    xhr.onload = () => { let data: unknown; try { data = JSON.parse(xhr.responseText); } catch { reject(new ApiError('上传服务响应异常')); return; } if (xhr.status >= 200 && xhr.status < 300) { try { resolve(unwrapGpuResponse<GalleryAsset>(data as ApiEnvelope<GalleryAsset> | GalleryAsset)); } catch (error) { reject(error); } } else reject(new ApiError('素材上传失败', xhr.status)); };
    xhr.onerror = () => reject(new ApiError('网络中断，请检查素材列表后重试'));
    xhr.send(body);
  });
}
export const assetUrl = (asset: GalleryAsset, thumbnail = false) => thumbnail ? asset.thumbnail_url || `/api/assets/${asset.id}/thumbnail` : asset.download_url || `/api/assets/${asset.id}/download`;
export const updateAsset = (id: string, favorite: boolean) => apiFetch<GalleryAsset>(`/api/assets/${encodeURIComponent(id)}`, { method: 'PATCH', body: JSON.stringify({ favorite }) });
export const deleteAsset = (id: string) => apiFetch<void>(`/api/assets/${encodeURIComponent(id)}`, { method: 'DELETE' });
export const BATCH_DELETE_ASSET_LIMIT = 200;
export const BATCH_MOVE_ASSET_LIMIT = 200;
export const BATCH_DOWNLOAD_ASSET_LIMIT = 200;
export const NATIVE_BATCH_DOWNLOAD_LIMIT = 50;

export interface BatchDownloadTicket {
  ticket_id: string;
  download_url: string;
  filename: string;
  item_count: number;
  total_bytes: number;
  strippable_count: number;
  skipped_strip_count: number;
  strip_metadata: boolean;
  expires_at: number;
}

export const batchDeleteAssets = (assetIds: string[]) => apiFetch<{ deleted: number; ids: string[] }>('/api/assets/batch-delete', post({ asset_ids: assetIds }));
export const createBatchAssetDownload = (assetIds: string[], stripMetadata = false) =>
  apiFetch<BatchDownloadTicket>('/api/assets/batch-download', post({
    asset_ids: assetIds,
    strip_metadata: stripMetadata,
  }), 30000);
export const createNativeBatchDownload = (fileIds: string[], stripMetadata = false) =>
  apiFetch<BatchDownloadTicket>('/api/gpu/native/outputs/batch-download', post({
    file_ids: fileIds,
    strip_metadata: stripMetadata,
  }), 45000);

export function triggerFileDownload(url: string, filename?: string): void {
  if (typeof document === 'undefined') return;
  const fullUrl = url.startsWith('http://') || url.startsWith('https://') ? url : `${API_BASE}${url}`;
  const anchor = document.createElement('a');
  anchor.href = fullUrl;
  if (filename) anchor.download = filename;
  anchor.rel = 'noreferrer';
  anchor.style.display = 'none';
  document.body.appendChild(anchor);
  anchor.click();
  anchor.remove();
}

export interface GoogleClientConfig { configured: boolean; client_id?: string; redirect_uri: string; source?: string; }
export const getGoogleClientConfig = (accountId?: string) => apiFetch<GoogleClientConfig>(`/api/gpu/auth/google/config${accountId ? `?account_id=${encodeURIComponent(accountId)}` : ''}`);
export const saveGoogleClientConfig = (body: {account_id?: string; client_id?: string; client_secret?: string; client_json?: Record<string, unknown>; confirmed: true}) => apiFetch<GoogleClientConfig>('/api/gpu/auth/google/config', post(body));
export const getReferenceAssets = () => apiFetch<GalleryAsset[]>('/api/assets');

export interface NativeDriveSyncInputHydrate {
  boot_completed?: boolean;
  hydrated_count?: number;
  hydrated_bytes?: number;
  pending_backfill?: number;
  paused_reason?: string | null;
  max_bytes?: number;
}

export interface NativeDriveSyncStatus {
  ok?: boolean;
  draining?: boolean;
  drained?: boolean;
  open_writes?: number;
  uploads_queued?: number;
  uploads_in_progress?: number;
  errored_files?: number;
  completed_count?: number;
  conflict_copies?: number;
  last_sync_at?: number | null;
  last_scan_at?: number | null;
  last_error?: string | null;
  input_hydrate?: NativeDriveSyncInputHydrate | null;
  recent_uploads?: Array<Record<string, unknown>>;
}

export interface NativeTelemetry {
  sampled_at: number;
  instance_id?: string | null;
  account_id?: string | null;
  gpu_name?: string | null;
  vram_total_bytes?: number | null;
  vram_free_bytes?: number | null;
  vram_used_bytes?: number | null;
  torch_vram_total_bytes?: number | null;
  torch_vram_free_bytes?: number | null;
  torch_vram_used_bytes?: number | null;
  ram_total_bytes?: number | null;
  ram_free_bytes?: number | null;
  ram_used_bytes?: number | null;
  queue_running?: number | null;
  queue_pending?: number | null;
  busy?: boolean;
  busy_reason?: string | null;
  disk_free_bytes?: number | null;
  disk_total_bytes?: number | null;
  disk_used_bytes?: number | null;
  disk_min_free_gb?: number | null;
  drive_sync?: NativeDriveSyncStatus | null;
  model_storage_mode?: 'local' | string | null;
  cache_gb?: number | null;
  comfyui_version?: string | null;
  pytorch_version?: string | null;
}

export interface NativeTelemetryResponse {
  active: boolean;
  ready: boolean;
  restarting: boolean;
  instance_id?: string | null;
  telemetry: NativeTelemetry | null;
}

export const getNativeTelemetry = (refresh = false, signal?: AbortSignal) =>
  apiFetch<NativeTelemetryResponse>(`/api/gpu/native/telemetry${refresh ? '?refresh=true' : ''}`, { cache: 'no-store', signal });

export interface NativeFreeMemoryResponse {
  ok: boolean;
  unload_models: boolean;
  free_memory: boolean;
  deferred_by_queue: boolean;
  before: NativeTelemetry | null;
  after: NativeTelemetry | null;
  vram_freed_bytes: number | null;
  ram_freed_bytes: number | null;
}

export const freeNativeMemory = (options?: { unload_models?: boolean; free_memory?: boolean }) =>
  apiFetch<NativeFreeMemoryResponse>('/api/gpu/native/free-memory', {
    method: 'POST',
    body: JSON.stringify({
      unload_models: options?.unload_models ?? true,
      free_memory: options?.free_memory ?? true,
    }),
  }, 30_000);

export interface NativeAdoptRequest {
  account_id: string;
  candidate_id: string;
  confirm_full_control: true;
  retain_idle_minutes: number;
  max_runtime_minutes: number;
  model_storage_mode: 'local';
  cache_gb: number;
  cache_max_age_minutes: number;
  plugin_generation?: string | null;
}

export interface NativeAdoptResponse {
  job_id: string;
  instance_id: string | null;
  state: string;
  adopted_at: string | null;
  runtime_origin: string;
  endpoint_hint: string | null;
}

export const listExternalNativeRuntimes = (accountId: string, signal?: AbortSignal) =>
  apiFetch<import('./native-external-adoption').ExternalRuntimesResponse>(
    `/api/gpu/native/external-runtimes?account_id=${encodeURIComponent(accountId)}`,
    { method: 'GET', cache: 'no-store', signal },
    25_000,
  );

export const adoptExternalNativeRuntime = (
  payload: NativeAdoptRequest,
  idempotencyKey: string,
) =>
  apiFetch<NativeAdoptResponse>(
    '/api/gpu/native/adopt',
    {
      method: 'POST',
      headers: { 'Idempotency-Key': idempotencyKey },
      body: JSON.stringify(payload),
    },
    35_000,
  );

export type NativeOutputOrigin = 'create' | 'canvas' | 'external';
export type NativeOutputOriginBucket = NativeOutputOrigin | 'unknown';
export type NativeOutputOriginFilter = 'all' | NativeOutputOriginBucket | NativeOutputOriginBucket[];

export interface NativeOutputWorkflowCount {
  workflow_key: string;
  workflow_title: string;
  count: number;
}

export interface NativeOutputAsset {
  id: string;
  filename: string;
  subfolder: string;
  path: string;
  mime: string;
  size: number;
  width?: number | null;
  height?: number | null;
  md5?: string | null;
  modified_at?: string | null;
  created_at?: string | null;
  favorite: boolean;
  imgbed?: ImgBedAssetInfo | null;
  workflow_key?: string | null;
  workflow_title?: string | null;
  origin?: NativeOutputOrigin | null;
  api_key_name?: string | null;
  thumbnail_url: string;
  preview_url?: string | null;
  content_url: string;
  account_id?: string | null;
  account_alias?: string | null;
  storage_state?: 'on_drive' | 'drive_offloaded';
  offloaded_at?: string | null;
  offload_upload_mode?: 'original' | 'stripped' | null;
  encrypted?: boolean;
  readable?: boolean;
  encrypted_status?: string;
  key_id?: string | null;
  encrypted_error?: string | null;
  encrypted_error_code?: string | null;
}

export interface NativeOutputsPage {
  connected: boolean;
  account_id?: string | null;
  account_alias?: string | null;
  items: NativeOutputAsset[];
  total: number;
  total_all: number;
  filtered_total_bytes?: number;
  drive_total_bytes?: number;
  offloaded_count?: number;
  subfolders: string[];
  workflow_counts?: NativeOutputWorkflowCount[];
  origin_counts?: { create: number; canvas: number; external: number; unknown: number };
  has_more: boolean;
  cached_at?: number;
  local_date?: string;
  syncing?: boolean;
  sync_mode?: string;
  message?: string;
}

export function getNativeOutputs({
  refresh = false,
  limit = 48,
  offset = 0,
  mediaType = 'all',
  favorite = 'all',
  imgbed = 'all',
  q = '',
  subfolder = '',
  workflowKey = '',
  origin = 'all',
  storage = 'all',
  sort = 'newest',
  startDate = '',
  endDate = '',
}: {
  refresh?: boolean;
  limit?: number;
  offset?: number;
  mediaType?: 'all' | 'image' | 'video';
  favorite?: 'all' | 'only' | 'unfavorited';
  imgbed?: 'all' | 'only' | 'not_uploaded';
  q?: string;
  subfolder?: string;
  workflowKey?: string;
  origin?: NativeOutputOriginFilter;
  storage?: 'all' | 'on_drive' | 'offloaded';
  sort?: 'newest' | 'largest';
  startDate?: string;
  endDate?: string;
} = {}, signal?: AbortSignal) {
  const query = new URLSearchParams({
    limit: String(limit),
    offset: String(offset),
    media_type: mediaType,
    favorite,
  });
  if (imgbed !== 'all') query.set('imgbed', imgbed);
  if (storage !== 'all') query.set('storage', storage);
  if (sort !== 'newest') query.set('sort', sort);
  if (refresh) query.set('refresh', 'true');
  if (q.trim()) query.set('q', q.trim());
  if (subfolder) query.set('subfolder', subfolder);
  if (workflowKey) query.set('workflow_key', workflowKey);
  if (startDate.trim()) query.set('start_date', startDate.trim());
  if (endDate.trim()) query.set('end_date', endDate.trim());
  if (Array.isArray(origin)) {
    const normalized = Array.from(new Set(origin));
    if (normalized.length > 0 && normalized.length < 4) {
      query.set('origin', normalized.join(','));
    }
  } else if (origin !== 'all') {
    query.set('origin', origin);
  }
  return apiFetch<NativeOutputsPage>(`/api/gpu/native/outputs?${query}`, { cache: 'no-store', signal }, 30000);
}

export interface NativeOutputBackfillResult {
  total_outputs: number;
  png_candidates: number;
  scanned: number;
  skipped_already_scanned: number;
  matched: number;
  unmatched: number;
  errors: number;
  covers_assigned: number;
  assigned_workflows: Array<{
    workflow_key: string;
    workflow_title: string;
    file_id: string;
  }>;
  remaining_without_cover: number;
  has_more: boolean;
  account_id?: string | null;
  account_alias?: string | null;
  storage_state?: 'on_drive' | 'drive_offloaded';
  offloaded_at?: string | null;
  offload_upload_mode?: 'original' | 'stripped' | null;
  encrypted?: boolean;
  readable?: boolean;
  encrypted_status?: string;
  key_id?: string | null;
  encrypted_error?: string | null;
  encrypted_error_code?: string | null;
}

export const backfillNativeOutputAttributions = (body: {
  max_scan?: number;
  force_rescan?: boolean;
  only_missing_covers?: boolean;
  refresh?: boolean;
} = {}) =>
  apiFetch<NativeOutputBackfillResult>('/api/gpu/native/outputs/backfill-attribution', {
    method: 'POST',
    body: JSON.stringify(body),
  }, 120000);

export const favoriteNativeOutput = (fileId: string, favorite: boolean) =>
  apiFetch<NativeOutputAsset>(`/api/gpu/native/outputs/${encodeURIComponent(fileId)}`, {
    method: 'PATCH',
    body: JSON.stringify({ favorite }),
  });

export const deleteNativeOutput = (fileId: string) =>
  apiFetch<{ deleted: boolean; id: string; filename?: string }>(`/api/gpu/native/outputs/${encodeURIComponent(fileId)}`, {
    method: 'DELETE',
  });

export async function fetchNativeOutputBytes(contentUrl: string, signal?: AbortSignal): Promise<Uint8Array> {
  const headers = new Headers();
  const token = sessionToken();
  if (token) headers.set('Authorization', `Bearer ${token}`);
  const response = await fetch(`${API_BASE}${contentUrl}`, { headers, credentials: 'include', signal });
  if (!response.ok) {
    throw new ApiError(`读取原生图片失败（HTTP ${response.status}）`, response.status, 'HTTP_ERROR');
  }
  return new Uint8Array(await response.arrayBuffer());
}

export interface DiscoveredGpuSpec {
  spec: GpuSpecKey;
  discovered_at: number;
}

export interface GpuSpecOrderSettings {
  ordered_specs: GpuSpecKey[];
  discovered_specs: DiscoveredGpuSpec[];
  defaults: GpuSpecKey[];
  updated_at: number | null;
}

export interface GpuSpecDiscoverResult extends GpuSpecOrderSettings {
  newly_discovered: DiscoveredGpuSpec[];
  checked_accounts: number;
  errors: Array<{ account_id: string | null; error: string }>;
}

export const getGpuSpecOrder = (signal?: AbortSignal) => apiFetch<GpuSpecOrderSettings>('/api/gpu/settings/gpu-order', { cache: 'no-store', signal });
export const saveGpuSpecOrder = (orderedSpecs: GpuSpecKey[]) =>
  apiFetch<GpuSpecOrderSettings>('/api/gpu/settings/gpu-order', {
    method: 'PUT',
    body: JSON.stringify({ ordered_specs: orderedSpecs }),
  });
export const resetGpuSpecOrder = () =>
  apiFetch<GpuSpecOrderSettings>('/api/gpu/settings/gpu-order/reset', post({}));
export const discoverGpuSpecs = () =>
  apiFetch<GpuSpecDiscoverResult>('/api/gpu/settings/gpu-order/discover', post({}), 30000);

export interface AllocationRetrySettings {
  enabled: boolean;
  gpu_pool: GpuSpecKey[];
  retry_interval_seconds: number;
  max_retries: number;
  updated_at: number | null;
}

export const getAllocationRetrySettings = (signal?: AbortSignal) =>
  apiFetch<AllocationRetrySettings>('/api/gpu/settings/allocation-retry', { cache: 'no-store', signal });
export const saveAllocationRetrySettings = (body: Omit<AllocationRetrySettings, 'updated_at'>) =>
  apiFetch<AllocationRetrySettings>('/api/gpu/settings/allocation-retry', {
    method: 'PUT',
    body: JSON.stringify(body),
  });

export type ModelDownloadPriority = 'drive_first' | 'external_first';

export interface ModelDownloadPrioritySettings {
  priority: ModelDownloadPriority;
  default: ModelDownloadPriority;
  updated_at: string | null;
  live_synced?: boolean | null;
}

export const MODEL_DOWNLOAD_PRIORITY_EVENT = 'studio:model-download-priority-changed';

export const getModelDownloadPriority = (signal?: AbortSignal) =>
  apiFetch<ModelDownloadPrioritySettings>('/api/gpu/settings/model-download-priority', { cache: 'no-store', signal });

export const saveModelDownloadPriority = async (priority: ModelDownloadPriority) => {
  const saved = await apiFetch<ModelDownloadPrioritySettings>('/api/gpu/settings/model-download-priority', {
    method: 'PUT',
    body: JSON.stringify({ priority }),
  });
  if (typeof window !== 'undefined') {
    window.dispatchEvent(new CustomEvent<ModelDownloadPriority>(MODEL_DOWNLOAD_PRIORITY_EVENT, { detail: saved.priority }));
  }
  return saved;
};

export interface RecoveryConfig {
  enabled: boolean;
  max_rounds: number;
  min_remaining_minutes: number;
  max_job_retries: number;
  backoff_base_seconds: number;
  round_timeout_seconds: number;
  startup_grace_seconds: number;
  max_vps_outage_minutes: number;
  active_keepalive: boolean;
  in_vm_self_heal: boolean;
}

export interface RecoveryModelRestoreProgress {
  job_id?: string | null;
  state?: 'pending' | 'preparing' | 'ready' | 'partial_disk_limit' | 'failed' | 'cancelled' | string | null;
  total: number;
  completed: number;
  failed: number;
  skipped: number;
  partial_disk_limit: boolean;
  updated_at?: number | null;
}

export interface RecoveryHistoryEntry {
  round: number;
  from_instance_id?: string | null;
  to_instance_id?: string | null;
  triggered_at?: number | null;
  recovered_at?: number | null;
  trigger_reason?: string | null;
  outcome?: string | null;
}

export type RecoveryPlanState =
  | 'scheduled'
  | 'dispatching'
  | 'cancelling'
  | 'restoring_env'
  | 'recovered'
  | 'exhausted'
  | 'aborted_fatal'
  | 'aborted_vps_outage'
  | 'cancelled'
  | string;

export interface RecoveryPlan {
  plan_id: string;
  recovery_group_id: string;
  pool: 'native' | 'creation' | string;
  state: RecoveryPlanState;
  account_id?: string | null;
  account_alias_snapshot?: string | null;
  requested_spec?: Record<string, unknown> | null;
  retention_mode?: string | null;
  retain_idle_minutes?: number | null;
  hard_deadline_at?: number | null;
  orig_idle_deadline_at?: number | null;
  was_busy?: boolean;
  rounds_used: number;
  max_rounds: number;
  backoff_attempt: number;
  next_retry_at?: number | null;
  round_started_at?: number | null;
  source_instance_id?: string | null;
  active_job_id?: string | null;
  successor_instance_id?: string | null;
  last_trigger_reason?: string | null;
  last_error_code?: string | null;
  last_error_message?: string | null;
  model_restore?: RecoveryModelRestoreProgress | null;
  wild_models?: string[];
  creation_mode?: 'warmup' | 'retry_job' | string | null;
  workflow_key?: string | null;
  workflow_version?: string | number | null;
  created_at?: number | null;
  updated_at?: number | null;
  cancelled_at?: number | null;
  history?: RecoveryHistoryEntry[];
}

export interface RecoveryStatusResponse {
  config: RecoveryConfig;
  active_plans: RecoveryPlan[];
  recent_plans: RecoveryPlan[];
}

export const getRecoveryStatus = (signal?: AbortSignal) =>
  apiFetch<RecoveryStatusResponse>('/api/gpu/recovery/status', { cache: 'no-store', signal });

export const cancelRecoveryPlan = (planId: string, idempotencyKey?: string) =>
  apiFetch<RecoveryPlan>(`/api/gpu/recovery/${encodeURIComponent(planId)}/cancel`, {
    method: 'POST',
    headers: idempotencyKey ? { 'Idempotency-Key': idempotencyKey } : undefined,
    body: JSON.stringify({}),
  });

export type LocalStorageCleanupAction =
  | 'thumb_cache'
  | 'preview_cache'
  | 'reverse_thumbs'
  | 'llm_thumbs'
  | 'llm_history'
  | 'temp_and_orphans'
  | 'diagnostics'
  | 'unfavorited_outputs'
  | 'uploaded_local_originals';

export interface LocalStorageDiskUsage {
  total_bytes: number;
  used_bytes: number;
  free_bytes: number;
  used_percent: number;
}

export interface LocalStorageCategory {
  key: string;
  label: string;
  description: string;
  bytes: number;
  count: number;
  cleanable: boolean;
}

export interface LocalStorageDatabaseInfo {
  dialect: string;
  supported: boolean;
  filename?: string | null;
  db_bytes: number;
  wal_bytes: number;
  shm_bytes: number;
  total_bytes: number;
  reclaimable_bytes: number;
  page_size: number;
  page_count: number;
  freelist_count: number;
  message?: string | null;
}

export interface LocalStorageOverview {
  scanned_at: number;
  disk: LocalStorageDiskUsage;
  studio_total_bytes: number;
  safe_reclaimable_bytes: number;
  preview_cache_limit_bytes?: number;
  unfavorited_bytes: number;
  unfavorited_count: number;
  uploaded_local_bytes?: number;
  uploaded_local_count?: number;
  uploaded_local_stripped_count?: number;
  offloaded_asset_count?: number;
  pinned_thumb_bytes?: number;
  protected_asset_count: number;
  missing_disk_assets: number;
  categories: LocalStorageCategory[];
  database: LocalStorageDatabaseInfo;
  llm_generations_count?: number;
}

export interface LocalStorageCleanupPreview {
  action: LocalStorageCleanupAction;
  older_than_days: number | null;
  item_count: number;
  reclaimable_bytes: number;
  protected_skipped_count: number;
  favorite_count?: number;
  stripped_only_count?: number;
  samples: Array<{ id?: string; name: string; bytes: number; kind?: string; created_at?: string | null }>;
  warnings: string[];
}

export interface LocalStorageCleanupResult {
  action: LocalStorageCleanupAction;
  deleted_count: number;
  freed_bytes: number;
  skipped_count: number;
  skipped_reasons: string[];
  overview: LocalStorageOverview;
}

export interface SqliteVacuumResult {
  before_bytes: number;
  after_bytes: number;
  freed_bytes: number;
  reclaimable_bytes_after: number;
  overview: LocalStorageOverview;
}

export interface SqliteSnapshotTicket {
  ticket_id: string;
  download_url: string;
  filename: string;
  estimated_bytes: number;
  expires_at: number;
  notice: string;
}

export const getLocalStorageOverview = (signal?: AbortSignal) =>
  apiFetch<LocalStorageOverview>('/api/gpu/storage/local', { cache: 'no-store', signal }, 30000);

export const previewLocalStorageCleanup = (body: {
  action: LocalStorageCleanupAction;
  older_than_days?: number;
}) => apiFetch<LocalStorageCleanupPreview>('/api/gpu/storage/local/cleanup/preview', post(body), 30000);

export const executeLocalStorageCleanup = (body: {
  action: LocalStorageCleanupAction;
  older_than_days?: number;
  confirmed: true;
}) => apiFetch<LocalStorageCleanupResult>('/api/gpu/storage/local/cleanup', post(body), 60000);

export const vacuumLocalSqlite = () =>
  apiFetch<SqliteVacuumResult>('/api/gpu/storage/local/vacuum', post({ confirmed: true }), 60000);

export const createLocalSqliteSnapshot = () =>
  apiFetch<SqliteSnapshotTicket>('/api/gpu/storage/local/snapshot', post({}), 30000);

export type TelegramPriority = 'P0' | 'P1' | 'P2';

export interface TelegramEventCatalogItem {
  key: string;
  priority: TelegramPriority;
  default: boolean;
  label: string;
  description: string;
}

export interface TelegramNotificationSettings {
  enabled: boolean;
  bot_token_configured: boolean;
  bot_token_hint?: string | null;
  chat_id: string;
  message_thread_id?: number | null;
  api_base_url: string;
  events: Record<string, boolean>;
  include_creation_api_success?: boolean;
  expiry_warn_minutes: number;
  daily_report_hour: number;
  drive_low_quota_percent: number;
  updated_at?: number | null;
  catalog: TelegramEventCatalogItem[];
  timezone?: string;
}

export interface TelegramSettingsSaveRequest {
  enabled: boolean;
  bot_token?: string;
  clear_bot_token?: boolean;
  chat_id: string;
  message_thread_id?: number | null;
  api_base_url?: string;
  events: Record<string, boolean>;
  include_creation_api_success?: boolean;
  expiry_warn_minutes: number;
  daily_report_hour: number;
  drive_low_quota_percent: number;
}

export interface TelegramDeliveryItem {
  id: string;
  event_key?: string | null;
  priority?: string | null;
  title?: string | null;
  state: 'pending' | 'sending' | 'sent' | 'failed' | 'skipped' | string;
  attempts: number;
  last_error?: string | null;
  sent_at?: number | null;
  created_at?: string | null;
}

export const getTelegramSettings = () =>
  apiFetch<TelegramNotificationSettings>('/api/settings/telegram', { cache: 'no-store' });

export const saveTelegramSettings = (body: TelegramSettingsSaveRequest) =>
  apiFetch<TelegramNotificationSettings>('/api/settings/telegram', {
    method: 'PUT',
    body: JSON.stringify(body),
  });

export const testTelegramSettings = (body?: {
  bot_token?: string;
  chat_id?: string;
  message_thread_id?: number | null;
  api_base_url?: string;
  events?: Record<string, boolean>;
}) =>
  apiFetch<{ ok: boolean; message_id?: number | null; sent_at: number }>(
    '/api/settings/telegram/test',
    post(body || {}),
    20000,
  );

export const getTelegramDeliveries = (limit = 20) =>
  apiFetch<{ items: TelegramDeliveryItem[] }>(`/api/settings/telegram/deliveries?limit=${limit}`, { cache: 'no-store' });

export interface ImgBedSettings {
  configured: boolean;
  base_url: string;
  api_token_configured: boolean;
  api_token_hint?: string | null;
  default_root_folder: string;
  upload_channel: string;
  channel_name: string;
  server_compress: boolean;
  last_checked?: number | null;
}

export interface ImgBedSettingsSaveRequest {
  disconnect?: boolean;
  base_url?: string;
  api_token?: string;
  clear_api_token?: boolean;
  default_root_folder?: string;
  upload_channel?: string;
  channel_name?: string;
  server_compress?: boolean;
}

export interface ImgBedTestResult {
  ok: boolean;
  base_url: string;
  sample_file_count?: number;
  directory_count?: number;
  checked_at: number;
}

export interface ImgBedBatchItemResult {
  asset_id: string;
  filename: string;
  status: 'uploaded' | 'deleted' | 'skipped' | 'failed';
  url?: string | null;
  folder?: string | null;
  existed?: boolean;
  reason?: string | null;
}

export interface ImgBedBatchUploadResponse<T = GalleryAsset> {
  uploaded_count: number;
  skipped_count: number;
  failed_count: number;
  results: ImgBedBatchItemResult[];
  assets: T[];
}

export interface ImgBedBatchDeleteResponse<T = GalleryAsset> {
  deleted_count: number;
  skipped_count: number;
  failed_count: number;
  results: ImgBedBatchItemResult[];
  assets: T[];
}

export const getImgBedSettings = () =>
  apiFetch<ImgBedSettings>('/api/settings/imgbed', { cache: 'no-store' });

export const saveImgBedSettings = (body: ImgBedSettingsSaveRequest) =>
  apiFetch<ImgBedSettings>('/api/settings/imgbed', {
    method: 'PUT',
    body: JSON.stringify(body),
  });

export const testImgBedSettings = (body?: { base_url?: string; api_token?: string }) =>
  apiFetch<ImgBedTestResult>('/api/settings/imgbed/test', post(body || {}), 25000);

export const getHfReverseSettings = () =>
  apiFetch<HfReverseSettings>('/api/settings/reverse-hf-space', { cache: 'no-store' });

export const saveHfReverseSettings = (body: HfReverseSettingsSaveRequest) =>
  apiFetch<HfReverseSettings>('/api/settings/reverse-hf-space', {
    method: 'PUT',
    body: JSON.stringify(body),
  });

export const testHfReverseSettings = (body?: { space_url?: string; hf_token?: string; clear_token?: boolean }) =>
  apiFetch<HfReverseTestResult>('/api/settings/reverse-hf-space/test', post(body || {}), 30000);

export const uploadAssetToImgBed = (
  assetId: string,
  body: { mode: ImgBedUploadMode; sub_folder: string },
) =>
  apiFetch<{ asset: GalleryAsset }>(
    `/api/assets/${encodeURIComponent(assetId)}/imgbed/upload`,
    post(body),
    90000,
  );

export const moveAssetInImgBed = (
  assetId: string,
  body: { sub_folder: string },
) =>
  apiFetch<{ asset: GalleryAsset; moved: boolean; old_url: string; new_url: string }>(
    `/api/assets/${encodeURIComponent(assetId)}/imgbed/move`,
    post(body),
    45000,
  );

export const deleteAssetFromImgBed = (
  assetId: string,
  opts?: { confirm_data_loss?: boolean; force_unlink?: boolean },
) => {
  const qs = new URLSearchParams();
  if (opts?.confirm_data_loss) qs.set('confirm_data_loss', 'true');
  if (opts?.force_unlink) qs.set('force_unlink', 'true');
  const suffix = qs.toString() ? `?${qs.toString()}` : '';
  return apiFetch<{ asset: GalleryAsset; deleted: boolean; existed: boolean }>(
    `/api/assets/${encodeURIComponent(assetId)}/imgbed${suffix}`,
    { method: 'DELETE' },
    45000,
  );
};

export const pullAssetFromImgBedToLocal = (assetId: string) =>
  apiFetch<{ asset: GalleryAsset; pulled: boolean; already_local?: boolean; restored_bytes?: number }>(
    `/api/assets/${encodeURIComponent(assetId)}/imgbed/pull-local`,
    post({}),
    90000,
  );

export const batchUploadAssetsToImgBed = (body: {
  asset_ids: string[];
  mode: ImgBedUploadMode;
  folder_mode: 'custom';
  sub_folder?: string;
}) =>
  apiFetch<ImgBedBatchUploadResponse>('/api/assets/batch-imgbed-upload', post(body), 300000);

export const batchDeleteAssetsFromImgBed = (body: {
  asset_ids: string[];
  confirm_data_loss?: boolean;
  force_unlink?: boolean;
}) =>
  apiFetch<ImgBedBatchDeleteResponse>('/api/assets/batch-imgbed-delete', post(body), 180000);

export const uploadNativeOutputToImgBed = (
  fileId: string,
  body: { mode: ImgBedUploadMode; sub_folder: string; confirm_plaintext_export?: boolean },
) =>
  apiFetch<{ asset: NativeOutputAsset }>(
    `/api/gpu/native/outputs/${encodeURIComponent(fileId)}/imgbed/upload`,
    post(body),
    90000,
  );

export const moveNativeOutputInImgBed = (
  fileId: string,
  body: { sub_folder: string },
) =>
  apiFetch<{ asset: NativeOutputAsset; moved: boolean; old_url: string; new_url: string }>(
    `/api/gpu/native/outputs/${encodeURIComponent(fileId)}/imgbed/move`,
    post(body),
    45000,
  );

export const deleteNativeOutputFromImgBed = (
  fileId: string,
  opts?: { force_unlink?: boolean },
) => {
  const qs = new URLSearchParams();
  if (opts?.force_unlink) qs.set('force_unlink', 'true');
  const suffix = qs.toString() ? `?${qs.toString()}` : '';
  return apiFetch<{ asset: NativeOutputAsset; deleted: boolean; existed: boolean }>(
    `/api/gpu/native/outputs/${encodeURIComponent(fileId)}/imgbed${suffix}`,
    { method: 'DELETE' },
    45000,
  );
};

export const batchUploadNativeOutputsToImgBed = (body: {
  file_ids: string[];
  mode: ImgBedUploadMode;
  folder_mode: 'custom' | 'by_subfolder';
  sub_folder?: string;
  confirm_plaintext_export?: boolean;
}) =>
  apiFetch<ImgBedBatchUploadResponse<NativeOutputAsset>>(
    '/api/gpu/native/outputs/batch-imgbed-upload',
    post(body),
    300000,
  );

export const batchDeleteNativeOutputsFromImgBed = (body: {
  file_ids: string[];
  force_unlink?: boolean;
}) =>
  apiFetch<ImgBedBatchDeleteResponse<NativeOutputAsset>>(
    '/api/gpu/native/outputs/batch-imgbed-delete',
    post(body),
    180000,
  );

export interface NativeLocalStorageDisk {
  total_bytes: number;
  used_bytes: number;
  free_bytes: number;
  reserve_bytes: number;
  auto_cleanup_enabled: boolean;
  min_free_gb: number;
  min_free_bytes: number;
}

export interface NativeLocalStorageSummary {
  recoverable_models_bytes: number;
  recoverable_models_count: number;
  wild_models_bytes: number;
  wild_models_count: number;
  partial_transfers_bytes: number;
  partial_transfers_count: number;
  comfy_temp_bytes: number;
  comfy_temp_count: number;
  hf_cache_bytes: number;
  hf_cache_count: number;
}

export interface NativeLocalModelItem {
  category: string;
  name: string;
  rel_path?: string;
  size: number;
  last_used_at?: number | null;
  active: boolean;
  drive_backed?: boolean;
  source_backed?: boolean;
}

export interface NativeLocalStorageOverview {
  disk: NativeLocalStorageDisk;
  summary: NativeLocalStorageSummary;
  recoverable_models: NativeLocalModelItem[];
  wild_models: NativeLocalModelItem[];
  comfy_queue_busy: boolean;
  comfy_queue_running: number;
  comfy_queue_pending: number;
  comfy_queue_known: boolean;
}

export interface NativeLocalStorageCleanupRequest {
  models?: Array<{ category: string; name: string; rel_path?: string; wild?: boolean }>;
  allow_wild?: boolean;
  evict_recoverable_lru?: { target_free_gb?: number; all?: boolean };
  clean_partials?: boolean;
  clean_comfy_temp?: boolean;
  clean_hf_cache?: boolean;
  unload_models_after?: boolean;
}

export interface NativeLocalStorageCleanupResponse {
  deleted_models: Array<{ category: string; name: string; size: number; wild?: boolean }>;
  deleted_models_count: number;
  partials_deleted: number;
  temp_files_deleted: number;
  hf_cache_files_deleted: number;
  freed_bytes_estimated: number;
  disk_free_before: number;
  disk_free_after: number;
  skipped_active: Array<{ category: string; name: string; reason: string }>;
  unloaded_models: boolean;
  warnings: string[];
  storage: NativeLocalStorageOverview;
}

export const getNativeLocalStorage = (signal?: AbortSignal) =>
  apiFetch<NativeLocalStorageOverview>(
    '/api/gpu/native/storage',
    { cache: 'no-store', signal },
    35000,
  );

export const cleanupNativeLocalStorage = (body: NativeLocalStorageCleanupRequest) =>
  apiFetch<NativeLocalStorageCleanupResponse>(
    '/api/gpu/native/storage/cleanup',
    post(body),
    65000,
  );
