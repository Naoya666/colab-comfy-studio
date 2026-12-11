import { useMemo, useState } from 'react';
import { AlertTriangle, HardDrive, RotateCcw, Search, X } from 'lucide-react';
import type { LibraryModel } from '../lib/model-library';
import type { TrainArchCatalogEntry, TrainBaseModelComponent } from '../lib/train-api';
import { formatBytesCompact } from '../lib/train-studio-helpers';
import styles from './TrainStudio.module.css';

const PRESET_ARCHES = ['anima', 'krea2', 'moss'] as const;

type LibraryFilterKey = 'all' | 'dit' | 'text_encoder' | 'vae' | 'lora';

const LIBRARY_FILTERS: ReadonlyArray<{ key: LibraryFilterKey; label: string }> = [
  { key: 'all', label: '全部' },
  { key: 'dit', label: 'DiT / 底模' },
  { key: 'text_encoder', label: '文本编码器' },
  { key: 'vae', label: 'VAE' },
  { key: 'lora', label: 'LoRA' },
];

const ROLE_EXPECTED_TYPES: Record<string, string[]> = {
  dit: ['diffusion_models', 'checkpoints', 'unet'],
  preview_dit: ['diffusion_models', 'checkpoints', 'unet'],
  text_encoder: ['text_encoders', 'clip'],
  vae: ['vae'],
  speed_lora: ['loras'],
};

function matchesFilter(model: LibraryModel, filter: LibraryFilterKey): boolean {
  if (filter === 'all') return true;
  const mt = String(model.model_type || '').toLowerCase();
  if (filter === 'dit') return ['diffusion_models', 'checkpoints', 'unet'].includes(mt);
  if (filter === 'text_encoder') return ['text_encoders', 'clip'].includes(mt);
  if (filter === 'vae') return mt === 'vae';
  if (filter === 'lora') return mt === 'loras';
  return true;
}

function modelTypeLabel(modelType: string | undefined): string {
  switch (String(modelType || '').toLowerCase()) {
    case 'diffusion_models':
    case 'unet':
      return 'DiT';
    case 'checkpoints':
      return '底模';
    case 'text_encoders':
    case 'clip':
      return '文本编码器';
    case 'vae':
      return 'VAE';
    case 'loras':
      return 'LoRA';
    default:
      return modelType || '模型';
  }
}

function modelSizeBytes(model: LibraryModel): number | null {
  const sz = model.size ?? model.expected_size;
  return typeof sz === 'number' && Number.isFinite(sz) && sz > 0 ? sz : null;
}

function modelOptionText(model: LibraryModel): string {
  const name = model.display_name || model.filename;
  const filePart = model.display_name && model.display_name !== model.filename ? ` (${model.filename})` : '';
  const size = modelSizeBytes(model);
  const src = model.drive_file_id ? 'Drive' : '外链';
  return `${name}${filePart}${size ? ` · ${formatBytesCompact(size)}` : ''} · ${src}`;
}

function BaseModelSlotCard({
  role,
  comp,
  libraryModels,
  overrideModelId,
  onOverrideChange,
  optionalToggle,
}: {
  role: string;
  comp: TrainBaseModelComponent;
  libraryModels: LibraryModel[];
  overrideModelId: string;
  onOverrideChange?: (modelId: string | null) => void;
  optionalToggle?: {
    isOptionalOffByDefault: boolean;
    enabled: boolean;
    onToggle: () => void;
  };
}) {
  const inDrive = Boolean(comp.in_drive || comp.drive_ready || comp.resolved_source === 'drive_library');
  const isOverride = Boolean(overrideModelId || comp.is_override);
  const expectedTypes = ROLE_EXPECTED_TYPES[role] || [];

  const { matchedModels, otherModels } = useMemo(() => {
    const matched: LibraryModel[] = [];
    const others: LibraryModel[] = [];
    for (const m of libraryModels) {
      const mt = String(m.model_type || '').toLowerCase();
      if (expectedTypes.includes(mt)) matched.push(m);
      else others.push(m);
    }
    return { matchedModels: matched, otherModels: others };
  }, [libraryModels, expectedTypes]);

  const disabledOpacity = optionalToggle && !optionalToggle.enabled ? { opacity: 0.65 } : undefined;
  const defaultName = comp.default_filename || comp.filename;

  return (
    <div className={styles.baseModelCell} style={disabledOpacity}>
      <div className={styles.baseModelHead}>
        <strong className={styles.baseModelLabel}>{comp.default_label || comp.label || role}</strong>
        <div className={styles.baseModelBadges}>
          {isOverride && <span className="pill solid">已自定义</span>}
          <span className="pill">
            {optionalToggle?.isOptionalOffByDefault
              ? (optionalToggle.enabled ? '已选附加 · ' : '可选未挂 · ')
              : (comp.optional ? '预览加速 · ' : '')}
            {inDrive ? 'Drive 就绪' : '外链直拉'}
          </span>
        </div>
      </div>

      <div className={styles.baseModelMetaRow}>
        <span className={styles.baseModelFilename} title={comp.filename}>
          {comp.filename}
          {comp.approx_gb ? ` · ~${comp.approx_gb} GB` : ''}
        </span>
        {optionalToggle?.isOptionalOffByDefault && (
          <button
            type="button"
            className="button ghost small"
            onClick={optionalToggle.onToggle}
          >
            {optionalToggle.enabled ? '取消挂载' : '挂载预览'}
          </button>
        )}
      </div>

      {onOverrideChange && (
        <div className={styles.baseModelOverrideRow}>
          <select
            aria-label={`${comp.default_label || comp.label || role} 槽位模型选择`}
            value={overrideModelId}
            onChange={(e) => onOverrideChange(e.target.value || null)}
          >
            <option value="">默认预设（{defaultName}）</option>
            {matchedModels.length > 0 && (
              <optgroup label="模型库 · 推荐同类组件">
                {matchedModels.map((m) => (
                  <option key={m.id} value={m.id}>{modelOptionText(m)}</option>
                ))}
              </optgroup>
            )}
            {otherModels.length > 0 && (
              <optgroup label="模型库 · 其他模型">
                {otherModels.map((m) => (
                  <option key={m.id} value={m.id}>
                    [{modelTypeLabel(m.model_type)}] {modelOptionText(m)}
                  </option>
                ))}
              </optgroup>
            )}
          </select>
          {overrideModelId && (
            <button
              type="button"
              className="button ghost small"
              title="恢复官方预设组件"
              onClick={() => onOverrideChange(null)}
            >
              <RotateCcw size={12} aria-hidden />
              恢复预设
            </button>
          )}
        </div>
      )}
    </div>
  );
}

export interface LightTrainBaseModelPickerProps {
  arch: string;
  components: Array<[string, TrainBaseModelComponent]>;
  libraryModels: LibraryModel[];
  overrides: Record<string, string>;
  onOverrideChange: (role: string, modelId: string | null) => void;
  bindingMode: '' | 'remote_only' | 'import_drive';
  onBindPreset: (mode: 'remote_only' | 'import_drive') => void;
}

export function LightTrainBaseModelPicker({
  arch,
  components,
  libraryModels,
  overrides,
  onOverrideChange,
  bindingMode,
  onBindPreset,
}: LightTrainBaseModelPickerProps) {
  if (components.length === 0) return null;
  const totalGb = components.reduce((acc, [, c]) => acc + Number(c.approx_gb || 0), 0);
  const overrideCount = Object.values(overrides).filter(Boolean).length;

  return (
    <div className={styles.baseModelSection}>
      <div className={styles.presetHeaderBar}>
        <span className="small muted">
          当前架构（{arch.toUpperCase()}）训练底模预设 · 预计本地 SSD 约 <strong>{totalGb.toFixed(1)} GB</strong>
          {overrideCount > 0 ? ` · 已自定义 ${overrideCount} 个槽位` : ''}
        </span>
        <div className={styles.presetHeaderActions}>
          <button
            type="button"
            className="button ghost small"
            disabled={Boolean(bindingMode)}
            onClick={() => onBindPreset('remote_only')}
          >
            {bindingMode === 'remote_only' ? '绑定中…' : '一键绑定外链到模型库'}
          </button>
          <button
            type="button"
            className="button ghost small"
            disabled={Boolean(bindingMode)}
            onClick={() => onBindPreset('import_drive')}
          >
            {bindingMode === 'import_drive' ? '入队中…' : '可选缓存至 Drive'}
          </button>
        </div>
      </div>

      <div className={styles.baseModelGrid}>
        {components.map(([role, comp]) => (
          <BaseModelSlotCard
            key={role}
            role={role}
            comp={comp}
            libraryModels={libraryModels}
            overrideModelId={overrides[role] || ''}
            onOverrideChange={(modelId) => onOverrideChange(role, modelId)}
          />
        ))}
      </div>
    </div>
  );
}

export interface FizgigBaseModelPickerProps {
  archList: string[];
  onToggleArch: (arch: string) => void;
  catalogMap: Record<string, TrainArchCatalogEntry>;
  mountedBaseModels?: Record<string, Record<string, TrainBaseModelComponent>>;
  baseModelWarnings?: string[];
  libraryModels: LibraryModel[];
  overridesByArch: Record<string, Record<string, string>>;
  onOverrideChange: (arch: string, role: string, modelId: string | null) => void;
  includeOptionalRoles: string[];
  onToggleOptionalRole: (key: string) => void;
  bindingArchKey: string;
  onBindArchPreset: (arch: string, mode: 'remote_only' | 'import_drive') => void;
  extraModelIds: string[];
  onToggleExtraModel: (modelId: string) => void;
  downloadPriority: 'external_first' | 'drive_first';
  onDownloadPriorityChange: (priority: 'external_first' | 'drive_first') => void;
}

export function FizgigBaseModelPicker({
  archList,
  onToggleArch,
  catalogMap,
  mountedBaseModels,
  baseModelWarnings = [],
  libraryModels,
  overridesByArch,
  onOverrideChange,
  includeOptionalRoles,
  onToggleOptionalRole,
  bindingArchKey,
  onBindArchPreset,
  extraModelIds,
  onToggleExtraModel,
  downloadPriority,
  onDownloadPriorityChange,
}: FizgigBaseModelPickerProps) {
  const [filter, setFilter] = useState<LibraryFilterKey>('all');
  const [search, setSearch] = useState('');

  const readyLibraryModels = useMemo(
    () => libraryModels.filter((m) => m.state === 'ready' || m.state === 'remote_only'),
    [libraryModels],
  );

  const selectedExtraModels = useMemo(() => {
    const byId = new Map(readyLibraryModels.map((m) => [m.id, m]));
    return extraModelIds
      .map((id) => byId.get(id))
      .filter((m): m is LibraryModel => Boolean(m));
  }, [readyLibraryModels, extraModelIds]);

  const filteredModels = useMemo(() => {
    const q = search.trim().toLowerCase();
    return readyLibraryModels.filter((m) => {
      if (!matchesFilter(m, filter)) return false;
      if (!q) return true;
      return (
        String(m.display_name || '').toLowerCase().includes(q)
        || String(m.filename || '').toLowerCase().includes(q)
        || String(m.architecture || '').toLowerCase().includes(q)
      );
    });
  }, [readyLibraryModels, filter, search]);

  const extraTotalGb = useMemo(() => {
    let bytes = 0;
    for (const m of selectedExtraModels) {
      bytes += modelSizeBytes(m) || 0;
    }
    return bytes > 0 ? bytes / (1024 ** 3) : 0;
  }, [selectedExtraModels]);

  return (
    <div className={styles.mountBlock}>
      <div className={styles.mountBlockHeaderRow}>
        <div className={styles.mountBlockTitle}>
          <HardDrive size={14} aria-hidden />
          <strong>1. 底模与模型库挂载（支持预设替换，也可取消全部预设自由挂载）</strong>
        </div>
        <select
          aria-label="底模获取策略"
          className={styles.compactInlineSelect}
          value={downloadPriority}
          onChange={(e) => onDownloadPriorityChange(e.target.value as 'external_first' | 'drive_first')}
        >
          <option value="external_first">外链直拉优先（推荐）</option>
          <option value="drive_first">优先复用 Drive 缓存</option>
        </select>
      </div>

      <div className={styles.chipRow}>
        {PRESET_ARCHES.map((arch) => {
          const active = archList.includes(arch);
          const entry = catalogMap[arch];
          return (
            <button
              key={arch}
              type="button"
              className={styles.toggleChip}
              data-active={active ? 'true' : undefined}
              onClick={() => onToggleArch(arch)}
            >
              {entry?.label || arch.toUpperCase()}
              <span className="muted small"> · ≥{entry?.min_vram_gb ?? (arch === 'anima' ? 15 : 24)}G</span>
            </button>
          );
        })}
      </div>

      {archList.length === 0 && (
        <p className="muted small" style={{ margin: 0 }}>
          已取消全部内置预设（自定义模式）。可在下方自由选择模型库模型挂载到 <code>/content/ai-studio/fizgig/models/</code>，或在进入 Fizgig 后手动加载。
        </p>
      )}

      {baseModelWarnings.length > 0 && (
        <div className={styles.warnBanner} role="status">
          <AlertTriangle size={15} aria-hidden style={{ flexShrink: 0, marginTop: 2 }} />
          <div style={{ display: 'flex', flexDirection: 'column', gap: 2, minWidth: 0 }}>
            {baseModelWarnings.map((w, idx) => (
              <span key={idx}>{w}</span>
            ))}
          </div>
        </div>
      )}

      {archList.map((arch) => {
        const entry = catalogMap[arch];
        const comps = mountedBaseModels?.[arch] || entry?.components || {};
        const compEntries = Object.entries(comps);
        if (compEntries.length === 0) return null;
        const archOverrides = overridesByArch[arch] || {};
        return (
          <div key={arch} className={styles.presetArchCard}>
            <div className={styles.presetHeaderBar}>
              <strong className="small">{entry?.label || arch.toUpperCase()} 预设组件（可按槽位替换为模型库模型）</strong>
              <div className={styles.presetHeaderActions}>
                <button
                  type="button"
                  className="button ghost small"
                  disabled={Boolean(bindingArchKey)}
                  onClick={() => onBindArchPreset(arch, 'remote_only')}
                >
                  {bindingArchKey === `${arch}:remote_only` ? '绑定中…' : '一键绑定外链（不占 Drive）'}
                </button>
                <button
                  type="button"
                  className="button ghost small"
                  disabled={Boolean(bindingArchKey)}
                  onClick={() => onBindArchPreset(arch, 'import_drive')}
                >
                  {bindingArchKey === `${arch}:import_drive` ? '入队中…' : '可选缓存至 Drive'}
                </button>
              </div>
            </div>

            <div className={styles.baseModelGrid}>
              {compEntries.map(([role, comp]) => {
                const optKey = `${arch}:${role}`;
                const isOptionalOffByDefault = Boolean(comp.optional && !comp.default_enabled_native);
                const enabled = !isOptionalOffByDefault || includeOptionalRoles.includes(optKey);
                return (
                  <BaseModelSlotCard
                    key={role}
                    role={role}
                    comp={comp}
                    libraryModels={readyLibraryModels}
                    overrideModelId={archOverrides[role] || ''}
                    onOverrideChange={(modelId) => onOverrideChange(arch, role, modelId)}
                    optionalToggle={{
                      isOptionalOffByDefault,
                      enabled,
                      onToggle: () => onToggleOptionalRole(optKey),
                    }}
                  />
                );
              })}
            </div>
          </div>
        );
      })}

      {/* Level 2: Free-form Model Library Mount */}
      <details className={styles.freeMountDetails} open={archList.length === 0 || extraModelIds.length > 0}>
        <summary className={styles.freeMountSummary}>
          <span>
            从模型库自由挂载其他模型（已选 <strong>{extraModelIds.length}</strong> / 12
            {extraTotalGb > 0 ? ` · 约 ${extraTotalGb.toFixed(1)} GB` : ''}）
          </span>
          <span className="muted small">挂载目录 /content/ai-studio/fizgig/models/</span>
        </summary>

        <div className={styles.freeMountBody}>
          {selectedExtraModels.length > 0 && (
            <div className={styles.chipRow}>
              {selectedExtraModels.map((m) => (
                <button
                  key={m.id}
                  type="button"
                  className={styles.toggleChip}
                  data-active="true"
                  onClick={() => onToggleExtraModel(m.id)}
                  title="点击移除挂载"
                >
                  <span className={styles.chipTextClamp}>{m.display_name || m.filename}</span>
                  <X size={12} aria-hidden />
                </button>
              ))}
            </div>
          )}

          <div className={styles.freeMountToolbar}>
            <div className={styles.chipGroup}>
              {LIBRARY_FILTERS.map((f) => (
                <button
                  key={f.key}
                  type="button"
                  className={`${styles.chip} ${filter === f.key ? styles.chipActive : ''}`}
                  onClick={() => setFilter(f.key)}
                >
                  {f.label}
                </button>
              ))}
            </div>
            <div className={styles.freeMountSearch}>
              <Search size={13} aria-hidden className="muted" />
              <input
                type="text"
                value={search}
                onChange={(e) => setSearch(e.target.value)}
                placeholder="筛选文件名或架构…"
                aria-label="筛选模型库模型"
              />
            </div>
          </div>

          {filteredModels.length === 0 ? (
            <p className="muted small" style={{ margin: 0 }}>
              {readyLibraryModels.length === 0
                ? '模型库暂无就绪或仅外链模型，可前往「资产 → 模型库」添加。'
                : '没有匹配的模型，请调整分类或搜索关键词。'}
            </p>
          ) : (
            <div className={styles.freeMountList}>
              {filteredModels.slice(0, 40).map((m) => {
                const selected = extraModelIds.includes(m.id);
                const size = modelSizeBytes(m);
                const disabled = !selected && extraModelIds.length >= 12;
                return (
                  <label
                    key={m.id}
                    className={styles.freeMountItem}
                    data-selected={selected ? 'true' : undefined}
                  >
                    <input
                      type="checkbox"
                      checked={selected}
                      disabled={disabled}
                      onChange={() => onToggleExtraModel(m.id)}
                    />
                    <div className={styles.freeMountItemInfo}>
                      <div className={styles.freeMountItemTitle}>
                        <strong>{m.display_name || m.filename}</strong>
                        <span className="pill">{modelTypeLabel(m.model_type)}</span>
                        <span className="pill">{m.drive_file_id ? 'Drive' : '外链'}</span>
                      </div>
                      <span className={styles.baseModelFilename}>
                        {m.filename}{size ? ` · ${formatBytesCompact(size)}` : ''}
                      </span>
                    </div>
                  </label>
                );
              })}
            </div>
          )}
        </div>
      </details>
    </div>
  );
}
