import { useEffect, useMemo, useState } from 'react';
import {
  Check,
  ChevronDown,
  ChevronUp,
  Cpu,
  Download,
  ExternalLink,
  Layers,
  Loader2,
  Play,
  RefreshCw,
  Sparkles,
  X,
} from 'lucide-react';
import { apiMessage } from '../lib/gpu-api';
import { useBodyScrollLock } from '../lib/modal-scroll-lock';
import {
  importNativePreset,
  listNativePresets,
  nativeCoverInitial,
  nativeCoverTone,
  type BuiltinNativePreset,
} from '../lib/native-workflows-api';
import orgStyles from './WorkflowOrganizer.module.css';
import styles from '../gpu.module.css';

type CategoryFilter = 'all' | 'image' | 'video' | 'upscale';

export function NativePresetLibraryModal({
  adminRole,
  canWrite,
  onClose,
  onImported,
  onOpenInCreate,
  onToast,
}: {
  adminRole: boolean;
  canWrite: boolean;
  onClose: () => void;
  onImported: (result?: { source: 'comfy' | 'warmup'; path: string; presetId: string }) => void | Promise<void>;
  onOpenInCreate?: (ref: { source: 'comfy' | 'warmup'; path: string }) => void;
  onToast: (message: string, tone?: 'info' | 'success' | 'error') => void;
}) {
  useBodyScrollLock(true);

  const [presets, setPresets] = useState<BuiltinNativePreset[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');
  const [categoryFilter, setCategoryFilter] = useState<CategoryFilter>('all');
  const [expandedModelsId, setExpandedModelsId] = useState<string | null>(null);
  const [importingId, setImportingId] = useState<string | null>(null);
  const [batchImporting, setBatchImporting] = useState(false);

  async function load(signal?: AbortSignal) {
    setLoading(true);
    setError('');
    try {
      const res = await listNativePresets(signal);
      setPresets(res.presets || []);
    } catch (cause) {
      if (signal?.aborted) return;
      setError(apiMessage(cause));
    } finally {
      if (!signal?.aborted) setLoading(false);
    }
  }

  useEffect(() => {
    const controller = new AbortController();
    void load(controller.signal);
    return () => controller.abort();
  }, []);

  const filtered = useMemo(() => {
    if (categoryFilter === 'all') return presets;
    return presets.filter((p) => p.category === categoryFilter);
  }, [presets, categoryFilter]);

  const corePresets = useMemo(() => filtered.filter((p) => p.tier === 'core'), [filtered]);
  const advancedPresets = useMemo(() => filtered.filter((p) => p.tier === 'advanced'), [filtered]);
  const missingCorePresets = useMemo(
    () => presets.filter((p) => p.tier === 'core' && !p.installed),
    [presets],
  );

  async function handleImportOne(
    preset: BuiltinNativePreset,
    opts?: { overwrite?: boolean; openAfter?: boolean },
  ) {
    if (!adminRole || !canWrite || importingId || batchImporting) return;
    setImportingId(preset.id);
    setError('');
    try {
      const res = await importNativePreset(preset.id, {
        overwrite: Boolean(opts?.overwrite || preset.installed),
      });
      setPresets((prev) =>
        prev.map((item) =>
          item.id === preset.id
            ? {
                ...item,
                installed: true,
                installed_source: res.source,
                installed_path: res.path,
              }
            : item,
        ),
      );
      await onImported({ source: res.source, path: res.path, presetId: preset.id });
      onToast(
        `已导入预设工作流「${preset.title}」${res.bound_api_path ? '（已自动绑定可执行 API）' : ''}`,
        'success',
      );
      if (opts?.openAfter && onOpenInCreate) {
        onOpenInCreate({ source: res.source, path: res.path });
        onClose();
      }
    } catch (cause) {
      const msg = apiMessage(cause);
      setError(msg);
      onToast(msg, 'error');
    } finally {
      setImportingId(null);
    }
  }

  async function handleImportAllCore() {
    if (!adminRole || !canWrite || importingId || batchImporting || !missingCorePresets.length) return;
    setBatchImporting(true);
    setError('');
    let okCount = 0;
    let firstError = '';
    for (const preset of missingCorePresets) {
      setImportingId(preset.id);
      try {
        const res = await importNativePreset(preset.id, { overwrite: false });
        okCount += 1;
        setPresets((prev) =>
          prev.map((item) =>
            item.id === preset.id
              ? {
                  ...item,
                  installed: true,
                  installed_source: res.source,
                  installed_path: res.path,
                }
              : item,
          ),
        );
      } catch (cause) {
        if (!firstError) firstError = `${preset.title}：${apiMessage(cause)}`;
      }
    }
    setImportingId(null);
    setBatchImporting(false);
    if (okCount > 0) {
      await onImported();
      onToast(
        firstError
          ? `已导入 ${okCount} 套核心预设（部分失败：${firstError}）`
          : `已一键导入全部 ${okCount} 套核心预设工作流`,
        firstError ? 'info' : 'success',
      );
    } else if (firstError) {
      setError(firstError);
      onToast(firstError, 'error');
    }
  }

  function renderPresetCard(preset: BuiltinNativePreset) {
    const busy = importingId === preset.id;
    const tone = nativeCoverTone(preset.category_label, preset.id);
    const initial = nativeCoverInitial(preset.title, preset.category_label);
    const expanded = expandedModelsId === preset.id;

    return (
      <article
        key={preset.id}
        className={orgStyles.wfTile}
        data-on={preset.installed}
        style={{ padding: 12 }}
      >
        <div style={{ display: 'flex', gap: 12, alignItems: 'flex-start' }}>
          <div className={`${orgStyles.coverBox} ${orgStyles.coverBoxSm}`} style={{ flex: 'none' }}>
            <div className={orgStyles.coverFallback} data-tone={tone}>{initial}</div>
          </div>

          <div style={{ flex: '1 1 auto', minWidth: 0, display: 'grid', gap: 5 }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: 6, flexWrap: 'wrap' }}>
              <strong style={{ fontSize: '0.92rem' }}>{preset.title}</strong>
              <span className={orgStyles.miniBadge} data-tone={preset.tier === 'core' ? 'active' : undefined}>
                {preset.tier === 'core' ? '核心' : '进阶'}
              </span>
              <span className={orgStyles.miniBadge}>
                <Cpu size={10} aria-hidden />
                {preset.recommended_gpu}
              </span>
              <span className={orgStyles.miniBadge}>0 插件</span>
              {preset.installed && (
                <span className={orgStyles.miniBadge} data-tone="active">
                  <Check size={10} aria-hidden />
                  已导入
                </span>
              )}
            </div>

            <div className="small" style={{ color: 'var(--text)' }}>{preset.subtitle}</div>
            <div className="small muted">{preset.description}</div>

            <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap', marginTop: 2 }}>
              <span className="small muted">
                {preset.node_count} 节点 · {preset.model_count} 个模型（约 {preset.total_approx_gb} GB）
              </span>
              <button
                type="button"
                className="button ghost small"
                style={{ padding: '2px 6px', fontSize: '0.78rem' }}
                onClick={() => setExpandedModelsId(expanded ? null : preset.id)}
              >
                {expanded ? <ChevronUp size={12} aria-hidden /> : <ChevronDown size={12} aria-hidden />}
                {expanded ? '收起模型清单' : '查看模型与外链'}
              </button>
            </div>

            {expanded && (
              <div
                style={{
                  marginTop: 4,
                  padding: '8px 10px',
                  borderRadius: 8,
                  background: 'var(--surface-2, rgba(255,255,255,0.03))',
                  border: '1px solid var(--border)',
                  display: 'grid',
                  gap: 6,
                }}
              >
                {preset.models.map((m) => (
                  <div
                    key={`${m.category}/${m.name}`}
                    style={{
                      display: 'flex',
                      alignItems: 'center',
                      justifyContent: 'space-between',
                      gap: 8,
                      fontSize: '0.78rem',
                      flexWrap: 'wrap',
                    }}
                  >
                    <span style={{ fontFamily: 'ui-monospace, monospace', wordBreak: 'break-all' }}>
                      {m.category}/{m.name}
                    </span>
                    <span className="muted" style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}>
                      <span>{m.approx_gb > 0 ? `${m.approx_gb} GB` : ''}</span>
                      {m.url && (
                        <a
                          href={m.url}
                          target="_blank"
                          rel="noreferrer"
                          title="打开 HuggingFace 模型直链"
                          style={{ display: 'inline-flex', alignItems: 'center', gap: 2 }}
                        >
                          HF
                          <ExternalLink size={11} aria-hidden />
                        </a>
                      )}
                    </span>
                  </div>
                ))}
              </div>
            )}

            <div className="actions" style={{ gap: 6, marginTop: 4, flexWrap: 'wrap' }}>
              {preset.installed && onOpenInCreate && preset.installed_source && preset.installed_path && (
                <button
                  type="button"
                  className="button small"
                  disabled={busy || batchImporting}
                  onClick={() => {
                    onOpenInCreate({
                      source: preset.installed_source!,
                      path: preset.installed_path!,
                    });
                    onClose();
                  }}
                >
                  <Play size={13} aria-hidden />
                  去创作
                </button>
              )}
              {!preset.installed && onOpenInCreate && (
                <button
                  type="button"
                  className="button small"
                  disabled={!adminRole || !canWrite || busy || batchImporting}
                  onClick={() => void handleImportOne(preset, { openAfter: true })}
                >
                  {busy ? (
                    <Loader2 size={13} className={styles.spin} aria-hidden />
                  ) : (
                    <Sparkles size={13} aria-hidden />
                  )}
                  {busy ? '导入中…' : '导入并创作'}
                </button>
              )}
              <button
                type="button"
                className={`button small ${preset.installed || onOpenInCreate ? 'secondary' : ''}`}
                disabled={!adminRole || !canWrite || busy || batchImporting}
                title={!adminRole ? '仅管理员可导入工作流' : !canWrite ? '请先连接 Google Drive 或启动原生实例' : undefined}
                onClick={() => void handleImportOne(preset, { overwrite: preset.installed })}
              >
                {busy ? (
                  <Loader2 size={13} className={styles.spin} aria-hidden />
                ) : (
                  <Download size={13} aria-hidden />
                )}
                {busy ? '导入中…' : preset.installed ? '覆盖更新' : '一键导入'}
              </button>
            </div>
          </div>
        </div>
      </article>
    );
  }

  return (
    <div className={styles.dialogBackdrop} role="presentation" onClick={onClose}>
      <section
        className={orgStyles.pickerDialog}
        style={{ maxWidth: 860 }}
        role="dialog"
        aria-modal="true"
        aria-label="内置预设工作流库"
        onClick={(e) => e.stopPropagation()}
      >
        <div className={orgStyles.pickerHead}>
          <div className={orgStyles.pickerHeadTitle}>
            <h2 style={{ display: 'inline-flex', alignItems: 'center', gap: 8 }}>
              <Layers size={18} aria-hidden />
              内置预设工作流库（核心 8 套 + 进阶 3 套）
            </h2>
            <span className="muted small">
              全部基于 ComfyUI v0.46 原生核心节点（0 插件）；首次使用即使 Drive 未入库模型，也会自动从公开 HF 外链直下到 Colab 本地运行。
            </span>
          </div>
          <button type="button" className="iconButton" aria-label="关闭" onClick={onClose}>
            <X size={16} aria-hidden />
          </button>
        </div>

        <div
          style={{
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'space-between',
            gap: 8,
            flexWrap: 'wrap',
            padding: '0 0 10px',
            borderBottom: '1px solid var(--border)',
          }}
        >
          <div className="actions" style={{ gap: 6, flexWrap: 'wrap' }}>
            {(
              [
                ['all', `全部 (${presets.length})`],
                ['image', `文生图 / 图生图 (${presets.filter((p) => p.category === 'image').length})`],
                ['video', `视频生成 (${presets.filter((p) => p.category === 'video').length})`],
                ['upscale', `超分精修 (${presets.filter((p) => p.category === 'upscale').length})`],
              ] as [CategoryFilter, string][]
            ).map(([key, text]) => (
              <button
                key={key}
                type="button"
                className={`button small ${categoryFilter === key ? '' : 'secondary'}`}
                onClick={() => setCategoryFilter(key)}
              >
                {text}
              </button>
            ))}
          </div>

          <div className="actions" style={{ gap: 6 }}>
            {missingCorePresets.length > 0 && (
              <button
                type="button"
                className="button small"
                disabled={!adminRole || !canWrite || batchImporting || Boolean(importingId)}
                onClick={() => void handleImportAllCore()}
              >
                {batchImporting ? (
                  <Loader2 size={13} className={styles.spin} aria-hidden />
                ) : (
                  <Download size={13} aria-hidden />
                )}
                {batchImporting
                  ? '批量导入中…'
                  : `一键导入核心预设 (${missingCorePresets.length})`}
              </button>
            )}
            <button
              type="button"
              className="button ghost small"
              disabled={loading || batchImporting}
              title="刷新预设状态"
              onClick={() => void load()}
            >
              <RefreshCw size={13} className={loading ? styles.spin : undefined} aria-hidden />
            </button>
          </div>
        </div>

        {error && (
          <div className="errorBanner" style={{ marginTop: 10 }}>
            {error}
          </div>
        )}

        <div style={{ overflowY: 'auto', flex: '1 1 auto', display: 'grid', gap: 16, paddingTop: 12 }}>
          {loading ? (
            <div style={{ padding: 28, textAlign: 'center' }} className="muted small">
              <Loader2 size={18} className={styles.spin} aria-hidden /> 正在加载内置预设工作流…
            </div>
          ) : (
            <>
              {corePresets.length > 0 && (
                <section style={{ display: 'grid', gap: 10 }}>
                  <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between' }}>
                    <strong style={{ fontSize: '0.86rem' }}>核心开箱预设（{corePresets.length}）</strong>
                    <span className="small muted">覆盖文生图、视频生成与超分修复，零插件稳定可用</span>
                  </div>
                  <div style={{ display: 'grid', gap: 10 }}>
                    {corePresets.map(renderPresetCard)}
                  </div>
                </section>
              )}

              {advancedPresets.length > 0 && (
                <section style={{ display: 'grid', gap: 10 }}>
                  <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between' }}>
                    <strong style={{ fontSize: '0.86rem' }}>进阶可选预设（{advancedPresets.length}）</strong>
                    <span className="small muted">复用核心底模，支持 AI 精修、图生图重绘与 20 步高画质视频</span>
                  </div>
                  <div style={{ display: 'grid', gap: 10 }}>
                    {advancedPresets.map(renderPresetCard)}
                  </div>
                </section>
              )}
            </>
          )}
        </div>
      </section>
    </div>
  );
}
