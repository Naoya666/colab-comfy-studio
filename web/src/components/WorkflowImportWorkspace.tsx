import { useEffect, useRef, useState } from 'react';
import { AlertTriangle, RefreshCw, Upload, X } from 'lucide-react';
import { ApiError, apiMessage, fetchWorkflowFromUrl, type WorkflowVersionConflictDetail } from '../lib/gpu-api';
import {
  formatClipboardWorkflowImageError,
  isGenericClipboardFilename,
  isImageFile,
  isPngFile,
  type FileDropSource,
} from '../lib/clipboard-paste';
import type { PendingWorkflowDependencyInspect } from '../lib/model-library';
import {
  extractPlainComfyWorkflow,
  extractPng,
  MAX_IMAGE,
  parseWorkflowJson,
  type ExtractedWorkflow,
} from '../lib/png-workflow';
import {
  applyBundleIdentityOverride,
  classifyWorkflowJson,
  isValidSemver,
  isValidWorkflowKey,
  parseWorkflowVersionConflict,
  validateWorkflowUrlInput,
} from '../lib/workflow-import';
import { WorkflowInspectModal } from './WorkflowInspectModal';
import { WorkflowSourceDropzone } from './WorkflowSourceDropzone';
import styles from '../gpu.module.css';

export type WorkflowImportResult =
  | { ok: true }
  | { ok: false; conflict: WorkflowVersionConflictDetail }
  | { ok: false; error?: string };

interface PendingInspectPreview {
  sourceKind: 'local' | 'remote';
  label: string;
  sourceHost?: string;
  note?: string;
  file?: File;
  remoteThumbUrl?: string;
  result: ExtractedWorkflow;
  canImportDraft: boolean;
  draftUnavailableReason?: string;
}

interface PendingVersionConflict {
  bundle: Record<string, unknown>;
  detail: WorkflowVersionConflictDetail;
  workflowKey: string;
  version: string;
}

const PLAIN_COMFY_PREVIEW_NOTE =
  '普通 ComfyUI 工作流 JSON 不含 Studio manifest / object_info，无法直接导入为创作模式草稿；可在此预览参数、提示词和节点拓扑图，或点击下方「检测缺失模型」前往模型库补齐模型。';

const A1111_PREVIEW_NOTE =
  '检测到 A1111 / Forge 参数图（不含 ComfyUI 节点图），仅供查看与复制提示词和生成参数，无法导入为 Studio 工作流草稿。';

export function WorkflowImportWorkspace({
  open,
  onClose,
  onImport,
  onOpenModelLibrary,
}: {
  open: boolean;
  onClose: () => void;
  onImport: (bundle: string) => Promise<boolean | WorkflowImportResult> | void;
  onOpenModelLibrary?: (handoff?: PendingWorkflowDependencyInspect) => void;
}) {
  const revision = useRef(0);
  const [pending, setPending] = useState<PendingInspectPreview | null>(null);
  const [conflict, setConflict] = useState<PendingVersionConflict | null>(null);
  const [thumbUrl, setThumbUrl] = useState('');
  const [busy, setBusy] = useState(false);
  const [importing, setImporting] = useState(false);
  const [error, setError] = useState('');
  const [plainComfyNotice, setPlainComfyNotice] = useState('');

  useEffect(() => {
    const file = pending?.sourceKind === 'local' ? pending.file : undefined;
    if (!file || (!isPngFile(file) && !pending?.result.image_width)) {
      setThumbUrl('');
      return;
    }
    const next = URL.createObjectURL(file);
    setThumbUrl(next);
    return () => URL.revokeObjectURL(next);
  }, [pending]);

  if (!open) return null;

  function resetPreview() {
    revision.current += 1;
    setPending(null);
    setConflict(null);
    setError('');
    setPlainComfyNotice('');
  }

  async function importBundlePayload(bundle: Record<string, unknown>): Promise<boolean> {
    setImporting(true);
    setError('');
    try {
      const outcome = await onImport(JSON.stringify(bundle));
      if (outcome && typeof outcome === 'object' && 'conflict' in outcome && outcome.conflict) {
        setPending(null);
        setConflict({
          bundle,
          detail: outcome.conflict,
          workflowKey: outcome.conflict.workflow_key,
          version: outcome.conflict.suggested_version,
        });
        setError('');
        return false;
      }
      if (outcome === false || (outcome && typeof outcome === 'object' && outcome.ok === false)) {
        if (outcome && typeof outcome === 'object' && 'error' in outcome && outcome.error) {
          setError(outcome.error);
        }
        return false;
      }
      resetPreview();
      onClose();
      return true;
    } catch (cause) {
      const parsedConflict = parseWorkflowVersionConflict(cause);
      if (parsedConflict) {
        setPending(null);
        setConflict({
          bundle,
          detail: parsedConflict,
          workflowKey: parsedConflict.workflow_key,
          version: parsedConflict.suggested_version,
        });
        setError('');
        return false;
      }
      setError(apiMessage(cause));
      return false;
    } finally {
      setImporting(false);
    }
  }

  async function submitConflictResolution() {
    if (!conflict || importing) return;
    const nextKey = conflict.workflowKey.trim();
    const nextVersion = conflict.version.trim();
    if (!isValidWorkflowKey(nextKey)) {
      setError('工作流标识格式无效：仅支持字母、数字、点、下划线和短横线，且需以字母或数字开头（最多 120 字符）');
      return;
    }
    if (!isValidSemver(nextVersion)) {
      setError('版本号必须符合 SemVer 格式，例如 1.0.1 或 1.2.0-custom.1');
      return;
    }
    const updated = applyBundleIdentityOverride(conflict.bundle, nextKey, nextVersion);
    await importBundlePayload(updated);
  }

  async function handleJsonObject(
    parsed: unknown,
    meta: { label: string; fileSize?: number; warnings?: string[] },
  ): Promise<boolean> {
    const classified = classifyWorkflowJson(parsed);
    if (classified.kind === 'plain_comfyui') {
      const extracted = extractPlainComfyWorkflow(parsed as Record<string, unknown>, {
        fileSize: meta.fileSize,
        warnings: meta.warnings,
      });
      setPending({
        sourceKind: 'local',
        label: meta.label,
        result: extracted,
        canImportDraft: false,
        draftUnavailableReason: PLAIN_COMFY_PREVIEW_NOTE,
      });
      setPlainComfyNotice('');
      setError('');
      return true;
    }
    if (classified.kind === 'invalid') {
      setError(classified.message);
      setPlainComfyNotice('');
      return false;
    }
    setError('');
    setPlainComfyNotice('');
    return importBundlePayload(classified.bundle);
  }

  async function handleFile(file: File, meta?: { source?: FileDropSource }) {
    const token = ++revision.current;
    setError('');
    setPlainComfyNotice('');
    setBusy(true);
    try {
      if (isPngFile(file) || isImageFile(file)) {
        if (file.size > MAX_IMAGE) throw new Error('图片不能超过 32 MiB');
        const data = await extractPng(new Uint8Array(await file.arrayBuffer()), { allowParametersOnly: true });
        if (token !== revision.current) return;
        const hasComfyGraph = Boolean(data.workflow || data.prompt);
        const label =
          meta?.source === 'paste' && isGenericClipboardFilename(file.name)
            ? '剪贴板 PNG 图片'
            : (file.name || 'PNG 图片');
        setPending({
          sourceKind: 'local',
          label,
          file,
          result: data,
          canImportDraft: hasComfyGraph,
          draftUnavailableReason: hasComfyGraph ? undefined : A1111_PREVIEW_NOTE,
        });
        return;
      }
      const text = await file.text();
      let parsed: unknown;
      let sanitizedNonFinite = false;
      try {
        const res = parseWorkflowJson(text);
        parsed = res.value;
        sanitizedNonFinite = res.sanitizedNonFinite;
      } catch {
        throw new Error('JSON 格式错误，请检查文件内容');
      }
      if (token !== revision.current) return;
      const jsonLabel =
        meta?.source === 'paste' && isGenericClipboardFilename(file.name)
          ? '剪贴板工作流 JSON'
          : (file.name || '工作流 JSON');
      await handleJsonObject(parsed, {
        label: jsonLabel,
        fileSize: file.size,
        warnings: sanitizedNonFinite ? ['JSON 包含非标准数值（NaN/Infinity），已自动转换为 null'] : [],
      });
    } catch (cause) {
      if (token === revision.current) {
        const clipboardError = formatClipboardWorkflowImageError(cause, meta?.source);
        setError(clipboardError || apiMessage(cause));
      }
    } finally {
      if (token === revision.current) setBusy(false);
    }
  }

  async function handlePaste(text: string): Promise<boolean> {
    setError('');
    setPlainComfyNotice('');
    setBusy(true);
    try {
      let parsed: unknown;
      let sanitizedNonFinite = false;
      try {
        const res = parseWorkflowJson(text);
        parsed = res.value;
        sanitizedNonFinite = res.sanitizedNonFinite;
      } catch {
        setError('JSON 格式错误，请检查粘贴内容');
        return false;
      }
      return await handleJsonObject(parsed, {
        label: '粘贴的工作流 JSON',
        fileSize: new TextEncoder().encode(text).length,
        warnings: sanitizedNonFinite ? ['JSON 包含非标准数值（NaN/Infinity），已自动转换为 null'] : [],
      });
    } catch (cause) {
      setError(apiMessage(cause));
      return false;
    } finally {
      setBusy(false);
    }
  }

  async function handleUrl(rawUrl: string): Promise<boolean> {
    setError('');
    setPlainComfyNotice('');
    const checked = validateWorkflowUrlInput(rawUrl);
    if (!checked.ok) {
      setError(checked.error);
      return false;
    }
    const token = ++revision.current;
    setBusy(true);
    try {
      const fetched = await fetchWorkflowFromUrl(checked.url, { allowPreview: true });
      if (token !== revision.current) return false;
      if (fetched.kind === 'png') {
        const data = fetched.extraction;
        const hasComfyGraph = Boolean(data.workflow || data.prompt);
        setPending({
          sourceKind: 'remote',
          label: fetched.source_name || fetched.source_host || '远程 PNG 图片',
          sourceHost: fetched.source_host,
          note: fetched.note,
          remoteThumbUrl: fetched.preview_data_url,
          result: data,
          canImportDraft: hasComfyGraph,
          draftUnavailableReason: hasComfyGraph ? undefined : A1111_PREVIEW_NOTE,
        });
        return true;
      }
      if (fetched.kind === 'plain_comfyui') {
        const extracted = extractPlainComfyWorkflow(fetched.payload, {
          fileSize: fetched.file_size,
          warnings: fetched.warnings,
        });
        setPending({
          sourceKind: 'remote',
          label: fetched.source_name || fetched.source_host || '远程 ComfyUI 工作流',
          sourceHost: fetched.source_host,
          note: fetched.note,
          result: extracted,
          canImportDraft: false,
          draftUnavailableReason: PLAIN_COMFY_PREVIEW_NOTE,
        });
        return true;
      }
      return await importBundlePayload(fetched.bundle);
    } catch (cause) {
      if (token === revision.current) {
        if (cause instanceof ApiError && cause.code === 'UNSUPPORTED_WORKFLOW_FORMAT') {
          setPlainComfyNotice(cause.message);
        } else {
          setError(apiMessage(cause));
        }
      }
      return false;
    } finally {
      if (token === revision.current) setBusy(false);
    }
  }

  async function importPendingPngDraft() {
    if (!pending || !pending.canImportDraft || importing) return;
    const payload = {
      workflow_key: `image-${crypto.randomUUID()}`,
      image_extraction: {
        workflow: pending.result.workflow,
        prompt: pending.result.prompt,
        metadata: pending.result.metadata,
      },
    };
    await importBundlePayload(payload);
  }

  const anyBusy = busy || importing;

  return (
    <section className={`${styles.card} ${styles.depWorkspace}`} aria-label="导入工作流">
      <div className={styles.depWorkspaceHead}>
        <div className={styles.depWorkspaceTitle}>
          <h3>
            <Upload size={17} strokeWidth={1.7} aria-hidden />
            导入与解析工作流
          </h3>
          <span className="muted small">
            支持 Studio 完整工作流包 JSON、普通 ComfyUI 工作流 JSON，以及含 ComfyUI / A1111 元数据的 PNG 原图；解析后以验货台弹窗展示详情。
          </span>
        </div>
        <div className={styles.titleActions}>
          {(pending || conflict) && (
            <button
              type="button"
              className="button ghost small"
              disabled={anyBusy}
              onClick={resetPreview}
            >
              <RefreshCw size={13} aria-hidden />
              重新选择
            </button>
          )}
          <button
            type="button"
            className={styles.iconGhost}
            aria-label="收起导入面板"
            disabled={anyBusy}
            onClick={onClose}
          >
            <X size={17} aria-hidden />
          </button>
        </div>
      </div>

      {!conflict && (
        <WorkflowSourceDropzone
          title="拖入、粘贴或选择工作流文件（.json / .png 原图）"
          description="支持 Studio 工作流包 JSON、普通 ComfyUI 工作流 JSON 及 PNG 原图（支持 ComfyUI / A1111 参数预览，本地解包或服务端安全拉取远程链接）。"
          busy={anyBusy}
          busyLabel={importing ? '导入中…' : '解析中…'}
          urlPlaceholder="https://...（支持 .json 工作流或 PNG 原图直链，自动转换 GitHub / HF / Civitai 常见链接）"
          urlSubmitLabel="解析链接"
          urlBusyLabel="拉取解析中…"
          pasteLabel="粘贴 JSON 文本"
          pastePlaceholder="粘贴 Studio 工作流包 JSON 或普通 ComfyUI 工作流 / API Prompt JSON"
          pasteSubmitLabel="解析 / 导入"
          pasteBusyLabel="处理中…"
          pasteEnabled={!pending}
          onSelectFile={handleFile}
          onSubmitUrl={handleUrl}
          onSubmitPaste={handlePaste}
        />
      )}

      {plainComfyNotice && (
        <div className={`${styles.depNoticeStrip} ${styles.wfImportNoticeRow}`} role="status">
          <p className="small">{plainComfyNotice}</p>
          {onOpenModelLibrary && (
            <div className="actions">
              <button
                type="button"
                className="button secondary small"
                onClick={() => onOpenModelLibrary()}
              >
                前往模型库检测模型
              </button>
            </div>
          )}
        </div>
      )}

      {conflict && (
        <div className={`${styles.depNoticeStrip} ${styles.wfConflictPanel}`} role="region" aria-label="解决工作流版本冲突">
          <div className={styles.depSummaryMeta}>
            <AlertTriangle size={15} aria-hidden />
            <strong>
              版本冲突：「{conflict.detail.workflow_key}」v{conflict.detail.workflow_version} 已存在
            </strong>
            {conflict.detail.existing_state === 'deleted' && (
              <span className={styles.depTag}>历史已删除版本仍占号</span>
            )}
          </div>
          <p className="small muted">
            可直接使用建议的新版本号，或修改工作流标识 / 版本号后重新导入为草稿。
            {conflict.detail.existing_versions.length > 0 && (
              <> 已有版本：{conflict.detail.existing_versions.map((v) => `v${v}`).join('、')}。</>
            )}
          </p>
          <div className={styles.wfConflictFields}>
            <label className={styles.wfConflictField}>
              <span className="small">工作流标识（workflow_key）</span>
              <input
                type="text"
                aria-label="工作流标识"
                value={conflict.workflowKey}
                disabled={anyBusy}
                onChange={(e) => {
                  setConflict((curr) => (curr ? { ...curr, workflowKey: e.target.value } : null));
                  setError('');
                }}
              />
            </label>
            <label className={styles.wfConflictField}>
              <span className="small">版本号（SemVer，例如 1.0.1）</span>
              <input
                type="text"
                aria-label="新版本号"
                value={conflict.version}
                disabled={anyBusy}
                onChange={(e) => {
                  setConflict((curr) => (curr ? { ...curr, version: e.target.value } : null));
                  setError('');
                }}
              />
            </label>
          </div>
          <div className="actions">
            {conflict.workflowKey.trim() !== conflict.detail.suggested_workflow_key && (
              <button
                type="button"
                className="button ghost small"
                disabled={anyBusy}
                onClick={() => {
                  setConflict((curr) => (
                    curr ? { ...curr, workflowKey: curr.detail.suggested_workflow_key } : null
                  ));
                  setError('');
                }}
              >
                改用新标识：{conflict.detail.suggested_workflow_key}
              </button>
            )}
            {conflict.version.trim() !== conflict.detail.suggested_version && (
              <button
                type="button"
                className="button ghost small"
                disabled={anyBusy}
                onClick={() => {
                  setConflict((curr) => (
                    curr ? { ...curr, version: curr.detail.suggested_version } : null
                  ));
                  setError('');
                }}
              >
                恢复建议版本：v{conflict.detail.suggested_version}
              </button>
            )}
          </div>
          <div className="actions">
            <button
              type="button"
              className="button small"
              disabled={anyBusy}
              onClick={() => void submitConflictResolution()}
            >
              {importing ? '导入中…' : '按新版本导入为草稿'}
            </button>
            <button
              type="button"
              className="button ghost small"
              disabled={anyBusy}
              onClick={resetPreview}
            >
              取消
            </button>
          </div>
        </div>
      )}

      {error && !pending && <p role="alert" className="status error">{error}</p>}

      <WorkflowInspectModal
        open={Boolean(pending)}
        label={pending?.label || ''}
        extracted={pending?.result || null}
        sourceHost={pending?.sourceHost}
        note={pending?.note}
        thumbUrl={thumbUrl || pending?.remoteThumbUrl || ''}
        canImportDraft={Boolean(pending?.canImportDraft)}
        draftUnavailableReason={pending?.draftUnavailableReason}
        importing={importing}
        error={pending ? error : ''}
        onClose={resetPreview}
        onReset={resetPreview}
        onImportDraft={pending?.canImportDraft ? () => void importPendingPngDraft() : undefined}
        onInspectModels={onOpenModelLibrary}
      />
    </section>
  );
}
