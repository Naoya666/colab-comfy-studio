import { Suspense, lazy, useEffect, useMemo, useState } from 'react';
import { createPortal } from 'react-dom';
import {
  Ban,
  Blocks,
  Braces,
  Check,
  ChevronDown,
  ChevronUp,
  Copy,
  Cpu,
  Download,
  Eye,
  FileCode2,
  FileSearch,
  FileText,
  Globe,
  Layers,
  Link2,
  Maximize2,
  Minimize2,
  Network,
  Puzzle,
  RefreshCw,
  Search,
  SlidersHorizontal,
  Sparkles,
  X,
} from 'lucide-react';
import { useBodyScrollLock } from '../lib/modal-scroll-lock';
import type { ExtractedWorkflow } from '../lib/png-workflow';
import type { PendingWorkflowDependencyInspect } from '../lib/model-library';
import {
  formatCompactBytes,
  summarizeExtractedWorkflow,
  type ModelChipRole,
  type WorkflowModelChip,
} from '../lib/workflow-summary';
import type { WorkflowGraphPreviewData } from './WorkflowGraphPreview';
import styles from './WorkflowInspectModal.module.css';

const WorkflowGraphPreview = lazy(() =>
  import('./WorkflowGraphPreview').then((m) => ({ default: m.WorkflowGraphPreview })),
);

export interface WorkflowInspectModalProps {
  open: boolean;
  label: string;
  extracted: ExtractedWorkflow | null;
  sourceHost?: string;
  note?: string;
  thumbUrl?: string;
  /** Whether the current payload can be imported into Native ComfyUI workflows. */
  canImportDraft?: boolean;
  /** Optional label for the import button. */
  importLabel?: string;
  /** Whether the current payload can be bound as an API prompt to an existing canvas workflow. */
  canBindToWorkflow?: boolean;
  /** Optional guidance shown when draft import is unavailable (e.g. plain ComfyUI JSON or A1111 PNG). */
  draftUnavailableReason?: string;
  importing?: boolean;
  error?: string;
  onClose: () => void;
  onReset?: () => void;
  onImportDraft?: () => void | Promise<void>;
  onBindToWorkflow?: () => void | Promise<void>;
  onInspectModels?: (handoff: PendingWorkflowDependencyInspect) => void;
}

function modelIcon(role: ModelChipRole) {
  switch (role) {
    case 'checkpoint':
    case 'unet':
      return <Cpu size={13} strokeWidth={1.8} aria-hidden />;
    case 'lora':
      return <Puzzle size={13} strokeWidth={1.8} aria-hidden />;
    case 'vae':
    case 'clip':
    case 'controlnet':
    case 'upscale':
      return <Layers size={13} strokeWidth={1.8} aria-hidden />;
    default:
      return <Blocks size={13} strokeWidth={1.8} aria-hidden />;
  }
}

function formatLoraStrength(chip: WorkflowModelChip): string {
  if (chip.strength === undefined && chip.strengthClip === undefined) return '';
  if (chip.strength !== undefined && chip.strengthClip !== undefined && chip.strengthClip !== chip.strength) {
    return `(${chip.strength} / ${chip.strengthClip})`;
  }
  const value = chip.strength ?? chip.strengthClip;
  return value !== undefined ? `(${value})` : '';
}

function downloadJsonFile(payload: unknown, filename: string) {
  const blobUrl = URL.createObjectURL(
    new Blob([JSON.stringify(payload, null, 2)], { type: 'application/json;charset=utf-8' }),
  );
  const link = document.createElement('a');
  link.href = blobUrl;
  link.download = filename;
  link.click();
  setTimeout(() => URL.revokeObjectURL(blobUrl), 1000);
}

function safeFileStem(label: string): string {
  const stem = label.replace(/\.(png|json)$/i, '').trim();
  return stem || 'workflow';
}

export function WorkflowInspectModal({
  open,
  label,
  extracted,
  sourceHost,
  note,
  thumbUrl,
  canImportDraft = false,
  importLabel = '导入至原生工作流',
  canBindToWorkflow = false,
  draftUnavailableReason,
  importing = false,
  error = '',
  onClose,
  onReset,
  onImportDraft,
  onBindToWorkflow,
  onInspectModels,
}: WorkflowInspectModalProps) {
  const [copiedKey, setCopiedKey] = useState('');
  const [expandedWorkflow, setExpandedWorkflow] = useState(false);
  const [expandedPrompt, setExpandedPrompt] = useState(false);
  const [expandedParams, setExpandedParams] = useState(false);
  const [expandedNodeTypes, setExpandedNodeTypes] = useState(false);
  const [thumbExpanded, setThumbExpanded] = useState(false);
  const [graphPreviewOpen, setGraphPreviewOpen] = useState(false);

  useBodyScrollLock(open);

  useEffect(() => {
    setCopiedKey('');
    setExpandedWorkflow(false);
    setExpandedPrompt(false);
    setExpandedParams(false);
    setExpandedNodeTypes(false);
    setThumbExpanded(false);
    setGraphPreviewOpen(false);
  }, [extracted, label, open]);

  useEffect(() => {
    if (!open) return;
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key !== 'Escape') return;
      if (graphPreviewOpen) {
        setGraphPreviewOpen(false);
      } else {
        onClose();
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [open, graphPreviewOpen, onClose]);

  const summary = useMemo(
    () => (extracted ? summarizeExtractedWorkflow(extracted) : null),
    [extracted],
  );

  const workflowJsonText = useMemo(
    () => (expandedWorkflow && extracted?.workflow ? JSON.stringify(extracted.workflow, null, 2) : ''),
    [expandedWorkflow, extracted],
  );

  const promptJsonText = useMemo(
    () => (expandedPrompt && extracted?.prompt ? JSON.stringify(extracted.prompt, null, 2) : ''),
    [expandedPrompt, extracted],
  );

  const graphPreviewData = useMemo<WorkflowGraphPreviewData | null>(() => {
    if (!extracted || (!extracted.workflow && !extracted.prompt)) return null;
    const stem = safeFileStem(label);
    return {
      workflow_key: stem,
      workflow_version: '离线预览',
      description: sourceHost
        ? `来自 ${sourceHost} 的离线节点拓扑预览（不执行节点，不启动实例）。`
        : '本地解析的离线节点拓扑预览（不执行节点，不启动实例）。',
      published: false,
      ui_graph: extracted.workflow,
      api_graph: extracted.prompt,
      models: summary?.models.map((m) => ({
        model_id: `${m.roleLabel}: ${m.name}${formatLoraStrength(m) ? ` ${formatLoraStrength(m)}` : ''}`,
        name: m.name,
      })),
    };
  }, [extracted, label, sourceHost, summary]);

  if (!open || !extracted || !summary) return null;

  async function copyText(key: string, text: string) {
    if (!text) return;
    try {
      await navigator.clipboard.writeText(text);
      setCopiedKey(key);
      window.setTimeout(() => {
        setCopiedKey((curr) => (curr === key ? '' : curr));
      }, 1800);
    } catch {
      // Ignore clipboard failures in restricted contexts
    }
  }

  function handleInspectModelsClick() {
    if (!onInspectModels || !extracted) return;
    const payload: Record<string, unknown> = {};
    if (extracted.workflow) payload.workflow = extracted.workflow;
    if (extracted.prompt) payload.prompt = extracted.prompt;
    if (!payload.workflow && !payload.prompt) return;
    const extraWarnings = (extracted.warnings || []).filter(
      (w) => !w.includes('无法可靠自动转换为 API prompt'),
    );
    onClose();
    onInspectModels({
      label,
      payload,
      extraWarnings,
    });
  }

  const sizeLabel = formatCompactBytes(summary.fileSize);
  const dimLabel = summary.imageWidth && summary.imageHeight
    ? `${summary.imageWidth}×${summary.imageHeight}`
    : '';
  const metaParts = [label, sizeLabel, dimLabel].filter(Boolean);
  const hasComfyGraph = Boolean(extracted.workflow || extracted.prompt);
  const hasQuickDownloads = Boolean(extracted.workflow || extracted.prompt);
  const showHeroCard = Boolean(thumbUrl || hasQuickDownloads);

  const modalContent = (
    <>
      <div className={styles.backdrop} role="presentation" onClick={onClose}>
        <section
          className={styles.dialog}
          role="dialog"
          aria-modal="true"
          aria-label="工作流解析详情"
          onClick={(e) => e.stopPropagation()}
        >
          <header className={styles.header}>
            <div className={styles.headerMain}>
              <h3 className={styles.title}>
                <Search size={15} strokeWidth={2} aria-hidden />
                工作流验货台
              </h3>
              <span className={styles.kindBadge} data-kind={summary.kind}>
                {summary.kind === 'comfyui'
                  ? `${summary.kindLabel}（${summary.nodeCount} 节点）`
                  : summary.kindLabel}
              </span>
              {!showHeroCard && (
                <span className={styles.metaPill} title={metaParts.join(' · ')}>
                  {metaParts.join(' · ')}
                </span>
              )}
              {!showHeroCard && sourceHost && (
                <span className={styles.metaPill}>
                  <Globe size={12} aria-hidden />
                  {sourceHost}
                </span>
              )}
            </div>
            <div className={styles.headerActions}>
              {onReset && (
                <button
                  type="button"
                  className={styles.miniBtn}
                  disabled={importing}
                  onClick={onReset}
                >
                  <RefreshCw size={12} aria-hidden />
                  重新选择
                </button>
              )}
              <button
                type="button"
                className={styles.closeBtn}
                aria-label="关闭工作流验货台"
                disabled={importing}
                onClick={onClose}
              >
                <X size={17} aria-hidden />
              </button>
            </div>
          </header>

          <div className={styles.body}>
            {showHeroCard && (
              <div className={styles.heroCard}>
                <div className={styles.heroTop}>
                  {thumbUrl && (
                    <button
                      type="button"
                      className={styles.heroThumbButton}
                      title={thumbExpanded ? '收起大图预览' : '点击放大预览原图'}
                      aria-label={thumbExpanded ? '收起大图预览' : '点击放大预览原图'}
                      onClick={() => setThumbExpanded((v) => !v)}
                    >
                      <img src={thumbUrl} alt="上传图片预览" className={styles.heroThumbImg} />
                      <span className={styles.heroThumbHint}>
                        {thumbExpanded ? <Minimize2 size={11} aria-hidden /> : <Maximize2 size={11} aria-hidden />}
                        {thumbExpanded ? '收起' : '大图'}
                      </span>
                    </button>
                  )}
                  <div className={styles.heroInfo}>
                    <div className={styles.heroName} title={label}>{label || '已解析工作流'}</div>
                    <div className={styles.heroMetaRow}>
                      {sizeLabel && <span className={styles.metaPill}>{sizeLabel}</span>}
                      {dimLabel && <span className={styles.metaPill}>{dimLabel}</span>}
                      {sourceHost && (
                        <span className={styles.metaPill}>
                          <Globe size={12} aria-hidden />
                          {sourceHost}
                        </span>
                      )}
                    </div>
                    {(hasQuickDownloads || thumbUrl) && (
                      <div className={styles.quickActionBar} aria-label="快捷操作">
                        {extracted.workflow && (
                          <button
                            type="button"
                            className="button secondary small"
                            onClick={() => downloadJsonFile(extracted.workflow, 'workflow.json')}
                          >
                            <Download size={13} aria-hidden />
                            下载 workflow.json
                          </button>
                        )}
                        {extracted.prompt && (
                          <button
                            type="button"
                            className="button secondary small"
                            onClick={() => downloadJsonFile(extracted.prompt, 'prompt.json')}
                          >
                            <Download size={13} aria-hidden />
                            下载 prompt.json
                          </button>
                        )}
                        {thumbUrl && (
                          <button
                            type="button"
                            className={styles.miniBtn}
                            onClick={() => setThumbExpanded((v) => !v)}
                          >
                            {thumbExpanded ? <Minimize2 size={12} aria-hidden /> : <Maximize2 size={12} aria-hidden />}
                            {thumbExpanded ? '收起大图' : '放大原图'}
                          </button>
                        )}
                      </div>
                    )}
                  </div>
                </div>
                {thumbUrl && thumbExpanded && (
                  <div className={styles.expandedThumbWrap}>
                    <img src={thumbUrl} alt="导入图片原图预览" className={styles.expandedThumb} />
                  </div>
                )}
              </div>
            )}

            {error && <p className={styles.errorBar} role="alert">{error}</p>}

            {note && <div className={styles.infoStrip}>{note}</div>}

            {draftUnavailableReason && (
              <div className={styles.infoStrip}>{draftUnavailableReason}</div>
            )}

            {extracted.warnings.length > 0 && (
              <div className={styles.noticeStrip} role="status">
                {extracted.warnings.map((w) => <span key={w}>{w}</span>)}
              </div>
            )}

            {/* Key models & generation parameters */}
            <div className={styles.sectionCard}>
              <div className={styles.sectionHead}>
                <span className={styles.sectionTitle}>
                  <Sparkles size={13} aria-hidden />
                  关键配置与模型
                </span>
                {(summary.models.length > 0 || summary.params.length > 0) && (
                  <span className={styles.sectionHint}>点击标签可复制</span>
                )}
              </div>
              {summary.models.length > 0 || summary.params.length > 0 ? (
                <div className={styles.chipGrid}>
                  {summary.models.map((chip, idx) => {
                    const key = `model-${idx}`;
                    const strengthStr = formatLoraStrength(chip);
                    return (
                      <button
                        key={`${chip.role}-${chip.name}-${idx}`}
                        type="button"
                        className={styles.chip}
                        data-role={chip.role}
                        data-inactive={chip.inactive ? 'true' : undefined}
                        title={`点击复制 ${chip.name}${chip.inactive ? '（当前未启用或权重为 0）' : ''}`}
                        onClick={() => void copyText(key, chip.name)}
                      >
                        <span className={styles.chipIcon}>
                          {copiedKey === key ? <Check size={13} aria-hidden /> : modelIcon(chip.role)}
                        </span>
                        <span className={styles.chipLabel}>{chip.roleLabel}:</span>
                        <span className={styles.chipValue}>{chip.name}</span>
                        {strengthStr && <span className={styles.chipMeta}>{strengthStr}</span>}
                        {chip.inactive && <span className={styles.chipMeta}>未启用</span>}
                      </button>
                    );
                  })}
                  {summary.params.map((param) => {
                    const key = `param-${param.key}`;
                    return (
                      <button
                        key={param.key}
                        type="button"
                        className={styles.chip}
                        data-role="param"
                        title={`点击复制 ${param.value}`}
                        onClick={() => void copyText(key, param.value)}
                      >
                        <span className={styles.chipIcon}>
                          {copiedKey === key ? <Check size={13} aria-hidden /> : <SlidersHorizontal size={12} aria-hidden />}
                        </span>
                        <span className={styles.chipLabel}>{param.label}:</span>
                        <span className={styles.chipValue}>{param.value}</span>
                        {param.note && <span className={styles.chipMeta}>({param.note})</span>}
                      </button>
                    );
                  })}
                </div>
              ) : (
                <p className={styles.emptyHint}>未识别到明确模型或采样参数，可展开下方原始 JSON 查看详情。</p>
              )}
            </div>

            {/* Positive prompt */}
            <div className={styles.sectionCard}>
              <div className={styles.sectionHead}>
                <span className={styles.sectionTitle}>
                  <FileText size={13} aria-hidden />
                  正向提示词 (Positive)
                </span>
                {summary.positivePrompts.length > 0 && (
                  <button
                    type="button"
                    className={styles.miniBtn}
                    onClick={() =>
                      void copyText(
                        'positive',
                        summary.positivePrompts.map((p) => p.text).join('\n\n'),
                      )
                    }
                  >
                    {copiedKey === 'positive' ? <Check size={12} aria-hidden /> : <Copy size={12} aria-hidden />}
                    {copiedKey === 'positive' ? '已复制' : '复制'}
                  </button>
                )}
              </div>
              {summary.positivePrompts.length > 0 ? (
                summary.positivePrompts.map((block, idx) => (
                  <div key={idx}>
                    {block.label && <div className={styles.promptSubLabel}>{block.label}</div>}
                    <pre className={styles.promptBox}>{block.text}</pre>
                  </div>
                ))
              ) : (
                <p className={styles.emptyHint}>未检测到正向提示词。</p>
              )}
            </div>

            {/* Negative prompt (shown only when present) */}
            {summary.negativePrompts.length > 0 && (
              <div className={styles.sectionCard}>
                <div className={styles.sectionHead}>
                  <span className={styles.sectionTitle} data-tone="negative">
                    <Ban size={13} aria-hidden />
                    负向提示词 (Negative)
                  </span>
                  <button
                    type="button"
                    className={styles.miniBtn}
                    onClick={() =>
                      void copyText(
                        'negative',
                        summary.negativePrompts.map((p) => p.text).join('\n\n'),
                      )
                    }
                  >
                    {copiedKey === 'negative' ? <Check size={12} aria-hidden /> : <Copy size={12} aria-hidden />}
                    {copiedKey === 'negative' ? '已复制' : '复制'}
                  </button>
                </div>
                {summary.negativePrompts.map((block, idx) => (
                  <div key={idx}>
                    {block.label && <div className={styles.promptSubLabel}>{block.label}</div>}
                    <pre className={styles.promptBox} data-tone="negative">{block.text}</pre>
                  </div>
                ))}
              </div>
            )}

            {/* Collapsible raw JSON & node type sections */}
            {extracted.workflow && (
              <div className={styles.foldRow}>
                <div className={styles.foldHeader}>
                  <span className={styles.foldTitle}>
                    <FileCode2 size={14} aria-hidden />
                    ComfyUI 完整工作流 JSON
                    <span className={styles.foldSub}>（可直接拖进 ComfyUI）</span>
                  </span>
                  <div className={styles.foldActions}>
                    <button
                      type="button"
                      className={styles.miniBtn}
                      onClick={() => void copyText('json-workflow', JSON.stringify(extracted.workflow, null, 2))}
                    >
                      {copiedKey === 'json-workflow' ? <Check size={12} aria-hidden /> : <Copy size={12} aria-hidden />}
                      {copiedKey === 'json-workflow' ? '已复制' : '复制'}
                    </button>
                    <button
                      type="button"
                      className={styles.miniBtn}
                      aria-expanded={expandedWorkflow}
                      onClick={() => setExpandedWorkflow((v) => !v)}
                    >
                      {expandedWorkflow ? <ChevronUp size={12} aria-hidden /> : <Eye size={12} aria-hidden />}
                      {expandedWorkflow ? '收起' : '展开查看'}
                    </button>
                    <button
                      type="button"
                      className={styles.miniBtn}
                      onClick={() => downloadJsonFile(extracted.workflow, 'workflow.json')}
                    >
                      <Download size={12} aria-hidden />
                      下载 workflow.json
                    </button>
                  </div>
                </div>
                {expandedWorkflow && (
                  <div className={styles.foldContent}>
                    <pre className={styles.jsonPre}>{workflowJsonText}</pre>
                  </div>
                )}
              </div>
            )}

            {extracted.prompt && (
              <div className={styles.foldRow}>
                <div className={styles.foldHeader}>
                  <span className={styles.foldTitle}>
                    <Braces size={14} aria-hidden />
                    完整参数 / API Prompt JSON
                  </span>
                  <div className={styles.foldActions}>
                    <button
                      type="button"
                      className={styles.miniBtn}
                      onClick={() => void copyText('json-prompt', JSON.stringify(extracted.prompt, null, 2))}
                    >
                      {copiedKey === 'json-prompt' ? <Check size={12} aria-hidden /> : <Copy size={12} aria-hidden />}
                      {copiedKey === 'json-prompt' ? '已复制' : '复制'}
                    </button>
                    <button
                      type="button"
                      className={styles.miniBtn}
                      aria-expanded={expandedPrompt}
                      onClick={() => setExpandedPrompt((v) => !v)}
                    >
                      {expandedPrompt ? <ChevronUp size={12} aria-hidden /> : <Eye size={12} aria-hidden />}
                      {expandedPrompt ? '收起' : '展开查看'}
                    </button>
                    <button
                      type="button"
                      className={styles.miniBtn}
                      onClick={() => downloadJsonFile(extracted.prompt, 'prompt.json')}
                    >
                      <Download size={12} aria-hidden />
                      下载 prompt.json
                    </button>
                  </div>
                </div>
                {expandedPrompt && (
                  <div className={styles.foldContent}>
                    <pre className={styles.jsonPre}>{promptJsonText}</pre>
                  </div>
                )}
              </div>
            )}

            {extracted.parameters && (
              <div className={styles.foldRow}>
                <div className={styles.foldHeader}>
                  <span className={styles.foldTitle}>
                    <FileText size={14} aria-hidden />
                    A1111 / Forge 原始 Parameters 元数据
                  </span>
                  <div className={styles.foldActions}>
                    <button
                      type="button"
                      className={styles.miniBtn}
                      onClick={() => void copyText('raw-params', extracted.parameters || '')}
                    >
                      {copiedKey === 'raw-params' ? <Check size={12} aria-hidden /> : <Copy size={12} aria-hidden />}
                      {copiedKey === 'raw-params' ? '已复制' : '复制'}
                    </button>
                    <button
                      type="button"
                      className={styles.miniBtn}
                      aria-expanded={expandedParams}
                      onClick={() => setExpandedParams((v) => !v)}
                    >
                      {expandedParams ? <ChevronUp size={12} aria-hidden /> : <Eye size={12} aria-hidden />}
                      {expandedParams ? '收起' : '展开查看'}
                    </button>
                  </div>
                </div>
                {expandedParams && (
                  <div className={styles.foldContent}>
                    <pre className={styles.jsonPre}>{extracted.parameters}</pre>
                  </div>
                )}
              </div>
            )}

            {summary.nodeTypes.length > 0 && (
              <div className={styles.foldRow}>
                <div className={styles.foldHeader}>
                  <span className={styles.foldTitle}>
                    <Blocks size={14} aria-hidden />
                    节点类型清单
                    <span className={styles.foldSub}>
                      （共 {summary.nodeTypes.length} 种，含待审核自定义节点）
                    </span>
                  </span>
                  <div className={styles.foldActions}>
                    <button
                      type="button"
                      className={styles.miniBtn}
                      aria-expanded={expandedNodeTypes}
                      onClick={() => setExpandedNodeTypes((v) => !v)}
                    >
                      {expandedNodeTypes ? <ChevronUp size={12} aria-hidden /> : <ChevronDown size={12} aria-hidden />}
                      {expandedNodeTypes ? '收起' : '展开查看'}
                    </button>
                  </div>
                </div>
                {expandedNodeTypes && (
                  <div className={styles.foldContent}>
                    <div className={styles.nodeTypeGrid}>
                      {summary.nodeTypes.map((typeName) => (
                        <span key={typeName} className={styles.nodeTypeTag}>{typeName}</span>
                      ))}
                    </div>
                  </div>
                )}
              </div>
            )}

            {canImportDraft && (
              <p className={styles.emptyHint}>
                点击「{importLabel}」可将此工作流推送至在线原生 ComfyUI 或离线写入 Google Drive 工作区，并可在「资产 → 工作流」中配置封面与分类。
              </p>
            )}
          </div>

          <footer className={styles.footer}>
            <div className={styles.footerPrimary}>
              {canImportDraft && onImportDraft && (
                <button
                  type="button"
                  className="button small"
                  disabled={importing}
                  onClick={() => void onImportDraft()}
                >
                  {importing ? '导入中…' : importLabel}
                </button>
              )}
              {canBindToWorkflow && onBindToWorkflow && extracted?.prompt && (
                <button
                  type="button"
                  className="button secondary small"
                  disabled={importing}
                  onClick={() => void onBindToWorkflow()}
                >
                  <Link2 size={14} strokeWidth={1.7} aria-hidden />
                  绑定至已有工作流
                </button>
              )}
              {hasComfyGraph && graphPreviewData && (
                <button
                  type="button"
                  className="button secondary small"
                  disabled={importing}
                  onClick={() => setGraphPreviewOpen(true)}
                >
                  <Network size={14} strokeWidth={1.7} aria-hidden />
                  查看节点拓扑图
                </button>
              )}
              {hasComfyGraph && onInspectModels && (
                <button
                  type="button"
                  className="button secondary small"
                  disabled={importing}
                  onClick={handleInspectModelsClick}
                >
                  <FileSearch size={14} strokeWidth={1.7} aria-hidden />
                  检测缺失模型
                </button>
              )}
            </div>
            <div className={styles.footerSecondary}>
              {onReset && (
                <button
                  type="button"
                  className="button ghost small"
                  disabled={importing}
                  onClick={onReset}
                >
                  重新选择
                </button>
              )}
              <button
                type="button"
                className="button ghost small"
                disabled={importing}
                onClick={onClose}
              >
                关闭
              </button>
            </div>
          </footer>
        </section>
      </div>

      {graphPreviewOpen && graphPreviewData && (
        <Suspense fallback={null}>
          <WorkflowGraphPreview
            workflow={{
              workflow_key: graphPreviewData.workflow_key,
              workflow_version: graphPreviewData.workflow_version,
            }}
            loadPreview={() => Promise.resolve(graphPreviewData)}
            onClose={() => setGraphPreviewOpen(false)}
          />
        </Suspense>
      )}
    </>
  );

  if (typeof document !== 'undefined') {
    return createPortal(modalContent, document.body);
  }
  return modalContent;
}
