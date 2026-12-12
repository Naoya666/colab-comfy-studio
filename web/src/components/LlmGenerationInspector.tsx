import { useEffect, useState } from 'react';
import { Copy, Loader2, Maximize2, Sparkles, Trash2, X } from 'lucide-react';
import { apiMessage } from '../lib/gpu-api';
import {
  deleteLlmGeneration,
  getLlmGeneration,
  type LlmAttachedImageSummary,
  type LlmGeneration,
} from '../lib/llm-api';
import { formatInstanceTime } from '../lib/instance-time';
import styles from '../gpu.module.css';

function llmStateLabel(state?: LlmGeneration['state']): string {
  if (state === 'completed') return '已完成';
  if (state === 'running') return '生成中';
  if (state === 'cancelled') return '已停止';
  return '失败';
}

function llmOutputModeLabel(mode?: LlmGeneration['output_mode']): string {
  if (mode === 'workflow_json') return '工作流 JSON';
  if (mode === 'dual') return '正负向双路';
  return '单路正向';
}

function formatDurationMs(ms?: number | null): string {
  if (typeof ms !== 'number' || !Number.isFinite(ms) || ms <= 0) return '';
  if (ms < 1000) return `${Math.round(ms)} ms`;
  return `${(ms / 1000).toFixed(1)} 秒`;
}

export function LlmGenerationInspector({
  generationId,
  initialItem = null,
  inDrawer = false,
  onClose,
  onDeleted,
  onApplyToCreate,
}: {
  generationId: string;
  initialItem?: LlmGeneration | null;
  inDrawer?: boolean;
  onClose: () => void;
  onDeleted?: (id: string) => void;
  onApplyToCreate?: (item: LlmGeneration) => void;
}) {
  const [detail, setDetail] = useState<LlmGeneration | null>(
    initialItem?.id === generationId ? initialItem : null,
  );
  const [loading, setLoading] = useState(false);
  const [loadError, setLoadError] = useState('');
  const [notice, setNotice] = useState('');
  const [deleting, setDeleting] = useState(false);
  const [zoomImg, setZoomImg] = useState<LlmAttachedImageSummary | null>(null);
  const [failedThumbIdx, setFailedThumbIdx] = useState<Set<number>>(() => new Set());

  useEffect(() => {
    setNotice('');
    setZoomImg(null);
    setFailedThumbIdx(new Set());
    if (!generationId) {
      setDetail(null);
      setLoadError('');
      setLoading(false);
      return;
    }
    if (initialItem?.id === generationId) {
      setDetail((prev) => (prev?.id === generationId ? { ...initialItem, ...prev } : initialItem));
    } else {
      setDetail(null);
    }
    let alive = true;
    setLoading(true);
    setLoadError('');
    getLlmGeneration(generationId)
      .then((res) => {
        if (alive && res.id === generationId) setDetail(res);
      })
      .catch((cause) => {
        if (alive) setLoadError(apiMessage(cause));
      })
      .finally(() => {
        if (alive) setLoading(false);
      });
    return () => { alive = false; };
  }, [generationId, initialItem]);

  useEffect(() => {
    if (!zoomImg) return;
    function onKeyDown(event: KeyboardEvent) {
      if (event.key === 'Escape') {
        event.stopPropagation();
        setZoomImg(null);
      }
    }
    window.addEventListener('keydown', onKeyDown, true);
    return () => window.removeEventListener('keydown', onKeyDown, true);
  }, [zoomImg]);

  async function copyText(text: string, label: string) {
    try {
      await navigator.clipboard.writeText(text);
      setNotice(label);
    } catch {
      setNotice('无法访问剪贴板，请手动复制');
    }
  }

  async function handleDelete() {
    if (!detail || deleting || detail.state === 'running') return;
    setDeleting(true);
    setLoadError('');
    try {
      await deleteLlmGeneration(detail.id);
      onDeleted?.(detail.id);
      onClose();
    } catch (cause) {
      setLoadError(apiMessage(cause));
    } finally {
      setDeleting(false);
    }
  }

  const item = detail;
  const isDone = item?.state === 'completed';
  const isFailed = item?.state === 'failed' || item?.state === 'cancelled';
  const durationText = formatDurationMs(item?.duration_ms);
  const isJsonOutput = Boolean(
    item && (item.output_mode === 'workflow_json' || item.parsed?.json_output != null),
  );
  const canApplyToCreate = Boolean(
    onApplyToCreate
    && item
    && item.state !== 'running'
    && (
      item.parsed?.positive?.trim()
      || item.parsed?.negative?.trim()
      || item.parsed?.json_output != null
    ),
  );
  const allWarnings = [
    ...(item?.warnings || []),
    ...(item?.parsed?.parse_warning ? [item.parsed.parse_warning] : []),
    ...(item?.parsed?.json_schema_warnings || []),
  ].filter(Boolean);

  const visibleImages = (item?.attached_images || []).filter(
    (img) => Boolean(img.thumb_url) && !failedThumbIdx.has(img.index),
  );

  const bodyContent = (
    <>
      {loadError && <p className="status error" role="alert">{loadError}</p>}
      {notice && <p className="status ok" role="status">{notice}</p>}

      {item ? (
        <div className={styles.stack}>
          <dl className={styles.kv}>
            <dt>预设</dt>
            <dd>{item.preset_name || '默认预设'}</dd>
            {(item.workflow_title || item.workflow_key) && (
              <>
                <dt>关联工作流</dt>
                <dd title={item.workflow_key || undefined}>{item.workflow_title || item.workflow_key}</dd>
              </>
            )}
            <dt>渠道与模型</dt>
            <dd>{item.provider_name} · {item.model}</dd>
            <dt>输出模式</dt>
            <dd>
              {llmOutputModeLabel(item.output_mode)}
              {item.dialect ? ` · ${item.dialect === 'anima' ? 'Anima / 标签向' : '自然语言向'}` : ''}
            </dd>
            {item.usage?.total_tokens != null && (
              <>
                <dt>Token 用量</dt>
                <dd>
                  {item.usage.total_tokens} tok
                  {item.usage.prompt_tokens != null
                    ? `（输入 ${item.usage.prompt_tokens} + 输出 ${item.usage.completion_tokens ?? 0}）`
                    : ''}
                </dd>
              </>
            )}
            {durationText && (
              <>
                <dt>生成耗时</dt>
                <dd>{durationText}</dd>
              </>
            )}
            <dt>创建时间</dt>
            <dd>{formatInstanceTime(item.created_at ?? undefined)}</dd>
          </dl>

          {item.error_message && (
            <p className="status error" role="alert">{item.error_message}</p>
          )}

          {item.truncated && (
            <p className="status warn" role="status">
              输出触发 max_tokens 上限被截断，结果可能不完整。
            </p>
          )}

          {allWarnings.length > 0 && (
            <div className="status warn" role="status">
              {allWarnings.map((warn, idx) => (
                <div key={idx}>{warn}</div>
              ))}
            </div>
          )}

          {visibleImages.length > 0 && (
            <div className={styles.reverseResultBlock}>
              <div className={styles.llmDetailBlockHead}>
                <strong className="small">附图参考（{visibleImages.length} 张）</strong>
                <span className="muted small">点击放大</span>
              </div>
              <div className={styles.llmDetailThumbGrid}>
                {visibleImages.map((img) => (
                  <button
                    key={img.index}
                    type="button"
                    className={styles.llmDetailThumbItem}
                    aria-label={`放大查看附图 ${img.label || img.index + 1}`}
                    onClick={() => setZoomImg(img)}
                  >
                    <img
                      src={img.thumb_url!}
                      alt={img.label || `附图 ${img.index + 1}`}
                      loading="lazy"
                      onError={() => {
                        setFailedThumbIdx((prev) => {
                          const next = new Set(prev);
                          next.add(img.index);
                          return next;
                        });
                      }}
                    />
                    <span className={styles.reverseDetailThumbZoom} aria-hidden="true">
                      <Maximize2 size={11} />
                    </span>
                    {img.label && <span className={styles.llmDetailThumbCaption}>{img.label}</span>}
                  </button>
                ))}
              </div>
            </div>
          )}

          {item.user_input && (
            <div className={styles.reverseResultBlock}>
              <div className={styles.llmDetailBlockHead}>
                <strong className="small">输入指令（{item.user_input.length} 字）</strong>
                <button
                  type="button"
                  className="button ghost small"
                  onClick={() => void copyText(item.user_input, '已复制输入指令')}
                >
                  <Copy size={12} aria-hidden />复制
                </button>
              </div>
              <pre className={styles.llmDetailScrollText}>{item.user_input}</pre>
            </div>
          )}

          <div className={styles.reverseResultBlock}>
            <div className={styles.llmDetailBlockHead}>
              <div style={{ display: 'inline-flex', alignItems: 'center', gap: 6, flexWrap: 'wrap' }}>
                <strong className="small">
                  正向提示词{item.parsed?.positive ? `（${item.parsed.positive.length} 字）` : ''}
                </strong>
                {isJsonOutput && <span className="pill">JSON</span>}
              </div>
              {item.parsed?.positive && (
                <button
                  type="button"
                  className="button secondary small"
                  onClick={() => void copyText(item.parsed.positive, '已复制正向提示词')}
                >
                  <Copy size={12} aria-hidden />复制正向
                </button>
              )}
            </div>
            <pre className={styles.reverseResultText}>
              {item.parsed?.positive || '（无正向提示词输出）'}
            </pre>
          </div>

          {item.parsed?.negative && (
            <div className={styles.reverseResultBlock}>
              <div className={styles.llmDetailBlockHead}>
                <strong className="small">负向提示词（{item.parsed.negative.length} 字）</strong>
                <button
                  type="button"
                  className="button secondary small"
                  onClick={() => void copyText(item.parsed.negative, '已复制负向提示词')}
                >
                  <Copy size={12} aria-hidden />复制负向
                </button>
              </div>
              <pre className={styles.reverseResultText}>{item.parsed.negative}</pre>
            </div>
          )}

          {loading && !item.thinking && !item.raw_output && (
            <p className="muted small" style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}>
              <Loader2 size={13} className={styles.spin} aria-hidden />
              正在加载思考过程与原始输出…
            </p>
          )}

          {item.thinking && (
            <details className="foldable">
              <summary className="small">思考过程（{item.thinking.length} 字）</summary>
              <div className="foldContent">
                <pre className={styles.llmDetailPre}>{item.thinking}</pre>
              </div>
            </details>
          )}

          {item.raw_output && (
            <details className="foldable">
              <summary className="small muted">原始输出（{item.raw_output.length} 字）</summary>
              <div className="foldContent">
                <div className={styles.reverseActions} style={{ marginBottom: 6 }}>
                  <button
                    type="button"
                    className="button ghost small"
                    onClick={() => void copyText(item.raw_output || '', '已复制原始输出')}
                  >
                    <Copy size={12} aria-hidden />复制原始输出
                  </button>
                </div>
                <pre className={styles.llmDetailPre}>{item.raw_output}</pre>
              </div>
            </details>
          )}

          {(canApplyToCreate || (item.state !== 'running' && onDeleted)) && (
            <div className={styles.reverseActions}>
              {canApplyToCreate && (
                <button
                  type="button"
                  className="button small"
                  onClick={() => onApplyToCreate?.(item)}
                >
                  <Sparkles size={13} aria-hidden />
                  {item.workflow_key ? '应用到关联工作流' : '应用到创作页'}
                </button>
              )}
              {item.state !== 'running' && onDeleted && (
                <button
                  type="button"
                  className="button ghost small"
                  disabled={deleting}
                  onClick={() => void handleDelete()}
                >
                  <Trash2 size={13} aria-hidden />
                  {deleting ? '删除中…' : '删除此条记录'}
                </button>
              )}
            </div>
          )}
        </div>
      ) : (
        <p className="muted small">
          {generationId ? (loadError ? '无法加载提示词详情，请重试。' : '正在读取提示词详情…') : '选择提示词记录查看完整输出。'}
        </p>
      )}

      {zoomImg?.thumb_url && (
        <div
          className={styles.reverseThumbLightbox}
          role="dialog"
          data-lightbox="true"
          aria-label="放大查看附图"
          onClick={() => setZoomImg(null)}
        >
          <button
            type="button"
            className={styles.reverseThumbLightboxClose}
            aria-label="关闭大图预览"
            onClick={() => setZoomImg(null)}
          >
            <X size={18} />
          </button>
          <img
            src={zoomImg.thumb_url}
            alt={zoomImg.label || '附图预览'}
            onClick={(e) => e.stopPropagation()}
            onError={() => setZoomImg(null)}
          />
        </div>
      )}
    </>
  );

  if (inDrawer) {
    return (
      <>
        <header className={styles.drawerHeader}>
          <div className={styles.drawerTitleGroup}>
            <div className={styles.drawerTitleRow}>
              <h3>提示词详情{generationId && ` · ${generationId.slice(0, 8)}`}</h3>
              {item && (
                <span className={`pill ${isDone ? 'solid' : isFailed ? 'danger' : ''}`}>
                  {llmStateLabel(item.state)}
                </span>
              )}
            </div>
            {item && (
              <span className="muted small">
                {item.preset_name || 'AI 提示词'} · {formatInstanceTime(item.created_at ?? undefined)}
              </span>
            )}
          </div>
          <div className={styles.drawerHeaderActions}>
            <button className={styles.iconGhost} type="button" aria-label="关闭提示词详情" onClick={onClose}>
              <X size={18} aria-hidden />
            </button>
          </div>
        </header>
        <div className={styles.drawerBody}>
          {bodyContent}
        </div>
      </>
    );
  }

  return (
    <>
      <div className={styles.cardHead}>
        <h2>提示词详情{generationId && ` · ${generationId.slice(0, 8)}`}</h2>
        {generationId && (
          <button className={styles.iconGhost} type="button" aria-label="关闭提示词详情" onClick={onClose}>
            <X size={18} aria-hidden />
          </button>
        )}
      </div>
      {bodyContent}
    </>
  );
}
