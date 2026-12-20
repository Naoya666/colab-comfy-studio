import { Fragment, useEffect, useState } from 'react';
import { ArrowUpRight, Maximize2, X } from 'lucide-react';
import { apiMessage } from '../lib/api-client';
import type { GpuJob, GpuWorkflow } from '../lib/gpu-api';
import { formatReverseStyleLabel, getReverseNativeSession, reverseJobThumbnailUrl } from '../lib/reverse-api';
import { formatInstanceTime } from '../lib/instance-time';
import { jobDetailTimings, paramRows, promptCompositionRows, stageSecondsTotal, taskStatusNote } from '../lib/job-detail-copy';
import { jobErrorMessage, jobErrorRows } from '../lib/job-error-copy';
import { formatAllocationRetryHeadline, formatRetrySpec } from '../lib/allocation-retry-copy';
import { jobStateLabel } from '../lib/job-stage-rows';
import { gpuLabel } from '../lib/gpu-label';
import { shown } from '../lib/create-runtime-prefs';
import { workflowTitle } from '../lib/workflow-copy';
import { JobHistoryDetails } from './JobHistoryDetails';
import { JsonCodeBlock } from './JsonCodeBlock';
import { ReverseTagBreakdown } from './ReverseTagBreakdown';
import styles from '../gpu.module.css';

export function JobDetailInspector({
  detailId,
  detailError,
  inspectedJob,
  workflows = [],
  inDrawer = false,
  onOpenOutput,
  onApplyReverse,
  onClose,
}: {
  detailId: string;
  detailError: string;
  inspectedJob: GpuJob | null;
  workflows?: GpuWorkflow[];
  inDrawer?: boolean;
  onOpenOutput?: (assetId: string) => void;
  onApplyReverse?: (job: GpuJob) => void;
  onClose: () => void;
}) {
  const wfKey = inspectedJob?.job_kind === 'image_reverse' ? '' : inspectedJob?.workflow_key || '';
  const wfObj = wfKey
    ? (workflows.find((w) => w.workflow_key === wfKey && w.active) || workflows.find((w) => w.workflow_key === wfKey))
    : undefined;
  const wfName = wfKey ? workflowTitle(wfObj || { workflow_key: wfKey }) : '';
  const outputIds = (inspectedJob?.output_asset_ids || []).filter(Boolean);
  const isVideo = /i2v|video|ref2v|t2v/i.test(wfKey);
  const failureMessage = jobErrorMessage(inspectedJob);
  const failureRows = jobErrorRows(inspectedJob);
  const stateLower = String(inspectedJob?.state || '').toLowerCase();
  const isDone = stateLower === 'completed' || stateLower === 'succeeded';
  const isFailed = ['failed', 'failed_final', 'cancelled', 'cancelled_local', 'blocked'].includes(stateLower);

  const bodyContent = (
    <>
      {detailId && detailError && <p className="status error" role="alert">{detailError}</p>}
      {inspectedJob ? (
        <>
          <dl className={styles.kv}>
            {wfName && (
              <>
                <dt>工作流</dt>
                <dd title={wfKey}>
                  {wfName}
                  {inspectedJob.workflow_version != null && ` · v${inspectedJob.workflow_version}`}
                </dd>
              </>
            )}
            <dt>状态</dt><dd>{jobStateLabel(inspectedJob.state)}</dd>
            <dt>运行方式</dt>
            <dd>{inspectedJob.provider === 'mock' ? '离线模拟' : inspectedJob.provider === 'colab' ? 'Colab' : shown(inspectedJob.provider)}</dd>
            <dt>算力规格</dt>
            <dd>
              {inspectedJob.provider === 'hf_space' || inspectedJob.reverse_request?.target_mode === 'hf_space'
                ? 'HF Space 云端'
                : inspectedJob.reverse_request?.effective_spec.variant === 'VARIANT_CPU' ? 'CPU' : gpuLabel(inspectedJob)}
            </dd>
            <dt>创建时间</dt><dd>{formatInstanceTime(inspectedJob.created_at)}</dd>
          </dl>
          {inspectedJob.reverse_request && <ReverseDetails key={inspectedJob.id} job={inspectedJob} onApply={onApplyReverse} />}
          {inspectedJob.allocation_retry && (
            <details className="foldable" open={Boolean(inspectedJob.allocation_retry.active || ['exhausted', 'aborted'].includes(inspectedJob.allocation_retry.phase || ''))}>
              <summary>
                自动排队抢卡（已尝试 {inspectedJob.allocation_retry.attempt ?? 1} 次 · 重试 {inspectedJob.allocation_retry.retries_used ?? 0}/{inspectedJob.allocation_retry.max_retries ?? 20}）
              </summary>
              <div className="foldContent">
                <p className={inspectedJob.allocation_retry.active ? styles.retryInlineNote : 'muted small'}>
                  {formatAllocationRetryHeadline(inspectedJob.allocation_retry)}
                </p>
                {inspectedJob.allocation_retry.candidate_specs && inspectedJob.allocation_retry.candidate_specs.length > 0 && (
                  <p className="muted small">
                    候选显卡顺序：{inspectedJob.allocation_retry.candidate_specs.map((s) => formatRetrySpec(s)).join(' → ')}
                  </p>
                )}
                {inspectedJob.allocation_retry.excluded_accounts && Object.keys(inspectedJob.allocation_retry.excluded_accounts).length > 0 && (
                  <p className="muted small">
                    已移出账号：{Object.values(inspectedJob.allocation_retry.excluded_accounts).map((item) => `${item.alias || '账号'}（${item.code || '异常'}）`).join('、')}
                  </p>
                )}
                {Array.isArray(inspectedJob.allocation_retry.history) && inspectedJob.allocation_retry.history.length > 0 && (
                  <ul className={styles.retryHistoryList}>
                    {inspectedJob.allocation_retry.history.map((entry, idx) => {
                      const timeText = entry.at ? new Date(entry.at * 1000).toLocaleTimeString([], { hour12: false }) : '';
                      return (
                        <li key={`${entry.attempt}-${idx}`} className={styles.retryHistoryItem}>
                          <div className={styles.retryHistoryHead}>
                            <span className={styles.retryHistoryTitle}>
                              第 {entry.attempt} 次 · {entry.account_alias || entry.account_id || '账号'} · {formatRetrySpec(entry.spec)}
                            </span>
                            {timeText && <span className={styles.activityLogTime}>{timeText}</span>}
                          </div>
                          <p className={styles.retryHistoryDetail}>
                            {entry.error_message || entry.error_code || '分配失败'}
                          </p>
                        </li>
                      );
                    })}
                  </ul>
                )}
              </div>
            </details>
          )}
          {(failureMessage || failureRows.length > 0) && (
            <details className="foldable" open>
              <summary>失败诊断</summary>
              <div className="foldContent">
                {failureMessage && <p className="status error" role="alert">{failureMessage}</p>}
                {failureRows.length > 0 && (
                  <dl className={styles.kv}>
                    {failureRows.map((row) => (
                      <Fragment key={row.key}>
                        <dt>{row.label}</dt>
                        <dd>{row.mono ? <code>{row.value}</code> : row.value}</dd>
                      </Fragment>
                    ))}
                  </dl>
                )}
              </div>
            </details>
          )}
          {outputIds.length > 0 && onOpenOutput && (
            <div className={styles.outputStrip} aria-label="任务产出作品">
              {outputIds.slice(0, 4).map((assetId, idx) => (
                <button
                  key={assetId}
                  type="button"
                  className={styles.outputThumbBtn}
                  onClick={() => onOpenOutput(assetId)}
                >
                  {!isVideo && <img src={`/api/assets/${assetId}/thumbnail`} alt="" loading="lazy" />}
                  <span>查看作品{outputIds.length > 1 ? ` #${idx + 1}` : ''}</span>
                  <ArrowUpRight size={13} aria-hidden />
                </button>
              ))}
            </div>
          )}
          {inspectedJob.job_kind !== 'image_reverse' && <p className="muted small">{taskStatusNote(inspectedJob)}</p>}
          {Array.isArray(inspectedJob.attempts) && (
            <details className="foldable" open>
              <summary>执行记录</summary>
              <div className="foldContent">
                {inspectedJob.attempts.length ? inspectedJob.attempts.map((attempt: Record<string, unknown>) => (
                  <p key={String(attempt.id)}>
                    第 {String(attempt.attempt)} 次 · {jobStateLabel(String(attempt.state))}
                    {attempt.error_code ? ` · ${String(attempt.error_code)}` : ''}
                  </p>
                )) : <p className="muted">还没有开始执行</p>}
              </div>
            </details>
          )}
          {(inspectedJob.timings || inspectedJob.timing_details || inspectedJob.logs || inspectedJob.events) ? (
            <JobHistoryDetails job={inspectedJob} showErrorDetails={false} />
          ) : null}
          {inspectedJob.job_kind !== 'image_reverse' && stageSecondsTotal(jobDetailTimings(inspectedJob)) ? (
            <p className="muted small">
              各阶段相加约 {stageSecondsTotal(jobDetailTimings(inspectedJob))}。阶段按秒独立计时，可能重叠，不是工作流发布又额外等了这么久。
            </p>
          ) : null}
          {inspectedJob.job_kind !== 'image_reverse' && inspectedJob.resolved_params ? (
            <details className="foldable">
              <summary>本次使用的参数</summary>
              <div className="foldContent">
                <dl className={styles.kv}>
                  {promptCompositionRows(inspectedJob.prompt_composition).map((row) => (
                    <Fragment key={row.key}>
                      <dt>{row.label}</dt>
                      <dd>
                        {row.isJson && row.prettyJson
                          ? <JsonCodeBlock pretty={row.prettyJson} compact={row.compactJson} summary="展开 JSON" />
                          : row.value}
                      </dd>
                    </Fragment>
                  ))}
                  {paramRows(inspectedJob.resolved_params).map((row) => (
                    <Fragment key={row.key}>
                      <dt>{row.label}</dt>
                      <dd>
                        {row.isJson && row.prettyJson
                          ? <JsonCodeBlock pretty={row.prettyJson} compact={row.compactJson} summary="展开 JSON" />
                          : row.value}
                      </dd>
                    </Fragment>
                  ))}
                </dl>
              </div>
            </details>
          ) : null}
        </>
      ) : (
        <p className="muted small">
          {detailId ? (detailError ? '可重新选择任务以加载详情。' : '正在读取任务详情…') : '选择任务查看执行阶段、日志和生成参数。'}
        </p>
      )}
    </>
  );

  if (inDrawer) {
    return (
      <>
        <header className={styles.drawerHeader}>
          <div className={styles.drawerTitleGroup}>
            <div className={styles.drawerTitleRow}>
              <h3>任务详情{detailId && ` · ${detailId.slice(0, 8)}`}</h3>
              {inspectedJob && (
                <span className={`pill ${isDone ? 'solid' : isFailed ? 'danger' : ''}`}>
                  {jobStateLabel(inspectedJob.state)}
                </span>
              )}
            </div>
            {inspectedJob && (
              <span className="muted small">
                {inspectedJob.job_kind === 'image_reverse'
                  ? (inspectedJob.reverse_request?.model_label || '图片反推')
                  : wfName || inspectedJob.id}
                {' · '}
                {formatInstanceTime(inspectedJob.created_at)}
              </span>
            )}
          </div>
          <div className={styles.drawerHeaderActions}>
            <button className={styles.iconGhost} type="button" aria-label="关闭任务详情" onClick={onClose}>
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
        <h2>任务详情{detailId && ` · ${detailId.slice(0, 8)}`}</h2>
        {detailId && (
          <button className={styles.iconGhost} type="button" aria-label="关闭任务详情" onClick={onClose}>
            <X size={18} aria-hidden />
          </button>
        )}
      </div>
      {bodyContent}
    </>
  );
}


function ReverseDetails({ job, onApply }: { job: GpuJob; onApply?: (job: GpuJob) => void }) {
  const [notice, setNotice] = useState('');
  const [openSession, setOpenSession] = useState(false);
  const [session, setSession] = useState<Awaited<ReturnType<typeof getReverseNativeSession>> | null>(null);
  const [sessionError, setSessionError] = useState('');
  const [thumbError, setThumbError] = useState(false);
  const [zoomThumb, setZoomThumb] = useState(false);
  const request = job.reverse_request!;
  const source = request.source_summary;
  const sourceLabel = source && { upload: '临时上传', url: 'URL 图片', asset: '作品或参考图' }[source.source_kind];
  const result = job.reverse_result;
  const isDual = Boolean(result && (result.format === 'dual' || (result.caption_text != null && result.tags_text != null)));
  const hasThumb = Boolean(source?.has_thumbnail && !thumbError);
  const thumbUrl = hasThumb ? reverseJobThumbnailUrl(job.id) : '';
  const hasStructuredBreakdown = Boolean(
    result && ((result.tags && result.tags.length > 0) || (result.ratings && result.ratings.length > 0)),
  );

  useEffect(() => {
    setThumbError(false);
    setZoomThumb(false);
  }, [job.id, source?.has_thumbnail]);

  useEffect(() => {
    if (!zoomThumb) return;
    function onKeyDown(event: KeyboardEvent) {
      if (event.key === 'Escape') {
        event.stopPropagation();
        setZoomThumb(false);
      }
    }
    window.addEventListener('keydown', onKeyDown, true);
    return () => window.removeEventListener('keydown', onKeyDown, true);
  }, [zoomThumb]);

  async function copy(text: string, label = '已复制提示词') {
    try {
      await navigator.clipboard.writeText(text);
      setNotice(label);
    } catch {
      setNotice('无法访问剪贴板，请手动复制');
    }
  }

  async function showSession() {
    setOpenSession(true);
    setSessionError('');
    try { setSession(await getReverseNativeSession(job.id)); }
    catch (cause) { setSessionError(apiMessage(cause)); }
  }

  return <section className={styles.stack} aria-label="图片反推详情">
    {hasThumb && (
      <div className={styles.reverseDetailThumbCard}>
        <button
          type="button"
          className={styles.reverseDetailThumbBtn}
          aria-label="放大查看反推缩略图"
          onClick={() => setZoomThumb(true)}
        >
          <img
            className={styles.reverseDetailThumb}
            src={thumbUrl}
            alt="反推原图缩略图"
            loading="lazy"
            onError={() => setThumbError(true)}
          />
          <span className={styles.reverseDetailThumbZoom} aria-hidden="true">
            <Maximize2 size={12} />
          </span>
        </button>
        <div className={styles.reverseDetailThumbMeta}>
          <strong className="small">{sourceLabel || '反推图片'}</strong>
          {source && (
            <span className="muted small">
              {source.source_host ? `${source.source_host} · ` : ''}{source.orig_width} × {source.orig_height}
            </span>
          )}
          <span className="muted small">低清缩略图（清理任务记录时同步删除）</span>
        </div>
      </div>
    )}
    {zoomThumb && hasThumb && (
      <div
        className={styles.reverseThumbLightbox}
        role="dialog"
        data-lightbox="true"
        aria-label="放大查看反推缩略图"
        onClick={() => setZoomThumb(false)}
      >
        <button
          type="button"
          className={styles.reverseThumbLightboxClose}
          aria-label="关闭大图预览"
          onClick={() => setZoomThumb(false)}
        >
          <X size={18} />
        </button>
        <img
          src={thumbUrl}
          alt="反推原图缩略图"
          onClick={(e) => e.stopPropagation()}
          onError={() => {
            setThumbError(true);
            setZoomThumb(false);
          }}
        />
      </div>
    )}
    <dl className={styles.kv}>
      <dt>图片反推</dt><dd>{request.model_label}</dd>
      {request.tag_model_key && <><dt>标签模型</dt><dd>{request.tag_model_key === request.model_key
        ? `${request.tag_model_label || request.model_label}（同模型二次推理）`
        : (request.tag_model_label || request.tag_model_key)}</dd></>}
      <dt>输出风格</dt><dd>{formatReverseStyleLabel(request)}</dd>
      <dt>算力来源</dt>
      <dd>
        {job.provider === 'hf_space' || request.target_mode === 'hf_space'
          ? `云端免费（HF Space${request.hf_space_custom ? ' · 自定义' : ' · 官方默认'}）`
          : request.borrowed_native ? '借用原生域' : request.target_mode === 'create_new' ? '新建创作实例' : '复用创作实例'}
      </dd>
      {(request.wd14_general_mcut || request.wd14_character_mcut) && (
        <>
          <dt>MCut 自适应</dt>
          <dd>
            {[
              request.wd14_general_mcut
                ? `通用${result?.effective_general_threshold != null ? `（${result.effective_general_threshold.toFixed(2)}）` : ''}`
                : '',
              request.wd14_character_mcut
                ? `角色${result?.effective_character_threshold != null ? `（${result.effective_character_threshold.toFixed(2)}）` : ''}`
                : '',
            ].filter(Boolean).join(' · ')}
          </dd>
        </>
      )}
      {request.extra_instruction && <><dt>附加指令</dt><dd>{request.extra_instruction}</dd></>}
      {request.workflow_binding && <><dt>工作流绑定</dt><dd>{request.workflow_binding.workflow_key} · v{request.workflow_binding.workflow_version}</dd></>}
      {source && <><dt>原图来源</dt><dd>{sourceLabel}{source.source_host && ` · ${source.source_host}`} · {source.orig_width} × {source.orig_height}</dd></>}
      <dt>CU 账单</dt>
      <dd>{job.cu_accounting_mode === 'external_free' || job.provider === 'hf_space'
        ? '云端免费 · 0 CU（不消耗 Colab 算力）'
        : job.cu_accounting_mode === 'native_session_reference'
        ? `计入原生会话总账（非独立扣费）${job.estimated_reference_cu != null ? ` · 本次区间参考估算约 ${job.estimated_reference_cu.toFixed(4)} CU` : ''}`
        : job.provider === 'mock' ? '离线模拟 · 0 CU' : job.actual_units != null
          ? `创作会话分摊 · 实扣 ${job.actual_units.toFixed(4)} CU` : '创作会话分摊 · 待对账'}
      </dd>
    </dl>
    {job.borrowed_native_session_id && job.provider === 'colab' &&
      <a href={`#native-cu-${job.id}`} className="button secondary small" onClick={(event) => {
        event.preventDefault(); void showSession();
      }}>查看原生会话明细</a>}
    {openSession && <div id={`native-cu-${job.id}`} className={styles.reverseNotice} role="region" aria-label="原生会话明细">
      {session ? <dl className={styles.kv}>
        <dt>会话</dt><dd>{session.id}</dd>
        <dt>规格</dt><dd>{session.gpu_label}</dd>
        <dt>开始</dt><dd>{new Date(session.started_at * 1000).toLocaleString()}</dd>
        {session.ended_at && <><dt>结束</dt><dd>{new Date(session.ended_at * 1000).toLocaleString()}</dd></>}
        <dt>会话实扣</dt><dd>{session.actual_cu?.toFixed(4) ?? '待对账'} CU</dd>
      </dl> : <span role="status">{sessionError || '正在读取账单…'}</span>}
    </div>}
    {result && (isDual ? <>
      <div className={styles.reverseResultBlock}>
        <strong className="small">自然语言</strong>
        <pre className={styles.reverseResultText}>{result.caption_text}</pre>
      </div>
      <div className={styles.reverseResultBlock}>
        <strong className="small">Danbooru 标签</strong>
        <pre className={styles.reverseResultText}>{result.tags_text || '（当前阈值下无命中标签）'}</pre>
      </div>
      <div className={styles.reverseActions}>
        <button type="button" className="button secondary small" disabled={!result.caption_text} onClick={() => void copy(result.caption_text || '', '已复制自然语言')}>复制自然语言</button>
        <button type="button" className="button secondary small" disabled={!result.tags_text} onClick={() => void copy(result.tags_text || '', '已复制 Danbooru 标签')}>复制标签</button>
        <button type="button" className="button secondary small" disabled={!result.prompt_text} onClick={() => void copy(result.prompt_text, '已复制合并提示词')}>复制合并结果</button>
        {onApply && <button type="button" className="button small" onClick={() => onApply(job)}>填入创作页提示词</button>}
      </div>
      {notice && <p role="status" className="small muted">{notice}</p>}
    </> : <>
      <pre className={styles.reverseResultText}>{result.prompt_text || '（当前阈值下无命中标签，可点击下方按钮打开弹窗零算力调低阈值）'}</pre>
      {result.json_valid === false && <p className="muted small">JSON 结果需在回填窗口修正。</p>}
      <div className={styles.reverseActions}>
        <button type="button" className="button secondary small" disabled={!result.prompt_text} onClick={() => void copy(result.prompt_text)}>复制提示词</button>
        {onApply && <button type="button" className="button small" onClick={() => onApply(job)}>填入创作页提示词</button>}
      </div>
      {notice && <p role="status" className="small muted">{notice}</p>}
    </>)}
    {hasStructuredBreakdown && result && (
      <ReverseTagBreakdown
        result={result}
        mode="readonly"
        showZh
        filterOptions={{
          generalThreshold: request.wd14_general_threshold ?? 0.35,
          characterThreshold: request.wd14_character_threshold ?? 0.85,
          generalMcut: Boolean(request.wd14_general_mcut),
          characterMcut: Boolean(request.wd14_character_mcut),
          generalFloor: result.general_candidate_floor ?? result.candidate_floor ?? 0.15,
          characterFloor: result.character_candidate_floor ?? result.candidate_floor ?? 0.15,
          keepRating: request.wd14_keep_rating ?? false,
          replaceUnderscores: request.wd14_replace_underscores ?? true,
          blockedTagsText: '',
          blacklistEnabled: false,
          manualOverrides: {},
        }}
      />
    )}
  </section>;
}
