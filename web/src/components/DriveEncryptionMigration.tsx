import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  AlertTriangle,
  ArrowLeftRight,
  CheckCircle2,
  FolderOpen,
  HardDrive,
  Pause,
  Play,
  RefreshCw,
  RotateCcw,
  ShieldAlert,
  Sparkles,
  XCircle,
} from 'lucide-react';
import { Segmented } from './ui';
import {
  DRIVE_ENCRYPTION_MIGRATION_CATEGORIES,
  PLAINTEXT_EXPOSURE_WARNING,
  canPreviewMigrationDirection,
  canStartMigrationFromPreview,
  controlDriveEncryptionMigrationJob,
  formatMigrationBytes,
  generateMigrationIdempotencyKey,
  getDriveEncryptionMigrationJob,
  isActiveMigrationJobState,
  listDriveEncryptionMigrationJobs,
  migrationCategoryLabel,
  migrationDirectionLabel,
  migrationJobStateLabel,
  migrationProgressPercent,
  previewDriveEncryptionMigration,
  startDriveEncryptionMigration,
  type DriveEncryptionHistoryInputMode,
  type DriveEncryptionMigrationAction,
  type DriveEncryptionMigrationCategory,
  type DriveEncryptionMigrationDirection,
  type DriveEncryptionMigrationJob,
  type DriveEncryptionMigrationPreview,
  type DriveEncryptionStatus,
} from '../lib/drive-encryption-api';
import { apiMessage } from '../lib/gpu-api';
import { formatDateTime } from '../lib/ui-helpers';

export function DriveEncryptionMigration({
  statusData,
  canEdit,
  effectiveAccountId,
  onRefreshStatus,
  onAuthError,
}: {
  statusData: DriveEncryptionStatus;
  canEdit: boolean;
  effectiveAccountId?: string;
  onRefreshStatus: () => Promise<void>;
  onAuthError: (cause: unknown) => void;
}) {
  const previewRequest = useRef<AbortController | null>(null);

  // Preview options
  const [selectedCategories, setSelectedCategories] = useState<DriveEncryptionMigrationCategory[]>([
    ...DRIVE_ENCRYPTION_MIGRATION_CATEGORIES,
  ]);
  const [historyInputMode, setHistoryInputMode] = useState<DriveEncryptionHistoryInputMode>('keep');

  // Current preview + per-preview idempotency key & confirmations
  const [preview, setPreview] = useState<DriveEncryptionMigrationPreview | null>(null);
  const [previewIdemKey, setPreviewIdemKey] = useState<string>('');
  const [confirmed, setConfirmed] = useState(false);
  const [confirmPlaintextExposure, setConfirmPlaintextExposure] = useState(false);
  const [confirmTrashHistoryInput, setConfirmTrashHistoryInput] = useState(false);
  const [selectedEmptyDirIds, setSelectedEmptyDirIds] = useState<string[]>([]);
  const [confirmTrashEmptyDirs, setConfirmTrashEmptyDirs] = useState(false);

  // Jobs list + selected job detail
  const [jobs, setJobs] = useState<DriveEncryptionMigrationJob[]>([]);
  const [selectedJobId, setSelectedJobId] = useState<string>('');
  const [selectedJobDetail, setSelectedJobDetail] = useState<DriveEncryptionMigrationJob | null>(null);

  // Action feedback
  const [busyAction, setBusyAction] = useState<string>('');
  const [notice, setNotice] = useState('');
  const [error, setError] = useState('');

  useEffect(() => () => previewRequest.current?.abort(), []);

  function clearPreview() {
    setPreview(null);
    setPreviewIdemKey('');
    setConfirmed(false);
    setConfirmPlaintextExposure(false);
    setConfirmTrashHistoryInput(false);
    setSelectedEmptyDirIds([]);
    setConfirmTrashEmptyDirs(false);
    setNotice('');
  }

  const loadJobs = useCallback(
    async (preferredJobId?: string) => {
      try {
        const res = await listDriveEncryptionMigrationJobs({
          accountId: effectiveAccountId,
          limit: 10,
        });
        const list = res.jobs || [];
        setJobs(list);
        const targetId =
          preferredJobId
          || selectedJobId
          || statusData.active_migration_job?.id
          || list[0]?.id
          || '';
        if (targetId) {
          setSelectedJobId(targetId);
          const detail = await getDriveEncryptionMigrationJob(targetId, { includeItems: true });
          setSelectedJobDetail(detail);
        } else {
          setSelectedJobDetail(null);
        }
      } catch (cause) {
        setError(apiMessage(cause));
      }
    },
    [effectiveAccountId, selectedJobId, statusData.active_migration_job?.id],
  );

  useEffect(() => {
    void loadJobs();
  }, [loadJobs]);

  const hasRunningOrQueued = useMemo(
    () =>
      jobs.some((j) => j.state === 'queued' || j.state === 'running')
      || selectedJobDetail?.state === 'queued'
      || selectedJobDetail?.state === 'running',
    [jobs, selectedJobDetail?.state],
  );

  // Poll active jobs automatically every 2.5s until paused or terminal
  useEffect(() => {
    if (!hasRunningOrQueued) return;
    const timer = window.setInterval(() => {
      void (async () => {
        try {
          const res = await listDriveEncryptionMigrationJobs({
            accountId: effectiveAccountId,
            limit: 10,
          });
          const list = res.jobs || [];
          setJobs(list);
          if (selectedJobId) {
            const detail = await getDriveEncryptionMigrationJob(selectedJobId, { includeItems: true });
            setSelectedJobDetail(detail);
            if (!isActiveMigrationJobState(detail.state) || detail.state === 'paused') {
              await onRefreshStatus();
            }
          }
        } catch {
          // Ignore transient polling failures
        }
      })();
    }, 2500);
    return () => window.clearInterval(timer);
  }, [hasRunningOrQueued, effectiveAccountId, selectedJobId, onRefreshStatus]);

  const encryptGate = useMemo(
    () => canPreviewMigrationDirection(statusData, 'encrypt'),
    [statusData],
  );
  const rekeyGate = useMemo(
    () => canPreviewMigrationDirection(statusData, 'rekey'),
    [statusData],
  );
  const decryptGate = useMemo(
    () => canPreviewMigrationDirection(statusData, 'decrypt'),
    [statusData],
  );
  const startGate = useMemo(
    () =>
      canStartMigrationFromPreview({
        status: statusData,
        preview,
        selectedCategories,
        historyInputMode,
        confirmed,
        confirmPlaintextExposure,
        confirmTrashHistoryInput,
        selectedEmptyDirIds,
        confirmTrashEmptyDirs,
      }),
    [
      statusData,
      preview,
      selectedCategories,
      historyInputMode,
      confirmed,
      confirmPlaintextExposure,
      confirmTrashHistoryInput,
      selectedEmptyDirIds,
      confirmTrashEmptyDirs,
    ],
  );

  function toggleCategory(cat: DriveEncryptionMigrationCategory) {
    if (selectedCategories.length === 1 && selectedCategories.includes(cat)) return;
    clearPreview();
    setSelectedCategories((prev) => {
      if (prev.includes(cat)) {
        return prev.filter((item) => item !== cat);
      }
      return [...prev, cat];
    });
  }

  function toggleEmptyDir(folderId: string) {
    setSelectedEmptyDirIds((prev) =>
      prev.includes(folderId) ? prev.filter((id) => id !== folderId) : [...prev, folderId],
    );
  }

  async function handleRunPreview(direction: DriveEncryptionMigrationDirection) {
    if (!canEdit || busyAction) return;
    clearPreview();
    const controller = new AbortController();
    previewRequest.current = controller;
    setBusyAction(`preview:${direction}`);
    setError('');
    try {
      const res = await previewDriveEncryptionMigration({
        signal: controller.signal,
        accountId: effectiveAccountId,
        direction,
        categories: selectedCategories,
        history_input_mode: direction === 'encrypt' ? historyInputMode : 'keep',
      });
      if (controller.signal.aborted) return;
      setPreview(res);
      setPreviewIdemKey(generateMigrationIdempotencyKey(direction));
      setNotice(
        `已完成「${migrationDirectionLabel(direction)}」预检：共 ${res.total_files} 个待处理文件（明文 ${formatMigrationBytes(res.total_plain_bytes)}）。`,
      );
    } catch (cause) {
      if (!controller.signal.aborted) setError(apiMessage(cause));
    } finally {
      previewRequest.current = null;
      setBusyAction('');
    }
  }

  async function handleStartMigration() {
    if (!canEdit || !preview || !startGate.allowed || busyAction) return;
    setBusyAction('start');
    setError('');
    setNotice('');
    try {
      const idemKey = previewIdemKey || generateMigrationIdempotencyKey(preview.direction);
      const job = await startDriveEncryptionMigration({
        accountId: effectiveAccountId,
        preview_id: preview.preview_id,
        confirmed: true,
        idempotency_key: idemKey,
        confirm_plaintext_exposure: preview.direction === 'decrypt' ? confirmPlaintextExposure : false,
        confirm_trash_history_input:
          preview.direction === 'encrypt' && preview.history_input_mode === 'trash'
            ? confirmTrashHistoryInput
            : false,
        confirm_trash_empty_dirs: selectedEmptyDirIds.length > 0 ? confirmTrashEmptyDirs : false,
        empty_dir_ids: selectedEmptyDirIds.length > 0 ? selectedEmptyDirIds : undefined,
      });
      clearPreview();
      setSelectedJobId(job.id);
      setSelectedJobDetail(job);
      setNotice(`已提交「${migrationDirectionLabel(job.direction)}」任务 ${job.id}，后台正以并发 1 逐文件流式执行。`);
      await Promise.all([onRefreshStatus(), loadJobs(job.id)]);
    } catch (cause) {
      onAuthError(cause);
      setError(apiMessage(cause));
    } finally {
      setBusyAction('');
    }
  }

  async function handleControlJob(jobId: string, action: DriveEncryptionMigrationAction) {
    if (!canEdit || busyAction) return;
    setBusyAction(`control:${action}`);
    setError('');
    setNotice('');
    try {
      const updated = await controlDriveEncryptionMigrationJob(jobId, action);
      setSelectedJobDetail(updated);
      const actionLabel: Record<DriveEncryptionMigrationAction, string> = {
        pause: '已暂停迁移任务',
        resume: '已恢复迁移任务排队执行',
        'retry-failed': '已将失败项重新加入队列重试',
        cancel: '已取消迁移任务（已提交项可通过反向任务安全回滚）',
      };
      setNotice(`${actionLabel[action]}（${updated.id}）。`);
      await Promise.all([onRefreshStatus(), loadJobs(updated.id)]);
    } catch (cause) {
      onAuthError(cause);
      setError(apiMessage(cause));
    } finally {
      setBusyAction('');
    }
  }

  const activeOrSelectedJob = selectedJobDetail;
  const activeJobPct = migrationProgressPercent(activeOrSelectedJob?.progress);
  const failedOrConflictItems = useMemo(
    () =>
      (activeOrSelectedJob?.items || []).filter(
        (it) => it.state === 'failed' || it.state === 'conflict',
      ),
    [activeOrSelectedJob?.items],
  );
  const needsTrashInputConfirm = Boolean(
    preview
    && preview.direction === 'encrypt'
    && preview.history_input_mode === 'trash'
    && (preview.per_category.input?.count ?? 0) > 0,
  );

  return (
    <div style={{ display: 'grid', gap: 12 }}>
      {error && (
        <p className="status error" role="alert" style={{ margin: 0 }}>
          {error}
        </p>
      )}
      {notice && (
        <p className="status ok" role="status" style={{ margin: 0 }}>
          {notice}
        </p>
      )}

      {/* 存量加密迁移区 */}
      <section
        aria-label="存量文件加密迁移"
        style={{
          padding: '12px',
          borderRadius: 10,
          border: '1px solid var(--line, rgba(255,255,255,0.1))',
          display: 'grid',
          gap: 12,
        }}
      >
        <div
          style={{
            display: 'flex',
            flexWrap: 'wrap',
            alignItems: 'center',
            justifyContent: 'space-between',
            gap: 8,
          }}
        >
          <div>
            <strong style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}>
              <Sparkles size={15} strokeWidth={1.7} aria-hidden />
              存量文件加密迁移
            </strong>
            <p className="muted small" style={{ margin: '2px 0 0' }}>
              直连 Google Drive 枚举 6 类目录及非媒体附属文件，先预览数量、空间与冲突再执行；原件仅移入回收站，永不永久删除。
            </p>
          </div>
          <button
            type="button"
            className="button small"
            disabled={!canEdit || !encryptGate.allowed || Boolean(busyAction)}
            onClick={() => void handleRunPreview('encrypt')}
          >
            <ArrowLeftRight size={14} strokeWidth={1.6} aria-hidden />
            {busyAction === 'preview:encrypt' ? '枚举预览中…' : '预览存量加密'}
          </button>
        </div>

        {busyAction.startsWith('preview:') && (
          <div className="small muted" role="status">
            正在扫描 Drive，大型目录可能需要几分钟。
            <button type="button" className="button ghost small" onClick={() => previewRequest.current?.abort()}>
              停止等待
            </button>
          </div>
        )}

        {!encryptGate.allowed && encryptGate.reason && (
          <p className="muted small" style={{ margin: 0 }}>
            迁移前提：{encryptGate.reason}
          </p>
        )}

        {/* 迁移类别选择 */}
        <div style={{ display: 'grid', gap: 6 }}>
          <span className="small" style={{ fontWeight: 600 }}>
            扫描与迁移类别（默认覆盖全部 6 类）
          </span>
          <div style={{ display: 'flex', flexWrap: 'wrap', gap: 10 }}>
            {DRIVE_ENCRYPTION_MIGRATION_CATEGORIES.map((cat) => (
              <label
                key={cat}
                className="small"
                style={{ display: 'inline-flex', alignItems: 'center', gap: 6, cursor: 'pointer' }}
              >
                <input
                  type="checkbox"
                  checked={selectedCategories.includes(cat)}
                  disabled={Boolean(busyAction)}
                  onChange={() => toggleCategory(cat)}
                />
                <span>{migrationCategoryLabel(cat)}</span>
              </label>
            ))}
          </div>
        </div>

        {/* 历史输入独立策略选择 */}
        <div style={{ display: 'grid', gap: 6 }}>
          <span className="small" style={{ fontWeight: 600 }}>
            历史明文参考图处理策略（input/）
          </span>
          <Segmented<DriveEncryptionHistoryInputMode>
            ariaLabel="历史明文参考图处理策略"
            value={historyInputMode}
            onChange={(mode) => {
              if (mode !== historyInputMode) clearPreview();
              setHistoryInputMode(mode);
            }}
            options={[
              {
                value: 'keep',
                label: '保留明文（默认）',
                sub: '不迁移也不删除历史 input/',
                disabled: Boolean(busyAction),
              },
              {
                value: 'encrypt',
                label: '加密迁移',
                sub: '转存至 input/_enc/ 并保留原件入回收站',
                disabled: Boolean(busyAction),
              },
              {
                value: 'trash',
                label: '移入回收站',
                sub: '独立显式清理授权，不作普通加密步骤',
                disabled: Boolean(busyAction),
              },
            ]}
          />
        </div>
      </section>

      {/* 预览报告与确认启动区 */}
      {preview && (
        <section
          aria-label="迁移预览报告"
          style={{
            padding: '12px',
            borderRadius: 10,
            border: '1px solid var(--line-strong, rgba(255,255,255,0.22))',
            background: 'var(--bg-subtle, rgba(255,255,255,0.03))',
            display: 'grid',
            gap: 10,
          }}
        >
          <div
            style={{
              display: 'flex',
              flexWrap: 'wrap',
              alignItems: 'center',
              justifyContent: 'space-between',
              gap: 8,
            }}
          >
            <div style={{ display: 'flex', flexWrap: 'wrap', alignItems: 'center', gap: 8 }}>
              <strong>预览报告：{migrationDirectionLabel(preview.direction)}</strong>
              <span className={preview.confirmable ? 'pill solid' : 'pill danger'}>
                {preview.confirmable ? '可确认执行' : '存在阻塞项'}
              </span>
              <span className="muted small">
                批次 <code>{preview.preview_id}</code> · 有效期至 {formatDateTime(preview.expires_at)}
              </span>
            </div>
            <button
              type="button"
              className="button ghost small"
              disabled={Boolean(busyAction)}
              onClick={clearPreview}
            >
              关闭预览
            </button>
          </div>

          {preview.blocking_reasons.length > 0 && (
            <div className="status error" role="alert" style={{ margin: 0, display: 'grid', gap: 4 }}>
              <strong>存在阻塞原因，已禁止启动：</strong>
              {preview.blocking_reasons.map((b, i) => (
                <span key={`${b.code}-${i}`} className="small">
                  • [{b.code}] {b.message}
                </span>
              ))}
            </div>
          )}

          {/* 空间与配额评估 */}
          <div
            style={{
              display: 'grid',
              gridTemplateColumns: 'repeat(auto-fit, minmax(220px, 1fr))',
              gap: 8,
            }}
          >
            <div
              style={{
                padding: '8px 10px',
                borderRadius: 8,
                border: '1px solid var(--line, rgba(255,255,255,0.1))',
                display: 'grid',
                gap: 4,
              }}
            >
              <span className="small" style={{ fontWeight: 600, display: 'inline-flex', alignItems: 'center', gap: 6 }}>
                <HardDrive size={14} strokeWidth={1.6} aria-hidden />
                云端配额估算（含回收站原件）
              </span>
              <span className="small">
                待处理：{preview.total_files} 个文件 · 明文 {formatMigrationBytes(preview.total_plain_bytes)}
              </span>
              <span className="small muted">
                预计额外云端占用：{formatMigrationBytes(preview.estimated_extra_cloud_bytes)} · Drive 剩余：
                {preview.quota.available === null ? '无上限/未知' : formatMigrationBytes(preview.quota.available)}
              </span>
              {!preview.quota.sufficient && (
                <span className="small" style={{ color: 'var(--warn, #f59e0b)' }}>
                  配额不足：绝不自动清空回收站，执行时将自动暂停并支持分批完成。
                </span>
              )}
            </div>

            <div
              style={{
                padding: '8px 10px',
                borderRadius: 8,
                border: '1px solid var(--line, rgba(255,255,255,0.1))',
                display: 'grid',
                gap: 4,
              }}
            >
              <span className="small" style={{ fontWeight: 600 }}>
                VPS 本地暂存空间
              </span>
              <span className="small">
                可用空间：{formatMigrationBytes(preview.vps_disk.free_bytes)}
              </span>
              <span className="small muted">
                单文件峰值需求：{formatMigrationBytes(preview.vps_disk.max_single_file_required_bytes)}（含安全余量{' '}
                {formatMigrationBytes(preview.vps_disk.safety_margin_bytes)}）
              </span>
              {!preview.vps_disk.sufficient && (
                <span className="small" style={{ color: 'var(--warn, #f59e0b)' }}>
                  本地空间紧张：处理到大文件时将自动暂停待清理。
                </span>
              )}
            </div>
          </div>

          {/* 分类统计表 */}
          <div style={{ overflowX: 'auto' }}>
            <table style={{ width: '100%', borderCollapse: 'collapse', fontSize: '0.82rem' }}>
              <thead>
                <tr style={{ textAlign: 'left', borderBottom: '1px solid var(--line, rgba(255,255,255,0.12))' }}>
                  <th style={{ padding: '6px 8px' }}>类别</th>
                  <th style={{ padding: '6px 8px' }}>待处理数</th>
                  <th style={{ padding: '6px 8px' }}>明文字节</th>
                  <th style={{ padding: '6px 8px' }}>预计额外云端空间</th>
                  <th style={{ padding: '6px 8px' }}>已符合目标</th>
                </tr>
              </thead>
              <tbody>
                {Object.entries(preview.per_category).map(([cat, stats]) => (
                  <tr
                    key={cat}
                    style={{ borderBottom: '1px solid var(--line, rgba(255,255,255,0.06))' }}
                  >
                    <td style={{ padding: '6px 8px' }}>{migrationCategoryLabel(cat)}</td>
                    <td style={{ padding: '6px 8px' }}>{stats.count}</td>
                    <td style={{ padding: '6px 8px' }}>{formatMigrationBytes(stats.plain_bytes)}</td>
                    <td style={{ padding: '6px 8px' }}>{formatMigrationBytes(stats.estimated_extra_cloud_bytes)}</td>
                    <td style={{ padding: '6px 8px' }}>{stats.already_target_count}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          {/* 冲突、缺钥与不可读告警 */}
          {preview.conflicts.length > 0 && (
            <div className="status warn" role="status" style={{ margin: 0, display: 'grid', gap: 4 }}>
              <strong>检测到 {preview.conflicts.length} 项冲突或已被替代的旧明文（不会自动覆盖新版本）：</strong>
              {preview.conflicts.slice(0, 8).map((c, idx) => (
                <span key={`${c.reason}-${idx}`} className="small">
                  • [{c.reason}] {c.message}
                </span>
              ))}
              {preview.conflicts.length > 8 && (
                <span className="small muted">…… 其余 {preview.conflicts.length - 8} 项冲突已省略</span>
              )}
            </div>
          )}

          {preview.missing_keys.length > 0 && (
            <div className="status warn" role="status" style={{ margin: 0, display: 'grid', gap: 4 }}>
              <strong>存在缺钥密文：</strong>
              {preview.missing_keys.map((mk) => (
                <span key={mk.key_id} className="small">
                  • 指纹 <code>{mk.key_id}</code>（{mk.count} 个文件）
                </span>
              ))}
            </div>
          )}

          {preview.unreadable_files.length > 0 && (
            <div className="status warn" role="status" style={{ margin: 0, display: 'grid', gap: 4 }}>
              <strong>存在 {preview.unreadable_files.length} 个损坏或不可读文件（已隔离保护）：</strong>
              {preview.unreadable_files.slice(0, 6).map((uf) => (
                <span key={uf.file_id} className="small">
                  • {uf.relpath || uf.file_id}（{uf.status || 'unreadable'}）
                </span>
              ))}
            </div>
          )}

          {/* 遗留空明文目录单独确认 */}
          {preview.empty_dirs.length > 0 && (
            <div
              style={{
                padding: '8px 10px',
                borderRadius: 8,
                border: '1px solid var(--line, rgba(255,255,255,0.12))',
                display: 'grid',
                gap: 6,
              }}
            >
              <strong className="small" style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}>
                <FolderOpen size={14} strokeWidth={1.6} aria-hidden />
                遗留空明文子目录（可选清理，复核为空后才移入回收站）
              </strong>
              <div style={{ display: 'flex', flexWrap: 'wrap', gap: 8 }}>
                {preview.empty_dirs.map((ed) => (
                  <label
                    key={ed.folder_id}
                    className="small"
                    style={{ display: 'inline-flex', alignItems: 'center', gap: 6, cursor: 'pointer' }}
                  >
                    <input
                      type="checkbox"
                      checked={selectedEmptyDirIds.includes(ed.folder_id)}
                      onChange={() => toggleEmptyDir(ed.folder_id)}
                    />
                    <code>
                      {ed.category}/{ed.relpath}
                    </code>
                  </label>
                ))}
              </div>
              {selectedEmptyDirIds.length > 0 && (
                <label className="small" style={{ display: 'inline-flex', alignItems: 'center', gap: 6, cursor: 'pointer' }}>
                  <input
                    type="checkbox"
                    checked={confirmTrashEmptyDirs}
                    onChange={(e) => setConfirmTrashEmptyDirs(e.target.checked)}
                  />
                  <span>确认将以上选中的 {selectedEmptyDirIds.length} 个遗留空明文目录复核为空后移入回收站</span>
                </label>
              )}
            </div>
          )}

          {/* 风险提示列表 */}
          {preview.warnings.length > 0 && (
            <div className="muted small" style={{ display: 'grid', gap: 3 }}>
              {preview.warnings.map((w, idx) => (
                <span key={idx}>• {w}</span>
              ))}
            </div>
          )}

          {/* 独立二次确认区 */}
          <div style={{ display: 'grid', gap: 8 }}>
            {preview.direction === 'decrypt' && (
              <div className="status error" role="alert" style={{ margin: 0, display: 'grid', gap: 6 }}>
                <div style={{ display: 'flex', alignItems: 'center', gap: 6, fontWeight: 600 }}>
                  <ShieldAlert size={15} strokeWidth={1.7} aria-hidden />
                  <span>高风险二次确认：明文暴露风险</span>
                </div>
                <span className="small">{PLAINTEXT_EXPOSURE_WARNING}</span>
                {!statusData.reauth?.recent && (
                  <span className="small">
                    当前尚未完成近期身份重认证，请先在上方「高敏感操作需完成本人近期重新认证」验证身份。
                  </span>
                )}
                <label className="small" style={{ display: 'inline-flex', alignItems: 'flex-start', gap: 8, cursor: 'pointer' }}>
                  <input
                    type="checkbox"
                    checked={confirmPlaintextExposure}
                    onChange={(e) => setConfirmPlaintextExposure(e.target.checked)}
                  />
                  <span>我已充分理解明文文件名、内容、提示词与预览将重新暴露给 Google Drive，确认执行解密回滚。</span>
                </label>
              </div>
            )}

            {needsTrashInputConfirm && (
              <label className="small" style={{ display: 'inline-flex', alignItems: 'flex-start', gap: 8, cursor: 'pointer' }}>
                <input
                  type="checkbox"
                  checked={confirmTrashHistoryInput}
                  onChange={(e) => setConfirmTrashHistoryInput(e.target.checked)}
                />
                <span>
                  【独立清理授权】我确认将 {preview.per_category.input?.count ?? 0} 个历史明文 <code>input/</code> 参考图移入 Google Drive 回收站。
                </span>
              </label>
            )}

            <label className="small" style={{ display: 'inline-flex', alignItems: 'flex-start', gap: 8, cursor: 'pointer' }}>
              <input
                type="checkbox"
                checked={confirmed}
                onChange={(e) => setConfirmed(e.target.checked)}
              />
              <span>
                我已核对本次预览范围与空间估算，确认原件仅移入回收站（永不永久删除）且回收站仍占 Drive 配额。
              </span>
            </label>
          </div>

          <div style={{ display: 'flex', flexWrap: 'wrap', alignItems: 'center', justifyContent: 'space-between', gap: 8 }}>
            <span className="muted small">
              {!startGate.allowed && startGate.reason ? startGate.reason : '就绪：提交后由后台 worker 以并发 1 逐文件流式处理。'}
            </span>
            <button
              type="button"
              className={preview.direction === 'decrypt' ? 'button danger small' : 'button small'}
              disabled={!canEdit || !startGate.allowed || Boolean(busyAction)}
              onClick={() => void handleStartMigration()}
            >
              <CheckCircle2 size={14} strokeWidth={1.6} aria-hidden />
              {busyAction === 'start' ? '提交中…' : `确认启动${migrationDirectionLabel(preview.direction)}`}
            </button>
          </div>
        </section>
      )}

      {/* 迁移任务进度与控制区 */}
      <section
        aria-label="迁移任务进度与历史"
        style={{
          padding: '12px',
          borderRadius: 10,
          border: '1px solid var(--line, rgba(255,255,255,0.1))',
          display: 'grid',
          gap: 10,
        }}
      >
        <div style={{ display: 'flex', flexWrap: 'wrap', alignItems: 'center', justifyContent: 'space-between', gap: 8 }}>
          <strong>迁移任务进度与控制</strong>
          <button
            type="button"
            className="button ghost small"
            disabled={Boolean(busyAction)}
            onClick={() => void loadJobs()}
          >
            <RefreshCw size={14} strokeWidth={1.6} aria-hidden />
            刷新任务
          </button>
        </div>

        {jobs.length === 0 ? (
          <p className="muted small" style={{ margin: 0 }}>
            当前作用域暂无存量加密、换钥或回滚任务记录。
          </p>
        ) : (
          <>
            {jobs.length > 1 && (
              <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6 }}>
                {jobs.map((j) => (
                  <button
                    key={j.id}
                    type="button"
                    className={j.id === selectedJobId ? 'button secondary small' : 'button ghost small'}
                    onClick={() => {
                      setSelectedJobId(j.id);
                      void getDriveEncryptionMigrationJob(j.id, { includeItems: true })
                        .then(setSelectedJobDetail)
                        .catch((cause) => setError(apiMessage(cause)));
                    }}
                  >
                    {migrationDirectionLabel(j.direction)} · {migrationJobStateLabel(j.state)} ({j.id.slice(0, 10)})
                  </button>
                ))}
              </div>
            )}

            {activeOrSelectedJob && (
              <div
                style={{
                  padding: '10px 12px',
                  borderRadius: 8,
                  background: 'var(--bg-subtle, rgba(255,255,255,0.03))',
                  display: 'grid',
                  gap: 8,
                }}
              >
                <div style={{ display: 'flex', flexWrap: 'wrap', alignItems: 'center', justifyContent: 'space-between', gap: 8 }}>
                  <div style={{ display: 'flex', flexWrap: 'wrap', alignItems: 'center', gap: 8 }}>
                    <strong>{migrationDirectionLabel(activeOrSelectedJob.direction)}</strong>
                    <span
                      className={
                        activeOrSelectedJob.state === 'completed'
                          ? 'pill solid'
                          : activeOrSelectedJob.state === 'failed' || activeOrSelectedJob.state === 'partial'
                            ? 'pill danger'
                            : 'pill'
                      }
                    >
                      {migrationJobStateLabel(activeOrSelectedJob.state)}
                    </span>
                    <code className="small">{activeOrSelectedJob.id}</code>
                  </div>

                  {/* 暂停 / 恢复 / 重试失败 / 取消 */}
                  {canEdit && (
                    <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6 }}>
                      {(activeOrSelectedJob.state === 'queued' || activeOrSelectedJob.state === 'running') && (
                        <button
                          type="button"
                          className="button secondary small"
                          disabled={Boolean(busyAction)}
                          onClick={() => void handleControlJob(activeOrSelectedJob.id, 'pause')}
                        >
                          <Pause size={13} strokeWidth={1.7} aria-hidden />
                          暂停
                        </button>
                      )}
                      {activeOrSelectedJob.state === 'paused' && (
                        <button
                          type="button"
                          className="button small"
                          disabled={Boolean(busyAction)}
                          onClick={() => void handleControlJob(activeOrSelectedJob.id, 'resume')}
                        >
                          <Play size={13} strokeWidth={1.7} aria-hidden />
                          恢复继续
                        </button>
                      )}
                      {(activeOrSelectedJob.state === 'paused'
                        || activeOrSelectedJob.state === 'partial'
                        || activeOrSelectedJob.state === 'failed')
                        && (activeOrSelectedJob.progress?.failed_items ?? 0) > 0 && (
                          <button
                            type="button"
                            className="button secondary small"
                            disabled={Boolean(busyAction)}
                            onClick={() => void handleControlJob(activeOrSelectedJob.id, 'retry-failed')}
                          >
                            <RotateCcw size={13} strokeWidth={1.7} aria-hidden />
                            重试失败项 ({activeOrSelectedJob.progress.failed_items})
                          </button>
                        )}
                      {isActiveMigrationJobState(activeOrSelectedJob.state) && (
                        <button
                          type="button"
                          className="button ghost small"
                          disabled={Boolean(busyAction)}
                          onClick={() => void handleControlJob(activeOrSelectedJob.id, 'cancel')}
                        >
                          <XCircle size={13} strokeWidth={1.7} aria-hidden />
                          取消任务
                        </button>
                      )}
                    </div>
                  )}
                </div>

                {/* 进度条 */}
                <div style={{ display: 'grid', gap: 4 }}>
                  <div
                    role="progressbar"
                    aria-valuenow={activeJobPct}
                    aria-valuemin={0}
                    aria-valuemax={100}
                    aria-label="迁移进度"
                    style={{
                      height: 8,
                      borderRadius: 999,
                      background: 'rgba(255,255,255,0.1)',
                      overflow: 'hidden',
                    }}
                  >
                    <div
                      style={{
                        width: `${activeJobPct}%`,
                        height: '100%',
                        background:
                          activeOrSelectedJob.state === 'failed'
                            ? 'var(--danger, #ef4444)'
                            : 'var(--accent, #22c55e)',
                        transition: 'width 200ms ease',
                      }}
                    />
                  </div>
                  <div className="muted small" style={{ display: 'flex', flexWrap: 'wrap', gap: 12 }}>
                    <span>
                      进度：{activeJobPct}%（{activeOrSelectedJob.progress?.completed_items ?? 0}/
                      {activeOrSelectedJob.progress?.total_items ?? 0} 个文件 ·{' '}
                      {formatMigrationBytes(activeOrSelectedJob.progress?.completed_plain_bytes)} /{' '}
                      {formatMigrationBytes(activeOrSelectedJob.progress?.total_plain_bytes)}）
                    </span>
                    <span>失败：{activeOrSelectedJob.progress?.failed_items ?? 0}</span>
                    <span>冲突：{activeOrSelectedJob.progress?.conflict_items ?? 0}</span>
                    <span>跳过：{activeOrSelectedJob.progress?.skipped_items ?? 0}</span>
                  </div>
                </div>

                {activeOrSelectedJob.progress?.pause_message && (
                  <div className="status warn" role="status" style={{ margin: 0, display: 'flex', alignItems: 'center', gap: 6 }}>
                    <AlertTriangle size={14} strokeWidth={1.7} aria-hidden />
                    <span className="small">
                      暂停原因（{activeOrSelectedJob.progress.pause_reason || 'PAUSED'}）：
                      {activeOrSelectedJob.progress.pause_message}
                    </span>
                  </div>
                )}

                {activeOrSelectedJob.progress?.remaining_plaintext_warning && (
                  <div className="status warn" role="status" style={{ margin: 0 }}>
                    <span className="small">
                      剩余明文与未处置项提醒：{activeOrSelectedJob.progress.remaining_plaintext_warning}
                    </span>
                  </div>
                )}

                {activeOrSelectedJob.progress?.trash_retention_notice && (
                  <p className="muted small" style={{ margin: 0 }}>
                    回收站提示：{activeOrSelectedJob.progress.trash_retention_notice}
                  </p>
                )}

                {failedOrConflictItems.length > 0 && (
                  <details className="foldable">
                    <summary className="small">
                      查看失败与冲突明细（{failedOrConflictItems.length} 项）
                    </summary>
                    <div className="foldContent" style={{ display: 'grid', gap: 4 }}>
                      {failedOrConflictItems.slice(0, 20).map((it) => (
                        <div key={it.id} className="small" style={{ display: 'flex', flexWrap: 'wrap', gap: 8 }}>
                          <span className="pill danger">{it.state}</span>
                          <code>
                            {it.category}/{it.relpath || it.old_file_id}
                          </code>
                          <span className="muted">
                            检查点：{it.checkpoint} · [{it.error_code || 'ERROR'}] {it.error_message || ''}
                          </span>
                        </div>
                      ))}
                    </div>
                  </details>
                )}
              </div>
            )}
          </>
        )}
      </section>

      {/* 高级操作区：密钥轮换重加密 & 明文解密回滚 */}
      <details
        className="foldable"
        open={
          preview?.direction === 'rekey'
          || preview?.direction === 'decrypt'
          || activeOrSelectedJob?.direction === 'rekey'
          || activeOrSelectedJob?.direction === 'decrypt'
        }
      >
        <summary>
          <span style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}>
            <ShieldAlert size={14} strokeWidth={1.6} aria-hidden />
            高级操作：密钥轮换重加密与明文解密回滚
          </span>
        </summary>
        <div className="foldContent" style={{ display: 'grid', gap: 12 }}>
          {/* 1. 密钥轮换重加密 */}
          <div
            style={{
              padding: '10px 12px',
              borderRadius: 8,
              border: '1px solid var(--line, rgba(255,255,255,0.1))',
              display: 'grid',
              gap: 8,
            }}
          >
            <div style={{ display: 'flex', flexWrap: 'wrap', alignItems: 'center', justifyContent: 'space-between', gap: 8 }}>
              <div>
                <strong className="small">密钥轮换与存量重加密（rekey）</strong>
                <p className="muted small" style={{ margin: '2px 0 0' }}>
                  先在上方生成新版本密钥、完成 <code>.key</code> 备份回填并切换为活动版本，再使用本操作以新主密钥和全新容器重加密旧版本密文。
                </p>
              </div>
              <button
                type="button"
                className="button secondary small"
                disabled={!canEdit || !rekeyGate.allowed || Boolean(busyAction)}
                onClick={() => void handleRunPreview('rekey')}
              >
                {busyAction === 'preview:rekey' ? '预览中…' : '预览换钥重加密'}
              </button>
            </div>
            {!rekeyGate.allowed && rekeyGate.reason && (
              <span className="muted small">{rekeyGate.reason}</span>
            )}
          </div>

          {/* 2. 明文解密回滚 */}
          <div
            style={{
              padding: '10px 12px',
              borderRadius: 8,
              border: '1px solid var(--danger, rgba(239,68,68,0.4))',
              display: 'grid',
              gap: 8,
            }}
          >
            <div style={{ display: 'flex', flexWrap: 'wrap', alignItems: 'center', justifyContent: 'space-between', gap: 8 }}>
              <div>
                <strong className="small">明文解密回滚（decrypt）</strong>
                <p className="muted small" style={{ margin: '2px 0 0' }}>
                  {PLAINTEXT_EXPOSURE_WARNING}
                </p>
              </div>
              <button
                type="button"
                className="button danger small"
                disabled={!canEdit || !decryptGate.allowed || Boolean(busyAction)}
                onClick={() => void handleRunPreview('decrypt')}
              >
                {busyAction === 'preview:decrypt' ? '预览中…' : '预览明文解密回滚'}
              </button>
            </div>
            {!decryptGate.allowed && decryptGate.reason && (
              <span className="muted small">{decryptGate.reason}</span>
            )}
          </div>
        </div>
      </details>
    </div>
  );
}
