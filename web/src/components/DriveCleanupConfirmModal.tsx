import { useEffect, useState } from 'react';
import { AlertTriangle, Clock, RefreshCw } from 'lucide-react';
import {
  remainingPreviewSeconds,
  type DriveCleanupAction,
  type DriveCleanupPreview,
  type DriveDeleteMode,
} from '../lib/drive-storage';
import { formatStorageBytes } from './LocalStorageGovernance';
import { ConfirmDialog } from './Feedback';

const ACTION_LABELS: Record<DriveCleanupAction, string> = {
  trash_empty: '清空 Studio 回收站（可清理普通文件）',
  trash_delete: '永久删除所选回收站文件',
  trash_restore: '恢复所选回收站文件',
  models_offload_remote: '释放模型 Drive 文件并转为云端引用（remote_only）',
  models_delete: '删除所选模型及 Drive 物理文件',
  models_other_cleanup: '清理 models/ 未索引野文件',
  outputs_unfavorited_by_age: '按保留天数清理未收藏作品',
  outputs_offload_imgbed: '释放已上图床的 Drive 作品原图（保留图床托管）',
  outputs_by_selection: '清理所选作品文件',
  outputs_offload_single: '释放单张作品 Drive 原图（保留图床托管）',
  native_input_cleanup: '清理 native-comfy/input/ 参考素材',
  studio_other_cleanup: '清理其他 Studio 残留文件',
};

const SUPPORTS_DELETE_MODE = new Set<DriveCleanupAction>([
  'models_offload_remote',
  'models_delete',
  'models_other_cleanup',
  'outputs_unfavorited_by_age',
  'outputs_offload_imgbed',
  'outputs_by_selection',
  'outputs_offload_single',
  'native_input_cleanup',
  'studio_other_cleanup',
]);

function formatCountdown(seconds: number): string {
  const m = Math.floor(seconds / 60);
  const s = seconds % 60;
  return `${m}:${String(s).padStart(2, '0')}`;
}

export function DriveCleanupConfirmModal({
  preview,
  busy = false,
  repreviewBusy = false,
  error = '',
  onChangeDeleteMode,
  onRepreview,
  onConfirm,
  onCancel,
  extraSlot,
}: {
  preview: DriveCleanupPreview | null;
  busy?: boolean;
  repreviewBusy?: boolean;
  error?: string;
  onChangeDeleteMode?: (nextMode: DriveDeleteMode) => void;
  onRepreview?: () => void;
  onConfirm: () => void;
  onCancel: () => void;
  extraSlot?: React.ReactNode;
}) {
  const [secondsLeft, setSecondsLeft] = useState<number>(() =>
    preview ? remainingPreviewSeconds(preview.expires_at) : 0,
  );

  useEffect(() => {
    if (!preview) {
      setSecondsLeft(0);
      return;
    }
    const tick = () => setSecondsLeft(remainingPreviewSeconds(preview.expires_at));
    tick();
    const timer = window.setInterval(tick, 1000);
    return () => window.clearInterval(timer);
  }, [preview]);

  if (!preview) return null;

  const expired = secondsLeft <= 0;
  const supportsModeSwitch = SUPPORTS_DELETE_MODE.has(preview.action) && Boolean(onChangeDeleteMode);
  const isDanger = preview.delete_mode === 'permanent' || preview.action === 'models_delete';
  const title = ACTION_LABELS[preview.action] || '确认 Drive 治理操作';
  const confirmLabel = expired
    ? '预演已过期'
    : preview.action === 'trash_restore'
      ? '确认恢复'
      : preview.delete_mode === 'permanent'
        ? '确认永久删除'
        : '确认移入回收站';

  return (
    <ConfirmDialog
      open={Boolean(preview)}
      title={title}
      description={`账号「${preview.account_alias || preview.account_id || '默认盘'}」· 锁定 ${preview.item_count} 项 · 预计 ${formatStorageBytes(preview.estimated_bytes)}（预计配额 ${formatStorageBytes(preview.estimated_quota_bytes)}）`}
      confirmLabel={confirmLabel}
      danger={isDanger}
      busy={busy || repreviewBusy}
      confirmDisabled={expired || preview.item_count === 0}
      error={error}
      onCancel={onCancel}
      onConfirm={() => {
        if (!expired && preview.item_count > 0 && !busy && !repreviewBusy) onConfirm();
      }}
    >
      <div style={{ display: 'grid', gap: 10 }}>
        {/* preview_id & TTL countdown */}
        <div
          style={{
            display: 'flex',
            flexWrap: 'wrap',
            alignItems: 'center',
            justifyContent: 'space-between',
            gap: 8,
            padding: '8px 10px',
            borderRadius: 8,
            border: '1px solid var(--line)',
            background: 'var(--bg)',
            fontSize: 12,
          }}
        >
          <span style={{ overflowWrap: 'anywhere' }}>
            <Clock size={13} aria-hidden style={{ verticalAlign: '-2px', marginRight: 4 }} />
            预演批次 <code>{preview.preview_id.slice(0, 14)}…</code> ·{' '}
            {expired ? (
              <strong style={{ color: 'var(--danger)' }}>已过期，请重新预演</strong>
            ) : (
              <span>有效期剩余 <strong>{formatCountdown(secondsLeft)}</strong></span>
            )}
          </span>
          {onRepreview && (
            <button
              type="button"
              className="button ghost small"
              disabled={busy || repreviewBusy}
              onClick={onRepreview}
            >
              <RefreshCw size={12} aria-hidden />
              {repreviewBusy ? '刷新预演…' : '重新预演'}
            </button>
          )}
        </div>

        {/* Delete mode radio: default trash vs permanent */}
        {supportsModeSwitch && (
          <fieldset
            style={{
              border: '1px solid var(--line)',
              borderRadius: 8,
              padding: '8px 10px',
              margin: 0,
              display: 'grid',
              gap: 6,
            }}
          >
            <legend className="small muted">删除方式（默认安全移入回收站）</legend>
            <label style={{ display: 'flex', alignItems: 'flex-start', gap: 8, fontSize: 13, cursor: 'pointer' }}>
              <input
                type="radio"
                name={`drive-delete-mode-${preview.preview_id}`}
                checked={preview.delete_mode === 'trash'}
                disabled={busy || repreviewBusy}
                onChange={() => onChangeDeleteMode?.('trash')}
              />
              <span>
                <strong>移入回收站（默认推荐）</strong>
                <div className="muted small">30 天内可在 Google Drive 或下方 Studio 回收站恢复；暂不释放配额，需清空回收站后释放。</div>
              </span>
            </label>
            <label style={{ display: 'flex', alignItems: 'flex-start', gap: 8, fontSize: 13, cursor: 'pointer' }}>
              <input
                type="radio"
                name={`drive-delete-mode-${preview.preview_id}`}
                checked={preview.delete_mode === 'permanent'}
                disabled={busy || repreviewBusy}
                onChange={() => onChangeDeleteMode?.('permanent')}
              />
              <span>
                <strong style={{ color: 'var(--danger)' }}>永久删除（立即释放 Drive 配额）</strong>
                <div className="muted small">绕过回收站直接删除，立即释放 Google Drive 配额，操作不可恢复。</div>
              </span>
            </label>
          </fieldset>
        )}

        {extraSlot}

        {preview.protected_skipped_count > 0 && (
          <p className="muted small" style={{ margin: 0 }}>
            已自动保护跳过 {preview.protected_skipped_count} 项（收藏、受限、外链异常或活跃占用）。
          </p>
        )}

        {preview.warnings.length > 0 && (
          <div
            style={{
              display: 'grid',
              gap: 4,
              padding: '8px 10px',
              borderRadius: 8,
              border: '1px solid var(--warning-line)',
              background: 'var(--warning-bg)',
              fontSize: 12,
            }}
          >
            {preview.warnings.map((w, idx) => (
              <div key={idx} style={{ display: 'flex', gap: 6, alignItems: 'flex-start' }}>
                <AlertTriangle size={14} aria-hidden style={{ flex: 'none', marginTop: 1 }} />
                <span style={{ overflowWrap: 'anywhere' }}>{w}</span>
              </div>
            ))}
          </div>
        )}

        {preview.samples.length > 0 && (
          <div style={{ maxHeight: 160, overflowY: 'auto', border: '1px solid var(--line)', background: 'var(--bg)', borderRadius: 8, padding: '6px 10px' }}>
            <div className="muted small" style={{ marginBottom: 4 }}>
              候选样本（共 {preview.item_count} 项，执行仅可缩小绝不扩大）：
            </div>
            <ul style={{ margin: 0, paddingLeft: 16, fontSize: 12, display: 'grid', gap: 4 }}>
              {preview.samples.slice(0, 10).map((s) => (
                <li key={s.id} style={{ overflowWrap: 'anywhere' }}>
                  <code style={{ wordBreak: 'break-all' }}>{s.label}</code> · {formatStorageBytes(s.bytes)}
                  {s.upload_mode ? ` · ${s.upload_mode === 'stripped' ? '去元数据副本' : '原图'}` : ''}
                </li>
              ))}
            </ul>
          </div>
        )}
      </div>
    </ConfirmDialog>
  );
}
