import { useEffect, useState } from 'react';
import {
  ExternalLink,
  Flame,
  Loader2,
  Power,
  Square,
  Terminal,
  Timer,
  Zap,
} from 'lucide-react';
import {
  apiMessage,
  setInstanceRetention,
  stopInstance,
} from '../lib/gpu-api';
import {
  closeFizgigSession,
  issueFizgigHandoff,
  stopTrainRun,
  submitFizgigHandoff,
  type TrainingSlotStatus,
} from '../lib/train-api';
import {
  extractSpecAccelerator,
  formatCountdownShort,
  trainRunStateLabel,
} from '../lib/train-studio-helpers';
import { formatInstanceTime } from '../lib/instance-time';
import { ConfirmDialog } from './Feedback';
import styles from './TrainStudio.module.css';

export interface TrainingStatusStripProps {
  slot: TrainingSlotStatus | null;
  onRefresh: () => void;
  onOpenFizgigTab: () => void;
  onOpenRunDetail?: (runId: string) => void;
  onOpenInstanceCenter?: () => void;
  onToast?: (message: string, tone?: 'info' | 'success' | 'warning' | 'error') => void;
}

export function TrainingStatusStrip({
  slot,
  onRefresh,
  onOpenFizgigTab,
  onOpenRunDetail,
  onOpenInstanceCenter,
  onToast,
}: TrainingStatusStripProps) {
  const [nowSec, setNowSec] = useState(() => Math.floor(Date.now() / 1000));
  const [busy, setBusy] = useState<string>('');
  const [confirmRelease, setConfirmRelease] = useState(false);
  const [retentionModalOpen, setRetentionModalOpen] = useState(false);
  const [retMode, setRetMode] = useState<'save' | 'retain'>('retain');
  const [retMinutes, setRetMinutes] = useState<number>(15);
  const [extendHard, setExtendHard] = useState<boolean>(false);

  const inst = slot?.active_instance || null;
  const activeRun = slot?.active_run || null;
  const activeSession = slot?.active_session || null;
  const activeJobs = slot?.active_jobs || [];
  const retryingJob = activeJobs.find((j) => j.allocation_retry_active);

  const hasTimer = Boolean(inst && (inst.idle_deadline_at || inst.retained_until || inst.hard_deadline_at));
  useEffect(() => {
    if (!hasTimer) return;
    const timer = window.setInterval(() => {
      if (!document.hidden) setNowSec(Math.floor(Date.now() / 1000));
    }, 1000);
    return () => window.clearInterval(timer);
  }, [hasTimer]);

  const gpuShort = inst
    ? (inst.gpu_reported || extractSpecAccelerator(inst.actual_spec || inst.spec))
    : null;
  const accountLabel = inst?.account_alias_snapshot || (inst?.account_id ? `#${inst.account_id.slice(0, 8)}` : null);
  const idleDeadline = inst?.idle_deadline_at || inst?.retained_until || null;
  const idleRemain = formatCountdownShort(idleDeadline, nowSec);
  const hardRemain = formatCountdownShort(inst?.hard_deadline_at, nowSec);
  const liveCu = typeof slot?.live_cu_spent === 'number' && Number.isFinite(slot.live_cu_spent)
    ? slot.live_cu_spent
    : null;

  const isRetainedIdle = inst?.state === 'retained_idle' && (inst.active_mode || 'idle') === 'idle';
  const isFizgigLive = Boolean(activeSession && ['ready', 'training'].includes(activeSession.state));
  const isHeadlessActive = Boolean(activeRun && activeRun.run_mode !== 'fizgig_native' && ['queued', 'running', 'stopping'].includes(activeRun.state));

  function openRetentionDialog() {
    if (!inst) return;
    setRetMode(inst.retention_mode === 'save' ? 'save' : 'retain');
    setRetMinutes(Math.max(5, Math.min(60, Number(inst.retain_idle_minutes || 15))));
    setExtendHard(false);
    setRetentionModalOpen(true);
  }

  async function handleSaveRetention() {
    if (!inst || busy) return;
    setBusy('retain');
    try {
      const version = typeof inst.version === 'number' ? inst.version : 0;
      const isCurrentlyIdle = inst.state === 'retained_idle';
      await setInstanceRetention(
        inst.id,
        {
          retention_mode: retMode,
          idle_minutes: retMode === 'retain' ? Math.max(1, Math.min(60, retMinutes)) : 0,
          extend_mode: isCurrentlyIdle ? 'extend' : 'reset',
          extend_hard_deadline: extendHard,
          expected_version: version,
        },
        `train-strip-ret-${inst.id}-${Date.now()}`,
      );
      setRetentionModalOpen(false);
      onToast?.(
        extendHard
          ? '已更新炼丹实例保留策略并顺延会话硬上限'
          : retMode === 'save'
            ? '已切换为完成后立即释放'
            : `已更新保留策略（${retMinutes} 分钟）`,
        'success',
      );
      onRefresh();
    } catch (cause) {
      onToast?.(`调整保留策略失败：${apiMessage(cause)}`, 'error');
    } finally {
      setBusy('');
    }
  }

  async function handleOpenFizgigWebUi() {
    if (!activeSession || busy) return;
    setBusy('handoff');
    try {
      const res = await issueFizgigHandoff(activeSession.id);
      submitFizgigHandoff(document, res);
    } catch (cause) {
      onToast?.(`打开原生 Fizgig 失败：${apiMessage(cause)}`, 'error');
    } finally {
      setBusy('');
    }
  }

  async function handleSaveAndStop() {
    if (!activeRun || busy) return;
    setBusy('stop');
    try {
      await stopTrainRun(activeRun.id, 'save_and_stop');
      onToast?.('已下发优雅早停指令，将在当前 Epoch 边界保存权重与续训状态后退出', 'info');
      onRefresh();
    } catch (cause) {
      onToast?.(`下发早停失败：${apiMessage(cause)}`, 'error');
    } finally {
      setBusy('');
    }
  }

  async function handleReleaseInstance() {
    if (busy) return;
    setBusy('release');
    try {
      if (activeSession && ['starting', 'ready', 'training'].includes(activeSession.state)) {
        await closeFizgigSession(activeSession.id, false);
        onToast?.('已提交原生 Fizgig 优雅关闭请求', 'info');
      } else if (inst) {
        await stopInstance(inst.id, `train-strip-stop-${inst.id}-${Date.now()}`);
        onToast?.('已提交训练实例安全释放请求', 'info');
      }
      setConfirmRelease(false);
      onRefresh();
    } catch (cause) {
      onToast?.(`安全释放失败：${apiMessage(cause)}`, 'error');
    } finally {
      setBusy('');
    }
  }

  let dotClass = styles.statusDot;
  let headline = '当前无活跃训练实例（0 CU/h）';
  let subInfo = '每用户独享 1 台炼丹槽位，与原生 ComfyUI / 反推 / CPU 池物理隔离';

  if (retryingJob) {
    dotClass = `${styles.statusDot} ${styles.statusDotWarn}`;
    headline = '炼丹槽位抢卡排队中（仅向上升配）';
    subInfo = '正在尝试分配满足架构显存门槛的 Colab GPU';
  } else if (isHeadlessActive && activeRun) {
    dotClass = `${styles.statusDot} ${styles.statusDotActive}`;
    const ep = activeRun.progress?.current_epoch ?? 0;
    const totalEp = activeRun.progress?.total_epochs ?? Number((activeRun.config as Record<string, unknown> | undefined)?.max_train_epochs || 0);
    const step = activeRun.progress?.current_step ?? 0;
    const totalStep = activeRun.progress?.total_steps ?? 0;
    headline = `轻炼丹 · ${activeRun.name}（${trainRunStateLabel(activeRun.state)}${totalEp ? ` · Epoch ${ep}/${totalEp}` : ''}${totalStep ? ` · Step ${step}/${totalStep}` : ''}）`;
    subInfo = [
      accountLabel,
      gpuShort,
      liveCu != null ? `实时 ${liveCu.toFixed(2)} CU` : null,
      hardRemain ? `硬上限剩 ${hardRemain}` : null,
    ].filter(Boolean).join(' · ');
  } else if (isFizgigLive && activeSession) {
    dotClass = `${styles.statusDot} ${styles.statusDotActive}`;
    headline = activeSession.training_active
      ? `原生 Fizgig 训练中 · ${activeSession.name}`
      : `原生 Fizgig 已就绪 · ${activeSession.name}`;
    subInfo = [
      accountLabel,
      gpuShort,
      liveCu != null ? `实时 ${liveCu.toFixed(2)} CU` : null,
      !activeSession.training_active && idleRemain ? `空闲回收 ${idleRemain}` : null,
      activeSession.synced_checkpoint_count > 0 ? `已同步 ${activeSession.synced_checkpoint_count} 产物` : null,
    ].filter(Boolean).join(' · ');
  } else if (isRetainedIdle && inst) {
    dotClass = `${styles.statusDot} ${styles.statusDotWarn}`;
    headline = `炼丹热机保留待命${idleRemain ? `（剩 ${idleRemain}）` : ''}`;
    subInfo = [
      accountLabel,
      gpuShort,
      liveCu != null ? `累计 ${liveCu.toFixed(2)} CU` : null,
      '支持 5 秒热切原生 Fizgig 或 0 等待复用续训',
    ].filter(Boolean).join(' · ');
  } else if (inst) {
    dotClass = `${styles.statusDot} ${styles.statusDotActive}`;
    headline = `炼丹实例 ${inst.state === 'releasing' ? '释放中' : '准备中'}`;
    subInfo = [accountLabel, gpuShort].filter(Boolean).join(' · ') || '正在同步运行时状态';
  }

  return (
    <>
      <div className={styles.statusStrip} aria-label="炼丹算力状态条" data-train-status-strip>
        <div className={styles.statusStripLeft}>
          <span className={dotClass} aria-hidden />
          <div className={styles.statusStripCopy}>
            <div className={styles.statusStripTitleRow}>
              <strong>炼丹算力池（training）</strong>
              <span className="small">{headline}</span>
            </div>
            <div className="muted small">{subInfo}</div>
          </div>
        </div>

        <div className={styles.statusStripActions}>
          {isFizgigLive && activeSession && (
            <button
              type="button"
              className="button small"
              disabled={busy === 'handoff'}
              onClick={() => void handleOpenFizgigWebUi()}
            >
              {busy === 'handoff' ? <Loader2 size={13} className={styles.spin} aria-hidden /> : <ExternalLink size={13} aria-hidden />}
              打开原生 Fizgig ↗
            </button>
          )}

          {slot?.hot_reusable_for_fizgig && slot.fizgig_native_enabled !== false && (
            <button
              type="button"
              className="button small"
              onClick={onOpenFizgigTab}
            >
              <Zap size={13} aria-hidden />
              5 秒热切原生 Fizgig
            </button>
          )}

          {isHeadlessActive && activeRun && onOpenRunDetail && (
            <button
              type="button"
              className="button secondary small"
              onClick={() => onOpenRunDetail(activeRun.id)}
            >
              <Flame size={13} aria-hidden />
              查看进度
            </button>
          )}

          {isHeadlessActive && activeRun && activeRun.state !== 'stopping' && (
            <button
              type="button"
              className="button secondary small"
              disabled={busy === 'stop'}
              onClick={() => void handleSaveAndStop()}
            >
              <Square size={12} aria-hidden />
              保存早停
            </button>
          )}

          {inst && inst.state !== 'releasing' && inst.state !== 'deleted' && (
            <button
              type="button"
              className="button secondary small"
              disabled={Boolean(busy)}
              onClick={openRetentionDialog}
            >
              <Timer size={13} aria-hidden />
              续期 / 改保留
            </button>
          )}

          {inst && inst.state !== 'releasing' && inst.state !== 'deleted' && (
            <button
              type="button"
              className="button ghost small"
              disabled={Boolean(busy)}
              onClick={() => setConfirmRelease(true)}
            >
              <Power size={13} aria-hidden />
              安全释放
            </button>
          )}

          {!inst && !slot?.occupied && slot?.fizgig_native_enabled !== false && (
            <button
              type="button"
              className="button ghost small"
              onClick={onOpenFizgigTab}
            >
              <Terminal size={13} aria-hidden />
              启动原生 Fizgig
            </button>
          )}
        </div>
      </div>

      {retentionModalOpen && inst && (
        <div className={styles.modalBackdrop} role="presentation" onClick={() => { if (!busy) setRetentionModalOpen(false); }}>
          <section className={styles.modalCard} role="dialog" aria-modal="true" aria-label="调整炼丹实例保留与续期" onClick={(e) => e.stopPropagation()}>
            <div className={styles.modalHeader}>
              <h3>续期 / 改保留策略</h3>
              {onOpenInstanceCenter && (
                <button
                  type="button"
                  className="button ghost small"
                  onClick={() => { setRetentionModalOpen(false); onOpenInstanceCenter(); }}
                >
                  前往实例中心
                </button>
              )}
            </div>
            <p className="muted small" style={{ margin: 0 }}>
              实例 {gpuShort || 'GPU'} · 当前状态：{inst.state}
              {inst.hard_deadline_at ? ` · 硬上限：${formatInstanceTime(inst.hard_deadline_at)}` : ''}
            </p>
            <div className={styles.fieldGroup}>
              <label>完成后 / 空闲保留模式</label>
              <div className={styles.radioRow}>
                <label className={styles.radioChip} data-active={retMode === 'save' ? 'true' : undefined}>
                  <input type="radio" name="strip-ret-mode" checked={retMode === 'save'} onChange={() => setRetMode('save')} />
                  跑完即毁（0 闲置消耗）
                </label>
                <label className={styles.radioChip} data-active={retMode === 'retain' ? 'true' : undefined}>
                  <input type="radio" name="strip-ret-mode" checked={retMode === 'retain'} onChange={() => setRetMode('retain')} />
                  热保留（可热切原生 Fizgig）
                </label>
              </div>
            </div>
            {retMode === 'retain' && (
              <div className={styles.fieldGroup}>
                <label>保留 / 续期时长（分钟，5–60）</label>
                <div className={styles.presetBtnRow}>
                  {[5, 15, 30, 60].map((m) => (
                    <button
                      key={m}
                      type="button"
                      className={retMinutes === m ? 'button small' : 'button secondary small'}
                      onClick={() => setRetMinutes(m)}
                    >
                      {m} 分钟
                    </button>
                  ))}
                </div>
              </div>
            )}
            <label className={styles.checkRow}>
              <input type="checkbox" checked={extendHard} onChange={(e) => setExtendHard(e.target.checked)} />
              <span className="small">同时顺延会话硬上限（同步延展提前早停触发线）</span>
            </label>
            <div className={styles.modalActions}>
              <button type="button" className="button secondary small" disabled={Boolean(busy)} onClick={() => setRetentionModalOpen(false)}>取消</button>
              <button type="button" className="button small" disabled={busy === 'retain'} onClick={() => void handleSaveRetention()}>
                {busy === 'retain' ? '提交中…' : '确认更新'}
              </button>
            </div>
          </section>
        </div>
      )}

      <ConfirmDialog
        open={confirmRelease}
        title="确认安全释放炼丹实例？"
        description={
          isFizgigLive
            ? '若原生 Fizgig 正在训练，将先写入早停信号并等待 Sidecar 同步完产物后再释放物理 GPU。'
            : '将停止并释放当前炼丹槽位占用的 Colab GPU，已同步至 Google Drive 的检查点与样图不会受影响。'
        }
        confirmLabel="确认释放"
        danger
        busy={busy === 'release'}
        onCancel={() => setConfirmRelease(false)}
        onConfirm={() => void handleReleaseInstance()}
      />
    </>
  );
}
