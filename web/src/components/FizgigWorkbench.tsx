import { useCallback, useEffect, useMemo, useState } from 'react';
import {
  AlertTriangle,
  CheckCircle2,
  ExternalLink,
  FolderKanban,
  HardDrive,
  Loader2,
  Power,
  RefreshCw,
  ShieldCheck,
  Sparkles,
  Terminal,
  UploadCloud,
  Zap,
} from 'lucide-react';
import { apiMessage, type CuAccount } from '../lib/gpu-api';
import { libraryApi, type LibraryModel } from '../lib/model-library';
import {
  bindTrainBaseModelPreset,
  closeFizgigSession,
  getActiveFizgigSession,
  getTrainRecipes,
  getTrainRunDetail,
  issueFizgigHandoff,
  listTrainDatasets,
  listTrainRuns,
  previewFizgigSession,
  promoteTrainCheckpoint,
  startFizgigSession,
  submitFizgigHandoff,
  type FizgigMountedLoraRef,
  type FizgigSessionPreviewResponse,
  type FizgigSessionRecord,
  type TrainCheckpointRecord,
  type TrainDataset,
  type TrainRecipesResponse,
  type TrainRunDetail,
  type TrainingSlotStatus,
} from '../lib/train-api';
import {
  checkpointOriginLabel,
  extractSpecAccelerator,
  fizgigSessionStateLabel,
  formatBytesCompact,
  formatCountdownShort,
  inferTrainArchFromModel,
  normalizeTrainArch,
  TRAIN_GPU_SPECS,
} from '../lib/train-studio-helpers';
import {
  DEFAULT_GPU_ACCOUNT_STRATEGY,
  decodeAccountSelectValue,
  encodeAccountSelectValue,
  type AccountSelectionStrategy,
} from '../lib/account-selection';
import { isAccountSelectable } from '../lib/instance-display';
import { useSmartPoll } from '../lib/smart-poll';
import type { GpuAccount } from './AccountDirectory';
import { AccountSelectOptions, type AccountSelectOptionItem } from './AccountSelectOptions';
import { ConfirmDialog } from './Feedback';
import { Card } from './ui';
import styles from './TrainStudio.module.css';

const IDLE_PRESETS = [5, 15, 30, 60] as const;

export interface FizgigWorkbenchProps {
  accounts: GpuAccount[];
  balances?: CuAccount[];
  slot: TrainingSlotStatus | null;
  pendingRepairLora?: FizgigMountedLoraRef | null;
  onConsumePendingRepairLora?: () => void;
  onRefreshSlot: () => void;
  onOpenInstanceCenter?: () => void;
  onTryLoraInCreate?: (modelName: string) => void;
  onToast?: (message: string, tone?: 'info' | 'success' | 'warning' | 'error') => void;
}

export function FizgigWorkbench({
  accounts,
  balances,
  slot,
  pendingRepairLora,
  onConsumePendingRepairLora,
  onRefreshSlot,
  onOpenInstanceCenter,
  onTryLoraInCreate,
  onToast,
}: FizgigWorkbenchProps) {
  const [session, setSession] = useState<FizgigSessionRecord | null>(null);
  const [sessionRunDetail, setSessionRunDetail] = useState<TrainRunDetail | null>(null);
  const [datasets, setDatasets] = useState<TrainDataset[]>([]);
  const [recipesData, setRecipesData] = useState<TrainRecipesResponse | null>(null);
  const [libraryLoras, setLibraryLoras] = useState<LibraryModel[]>([]);
  const [recentCheckpoints, setRecentCheckpoints] = useState<Array<TrainCheckpointRecord & { run_name?: string; run_arch?: string }>>([]);

  // Launch form state
  const [selectedAccountId, setSelectedAccountId] = useState<string | null>(null);
  const [accountStrategy, setAccountStrategy] = useState<AccountSelectionStrategy>(DEFAULT_GPU_ACCOUNT_STRATEGY);
  const [selectedAccel, setSelectedAccel] = useState<string>('L4');
  const [archList, setArchList] = useState<string[]>(['anima']);
  const [includeOptionalRoles, setIncludeOptionalRoles] = useState<string[]>([]);
  const [bindingArchKey, setBindingArchKey] = useState<string>('');
  const [selectedDatasetIds, setSelectedDatasetIds] = useState<string[]>([]);
  const [mountedLoras, setMountedLoras] = useState<FizgigMountedLoraRef[]>([]);
  const [idleMinutes, setIdleMinutes] = useState<number>(15);
  const [maxRuntimeMinutes, setMaxRuntimeMinutes] = useState<number>(360);
  const [maxCuBudget, setMaxCuBudget] = useState<string>('');
  const [syncStateEnabled, setSyncStateEnabled] = useState<boolean>(false);

  const [preview, setPreview] = useState<FizgigSessionPreviewResponse | null>(null);
  const [previewLoading, setPreviewLoading] = useState(false);
  const [previewError, setPreviewError] = useState('');
  const [busy, setBusy] = useState('');
  const [confirmForceClose, setConfirmForceClose] = useState(false);
  const [promotingId, setPromotingId] = useState('');
  const [nowSec, setNowSec] = useState(() => Math.floor(Date.now() / 1000));

  // Accept incoming "送入 Repair Studio" LoRA mount request & align architecture preset
  useEffect(() => {
    if (!pendingRepairLora) return;
    setMountedLoras((prev) => {
      if (prev.some((item) => item.source_kind === pendingRepairLora.source_kind && item.id === pendingRepairLora.id)) {
        return prev;
      }
      return [...prev, pendingRepairLora];
    });
    const matchedArch = normalizeTrainArch(pendingRepairLora.arch);
    if (matchedArch) {
      setArchList((prev) => {
        if (prev.includes(matchedArch)) return prev;
        if (prev.length === 1 && prev[0] === 'anima' && matchedArch !== 'anima') {
          return [matchedArch];
        }
        return [...prev, matchedArch];
      });
    }
    onConsumePendingRepairLora?.();
  }, [pendingRepairLora, onConsumePendingRepairLora]);

  // Initial load of datasets, recipes catalog, library LoRAs & recent checkpoints
  useEffect(() => {
    let live = true;
    void Promise.all([
      listTrainDatasets().catch(() => [] as TrainDataset[]),
      getTrainRecipes().catch(() => null),
      libraryApi<{ models?: LibraryModel[] }>('').catch(() => ({ models: [] })),
      listTrainRuns(undefined, 15).catch(() => []),
    ]).then(async ([dsList, recData, libData, runs]) => {
      if (!live) return;
      setDatasets(dsList);
      setRecipesData(recData);
      const loras = (libData.models || []).filter(
        (m) => m.model_type === 'loras' && (m.state === 'ready' || m.state === 'remote_only'),
      );
      setLibraryLoras(loras);

      // Load checkpoints from up to 4 most recent completed/stopped runs for Repair Studio picker
      const ckptRows: Array<TrainCheckpointRecord & { run_name?: string; run_arch?: string }> = [];
      for (const r of runs.slice(0, 4)) {
        try {
          const detail = await getTrainRunDetail(r.id);
          for (const ckpt of detail.checkpoints || []) {
            if (ckpt.state === 'ready' || ckpt.state === 'promoted') {
              ckptRows.push({ ...ckpt, run_name: detail.name, run_arch: detail.arch });
            }
          }
        } catch {
          // ignore
        }
      }
      if (live) setRecentCheckpoints(ckptRows);
    });
    return () => { live = false; };
  }, []);

  // Poll active Fizgig session + linked run checkpoints
  const pollActiveSession = useCallback(async (signal?: AbortSignal) => {
    try {
      const active = await getActiveFizgigSession();
      if (signal?.aborted) return;
      setSession(active);
      if (active?.run_id) {
        const detail = await getTrainRunDetail(active.run_id).catch(() => null);
        if (!signal?.aborted) setSessionRunDetail(detail);
      } else {
        setSessionRunDetail(null);
      }
    } catch {
      // keep last known state on transient error
    }
  }, []);

  const hasActiveSession = Boolean(session && ['starting', 'ready', 'training', 'closing'].includes(session.state));

  useSmartPoll(pollActiveSession, {
    enabled: true,
    active: hasActiveSession || Boolean(slot?.occupied),
    activeMs: 4000,
    idleMs: 12000,
  });

  useEffect(() => {
    if (!hasActiveSession) return;
    const timer = window.setInterval(() => {
      if (!document.hidden) setNowSec(Math.floor(Date.now() / 1000));
    }, 1000);
    return () => window.clearInterval(timer);
  }, [hasActiveSession]);

  // If hot-reusable instance exists, pre-align GPU spec and account
  useEffect(() => {
    if (slot?.hot_reusable_for_fizgig && slot.active_instance) {
      const acc = extractSpecAccelerator(slot.active_instance.actual_spec || slot.active_instance.spec);
      if (TRAIN_GPU_SPECS.some((g) => g.accelerator === acc)) {
        setSelectedAccel(acc);
      }
      if (slot.active_instance.account_id) {
        setSelectedAccountId(slot.active_instance.account_id);
      }
    }
  }, [slot?.hot_reusable_for_fizgig, slot?.active_instance?.id]);

  // Account selector items
  const accountItems = useMemo<AccountSelectOptionItem[]>(() => (
    accounts
      .filter((a) => !a.archived)
      .map((a) => ({
        keyId: a.account_id,
        account_id: a.account_id,
        alias: a.alias,
        email_masked: a.email_masked,
        disabled: !isAccountSelectable(a),
        statusSuffix: isAccountSelectable(a) ? undefined : '不可分配',
      }))
  ), [accounts]);
  const eligibleAccountCount = useMemo(() => accountItems.filter((a) => !a.disabled).length, [accountItems]);

  const catalogMap = useMemo(
    () => recipesData?.base_model_catalog || recipesData?.catalog || {},
    [recipesData],
  );

  // Minimum VRAM needed by selected architectures
  const minVramNeeded = useMemo(() => Math.max(
    15,
    ...archList.map((a) => catalogMap[a]?.min_vram_gb ?? (a === 'anima' ? 15 : 24)),
  ), [archList, catalogMap]);

  // Ensure selected GPU satisfies min VRAM
  useEffect(() => {
    const cur = TRAIN_GPU_SPECS.find((g) => g.accelerator === selectedAccel);
    if (!cur || cur.vramGb < minVramNeeded) {
      const next = TRAIN_GPU_SPECS.find((g) => g.vramGb >= minVramNeeded);
      if (next) setSelectedAccel(next.accelerator);
    }
  }, [minVramNeeded, selectedAccel]);

  const selectedSpecObj = useMemo(
    () => (TRAIN_GPU_SPECS.find((g) => g.accelerator === selectedAccel) || TRAIN_GPU_SPECS[1]).spec,
    [selectedAccel],
  );

  const runPreview = useCallback(async () => {
    if (hasActiveSession) return;
    setPreviewLoading(true);
    setPreviewError('');
    try {
      const parsedBudget = Number(maxCuBudget);
      const res = await previewFizgigSession({
        arch_list: archList,
        account_id: selectedAccountId || undefined,
        requested_spec: selectedSpecObj,
        mounted_dataset_ids: selectedDatasetIds,
        include_optional_roles: includeOptionalRoles,
        mounted_loras: mountedLoras.map((l) => ({ source_kind: l.source_kind, id: l.id, arch: l.arch })),
        sync_state_enabled: syncStateEnabled,
        retain_idle_minutes: idleMinutes,
        max_runtime_minutes: maxRuntimeMinutes,
        max_cu_budget: Number.isFinite(parsedBudget) && parsedBudget > 0 ? parsedBudget : undefined,
      });
      setPreview(res);
    } catch (cause) {
      setPreviewError(apiMessage(cause));
      setPreview(null);
    } finally {
      setPreviewLoading(false);
    }
  }, [
    hasActiveSession,
    archList,
    selectedAccountId,
    selectedSpecObj,
    selectedDatasetIds,
    includeOptionalRoles,
    mountedLoras,
    syncStateEnabled,
    idleMinutes,
    maxRuntimeMinutes,
    maxCuBudget,
  ]);

  useEffect(() => {
    if (hasActiveSession) return;
    const timer = window.setTimeout(() => { void runPreview(); }, 220);
    return () => window.clearTimeout(timer);
  }, [runPreview, hasActiveSession]);

  function toggleArch(arch: string) {
    setArchList((prev) => {
      if (prev.includes(arch)) {
        return prev.length > 1 ? prev.filter((a) => a !== arch) : prev;
      }
      return [...prev, arch];
    });
  }

  function toggleDataset(id: string) {
    setSelectedDatasetIds((prev) => (prev.includes(id) ? prev.filter((x) => x !== id) : [...prev, id]));
  }

  function toggleMountedLora(ref: FizgigMountedLoraRef) {
    setMountedLoras((prev) => {
      const exists = prev.some((x) => x.source_kind === ref.source_kind && x.id === ref.id);
      if (exists) return prev.filter((x) => !(x.source_kind === ref.source_kind && x.id === ref.id));
      if (prev.length >= 10) {
        onToast?.('单次最多预挂载 10 个待修 LoRA', 'warning');
        return prev;
      }
      return [...prev, ref];
    });
  }

  function toggleOptionalRole(key: string) {
    setIncludeOptionalRoles((prev) => (prev.includes(key) ? prev.filter((x) => x !== key) : [...prev, key]));
  }

  async function handleBindArchPreset(arch: string, mode: 'remote_only' | 'import_drive') {
    const busyKey = `${arch}:${mode}`;
    if (bindingArchKey) return;
    setBindingArchKey(busyKey);
    try {
      const res = await bindTrainBaseModelPreset(arch, { mode, include_optional: false });
      const refreshed = await getTrainRecipes(selectedAccel).catch(() => null);
      if (refreshed) setRecipesData(refreshed);
      if (mode === 'remote_only') {
        onToast?.(`已将 ${arch.toUpperCase()} 一键底模预设（${res.bound_count} 个组件）以仅外链方式登记到模型库（不占 Drive）`, 'success');
      } else {
        onToast?.(
          res.queued_count > 0
            ? `已将 ${res.queued_count} 个 ${arch.toUpperCase()} 底模加入 Drive 后台缓存队列（${res.already_ready_count} 个已就绪）`
            : `${arch.toUpperCase()} 底模预设已全部在 Drive 中就绪`,
          'success',
        );
      }
      void runPreview();
    } catch (cause) {
      onToast?.(`底模预设操作失败：${apiMessage(cause)}`, 'error');
    } finally {
      setBindingArchKey('');
    }
  }

  async function handleStartSession() {
    if (busy) return;
    setBusy('start');
    try {
      const parsedBudget = Number(maxCuBudget);
      const started = await startFizgigSession({
        arch_list: archList,
        account_id: selectedAccountId || undefined,
        requested_spec: selectedSpecObj,
        mounted_dataset_ids: selectedDatasetIds,
        include_optional_roles: includeOptionalRoles,
        mounted_loras: mountedLoras.map((l) => ({ source_kind: l.source_kind, id: l.id, arch: l.arch })),
        sync_state_enabled: syncStateEnabled,
        retain_idle_minutes: idleMinutes,
        max_runtime_minutes: maxRuntimeMinutes,
        max_cu_budget: Number.isFinite(parsedBudget) && parsedBudget > 0 ? parsedBudget : undefined,
        allow_hot_reuse: true,
      });
      setSession(started);
      onToast?.(
        preview?.can_hot_reuse
          ? '正在 5 秒热切拉起原生 Fizgig WebUI…'
          : '已提交原生 Fizgig 启动任务（仅走 Native SSH 隧道）',
        'success',
      );
      onRefreshSlot();
      void pollActiveSession();
    } catch (cause) {
      onToast?.(`启动原生 Fizgig 失败：${apiMessage(cause)}`, 'error');
    } finally {
      setBusy('');
    }
  }

  async function handleOpenWebUi() {
    if (!session || busy) return;
    setBusy('handoff');
    try {
      const res = await issueFizgigHandoff(session.id);
      submitFizgigHandoff(document, res);
    } catch (cause) {
      onToast?.(`签发原生 Fizgig 免密入口失败：${apiMessage(cause)}`, 'error');
    } finally {
      setBusy('');
    }
  }

  async function handleCloseSession(force: boolean) {
    if (!session || busy) return;
    setBusy(force ? 'force-close' : 'close');
    try {
      const updated = await closeFizgigSession(session.id, force);
      setSession(updated);
      setConfirmForceClose(false);
      onToast?.(force ? '已下发原生 Fizgig 强制关闭指令' : '已下发优雅关闭指令，将先同步产物再释放 GPU', 'info');
      onRefreshSlot();
    } catch (cause) {
      onToast?.(`关闭原生 Fizgig 失败：${apiMessage(cause)}`, 'error');
    } finally {
      setBusy('');
    }
  }

  async function handlePromoteSynced(ckpt: TrainCheckpointRecord) {
    if (!session?.run_id || promotingId) return;
    setPromotingId(ckpt.id);
    try {
      await promoteTrainCheckpoint(session.run_id, ckpt.id, {
        filename: ckpt.filename,
        display_name: ckpt.lora_name || ckpt.filename.replace(/\.safetensors$/i, ''),
      });
      onToast?.(`已将「${ckpt.filename}」核验复制入库模型库（loras）`, 'success');
      void pollActiveSession();
    } catch (cause) {
      onToast?.(`入库模型库失败：${apiMessage(cause)}`, 'error');
    } finally {
      setPromotingId('');
    }
  }

  const idleRemain = formatCountdownShort(session?.instance?.idle_deadline_at, nowSec);
  const hardRemain = formatCountdownShort(session?.instance?.hard_deadline_at, nowSec);
  const syncedCheckpoints = sessionRunDetail?.checkpoints || [];

  return (
    <div className={styles.sectionStack} data-fizgig-workbench>
      <div className={styles.sectionHeader}>
        <div>
          <h2>原生 Fizgig 交互工作台</h2>
          <p className="muted small" style={{ margin: '2px 0 0' }}>
            经主机公钥锁定的 Native SSH 隧道 + Studio 免密鉴权反代直连原生 Fizgig WebUI，支持 Heatmaps、Repair Studio 分块修丹与 Sidecar 自动同步回 Drive。
          </p>
        </div>
        <div className={styles.headerActions}>
          <button
            type="button"
            className="button ghost small"
            onClick={() => { void pollActiveSession(); onRefreshSlot(); }}
          >
            <RefreshCw size={14} aria-hidden />
            刷新状态
          </button>
        </div>
      </div>

      {/* Active Session Control Card */}
      {session && ['starting', 'ready', 'training', 'closing', 'suspended_for_headless'].includes(session.state) ? (
        <Card
          icon={<Terminal size={17} strokeWidth={1.6} aria-hidden />}
          title={`当前会话 · ${session.name}`}
          aside={<span className="pill">{fizgigSessionStateLabel(session.state)}</span>}
        >
          <div className={styles.fizgigLiveGrid}>
            <div className={styles.kvBox}>
              <span>实例规格</span>
              <strong>{extractSpecAccelerator(session.actual_spec || session.requested_spec)}</strong>
            </div>
            <div className={styles.kvBox}>
              <span>连接方式</span>
              <strong><ShieldCheck size={13} aria-hidden style={{ verticalAlign: -2 }} /> Native SSH（8081）</strong>
            </div>
            <div className={styles.kvBox}>
              <span>回收倒计时</span>
              <strong>
                {session.training_active
                  ? '训练保护中（不回收）'
                  : idleRemain
                    ? `空闲 ${idleRemain} 后回收`
                    : '等待就绪'}
              </strong>
            </div>
            <div className={styles.kvBox}>
              <span>会话硬上限</span>
              <strong>{hardRemain ? `剩 ${hardRemain}` : `${session.max_runtime_minutes} 分钟`}</strong>
            </div>
            <div className={styles.kvBox}>
              <span>Sidecar 产物同步</span>
              <strong>
                已同步 {session.synced_checkpoint_count} · 队列 {session.pending_sync_files}
              </strong>
            </div>
          </div>

          <div className={styles.noticeBanner}>
            <UploadCloud size={15} aria-hidden />
            <span>
              请将新训练权重或 Repair Studio 导出文件保存在默认输出目录 <code>/content/ai-studio/fizgig/output_loras/</code>，Output Sync Sidecar 将自动核验并回传 Google Drive。
            </span>
          </div>

          <div className={styles.actionRowWrap}>
            {(session.state === 'ready' || session.state === 'training') && (
              <button
                type="button"
                className="button"
                disabled={busy === 'handoff'}
                onClick={() => void handleOpenWebUi()}
              >
                {busy === 'handoff' ? <Loader2 size={15} className={styles.spin} aria-hidden /> : <ExternalLink size={15} aria-hidden />}
                新标签打开原生 Fizgig ↗
              </button>
            )}
            {session.state === 'starting' && (
              <span className="muted small" style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}>
                <Loader2 size={14} className={styles.spin} aria-hidden />
                正在准备环境、注入 prefs.json 单文件底模并建立 Native SSH 隧道…
              </span>
            )}
            {onOpenInstanceCenter && (
              <button type="button" className="button secondary small" onClick={onOpenInstanceCenter}>
                在实例中心续期 / 延硬上限
              </button>
            )}
            {session.state !== 'closing' && (
              <>
                <button
                  type="button"
                  className="button secondary small"
                  disabled={Boolean(busy)}
                  onClick={() => void handleCloseSession(false)}
                >
                  <Power size={14} aria-hidden />
                  {busy === 'close' ? '提交中…' : '优雅关闭'}
                </button>
                <button
                  type="button"
                  className="button ghost small"
                  disabled={Boolean(busy)}
                  onClick={() => setConfirmForceClose(true)}
                >
                  强制关闭
                </button>
              </>
            )}
          </div>
        </Card>
      ) : (
        /* Launch / 5s Hot-Switch Form */
        <Card
          icon={<Terminal size={17} strokeWidth={1.6} aria-hidden />}
          title={preview?.can_hot_reuse ? '5 秒热切至原生 Fizgig（复用当前热机）' : '启动原生 Fizgig 工作台'}
          aside={preview?.hourly_cu_rate != null ? <span className="pill">{preview.hourly_cu_rate.toFixed(2)} CU/h</span> : undefined}
        >
          {preview?.can_hot_reuse && (
            <div className={styles.hotReuseBanner} role="status">
              <Zap size={16} aria-hidden />
              <div>
                <strong>检测到同规格保留热机，可 5 秒热切拉起原生 Fizgig</strong>
                <div className="muted small">免重装独立环境与重复下载底模，直接注入 prefs.json 并开放 Heatmaps / Repair Studio。</div>
              </div>
            </div>
          )}

          {preview && !preview.public_url_configured && (
            <div className={styles.warnBanner} role="alert">
              <AlertTriangle size={16} aria-hidden />
              <span>服务端尚未配置 <code>LORA_FIZGIG_PUBLIC_URL</code> 或 <code>LORA_FIZGIG_LISTEN_PORT</code>，请联系运维配置后再启动。</span>
            </div>
          )}

          {previewError && (
            <div className={styles.errorBanner} role="alert">
              <AlertTriangle size={15} aria-hidden />
              <span>{previewError}</span>
            </div>
          )}

          <div className={styles.formGrid2}>
            <div className={styles.fieldGroup}>
              <label htmlFor="fizgig-account">Colab 计算账号（仅支持 Native SSH 账号）</label>
              <select
                id="fizgig-account"
                value={encodeAccountSelectValue(selectedAccountId, accountStrategy, DEFAULT_GPU_ACCOUNT_STRATEGY)}
                onChange={(e) => {
                  const decoded = decodeAccountSelectValue(e.target.value, DEFAULT_GPU_ACCOUNT_STRATEGY);
                  setSelectedAccountId(decoded.accountId);
                  setAccountStrategy(decoded.strategy);
                }}
              >
                <AccountSelectOptions
                  accounts={accountItems}
                  eligibleCount={eligibleAccountCount}
                  selectedAccountId={selectedAccountId}
                  selectedStrategy={accountStrategy}
                  balances={balances}
                  forceShowAutoOption
                />
              </select>
            </div>

            <div className={styles.fieldGroup}>
              <label htmlFor="fizgig-gpu">GPU 实例规格（仅向上升配抢卡）</label>
              <select
                id="fizgig-gpu"
                value={selectedAccel}
                onChange={(e) => setSelectedAccel(e.target.value)}
              >
                {TRAIN_GPU_SPECS.map((g) => (
                  <option key={g.accelerator} value={g.accelerator} disabled={g.vramGb < minVramNeeded}>
                    {g.label}{g.vramGb < minVramNeeded ? `（低于所选架构 ${minVramNeeded} GB 门槛）` : ''}
                  </option>
                ))}
              </select>
            </div>
          </div>

          <div className={styles.formGrid3}>
            <div className={styles.fieldGroup}>
              <label>空闲自动回收预设（训练中不计空闲）</label>
              <div className={styles.presetBtnRow}>
                {IDLE_PRESETS.map((m) => (
                  <button
                    key={m}
                    type="button"
                    className={idleMinutes === m ? 'button small' : 'button secondary small'}
                    onClick={() => setIdleMinutes(m)}
                  >
                    {m}m
                  </button>
                ))}
              </div>
            </div>

            <div className={styles.fieldGroup}>
              <label htmlFor="fizgig-hard-min">安全硬时限（分钟，30–720）</label>
              <input
                id="fizgig-hard-min"
                type="number"
                min={30}
                max={720}
                step={30}
                value={maxRuntimeMinutes}
                onChange={(e) => setMaxRuntimeMinutes(Math.max(30, Math.min(720, Number(e.target.value) || 360)))}
              />
            </div>

            <div className={styles.fieldGroup}>
              <label htmlFor="fizgig-cu-budget">单次 CU 软预算（可选，留空不限）</label>
              <input
                id="fizgig-cu-budget"
                type="number"
                min={0.5}
                step={0.5}
                placeholder="例如 15"
                value={maxCuBudget}
                onChange={(e) => setMaxCuBudget(e.target.value)}
              />
            </div>
          </div>

          {/* Pre-mount checklist: Base models + Datasets + Repair Studio LoRAs */}
          <div className={styles.mountSection}>
            <div className={styles.mountBlock}>
              <div className={styles.mountBlockTitle}>
                <HardDrive size={14} aria-hidden />
                <strong>1. 开机预置架构底模（一键底模预设 · 自动写入 prefs.json，默认外链直拉）</strong>
              </div>
              <div className={styles.chipRow}>
                {(['anima', 'krea2', 'moss'] as const).map((arch) => {
                  const active = archList.includes(arch);
                  const entry = catalogMap[arch];
                  return (
                    <button
                      key={arch}
                      type="button"
                      className={styles.toggleChip}
                      data-active={active ? 'true' : undefined}
                      onClick={() => toggleArch(arch)}
                    >
                      {entry?.label || arch.toUpperCase()}
                      <span className="muted small"> · ≥{entry?.min_vram_gb ?? (arch === 'anima' ? 15 : 24)}G</span>
                    </button>
                  );
                })}
              </div>
              {archList.map((arch) => {
                const entry = catalogMap[arch];
                const comps = preview?.mounted_base_models?.[arch] || entry?.components || {};
                const compEntries = Object.entries(comps);
                if (compEntries.length === 0) return null;
                return (
                  <div
                    key={arch}
                    style={{
                      marginTop: 8,
                      padding: '8px 10px',
                      borderRadius: 10,
                      border: '1px solid var(--border-subtle, rgba(128,128,128,0.22))',
                      display: 'flex',
                      flexDirection: 'column',
                      gap: 6,
                    }}
                  >
                    <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', flexWrap: 'wrap', gap: 6 }}>
                      <strong className="small">{entry?.label || arch.toUpperCase()} 预设组件</strong>
                      <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
                        <button
                          type="button"
                          className="button ghost small"
                          disabled={Boolean(bindingArchKey)}
                          onClick={() => void handleBindArchPreset(arch, 'remote_only')}
                        >
                          {bindingArchKey === `${arch}:remote_only` ? '绑定中…' : '一键绑定外链（不占 Drive）'}
                        </button>
                        <button
                          type="button"
                          className="button ghost small"
                          disabled={Boolean(bindingArchKey)}
                          onClick={() => void handleBindArchPreset(arch, 'import_drive')}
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
                        const inDrive = Boolean(comp.in_drive || comp.drive_ready || comp.resolved_source === 'drive_library');
                        return (
                          <div key={role} className={styles.baseModelCell} style={!enabled ? { opacity: 0.65 } : undefined}>
                            <div className={styles.baseModelHead}>
                              <strong>{comp.label || comp.filename}</strong>
                              <span className="pill">
                                {isOptionalOffByDefault ? (enabled ? '已选附加 · ' : '可选未挂 · ') : (comp.optional ? '预览加速 · ' : '')}
                                {inDrive ? 'Drive 就绪' : '外链直拉'}
                              </span>
                            </div>
                            <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 6 }}>
                              <span className="muted small">{comp.filename}{comp.approx_gb ? ` · ~${comp.approx_gb} GB` : ''}</span>
                              {isOptionalOffByDefault && (
                                <button
                                  type="button"
                                  className="button ghost small"
                                  onClick={() => toggleOptionalRole(optKey)}
                                >
                                  {enabled ? '取消挂载' : '挂载预览'}
                                </button>
                              )}
                            </div>
                          </div>
                        );
                      })}
                    </div>
                  </div>
                );
              })}
            </div>

            <div className={styles.mountBlock}>
              <div className={styles.mountBlockTitle}>
                <FolderKanban size={14} aria-hidden />
                <strong>2. 预挂载数据集（可选，已选 {selectedDatasetIds.length} 个）</strong>
              </div>
              {datasets.length === 0 ? (
                <p className="muted small" style={{ margin: 0 }}>暂无数据集；仍可直接启动原生 Fizgig 或 Repair Studio。</p>
              ) : (
                <div className={styles.chipRow}>
                  {datasets.map((ds) => {
                    const active = selectedDatasetIds.includes(ds.id);
                    return (
                      <button
                        key={ds.id}
                        type="button"
                        className={styles.toggleChip}
                        data-active={active ? 'true' : undefined}
                        onClick={() => toggleDataset(ds.id)}
                      >
                        {ds.name} ({ds.included_count} 张)
                      </button>
                    );
                  })}
                </div>
              )}
            </div>

            <div className={styles.mountBlock}>
              <div className={styles.mountBlockTitle}>
                <Sparkles size={14} aria-hidden />
                <strong>3. 预挂载待修 LoRA（供 Repair Studio / 分析加载，已选 {mountedLoras.length} 个）</strong>
              </div>
              {mountedLoras.length > 0 && (
                <div className={styles.chipRow}>
                  {mountedLoras.map((item) => (
                    <button
                      key={`${item.source_kind}:${item.id}`}
                      type="button"
                      className={styles.toggleChip}
                      data-active="true"
                      onClick={() => toggleMountedLora(item)}
                      title="点击取消挂载"
                    >
                      {item.filename || item.id} ×
                    </button>
                  ))}
                </div>
              )}
              {(recentCheckpoints.length > 0 || libraryLoras.length > 0) && (
                <details className={styles.inlineDetails}>
                  <summary className="small muted">从近期炼丹检查点（{recentCheckpoints.length}）或模型库 LoRA（{libraryLoras.length}）选择挂载</summary>
                  <div className={styles.chipRow} style={{ marginTop: 8 }}>
                    {recentCheckpoints.slice(0, 12).map((ckpt) => {
                      const active = mountedLoras.some((m) => m.source_kind === 'checkpoint' && m.id === ckpt.id);
                      return (
                        <button
                          key={ckpt.id}
                          type="button"
                          className={styles.toggleChip}
                          data-active={active ? 'true' : undefined}
                          onClick={() => toggleMountedLora({
                            source_kind: 'checkpoint',
                            id: ckpt.id,
                            run_id: ckpt.run_id,
                            arch: ckpt.run_arch,
                            filename: ckpt.filename,
                          })}
                        >
                          [检查点] {ckpt.filename}
                        </button>
                      );
                    })}
                    {libraryLoras.slice(0, 12).map((model) => {
                      const active = mountedLoras.some((m) => m.source_kind === 'model_library' && m.id === model.id);
                      const inferred = inferTrainArchFromModel(model) || undefined;
                      return (
                        <button
                          key={model.id}
                          type="button"
                          className={styles.toggleChip}
                          data-active={active ? 'true' : undefined}
                          onClick={() => toggleMountedLora({
                            source_kind: 'model_library',
                            id: model.id,
                            arch: inferred,
                            filename: model.filename,
                          })}
                        >
                          [模型库] {model.display_name || model.filename}
                        </button>
                      );
                    })}
                  </div>
                </details>
              )}
            </div>
          </div>

          <label className={styles.checkRow}>
            <input
              type="checkbox"
              checked={syncStateEnabled}
              onChange={(e) => setSyncStateEnabled(e.target.checked)}
            />
            <span className="small">
              同步 <code>-state/</code> 优化器状态目录回 Drive（默认关闭，仅在需要跨机断点续训原生任务时开启，单代约 130 MiB–1.5 GiB）
            </span>
          </label>

          <div className={styles.noticeBanner}>
            <UploadCloud size={15} aria-hidden />
            <span>{preview?.output_sync_notice || '仅保存在默认输出根目录 /content/ai-studio/fizgig/output_loras/ 内的产物会被 Sidecar 自动同步回 Drive。'}</span>
          </div>

          <div className={styles.actionRowWrap}>
            <button
              type="button"
              className="button"
              disabled={busy === 'start' || previewLoading || Boolean(previewError) || (preview ? !preview.public_url_configured : false) || Boolean(slot?.occupied && !preview?.can_hot_reuse)}
              onClick={() => void handleStartSession()}
            >
              {busy === 'start' ? (
                <Loader2 size={15} className={styles.spin} aria-hidden />
              ) : preview?.can_hot_reuse ? (
                <Zap size={15} aria-hidden />
              ) : (
                <Terminal size={15} aria-hidden />
              )}
              {preview?.can_hot_reuse
                ? '5 秒热切至原生 Fizgig（免重装/免重下底模）'
                : '预检并启动原生 Fizgig'}
            </button>
            {slot?.occupied && !preview?.can_hot_reuse && (
              <span className="muted small">{preview?.hot_reuse_reason || '当前已有其他规格或运行中的炼丹实例占用槽位'}</span>
            )}
          </div>
        </Card>
      )}

      {/* Real-time Sidecar Synced Outputs List */}
      {session && (
        <Card
          icon={<UploadCloud size={17} strokeWidth={1.6} aria-hidden />}
          title="实时同步产物（Sidecar → Drive）"
          aside={<span className="pill">{syncedCheckpoints.length} 个权重</span>}
        >
          {syncedCheckpoints.length === 0 ? (
            <p className="muted small" style={{ margin: 0 }}>
              尚未检测到已同步的 `.safetensors` 产物。在原生 Fizgig 训练存盘或 Repair Studio 保存导出后，Sidecar 会自动核验上传并在此显示。
            </p>
          ) : (
            <div className={styles.ckptList}>
              {syncedCheckpoints.map((ckpt) => (
                <div key={ckpt.id} className={styles.ckptRowCard}>
                  <div className={styles.ckptRowInfo}>
                    <div className={styles.ckptRowTitle}>
                      <strong>{ckpt.filename}</strong>
                      <span className="pill">{checkpointOriginLabel(ckpt.artifact_origin)}</span>
                      {ckpt.epoch != null && <span className="pill">Epoch {ckpt.epoch}</span>}
                      <span className="pill">{ckpt.state === 'promoted' ? '已入库' : ckpt.state}</span>
                    </div>
                    <div className="muted small">
                      大小 {formatBytesCompact(ckpt.size_bytes)}
                      {ckpt.sha256 ? ` · SHA256 ${ckpt.sha256.slice(0, 10)}…` : ''}
                    </div>
                  </div>
                  <div className={styles.ckptRowActions}>
                    {ckpt.state === 'promoted' ? (
                      <>
                        <span className={styles.promotedTag}><CheckCircle2 size={14} aria-hidden /> 已入库模型库</span>
                        {onTryLoraInCreate && (
                          <button
                            type="button"
                            className="button secondary small"
                            onClick={() => onTryLoraInCreate(ckpt.filename)}
                          >
                            前往创作页试用 ↗
                          </button>
                        )}
                      </>
                    ) : ckpt.state === 'ready' ? (
                      <button
                        type="button"
                        className="button small"
                        disabled={promotingId === ckpt.id}
                        onClick={() => void handlePromoteSynced(ckpt)}
                      >
                        {promotingId === ckpt.id ? '入库中…' : '一键入库模型库'}
                      </button>
                    ) : null}
                  </div>
                </div>
              ))}
            </div>
          )}
        </Card>
      )}

      <ConfirmDialog
        open={confirmForceClose}
        title="确认强制关闭原生 Fizgig？"
        description="强制关闭将立即中止远端 WebUI 与正在进行的训练进程并释放物理 GPU，尚未完成上传的产物可能丢失。"
        confirmLabel="确认强制关闭"
        danger
        busy={busy === 'force-close'}
        onCancel={() => setConfirmForceClose(false)}
        onConfirm={() => void handleCloseSession(true)}
      />
    </div>
  );
}
