import { useCallback, useEffect, useMemo, useState } from 'react';
import { RefreshCw, Save, Zap } from 'lucide-react';
import {
  apiMessage,
  getAllocationRetrySettings,
  getGpuSpecOrder,
  getRestAllocationRetrySettings,
  saveAllocationRetrySettings,
  saveRestAllocationRetrySettings,
  type AllocationRetrySettings as AllocationRetryConfig,
  type GpuSpecKey,
  type RestAllocationRetrySettings as RestAllocationRetryConfig,
  type RestLocalWindowCountMode,
} from '../lib/gpu-api';
import { DEFAULT_GPU_SPEC_ORDER, formatGpuSpecName, gpuSpecId, normalizeGpuSpecKey } from '../lib/gpu-spec-order';
import { Card, Segmented } from './ui';
import styles from '../gpu.module.css';

const MIN_INTERVAL = 10;
const MAX_INTERVAL = 120;
const DEFAULT_INTERVAL = 15;
const MIN_RETRIES = 1;
const MAX_RETRIES = 60;

const REST_MIN_POST_INTERVAL_MIN = 15;
const REST_MIN_POST_INTERVAL_MAX = 300;
const REST_COOLDOWN_MIN = 2;
const REST_COOLDOWN_MAX = 60;
const REST_MAX_TOTAL_MIN = 1;
const REST_MAX_TOTAL_MAX = 40;
const REST_MAX_PER_ACCOUNT_MIN = 1;
const REST_MAX_PER_ACCOUNT_MAX = 20;
const REST_QUOTA_1M_MIN = 1;
const REST_QUOTA_1M_MAX = 10;
const REST_QUOTA_4H_MIN = 1;
const REST_QUOTA_4H_MAX = 32;
const REST_QUOTA_DAY_MIN = 1;
const REST_QUOTA_DAY_MAX = 100;
const REST_QUOTA_PROJ_1M_MIN = 1;
const REST_QUOTA_PROJ_1M_MAX = 100;

type RetryTab = 'cli' | 'rest';

function isIntInRange(raw: string, min: number, max: number): boolean {
  if (!raw.trim()) return false;
  const parsed = Number(raw);
  return Number.isInteger(parsed) && parsed >= min && parsed <= max;
}

export function AllocationRetrySettings({
  canEdit,
  orderedSpecs,
  initialTab = 'cli',
  hideCardChrome = false,
  onRestSaved,
}: {
  canEdit: boolean;
  orderedSpecs?: GpuSpecKey[];
  initialTab?: RetryTab;
  hideCardChrome?: boolean;
  onRestSaved?: (cfg: RestAllocationRetryConfig) => void;
}) {
  const [activeTab, setActiveTab] = useState<RetryTab>(initialTab);

  // CLI retry settings state
  const [saved, setSaved] = useState<AllocationRetryConfig | null>(null);
  const [fallbackOrder, setFallbackOrder] = useState<GpuSpecKey[]>(DEFAULT_GPU_SPEC_ORDER);
  const [enabled, setEnabled] = useState(false);
  const [selectedIds, setSelectedIds] = useState<string[]>([]);
  const [intervalText, setIntervalText] = useState(String(DEFAULT_INTERVAL));
  const [maxRetriesText, setMaxRetriesText] = useState('20');
  const [busy, setBusy] = useState(false);
  const [status, setStatus] = useState('');
  const [error, setError] = useState('');

  // REST retry settings state
  const [restSaved, setRestSaved] = useState<RestAllocationRetryConfig | null>(null);
  const [restEnabled, setRestEnabled] = useState(false);
  const [restMinPostText, setRestMinPostText] = useState('32');
  const [restCooldownText, setRestCooldownText] = useState('5');
  const [restMaxTotalText, setRestMaxTotalText] = useState('10');
  const [restMaxPerAccountText, setRestMaxPerAccountText] = useState('6');
  const [restEnforceLocal, setRestEnforceLocal] = useState(false);
  const [restCountMode, setRestCountMode] = useState<RestLocalWindowCountMode>('succeeded_only');
  const [restQuota1mText, setRestQuota1mText] = useState('2');
  const [restQuota4hText, setRestQuota4hText] = useState('8');
  const [restQuotaDayText, setRestQuotaDayText] = useState('20');
  const [restQuotaProj1mText, setRestQuotaProj1mText] = useState('20');
  const [restBusy, setRestBusy] = useState(false);
  const [restStatus, setRestStatus] = useState('');
  const [restError, setRestError] = useState('');

  const apply = useCallback((cfg: AllocationRetryConfig) => {
    setSaved(cfg);
    setEnabled(Boolean(cfg.enabled));
    setSelectedIds(Array.from(new Set((cfg.gpu_pool || []).map((item) => gpuSpecId(item)).filter((id): id is string => Boolean(id)))));
    setIntervalText(String(cfg.retry_interval_seconds ?? DEFAULT_INTERVAL));
    setMaxRetriesText(String(cfg.max_retries ?? 20));
  }, []);

  const applyRest = useCallback((cfg: RestAllocationRetryConfig) => {
    setRestSaved(cfg);
    setRestEnabled(Boolean(cfg.enabled));
    setRestMinPostText(String(cfg.min_post_interval_seconds ?? 32));
    setRestCooldownText(String(cfg.retry_cooldown_seconds ?? 5));
    setRestMaxTotalText(String(cfg.max_total_attempts ?? 10));
    setRestMaxPerAccountText(String(cfg.max_attempts_per_account ?? 6));
    setRestEnforceLocal(Boolean(cfg.enforce_local_window_limits));
    setRestCountMode(cfg.local_window_count_mode === 'all_attempts' ? 'all_attempts' : 'succeeded_only');
    setRestQuota1mText(String(cfg.quota_per_user_per_minute ?? 2));
    setRestQuota4hText(String(cfg.quota_per_user_per_4hours ?? 8));
    setRestQuotaDayText(String(cfg.quota_per_user_per_day ?? 20));
    setRestQuotaProj1mText(String(cfg.quota_per_project_per_minute ?? 20));
  }, []);

  useEffect(() => {
    let alive = true;
    setError('');
    setRestError('');
    Promise.all([
      getAllocationRetrySettings(),
      getRestAllocationRetrySettings().catch((cause) => {
        if (alive) setRestError(apiMessage(cause));
        return null;
      }),
      orderedSpecs && orderedSpecs.length ? Promise.resolve(null) : getGpuSpecOrder().catch(() => null),
    ]).then(([cfg, restCfg, orderRes]) => {
      if (!alive) return;
      apply(cfg);
      if (restCfg) applyRest(restCfg);
      if (orderRes?.ordered_specs?.length) {
        setFallbackOrder(orderRes.ordered_specs);
      }
    }).catch((cause) => {
      if (alive) setError(apiMessage(cause));
    });
    return () => { alive = false; };
  }, [apply, applyRest, orderedSpecs]);

  const activeOrder = useMemo(
    () => (orderedSpecs && orderedSpecs.length ? orderedSpecs : fallbackOrder),
    [orderedSpecs, fallbackOrder],
  );

  // Merge GPU order list with any previously saved custom spec so checkboxes never silently drop items.
  const availableSpecs = useMemo(() => {
    const result: GpuSpecKey[] = [];
    const seen = new Set<string>();
    for (const spec of activeOrder) {
      const norm = normalizeGpuSpecKey(spec);
      const id = norm ? `${norm.accelerator}:${norm.shape}` : null;
      if (!norm || !id || seen.has(id)) continue;
      seen.add(id);
      result.push(norm);
    }
    for (const spec of saved?.gpu_pool || []) {
      const norm = normalizeGpuSpecKey(spec);
      const id = norm ? `${norm.accelerator}:${norm.shape}` : null;
      if (!norm || !id || seen.has(id)) continue;
      seen.add(id);
      result.push(norm);
    }
    return result;
  }, [activeOrder, saved?.gpu_pool]);

  const selectedSet = useMemo(() => new Set(selectedIds), [selectedIds]);
  const draftPool = useMemo(
    () => availableSpecs.filter((spec) => {
      const id = gpuSpecId(spec);
      return Boolean(id && selectedSet.has(id));
    }),
    [availableSpecs, selectedSet],
  );

  const parsedInterval = Number(intervalText);
  const parsedMaxRetries = Number(maxRetriesText);
  const validInterval = Number.isInteger(parsedInterval) && parsedInterval >= MIN_INTERVAL && parsedInterval <= MAX_INTERVAL;
  const validMaxRetries = Number.isInteger(parsedMaxRetries) && parsedMaxRetries >= MIN_RETRIES && parsedMaxRetries <= MAX_RETRIES;

  const dirty = useMemo(() => {
    if (!saved) return false;
    const savedIds = Array.from(new Set((saved.gpu_pool || []).map((item) => gpuSpecId(item)).filter(Boolean)));
    const currentIds = draftPool.map((item) => gpuSpecId(item)).filter(Boolean);
    return (
      enabled !== Boolean(saved.enabled)
      || parsedInterval !== saved.retry_interval_seconds
      || parsedMaxRetries !== saved.max_retries
      || JSON.stringify(currentIds) !== JSON.stringify(savedIds)
    );
  }, [saved, enabled, parsedInterval, parsedMaxRetries, draftPool]);

  const validRestMinPost = isIntInRange(restMinPostText, REST_MIN_POST_INTERVAL_MIN, REST_MIN_POST_INTERVAL_MAX);
  const validRestCooldown = isIntInRange(restCooldownText, REST_COOLDOWN_MIN, REST_COOLDOWN_MAX);
  const validRestMaxTotal = isIntInRange(restMaxTotalText, REST_MAX_TOTAL_MIN, REST_MAX_TOTAL_MAX);
  const validRestMaxPerAccount = isIntInRange(restMaxPerAccountText, REST_MAX_PER_ACCOUNT_MIN, REST_MAX_PER_ACCOUNT_MAX);
  const validRestQuota1m = isIntInRange(restQuota1mText, REST_QUOTA_1M_MIN, REST_QUOTA_1M_MAX);
  const validRestQuota4h = isIntInRange(restQuota4hText, REST_QUOTA_4H_MIN, REST_QUOTA_4H_MAX);
  const validRestQuotaDay = isIntInRange(restQuotaDayText, REST_QUOTA_DAY_MIN, REST_QUOTA_DAY_MAX);
  const validRestQuotaProj1m = isIntInRange(restQuotaProj1mText, REST_QUOTA_PROJ_1M_MIN, REST_QUOTA_PROJ_1M_MAX);
  const validRestAll = (
    validRestMinPost
    && validRestCooldown
    && validRestMaxTotal
    && validRestMaxPerAccount
    && validRestQuota1m
    && validRestQuota4h
    && validRestQuotaDay
    && validRestQuotaProj1m
  );

  const restDirty = useMemo(() => {
    if (!restSaved) return false;
    return (
      restEnabled !== Boolean(restSaved.enabled)
      || Number(restMinPostText) !== restSaved.min_post_interval_seconds
      || Number(restCooldownText) !== restSaved.retry_cooldown_seconds
      || Number(restMaxTotalText) !== restSaved.max_total_attempts
      || Number(restMaxPerAccountText) !== restSaved.max_attempts_per_account
      || restEnforceLocal !== Boolean(restSaved.enforce_local_window_limits)
      || restCountMode !== restSaved.local_window_count_mode
      || Number(restQuota1mText) !== restSaved.quota_per_user_per_minute
      || Number(restQuota4hText) !== restSaved.quota_per_user_per_4hours
      || Number(restQuotaDayText) !== restSaved.quota_per_user_per_day
      || Number(restQuotaProj1mText) !== restSaved.quota_per_project_per_minute
    );
  }, [
    restSaved,
    restEnabled,
    restMinPostText,
    restCooldownText,
    restMaxTotalText,
    restMaxPerAccountText,
    restEnforceLocal,
    restCountMode,
    restQuota1mText,
    restQuota4hText,
    restQuotaDayText,
    restQuotaProj1mText,
  ]);

  function toggleSpec(spec: GpuSpecKey) {
    const id = gpuSpecId(spec);
    if (!id) return;
    setSelectedIds((curr) => (curr.includes(id) ? curr.filter((x) => x !== id) : [...curr, id]));
    setStatus('');
  }

  async function save() {
    if (!canEdit || busy || !validInterval || !validMaxRetries) return;
    setBusy(true);
    setError('');
    setStatus('');
    try {
      const next = await saveAllocationRetrySettings({
        enabled,
        gpu_pool: draftPool,
        retry_interval_seconds: parsedInterval,
        max_retries: parsedMaxRetries,
      });
      apply(next);
      setStatus(next.enabled ? '自动排队抢卡策略已保存并生效。' : '自动排队抢卡已关闭并保存。');
    } catch (cause) {
      setError(apiMessage(cause));
    } finally {
      setBusy(false);
    }
  }

  async function saveRest() {
    if (!canEdit || restBusy || !validRestAll) return;
    setRestBusy(true);
    setRestError('');
    setRestStatus('');
    try {
      const next = await saveRestAllocationRetrySettings({
        enabled: restEnabled,
        min_post_interval_seconds: Number(restMinPostText),
        retry_cooldown_seconds: Number(restCooldownText),
        max_total_attempts: Number(restMaxTotalText),
        max_attempts_per_account: Number(restMaxPerAccountText),
        enforce_local_window_limits: restEnforceLocal,
        local_window_count_mode: restCountMode,
        quota_per_user_per_minute: Number(restQuota1mText),
        quota_per_user_per_4hours: Number(restQuota4hText),
        quota_per_user_per_day: Number(restQuotaDayText),
        quota_per_project_per_minute: Number(restQuotaProj1mText),
      });
      applyRest(next);
      setRestStatus(next.enabled ? '官方 REST API 抢卡与配额策略已保存并生效。' : '官方 REST API 自动排队抢卡已关闭并保存。');
      onRestSaved?.(next);
    } catch (cause) {
      setRestError(apiMessage(cause));
    } finally {
      setRestBusy(false);
    }
  }

  const body = (
    <div className={styles.stack}>
      {!hideCardChrome && (
        <div className={styles.retryTabsWrap}>
          <Segmented<RetryTab>
            ariaLabel="抢卡通道设置切换"
            value={activeTab}
            onChange={setActiveTab}
            options={[
              {
                value: 'cli',
                label: 'CLI 隧道抢卡设置',
                sub: saved ? (saved.enabled ? '已启用' : '已关闭') : undefined,
                icon: <RefreshCw size={14} strokeWidth={1.7} aria-hidden />,
              },
              {
                value: 'rest',
                label: '官方 REST API 抢卡与配额设置',
                sub: restSaved ? (restSaved.enabled ? '已启用' : '已关闭') : undefined,
                icon: <Zap size={14} strokeWidth={1.7} aria-hidden />,
              },
            ]}
          />
        </div>
      )}

      {activeTab === 'cli' ? (
        <div className={styles.stack} aria-label="CLI 隧道抢卡设置">
          <p className="muted small">
            遇到 Colab 503、分配超时或无可用卡时，自动等待旧租约安全释放后继续排队重试（作用于创作模式、图片反推、真实冒烟、原生 ComfyUI 及 API 自动开机）；遇到 429 限流立即停止以保护账号。
          </p>
          {status && <p className="status" role="status">{status}</p>}
          {error && <p className="status error" role="alert">{error}</p>}

          {!saved ? (
            !error && <p className="muted small">正在读取自动排队抢卡策略…</p>
          ) : (
            <div className={styles.stack}>
              <label className={styles.retryToggleRow}>
                <input
                  type="checkbox"
                  checked={enabled}
                  disabled={!canEdit || busy}
                  onChange={(e) => {
                    setEnabled(e.target.checked);
                    setStatus('');
                  }}
                />
                <span>
                  <strong>启用自动排队抢卡</strong>（遇 503 / 无卡自动重试，可随时取消任务）
                </span>
              </label>

              <fieldset className={styles.retryPoolFieldset} disabled={!canEdit || busy}>
                <div className={styles.retryPoolHead}>
                  <legend>参与重试的显卡池（复选，未勾选时仅死磕本次所选 GPU）</legend>
                  {canEdit && (
                    <div className={styles.retryPoolQuickActions}>
                      <button
                        type="button"
                        className="button ghost small"
                        disabled={busy || selectedIds.length === availableSpecs.length}
                        onClick={() => {
                          setSelectedIds(availableSpecs.map((s) => gpuSpecId(s)).filter((id): id is string => Boolean(id)));
                          setStatus('');
                        }}
                      >
                        全选
                      </button>
                      <button
                        type="button"
                        className="button ghost small"
                        disabled={busy || selectedIds.length === 0}
                        onClick={() => {
                          setSelectedIds([]);
                          setStatus('');
                        }}
                      >
                        清空
                      </button>
                    </div>
                  )}
                </div>
                <div className={styles.retryPoolGrid}>
                  {availableSpecs.map((spec) => {
                    const id = gpuSpecId(spec) || `${spec.accelerator}:${spec.shape}`;
                    const checked = selectedSet.has(id);
                    return (
                      <label key={id} className={styles.retryPoolChip} data-checked={checked ? 'true' : undefined}>
                        <input
                          type="checkbox"
                          checked={checked}
                          onChange={() => toggleSpec(spec)}
                        />
                        <span>{formatGpuSpecName(spec)}</span>
                      </label>
                    );
                  })}
                </div>
                <p className="muted small">
                  重试时始终优先尝试本次所选 GPU，失败后再按「GPU 规格顺序表」从低到高轮询上方勾选的显卡。创作模式会自动过滤低于工作流默认最低规格的显卡；图片反推仅支持向上切换高于本次所选的显卡；真实冒烟固定使用原工作流规格、不切换显卡池；选择「智能调度 / 轮询 / 空闲优先」时会先按策略轮换多账号、再切换显卡，选择「余额最多」时仅重试余额最多的单个账号。
                </p>
              </fieldset>

              <div className={styles.retryFieldsRow}>
                <label className="field">
                  最小重试间隔（{MIN_INTERVAL} ~ {MAX_INTERVAL} 秒，含 0~5s 随机抖动）
                  <input
                    type="number"
                    min={MIN_INTERVAL}
                    max={MAX_INTERVAL}
                    step={1}
                    disabled={!canEdit || busy}
                    value={intervalText}
                    onChange={(e) => {
                      setIntervalText(e.target.value);
                      setStatus('');
                    }}
                  />
                  {!validInterval && (
                    <span className="status error">请输入 {MIN_INTERVAL} ~ {MAX_INTERVAL} 之间的整数秒</span>
                  )}
                </label>
                <label className="field">
                  最大重试次数（{MIN_RETRIES} ~ {MAX_RETRIES} 次）
                  <input
                    type="number"
                    min={MIN_RETRIES}
                    max={MAX_RETRIES}
                    step={1}
                    disabled={!canEdit || busy}
                    value={maxRetriesText}
                    onChange={(e) => {
                      setMaxRetriesText(e.target.value);
                      setStatus('');
                    }}
                  />
                  {!validMaxRetries && (
                    <span className="status error">请输入 {MIN_RETRIES} ~ {MAX_RETRIES} 之间的整数</span>
                  )}
                </label>
              </div>
              <p className="muted small">
                重试间隔从上次发起申请起算，已消耗的请求与旧租约核验时间（HTTP 503 约 5s 短缓冲，超时/断连约 60s）会自动抵扣，不重复叠加；遇到明确无卡秒拒时仍会补足冷却以防触发 429。
              </p>

              {canEdit && (
                <div className="actions">
                  <button
                    type="button"
                    className="button small"
                    disabled={busy || !dirty || !validInterval || !validMaxRetries}
                    onClick={() => void save()}
                  >
                    <Save size={14} aria-hidden />
                    {busy ? '保存中…' : '保存策略'}
                  </button>
                </div>
              )}
            </div>
          )}
        </div>
      ) : (
        <div className={styles.stack} aria-label="官方 REST API 抢卡与配额设置">
          <p className="muted small">
            独立作用于原生 ComfyUI 的 <strong>官方 REST API</strong> 抢卡通道（与 CLI 隧道策略完全隔离）。REST 通道严格<strong>锁定本次所选 GPU 规格，不做升/降配</strong>，支持多账号自动轮询与发包节流；收到上游 429 时自动触发渐进退避冷却（65s → 300s → 900s）。
          </p>
          {restStatus && <p className="status" role="status">{restStatus}</p>}
          {restError && <p className="status error" role="alert">{restError}</p>}

          {!restSaved ? (
            !restError && <p className="muted small">正在读取官方 REST API 抢卡与配额策略…</p>
          ) : (
            <div className={styles.stack}>
              <label className={styles.retryToggleRow}>
                <input
                  type="checkbox"
                  checked={restEnabled}
                  disabled={!canEdit || restBusy}
                  onChange={(e) => {
                    setRestEnabled(e.target.checked);
                    setRestStatus('');
                  }}
                />
                <span>
                  <strong>启用官方 REST API 自动排队抢卡</strong>（锁定目标 GPU，按预算轮询重试）
                </span>
              </label>

              <div className={styles.retryFieldsRow}>
                <label className="field">
                  同号最小发包间隔（{REST_MIN_POST_INTERVAL_MIN} ~ {REST_MIN_POST_INTERVAL_MAX} 秒）
                  <input
                    type="number"
                    min={REST_MIN_POST_INTERVAL_MIN}
                    max={REST_MIN_POST_INTERVAL_MAX}
                    step={1}
                    disabled={!canEdit || restBusy}
                    value={restMinPostText}
                    onChange={(e) => { setRestMinPostText(e.target.value); setRestStatus(''); }}
                  />
                  {!validRestMinPost && <span className="status error">请输入 {REST_MIN_POST_INTERVAL_MIN} ~ {REST_MIN_POST_INTERVAL_MAX} 的整数秒</span>}
                </label>
                <label className="field">
                  LRO 结束后最小喘息间隔（{REST_COOLDOWN_MIN} ~ {REST_COOLDOWN_MAX} 秒）
                  <input
                    type="number"
                    min={REST_COOLDOWN_MIN}
                    max={REST_COOLDOWN_MAX}
                    step={1}
                    disabled={!canEdit || restBusy}
                    value={restCooldownText}
                    onChange={(e) => { setRestCooldownText(e.target.value); setRestStatus(''); }}
                  />
                  {!validRestCooldown && <span className="status error">请输入 {REST_COOLDOWN_MIN} ~ {REST_COOLDOWN_MAX} 的整数秒</span>}
                </label>
                <label className="field">
                  单次任务最大尝试预算（{REST_MAX_TOTAL_MIN} ~ {REST_MAX_TOTAL_MAX} 次）
                  <input
                    type="number"
                    min={REST_MAX_TOTAL_MIN}
                    max={REST_MAX_TOTAL_MAX}
                    step={1}
                    disabled={!canEdit || restBusy}
                    value={restMaxTotalText}
                    onChange={(e) => { setRestMaxTotalText(e.target.value); setRestStatus(''); }}
                  />
                  {!validRestMaxTotal && <span className="status error">请输入 {REST_MAX_TOTAL_MIN} ~ {REST_MAX_TOTAL_MAX} 的整数</span>}
                </label>
                <label className="field">
                  单账号最大尝试次数（{REST_MAX_PER_ACCOUNT_MIN} ~ {REST_MAX_PER_ACCOUNT_MAX} 次）
                  <input
                    type="number"
                    min={REST_MAX_PER_ACCOUNT_MIN}
                    max={REST_MAX_PER_ACCOUNT_MAX}
                    step={1}
                    disabled={!canEdit || restBusy}
                    value={restMaxPerAccountText}
                    onChange={(e) => { setRestMaxPerAccountText(e.target.value); setRestStatus(''); }}
                  />
                  {!validRestMaxPerAccount && <span className="status error">请输入 {REST_MAX_PER_ACCOUNT_MIN} ~ {REST_MAX_PER_ACCOUNT_MAX} 的整数</span>}
                </label>
              </div>

              <fieldset className={styles.retryPoolFieldset} disabled={!canEdit || restBusy}>
                <div className={styles.retryPoolHead}>
                  <legend>防突刺节流与本地配额护栏</legend>
                </div>
                <div className={styles.retryFieldsRow}>
                  <label className="field">
                    单 Google 账号每分钟发包上限（{REST_QUOTA_1M_MIN} ~ {REST_QUOTA_1M_MAX}）
                    <input
                      type="number"
                      min={REST_QUOTA_1M_MIN}
                      max={REST_QUOTA_1M_MAX}
                      step={1}
                      value={restQuota1mText}
                      onChange={(e) => { setRestQuota1mText(e.target.value); setRestStatus(''); }}
                    />
                    {!validRestQuota1m && <span className="status error">请输入 {REST_QUOTA_1M_MIN} ~ {REST_QUOTA_1M_MAX} 的整数</span>}
                  </label>
                  <label className="field">
                    同 GCP 项目每分钟发包上限（{REST_QUOTA_PROJ_1M_MIN} ~ {REST_QUOTA_PROJ_1M_MAX}）
                    <input
                      type="number"
                      min={REST_QUOTA_PROJ_1M_MIN}
                      max={REST_QUOTA_PROJ_1M_MAX}
                      step={1}
                      value={restQuotaProj1mText}
                      onChange={(e) => { setRestQuotaProj1mText(e.target.value); setRestStatus(''); }}
                    />
                    {!validRestQuotaProj1m && <span className="status error">请输入 {REST_QUOTA_PROJ_1M_MIN} ~ {REST_QUOTA_PROJ_1M_MAX} 的整数</span>}
                  </label>
                  <label className="field">
                    单号 4 小时参考配额（{REST_QUOTA_4H_MIN} ~ {REST_QUOTA_4H_MAX}）
                    <input
                      type="number"
                      min={REST_QUOTA_4H_MIN}
                      max={REST_QUOTA_4H_MAX}
                      step={1}
                      value={restQuota4hText}
                      onChange={(e) => { setRestQuota4hText(e.target.value); setRestStatus(''); }}
                    />
                    {!validRestQuota4h && <span className="status error">请输入 {REST_QUOTA_4H_MIN} ~ {REST_QUOTA_4H_MAX} 的整数</span>}
                  </label>
                  <label className="field">
                    单号 24 小时参考配额（{REST_QUOTA_DAY_MIN} ~ {REST_QUOTA_DAY_MAX}）
                    <input
                      type="number"
                      min={REST_QUOTA_DAY_MIN}
                      max={REST_QUOTA_DAY_MAX}
                      step={1}
                      value={restQuotaDayText}
                      onChange={(e) => { setRestQuotaDayText(e.target.value); setRestStatus(''); }}
                    />
                    {!validRestQuotaDay && <span className="status error">请输入 {REST_QUOTA_DAY_MIN} ~ {REST_QUOTA_DAY_MAX} 的整数</span>}
                  </label>
                </div>

                <label className={styles.retryToggleRow}>
                  <input
                    type="checkbox"
                    checked={restEnforceLocal}
                    onChange={(e) => {
                      setRestEnforceLocal(e.target.checked);
                      setRestStatus('');
                    }}
                  />
                  <span>
                    <strong>启用严格本地 4h / 24h 硬拦截</strong>（默认关闭，仅作观测展示，避免将 NO_RUNTIMES 误判限流）
                  </span>
                </label>

                {restEnforceLocal && (
                  <label className="field">
                    4h / 24h 本地硬拦截计次口径
                    <select
                      value={restCountMode}
                      onChange={(e) => {
                        setRestCountMode(e.target.value === 'all_attempts' ? 'all_attempts' : 'succeeded_only');
                        setRestStatus('');
                      }}
                    >
                      <option value="succeeded_only">仅统计成功创建（succeeded_only · 推荐）</option>
                      <option value="all_attempts">统计全部发包尝试（all_attempts · 保守）</option>
                    </select>
                  </label>
                )}

                <p className="muted small">
                  最小发包间隔按「同 Google 账号两次 POST 发起时间」计算（多账号间互不阻塞）；实际配额以 GCP 控制台与上游真实 429 响应为准。
                </p>
              </fieldset>

              {canEdit && (
                <div className="actions">
                  <button
                    type="button"
                    className="button small"
                    disabled={restBusy || !restDirty || !validRestAll}
                    onClick={() => void saveRest()}
                  >
                    <Save size={14} aria-hidden />
                    {restBusy ? '保存中…' : '保存 REST 策略'}
                  </button>
                </div>
              )}
            </div>
          )}
        </div>
      )}
    </div>
  );

  if (hideCardChrome) {
    return body;
  }

  const activePill = activeTab === 'cli'
    ? (saved ? <span className={`pill ${saved.enabled ? 'solid' : ''}`}>{saved.enabled ? 'CLI 已启用' : 'CLI 已关闭'}</span> : undefined)
    : (restSaved ? <span className={`pill ${restSaved.enabled ? 'solid' : ''}`}>{restSaved.enabled ? 'REST 已启用' : 'REST 已关闭'}</span> : undefined);

  return (
    <Card
      icon={activeTab === 'rest' ? <Zap size={17} strokeWidth={1.6} aria-hidden /> : <RefreshCw size={17} strokeWidth={1.6} aria-hidden />}
      title="自动排队抢卡"
      aside={activePill}
    >
      {body}
    </Card>
  );
}
