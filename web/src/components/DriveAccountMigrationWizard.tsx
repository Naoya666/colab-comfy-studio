import { useCallback, useEffect, useMemo, useRef, useState, type ChangeEvent, type FormEvent } from 'react';
import {
  AlertTriangle,
  ArrowLeftRight,
  Boxes,
  CheckCircle2,
  Cloud,
  Database,
  Download,
  ExternalLink,
  HardDrive,
  Image as ImageIcon,
  KeyRound,
  Lock,
  Pause,
  Play,
  RefreshCw,
  RotateCcw,
  ShieldAlert,
  ShieldCheck,
  Trash2,
  Upload,
  Workflow,
  X,
} from 'lucide-react';
import {
  confirmDriveEncryptionBackup,
  generateDriveEncryptionKey,
  getConfirmedActivatableKeys,
  getDriveEncryptionStatus,
  parseLocalKeyFilePreview,
  triggerKeyFileDownload,
  updateDriveEncryptionConfig,
  type DriveEncryptionStatus,
} from '../lib/drive-encryption-api';
import {
  EXTERNAL_MODEL_SOURCE_RISK_NOTICE,
  PLAINTEXT_ASSETS_EXCEPTION_NOTICE,
  TERMINAL_ACCOUNT_MIGRATION_STATES,
  acceptAccountMigrationJob,
  accountMigrationBucketLabel,
  accountMigrationProgressPercent,
  accountMigrationStateLabel,
  buildPresetOptions,
  cancelAccountMigrationJob,
  createAccountMigrationJob,
  executeAccountMigrationCleanup,
  executeAccountMigrationCutover,
  getAccountMigrationEligibility,
  getAccountMigrationJob,
  getAccountMigrationSourceCleanupReport,
  inferWizardStepForJob,
  listAccountMigrationJobItems,
  listAccountMigrationJobs,
  pauseAccountMigrationJob,
  previewAccountMigration,
  previewAccountMigrationCleanup,
  previewAccountMigrationCutover,
  previewAccountMigrationTransport,
  reconcileAccountMigrationSourceCleanup,
  resumeAccountMigrationJob,
  retryFailedAccountMigrationJob,
  validateAccountMigrationJob,
  type DriveMigrationCleanupPreviewResponse,
  type DriveMigrationCutoverPreviewResponse,
  type DriveMigrationEligibilityResponse,
  type DriveMigrationEncryptionMode,
  type DriveMigrationJob,
  type DriveMigrationJobItem,
  type DriveMigrationModelsWithSourcePolicy,
  type DriveMigrationOptionsDraft,
  type DriveMigrationOutputsFilter,
  type DriveMigrationPreset,
  type DriveMigrationPreviewResponse,
  type DriveMigrationSourceCleanupReport,
  type DriveMigrationSourceDisposition,
  type DriveMigrationTransport,
  type DriveMigrationTransportPreviewResponse,
  type MigrationValidation,
} from '../lib/drive-account-migration-api';
import {
  executeDriveCleanup,
  previewDriveCleanup,
  type DriveCleanupJob,
  type DriveCleanupPreview,
} from '../lib/drive-storage';
import { useDriveReauth } from '../lib/use-drive-reauth';
import { apiMessage, buildOidcLoginUrl, reauthSession } from '../lib/gpu-api';
import { formatDateTime } from '../lib/ui-helpers';
import { formatStorageBytes } from './LocalStorageGovernance';
import wizStyles from './DriveAccountMigrationWizard.module.css';

export interface DriveAccountMigrationWizardProps {
  open: boolean;
  canEdit: boolean;
  initialSourceAccountId?: string;
  initialPreset?: DriveMigrationPreset;
  onClose: () => void;
  onMutated?: () => void;
  onOpenGallery?: () => void;
  onOpenNativeWorkspace?: (validation?: MigrationValidation) => void;
  onOpenModels?: () => void;
  onOpenDatasets?: () => void;
}

const ITEM_PAGE_SIZE = 200;

function sameIds(actual: string[] | undefined, expected: string[]) {
  if (!Array.isArray(actual) || actual.length !== expected.length) return false;
  const ids = new Set(expected);
  return ids.size === new Set(actual).size && actual.every(id => ids.has(id));
}

const STEP_TITLES: ReadonlyArray<{ step: 1 | 2 | 3 | 4 | 5; label: string }> = [
  { step: 1, label: '选择账号与预设' },
  { step: 2, label: '选择内容和策略' },
  { step: 3, label: '备份密钥与预演' },
  { step: 4, label: '搬运与切流' },
  { step: 5, label: '验收与收尾' },
];

export function DriveAccountMigrationWizard({
  open,
  canEdit,
  initialSourceAccountId,
  initialPreset = 'privacy_isolation',
  onClose,
  onMutated,
  onOpenGallery,
  onOpenNativeWorkspace,
  onOpenModels,
  onOpenDatasets,
}: DriveAccountMigrationWizardProps) {
  const [step, setStep] = useState<1 | 2 | 3 | 4 | 5>(1);
  const [preset, setPreset] = useState<DriveMigrationPreset>(initialPreset);
  const [eligibility, setEligibility] = useState<DriveMigrationEligibilityResponse | null>(null);
  const [recentJobs, setRecentJobs] = useState<DriveMigrationJob[]>([]);
  const [loadingInit, setLoadingInit] = useState(false);

  const [sourceAccountId, setSourceAccountId] = useState<string>(initialSourceAccountId || '');
  const [targetAccountId, setTargetAccountId] = useState<string>('');
  const [options, setOptions] = useState<DriveMigrationOptionsDraft>(() => buildPresetOptions(initialPreset));

  // Target B Vault key helper in Step 3
  const [targetEncStatus, setTargetEncStatus] = useState<DriveEncryptionStatus | null>(null);
  const [ephemeralBackup, setEphemeralBackup] = useState<{
    keyId: string;
    filename: string;
    content: string;
    downloaded: boolean;
  } | null>(null);
  const backupFileRef = useRef<HTMLInputElement>(null);

  // Inline recent re-authentication (never persisted)
  const [reauthPassword, setReauthPassword] = useState('');
  const [reauthBusy, setReauthBusy] = useState(false);

  // Step 3 preview & explicit separate confirmations
  const [preview, setPreview] = useState<DriveMigrationPreviewResponse | null>(null);
  const [previewIdemKey, setPreviewIdemKey] = useState('');
  const [confirmKeyImport, setConfirmKeyImport] = useState(false);
  const [confirmColabTrust, setConfirmColabTrust] = useState(false);
  const [confirmRebindScope, setConfirmRebindScope] = useState(false);
  const [confirmTargetImpact, setConfirmTargetImpact] = useState(false);
  const [confirmStartJob, setConfirmStartJob] = useState(false);

  // Step 4 & 5 active job + items
  const [activeJob, setActiveJob] = useState<DriveMigrationJob | null>(null);
  const [jobItems, setJobItems] = useState<DriveMigrationJobItem[]>([]);
  const [itemOffset, setItemOffset] = useState(0);
  const [itemTotal, setItemTotal] = useState(0);
  const jobRequest = useRef(0);
  const currentJobId = useRef('');
  const [itemsStateFilter, setItemsStateFilter] = useState<string>('');

  // Step 4 transport switch preview
  const [transportSwitchTarget, setTransportSwitchTarget] = useState<DriveMigrationTransport>('local');
  const [transportPreview, setTransportPreview] = useState<DriveMigrationTransportPreviewResponse | null>(null);
  const [confirmSwitchColabTrust, setConfirmSwitchColabTrust] = useState(false);

  // Step 4 cutover preview & optional group exclusions
  const [excludedGroups, setExcludedGroups] = useState<Set<string>>(new Set());
  const [excludedFileIds, setExcludedFileIds] = useState<Set<string>>(new Set());
  const [cutoverPreview, setCutoverPreview] = useState<DriveMigrationCutoverPreviewResponse | null>(null);
  const [confirmCutover, setConfirmCutover] = useState(false);

  // Step 4/5 cleanup (`target_staged` or `source_trash`) + Step 5 source report & permanent delete
  const [cleanupPreview, setCleanupPreview] = useState<DriveMigrationCleanupPreviewResponse | null>(null);
  const [selectedCleanupFileIds, setSelectedCleanupFileIds] = useState<Set<string>>(new Set());
  const [confirmCleanupExec, setConfirmCleanupExec] = useState(false);

  const [sourceReport, setSourceReport] = useState<DriveMigrationSourceCleanupReport | null>(null);
  const [showSourceReport, setShowSourceReport] = useState(false);
  const [selectedPermDeleteIds, setSelectedPermDeleteIds] = useState<Set<string>>(new Set());
  const [permDeletePreview, setPermDeletePreview] = useState<(DriveCleanupPreview & { selectedIds: string[] }) | null>(null);
  const [permDeleteJobResult, setPermDeleteJobResult] = useState<DriveCleanupJob | null>(null);
  const [confirmPermDelete, setConfirmPermDelete] = useState(false);

  const [busyAction, setBusyAction] = useState('');
  const [error, setError] = useState('');
  const [notice, setNotice] = useState('');

  const reauthInfo = eligibility?.reauth;
  const { recent: reauthRecent, checkReauthError } = useDriveReauth(reauthInfo);
  const showError = useCallback((cause: unknown) => {
    checkReauthError(cause);
    setError(apiMessage(cause));
  }, [checkReauthError]);

  // Clear sensitive ephemeral buffers on close/unmount
  useEffect(() => {
    if (!open) {
      setEphemeralBackup(null);
      setReauthPassword('');
    }
    return () => {
      setEphemeralBackup(null);
      setReauthPassword('');
    };
  }, [open]);

  const resetPreviewConfirmations = useCallback(() => {
    setPreview(null);
    setPreviewIdemKey('');
    setConfirmKeyImport(false);
    setConfirmColabTrust(false);
    setConfirmRebindScope(false);
    setConfirmTargetImpact(false);
    setConfirmStartJob(false);
  }, []);

  const clearDeletePreview = useCallback(() => {
    setPermDeletePreview(null);
    setConfirmPermDelete(false);
  }, []);

  const resetSourceReport = useCallback(() => {
    clearDeletePreview();
    setSourceReport(null);
    setShowSourceReport(false);
    setSelectedPermDeleteIds(new Set());
    setPermDeleteJobResult(null);
  }, [clearDeletePreview]);

  const loadJobBundle = useCallback(async (jobId: string, stateFilter = '', offset = 0, signal?: AbortSignal) => {
    const request = ++jobRequest.current;
    const [jobData, itemsRes] = await Promise.all([
      getAccountMigrationJob(jobId, signal),
      listAccountMigrationJobItems(jobId, { state: stateFilter || undefined, limit: ITEM_PAGE_SIZE, offset, signal }),
    ]);
    if (signal?.aborted || request !== jobRequest.current) return null;
    if (currentJobId.current !== jobId) {
      currentJobId.current = jobId;
      resetSourceReport();
      setCleanupPreview(null);
      setSelectedCleanupFileIds(new Set());
      setConfirmCleanupExec(false);
      setTransportPreview(null);
      setConfirmSwitchColabTrust(false);
      setCutoverPreview(null);
      setConfirmCutover(false);
      setExcludedGroups(new Set());
      setExcludedFileIds(new Set());
      setNotice('');
      setError('');
    }
    setActiveJob(jobData);
    setItemsStateFilter(stateFilter);
    setItemOffset(offset);
    setItemTotal(itemsRes.total);
    setJobItems(itemsRes.items || []);
    return jobData;
  }, [resetSourceReport]);

  const loadPage = async (state: string, offset: number) => {
    if (!activeJob || busyAction) return;
    setBusyAction('page');
    try {
      await loadJobBundle(activeJob.id, state, offset);
    } catch (cause) {
      showError(cause);
    } finally {
      setBusyAction('');
    }
  };

  const loadInitialContext = useCallback(async () => {
    setLoadingInit(true);
    setError('');
    try {
      const [elig, jobsRes] = await Promise.all([
        getAccountMigrationEligibility(),
        listAccountMigrationJobs({ limit: 10 }),
      ]);
      setEligibility(elig);
      const jobsList = jobsRes.items || [];
      setRecentJobs(jobsList);

      const accounts = elig.accounts || [];
      const usableSources = accounts.filter((a) => a.can_be_source);
      const preferredSrc =
        (initialSourceAccountId && usableSources.some((a) => a.account_id === initialSourceAccountId)
          ? initialSourceAccountId
          : '') ||
        usableSources[0]?.account_id ||
        '';
      setSourceAccountId((prev) => prev || preferredSrc);

      const usableTargets = accounts.filter((a) => a.can_be_target && a.account_id !== (preferredSrc || sourceAccountId));
      setTargetAccountId((prev) =>
        prev && prev !== (preferredSrc || sourceAccountId) ? prev : usableTargets[0]?.account_id || '',
      );

      // Resume non-terminal active job automatically if present
      const guardedJobId = elig.active_guard?.job_id;
      const nonTerminal =
        (guardedJobId ? jobsList.find((j) => j.id === guardedJobId) : undefined) ||
        jobsList.find((j) => !TERMINAL_ACCOUNT_MIGRATION_STATES.has(j.state));
      if (nonTerminal) {
        const loaded = await loadJobBundle(nonTerminal.id);
        if (loaded) setStep(inferWizardStepForJob(loaded));
      }
    } catch (cause) {
      showError(cause);
    } finally {
      setLoadingInit(false);
    }
  }, [initialSourceAccountId, loadJobBundle, sourceAccountId, showError]);

  useEffect(() => {
    if (!open) return;
    setPreset(initialPreset);
    setOptions(buildPresetOptions(initialPreset));
    void loadInitialContext();
  }, [open, initialPreset]); // eslint-disable-line react-hooks/exhaustive-deps

  // Load Target B encryption status when entering Step 3
  const refreshTargetEncStatus = useCallback(async () => {
    if (!targetAccountId) {
      setTargetEncStatus(null);
      return;
    }
    try {
      const st = await getDriveEncryptionStatus({ accountId: targetAccountId });
      setTargetEncStatus(st);
    } catch {
      setTargetEncStatus(null);
    }
  }, [targetAccountId]);

  useEffect(() => {
    if (open && step === 3 && targetAccountId) {
      void refreshTargetEncStatus();
    }
  }, [open, step, targetAccountId, refreshTargetEncStatus]);

  // Poll active running/queued/publishing/cutting_over/trashing_source job every 2.5s
  useEffect(() => {
    if (!open || !activeJob || busyAction) return;
    if (
      !['queued', 'preparing', 'running', 'publishing', 'cutting_over', 'trashing_source'].includes(
        activeJob.state,
      )
    ) {
      return;
    }
    let pending = false;
    const controller = new AbortController();
    const timer = window.setInterval(() => {
      if (pending) return;
      pending = true;
      void loadJobBundle(activeJob.id, itemsStateFilter, itemOffset, controller.signal)
        .catch(() => {}).finally(() => { pending = false; });
    }, 2500);
    return () => {
      window.clearInterval(timer);
      controller.abort();
    };
  }, [open, activeJob, busyAction, itemsStateFilter, itemOffset, loadJobBundle]);

  const capabilities = eligibility?.capabilities;
  const colabRelayAllowed = Boolean(
    capabilities?.colab_cpu_enabled && eligibility?.colab_cpu?.runtime_available,
  );
  const sourceTrashAllowed = Boolean(capabilities?.source_trash_enabled);
  const permDeleteAllowed = Boolean(capabilities?.permanent_delete_enabled);

  const accountsById = useMemo(() => {
    const map = new Map<string, DriveMigrationEligibilityResponse['accounts'][number]>();
    for (const acc of eligibility?.accounts || []) {
      map.set(acc.account_id, acc);
    }
    return map;
  }, [eligibility]);

  const sourceAcct = accountsById.get(sourceAccountId) || null;
  const targetAcct = accountsById.get(targetAccountId) || null;

  // Compute accounts currently writing to Source A vs third-party accounts C (unchanged)
  const topologyView = useMemo(() => {
    const all = eligibility?.accounts || [];
    const writingToSource: typeof all = [];
    const thirdPartyUnchanged: typeof all = [];
    for (const acc of all) {
      const effDest = acc.compute_drive_delegated_to || acc.account_id;
      if (sourceAccountId && effDest === sourceAccountId) {
        writingToSource.push(acc);
      } else if (acc.account_id !== sourceAccountId && acc.account_id !== targetAccountId) {
        thirdPartyUnchanged.push(acc);
      }
    }
    const defaultStorageId =
      eligibility?.resolved_default_storage_account_id || eligibility?.default_storage_account_id || null;
    const defaultPointsToSource = Boolean(sourceAccountId && defaultStorageId === sourceAccountId);
    return {
      writingToSource,
      thirdPartyUnchanged,
      defaultStorageId,
      defaultPointsToSource,
    };
  }, [eligibility, sourceAccountId, targetAccountId]);

  const sourceDatasets = useMemo(
    () =>
      (eligibility?.datasets || []).filter(
        (ds) => !ds.drive_account_id || ds.drive_account_id === sourceAccountId,
      ),
    [eligibility?.datasets, sourceAccountId],
  );

  // A refreshed key status or a different target must not reselect accounts.
  const initializedSource = useRef('');
  useEffect(() => {
    if (!sourceAcct || initializedSource.current === sourceAcct.account_id) return;
    initializedSource.current = sourceAcct.account_id;
    const ids = topologyView.writingToSource.map(a => a.account_id);
    setOptions(prev => ({
      ...prev,
      rebind_account_ids: ids,
      switch_default_storage: topologyView.defaultPointsToSource,
    }));
  }, [sourceAcct, topologyView]);


  useEffect(() => {
    if (!sourceAccountId) return;
    setOptions((prev) => ({
      ...prev,
      target_new_write_encryption:
        prev.encryption_mode === 'preserve' && sourceAcct?.encryption.enabled
          ? Boolean(targetAcct?.encryption.enabled)
          : null,
    }));
    resetPreviewConfirmations();
  }, [
    sourceAccountId,
    targetAccountId,
    sourceAcct?.encryption.enabled,
    targetAcct?.encryption.enabled,
    resetPreviewConfirmations,
  ]);

  const handleSelectPreset = (nextPreset: DriveMigrationPreset) => {
    setPreset(nextPreset);
    const nextOpts = buildPresetOptions(nextPreset);
    nextOpts.rebind_account_ids = topologyView.writingToSource.map((a) => a.account_id);
    nextOpts.switch_default_storage = topologyView.defaultPointsToSource;
    setOptions(nextOpts);
    resetPreviewConfirmations();
  };

  const handleReauthSubmit = async (e: FormEvent) => {
    e.preventDefault();
    if (!reauthPassword.trim() || reauthBusy) return;
    setReauthBusy(true);
    setError('');
    try {
      await reauthSession(reauthPassword);
      setReauthPassword('');
      const freshElig = await getAccountMigrationEligibility();
      setEligibility(freshElig);
      if (targetAccountId) {
        await refreshTargetEncStatus();
      }
      setNotice('已完成身份重新认证，可继续执行敏感操作。');
    } catch (cause) {
      showError(cause);
    } finally {
      setReauthBusy(false);
    }
  };

  // Inline Target B key generation & backup confirmation in Step 3
  const handleGenerateTargetKey = async () => {
    if (!targetAccountId || busyAction) return;
    setBusyAction('gen-key');
    setError('');
    try {
      const res = await generateDriveEncryptionKey({ accountId: targetAccountId });
      setEphemeralBackup({
        keyId: res.key.key_id,
        filename: res.backup_filename,
        content: res.backup_content,
        downloaded: false,
      });
      await refreshTargetEncStatus();
      setNotice(`已为目标账号生成待确认密钥 ${res.key.key_id.slice(0, 12)}…，请下载并回填确认 .key 备份。`);
    } catch (cause) {
      showError(cause);
    } finally {
      setBusyAction('');
    }
  };

  const handleDownloadEphemeralKey = () => {
    if (!ephemeralBackup) return;
    triggerKeyFileDownload(ephemeralBackup.filename, ephemeralBackup.content);
    setEphemeralBackup({ ...ephemeralBackup, downloaded: true });
  };

  const handleUploadConfirmBackup = async (e: ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    e.target.value = '';
    if (!file || !targetAccountId) return;
    setBusyAction('confirm-key');
    setError('');
    try {
      const raw = await file.text();
      const parsed = parseLocalKeyFilePreview(raw);
      if (!parsed.valid || !parsed.keyId) {
        throw new Error(parsed.error || '密钥备份文件格式无效');
      }
      await confirmDriveEncryptionBackup(parsed.keyId, raw, {
        accountId: targetAccountId,
      });
      const latestStatus = await getDriveEncryptionStatus({ accountId: targetAccountId });
      const activatedStatus = await updateDriveEncryptionConfig({
        accountId: targetAccountId,
        expected_policy_version: latestStatus.policy_version,
        active_key_id: parsed.keyId,
        confirmed: true,
      });
      setTargetEncStatus(activatedStatus);
      setEphemeralBackup(null);
      const freshElig = await getAccountMigrationEligibility();
      setEligibility(freshElig);
      setNotice(`目标账号主密钥 ${parsed.keyId.slice(0, 12)}… 已完成备份确认并激活，请刷新搬家预演。`);
    } catch (cause) {
      showError(cause);
    } finally {
      setBusyAction('');
    }
  };

  const requestedRebindIds = options.rebind_source_account_delegation ? options.rebind_account_ids : [];
  const effectiveRebindIds = preview?.scope?.topology?.rebind_account_ids;
  const formatAccountIds = (ids?: string[]) => ids?.map(id => {
    const alias = accountsById.get(id)?.alias;
    return alias && alias !== id ? `${alias} (${id})` : id;
  }).join('、') || '无';
  const effectiveOutputs = preview?.options?.include_scope?.outputs_filter;
  const scopeMatches = effectiveOutputs === options.include_scope.outputs_filter
    && sameIds(effectiveRebindIds, requestedRebindIds);

  const handleRunPreview = async () => {
    if (!sourceAccountId || !targetAccountId || busyAction) return;
    setBusyAction('preview');
    setError('');
    setNotice('');
    resetPreviewConfirmations();
    try {
      const reqOptions: DriveMigrationOptionsDraft = {
        ...options,
        transport: colabRelayAllowed ? options.transport : 'local',
        colab_account_id: colabRelayAllowed && options.transport === 'colab_cpu' ? options.colab_account_id : null,
        rebind_account_ids: requestedRebindIds,
        source_disposition: sourceTrashAllowed ? options.source_disposition : 'keep',
      };
      const res = await previewAccountMigration({
        source_account_id: sourceAccountId,
        target_account_id: targetAccountId,
        options: reqOptions,
      });
      setPreview(res);
      if (res.preview_id) {
        setPreviewIdemKey(`create-${res.preview_id}`);
      }
    } catch (cause) {
      showError(cause);
    } finally {
      setBusyAction('');
    }
  };

  const plannedImportKeyIds = useMemo(() => {
    const kp = (preview?.scope?.key_plan || preview?.scope?.keys_to_import) as
      | { import_key_ids?: string[] }
      | string[]
      | undefined;
    if (Array.isArray(kp)) return kp.map(String);
    if (kp && Array.isArray(kp.import_key_ids)) return kp.import_key_ids.map(String);
    return [];
  }, [preview]);

  const needsKeyImportConfirm = plannedImportKeyIds.length > 0;
  const needsColabTrustConfirm = Boolean(preview?.trust_boundary?.requires_explicit_consent);
  const needsRebindConfirm = Boolean(
    requestedRebindIds.length ||
      (options.switch_default_storage && topologyView.defaultPointsToSource),
  );
  const needsTargetWriteChoice = Boolean(
    options.encryption_mode === 'preserve' &&
      sourceAcct?.encryption.enabled &&
      options.target_new_write_encryption === null,
  );

  const canCreateJob = Boolean(
    canEdit &&
      capabilities?.copy_enabled &&
      scopeMatches &&
      preview?.can_proceed &&
      preview?.preview_id &&
      reauthRecent &&
      confirmStartJob &&
      (!needsKeyImportConfirm || confirmKeyImport) &&
      (!needsColabTrustConfirm || confirmColabTrust) &&
      (!needsRebindConfirm || confirmRebindScope) &&
      !needsTargetWriteChoice,
  );

  const handleStartJob = async () => {
    if (!preview?.preview_id || !canCreateJob || busyAction) return;
    setBusyAction('create-job');
    setError('');
    try {
      const created = await createAccountMigrationJob({
        preview_id: preview.preview_id,
        confirmed: true,
        idempotency_key: previewIdemKey || `create-${preview.preview_id}`,
        confirm_key_import: needsKeyImportConfirm ? confirmKeyImport : undefined,
        confirm_colab_trust_boundary: needsColabTrustConfirm ? confirmColabTrust : undefined,
        target_new_write_encryption: options.target_new_write_encryption,
        confirm_target_config_impact: confirmTargetImpact || options.confirm_target_config_impact,
      });
      await loadJobBundle(created.id);
      setStep(4);
      onMutated?.();
    } catch (cause) {
      showError(cause);
    } finally {
      setBusyAction('');
    }
  };

  // Step 4 job controls
  const handleJobControl = async (action: 'pause' | 'resume' | 'retry-failed' | 'cancel') => {
    if (!activeJob || busyAction) return;
    setBusyAction(action);
    setError('');
    try {
      let next: DriveMigrationJob;
      if (action === 'pause') {
        next = await pauseAccountMigrationJob(activeJob.id, { expectedVersion: activeJob.version });
      } else if (action === 'resume') {
        next = await resumeAccountMigrationJob(activeJob.id, {
          expectedVersion: activeJob.version,
          transportPreviewId: transportPreview?.preview_id || undefined,
          confirmColabTrustBoundary: confirmSwitchColabTrust,
        });
        setTransportPreview(null);
        setConfirmSwitchColabTrust(false);
      } else if (action === 'retry-failed') {
        next = await retryFailedAccountMigrationJob(activeJob.id, { expectedVersion: activeJob.version });
      } else {
        next = await cancelAccountMigrationJob(activeJob.id, { expectedVersion: activeJob.version });
      }
      setActiveJob(next);
      await loadJobBundle(next.id, itemsStateFilter);
      onMutated?.();
    } catch (cause) {
      showError(cause);
    } finally {
      setBusyAction('');
    }
  };

  const handlePreviewTransportSwitch = async () => {
    if (!activeJob || busyAction) return;
    setBusyAction('transport-preview');
    setError('');
    setConfirmSwitchColabTrust(false);
    try {
      const res = await previewAccountMigrationTransport(activeJob.id, {
        transport: transportSwitchTarget,
        small_file_local_threshold_mb: options.small_file_local_threshold_mb,
      });
      setTransportPreview(res);
    } catch (cause) {
      showError(cause);
    } finally {
      setBusyAction('');
    }
  };

  const handlePreviewCutover = async () => {
    if (!activeJob || busyAction) return;
    setBusyAction('cutover-preview');
    setCutoverPreview(null);
    setError('');
    setConfirmCutover(false);
    try {
      const res = await previewAccountMigrationCutover(activeJob.id, {
        excluded_groups: [...excludedGroups],
        excluded_file_ids: [...excludedFileIds],
        target_new_write_encryption: options.target_new_write_encryption,
        confirm_target_config_impact: confirmTargetImpact || options.confirm_target_config_impact,
      });
      setCutoverPreview(res);
    } catch (cause) {
      showError(cause);
    } finally {
      setBusyAction('');
    }
  };

  const handleExecuteCutover = async () => {
    if (!activeJob || !cutoverPreview?.preview_id || !confirmCutover || busyAction) return;
    setBusyAction('cutover');
    setError('');
    try {
      const updated = await executeAccountMigrationCutover(activeJob.id, {
        preview_id: cutoverPreview.preview_id,
        confirmed: true,
        expected_version: activeJob.version,
      });
      setCutoverPreview(null);
      setConfirmCutover(false);
      await loadJobBundle(updated.id, itemsStateFilter);
      setStep(5);
      onMutated?.();
    } catch (cause) {
      showError(cause);
    } finally {
      setBusyAction('');
    }
  };

  // Step 5 validation, acceptance & cleanup
  const handleValidateJob = async () => {
    if (!activeJob || busyAction) return;
    setBusyAction('validate');
    setError('');
    try {
      const updated = await validateAccountMigrationJob(activeJob.id, {
        expectedVersion: activeJob.version,
      });
      setActiveJob(updated);
      setNotice(
        updated.validation?.passed
          ? '目标账号自动验收检查已全部通过，请确认完成验收。'
          : '自动验收存在未通过项，请按诊断修复后重试。',
      );
    } catch (cause) {
      showError(cause);
    } finally {
      setBusyAction('');
    }
  };

  const handleAcceptJob = async (abandonCleanup = false) => {
    if (!activeJob || busyAction) return;
    setBusyAction(abandonCleanup ? 'accept-keep' : 'accept');
    setError('');
    try {
      const updated = await acceptAccountMigrationJob(activeJob.id, {
        abandonSourceCleanup: abandonCleanup,
        expectedVersion: activeJob.version,
      });
      setActiveJob(updated);
      onMutated?.();
      setNotice(
        updated.state === 'awaiting_cleanup'
          ? '已确认目标盘验收通过；如需回收本次已迁源盘文件，请单独执行下方回收预演。'
          : '跨账号搬家已完成，源盘文件保持完整保留。',
      );
    } catch (cause) {
      showError(cause);
    } finally {
      setBusyAction('');
    }
  };

  const handleOpenCleanupPreview = async (action: 'target_staged' | 'source_trash') => {
    if (!activeJob || busyAction) return;
    setBusyAction(`cleanup-prev-${action}`);
    setCleanupPreview(null);
    setError('');
    setConfirmCleanupExec(false);
    try {
      const res = await previewAccountMigrationCleanup(activeJob.id, action);
      setCleanupPreview(res);
      const ids = new Set<string>();
      for (const item of res.eligible_items || []) {
        const fid = action === 'source_trash' ? item.old_file_id : item.new_file_id;
        if (fid) ids.add(fid);
      }
      setSelectedCleanupFileIds(ids);
    } catch (cause) {
      showError(cause);
    } finally {
      setBusyAction('');
    }
  };

  const handleExecuteCleanup = async () => {
    if (!activeJob || !cleanupPreview || !confirmCleanupExec || busyAction) return;
    if (cleanupPreview.job_id !== activeJob.id) return;
    resetSourceReport();
    setBusyAction('cleanup-exec');
    setError('');
    try {
      const res = await executeAccountMigrationCleanup(activeJob.id, {
        action: cleanupPreview.action,
        preview_id: cleanupPreview.preview_id,
        confirmed: true,
        selected_file_ids: [...selectedCleanupFileIds],
        expected_version: activeJob.version,
      });
      setCleanupPreview(null);
      setConfirmCleanupExec(false);
      await loadJobBundle(activeJob.id, itemsStateFilter);
      if (res.report && typeof res.report === 'object') {
        setSourceReport(res.report as DriveMigrationSourceCleanupReport);
        setShowSourceReport(true);
      }
      onMutated?.();
      const count = (items: unknown) => Array.isArray(items) ? items.length : 0;
      const skipped = count(res.skipped_files) + count(res.retained_skipped) + count(res.restricted_skipped);
      const disk = cleanupPreview.action === 'source_trash' ? '源盘' : '目标盘';
      setNotice(`${disk}回收结果：移入回收站 ${res.trashed_count} 项，跳过 ${skipped} 项，待对账 ${count(res.uncertain_items)} 项。`);
    } catch (cause) {
      showError(cause);
    } finally {
      setBusyAction('');
    }
  };

  const handleLoadSourceReport = async () => {
    if (!activeJob || busyAction) return;
    resetSourceReport();
    setBusyAction('source-report');
    setError('');
    try {
      const rep = await getAccountMigrationSourceCleanupReport(activeJob.id);
      setSourceReport(rep);
      setShowSourceReport(true);
      const delIds = new Set<string>();
      for (const entry of rep.trashed) {
        if (entry.can_permanently_delete) delIds.add(entry.old_file_id);
      }
      setSelectedPermDeleteIds(delIds);
    } catch (cause) {
      showError(cause);
    } finally {
      setBusyAction('');
    }
  };

  const handleReconcileSourceCleanup = async () => {
    if (!activeJob || busyAction) return;
    resetSourceReport();
    setBusyAction('cleanup-reconcile');
    setError('');
    try {
      const res = await reconcileAccountMigrationSourceCleanup(activeJob.id);
      setSourceReport(res.report);
      setShowSourceReport(true);
      await loadJobBundle(activeJob.id, itemsStateFilter);
      setNotice('已完成源盘待对账条目复查。');
    } catch (cause) {
      showError(cause);
    } finally {
      setBusyAction('');
    }
  };

  const handlePreviewPermanentDelete = async () => {
    if (!activeJob || sourceReport?.job_id !== activeJob.id || selectedPermDeleteIds.size === 0 || busyAction) return;
    setBusyAction('perm-del-preview');
    setError('');
    clearDeletePreview();
    const selectedIds = [...selectedPermDeleteIds];
    try {
      const prev = await previewDriveCleanup({
        account_id: activeJob.source_account_id,
        action: 'trash_delete',
        delete_mode: 'permanent',
        physical_account: true,
        migration_job_id: activeJob.id,
        params: { file_ids: selectedIds },
      });
      if (currentJobId.current !== activeJob.id) return;
      if (prev.migration_job_id !== activeJob.id || prev.account_id !== activeJob.source_account_id
        || prev.item_count !== selectedIds.length) {
        throw new Error('永久删除预演与所选范围不符，请刷新回收报告后重新选择。');
      }
      setPermDeletePreview({ ...prev, selectedIds });
    } catch (cause) {
      showError(cause);
    } finally {
      setBusyAction('');
    }
  };

  const handleExecutePermanentDelete = async () => {
    if (!canEdit || !reauthRecent || !activeJob || !permDeletePreview || !confirmPermDelete || busyAction) return;
    const selectedIds = [...selectedPermDeleteIds];
    if (sourceReport?.job_id !== activeJob.id || permDeletePreview.migration_job_id !== activeJob.id
      || permDeletePreview.account_id !== activeJob.source_account_id || !sameIds(permDeletePreview.selectedIds, selectedIds)) {
      clearDeletePreview();
      setError('永久删除范围已变化，请重新预演。');
      return;
    }
    setBusyAction('perm-del-exec');
    setError('');
    try {
      const jobRes = await executeDriveCleanup(permDeletePreview.preview_id, {
        migration: {
          migration_job_id: activeJob.id,
          account_id: activeJob.source_account_id,
          selected_file_ids: selectedIds,
        },
      });
      resetSourceReport();
      setPermDeleteJobResult(jobRes);
      onMutated?.();
      setNotice(`永久删除作业 ${jobRes.state}：成功 ${jobRes.succeeded_count} 项，跳过 ${jobRes.skipped_count} 项，失败 ${jobRes.failed_count} 项，待对账 ${jobRes.uncertain_count} 项。`);
      setSourceReport(await getAccountMigrationSourceCleanupReport(activeJob.id));
      setShowSourceReport(true);
    } catch (cause) {
      showError(cause);
    } finally {
      setBusyAction('');
    }
  };

  if (!open) return null;

  const isCommitted = Boolean(activeJob?.cutover_committed_at);
  const availActions = new Set(activeJob?.available_actions || []);
  const targetConfirmedKeys = getConfirmedActivatableKeys(targetEncStatus);

  const renderReauthBox = () => {
    if (!canEdit || reauthRecent) return null;
    return (
      <div className={wizStyles.notice} data-tone="warn" role="region" aria-label="近期身份重新认证">
        <KeyRound size={16} aria-hidden style={{ flex: 'none', marginTop: 2 }} />
        <div style={{ flex: 1, display: 'grid', gap: 8 }}>
          <strong>敏感操作需完成近期身份重新认证</strong>
          <span className="muted small">
            启动搬家、导入历史密钥、开启云端中转、执行切流及源端回收/永久删除均要求本人近期交互式验证。
          </span>
          {reauthInfo?.auth_method === 'api_token' ? (
            <span className="small">当前使用静态 API Token，请切换浏览器交互式登录后操作。</span>
          ) : reauthInfo?.password_enabled !== false ? (
            <form
              onSubmit={(e) => void handleReauthSubmit(e)}
              style={{ display: 'flex', flexWrap: 'wrap', gap: 8, alignItems: 'center' }}
            >
              <input
                type="password"
                autoComplete="current-password"
                aria-label="管理员密码重新认证"
                placeholder="输入工作台管理员密码完成重认证"
                value={reauthPassword}
                disabled={reauthBusy}
                onChange={(e) => setReauthPassword(e.target.value)}
                style={{ minWidth: 220, flex: '1 1 220px' }}
              />
              <button type="submit" className="button small" disabled={reauthBusy || !reauthPassword.trim()}>
                {reauthBusy ? '验证中…' : '验证身份'}
              </button>
            </form>
          ) : reauthInfo?.oidc_enabled ? (
            <div>
              <a
                className="button small"
                href={buildOidcLoginUrl('/api/auth/oidc/login', '#/settings/storage?tab=drive', true)}
              >
                前往单点登录重新认证
              </a>
            </div>
          ) : null}
        </div>
      </div>
    );
  };

  return (
    <div className={wizStyles.backdrop} role="presentation">
      <div
        className={wizStyles.dialog}
        role="dialog"
        aria-modal="true"
        aria-label="Google Drive 跨账号数据搬家向导"
      >
        {/* Header */}
        <header className={wizStyles.header}>
          <div className={wizStyles.titleGroup}>
            <h2>
              <ArrowLeftRight size={18} strokeWidth={1.7} aria-hidden />
              Google Drive 跨账号数据搬家
            </h2>
            <p className="muted small" style={{ margin: 0 }}>
              应用侧物理盘重传与单事务引用切流 · 默认保留源盘原件 · 阶段：{capabilities?.stage || '加载中'}
            </p>
          </div>
          <button type="button" className="button ghost small" onClick={onClose} aria-label="关闭搬家向导">
            <X size={16} aria-hidden />
            关闭
          </button>
        </header>

        {/* Five-step Stepper */}
        <nav className={wizStyles.stepper} aria-label="搬家五步流程">
          {STEP_TITLES.map((item) => {
            const canClick =
              item.step <= 3 ? !activeJob || TERMINAL_ACCOUNT_MIGRATION_STATES.has(activeJob.state) : Boolean(activeJob);
            return (
              <button
                key={item.step}
                type="button"
                className={wizStyles.stepBtn}
                data-active={step === item.step}
                data-done={step > item.step}
                disabled={!canClick || Boolean(busyAction) || loadingInit}
                onClick={() => canClick && setStep(item.step)}
              >
                <span className={wizStyles.stepIndex}>{item.step}</span>
                <span style={{ overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
                  {item.label}
                </span>
              </button>
            );
          })}
        </nav>

        {capabilities && !capabilities.preview_enabled && (
          <div className={wizStyles.notice} data-tone="danger" role="alert">
            <ShieldAlert size={16} aria-hidden />
            <span>当前部署已关闭跨账号数据迁移功能（stage=disabled）。</span>
          </div>
        )}

        {error && (
          <div className={wizStyles.notice} data-tone="danger" role="alert">
            <ShieldAlert size={16} aria-hidden style={{ flex: 'none', marginTop: 2 }} />
            <span>{error}</span>
          </div>
        )}

        {notice && (
          <div className={wizStyles.notice} data-tone="ok" role="status">
            <CheckCircle2 size={16} aria-hidden style={{ flex: 'none', marginTop: 2 }} />
            <span>{notice}</span>
          </div>
        )}

        {/* ==================== STEP 1: 选择账号与预设 ==================== */}
        {step === 1 && (
          <section className={wizStyles.section} aria-label="第一步：选择账号与预设">
            {recentJobs.length > 0 && (
              <div className={wizStyles.panel}>
                <div className={wizStyles.panelHead}>
                  <h3>近期搬家作业</h3>
                </div>
                <div style={{ display: 'flex', flexWrap: 'wrap', gap: 8 }}>
                  {recentJobs.slice(0, 3).map((j) => (
                    <button
                      key={j.id}
                      type="button"
                      className="button secondary small"
                      disabled={Boolean(busyAction) || loadingInit}
                      onClick={() => {
                        setBusyAction('open-job');
                        void loadJobBundle(j.id)
                          .then(loaded => { if (loaded) setStep(inferWizardStepForJob(loaded)); })
                          .catch(showError)
                          .finally(() => setBusyAction(''));
                      }}
                    >
                      <code>{j.id.slice(0, 10)}</code> · {accountMigrationStateLabel(j.state)}
                    </button>
                  ))}
                </div>
              </div>
            )}

            <div className={wizStyles.grid2}>
              <button
                type="button"
                className={wizStyles.presetCard}
                data-selected={preset === 'privacy_isolation'}
                onClick={() => handleSelectPreset('privacy_isolation')}
              >
                <strong>
                  <Lock size={14} aria-hidden style={{ verticalAlign: -2, marginRight: 6 }} />
                  隐私隔离预设（推荐）
                </strong>
                <span className="muted small">
                  默认使用目标账号活动密钥全量重加密（<code>reencrypt_all</code>）+ 本机直传（<code>local</code>）+ 保留源件（<code>keep</code>）。
                </span>
              </button>
              <button
                type="button"
                className={wizStyles.presetCard}
                data-selected={preset === 'capacity_switch'}
                onClick={() => handleSelectPreset('capacity_switch')}
              >
                <strong>
                  <HardDrive size={14} aria-hidden style={{ verticalAlign: -2, marginRight: 6 }} />
                  容量切换预设
                </strong>
                <span className="muted small">
                  默认保持原有明密文格式（<code>preserve</code>）+ 本机直传（<code>local</code>）+ 保留源件（<code>keep</code>），快速切换可用空间。
                </span>
              </button>
            </div>

            <div className={wizStyles.grid2}>
              <div className={wizStyles.panel}>
                <div className={wizStyles.panelHead}>
                  <h3>源物理存储账号 A</h3>
                </div>
                <select
                  aria-label="选择源物理存储账号 A"
                  value={sourceAccountId}
                  disabled={loadingInit}
                  onChange={(e) => {
                    const nextSrc = e.target.value;
                    setSourceAccountId(nextSrc);
                    if (nextSrc === targetAccountId) {
                      const alt = (eligibility?.accounts || []).find(
                        (a) => a.can_be_target && a.account_id !== nextSrc,
                      );
                      setTargetAccountId(alt?.account_id || '');
                    }
                  }}
                >
                  <option value="">-- 请选择源盘账号 A --</option>
                  {(eligibility?.accounts || []).map((acc) => (
                    <option key={acc.account_id} value={acc.account_id} disabled={!acc.can_be_source}>
                      {acc.alias} ({acc.account_id}){!acc.can_be_source ? ' [自身 Drive 未就绪]' : ''}
                    </option>
                  ))}
                </select>
                {sourceAcct && (
                  <div className={wizStyles.kvList}>
                    <div className={wizStyles.kvRow}>
                      <span className="muted">自身物理 Drive：</span>
                      <span>{sourceAcct.own_drive_connected ? '已授权可用' : `不可用 (${sourceAcct.own_drive_auth_state})`}</span>
                    </div>
                    <div className={wizStyles.kvRow}>
                      <span className="muted">当前算力写入目的地：</span>
                      <span>
                        {sourceAcct.compute_drive_delegated_to
                          ? `委托至 ${accountsById.get(sourceAcct.compute_drive_delegated_to)?.alias || sourceAcct.compute_drive_delegated_to}`
                          : '自身物理盘'}
                      </span>
                    </div>
                    <div className={wizStyles.kvRow}>
                      <span className="muted">客户端加密状态：</span>
                      <span>{sourceAcct.encryption.enabled ? '已开启加密' : '未开启（明文）'}</span>
                    </div>
                  </div>
                )}
              </div>

              <div className={wizStyles.panel}>
                <div className={wizStyles.panelHead}>
                  <h3>目标物理存储账号 B</h3>
                </div>
                <select
                  aria-label="选择目标物理存储账号 B"
                  value={targetAccountId}
                  disabled={loadingInit}
                  onChange={(e) => setTargetAccountId(e.target.value)}
                >
                  <option value="">-- 请选择目标独立盘 B --</option>
                  {(eligibility?.accounts || [])
                    .filter((acc) => acc.account_id !== sourceAccountId)
                    .map((acc) => (
                      <option key={acc.account_id} value={acc.account_id} disabled={!acc.can_be_target}>
                        {acc.alias} ({acc.account_id})
                        {!acc.is_independent_storage
                          ? ' [已委托其他盘，不可作目标]'
                          : !acc.own_drive_connected
                            ? ' [自身 Drive 未就绪]'
                            : ''}
                      </option>
                    ))}
                </select>
                {targetAcct && (
                  <div className={wizStyles.kvList}>
                    <div className={wizStyles.kvRow}>
                      <span className="muted">自身物理 Drive：</span>
                      <span>
                        {targetAcct.own_drive_connected && targetAcct.is_independent_storage
                          ? '独立存储账号（就绪）'
                          : '不满足独立存储要求'}
                      </span>
                    </div>
                    <div className={wizStyles.kvRow}>
                      <span className="muted">客户端加密状态：</span>
                      <span>
                        {targetAcct.encryption.enabled
                          ? `已开启（密钥 ${targetAcct.encryption.active_key_id?.slice(0, 8) || '未知'}）`
                          : targetAcct.encryption.vault_initialized
                            ? '已初始化密钥环（未开启新写入加密）'
                            : '未初始化密钥环'}
                      </span>
                    </div>
                  </div>
                )}
              </div>
            </div>

            {/* Topology & Third-party account C binding clarity (§7.3 Step 1) */}
            <div className={wizStyles.panel} aria-label="账号拓扑与第三账号绑定说明">
              <div className={wizStyles.panelHead}>
                <h3>算力委托、默认存储与第三账号绑定关系</h3>
              </div>
              <div className={wizStyles.kvList}>
                <div className={wizStyles.kvRow}>
                  <span className="muted">当前默认模型/存储盘：</span>
                  <span>
                    {topologyView.defaultStorageId
                      ? `${accountsById.get(topologyView.defaultStorageId)?.alias || topologyView.defaultStorageId}${
                          topologyView.defaultPointsToSource ? '（当前指向源盘 A，可随切流改到 B）' : '（非源盘 A，保持不变）'
                        }`
                      : '未指定'}
                  </span>
                </div>
                <div className={wizStyles.kvRow}>
                  <span className="muted">当前写入源盘 A 的算力账号：</span>
                  <span>
                    {topologyView.writingToSource.length > 0
                      ? topologyView.writingToSource.map((a) => a.alias).join('、')
                      : '无'}
                  </span>
                </div>
                <div className={wizStyles.kvRow}>
                  <span className="muted">第三账号 C 及不会改变的绑定：</span>
                  <span>
                    {topologyView.thirdPartyUnchanged.length > 0
                      ? topologyView.thirdPartyUnchanged
                          .map((c) => {
                            const dest = c.compute_drive_delegated_to
                              ? `委托 → ${accountsById.get(c.compute_drive_delegated_to)?.alias || c.compute_drive_delegated_to}`
                              : '自身独立盘';
                            return `${c.alias}（${dest} · 保持不变）`;
                          })
                          .join('；')
                      : '无其他第三账号绑定'}
                  </span>
                </div>
              </div>
            </div>
          </section>
        )}

        {/* ==================== STEP 2: 选择内容和策略 ==================== */}
        {step === 2 && (
          <section className={wizStyles.section} aria-label="第二步：选择内容和策略">
            {/* Group 1: Encryption */}
            <div className={wizStyles.panel}>
              <div className={wizStyles.panelHead}>
                <h3>1. 加密方式（encryption_mode）</h3>
              </div>
              <select
                aria-label="选择迁移加密方式"
                value={options.encryption_mode}
                onChange={(e) => {
                  const mode = e.target.value as DriveMigrationEncryptionMode;
                  setOptions((prev) => ({
                    ...prev,
                    encryption_mode: mode,
                    target_new_write_encryption:
                      mode === 'preserve' && sourceAcct?.encryption.enabled
                        ? Boolean(targetAcct?.encryption.enabled)
                        : null,
                  }));
                  resetPreviewConfirmations();
                }}
              >
                <option value="reencrypt_all">全量重加密（reencrypt_all：明密文统一用目标 B 活动密钥重封装）</option>
                <option value="encrypt_plaintext_only">仅加密明文（encrypt_plaintext_only：加密历史明文，透传已有密文）</option>
                <option value="preserve">保持原样（preserve：明文保持明文，密文透传原容器）</option>
              </select>
              <div className={wizStyles.notice} data-tone="warn">
                <AlertTriangle size={15} aria-hidden style={{ flex: 'none', marginTop: 2 }} />
                <span>{PLAINTEXT_ASSETS_EXCEPTION_NOTICE}</span>
              </div>
              {options.encryption_mode === 'preserve' && sourceAcct?.encryption.enabled && (
                <label className={wizStyles.checkRow}>
                  <input
                    type="checkbox"
                    checked={Boolean(options.target_new_write_encryption)}
                    onChange={(e) => {
                      setOptions((prev) => ({ ...prev, target_new_write_encryption: e.target.checked }));
                      resetPreviewConfirmations();
                    }}
                  />
                  <span>
                    切流后在目标账号 B 开启全新写入加密（若不勾选，已迁密文仍保持加密，但后续全新文件将以明文写入）。
                  </span>
                </label>
              )}
            </div>

            {/* Group 2: Include Scope */}
            <div className={wizStyles.panel}>
              <div className={wizStyles.panelHead}>
                <h3>2. 文件与业务引用范围（include_scope）</h3>
              </div>
              <label className={wizStyles.checkRow}>
                <input type="checkbox" checked disabled />
                <span>
                  <strong>原生工作区与配置（必选）</strong>：迁移 <code>user/</code>、<code>warmup/</code>、<code>workflows-archived/</code>、工作流偏好与绑定。
                </span>
              </label>
              <label className={wizStyles.checkRow}>
                <input
                  type="checkbox"
                  checked={options.include_scope.native_plugins}
                  disabled={!capabilities?.extended_assets_enabled}
                  onChange={(e) => {
                    setOptions((prev) => ({
                      ...prev,
                      include_scope: { ...prev.include_scope, native_plugins: e.target.checked },
                    }));
                    resetPreviewConfirmations();
                  }}
                />
                <span>
                  <strong>插件清单与历史归档</strong>：校验并搬运 <code>plugins/</code> 有效清单、停用状态及引用归档（工作区存在私有节点依赖时必须完整可用）。
                </span>
              </label>
              <div className={wizStyles.kvRow}>
                <label htmlFor="mig-outputs-filter" className="small">
                  <strong>原生作品范围（output/）：</strong>
                </label>
                <select
                  id="mig-outputs-filter"
                  aria-label="选择原生作品搬运范围"
                  value={options.include_scope.outputs_filter}
                  onChange={(e) => {
                    setOptions((prev) => ({
                      ...prev,
                      include_scope: {
                        ...prev.include_scope,
                        outputs_filter: e.target.value as DriveMigrationOutputsFilter,
                      },
                    }));
                    resetPreviewConfirmations();
                  }}
                >
                  <option value="all">全部作品与附属（all）</option>
                  <option value="favorites">仅收藏作品及附属（favorites）</option>
                  <option value="none">不搬运作品，保留在源盘可定位（none）</option>
                </select>
              </div>
              <label className={wizStyles.checkRow}>
                <input
                  type="checkbox"
                  checked={options.include_scope.native_input}
                  onChange={(e) => {
                    setOptions((prev) => ({
                      ...prev,
                      include_scope: { ...prev.include_scope, native_input: e.target.checked },
                    }));
                    resetPreviewConfirmations();
                  }}
                />
                <span>
                  <strong>历史输入素材（input/）</strong>：默认关闭；勾选后迁移可扫描输入并核验目标输入策略（<code>ephemeral</code> 策略下禁止扫描的范围将单列为未扫描）。
                </span>
              </label>
              <label className={wizStyles.checkRow}>
                <input
                  type="checkbox"
                  checked={options.include_scope.models_unlinked}
                  disabled={!capabilities?.extended_assets_enabled}
                  onChange={(e) => {
                    setOptions((prev) => ({
                      ...prev,
                      include_scope: { ...prev.include_scope, models_unlinked: e.target.checked },
                    }));
                    resetPreviewConfirmations();
                  }}
                />
                <span>
                  <strong>无外链私有权重与自训 LoRA</strong>：物理复制或按 SHA-256 复用目标盘已有同名同内容权重。
                </span>
              </label>
              <div className={wizStyles.kvRow}>
                <label htmlFor="mig-models-source-policy" className="small">
                  <strong>有外链模型策略：</strong>
                </label>
                <select
                  id="mig-models-source-policy"
                  aria-label="选择有外链模型迁移策略"
                  value={options.include_scope.models_with_source_policy}
                  disabled={!capabilities?.extended_assets_enabled}
                  onChange={(e) => {
                    setOptions((prev) => ({
                      ...prev,
                      include_scope: {
                        ...prev.include_scope,
                        models_with_source_policy: e.target.value as DriveMigrationModelsWithSourcePolicy,
                      },
                    }));
                    resetPreviewConfirmations();
                  }}
                >
                  <option value="convert_to_remote_only">转为仅云端索引（convert_to_remote_only · 默认）</option>
                  <option value="copy_files">物理复制权重文件（copy_files）</option>
                  <option value="skip">保留在源盘 A（skip）</option>
                </select>
              </div>
              <p className="muted small" style={{ margin: 0 }}>{EXTERNAL_MODEL_SOURCE_RISK_NOTICE}</p>

              <label className={wizStyles.checkRow}>
                <input
                  type="checkbox"
                  checked={options.include_scope.datasets}
                  disabled={!capabilities?.extended_assets_enabled}
                  onChange={(e) => {
                    const checked = e.target.checked;
                    setOptions((prev) => ({
                      ...prev,
                      include_scope: {
                        ...prev.include_scope,
                        datasets: checked,
                        dataset_ids: checked ? sourceDatasets.map((d) => d.id) : [],
                      },
                    }));
                    resetPreviewConfirmations();
                  }}
                />
                <span>
                  <strong>训练数据集（整组搬运）</strong>：默认关闭；勾选后按数据集整组迁移全部图片与标注引用，禁止单图部分更新。
                </span>
              </label>
              {options.include_scope.datasets && (
                <div style={{ paddingLeft: 22, display: 'grid', gap: 6 }}>
                  {sourceDatasets.length === 0 ? (
                    <span className="muted small">源账号名下暂无可迁移的训练数据集。</span>
                  ) : (
                    sourceDatasets.map((ds) => {
                      const checked = options.include_scope.dataset_ids.includes(ds.id);
                      return (
                        <label key={ds.id} className={wizStyles.checkRow}>
                          <input
                            type="checkbox"
                            checked={checked}
                            onChange={(e) => {
                              const nextIds = e.target.checked
                                ? [...options.include_scope.dataset_ids, ds.id]
                                : options.include_scope.dataset_ids.filter((id) => id !== ds.id);
                              setOptions((prev) => ({
                                ...prev,
                                include_scope: { ...prev.include_scope, dataset_ids: nextIds },
                              }));
                              resetPreviewConfirmations();
                            }}
                          />
                          <span>
                            {ds.name}（<code>{ds.id}</code> · {ds.item_count} 张素材）
                          </span>
                        </label>
                      );
                    })
                  )}
                </div>
              )}
            </div>

            {/* Group 3: Transport (§2, §3.3 — colab_cpu shown ONLY when gate + runtime pass!) */}
            <div className={wizStyles.panel}>
              <div className={wizStyles.panelHead}>
                <h3>3. 传输通道与流量控制（transport）</h3>
              </div>
              <div className={wizStyles.kvRow}>
                <label htmlFor="mig-transport-select" className="small">
                  <strong>传输路径：</strong>
                </label>
                <select
                  id="mig-transport-select"
                  aria-label="选择传输通道"
                  value={colabRelayAllowed ? options.transport : 'local'}
                  onChange={(e) => {
                    const nextT = e.target.value as DriveMigrationTransport;
                    setOptions((prev) => ({ ...prev, transport: nextT }));
                    resetPreviewConfirmations();
                  }}
                >
                  <option value="local">本机直传（local · 默认：A → VPS → B）</option>
                  {colabRelayAllowed && (
                    <option value="colab_cpu">Colab 独占 CPU 云端中转（colab_cpu · 受控保密管道）</option>
                  )}
                </select>
              </div>
              <p className="muted small" style={{ margin: 0 }}>
                本机直传同时仅处理单个大文件（适配 1 GiB 内存预算），预演将分别展示 VPS/云端暂存峰值、下载、上传及独立回读校验流量。
              </p>
              {colabRelayAllowed && options.transport === 'colab_cpu' && (
                <div className={wizStyles.grid2}>
                  <div>
                    <label htmlFor="mig-colab-acct" className="small">Colab CPU 执行账号（自动排除源盘 A）：</label>
                    <select
                      id="mig-colab-acct"
                      aria-label="选择 Colab CPU 中转账号"
                      value={options.colab_account_id || ''}
                      onChange={(e) => {
                        setOptions((prev) => ({ ...prev, colab_account_id: e.target.value || null }));
                        resetPreviewConfirmations();
                      }}
                    >
                      <option value="">自动选择（优先合格目标 B，排除 A）</option>
                      {(eligibility?.colab_cpu.accounts || [])
                        .filter((a) => a.qualified && a.account_id !== sourceAccountId)
                        .map((a) => (
                          <option key={a.account_id} value={a.account_id}>
                            {a.alias} ({a.account_id})
                          </option>
                        ))}
                    </select>
                  </div>
                  <div>
                    <label htmlFor="mig-small-threshold" className="small">小文件走本机阈值（MiB，0 关闭分流）：</label>
                    <input
                      id="mig-small-threshold"
                      type="number"
                      min={0}
                      max={512}
                      value={options.small_file_local_threshold_mb}
                      onChange={(e) => {
                        const val = Math.max(0, Number.parseInt(e.target.value || '0', 10) || 0);
                        setOptions((prev) => ({ ...prev, small_file_local_threshold_mb: val }));
                        resetPreviewConfirmations();
                      }}
                    />
                  </div>
                </div>
              )}
            </div>

            {/* Group 4: Source Disposition & Compute Delegation */}
            <div className={wizStyles.panel}>
              <div className={wizStyles.panelHead}>
                <h3>4. 源端处置与算力委托改绑</h3>
              </div>
              <div className={wizStyles.kvRow}>
                <label htmlFor="mig-source-disp" className="small">
                  <strong>源端文件处置（source_disposition）：</strong>
                </label>
                <select
                  id="mig-source-disp"
                  aria-label="选择源端文件处置策略"
                  value={sourceTrashAllowed ? options.source_disposition : 'keep'}
                  onChange={(e) => {
                    setOptions((prev) => ({
                      ...prev,
                      source_disposition: e.target.value as DriveMigrationSourceDisposition,
                    }));
                    resetPreviewConfirmations();
                  }}
                >
                  <option value="keep">保留源盘全部原件（keep · 默认推荐）</option>
                  {sourceTrashAllowed && (
                    <option value="trash_after_verify">验收通过后进入独立源盘回收确认（trash_after_verify）</option>
                  )}
                </select>
              </div>
              <label className={wizStyles.checkRow}>
                <input
                  type="checkbox"
                  checked={options.rebind_source_account_delegation}
                  onChange={(e) => {
                    setOptions((prev) => ({
                      ...prev,
                      rebind_source_account_delegation: e.target.checked,
                    }));
                    resetPreviewConfirmations();
                  }}
                />
                <span>
                  切流时将原指向源盘 A 的算力账号（含 A 自身算力委托）改绑到目标盘 B（原指向第三账号 C 的设置始终保持不变）。
                </span>
              </label>
              {options.rebind_source_account_delegation && topologyView.writingToSource.length > 0 && (
                <div style={{ paddingLeft: 22, display: 'grid', gap: 6 }}>
                  {topologyView.writingToSource.map((acc) => {
                    const selectedList = options.rebind_account_ids;
                    const isChecked = selectedList.includes(acc.account_id);
                    return (
                      <label key={acc.account_id} className={wizStyles.checkRow}>
                        <input
                          type="checkbox"
                          checked={isChecked}
                          onChange={(e) => {
                            const nextIds = e.target.checked
                              ? [...selectedList, acc.account_id]
                              : selectedList.filter((id) => id !== acc.account_id);
                            setOptions((prev) => ({ ...prev, rebind_account_ids: nextIds }));
                            resetPreviewConfirmations();
                          }}
                        />
                        <span>改绑算力账号：{acc.alias} ({acc.account_id}) → {targetAcct?.alias || targetAccountId}</span>
                      </label>
                    );
                  })}
                </div>
              )}
              {topologyView.defaultPointsToSource && (
                <label className={wizStyles.checkRow}>
                  <input
                    type="checkbox"
                    checked={options.switch_default_storage}
                    onChange={(e) => {
                      setOptions((prev) => ({ ...prev, switch_default_storage: e.target.checked }));
                      resetPreviewConfirmations();
                    }}
                  />
                  <span>将默认模型库存储账号从源盘 A 切换为目标盘 B</span>
                </label>
              )}
            </div>
          </section>
        )}

        {/* ==================== STEP 3: 备份密钥与预演 ==================== */}
        {step === 3 && (
          <section className={wizStyles.section} aria-label="第三步：备份密钥与预演">
            {renderReauthBox()}

            {/* Reuse Target B Key Generation & Backup Confirmation Flow */}
            {options.encryption_mode !== 'preserve' && (
              <div className={wizStyles.panel} aria-label="目标账号密钥备份检查">
                <div className={wizStyles.panelHead}>
                  <h3>
                    <KeyRound size={15} aria-hidden />
                    目标账号 B 加密主密钥备份状态
                  </h3>
                  <button
                    type="button"
                    className="button secondary small"
                    disabled={Boolean(busyAction)}
                    onClick={() => void refreshTargetEncStatus()}
                  >
                    <RefreshCw size={13} aria-hidden />
                    刷新密钥状态
                  </button>
                </div>
                {targetConfirmedKeys.length > 0 ? (
                  <p className="small" style={{ margin: 0 }}>
                    <ShieldCheck size={15} aria-hidden style={{ verticalAlign: -3, marginRight: 6 }} />
                    目标账号已具备确认备份的可用主密钥（活动指纹：<code>{targetEncStatus?.active_key_id || targetConfirmedKeys[0].key_id}</code>）。
                  </p>
                ) : (
                  <div style={{ display: 'grid', gap: 10 }}>
                    <p className="muted small" style={{ margin: 0 }}>
                      当前加密模式要求目标账号 B 具备已下载并回填确认的 <code>.key</code> 主密钥备份。预演本身只读不改密钥环，请先在此完成目标盘密钥准备：
                    </p>
                    <div className={wizStyles.actionGroup}>
                      <button
                        type="button"
                        className="button secondary small"
                        disabled={!canEdit || !reauthRecent || Boolean(busyAction)}
                        onClick={() => void handleGenerateTargetKey()}
                      >
                        1. 生成目标盘新主密钥
                      </button>
                      {ephemeralBackup && (
                        <button
                          type="button"
                          className="button secondary small"
                          onClick={handleDownloadEphemeralKey}
                        >
                          <Download size={13} aria-hidden />
                          2. 下载 {ephemeralBackup.filename}
                        </button>
                      )}
                      <button
                        type="button"
                        className="button secondary small"
                        disabled={!canEdit || !reauthRecent || Boolean(busyAction)}
                        onClick={() => backupFileRef.current?.click()}
                      >
                        <Upload size={13} aria-hidden />
                        3. 上传 .key 回填确认并激活
                      </button>
                      <input
                        ref={backupFileRef}
                        type="file"
                        accept=".key,application/json"
                        style={{ display: 'none' }}
                        onChange={(e) => void handleUploadConfirmBackup(e)}
                      />
                    </div>
                  </div>
                )}
              </div>
            )}

            <div className={wizStyles.panel}>
              <div className={wizStyles.panelHead}>
                <h3>只读预演与依赖门禁检查</h3>
                <button
                  type="button"
                  className="button small"
                  disabled={!sourceAccountId || !targetAccountId || Boolean(busyAction)}
                  onClick={() => void handleRunPreview()}
                >
                  <RefreshCw size={13} className={busyAction === 'preview' ? 'spin' : undefined} aria-hidden />
                  {busyAction === 'preview' ? '正在扫描两端网盘…' : preview ? '刷新预演快照' : '开始只读预演'}
                </button>
              </div>

              {!preview ? (
                <p className="muted small" style={{ margin: 0 }}>
                  点击「开始只读预演」冻结物理对象、引用映射、配额余量与暂存流量估算（预演全程不在目标盘创建目录或写入任何数据）。
                </p>
              ) : (
                <div style={{ display: 'grid', gap: 12 }}>
                  <div className={wizStyles.statGrid}>
                    <div className={wizStyles.statBox}>
                      <span className="muted small">纳入对象数</span>
                      <strong>{preview.estimates.total_files} 项</strong>
                    </div>
                    <div className={wizStyles.statBox}>
                      <span className="muted small">源数据总量</span>
                      <strong>{formatStorageBytes(preview.estimates.total_source_bytes)}</strong>
                    </div>
                    <div className={wizStyles.statBox}>
                      <span className="muted small">目标需占配额（含余量）</span>
                      <strong>{formatStorageBytes(preview.estimates.required_target_bytes_with_headroom)}</strong>
                    </div>
                    <div className={wizStyles.statBox}>
                      <span className="muted small">目标明文落盘量</span>
                      <strong>{formatStorageBytes(preview.estimates.plaintext_landing_bytes)}</strong>
                    </div>
                    <div className={wizStyles.statBox}>
                      <span className="muted small">VPS 暂存峰值</span>
                      <strong>{formatStorageBytes(preview.estimates.vps_staging_peak_bytes)}</strong>
                    </div>
                    <div className={wizStyles.statBox}>
                      <span className="muted small">双向 + 校验回读流量</span>
                      <strong>
                        {formatStorageBytes(
                          preview.estimates.estimated_download_bytes +
                            preview.estimates.estimated_upload_bytes +
                            preview.estimates.estimated_readback_bytes,
                        )}
                      </strong>
                    </div>
                  </div>

                  {preview.can_proceed && (
                    <div className={wizStyles.kvList}>
                      <span>作品范围：{effectiveOutputs === 'all' ? '全部' : effectiveOutputs === 'favorites' ? '仅收藏' : effectiveOutputs === 'none' ? '不搬运' : '未知'}</span>
                      <span>改绑算力账号：{formatAccountIds(effectiveRebindIds)}</span>
                      {Object.entries(preview.estimates.bucket_counts || {}).map(([bucket, count]) => (
                        <span key={bucket}>{accountMigrationBucketLabel(bucket)} · {count} 项</span>
                      ))}
                      {!scopeMatches && <strong role="alert">预演范围与当前选择不一致，无法启动，请重新预演。</strong>}
                    </div>
                  )}

                  {/* Blockers */}
                  {preview.blockers.length > 0 && (
                    <div className={wizStyles.notice} data-tone="danger" role="alert">
                      <ShieldAlert size={16} aria-hidden style={{ flex: 'none', marginTop: 2 }} />
                      <div style={{ display: 'grid', gap: 4 }}>
                        <strong>存在 {preview.blockers.length} 项硬门禁阻断（修复后请重新预演）：</strong>
                        {preview.blockers.map((b, idx) => (
                          <span key={`${b.code}-${idx}`} className="small">
                            • [{b.code}] {b.message}
                          </span>
                        ))}
                      </div>
                    </div>
                  )}

                  {/* Warnings */}
                  {preview.warnings.length > 0 && (
                    <div className={wizStyles.notice} data-tone="warn">
                      <AlertTriangle size={16} aria-hidden style={{ flex: 'none', marginTop: 2 }} />
                      <div style={{ display: 'grid', gap: 4 }}>
                        <strong>保留、未扫描与风险提示（{preview.warnings.length} 项）：</strong>
                        {preview.warnings.map((w, idx) => (
                          <span key={`${w.code}-${idx}`} className="small">
                            • [{w.code}] {w.message}
                          </span>
                        ))}
                      </div>
                    </div>
                  )}

                  {/* Separate Explicit Confirmations (§7.3 Step 3) */}
                  {preview.can_proceed && preview.preview_id && (
                    <div style={{ display: 'grid', gap: 8, borderTop: '1px solid var(--line)', paddingTop: 10 }}>
                      <strong>启动前分项确认（快照摘要：<code>{preview.snapshot_digest?.slice(0, 16)}…</code>）</strong>

                      {needsKeyImportConfirm && (
                        <label className={wizStyles.checkRow}>
                          <input
                            type="checkbox"
                            checked={confirmKeyImport}
                            onChange={(e) => setConfirmKeyImport(e.target.checked)}
                          />
                          <span>
                            同意按清单将源账号必要的历史只读解密密钥（{plannedImportKeyIds.map((k) => k.slice(0, 8)).join(', ')}）以 <code>decrypt_only</code> 状态导入目标账号；知悉作业取消或回滚后已导入只读密钥将保留在目标密钥环中。
                          </span>
                        </label>
                      )}

                      {needsColabTrustConfirm && preview.trust_boundary && (
                        <label className={wizStyles.checkRow}>
                          <input
                            type="checkbox"
                            checked={confirmColabTrust}
                            onChange={(e) => setConfirmColabTrust(e.target.checked)}
                          />
                          <span>
                            确认接受云端独占 CPU 中转信任边界：{preview.trust_boundary.source_token_notice}{' '}
                            {preview.trust_boundary.master_key_notice}{' '}
                            {preview.trust_boundary.plaintext_and_key_exposure_notice}
                          </span>
                        </label>
                      )}

                      {needsRebindConfirm && (
                        <label className={wizStyles.checkRow}>
                          <input
                            type="checkbox"
                            checked={confirmRebindScope}
                            onChange={(e) => setConfirmRebindScope(e.target.checked)}
                          />
                          <span>
                            确认切流事务提交时切换已勾选算力账号的写入委托
                            {options.switch_default_storage && topologyView.defaultPointsToSource
                              ? '及默认模型存储账号'
                              : ''}
                            （第三账号 C 的既有绑定保持不变）。
                          </span>
                        </label>
                      )}

                      <label className={wizStyles.checkRow}>
                        <input
                          type="checkbox"
                          checked={confirmStartJob}
                          onChange={(e) => setConfirmStartJob(e.target.checked)}
                        />
                        <span>
                          我已核对本次搬家范围、目标配额与保留边界，确认创建跨账号搬家作业（切流前不会修改源盘 A）。
                        </span>
                      </label>
                    </div>
                  )}
                </div>
              )}
            </div>
          </section>
        )}

        {/* ==================== STEP 4: 搬运与切流 ==================== */}
        {step === 4 && activeJob && (
          <section className={wizStyles.section} aria-label="第四步：搬运与切流">
            {renderReauthBox()}

            <div className={wizStyles.panel}>
              <div className={wizStyles.panelHead}>
                <h3>
                  作业 <code>{activeJob.id.slice(0, 12)}</code> · {accountMigrationStateLabel(activeJob.state)}
                </h3>
                <button
                  type="button"
                  className="button secondary small"
                  disabled={Boolean(busyAction)}
                  onClick={() => void loadPage(itemsStateFilter, itemOffset)}
                >
                  <RefreshCw size={13} aria-hidden />
                  刷新进度
                </button>
              </div>

              <div className={wizStyles.progressTrack} aria-label="搬运进度条">
                <div
                  className={wizStyles.progressFill}
                  style={{ width: `${accountMigrationProgressPercent(activeJob.progress)}%` }}
                />
              </div>

              <div className={wizStyles.kvRow}>
                <span className="small">
                  完成 {Number(activeJob.progress.completed_items || 0)} / {Number(activeJob.progress.total_items || 0)} 项 · 失败{' '}
                  {Number(activeJob.progress.failed_items || 0)} 项 · 冲突 {Number(activeJob.progress.conflict_items || 0)} 项
                </span>
                <span className="muted small">
                  {formatStorageBytes(Number(activeJob.progress.source_bytes_completed || 0))} /{' '}
                  {formatStorageBytes(Number(activeJob.progress.source_bytes_total || 0))}
                </span>
              </div>

              {Boolean(activeJob.progress.pause_message) && (
                <div className={wizStyles.notice} data-tone="warn">
                  <AlertTriangle size={15} aria-hidden />
                  <span>{String(activeJob.progress.pause_message)}</span>
                </div>
              )}

              {/* Server-driven controls; HIDE cancel once cutover_committed_at is set (§7.3 Step 4)! */}
              <div className={wizStyles.actionGroup}>
                {availActions.has('pause') && (
                  <button
                    type="button"
                    className="button secondary small"
                    disabled={!canEdit || Boolean(busyAction)}
                    onClick={() => void handleJobControl('pause')}
                  >
                    <Pause size={13} aria-hidden />
                    安全暂停
                  </button>
                )}
                {availActions.has('resume') && (
                  <button
                    type="button"
                    className="button small"
                    disabled={!canEdit || Boolean(busyAction)}
                    onClick={() => void handleJobControl('resume')}
                  >
                    <Play size={13} aria-hidden />
                    继续传输
                  </button>
                )}
                {availActions.has('retry-failed') && (
                  <button
                    type="button"
                    className="button secondary small"
                    disabled={!canEdit || Boolean(busyAction)}
                    onClick={() => void handleJobControl('retry-failed')}
                  >
                    <RotateCcw size={13} aria-hidden />
                    重试失败项
                  </button>
                )}
                {!isCommitted && availActions.has('cancel') && (
                  <button
                    type="button"
                    className="button danger small"
                    disabled={!canEdit || Boolean(busyAction)}
                    onClick={() => void handleJobControl('cancel')}
                  >
                    取消搬家作业
                  </button>
                )}
                {isCommitted && (
                  <button type="button" className="button small" onClick={() => setStep(5)}>
                    前往验收与收尾 →
                  </button>
                )}
              </div>
            </div>

            {/* Channel switch panel when paused/queued and supported */}
            {!isCommitted && availActions.has('transport-preview') && (
              <div className={wizStyles.panel} aria-label="传输通道切换">
                <div className={wizStyles.panelHead}>
                  <h4>切换剩余清单传输通道</h4>
                </div>
                <div className={wizStyles.actionGroup}>
                  <select
                    aria-label="选择变更后的传输通道"
                    value={transportSwitchTarget}
                    onChange={(e) => {
                      setTransportSwitchTarget(e.target.value as DriveMigrationTransport);
                      setTransportPreview(null);
                    }}
                  >
                    <option value="local">切换至本机直传（local）</option>
                    {colabRelayAllowed && <option value="colab_cpu">切换至 Colab 独占 CPU 中转（colab_cpu）</option>}
                  </select>
                  <button
                    type="button"
                    className="button secondary small"
                    disabled={Boolean(busyAction)}
                    onClick={() => void handlePreviewTransportSwitch()}
                  >
                    预演通道变更
                  </button>
                </div>
                {transportPreview && (
                  <div style={{ display: 'grid', gap: 8 }}>
                    {transportPreview.blockers.length > 0 ? (
                      <div className={wizStyles.notice} data-tone="danger">
                        <span>{transportPreview.blockers.map((b) => b.message).join('；')}</span>
                      </div>
                    ) : (
                      <>
                        {transportPreview.trust_boundary && (
                          <label className={wizStyles.checkRow}>
                            <input
                              type="checkbox"
                              checked={confirmSwitchColabTrust}
                              onChange={(e) => setConfirmSwitchColabTrust(e.target.checked)}
                            />
                            <span>确认接受云端 CPU 中转信任边界：{transportPreview.trust_boundary.source_token_notice}</span>
                          </label>
                        )}
                        <button
                          type="button"
                          className="button small"
                          disabled={
                            Boolean(busyAction) ||
                            (Boolean(transportPreview.trust_boundary) && (!confirmSwitchColabTrust || !reauthRecent))
                          }
                          onClick={() => void handleJobControl('resume')}
                        >
                          应用新通道并恢复传输
                        </button>
                      </>
                    )}
                  </div>
                )}
              </div>
            )}

            {/* Awaiting Cutover Panel (§4.3, §7.3 Step 4) */}
            {!isCommitted && activeJob.state === 'awaiting_cutover' && availActions.has('cutover-preview') && (
              <div className={wizStyles.panel} aria-label="等待确认切流面板">
                <div className={wizStyles.panelHead}>
                  <h3>复制校验已完成 · 等待确认整批切流</h3>
                  <button
                    type="button"
                    className="button secondary small"
                    disabled={Boolean(busyAction)}
                    onClick={() => void handlePreviewCutover()}
                  >
                    {cutoverPreview ? '重新生成切流预演' : '生成切流预演'}
                  </button>
                </div>
                <p className="muted small" style={{ margin: 0 }}>
                  如需在切流前排除可选组或可选失败项（留在源盘 A），请在下方清单勾选排除后重新生成切流预演。
                </p>

                {cutoverPreview && (
                  <div style={{ display: 'grid', gap: 10 }}>
                    {cutoverPreview.blockers.length > 0 ? (
                      <div className={wizStyles.notice} data-tone="danger">
                        <span>{cutoverPreview.blockers.map((b) => b.message).join('；')}</span>
                      </div>
                    ) : (
                      <>
                        <div className={wizStyles.kvList}>
                          <div className={wizStyles.kvRow}>
                            <span className="muted">最终发布清单摘要：</span>
                            <code>{cutoverPreview.manifest_digest?.slice(0, 20)}…</code>
                          </div>
                          <div className={wizStyles.kvRow}>
                            <span className="muted">相对初始清单排除项数：</span>
                            <span>{cutoverPreview.diff.skipped_file_count} 项</span>
                          </div>
                          <div className={wizStyles.kvRow}>
                            <span className="muted">最终改绑算力账号：</span>
                            <span>{formatAccountIds(cutoverPreview.diff.rebind_account_ids)}</span>
                          </div>
                          <div className={wizStyles.kvRow}>
                            <span className="muted">切换默认模型库存储：</span>
                            <span>{cutoverPreview.diff.will_switch_default_storage ? '是' : '否'}</span>
                          </div>
                        </div>
                        <label className={wizStyles.checkRow}>
                          <input
                            type="checkbox"
                            checked={confirmCutover}
                            onChange={(e) => setConfirmCutover(e.target.checked)}
                          />
                          <span>
                            确认发布目标文件并在单笔数据库事务内提交业务引用与已选委托切换（提交后不可取消，源盘原件仍完整保留）。
                          </span>
                        </label>
                        <div>
                          <button
                            type="button"
                            className="button small"
                            disabled={!canEdit || !reauthRecent || !confirmCutover || Boolean(busyAction)}
                            onClick={() => void handleExecuteCutover()}
                          >
                            {busyAction === 'cutover' ? '正在发布并提交切流…' : '确认执行整批切流'}
                          </button>
                        </div>
                      </>
                    )}
                  </div>
                )}
              </div>
            )}

            {/* Target staged cleanup for uncommitted cancelled / copy_verified / failed jobs */}
            {!isCommitted && availActions.has('cleanup-preview') && (
              <div className={wizStyles.panel} aria-label="目标盘暂存副本清理">
                <div className={wizStyles.panelHead}>
                  <h4>目标盘隔离暂存副本处置（不影响源盘 A）</h4>
                  <button
                    type="button"
                    className="button secondary small"
                    disabled={Boolean(busyAction)}
                    onClick={() => void handleOpenCleanupPreview('target_staged')}
                  >
                    预演清理目标盘暂存副本
                  </button>
                </div>
                {cleanupPreview && cleanupPreview.action === 'target_staged' && (
                  <div style={{ display: 'grid', gap: 8 }}>
                    <span className="small">
                      可安全移入目标盘回收站的本作业新建副本：{cleanupPreview.eligible_count} 项（
                      {formatStorageBytes(cleanupPreview.eligible_bytes)}）；复用项与已改动项共保留{' '}
                      {cleanupPreview.retained_items.length} 项。
                    </span>
                    <label className={wizStyles.checkRow}>
                      <input
                        type="checkbox"
                        checked={confirmCleanupExec}
                        onChange={(e) => setConfirmCleanupExec(e.target.checked)}
                      />
                      <span>确认将上述本作业创建的目标暂存副本移入目标盘回收站（源盘 A 完全不触碰）。</span>
                    </label>
                    <button
                      type="button"
                      className="button danger small"
                      disabled={!reauthRecent || !confirmCleanupExec || Boolean(busyAction)}
                      onClick={() => void handleExecuteCleanup()}
                    >
                      确认移入目标盘回收站
                    </button>
                  </div>
                )}
              </div>
            )}

            {/* Manifest Item List */}
            <div className={wizStyles.panel}>
              <div className={wizStyles.panelHead}>
                <h4>文件清单明细（共 {itemTotal} 项）</h4>
                <div className={wizStyles.actionGroup}>
                  <button type="button" className="button secondary small"
                    disabled={!itemOffset || Boolean(busyAction)}
                    onClick={() => void loadPage(itemsStateFilter, Math.max(0, itemOffset - ITEM_PAGE_SIZE))}>上一页</button>
                  <span className="muted small">第 {1 + Math.floor(itemOffset / ITEM_PAGE_SIZE)} 页</span>
                  <button type="button" className="button secondary small"
                    disabled={itemOffset + ITEM_PAGE_SIZE >= itemTotal || Boolean(busyAction)}
                    onClick={() => void loadPage(itemsStateFilter, itemOffset + ITEM_PAGE_SIZE)}>下一页</button>
                </div>
                <select
                  aria-label="筛选文件状态"
                  value={itemsStateFilter}
                  disabled={Boolean(busyAction)}
                  onChange={(e) => void loadPage(e.target.value, 0)}
                >
                  <option value="">全部状态</option>
                  <option value="done">已完成 (done)</option>
                  <option value="pending">待处理 (pending)</option>
                  <option value="failed">失败 (failed)</option>
                  <option value="conflict">漂移/冲突 (conflict)</option>
                </select>
              </div>
              <div className={wizStyles.itemList}>
                {jobItems.map((it) => {
                  const canExcludeOptional =
                    !isCommitted &&
                    activeJob.state === 'awaiting_cutover' &&
                    it.bucket !== 'native_workspace' &&
                    it.bucket !== 'native_plugins';
                  return (
                    <div key={it.id} className={wizStyles.itemRow}>
                      <div style={{ minWidth: 0, flex: 1 }}>
                        <div>
                          <strong>{accountMigrationBucketLabel(it.bucket)}</strong> ·{' '}
                          <code>{it.source_relpath || it.target_path || it.old_file_id}</code>
                        </div>
                        <div className="muted small">
                          检查点：{it.checkpoint} · 状态：{it.state} · 通道：{it.effective_transport || 'local'}
                          {it.error_code ? ` · 错误：${it.error_code}` : ''}
                        </div>
                      </div>
                      {canExcludeOptional && (
                        <label className="small" style={{ display: 'inline-flex', alignItems: 'center', gap: 4 }}>
                          <input
                            type="checkbox"
                            disabled={Boolean(busyAction)}
                            checked={excludedFileIds.has(it.old_file_id)}
                            onChange={(e) => {
                              setExcludedFileIds((prev) => {
                                const next = new Set(prev);
                                if (e.target.checked) next.add(it.old_file_id);
                                else next.delete(it.old_file_id);
                                return next;
                              });
                              setCutoverPreview(null);
                            }}
                          />
                          排除切流
                        </label>
                      )}
                    </div>
                  );
                })}
              </div>
            </div>
          </section>
        )}

        {/* ==================== STEP 5: 验收与收尾 ==================== */}
        {step === 5 && activeJob && (
          <section className={wizStyles.section} aria-label="第五步：验收与收尾">
            {renderReauthBox()}

            {/* Quick Verification Entry Shortcuts (§7.3 Step 5) */}
            <div className={wizStyles.panel} aria-label="目标账号业务验收快捷入口">
              <div className={wizStyles.panelHead}>
                <h3>目标账号 B 验收入口（作业状态：{accountMigrationStateLabel(activeJob.state)}）</h3>
              </div>
              <div className={wizStyles.actionGroup}>
                {onOpenGallery && (
                  <button type="button" className="button secondary small" onClick={onOpenGallery}>
                    <ImageIcon size={14} aria-hidden />
                    验证作品画廊与历史链接
                    <ExternalLink size={12} aria-hidden />
                  </button>
                )}
                {onOpenNativeWorkspace && (
                  <button type="button" className="button secondary small" onClick={() => onOpenNativeWorkspace(activeJob.state === 'validating'
                    ? { jobId: activeJob.id, targetAccountId: activeJob.target_account_id }
                    : undefined)}>
                    <Workflow size={14} aria-hidden />
                    验证原生工作区与插件
                    <ExternalLink size={12} aria-hidden />
                  </button>
                )}
                {onOpenModels && (
                  <button type="button" className="button secondary small" onClick={onOpenModels}>
                    <Boxes size={14} aria-hidden />
                    验证模型库权重与外链
                    <ExternalLink size={12} aria-hidden />
                  </button>
                )}
                {onOpenDatasets && (
                  <button type="button" className="button secondary small" onClick={onOpenDatasets}>
                    <Database size={14} aria-hidden />
                    验证训练数据集
                    <ExternalLink size={12} aria-hidden />
                  </button>
                )}
              </div>

              <div className={wizStyles.actionGroup}>
                {availActions.has('validate') && (
                  <button
                    type="button"
                    className="button secondary small"
                    disabled={!canEdit || Boolean(busyAction)}
                    onClick={() => void handleValidateJob()}
                  >
                    <RefreshCw size={13} aria-hidden />
                    {busyAction === 'validate' ? '正在校验目标盘…' : '重试验收检查'}
                  </button>
                )}
                {availActions.has('accept') && activeJob.state === 'validating' && (
                  <>
                    <button
                      type="button"
                      className="button small"
                      disabled={!canEdit || Boolean(busyAction) || activeJob.validation?.passed !== true}
                      onClick={() => void handleAcceptJob(false)}
                    >
                      <CheckCircle2 size={14} aria-hidden />
                      确认验收通过
                    </button>
                    {activeJob.options?.source_disposition === 'trash_after_verify' && (
                      <button
                        type="button"
                        className="button secondary small"
                        disabled={!canEdit || Boolean(busyAction) || activeJob.validation?.passed !== true}
                        onClick={() => void handleAcceptJob(true)}
                      >
                        确认验收并放弃回收（保留源件）
                      </button>
                    )}
                  </>
                )}
                {availActions.has('accept') && activeJob.state === 'awaiting_cleanup' && (
                  <button
                    type="button"
                    className="button secondary small"
                    disabled={!canEdit || Boolean(busyAction)}
                    onClick={() => void handleAcceptJob(true)}
                  >
                    放弃回收本次源件并直接完成
                  </button>
                )}
              </div>
            </div>

            {/* Retention, Offloaded, Superseded Plaintext & Unscanned Summary (§7.3 Step 5) */}
            <div className={wizStyles.panel} aria-label="保留依赖与未迁移范围说明">
              <div className={wizStyles.panelHead}>
                <h3>源盘保留项、外部托管与未扫描边界</h3>
              </div>
              <div className={wizStyles.kvList}>
                <div className={wizStyles.kvRow}>
                  <span className="muted">切流提交时间：</span>
                  <span>{activeJob.cutover_committed_at ? formatDateTime(activeJob.cutover_committed_at) : '未提交'}</span>
                </div>
                <div className={wizStyles.kvRow}>
                  <span className="muted">留在源盘 A 仍可定位的作品数：</span>
                  <span>
                    {Array.isArray(activeJob.finalization?.retained_outputs_on_source)
                      ? activeJob.finalization.retained_outputs_on_source.length
                      : 0}{' '}
                    项（因未纳入或排除切流而保留在物理源盘）
                  </span>
                </div>
                <div className={wizStyles.kvRow}>
                  <span className="muted">已被密文替代的历史旧明文：</span>
                  <span>
                    {Array.isArray(activeJob.finalization?.superseded_plaintexts)
                      ? activeJob.finalization.superseded_plaintexts.length
                      : 0}{' '}
                    项（默认保留，不随权威版本自动回收）
                  </span>
                </div>
                <div className={wizStyles.kvRow}>
                  <span className="muted">缺钥或不可读保留对象：</span>
                  <span>
                    {Array.isArray(activeJob.finalization?.retained_unreadable)
                      ? activeJob.finalization.retained_unreadable.length
                      : 0}{' '}
                    项
                  </span>
                </div>
                <div className={wizStyles.kvRow}>
                  <span className="muted">策略未扫描范围（如 ephemeral 输入）：</span>
                  <span>
                    {Array.isArray(activeJob.finalization?.unscanned_scopes) &&
                    activeJob.finalization.unscanned_scopes.length > 0
                      ? activeJob.finalization.unscanned_scopes.map(String).join('、')
                      : '无'}
                  </span>
                </div>
              </div>
            </div>

            {/* Scoped Source Cleanup Actions — NEVER jumps to full-drive trash emptying (§6.4, §7.3 Step 5, §8) */}
            {sourceTrashAllowed && isCommitted && (
              <div className={wizStyles.panel} aria-label="本次作业限域源盘回收与已回收文件">
                <div className={wizStyles.panelHead}>
                  <h3>
                    <Cloud size={15} aria-hidden />
                    源盘限域回收与本次已回收文件管理
                  </h3>
                  <div className={wizStyles.actionGroup}>
                    {availActions.has('cleanup-preview') && (
                      <button
                        type="button"
                        className="button secondary small"
                        disabled={!canEdit || Boolean(busyAction)}
                        onClick={() => void handleOpenCleanupPreview('source_trash')}
                      >
                        <Trash2 size={13} aria-hidden />
                        预演回收本次已迁源件
                      </button>
                    )}
                    {availActions.has('source-cleanup-report') && (
                      <button
                        type="button"
                        className="button secondary small"
                        disabled={Boolean(busyAction)}
                        onClick={() => void handleLoadSourceReport()}
                      >
                        查看本次已回收文件
                      </button>
                    )}
                    {availActions.has('cleanup-reconcile') && (
                      <button
                        type="button"
                        className="button secondary small"
                        disabled={!canEdit || Boolean(busyAction)}
                        onClick={() => void handleReconcileSourceCleanup()}
                      >
                        <RefreshCw size={13} aria-hidden />
                        对账待确认回收项
                      </button>
                    )}
                  </div>
                </div>

                {/* Source Trash Preview Confirmation */}
                {cleanupPreview && cleanupPreview.action === 'source_trash' && (
                  <div style={{ display: 'grid', gap: 10, borderTop: '1px solid var(--line)', paddingTop: 10 }}>
                    <div className={wizStyles.notice} data-tone="warn">
                      <AlertTriangle size={15} aria-hidden style={{ flex: 'none', marginTop: 2 }} />
                      <div style={{ display: 'grid', gap: 4 }}>
                        <span>{cleanupPreview.trash_auto_delete_notice}</span>
                        <span>{cleanupPreview.restore_warning_notice}</span>
                      </div>
                    </div>
                    <div className="small">
                      本作业可安全移入源盘回收站候选：<strong>{cleanupPreview.eligible_count}</strong> 项（
                      {formatStorageBytes(cleanupPreview.eligible_bytes)}）· 保护保留{' '}
                      {cleanupPreview.retained_items.length} 项 · 受限 {(cleanupPreview.restricted_items || []).length} 项 ·
                      未知 {(cleanupPreview.unknown_items || []).length} 项。
                    </div>
                    {cleanupPreview.eligible_items.length > 0 && (
                      <div className={wizStyles.itemList}>
                        {cleanupPreview.eligible_items.map((cand) => {
                          const fid = cand.old_file_id || '';
                          return (
                            <label key={fid} className={wizStyles.itemRow}>
                              <span style={{ display: 'inline-flex', alignItems: 'center', gap: 8 }}>
                                <input
                                  type="checkbox"
                                  disabled={Boolean(busyAction)}
                                  checked={selectedCleanupFileIds.has(fid)}
                                  onChange={(e) => {
                                    setConfirmCleanupExec(false);
                                    setSelectedCleanupFileIds((prev) => {
                                      const next = new Set(prev);
                                      if (e.target.checked) next.add(fid);
                                      else next.delete(fid);
                                      return next;
                                    });
                                  }}
                                />
                                <code>{cand.label || fid}</code>
                              </span>
                              <span className="muted small">{formatStorageBytes(cand.size)}</span>
                            </label>
                          );
                        })}
                      </div>
                    )}
                    <label className={wizStyles.checkRow}>
                      <input
                        type="checkbox"
                        checked={confirmCleanupExec}
                        onChange={(e) => setConfirmCleanupExec(e.target.checked)}
                      />
                      <span>
                        确认仅将所选 {selectedCleanupFileIds.size} 项本作业已迁源件移入物理源盘 A 回收站（不永久删除、不触碰其他无关文件）。
                      </span>
                    </label>
                    <div>
                      <button
                        type="button"
                        className="button danger small"
                        disabled={
                          !canEdit ||
                          !reauthRecent ||
                          !confirmCleanupExec ||
                          selectedCleanupFileIds.size === 0 ||
                          Boolean(busyAction)
                        }
                        onClick={() => void handleExecuteCleanup()}
                      >
                        {busyAction === 'cleanup-exec' ? '正在移入源盘回收站…' : '确认移入源盘回收站'}
                      </button>
                    </div>
                  </div>
                )}

                {/* Per-ID 6-Bucket Source Cleanup Report & Scoped Permanent Delete (§6.4.4, §6.4.5) */}
                {showSourceReport && sourceReport?.job_id === activeJob.id && (
                  <div style={{ display: 'grid', gap: 10, borderTop: '1px solid var(--line)', paddingTop: 10 }}>
                    <div className={wizStyles.statGrid}>
                      <div className={wizStyles.statBox}>
                        <span className="muted small">已回收（在回收站）</span>
                        <strong>{sourceReport.counts.trashed} 项</strong>
                      </div>
                      <div className={wizStyles.statBox}>
                        <span className="muted small">仍占源盘配额</span>
                        <strong>
                          {sourceReport.counts.still_using_quota} 项 ({formatStorageBytes(sourceReport.bytes.still_using_quota_bytes)})
                        </strong>
                      </div>
                      <div className={wizStyles.statBox}>
                        <span className="muted small">已永久删除</span>
                        <strong>{sourceReport.counts.permanently_deleted} 项</strong>
                      </div>
                      <div className={wizStyles.statBox}>
                        <span className="muted small">保留在源盘</span>
                        <strong>{sourceReport.counts.retained} 项</strong>
                      </div>
                      <div className={wizStyles.statBox}>
                        <span className="muted small">权限/凭证受限</span>
                        <strong>{sourceReport.counts.restricted} 项</strong>
                      </div>
                      <div className={wizStyles.statBox}>
                        <span className="muted small">未知 / 待对账</span>
                        <strong>{sourceReport.counts.unknown} 项</strong>
                      </div>
                    </div>

                    <p className="muted small" style={{ margin: 0 }}>{sourceReport.trash_auto_delete_notice}</p>
                    <p className="muted small" style={{ margin: 0 }}>{sourceReport.restore_warning_notice}</p>

                    {permDeleteAllowed && sourceReport.trashed.length > 0 && (
                      <div style={{ display: 'grid', gap: 8 }}>
                        <strong>本次作业已确认移入回收站文件（仅支持白名单独立永久删除，禁止全盘清空）：</strong>
                        <div className={wizStyles.itemList}>
                          {sourceReport.trashed.map((entry) => (
                            <label key={entry.old_file_id} className={wizStyles.itemRow}>
                              <span style={{ display: 'inline-flex', alignItems: 'center', gap: 8 }}>
                                <input
                                  type="checkbox"
                                  disabled={!entry.can_permanently_delete || Boolean(busyAction)}
                                  checked={selectedPermDeleteIds.has(entry.old_file_id)}
                                  onChange={(e) => {
                                    setSelectedPermDeleteIds((prev) => {
                                      const next = new Set(prev);
                                      if (e.target.checked) next.add(entry.old_file_id);
                                      else next.delete(entry.old_file_id);
                                      return next;
                                    });
                                    clearDeletePreview();
                                  }}
                                />
                                <code>{entry.label}</code>
                              </span>
                              <span className="muted small">{formatStorageBytes(entry.quota_bytes)}</span>
                            </label>
                          ))}
                        </div>
                        <div className={wizStyles.actionGroup}>
                          <button
                            type="button"
                            className="button secondary small"
                            disabled={!canEdit || selectedPermDeleteIds.size === 0 || Boolean(busyAction)}
                            onClick={() => void handlePreviewPermanentDelete()}
                          >
                            预演永久删除所选已回收源件
                          </button>
                        </div>

                        {permDeletePreview && (
                          <div className={wizStyles.notice} data-tone="danger">
                            <ShieldAlert size={16} aria-hidden style={{ flex: 'none', marginTop: 2 }} />
                            <div style={{ display: 'grid', gap: 8, flex: 1 }}>
                              <strong>
                                源账号 <code>{activeJob.source_account_id}</code> · 作业 <code>{activeJob.id}</code> 将永久删除{' '}
                                {permDeletePreview.item_count} 项，立即释放配额{' '}
                                {formatStorageBytes(permDeletePreview.estimated_quota_bytes)}，删除后不可恢复！
                              </strong>
                              <label className={wizStyles.checkRow}>
                                <input
                                  type="checkbox"
                                  checked={confirmPermDelete}
                                  onChange={(e) => setConfirmPermDelete(e.target.checked)}
                                />
                                <span>我已确认目标盘 B 副本正常可用，同意永久删除上述白名单内的已回收源文件。</span>
                              </label>
                              <div>
                                <button
                                  type="button"
                                  className="button danger small"
                                  disabled={!canEdit || !reauthRecent || !confirmPermDelete || Boolean(busyAction)}
                                  onClick={() => void handleExecutePermanentDelete()}
                                >
                                  确认永久删除所选白名单文件
                                </button>
                              </div>
                            </div>
                          </div>
                        )}

                        {permDeleteJobResult && (
                          <p className="muted small" style={{ margin: 0 }}>
                            最近永久删除治理作业 <code>{permDeleteJobResult.job_id.slice(0, 12)}</code>：成功{' '}
                            {permDeleteJobResult.succeeded_count} 项 · 跳过 {permDeleteJobResult.skipped_count} 项 · 待对账{' '}
                            {permDeleteJobResult.uncertain_count} 项。
                          </p>
                        )}
                      </div>
                    )}
                  </div>
                )}
              </div>
            )}
          </section>
        )}

        {/* Footer Step Navigation */}
        <footer className={wizStyles.footer}>
          <div className={wizStyles.actionGroup}>
            {step > 1 && step <= 3 && (
              <button
                type="button"
                className="button secondary small"
                disabled={Boolean(busyAction)}
                onClick={() => setStep((s) => (s > 1 ? ((s - 1) as 1 | 2 | 3 | 4 | 5) : s))}
              >
                ← 上一步
              </button>
            )}
          </div>
          <div className={wizStyles.actionGroup}>
            {step === 1 && (
              <button
                type="button"
                className="button small"
                disabled={!sourceAccountId || !targetAccountId || sourceAccountId === targetAccountId}
                onClick={() => setStep(2)}
              >
                下一步：选择内容和策略 →
              </button>
            )}
            {step === 2 && (
              <button type="button" className="button small" onClick={() => setStep(3)}>
                下一步：备份密钥与预演 →
              </button>
            )}
            {step === 3 && (
              <button
                type="button"
                className="button small"
                disabled={!canCreateJob || Boolean(busyAction)}
                onClick={() => void handleStartJob()}
              >
                {busyAction === 'create-job' ? '正在创建搬家作业…' : '确认并启动跨账号搬家'}
              </button>
            )}
          </div>
        </footer>
      </div>
    </div>
  );
}
