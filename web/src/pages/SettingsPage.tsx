import { useCallback, useEffect, useRef, useState } from 'react';
import {
  Bell,
  ChevronLeft,
  Cloud,
  Cpu,
  Flame,
  HardDrive,
  LogOut,
  Monitor,
  Moon,
  Plug,
  Settings,
  SlidersHorizontal,
  Sun,
} from 'lucide-react';
import { DriveAccountMigrationWizard } from '../components/DriveAccountMigrationWizard';
import { DriveEncryptionSettings } from '../components/DriveEncryptionSettings';
import { DriveStorageGovernance } from '../components/DriveStorageGovernance';
import { LocalStorageGovernance } from '../components/LocalStorageGovernance';
import type { DriveMigrationPreset, MigrationValidation } from '../lib/drive-account-migration-api';
import type { GpuSettings, GpuSpecKey, GpuUsageOverview } from '../lib/gpu-api';
import type { SettingsSection, StorageFocus, StorageTab } from '../lib/route-state';
import { GoogleOAuthSetup } from '../components/GoogleOAuthSetup';
import { AccountDirectory, type GpuAccount } from '../components/AccountDirectory';
import { GpuOrderSettings } from '../components/GpuOrderSettings';
import { ModelDownloadPrioritySettings } from '../components/ModelDownloadPrioritySettings';
import { AllocationRetrySettings } from '../components/AllocationRetrySettings';
import { TelegramSettings } from '../components/TelegramSettings';
import { ImgBedSettings } from '../components/ImgBedSettings';
import { HfReverseSettings } from '../components/HfReverseSettings';
import { LlmApiSettings } from '../components/LlmApiSettings';
import { Card, Segmented } from '../components/ui';
import { applyTheme, readStoredTheme, type ThemeMode } from '../lib/theme';
import { loadShowTrainTab, saveShowTrainTab } from '../lib/train-prefs';
import styles from '../gpu.module.css';

interface SettingsNavItem {
  id: SettingsSection;
  label: string;
  shortLabel: string;
  description: string;
  icon: typeof Plug;
}

const SETTINGS_NAV_ITEMS: readonly SettingsNavItem[] = [
  {
    id: 'accounts',
    label: '账号与授权',
    shortLabel: '账号',
    description: '管理 Google 账号授权、余额配额与 OAuth 应用配置。',
    icon: Plug,
  },
  {
    id: 'compute',
    label: '算力与调度',
    shortLabel: '调度',
    description: '配置模型下载源优先级、GPU 分配顺序与自动抢卡策略。',
    icon: Cpu,
  },
  {
    id: 'integrations',
    label: '通知与外部服务',
    shortLabel: '外部服务',
    description: '配置内置 LLM 大模型 API、Telegram 运行推送通知、外部图床托管与 HF Space 云端反推服务。',
    icon: Bell,
  },
  {
    id: 'storage',
    label: '存储与维护',
    shortLabel: '存储',
    description: '统一治理 Google Drive 主存储配额、回收站与 VPS 本地磁盘和数据库维护。',
    icon: HardDrive,
  },
  {
    id: 'general',
    label: '外观与会话',
    shortLabel: '外观',
    description: '自定义工作台界面主题色，并管理当前设备的登录状态。',
    icon: SlidersHorizontal,
  },
];

export function ThemePicker() {
  const [theme, setTheme] = useState<ThemeMode>(() => readStoredTheme());
  function change(value: ThemeMode) {
    setTheme(value);
    applyTheme(value);
  }
  return (
    <Segmented<ThemeMode>
      ariaLabel="界面颜色"
      value={theme}
      onChange={change}
      options={[
        { value: 'dark', label: '深色', icon: <Moon size={15} strokeWidth={1.6} aria-hidden /> },
        { value: 'light', label: '浅色', icon: <Sun size={15} strokeWidth={1.6} aria-hidden /> },
        { value: 'system', label: '跟随系统', icon: <Monitor size={15} strokeWidth={1.6} aria-hidden /> },
      ]}
    />
  );
}

export function SettingsPanel({
  settings,
  usage,
  canEditGuard,
  desktop = false,
  error,
  accounts = [],
  accountsLoaded = false,
  section = 'accounts',
  onSectionChange,
  storageTab,
  onStorageTabChange,
  storageFocus,
  onOpenNativeWorkspace,
  onOpenGallery,
  onOpenModels,
  onOpenDatasets,
  onLocalStorageMutated,
  onAccountsChange,
  onGpuOrderChange,
  showTrainTab: controlledShowTrainTab,
  onShowTrainTabChange,
  onLogout,
  onBack,
}: {
  settings: GpuSettings | null;
  usage?: GpuUsageOverview | null;
  canEditGuard: boolean;
  desktop?: boolean;
  error: string;
  onLogout: () => Promise<void> | void;
  onBack?: () => void;
  accounts?: GpuAccount[];
  accountsLoaded?: boolean;
  section?: SettingsSection;
  onSectionChange?: (section: SettingsSection) => void;
  storageTab?: StorageTab;
  onStorageTabChange?: (tab: StorageTab) => void;
  storageFocus?: StorageFocus;
  onOpenNativeWorkspace?: (validation?: MigrationValidation) => void;
  onOpenGallery?: () => void;
  onOpenModels?: () => void;
  onOpenDatasets?: () => void;
  onLocalStorageMutated?: () => void;
  onAccountsChange?: (accounts: GpuAccount[]) => void;
  onGpuOrderChange?: (orderedSpecs: GpuSpecKey[]) => void;
  showTrainTab?: boolean;
  onShowTrainTabChange?: (enabled: boolean) => void;
}) {
  const [localShowTrainTab, setLocalShowTrainTab] = useState<boolean>(() => loadShowTrainTab());
  const showTrainTab = controlledShowTrainTab ?? localShowTrainTab;
  const toggleShowTrainTab = (next: boolean) => {
    setLocalShowTrainTab(next);
    saveShowTrainTab(next);
    onShowTrainTabChange?.(next);
  };
  const [localSection, setLocalSection] = useState<SettingsSection>(section);
  const [localStorageTab, setLocalStorageTab] = useState<StorageTab>(storageTab || 'drive');
  const activeStorageTab: StorageTab = onStorageTabChange ? (storageTab || 'drive') : localStorageTab;
  const setActiveStorageTab = (next: StorageTab) => {
    if (onStorageTabChange) onStorageTabChange(next);
    else setLocalStorageTab(next);
  };
  const [oauthConfigured, setOauthConfigured] = useState(false);
  const [oauthOpen, setOauthOpen] = useState(false);
  const [migrationWizard, setMigrationWizard] = useState<{
    open: boolean;
    sourceAccountId?: string;
    preset?: DriveMigrationPreset;
  }>({ open: false });
  const [orderedSpecs, setOrderedSpecs] = useState<GpuSpecKey[] | undefined>(undefined);
  const [loggingOut, setLoggingOut] = useState(false);
  const [logoutError, setLogoutError] = useState('');
  const navRef = useRef<HTMLDivElement>(null);
  const contentRef = useRef<HTMLDivElement>(null);
  const prevSectionRef = useRef<SettingsSection>(section);

  const activeSection = onSectionChange ? section : localSection;
  const activeNavItem = SETTINGS_NAV_ITEMS.find((item) => item.id === activeSection) ?? SETTINGS_NAV_ITEMS[0];
  const [visitedSections, setVisitedSections] = useState<Set<SettingsSection>>(() => new Set([activeSection]));

  useEffect(() => {
    setVisitedSections((prev) => (prev.has(activeSection) ? prev : new Set(prev).add(activeSection)));
  }, [activeSection]);

  const handleGpuOrderSaved = useCallback((specs: GpuSpecKey[]) => {
    setOrderedSpecs(specs);
    onGpuOrderChange?.(specs);
  }, [onGpuOrderChange]);

  const activeAccounts = accounts.filter((item) => !item.archived);
  const accountAttentionCount = activeAccounts.filter((item) => {
    const colabAuth = item.authorization?.colab;
    const driveAuth = item.authorization?.drive;
    const colabIssue = Boolean(
      colabAuth?.auth_subreason
      || (colabAuth?.auth_state && ['reauth_required', 'client_misconfigured'].includes(colabAuth.auth_state)),
    );
    const driveIssue = !driveAuth?.delegated_to && Boolean(
      driveAuth?.auth_subreason
      || (driveAuth?.auth_state && ['reauth_required', 'client_misconfigured'].includes(driveAuth.auth_state)),
    );
    return item.status === 'error' || item.status === 'needs_reauth' || colabIssue || driveIssue;
  }).length;

  useEffect(() => {
    const navEl = navRef.current;
    const activeBtn = navEl?.querySelector<HTMLButtonElement>(`[data-section="${activeSection}"]`);
    if (navEl && activeBtn && navEl.scrollWidth > navEl.clientWidth) {
      const btnLeft = activeBtn.offsetLeft;
      const btnRight = btnLeft + activeBtn.offsetWidth;
      if (btnLeft < navEl.scrollLeft) {
        navEl.scrollTo({ left: Math.max(0, btnLeft - 8), behavior: 'auto' });
      } else if (btnRight > navEl.scrollLeft + navEl.clientWidth) {
        navEl.scrollTo({ left: Math.max(0, btnRight - navEl.clientWidth + 8), behavior: 'auto' });
      }
    }
    if (prevSectionRef.current !== activeSection) {
      prevSectionRef.current = activeSection;
      if (typeof window !== 'undefined' && contentRef.current) {
        const top = contentRef.current.getBoundingClientRect().top;
        const anchorOffset = desktop ? 88 : 116;
        if (top < anchorOffset) {
          window.scrollTo({ top: Math.max(0, window.scrollY + top - anchorOffset), behavior: 'auto' });
        }
      }
    }
  }, [activeSection, desktop]);

  function selectSection(next: SettingsSection) {
    if (next === activeSection) return;
    if (onSectionChange) {
      onSectionChange(next);
    } else {
      setLocalSection(next);
    }
  }

  async function handleLogout() {
    if (loggingOut) return;
    setLoggingOut(true);
    setLogoutError('');
    try {
      await onLogout();
    } catch (err) {
      setLogoutError(err instanceof Error ? err.message : '退出登录未确认，请重试');
    } finally {
      setLoggingOut(false);
    }
  }

  return (
    <div className={`${styles.stack} ${styles.workspaceGrid} ${styles.settingsPage}`}>
      {desktop ? (
        <div className={`${styles.pageTitle} ${styles.settingsDesktopHead} ${styles.workspaceWide}`}>
          <div className={styles.settingsPageTitleGroup}>
            <h2><Settings size={20} strokeWidth={1.6} aria-hidden />设置</h2>
            <p className="muted small">管理账号授权、算力调度、通知图床与工作台偏好</p>
          </div>
        </div>
      ) : (
        <div className={`${styles.settingsMobileHead} ${styles.workspaceWide}`}>
          <button type="button" className={styles.backBtn} onClick={onBack}><ChevronLeft size={18} strokeWidth={1.6} aria-hidden />返回</button>
          <h2><Settings size={20} strokeWidth={1.6} aria-hidden />设置</h2>
          <button
            className="button ghost small"
            type="button"
            disabled={loggingOut}
            onClick={() => void handleLogout()}
            aria-label="退出登录"
          >
            <LogOut size={15} strokeWidth={1.6} aria-hidden />
            <span>{loggingOut ? '退出中…' : '退出'}</span>
          </button>
        </div>
      )}
      {logoutError && <p className={`status error ${styles.workspaceWide}`} role="alert">{logoutError}</p>}
      {error && error !== logoutError && <p className={`status error ${styles.workspaceWide}`} role="alert">{error}</p>}

      <div className={`${styles.settingsShell} ${styles.workspaceWide}`}>
        <nav className={styles.settingsNavWrap} aria-label="设置分类">
          <div className={styles.settingsNav} ref={navRef}>
            {SETTINGS_NAV_ITEMS.map((item) => {
              const Icon = item.icon;
              const isActive = activeSection === item.id;
              const showAttention = item.id === 'accounts' && accountAttentionCount > 0;
              const showAccountCount = item.id === 'accounts' && !showAttention && activeAccounts.length > 0;
              return (
                <button
                  key={item.id}
                  type="button"
                  className={styles.settingsNavBtn}
                  data-section={item.id}
                  aria-current={isActive ? 'page' : undefined}
                  onClick={() => selectSection(item.id)}
                >
                  <Icon size={16} strokeWidth={1.7} className={styles.settingsNavIcon} aria-hidden />
                  <span className={styles.settingsNavText}>
                    <span className={styles.settingsNavLabelDesktop}>{item.label}</span>
                    <span className={styles.settingsNavLabelMobile}>{item.shortLabel}</span>
                  </span>
                  {showAttention && (
                    <span
                      className={`pill danger ${styles.settingsNavBadge}`}
                      title={`${accountAttentionCount} 个账号需要重新授权或处理`}
                    >
                      {accountAttentionCount}
                    </span>
                  )}
                  {showAccountCount && (
                    <span className={`pill ${styles.settingsNavBadge} ${styles.settingsNavCountBadge}`}>
                      {activeAccounts.length}
                    </span>
                  )}
                </button>
              );
            })}
          </div>
        </nav>

        <div className={`${styles.stack} ${styles.settingsContent}`} ref={contentRef}>
          {activeNavItem && (
            <header className={styles.settingsSectionHead}>
              <h3>{activeNavItem.label}</h3>
              <p className="muted small">{activeNavItem.description}</p>
            </header>
          )}
          {(visitedSections.has('accounts') || activeSection === 'accounts') && (
            <div
              className={styles.stack}
              hidden={activeSection !== 'accounts'}
              style={activeSection === 'accounts' ? undefined : { display: 'none' }}
            >
              <Card
                className={styles.workspaceWide}
                icon={<Plug size={17} strokeWidth={1.6} aria-hidden />}
                title="Google 账号"
                aside={settings?.offline_mode ? <span className="pill">离线模式</span> : oauthConfigured ? <span className="pill solid">应用已配置</span> : undefined}
              >
                <div id="google-account-directory">
                  <AccountDirectory
                    hideTitle
                    balances={usage?.accounts}
                    accounts={accounts}
                    accountsLoaded={accountsLoaded}
                    onAccountsChange={onAccountsChange}
                    onOpenAccountMigration={
                      canEditGuard
                        ? (opts) =>
                            setMigrationWizard({
                              open: true,
                              sourceAccountId: opts?.sourceAccountId,
                              preset: 'privacy_isolation',
                            })
                        : undefined
                    }
                  />
                </div>
                {!settings?.offline_mode && (
                  <details id="google-oauth-config" className="foldable" open={oauthOpen} onToggle={(e) => setOauthOpen(e.currentTarget.open)}>
                    <summary>Google Web OAuth 应用配置（Drive 存储与官方 REST API 抢卡通道共用）</summary>
                    <div className="foldContent">
                      {oauthOpen && (
                        <GoogleOAuthSetup
                          accounts={accountsLoaded ? accounts : undefined}
                          onConfigured={() => setOauthConfigured(true)}
                          onStatusChange={setOauthConfigured}
                        />
                      )}
                    </div>
                  </details>
                )}
              </Card>
            </div>
          )}

          {(visitedSections.has('compute') || activeSection === 'compute') && (
            <div
              className={styles.stack}
              hidden={activeSection !== 'compute'}
              style={activeSection === 'compute' ? undefined : { display: 'none' }}
            >
              <ModelDownloadPrioritySettings canEdit={canEditGuard} />
              <GpuOrderSettings
                canEdit={canEditGuard}
                onSaved={handleGpuOrderSaved}
              />
              <AllocationRetrySettings canEdit={canEditGuard} orderedSpecs={orderedSpecs} />
            </div>
          )}

          {(visitedSections.has('integrations') || activeSection === 'integrations') && (
            <div
              className={styles.stack}
              hidden={activeSection !== 'integrations'}
              style={activeSection === 'integrations' ? undefined : { display: 'none' }}
            >
              <LlmApiSettings canEdit={canEditGuard} />
              <TelegramSettings canEdit={canEditGuard} compact={!desktop} />
              <ImgBedSettings canEdit={canEditGuard} />
              <HfReverseSettings canEdit={canEditGuard} />
            </div>
          )}

          {(visitedSections.has('storage') || activeSection === 'storage') && (
            <div
              className={styles.stack}
              hidden={activeSection !== 'storage'}
              style={activeSection === 'storage' ? undefined : { display: 'none' }}
            >
              <div className={styles.gallerySourceBar}>
                <Segmented<StorageTab>
                  ariaLabel="存储介质切换"
                  value={activeStorageTab}
                  onChange={setActiveStorageTab}
                  options={[
                    { value: 'drive', label: 'Google Drive 存储', icon: <Cloud size={15} strokeWidth={1.6} aria-hidden /> },
                    { value: 'local', label: '本地磁盘与数据库', icon: <HardDrive size={15} strokeWidth={1.6} aria-hidden /> },
                  ]}
                />
              </div>
              {activeStorageTab === 'drive' ? (
                <>
                  <DriveStorageGovernance
                    canEdit={canEditGuard}
                    compact={!desktop}
                    focus={storageFocus}
                    onOpenAccounts={() => selectSection('accounts')}
                    onOpenNativeWorkspace={onOpenNativeWorkspace}
                    onOpenGallery={onOpenGallery}
                    onOpenModels={onOpenModels}
                    onOpenDatasets={onOpenDatasets}
                    onOpenAccountMigration={(opts) =>
                      setMigrationWizard({
                        open: true,
                        sourceAccountId: opts?.sourceAccountId,
                        preset: opts?.preset || 'privacy_isolation',
                      })
                    }
                  />
                  <DriveEncryptionSettings
                    canEdit={canEditGuard}
                    compact={!desktop}
                    accounts={activeAccounts}
                    onOpenAccounts={() => selectSection('accounts')}
                    onOpenAccountMigration={(opts) =>
                      setMigrationWizard({
                        open: true,
                        sourceAccountId: opts?.sourceAccountId,
                        preset: opts?.preset || 'privacy_isolation',
                      })
                    }
                  />
                </>
              ) : (
                <LocalStorageGovernance
                  canEdit={canEditGuard}
                  compact={!desktop}
                  onMutated={onLocalStorageMutated}
                />
              )}
            </div>
          )}

          {(visitedSections.has('general') || activeSection === 'general') && (
            <div
              className={styles.stack}
              hidden={activeSection !== 'general'}
              style={activeSection === 'general' ? undefined : { display: 'none' }}
            >
              <section className={`${styles.card} ${styles.settingsGroupCard}`} aria-label="外观与会话设置">
                <div className={`${styles.settingsRow} ${styles.appearanceBanner}`}>
                  <div className={`${styles.settingsRowInfo} ${styles.appearanceIntro}`}>
                    <span className={styles.settingsRowIcon} aria-hidden>
                      <Monitor size={17} strokeWidth={1.6} />
                    </span>
                    <div>
                      <h2>外观</h2>
                      <p className="muted small">选择工作台界面主题色，修改后立即生效。</p>
                    </div>
                  </div>
                  <div className={styles.appearanceControl}>
                    <ThemePicker />
                  </div>
                </div>

                <div className={styles.settingsRow}>
                  <div className={styles.settingsRowInfo}>
                    <span className={styles.settingsRowIcon} aria-hidden>
                      <Flame size={17} strokeWidth={1.6} />
                    </span>
                    <div>
                      <h2>显示炼丹工作台（进阶功能）</h2>
                      <p className="muted small">
                        默认关闭以保持创作界面简洁；开启后在导航栏显示「炼丹」入口，并在作品库启用「加入数据集」快捷导入（仅控制界面入口显示，不影响后端接口）。
                      </p>
                    </div>
                  </div>
                  <div className={styles.settingsRowAction}>
                    <label style={{ display: 'inline-flex', alignItems: 'center', gap: 8, cursor: 'pointer' }}>
                      <input
                        type="checkbox"
                        aria-label="显示炼丹工作台（进阶功能）"
                        checked={showTrainTab}
                        onChange={(e) => toggleShowTrainTab(e.target.checked)}
                      />
                      <span className="small">{showTrainTab ? '已开启' : '已隐藏'}</span>
                    </label>
                  </div>
                </div>

                <div className={styles.settingsRow}>
                  <div className={styles.settingsRowInfo}>
                    <span className={styles.settingsRowIcon} aria-hidden>
                      <LogOut size={17} strokeWidth={1.6} />
                    </span>
                    <div>
                      <h2>登录会话</h2>
                      <p className="muted small">退出当前设备上的工作台登录态；后台运行中的任务与已保存配置不受影响。</p>
                    </div>
                  </div>
                  <div className={styles.settingsRowAction}>
                    <button
                      className={desktop ? 'button secondary small' : 'button secondary big'}
                      type="button"
                      disabled={loggingOut}
                      onClick={() => void handleLogout()}
                    >
                      <LogOut size={15} strokeWidth={1.6} aria-hidden />
                      {loggingOut ? '退出中…' : '退出登录'}
                    </button>
                  </div>
                </div>
              </section>
            </div>
          )}
        </div>
      </div>

      {migrationWizard.open && (
        <DriveAccountMigrationWizard
          open={migrationWizard.open}
          canEdit={canEditGuard}
          initialSourceAccountId={migrationWizard.sourceAccountId}
          initialPreset={migrationWizard.preset}
          onClose={() => setMigrationWizard({ open: false })}
          onOpenGallery={() => {
            setMigrationWizard({ open: false });
            onOpenGallery?.();
          }}
          onOpenNativeWorkspace={(validation) => {
            setMigrationWizard({ open: false });
            onOpenNativeWorkspace?.(validation);
          }}
          onOpenModels={() => {
            setMigrationWizard({ open: false });
            onOpenModels?.();
          }}
          onOpenDatasets={() => {
            setMigrationWizard({ open: false });
            onOpenDatasets?.();
          }}
        />
      )}
    </div>
  );
}
