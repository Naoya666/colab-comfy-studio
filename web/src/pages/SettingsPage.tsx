import { LocalStorageGovernance } from '../components/LocalStorageGovernance';
import { useState } from 'react';
import { Settings, ChevronLeft, Monitor, Moon, Sun, Plug, LogOut } from 'lucide-react';
import type { GpuSettings, GpuSpecKey, GpuUsage, Project } from '../lib/gpu-api';
import { GoogleOAuthSetup } from '../components/GoogleOAuthSetup';
import { AccountDirectory, type GpuAccount } from '../components/AccountDirectory';
import { GpuOrderSettings } from '../components/GpuOrderSettings';
import { ModelDownloadPrioritySettings } from '../components/ModelDownloadPrioritySettings';
import { AllocationRetrySettings } from '../components/AllocationRetrySettings';
import { TelegramSettings } from '../components/TelegramSettings';
import { ImgBedSettings } from '../components/ImgBedSettings';
import { Card, Segmented } from '../components/ui';
import { applyTheme, readStoredTheme, type ThemeMode } from '../lib/theme';
import styles from '../gpu.module.css';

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
  settings, usage, canEditGuard, desktop = false, error, accounts = [], accountsLoaded = false, projects = [], onLocalStorageMutated, onAccountsChange, onGpuOrderChange, onLogout, onBack,
}: {
  settings: GpuSettings | null;
  usage?: GpuUsage | null;
  canEditGuard: boolean;
  desktop?: boolean;
  error: string;
  onLogout: () => Promise<void> | void;
  onBack?: () => void;
  accounts?: GpuAccount[];
  accountsLoaded?: boolean;
  projects?: Project[];
  onLocalStorageMutated?: () => void;
  onAccountsChange?: (accounts: GpuAccount[]) => void;
  onGpuOrderChange?: (orderedSpecs: GpuSpecKey[]) => void;
}) {
  const [oauthConfigured, setOauthConfigured] = useState(false);
  const [oauthOpen, setOauthOpen] = useState(false);
  const [orderedSpecs, setOrderedSpecs] = useState<GpuSpecKey[] | undefined>(undefined);
  const [loggingOut, setLoggingOut] = useState(false);
  const [logoutError, setLogoutError] = useState('');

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
    <div className={`${styles.stack} ${styles.workspaceGrid}`}>
      {desktop ? (
        <div className={`${styles.pageTitle} ${styles.workspaceWide}`}>
          <h2><Settings size={20} strokeWidth={1.6} aria-hidden />设置</h2>
          <div className={styles.titleActions}>
            <button className="button secondary small" type="button" disabled={loggingOut} onClick={() => void handleLogout()}>
              <LogOut size={15} strokeWidth={1.6} aria-hidden />{loggingOut ? '退出中…' : '退出登录'}
            </button>
          </div>
        </div>
      ) : (
        <div className={`${styles.subHead} ${styles.workspaceWide}`}>
          <button type="button" className={styles.backBtn} onClick={onBack}><ChevronLeft size={18} strokeWidth={1.6} aria-hidden />返回</button>
          <h2><Settings size={20} strokeWidth={1.6} aria-hidden />设置</h2>
        </div>
      )}
      {logoutError && <p className={`status error ${styles.workspaceWide}`} role="alert">{logoutError}</p>}

      <section className={`${styles.card} ${styles.workspaceWide} ${styles.appearanceBanner}`} aria-label="外观设置">
        <div className={styles.appearanceIntro}>
          <Monitor size={18} strokeWidth={1.6} aria-hidden />
          <div>
            <h2>外观</h2>
            <p className="muted small">选择工作台界面主题色，修改后立即生效。</p>
          </div>
        </div>
        <div className={styles.appearanceControl}>
          <ThemePicker />
        </div>
      </section>

      <div className={styles.workspaceWide}>
        <ModelDownloadPrioritySettings canEdit={canEditGuard} />
      </div>

      <div className={styles.workspaceWide}>
        <GpuOrderSettings
          canEdit={canEditGuard}
          onSaved={(specs) => {
            setOrderedSpecs(specs);
            onGpuOrderChange?.(specs);
          }}
        />
      </div>

      <div className={styles.workspaceWide}>
        <AllocationRetrySettings canEdit={canEditGuard} orderedSpecs={orderedSpecs} />
      </div>

      <div className={styles.workspaceWide}>
        <TelegramSettings canEdit={canEditGuard} />
      </div>

      <div className={styles.workspaceWide}>
        <ImgBedSettings canEdit={canEditGuard} />
      </div>

      <div className={styles.workspaceWide}>
        <LocalStorageGovernance
          canEdit={canEditGuard}
          projects={projects}
          onMutated={onLocalStorageMutated}
        />
      </div>

      <Card
        className={styles.workspaceWide}
        icon={<Plug size={17} strokeWidth={1.6} aria-hidden />}
        title="Google 账号"
        aside={settings?.offline_mode ? <span className="pill">离线模式</span> : oauthConfigured ? <span className="pill solid">应用已配置</span> : undefined}
      >
        <div id="google-account-directory"><AccountDirectory hideTitle balances={usage?.accounts} accounts={accounts} accountsLoaded={accountsLoaded} onAccountsChange={onAccountsChange} /></div>
        {!settings?.offline_mode && (
          <details id="google-oauth-config" className="foldable" open={oauthOpen} onToggle={(e) => setOauthOpen(e.currentTarget.open)}>
            <summary>Google Web OAuth 应用配置（Drive 必填 / Colab 实验性）</summary>
            <div className="foldContent">{oauthOpen && <GoogleOAuthSetup accounts={accountsLoaded ? accounts : undefined} onConfigured={() => setOauthConfigured(true)} />}</div>
          </details>
        )}
      </Card>

      {!desktop && (
        <div className={styles.workspaceWide}>
          <button className="button secondary big" type="button" disabled={loggingOut} onClick={() => void handleLogout()}>
            <LogOut size={17} strokeWidth={1.6} aria-hidden />{loggingOut ? '退出中…' : '退出登录'}
          </button>
        </div>
      )}
      {error && error !== logoutError && <p className={`status error ${styles.workspaceWide}`} role="alert">{error}</p>}
    </div>
  );
}
