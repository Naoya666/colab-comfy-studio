import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { join } from 'node:path';

const webRoot = fileURLToPath(new URL('..', import.meta.url));
const read = (rel) => readFileSync(join(webRoot, rel), 'utf8');

test('SettingsPage organizes settings into categorized lazy-mounted sections with responsive nav', () => {
  const settings = read('src/pages/SettingsPage.tsx');
  const app = read('src/App.tsx');
  const instanceCenter = read('src/components/InstanceCenter.tsx');
  const gpuCss = read('src/gpu.module.css');

  for (const section of ['accounts', 'compute', 'integrations', 'storage', 'general']) {
    assert.match(settings, new RegExp(`id:\\s*'${section}'`));
    assert.match(settings, new RegExp(`activeSection === '${section}'`));
  }

  assert.match(settings, /aria-label="设置分类"/);
  assert.match(settings, /styles\.settingsShell/);
  assert.match(settings, /styles\.settingsNavWrap/);
  assert.match(settings, /compact=\{!desktop\}/);

  assert.match(app, /section=\{settingsSection\}/);
  assert.match(app, /onSectionChange=\{setSettingsSection\}/);
  assert.match(app, /onOpenAccounts=\{\(\) => \{\s*setSettingsSection\('accounts'\);\s*navigate\('设置'\);/);
  assert.match(app, /onOpenSettings=\{\(\) => \{\s*setSettingsSection\('accounts'\);\s*navigate\('设置'\);/);
  assert.match(instanceCenter, /href="#\/settings\/accounts"/);

  assert.match(gpuCss, /\.settingsShell\s*\{/);
  assert.match(gpuCss, /\.settingsNavWrap\s*\{[\s\S]*position:\s*sticky/);
  assert.match(gpuCss, /\.settingsNav\s*\{[\s\S]*overflow-x:\s*auto/);
  assert.match(gpuCss, /@media\s*\(min-width:\s*1000px\)[\s\S]*\.settingsShell\s*\{[\s\S]*grid-template-columns:\s*224px minmax\(0, 1fr\)/);
});

test('TelegramSettings and LocalStorageGovernance collapse long detail blocks when compact on mobile', () => {
  const telegram = read('src/components/TelegramSettings.tsx');
  const storage = read('src/components/LocalStorageGovernance.tsx');

  assert.match(telegram, /compact = false/);
  assert.match(telegram, /useState\(!compact\)/);
  assert.match(telegram, /通知事件订阅/);

  assert.match(storage, /compact = false/);
  assert.match(storage, /const \[categoriesOpen, setCategoriesOpen\] = useState\(!compact\)/);
  assert.match(storage, /const \[dbOpen, setDbOpen\] = useState\(!compact\)/);
  assert.match(storage, /空间分类明细/);
  assert.match(storage, /数据库维护与快照/);
});

test('SettingsPage preserves visited sections, stabilizes GpuOrderSettings onSaved, and fixes ImgBed copy', () => {
  const settings = read('src/pages/SettingsPage.tsx');
  const gpuOrder = read('src/components/GpuOrderSettings.tsx');
  const imgbed = read('src/components/ImgBedSettings.tsx');

  assert.match(settings, /visitedSections/);
  assert.match(settings, /handleGpuOrderSaved\s*=\s*useCallback/);
  assert.match(gpuOrder, /onSavedRef\s*=\s*useRef\(onSaved\)/);
  assert.doesNotMatch(imgbed, /在下方「安全空间清理」/);
});

test('SettingsPage uses centered desktop max-width with frameless left nav and AccountDirectory styles archived accounts cleanly', () => {
  const settings = read('src/pages/SettingsPage.tsx');
  const gpuCss = read('src/gpu.module.css');
  const accounts = read('src/components/AccountDirectory.tsx');
  const v020Css = read('src/components/v020.module.css');

  assert.match(settings, /styles\.settingsPage/);
  assert.match(settings, /styles\.settingsSectionHead/);
  assert.match(settings, /styles\.settingsGroupCard/);
  assert.match(settings, /styles\.settingsRow/);
  assert.doesNotMatch(settings, /styles\.titleActions[\s\S]*退出登录/);

  assert.match(gpuCss, /@media\s*\(min-width:\s*1000px\)[\s\S]*\.settingsPage\s*\{[\s\S]*max-width:\s*1120px/);
  assert.match(gpuCss, /@media\s*\(min-width:\s*1000px\)[\s\S]*\.settingsNavWrap\s*\{[\s\S]*border:\s*0[\s\S]*background:\s*transparent/);

  assert.doesNotMatch(accounts, /<details className="fold">/);
  assert.match(accounts, /<details className=\{`foldable \$\{styles\.archivedFold\}`\}>/);
  assert.match(accounts, /styles\.archivedRow/);
  assert.match(accounts, /styles\.archivedRestoreBtn/);
  assert.match(v020Css, /\.archivedRestoreBtn\s*\{[\s\S]*flex:\s*none/);
});
