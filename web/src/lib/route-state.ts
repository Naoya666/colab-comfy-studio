export type MainTab = '原生 ComfyUI' | '资产' | '作品' | '提示词' | '任务' | '算力' | '设置';
export type AssetsSubTab = 'workflows' | 'models';
export type ComputeSubTab = 'instances' | 'billing' | 'guard';
export type SettingsSection = 'accounts' | 'compute' | 'integrations' | 'storage' | 'general';

export const ASSETS_SUB_TABS: readonly AssetsSubTab[] = [
  'workflows',
  'models',
] as const;

const ASSETS_SUB_TAB_SET = new Set<string>(ASSETS_SUB_TABS);

export function isAssetsSubTab(value: string | null | undefined): value is AssetsSubTab {
  return Boolean(value && ASSETS_SUB_TAB_SET.has(value));
}

export const COMPUTE_SUB_TABS: readonly ComputeSubTab[] = [
  'instances',
  'billing',
  'guard',
] as const;

const COMPUTE_SUB_TAB_SET = new Set<string>(COMPUTE_SUB_TABS);

export function isComputeSubTab(value: string | null | undefined): value is ComputeSubTab {
  return Boolean(value && COMPUTE_SUB_TAB_SET.has(value));
}

export const SETTINGS_SECTIONS: readonly SettingsSection[] = [
  'accounts',
  'compute',
  'integrations',
  'storage',
  'general',
] as const;

const SETTINGS_SECTION_SET = new Set<string>(SETTINGS_SECTIONS);

export function isSettingsSection(value: string | null | undefined): value is SettingsSection {
  return Boolean(value && SETTINGS_SECTION_SET.has(value));
}

export interface RouteState {
  tab: MainTab;
  assetsSubTab: AssetsSubTab;
  computeSubTab: ComputeSubTab;
  settingsSection: SettingsSection;
  jobId: string;
  assetId: string;
}

const SLUG_TO_TAB: Record<string, MainTab> = {
  native: '原生 ComfyUI',
  assets: '资产',
  workflows: '资产',
  models: '资产',
  gallery: '作品',
  prompts: '提示词',
  reverse: '提示词',
  create: '提示词',
  tasks: '任务',
  jobs: '任务',
  compute: '算力',
  settings: '设置',
};

const TAB_TO_SLUG: Record<MainTab, string> = {
  '原生 ComfyUI': 'native',
  资产: 'assets',
  作品: 'gallery',
  提示词: 'prompts',
  任务: 'tasks',
  算力: 'compute',
  设置: 'settings',
};

export function parseHashRoute(hash: string): RouteState {
  const cleaned = (hash || '').replace(/^#\/?/, '');
  const [rawPath, rawQuery = ''] = cleaned.split('?');
  const [slug = '', sub = ''] = rawPath.split('/').filter(Boolean);
  const params = new URLSearchParams(rawQuery);

  const tab: MainTab = SLUG_TO_TAB[slug] || '原生 ComfyUI';
  let assetsSubTab: AssetsSubTab = 'workflows';
  if (tab === '资产') {
    if (slug === 'models') {
      assetsSubTab = 'models';
    } else if (slug === 'workflows') {
      assetsSubTab = 'workflows';
    } else {
      const candidate = sub || params.get('sub') || '';
      if (isAssetsSubTab(candidate)) {
        assetsSubTab = candidate;
      }
    }
  }
  let computeSubTab: ComputeSubTab = 'instances';
  if (tab === '算力') {
    const candidate = sub || params.get('sub') || '';
    if (isComputeSubTab(candidate)) {
      computeSubTab = candidate;
    }
  }
  let settingsSection: SettingsSection = 'accounts';
  if (tab === '设置') {
    const candidate = sub || params.get('section') || '';
    if (isSettingsSection(candidate)) {
      settingsSection = candidate;
    }
  }
  const jobId = tab === '任务' ? params.get('job') || '' : '';
  const assetId = tab === '作品' ? params.get('asset') || '' : '';

  return { tab, assetsSubTab, computeSubTab, settingsSection, jobId, assetId };
}

export function formatHashRoute(state: RouteState): string {
  const slug = TAB_TO_SLUG[state.tab] || 'native';
  const params = new URLSearchParams();
  let path = slug;
  if (state.tab === '资产') {
    path = state.assetsSubTab === 'models' ? 'assets/models' : 'assets/workflows';
  }
  if (state.tab === '算力' && state.computeSubTab && state.computeSubTab !== 'instances') {
    path = `compute/${state.computeSubTab}`;
  }
  if (state.tab === '设置' && state.settingsSection && state.settingsSection !== 'accounts') {
    path = `settings/${state.settingsSection}`;
  }
  if (state.tab === '任务' && state.jobId) {
    params.set('job', state.jobId);
  }
  if (state.tab === '作品' && state.assetId) {
    params.set('asset', state.assetId);
  }
  const query = params.toString();
  return `#/${path}${query ? `?${query}` : ''}`;
}
