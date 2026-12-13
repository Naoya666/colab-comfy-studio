export type MainTab = '创作' | '原生 ComfyUI' | '资产' | '作品' | '炼丹' | '监控' | '设置';
export type AssetsSubTab = 'workflows' | 'models';
export type TrainSubTab = 'datasets' | 'runs' | 'fizgig';
export type ComputeSubTab = 'instances' | 'tasks' | 'billing' | 'guard';
export type SettingsSection = 'accounts' | 'compute' | 'integrations' | 'storage' | 'general';
export type StorageTab = 'drive' | 'local';
export type StorageFocus = 'models' | 'outputs' | 'trash' | 'misc';

export const STORAGE_TABS: readonly StorageTab[] = ['drive', 'local'] as const;
const STORAGE_TAB_SET = new Set<string>(STORAGE_TABS);
export function isStorageTab(value: string | null | undefined): value is StorageTab {
  return Boolean(value && STORAGE_TAB_SET.has(value));
}

export const STORAGE_FOCUSES: readonly StorageFocus[] = ['models', 'outputs', 'trash', 'misc'] as const;
const STORAGE_FOCUS_SET = new Set<string>(STORAGE_FOCUSES);
export function isStorageFocus(value: string | null | undefined): value is StorageFocus {
  return Boolean(value && STORAGE_FOCUS_SET.has(value));
}

export const ASSETS_SUB_TABS: readonly AssetsSubTab[] = [
  'workflows',
  'models',
] as const;

const ASSETS_SUB_TAB_SET = new Set<string>(ASSETS_SUB_TABS);

export function isAssetsSubTab(value: string | null | undefined): value is AssetsSubTab {
  return Boolean(value && ASSETS_SUB_TAB_SET.has(value));
}

export const TRAIN_SUB_TABS: readonly TrainSubTab[] = [
  'datasets',
  'runs',
  'fizgig',
] as const;

const TRAIN_SUB_TAB_SET = new Set<string>(TRAIN_SUB_TABS);

export function isTrainSubTab(value: string | null | undefined): value is TrainSubTab {
  return Boolean(value && TRAIN_SUB_TAB_SET.has(value));
}

export const COMPUTE_SUB_TABS: readonly ComputeSubTab[] = [
  'instances',
  'tasks',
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
  trainSubTab?: TrainSubTab;
  trainDatasetId?: string;
  trainRunId?: string;
  computeSubTab: ComputeSubTab;
  settingsSection: SettingsSection;
  storageTab?: StorageTab;
  storageFocus?: StorageFocus;
  jobId: string;
  instanceId?: string;
  assetId: string;
  galleryPage: number;
}

const SLUG_TO_TAB: Record<string, MainTab> = {
  create: '创作',
  prompts: '创作',
  reverse: '创作',
  native: '原生 ComfyUI',
  assets: '资产',
  workflows: '资产',
  models: '资产',
  gallery: '作品',
  train: '炼丹',
  monitor: '监控',
  tasks: '监控',
  jobs: '监控',
  compute: '监控',
  settings: '设置',
};

const TAB_TO_SLUG: Record<MainTab, string> = {
  创作: 'create',
  '原生 ComfyUI': 'native',
  资产: 'assets',
  作品: 'gallery',
  炼丹: 'train',
  监控: 'monitor',
  设置: 'settings',
};

export function parseHashRoute(hash: string): RouteState {
  const cleaned = (hash || '').replace(/^#\/?/, '');
  const [rawPath, rawQuery = ''] = cleaned.split('?');
  const [slug = '', sub = ''] = rawPath.split('/').filter(Boolean);
  const params = new URLSearchParams(rawQuery);

  const tab: MainTab = SLUG_TO_TAB[slug] || '创作';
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
  if (tab === '监控') {
    if (slug === 'tasks' || slug === 'jobs') {
      computeSubTab = 'tasks';
    } else {
      const candidate = sub || params.get('sub') || '';
      if (candidate === 'jobs') {
        computeSubTab = 'tasks';
      } else if (isComputeSubTab(candidate)) {
        computeSubTab = candidate;
      } else if (params.get('job')) {
        computeSubTab = 'tasks';
      }
    }
  }
  let settingsSection: SettingsSection = 'accounts';
  let storageTab: StorageTab | undefined;
  let storageFocus: StorageFocus | undefined;
  if (tab === '设置') {
    const candidate = sub || params.get('section') || '';
    if (isSettingsSection(candidate)) {
      settingsSection = candidate;
    }
    if (settingsSection === 'storage') {
      const rawTab = params.get('tab');
      const rawFocus = params.get('focus');
      if (isStorageTab(rawTab)) {
        storageTab = rawTab;
      }
      if (isStorageFocus(rawFocus)) {
        storageFocus = rawFocus;
      }
    }
  }
  const jobId = tab === '监控' && computeSubTab === 'tasks' ? params.get('job') || '' : '';
  const instanceId = tab === '监控' && computeSubTab === 'instances' ? params.get('instance') || '' : '';
  const assetId = tab === '作品' ? params.get('asset') || '' : '';
  let galleryPage = 1;
  if (tab === '作品') {
    const rawPage = params.get('page');
    if (rawPage && /^\d+$/.test(rawPage)) {
      const parsedPage = Number.parseInt(rawPage, 10);
      if (Number.isSafeInteger(parsedPage) && parsedPage >= 1) {
        galleryPage = parsedPage;
      }
    }
  }

  let trainSubTab: TrainSubTab = 'datasets';
  let trainDatasetId = '';
  let trainRunId = '';
  if (tab === '炼丹') {
    const candidate = sub || params.get('sub') || '';
    if (isTrainSubTab(candidate)) {
      trainSubTab = candidate;
    }
    if (trainSubTab === 'datasets') {
      trainDatasetId = params.get('dataset') || '';
    } else if (trainSubTab === 'runs') {
      trainRunId = params.get('run') || '';
    }
  }
  const parsed: RouteState = { tab, assetsSubTab, computeSubTab, settingsSection, jobId, assetId, galleryPage };
  if (instanceId) parsed.instanceId = instanceId;
  if (tab === '炼丹') {
    parsed.trainSubTab = trainSubTab;
    if (trainDatasetId) parsed.trainDatasetId = trainDatasetId;
    if (trainRunId) parsed.trainRunId = trainRunId;
  }
  if (storageTab) parsed.storageTab = storageTab;
  if (storageFocus) parsed.storageFocus = storageFocus;
  return parsed;
}

export function formatHashRoute(state: Omit<RouteState, 'galleryPage'> & { galleryPage?: number }): string {
  const slug = TAB_TO_SLUG[state.tab] || 'create';
  const params = new URLSearchParams();
  let path = slug;
  if (state.tab === '资产') {
    path = state.assetsSubTab === 'models' ? 'assets/models' : 'assets/workflows';
  }
  if (state.tab === '炼丹') {
    const sub = state.trainSubTab && isTrainSubTab(state.trainSubTab) ? state.trainSubTab : 'datasets';
    path = `train/${sub}`;
    if (sub === 'datasets' && state.trainDatasetId) {
      params.set('dataset', state.trainDatasetId);
    } else if (sub === 'runs' && state.trainRunId) {
      params.set('run', state.trainRunId);
    }
  }
  if (state.tab === '监控' && state.computeSubTab && state.computeSubTab !== 'instances') {
    path = `monitor/${state.computeSubTab}`;
  }
  if (state.tab === '设置' && state.settingsSection && state.settingsSection !== 'accounts') {
    path = `settings/${state.settingsSection}`;
  }
  if (state.tab === '设置' && state.settingsSection === 'storage') {
    if (state.storageTab === 'local') {
      params.set('tab', 'local');
    } else if (state.storageFocus) {
      params.set('tab', state.storageTab || 'drive');
      params.set('focus', state.storageFocus);
    }
  }
  if (state.tab === '监控' && state.computeSubTab === 'tasks' && state.jobId) {
    params.set('job', state.jobId);
  }
  if (state.tab === '监控' && state.computeSubTab === 'instances' && state.instanceId) {
    params.set('instance', state.instanceId);
  }
  if (state.tab === '作品') {
    if (state.galleryPage && state.galleryPage > 1) {
      params.set('page', String(Math.floor(state.galleryPage)));
    }
    if (state.assetId) {
      params.set('asset', state.assetId);
    }
  }
  const query = params.toString();
  return `#/${path}${query ? `?${query}` : ''}`;
}
