import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { join } from 'node:path';

const webRoot = fileURLToPath(new URL('..', import.meta.url));
const read = (rel) => readFileSync(join(webRoot, rel), 'utf8');

test('LlmApiSettings is wired into SettingsPage integrations section with separated models/test actions', () => {
  const settings = read('src/pages/SettingsPage.tsx');
  const llmSettings = read('src/components/LlmApiSettings.tsx');

  assert.match(settings, /import \{ LlmApiSettings \} from '\.\.\/components\/LlmApiSettings'/);
  assert.match(settings, /<LlmApiSettings canEdit=\{canEditGuard\} \/>/);

  assert.match(llmSettings, /拉取模型列表/);
  assert.match(llmSettings, /测试当前模型/);
  assert.match(llmSettings, /clear_api_key/);
  assert.match(llmSettings, /LLM 渠道|OpenAI 兼容渠道/);
  assert.match(llmSettings, /1344px/);
});

test('CreatePage, CreateResults, GalleryViewer, and WorkflowMetadataEditor integrate LLM assistant cleanly', () => {
  const createPage = read('src/pages/CreatePage.tsx');
  const createResults = read('src/components/CreateResults.tsx');
  const viewer = read('src/components/GalleryViewer.tsx');
  const wfEditor = read('src/components/WorkflowMetadataEditor.tsx');
  const drawer = read('src/components/LlmPromptAssistantDrawer.tsx');
  const presetEditor = read('src/components/LlmPresetEditorModal.tsx');

  assert.match(createPage, /AI 助手/);
  assert.match(createPage, /<LlmPromptAssistantDrawer/);
  assert.match(createResults, /发给提示词助手/);
  assert.match(viewer, /发给提示词助手/);
  assert.match(wfEditor, /llm_prompt_notes/);

  // Drawer target confirmation, follow-up drafts, and SSE replay
  assert.match(drawer, /expected_provider_id/);
  assert.match(drawer, /expected_provider_version/);
  assert.match(drawer, /expected_target/);
  assert.match(drawer, /expected_model/);
  assert.match(drawer, /draft_positive/);
  assert.match(drawer, /基于此结果微调/);
  assert.match(drawer, /subscribeLlmGenerationStream/);

  // Preset editor supports SillyTavern-style blocks, Dry-Run, Import/Export
  assert.match(presetEditor, /Dry-Run 预览/);
  assert.match(presetEditor, /导入 JSON/);
  assert.match(presetEditor, /导出 JSON/);
  assert.match(presetEditor, /复制为自定义魔改/);
});

test('ImageReverseModal adds LLM Vision API source with 1344px cap notice, thinking and usage display', () => {
  const modal = read('src/components/ImageReverseModal.tsx');

  assert.match(modal, /LLM 视觉 API（免 GPU）/);
  assert.match(modal, /llm-api-vision/);
  assert.match(modal, /反推输入最高/);
  assert.match(modal, /expected_provider_version/);
  assert.match(modal, /思考过程/);
  assert.match(modal, /Token 用量/);
});

test('JobsPage adds dedicated prompts tab and LocalStorageGovernance includes llm_thumbs and llm_history', () => {
  const jobs = read('src/pages/JobsPage.tsx');
  const storage = read('src/components/LocalStorageGovernance.tsx');

  assert.match(jobs, /\['prompts',\s*'提示词'\]/);
  assert.match(jobs, /listLlmGenerations/);
  assert.match(jobs, /clearLlmGenerations/);

  assert.match(storage, /llm_thumbs:/);
  assert.match(storage, /llm_history:/);
  assert.match(storage, /清理助手缩略图/);
  assert.match(storage, /清理提示词历史/);
});
