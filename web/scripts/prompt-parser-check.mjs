import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import {
  containsMixedPrompt,
  extractLoras,
  parseMultiPrompts,
  stripLoraTags,
} from '../src/lib/prompt-parser.ts';
import {
  applyParamEdit,
  buildBatchSubmissions,
  inspectNativeBatchSchema,
  mapBatchSubmissionToNativeValues,
  remainingBatchEntries,
  resolveBatchItemParams,
} from '../src/lib/prompt-batch-params.ts';

// When a shot is partly queued, retry only the missing images and keep seed randomization.
const batch = [
  { batch_count: 1, randomize_seed: false },
  { batch_count: 3, randomize_seed: false },
  { batch_count: 2, randomize_seed: false },
];
const retry = remainingBatchEntries(batch, [{ item_index: 0 }, { item_index: 1 }]);
assert.deepEqual(retry, [
  { index: 1, batch_count: 2, randomize_seed: true },
  { index: 2, batch_count: 2, randomize_seed: false },
]);
assert.deepEqual(remainingBatchEntries(retry, [{ item_index: 0 }]), [
  { index: 0, batch_count: 1, randomize_seed: true },
  { index: 1, batch_count: 2, randomize_seed: false },
]);

// 1. 混排分镜稿（含 ### 关键帧 / **Prompt**: / 代码块 / 参数表 / <think> / 文末说明）
const mixedDoc = `<think>先规划四个镜头的光影节奏与景别变化</think>
前言废话忽略

### 关键帧：林间庭院 · 日落斜照

\`\`\`markdown
style_demo, 1girl, silver haired swordsman, standing beneath an old courtyard tree,
slanted sunlight through the leaves, <lora:painterly_v2:0.75>, <lora:unmounted_fx:0.6>
\`\`\`

### 负面提示词
\`\`\`markdown
lowres, blurry, bad anatomy, text, watermark
\`\`\`

**896x1280 | Steps 32 | CFG 3.2 | euler / simple**

**Prompt**:
\`\`\`
style_demo, 1girl, close-up portrait beneath autumn foliage, wind blowing silver hair
\`\`\`
**Negative Prompt**:
\`\`\`
lowres, blurry, modern elements
\`\`\`
**推荐尺寸**: \`896x1344\` | **Steps**: \`28\` | **CFG**: \`3.5\`

### 分镜 3：古树下 · 逆光回眸
**Prompt**:
\`\`\`
style_demo, 1girl, full body shot from low angle, dappled afternoon sunlight, dust motes
\`\`\`
**Negative Prompt**:
\`\`\`
lowres, cropped head, cropped feet
\`\`\`

## 参数

| 项 | 值 |
|---|---|
| 尺寸 | \`896x1280\` |
| Steps | 32 |
| CFG | 3.2 |
| Sampler、Scheduler | \`euler\`、\`simple\` |
| 流调度 | \`ModelSamplingAuraFlow\`（shift 5.0） |

## 备注

**光影与构图**是这张的核心，注意高对比度与丁达尔光束。`;

assert.equal(containsMixedPrompt(mixedDoc), true);
const parsed = parseMultiPrompts(mixedDoc);
assert.equal(parsed.length, 3, 'Should parse 3 distinct shots without duplicating ### 分镜 3 + **Prompt**:');
assert.equal(parsed[0].params.width, 896);
assert.equal(parsed[0].params.height, 1280);
assert.equal(parsed[0].params.steps, 32);
assert.equal(parsed[0].params.cfg, 3.2);
assert.equal(parsed[0].params.shift, 5.0, 'Global table shift should propagate');
assert.equal(parsed[0].params.sampler, 'euler');
assert.equal(parsed[0].params.scheduler, 'simple');
assert.equal(parsed[0].loras.length, 2);
assert.equal(parsed[1].params.height, 1344);
assert.equal(parsed[1].params.steps, 28);
assert.equal(parsed[1].params.cfg, 3.5);
assert.ok(!parsed[2].negative_prompt.includes('## 备注'));
assert.ok(!parsed[2].negative_prompt.includes('光影与构图'));
assert.ok(!parsed[0].prompt.includes('<think>'));

// 2. 未闭合 <think> 标签清洗
const unclosedThink = '### 分镜 1：雨夜\n**Prompt**:\n1girl in rain\n<think>模型中途截断的思考内容不应该出现在提示词里';
const parsedUnclosed = parseMultiPrompts(unclosedThink);
assert.equal(parsedUnclosed.length, 1);
assert.equal(parsedUnclosed[0].prompt, '1girl in rain');

// 3. 结构化 JSON 数组输入
const jsonStoryboard = JSON.stringify([
  { title: '镜头 A', prompt: 'sunrise over alpine lake', negative_prompt: 'blurry', width: 1280, height: 720, steps: 30, cfg: 4.0, sampler: 'dpm++ 2m', scheduler: 'karras' },
  { title: '镜头 B', positive: 'camp fire at twilight', negative: 'text', width: 1024, height: 1024, seed: 12345 },
]);
const parsedJson = parseMultiPrompts(jsonStoryboard);
assert.equal(parsedJson.length, 2);
assert.equal(parsedJson[0].title, '镜头 A');
assert.equal(parsedJson[0].params.sampler, 'dpmpp_2m');
assert.equal(parsedJson[0].params.scheduler, 'karras');
assert.equal(parsedJson[1].prompt, 'camp fire at twilight');
assert.equal(parsedJson[1].params.seed, 12345);

// 4. MOSS 坐标排版 JSON 豁免，不被误拆
const mossLayout = JSON.stringify({
  summary: { meta: ['poster'], canvas: 'single', caption: 'A dark fantasy scene shot in rim light.' },
  items: [{ label: 'text', caption: 'Title', text: 'NIGHT', bbox: [-300, -200, -180, 200] }],
  bbox_coord_space: 'abs_centralized',
  bbox_format: 'yxyx',
});
assert.equal(containsMixedPrompt(mossLayout), false);
assert.equal(parseMultiPrompts(mossLayout).length, 0);

// 5. LoRA 提取与默认剥离未匹配标签
const loras = extractLoras('1girl, <lora:painterly_v2:0.75>, forest, <lora:unknown_fx:0.5>');
assert.equal(loras.length, 2);
assert.equal(stripLoraTags('1girl, <lora:painterly_v2:0.75>, forest, <lora:unknown_fx:0.5>'), '1girl, forest');

// 6. 动态 NativeFormField Schema 桥接（sampler -> sampler_name, shift -> shift_9_shift, cfg -> guidance, LoRA 匹配 + 剥离）
const fakeFields = [
  { key: 'positive_prompt', node_id: '1', class_type: 'CLIPTextEncode', node_title: 'Positive', input_name: 'text', label: '正向提示词', kind: 'prompt_positive', default: '', section: 'prompt' },
  { key: 'negative_prompt', node_id: '2', class_type: 'CLIPTextEncode', node_title: 'Negative', input_name: 'text', label: '负向提示词', kind: 'prompt_negative', default: '', section: 'prompt' },
  { key: 'width', node_id: '3', class_type: 'EmptyLatentImage', node_title: 'Latent', input_name: 'width', label: '宽度', kind: 'int', default: 1024, section: 'size', min: 256, max: 2048, step: 16 },
  { key: 'height', node_id: '3', class_type: 'EmptyLatentImage', node_title: 'Latent', input_name: 'height', label: '高度', kind: 'int', default: 1024, section: 'size', min: 256, max: 2048, step: 16 },
  { key: 'steps', node_id: '4', class_type: 'KSampler', node_title: 'KSampler', input_name: 'steps', label: '步数', kind: 'int', default: 28, section: 'sampler' },
  { key: 'guidance', node_id: '5', class_type: 'FluxGuidance', node_title: 'FluxGuidance', input_name: 'guidance', label: '引导强度', kind: 'float', default: 3.5, section: 'sampler' },
  { key: 'shift_9_shift', node_id: '9', class_type: 'ModelSamplingAuraFlow', node_title: 'AuraFlow', input_name: 'shift', label: '采样偏移（Shift）', kind: 'float', default: 3.0, section: 'sampler' },
  { key: 'seed', node_id: '4', class_type: 'KSampler', node_title: 'KSampler', input_name: 'seed', label: '种子', kind: 'seed', default: 1, section: 'sampler' },
  { key: 'sampler_name', node_id: '4', class_type: 'KSampler', node_title: 'KSampler', input_name: 'sampler_name', label: '采样器', kind: 'select', default: 'euler', section: 'sampler', options: ['euler', 'er_sde'] },
  { key: 'scheduler', node_id: '4', class_type: 'KSampler', node_title: 'KSampler', input_name: 'scheduler', label: '调度器', kind: 'select', default: 'simple', section: 'sampler', options: ['simple', 'normal'] },
  { key: 'lora_7_strength', node_id: '7', class_type: 'LoraLoaderModelOnly', node_title: 'Painterly', input_name: 'strength_model', label: 'LoRA 权重 · painterly_v2', kind: 'float', default: 0.6, section: 'lora', min: -2, max: 3 },
];

const bridge = inspectNativeBatchSchema(fakeFields, { width: 1024, height: 1024, steps: 28, guidance: 3.5, shift_9_shift: 3.0 });
assert.equal(bridge.cfgField?.key, 'guidance');
assert.equal(bridge.shiftField?.key, 'shift_9_shift');
assert.equal(bridge.baseParams.shift, 3.0);

const subs = buildBatchSubmissions(parsed, { baseParams: bridge.baseParams, countPerItem: 2, hasShift: true });
const mapped0 = mapBatchSubmissionToNativeValues(subs[0], bridge, {
  baseFormValues: { width: 1024, height: 1024 },
  defaultRandomizeSeed: true,
  stripUnmatchedLoras: true,
  stripLoraFn: stripLoraTags,
});
assert.equal(mapped0.values.width, 896);
assert.equal(mapped0.values.height, 1280);
assert.equal(mapped0.values.guidance, 3.2);
assert.equal(mapped0.values.shift_9_shift, 5.0);
assert.equal(mapped0.values.sampler_name, 'euler');
assert.equal(mapped0.values.scheduler, 'simple');
assert.equal(mapped0.values.lora_7_strength, 0.75);
assert.equal(mapped0.matchedLoras.length, 1);
assert.equal(mapped0.unmatchedLoras.length, 1);
assert.ok(!String(mapped0.values.positive_prompt).includes('<lora:'), 'Default stripUnmatchedLoras=true should strip all lora tags');

// 保留未匹配 LoRA 开关测试
const mappedKeep = mapBatchSubmissionToNativeValues(subs[0], bridge, {
  baseFormValues: { width: 1024, height: 1024 },
  defaultRandomizeSeed: true,
  stripUnmatchedLoras: false,
  stripLoraFn: stripLoraTags,
});
assert.ok(!String(mappedKeep.values.positive_prompt).includes('<lora:painterly_v2'), 'Matched LoRA tag should still be stripped');
assert.ok(String(mappedKeep.values.positive_prompt).includes('<lora:unmounted_fx:0.6>'), 'Unmatched LoRA kept when stripUnmatchedLoras=false');

// 7. 双作用域参数覆写（scope: all 清除单条覆写，scope: current 只改当前条）
const edit1 = applyParamEdit({ scope: 'current', index: 1, key: 'steps', value: 40, globalOverrides: {}, itemOverrides: {} });
assert.equal(resolveBatchItemParams(bridge.baseParams, parsed[1].params, edit1.globalOverrides, edit1.itemOverrides[1]).effective.steps, 40);
const edit2 = applyParamEdit({ scope: 'all', index: 0, key: 'steps', value: 36, ...edit1 });
assert.equal(edit2.itemOverrides[1], undefined, 'Global override should clear per-item override on same key');
assert.equal(resolveBatchItemParams(bridge.baseParams, parsed[1].params, edit2.globalOverrides, edit2.itemOverrides[1]).effective.steps, 36);

// 8. 确认已彻底清理残留个人化过滤词
const parserSource = readFileSync('src/lib/prompt-parser.ts', 'utf8');
for (const forbidden of ['蚂蚁', '单脚吊起', '她直接高潮']) {
  assert.ok(!parserSource.includes(forbidden), `prompt-parser.ts must not contain personal filter word: ${forbidden}`);
}

console.log('prompt-parser & batch-params contract checks passed');
