import assert from 'node:assert/strict';
import test from 'node:test';
import { deflateSync } from 'node:zlib';
import { fileURLToPath } from 'node:url';
import { build } from 'esbuild';

const bundled = await build({
  stdin: {
    contents: `
      export {
        extractPng,
        extractPlainComfyWorkflow,
        crc32,
      } from './src/lib/png-workflow.ts';
      export {
        summarizeExtractedWorkflow,
        formatCompactBytes,
      } from './src/lib/workflow-summary.ts';
    `,
    resolveDir: fileURLToPath(new URL('..', import.meta.url)),
    sourcefile: 'workflow-summary-test-entry.ts',
    loader: 'ts',
  },
  bundle: true,
  format: 'esm',
  write: false,
  platform: 'node',
  logLevel: 'silent',
});

const {
  extractPng,
  extractPlainComfyWorkflow,
  crc32,
  summarizeExtractedWorkflow,
  formatCompactBytes,
} = await import('data:text/javascript;base64,' + Buffer.from(bundled.outputFiles[0].text).toString('base64'));

function chunk(kind, payload) {
  const data = Buffer.concat([Buffer.from(kind), payload]);
  const n = Buffer.alloc(4);
  const crc = Buffer.alloc(4);
  n.writeUInt32BE(payload.length);
  crc.writeUInt32BE(crc32(data));
  return Buffer.concat([n, data, crc]);
}

function textChunk(key, value) {
  const data = Buffer.from(typeof value === 'string' ? value : JSON.stringify(value));
  return chunk('tEXt', Buffer.concat([Buffer.from(key + '\0'), data]));
}

function makePng(width, height, ...texts) {
  const head = Buffer.alloc(13);
  head.writeUInt32BE(width, 0);
  head.writeUInt32BE(height, 4);
  head[8] = 8;
  head[9] = 2;
  return Buffer.concat([
    Buffer.from('\x89PNG\r\n\x1a\n', 'latin1'),
    chunk('IHDR', head),
    ...texts,
    chunk('IDAT', deflateSync(Buffer.from([0, 0, 0, 0]))),
    chunk('IEND', Buffer.alloc(0)),
  ]);
}

test('extractPng records dimensions/file_size and supports allowParametersOnly for A1111 PNGs', async () => {
  const a1111Params = [
    'masterpiece, best quality, 1girl, <lora:detail_tweaker:0.65>, <lora:zero_lora:0>',
    'Negative prompt: lowres, bad anatomy, watermark',
    'Steps: 28, Sampler: DPM++ 2M, Schedule type: Karras, CFG scale: 6.5, Seed: 424242, Size: 832x1216, Model: animagineXL_v31, VAE: sdxl_vae.safetensors, Denoising strength: 0.45, Lora hashes: "detail_tweaker: abc123, zero_lora: def456"',
  ].join('\n');

  const pngBytes = makePng(832, 1216, textChunk('parameters', a1111Params));

  // Default behavior still rejects A1111-only PNGs
  await assert.rejects(extractPng(pngBytes), /A1111/);

  // Preview mode succeeds and parses full A1111 summary
  const extracted = await extractPng(pngBytes, { allowParametersOnly: true });
  assert.equal(extracted.image_width, 832);
  assert.equal(extracted.image_height, 1216);
  assert.equal(extracted.file_size, pngBytes.length);
  assert.equal(extracted.parameters, a1111Params);

  const summary = summarizeExtractedWorkflow(extracted);
  assert.equal(summary.kind, 'a1111');
  assert.equal(summary.positivePrompts[0].text, 'masterpiece, best quality, 1girl, <lora:detail_tweaker:0.65>, <lora:zero_lora:0>');
  assert.equal(summary.negativePrompts[0].text, 'lowres, bad anatomy, watermark');

  const modelNames = summary.models.map((m) => `${m.roleLabel}:${m.name}:${m.strength ?? ''}:${Boolean(m.inactive)}`);
  assert.ok(modelNames.includes('底模:animagineXL_v31::false'));
  assert.ok(modelNames.includes('LoRA:detail_tweaker:0.65:false'));
  assert.ok(modelNames.includes('LoRA:zero_lora:0:true'));
  assert.ok(modelNames.includes('VAE:sdxl_vae.safetensors::false'));

  const paramMap = Object.fromEntries(summary.params.map((p) => [p.key, p.value]));
  assert.equal(paramMap.size, '832×1216');
  assert.equal(paramMap.steps, '28');
  assert.equal(paramMap.cfg, '6.5');
  assert.equal(paramMap.sampler, 'DPM++ 2M');
  assert.equal(paramMap.scheduler, 'Karras');
  assert.equal(paramMap.seed, '424242');
  assert.equal(paramMap.denoise, '0.45');
});

test('summarizeExtractedWorkflow handles MOSS/Flux switch graph, linked GetImageSize fallback, and zero-weight LoRAs', async () => {
  const prompt = {
    '1': { class_type: 'PrimitiveBoolean', inputs: { value: true } },
    '2': { class_type: 'UNETLoader', inputs: { unet_name: 'moss_image_sft_int8_convrot.safetensors', weight_dtype: 'default' } },
    '3': { class_type: 'LoraLoaderModelOnly', inputs: { model: ['2', 0], lora_name: 'mossNai.safetensors', strength_model: 0.45 } },
    '4': { class_type: 'LoraLoaderModelOnly', inputs: { model: ['3', 0], lora_name: 'NAI2.safetensors', strength_model: 0.55 } },
    '5': { class_type: 'LoraLoaderModelOnly', inputs: { model: ['4', 0], lora_name: 'moss_edit_lora.safetensors', strength_model: 0 } },
    '6': { class_type: 'LoraLoaderModelOnly', inputs: { model: ['5', 0], lora_name: 'moss_edit_lora.safetensors', strength_model: 1 } },
    '7': { class_type: 'CLIPLoader', inputs: { clip_name: 'qwen3.5_9b_int8_convrot.safetensors', type: 'flux' } },
    '8': { class_type: 'VAELoader', inputs: { vae_name: 'flux2-vae_small.safetensors' } },
    '9': { class_type: 'TextEncodeMOSSImageEdit', inputs: { clip: ['7', 0], prompt: 'Sylvia Nocturne, 1girl, solo, pure-blood high elf' } },
    '10': { class_type: 'CLIPTextEncode', inputs: { clip: ['7', 0], text: 'unused fallback positive' } },
    '11': { class_type: 'ComfySwitchNode', inputs: { switch: ['1', 0], on_true: ['9', 0], on_false: ['10', 0] } },
    '12': { class_type: 'GetImageSize', inputs: { image: ['20', 0] } },
    '13': { class_type: 'EmptyFlux2LatentImage', inputs: { width: ['12', 0], height: ['12', 1], batch_size: 1 } },
    '14': { class_type: 'CLIPTextEncode', inputs: { clip: ['7', 0], text: 'low resolution, worst quality, watermark' } },
    '15': {
      class_type: 'KSampler',
      inputs: {
        model: ['6', 0],
        positive: ['11', 0],
        negative: ['14', 0],
        latent_image: ['13', 0],
        seed: 1043892092007690,
        steps: 25,
        cfg: 2.5,
        sampler_name: 'er_sde',
        scheduler: 'simple',
        denoise: 1,
      },
    },
  };

  const visual = {
    nodes: Object.entries(prompt).map(([id, n]) => ({ id: Number(id), type: n.class_type })),
    links: [],
  };

  const pngBytes = makePng(1024, 1024, textChunk('workflow', visual), textChunk('prompt', prompt));
  const extracted = await extractPng(pngBytes, { allowParametersOnly: true });
  const summary = summarizeExtractedWorkflow(extracted);

  assert.equal(summary.kind, 'comfyui');
  assert.equal(summary.nodeCount, 15);
  assert.equal(summary.imageWidth, 1024);
  assert.equal(summary.imageHeight, 1024);

  // Positive prompt follows ComfySwitchNode true branch -> TextEncodeMOSSImageEdit (not node 10!)
  assert.deepEqual(summary.positivePrompts.map((p) => p.text), [
    'Sylvia Nocturne, 1girl, solo, pure-blood high elf',
  ]);
  assert.deepEqual(summary.negativePrompts.map((p) => p.text), [
    'low resolution, worst quality, watermark',
  ]);

  // Linked GetImageSize width/height must NOT render "12,0x12,1"; must cleanly fall back to PNG 1024×1024!
  const sizeParam = summary.params.find((p) => p.key === 'size');
  assert.equal(sizeParam?.value, '1024×1024');
  assert.equal(sizeParam?.note, '原图尺寸');

  const paramMap = Object.fromEntries(summary.params.map((p) => [p.key, p.value]));
  assert.equal(paramMap.steps, '25');
  assert.equal(paramMap.cfg, '2.5');
  assert.equal(paramMap.sampler, 'er_sde');
  assert.equal(paramMap.scheduler, 'simple');
  assert.equal(paramMap.seed, '1043892092007690');
  assert.equal(paramMap.denoise, undefined); // denoise=1 omitted

  // Models are categorized cleanly and zero-weight LoRA is marked inactive
  assert.equal(summary.models[0].roleLabel, '底模');
  assert.equal(summary.models[0].name, 'moss_image_sft_int8_convrot.safetensors');
  const inactiveEditLora = summary.models.find((m) => m.name === 'moss_edit_lora.safetensors' && m.strength === 0);
  const activeEditLora = summary.models.find((m) => m.name === 'moss_edit_lora.safetensors' && m.strength === 1);
  assert.equal(inactiveEditLora?.inactive, true);
  assert.equal(activeEditLora?.inactive, false);
  assert.ok(summary.models.some((m) => m.role === 'vae' && m.name === 'flux2-vae_small.safetensors'));
  assert.ok(summary.models.some((m) => m.role === 'clip' && m.name === 'qwen3.5_9b_int8_convrot.safetensors'));
});

test('extractPlainComfyWorkflow and visual-only workflow summarize models, params, and linked prompts', () => {
  const visualOnly = {
    nodes: [
      { id: 1, type: 'CheckpointLoaderSimple', widgets_values: ['sdxl_base.safetensors'] },
      {
        id: 2,
        type: 'Power Lora Loader (rgthree)',
        widgets_values: [
          null,
          { on: true, lora: 'style_a.safetensors', strength: 0.8 },
          { on: false, lora: 'disabled_b.safetensors', strength: 0.5 },
        ],
      },
      { id: 3, type: 'CLIPTextEncode', title: 'Positive Prompt', widgets_values: ['cinematic cyberpunk city'] },
      { id: 4, type: 'CLIPTextEncode', title: 'Negative Prompt', widgets_values: ['blurry, deformed'] },
      { id: 5, type: 'EmptyLatentImage', widgets_values: [1024, 768, 1] },
      {
        id: 6,
        type: 'KSampler',
        inputs: [
          { name: 'positive', link: 10 },
          { name: 'negative', link: 11 },
        ],
        widgets_values: [98765, 'fixed', 30, 7, 'euler', 'normal', 0.85],
      },
    ],
    links: [
      [10, 3, 0, 6, 0, 'CONDITIONING'],
      [11, 4, 0, 6, 1, 'CONDITIONING'],
    ],
  };

  const extracted = extractPlainComfyWorkflow(visualOnly, { fileSize: 15360 });
  assert.equal(extracted.node_count, 6);
  assert.equal(extracted.file_size, 15360);
  assert.equal(formatCompactBytes(extracted.file_size), '15.0 KB');

  const summary = summarizeExtractedWorkflow(extracted);
  assert.equal(summary.kindLabel, 'ComfyUI 可视化工作流');
  assert.deepEqual(summary.positivePrompts.map((p) => p.text), ['cinematic cyberpunk city']);
  assert.deepEqual(summary.negativePrompts.map((p) => p.text), ['blurry, deformed']);

  const paramMap = Object.fromEntries(summary.params.map((p) => [p.key, p.value]));
  assert.equal(paramMap.size, '1024×768');
  assert.equal(paramMap.steps, '30');
  assert.equal(paramMap.cfg, '7');
  assert.equal(paramMap.sampler, 'euler');
  assert.equal(paramMap.scheduler, 'normal');
  assert.equal(paramMap.seed, '98765');
  assert.equal(paramMap.denoise, '0.85');

  const activeLora = summary.models.find((m) => m.name === 'style_a.safetensors');
  const offLora = summary.models.find((m) => m.name === 'disabled_b.safetensors');
  assert.equal(activeLora?.strength, 0.8);
  assert.equal(activeLora?.inactive, false);
  assert.equal(offLora?.inactive, true);
});
