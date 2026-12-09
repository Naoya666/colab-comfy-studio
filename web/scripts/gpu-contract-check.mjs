import { readFileSync, existsSync } from 'node:fs';

const files = [
  'src/lib/gpu-api.ts',
  'src/lib/native-create-api.ts',
  'src/lib/native-workflows-api.ts',
  'src/components/NativeParamForm.tsx',
  'src/pages/NativeCreatePage.tsx',
  'src/App.tsx',
  'src/styles.css',
];
for (const file of files) if (!existsSync(file)) throw new Error(`missing standalone GPU file: ${file}`);
const api = readFileSync('src/lib/gpu-api.ts', 'utf8');
for (const symbol of ['unwrapGpuResponse', 'Idempotency-Key', 'login']) {
  if (!api.includes(symbol)) throw new Error(`missing GPU contract symbol: ${symbol}`);
}
const nativeCreateApi = readFileSync('src/lib/native-create-api.ts', 'utf8');
for (const symbol of ['getNativeCreateSchema', 'submitNativeCreate']) {
  if (!nativeCreateApi.includes(symbol)) throw new Error(`missing Native Create contract symbol: ${symbol}`);
}
const app = readFileSync('src/App.tsx', 'utf8');
for (const marker of ['创作', '原生 ComfyUI', '资产', '作品', '任务', '算力', '设置']) {
  if (!app.includes(marker)) throw new Error(`missing business UI marker: ${marker}`);
}
console.log('standalone GPU contract markers present');
