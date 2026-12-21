import * as gpu from '../src/lib/gpu-api';

export { gpu };
export * as client from '../src/lib/api-client';
export * as reverse from '../src/lib/reverse-api';

// Type-check an existing caller without providing a contextual return type.
async function submit(body: gpu.ReverseSubmission, key: string) {
  const job = await gpu.createReverseJob(body, key);
  const progress: gpu.GpuJob['progress'] = job.progress;
  return progress;
}
