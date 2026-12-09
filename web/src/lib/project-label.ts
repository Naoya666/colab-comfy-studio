export function isSystemJob(job: { system?: boolean; workflow_key?: string }): boolean {
  if (job.system === true) return true;
  return String(job.workflow_key || '').startsWith('system/');
}
