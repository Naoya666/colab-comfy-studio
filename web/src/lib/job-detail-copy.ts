import type { GpuJob } from './gpu-api';
import type { PromptComposition } from './fixed-prompts';
import { tryParseJsonContainer } from './json-prompt';
import { friendlyLabel } from './labels';
import { formatDuration } from './job-history';

export interface DisplayParamRow {
  key: string;
  label: string;
  value: string;
  isJson?: boolean;
  prettyJson?: string;
  compactJson?: string;
}

function buildDisplayRow(key: string, label: string, rawValue: unknown): DisplayParamRow {
  const text = typeof rawValue === 'object' && rawValue !== null ? JSON.stringify(rawValue) : String(rawValue);
  const parsed = tryParseJsonContainer(rawValue);
  if (parsed) {
    return {
      key,
      label,
      value: text,
      isJson: true,
      prettyJson: JSON.stringify(parsed, null, 2),
      compactJson: JSON.stringify(parsed),
    };
  }
  return { key, label, value: text };
}

export function taskStatusNote(job: { state?: string; workflow_smoke?: boolean }): string {
  const done = ['completed', 'succeeded', 'success'].includes(String(job.state || '').toLowerCase());
  if (job.workflow_smoke) {
    return done
      ? '这是工作流启用前的冒烟任务，这次生成已经结束。任务完成不等于工作流已经发布。'
      : '这是工作流启用前的冒烟任务。下面的进度是这次冒烟，不是发布是否完成。';
  }
  return done
    ? '这是一次生成任务。状态「已完成」只表示这次生成结束，不表示工作流已经发布。'
    : '这是一次生成任务的进度。它不表示工作流是否已经发布。';
}

export function paramRows(params: Record<string, unknown> | null | undefined): DisplayParamRow[] {
  if (!params) return [];
  return Object.entries(params).flatMap(([key, value]) => {
    if (value === null || value === undefined || value === '') return [];
    return [buildDisplayRow(key, friendlyLabel(key, key), value)];
  });
}

export function promptCompositionRows(
  composition: PromptComposition | null | undefined,
): DisplayParamRow[] {
  if (!composition) return [];
  const rows: DisplayParamRow[] = [];
  const pos = composition.positive;
  if (pos && pos.enabled && pos.fixed.trim()) {
    const posLabel = pos.mode === 'json'
      ? '固定正面 JSON 片段（主输入优先追加）'
      : `固定正面提示词（${pos.position === 'suffix' ? '后置' : '前置'}）`;
    rows.push(buildDisplayRow('composition_fixed_positive', posLabel, pos.fixed.trim()));
    if (pos.main.trim()) {
      rows.push(buildDisplayRow(
        'composition_main_positive',
        pos.mode === 'json' ? '本次正面 JSON' : '本次正面提示词',
        pos.main.trim(),
      ));
    }
  }
  const neg = composition.negative;
  if (neg && neg.enabled && neg.fixed.trim()) {
    const negLabel = neg.mode === 'json'
      ? '固定负面 JSON 片段（主输入优先追加）'
      : `固定负面提示词（${neg.position === 'suffix' ? '后置' : '前置'}）`;
    rows.push(buildDisplayRow('composition_fixed_negative', negLabel, neg.fixed.trim()));
    if (neg.main.trim()) {
      rows.push(buildDisplayRow(
        'composition_main_negative',
        neg.mode === 'json' ? '本次负面 JSON' : '本次负面提示词',
        neg.main.trim(),
      ));
    }
  }
  return rows;
}

export function stageSecondsTotal(timings: Record<string, number> | null | undefined): string {
  if (!timings) return '';
  const values = Object.values(timings).filter((value) => typeof value === 'number' && Number.isFinite(value) && value >= 0);
  if (!values.length) return '';
  return formatDuration(values.reduce((sum, value) => sum + value, 0));
}

export function jobDetailTimings(job: GpuJob): Record<string, number> | undefined {
  const value = job.timings;
  if (!value || typeof value !== 'object' || Array.isArray(value)) return undefined;
  return value as Record<string, number>;
}
