/**
 * UI-only preference controlling visibility of the "炼丹" (LoRA Training Studio) entrypoints.
 * Defaults to `false` to keep the creation UI uncluttered for everyday image generation.
 * Never restricts backend API access or direct `#/train/*` URL navigation.
 */

export const SHOW_TRAIN_TAB_KEY = 'colab-gpu-studio:show-train-tab';
export const TRAIN_TAB_PREF_EVENT = 'studio:train-tab-pref';

export function loadShowTrainTab(): boolean {
  if (typeof window === 'undefined') return false;
  try {
    return window.localStorage.getItem(SHOW_TRAIN_TAB_KEY) === '1';
  } catch {
    return false;
  }
}

export function saveShowTrainTab(enabled: boolean): void {
  if (typeof window === 'undefined') return;
  try {
    window.localStorage.setItem(SHOW_TRAIN_TAB_KEY, enabled ? '1' : '0');
  } catch {
    // Ignore storage quota or private mode failures
  }
  window.dispatchEvent(new CustomEvent(TRAIN_TAB_PREF_EVENT, { detail: { enabled } }));
}
