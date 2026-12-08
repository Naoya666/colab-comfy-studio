/** Shared clipboard paste helpers for workflow import and image reverse dropzones. */

export type FileDropSource = 'picker' | 'drop' | 'paste';

export interface ClipboardItemLike {
  kind?: string;
  type?: string;
  getAsFile?: () => File | null;
}

export interface ClipboardDataLike {
  files?: ArrayLike<File> | null;
  items?: ArrayLike<ClipboardItemLike> | null;
  getData?: (format: string) => string;
}

export type WorkflowClipboardAction =
  | { kind: 'file'; file: File }
  | { kind: 'url'; url: string }
  | { kind: 'json'; text: string }
  | { kind: 'ignore' };

export type ImageClipboardAction =
  | { kind: 'image'; file: File }
  | { kind: 'url'; url: string }
  | { kind: 'ignore' };

export const CLIPBOARD_PNG_NO_METADATA_ERROR =
  '剪贴板图片中未检测到 ComfyUI / A1111 元数据。截图或在浏览器/看图软件中「复制图片」通常会剥离 PNG 元数据；请改为在文件管理器复制原图文件、直接拖入原图，或复制图片链接后使用「从 URL 导入」。';

export const CLIPBOARD_NON_PNG_IMAGE_ERROR =
  '剪贴板图片不是 PNG 原图（不支持 JPG / WebP 等已转码格式）。请复制原始 PNG 文件、直接拖入原图，或复制图片链接后使用「从 URL 导入」。';

const IMAGE_EXT_RE = /\.(png|jpe?g|webp|gif|bmp)$/i;
const PNG_EXT_RE = /\.png$/i;
const JSON_EXT_RE = /\.json$/i;
const HTTPS_URL_RE = /^https:\/\/\S+$/i;

const NON_TEXT_INPUT_TYPES = new Set([
  'button',
  'checkbox',
  'color',
  'file',
  'hidden',
  'image',
  'radio',
  'range',
  'reset',
  'submit',
]);

export function isImageFile(file: Pick<File, 'name' | 'type'>): boolean {
  const mime = (file.type || '').toLowerCase();
  if (mime.startsWith('image/')) return true;
  return IMAGE_EXT_RE.test(file.name || '');
}

export function isPngFile(file: Pick<File, 'name' | 'type'>): boolean {
  const mime = (file.type || '').toLowerCase();
  if (mime === 'image/png') return true;
  return PNG_EXT_RE.test(file.name || '');
}

export function isJsonFile(file: Pick<File, 'name' | 'type'>): boolean {
  const mime = (file.type || '').toLowerCase();
  if (mime === 'application/json' || mime === 'text/json') return true;
  return JSON_EXT_RE.test(file.name || '');
}

export function fallbackImageFilename(mimeType?: string): string {
  const mime = (mimeType || '').toLowerCase();
  if (mime === 'image/jpeg' || mime === 'image/jpg') return 'clipboard.jpg';
  if (mime === 'image/webp') return 'clipboard.webp';
  if (mime === 'image/gif') return 'clipboard.gif';
  if (mime === 'image/bmp') return 'clipboard.bmp';
  return 'clipboard.png';
}

export function isGenericClipboardFilename(name?: string): boolean {
  const trimmed = (name || '').trim().toLowerCase();
  return !trimmed || trimmed === 'image.png' || trimmed === 'image.jpg' || trimmed === 'image.jpeg' || trimmed === 'image.webp' || trimmed === 'blob';
}

/**
 * Extract all files from a ClipboardEvent's DataTransfer, inspecting both
 * `items` (needed by Chrome/Edge/Firefox and screenshot tools like PixPin)
 * and `files`, deduplicating identical file entries.
 */
export function extractClipboardFiles(data: ClipboardDataLike | null | undefined): File[] {
  if (!data) return [];
  const result: File[] = [];
  const seen = new Set<string>();

  const pushUnique = (file: File | null | undefined) => {
    if (!file) return;
    const key = `${file.name}\0${file.size}\0${file.type}\0${file.lastModified}`;
    if (seen.has(key)) return;
    seen.add(key);
    result.push(file);
  };

  if (data.items) {
    for (let i = 0; i < data.items.length; i += 1) {
      const item = data.items[i];
      if (!item || (item.kind && item.kind !== 'file')) continue;
      if (typeof item.getAsFile === 'function') {
        pushUnique(item.getAsFile());
      }
    }
  }

  if (data.files) {
    for (let i = 0; i < data.files.length; i += 1) {
      pushUnique(data.files[i]);
    }
  }

  return result;
}

/** Classify clipboard contents for workflow dropzones (PNG/JSON file, HTTPS URL, or JSON object). */
export function resolveWorkflowClipboardPaste(
  data: ClipboardDataLike | null | undefined,
  options?: { targetIsEditable?: boolean; allowFileWhenEditable?: boolean },
): WorkflowClipboardAction {
  if (!data) return { kind: 'ignore' };
  const targetIsEditable = Boolean(options?.targetIsEditable);
  const allowFileWhenEditable = options?.allowFileWhenEditable ?? false;

  const files = extractClipboardFiles(data);
  if (files.length > 0) {
    if (targetIsEditable && !allowFileWhenEditable) {
      return { kind: 'ignore' };
    }
    const preferred =
      files.find((f) => isPngFile(f) || isJsonFile(f))
      || files.find((f) => isImageFile(f))
      || files[0];
    return { kind: 'file', file: preferred };
  }

  if (targetIsEditable) return { kind: 'ignore' };

  const text = (data.getData?.('text/plain') || '').trim();
  if (!text) return { kind: 'ignore' };
  if (HTTPS_URL_RE.test(text)) {
    return { kind: 'url', url: text };
  }
  if (text.startsWith('{')) {
    return { kind: 'json', text };
  }
  return { kind: 'ignore' };
}

/** Classify clipboard contents for image reverse dropzone (image file or single-line HTTPS URL). */
export function resolveImageClipboardPaste(
  data: ClipboardDataLike | null | undefined,
  options?: { targetIsEditable?: boolean; allowFileWhenEditable?: boolean },
): ImageClipboardAction {
  if (!data) return { kind: 'ignore' };
  const targetIsEditable = Boolean(options?.targetIsEditable);
  const allowFileWhenEditable = options?.allowFileWhenEditable ?? true;

  const files = extractClipboardFiles(data);
  const imageFile = files.find((f) => isImageFile(f));
  if (imageFile) {
    if (targetIsEditable && !allowFileWhenEditable) {
      return { kind: 'ignore' };
    }
    return { kind: 'image', file: imageFile };
  }

  if (targetIsEditable) return { kind: 'ignore' };

  const text = (data.getData?.('text/plain') || '').trim();
  if (!text) return { kind: 'ignore' };
  if (HTTPS_URL_RE.test(text)) {
    return { kind: 'url', url: text };
  }
  return { kind: 'ignore' };
}

/** Map PNG extraction errors to clearer clipboard-specific guidance when the file came from Ctrl+V. */
export function formatClipboardWorkflowImageError(cause: unknown, source?: FileDropSource): string | null {
  if (source !== 'paste') return null;
  const message = cause instanceof Error ? cause.message : String(cause || '');
  if (message.includes('没有找到 ComfyUI 元数据')) {
    return CLIPBOARD_PNG_NO_METADATA_ERROR;
  }
  if (message.includes('请选择 PNG 原图')) {
    return CLIPBOARD_NON_PNG_IMAGE_ERROR;
  }
  return null;
}

/** Return true if the event target is a text-editable form control or contenteditable region. */
export function isEditableTarget(target: EventTarget | null): boolean {
  if (!target || typeof target !== 'object') return false;
  const node = target as {
    nodeType?: number;
    tagName?: string;
    type?: string;
    isContentEditable?: boolean;
    getAttribute?: (name: string) => string | null;
    closest?: (selector: string) => unknown;
    parentElement?: EventTarget | null;
  };
  if (node.nodeType === 3) {
    return isEditableTarget(node.parentElement ?? null);
  }
  const tag = typeof node.tagName === 'string' ? node.tagName.toUpperCase() : '';
  if (tag === 'TEXTAREA') return true;
  if (tag === 'INPUT') {
    const inputType = typeof node.type === 'string' ? node.type.toLowerCase() : 'text';
    return !NON_TEXT_INPUT_TYPES.has(inputType);
  }
  if (node.isContentEditable) return true;
  const ce = node.getAttribute?.('contenteditable');
  if (ce === '' || ce === 'true' || ce === 'plaintext-only') return true;
  if (typeof node.closest === 'function') {
    return Boolean(node.closest('textarea, [contenteditable=""], [contenteditable="true"], [contenteditable="plaintext-only"]'));
  }
  return false;
}

/**
 * Return true if an open modal (`dialog[open]` or `[aria-modal="true"]`) exists
 * that does NOT contain `container` (meaning a different modal is covering the UI).
 */
export function isCoveredByOtherModal(container: Element | null): boolean {
  if (typeof document === 'undefined') return false;
  const modals = document.querySelectorAll('dialog[open], [aria-modal="true"]');
  for (const modal of modals) {
    if (!container || !modal.contains(container)) {
      return true;
    }
  }
  return false;
}
