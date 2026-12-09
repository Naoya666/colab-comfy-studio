/** Path formatting and share-link helpers for CloudFlare-ImgBed UI. */

export function normalizeDisplayFolder(raw?: string | null): string {
  if (!raw) return '';
  return raw
    .trim()
    .replace(/\\/g, '/')
    .split('/')
    .map((seg) => seg.trim())
    .filter(Boolean)
    .join('/');
}

export function sanitizeProjectFolderSegment(name?: string | null): string {
  if (!name) return '';
  const cleaned = name
    .trim()
    .replace(/[\x00-\x1f\x7f]/g, '')
    .replace(/[/\\<>:"|?*#%,]/g, '-')
    .replace(/\.{2,}/g, '.')
    .replace(/^[ .-]+|[ .-]+$/g, '')
    .replace(/\s+/g, ' ');
  if (!cleaned || cleaned === '.' || cleaned === '..') return '';
  return cleaned.slice(0, 80);
}

export function sanitizeDriveSubfolder(subfolder?: string | null): string {
  if (!subfolder) return '';
  return subfolder
    .replace(/\\/g, '/')
    .split('/')
    .map((seg) => sanitizeProjectFolderSegment(seg))
    .filter(Boolean)
    .join('/');
}

export function formatImgBedFullPath(rootFolder: string, subFolder: string): string {
  const root = normalizeDisplayFolder(rootFolder);
  const sub = normalizeDisplayFolder(subFolder);
  if (root && sub) return `/${root}/${sub}`;
  if (root) return `/${root}`;
  if (sub) return `/${sub}`;
  return '/';
}

export function formatRootPrefix(rootFolder: string): string {
  const root = normalizeDisplayFolder(rootFolder);
  return root ? `/${root}/` : '/';
}

export function deriveSubFolder(fullFolder: string | undefined, rootFolder: string): string {
  const full = normalizeDisplayFolder(fullFolder);
  const root = normalizeDisplayFolder(rootFolder);
  if (!full) return '';
  if (!root) return full;
  if (full === root) return '';
  if (full.startsWith(`${root}/`)) return full.slice(root.length + 1);
  return full;
}

export type ShareLinkFormat = 'url' | 'markdown' | 'html';

export function formatShareLink(url: string, filename: string, format: ShareLinkFormat): string {
  const safeName = (filename || 'image').replace(/[\[\]"<>]/g, '');
  if (format === 'markdown') return `![${safeName}](${url})`;
  if (format === 'html') return `<img src="${url}" alt="${safeName}" />`;
  return url;
}
