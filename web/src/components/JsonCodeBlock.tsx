import { useState } from 'react';
import { Check, Copy } from 'lucide-react';
import styles from '../gpu.module.css';

interface JsonCodeBlockProps {
  pretty: string;
  compact?: string;
  summary?: string;
  defaultOpen?: boolean;
  onCopied?: (message: string) => void;
}

export function JsonCodeBlock({
  pretty,
  compact,
  summary = '查看 JSON 内容',
  defaultOpen = false,
  onCopied,
}: JsonCodeBlockProps) {
  const [copiedMode, setCopiedMode] = useState<'pretty' | 'compact' | null>(null);

  async function copy(text: string, mode: 'pretty' | 'compact') {
    try {
      await navigator.clipboard.writeText(text);
      setCopiedMode(mode);
      onCopied?.(mode === 'pretty' ? '已复制格式化 JSON' : '已复制压缩 JSON');
      window.setTimeout(() => setCopiedMode((curr) => (curr === mode ? null : curr)), 1600);
    } catch {
      onCopied?.('无法访问剪贴板，请手动复制');
    }
  }

  return (
    <details className={styles.jsonCodeFold} open={defaultOpen}>
      <summary className={styles.jsonCodeSummary}>
        <span>{summary}</span>
        <span className={styles.jsonCodeActions} onClick={(e) => e.preventDefault()}>
          <button
            type="button"
            className={styles.jsonMiniBtn}
            onClick={(e) => {
              e.stopPropagation();
              void copy(pretty, 'pretty');
            }}
          >
            {copiedMode === 'pretty' ? <Check size={12} aria-hidden /> : <Copy size={12} aria-hidden />}
            复制格式化
          </button>
          {compact && (
            <button
              type="button"
              className={styles.jsonMiniBtn}
              onClick={(e) => {
                e.stopPropagation();
                void copy(compact, 'compact');
              }}
            >
              {copiedMode === 'compact' ? <Check size={12} aria-hidden /> : <Copy size={12} aria-hidden />}
              复制压缩
            </button>
          )}
        </span>
      </summary>
      <pre className={styles.jsonCodePre}><code>{pretty}</code></pre>
    </details>
  );
}
