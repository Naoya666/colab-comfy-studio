import { Component, type ErrorInfo, type ReactNode } from 'react';

interface ErrorBoundaryProps {
  children: ReactNode;
}

interface ErrorBoundaryState {
  error: Error | null;
}

export class ErrorBoundary extends Component<ErrorBoundaryProps, ErrorBoundaryState> {
  state: ErrorBoundaryState = { error: null };

  static getDerivedStateFromError(error: Error): ErrorBoundaryState {
    return { error };
  }

  componentDidCatch(error: Error, info: ErrorInfo) {
    console.error('[ErrorBoundary] Uncaught render error:', error, info.componentStack);
  }

  handleReset = () => {
    this.setState({ error: null });
  };

  handleReload = () => {
    window.location.reload();
  };

  render() {
    const { error } = this.state;
    if (!error) return this.props.children;
    return (
      <div
        role="alert"
        style={{
          minHeight: '100dvh',
          display: 'grid',
          placeItems: 'center',
          padding: 24,
          background: 'var(--bg, #f7f7f5)',
          color: 'var(--text, #161618)',
        }}
      >
        <div
          style={{
            width: 'min(480px, 100%)',
            display: 'grid',
            gap: 12,
            padding: 20,
            borderRadius: 16,
            border: '1px solid var(--line-strong, rgba(0,0,0,0.14))',
            background: 'var(--card, #ffffff)',
          }}
        >
          <h2 style={{ margin: 0, fontSize: '1.05rem' }}>页面渲染遇到异常</h2>
          <p className="muted small" style={{ margin: 0, lineHeight: 1.5 }}>
            已拦截未捕获的前端渲染错误以防止白屏。你可以尝试恢复视图或刷新页面。
          </p>
          <pre
            style={{
              margin: 0,
              padding: 10,
              borderRadius: 10,
              background: 'var(--bg, #f3f3f1)',
              fontSize: '0.76rem',
              lineHeight: 1.45,
              whiteSpace: 'pre-wrap',
              wordBreak: 'break-word',
              maxHeight: 180,
              overflow: 'auto',
            }}
          >
            {error.message || String(error)}
          </pre>
          <div className="actions" style={{ gap: 8 }}>
            <button type="button" className="button small" onClick={this.handleReset}>
              尝试恢复
            </button>
            <button type="button" className="button secondary small" onClick={this.handleReload}>
              刷新页面
            </button>
          </div>
        </div>
      </div>
    );
  }
}
