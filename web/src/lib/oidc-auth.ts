import type { AuthConfig } from './api-client';

export const OIDC_RETURN_HASH_KEY = 'colab-gpu-studio-oidc-return-hash';
export const OIDC_REDIRECT_AT_KEY = 'colab-gpu-studio-oidc-redirect-at';
export const STUDIO_LOGOUT_KEY = 'colab-gpu-studio-logout';
export const OIDC_AUTO_REDIRECT_COOLDOWN_MS = 15_000;

const OIDC_ERROR_MESSAGES: Record<string, string> = {
  access_denied: '已取消单点登录授权',
  forbidden: '当前账号不在允许访问的白名单中，请检查 OIDC 白名单配置',
  oidc_policy_unconfigured: '服务端尚未配置 OIDC 访问白名单（请设置 OIDC_ALLOWED_EMAILS / GROUPS / SUBS）',
  oidc_misconfigured: '单点登录配置无效，请联系管理员',
  invalid_state: '单点登录状态已过期或无效，请重试',
  token_exchange_failed: '无法从身份提供商换取登录凭证，请稍后重试',
  invalid_token: '身份凭证校验失败，请检查 OIDC 配置或时钟同步',
  oidc_unavailable: '无法连接身份提供商，请稍后重试或使用密码登录',
  oidc_error: '身份提供商返回登录错误，请重试',
};

export function oidcErrorMessage(code: string): string {
  const normalized = (code || '').trim();
  if (!normalized) return '';
  return Object.prototype.hasOwnProperty.call(OIDC_ERROR_MESSAGES, normalized)
    ? OIDC_ERROR_MESSAGES[normalized]
    : '单点登录失败，请重试';
}

export function hasStudioLogout(): boolean {
  try { return localStorage.getItem(STUDIO_LOGOUT_KEY) !== null; } catch { return false; }
}

export function setStudioLogout(loggedOut: boolean): void {
  try {
    if (loggedOut) localStorage.setItem(STUDIO_LOGOUT_KEY, String(Date.now()));
    else localStorage.removeItem(STUDIO_LOGOUT_KEY);
  } catch {
    /* storage can be unavailable in private mode */
  }
}

export function consumeOidcRedirectParams(search: string): {
  errorCode: string;
  forceLocal: boolean;
  cleanedSearch: string;
} {
  const params = new URLSearchParams(search || '');
  const errorCode = (params.get('oidc_error') || '').trim();
  const localVal = (params.get('local') || '').trim().toLowerCase();
  const forceLocal = localVal === '1' || localVal === 'true';
  if (errorCode) {
    params.delete('oidc_error');
  }
  const rest = params.toString();
  return {
    errorCode,
    forceLocal,
    cleanedSearch: rest ? `?${rest}` : '',
  };
}

export function shouldAutoRedirectToOidc(input: {
  config: AuthConfig;
  manualLogout: boolean;
  errorCode: string;
  forceLocal: boolean;
  lastRedirectAt: number;
  now: number;
  cooldownMs?: number;
}): boolean {
  if (!input.config.oidc_enabled || !input.config.auto_redirect || !input.config.login_url) {
    return false;
  }
  if (input.manualLogout || input.errorCode || input.forceLocal) {
    return false;
  }
  const cooldown = input.cooldownMs ?? OIDC_AUTO_REDIRECT_COOLDOWN_MS;
  if (input.lastRedirectAt > 0 && input.now - input.lastRedirectAt < cooldown) {
    return false;
  }
  return true;
}
