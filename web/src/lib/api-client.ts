/** Shared HTTP request, error wrapping, and session infrastructure for Web API clients. */

export interface ApiEnvelope<T> {
  data?: T;
  error?: { code?: string; message?: string; detail?: unknown } | string | null;
  request_id?: string;
}

const TOKEN_KEY = 'colab-gpu-studio-token';
export const API_BASE = (import.meta.env?.VITE_API_BASE_URL as string | undefined) ?? '';

const logoutCleanupListeners = new Set<() => void>();

/**
 * Register a callback invoked when local session state is torn down via `logout()`.
 * Keeps domain fallback caches decoupled from this request layer (no circular imports).
 */
export function registerLogoutCleanup(listener: () => void): () => void {
  logoutCleanupListeners.add(listener);
  return () => {
    logoutCleanupListeners.delete(listener);
  };
}

export class ApiError extends Error {
  constructor(
    message: string,
    public status = 0,
    public code = 'API_ERROR',
    public requestId?: string,
    public detail?: unknown,
  ) {
    super(message);
    this.name = 'ApiError';
  }
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return Boolean(value && typeof value === 'object' && !Array.isArray(value));
}

export function sessionToken(): string {
  try { return sessionStorage.getItem(TOKEN_KEY) || ''; } catch { return ''; }
}

export function isLoggedIn(): boolean {
  return Boolean(sessionToken());
}

export function logout(): void {
  for (const listener of logoutCleanupListeners) {
    try {
      listener();
    } catch {
      /* cleanup listeners must not block session teardown */
    }
  }
  try { sessionStorage.removeItem(TOKEN_KEY); } catch { /* storage can be unavailable in private mode */ }
  if (typeof window !== 'undefined') window.dispatchEvent(new Event('gpu-auth-expired'));
}

export async function logoutSession(timeoutMs = 8000): Promise<void> {
  const headers = new Headers();
  const token = sessionToken();
  if (token) headers.set('Authorization', `Bearer ${token}`);
  const controller = new AbortController();
  const timeout = window.setTimeout(() => controller.abort(), timeoutMs);
  try {
    const response = await fetch(`${API_BASE}/api/auth/logout`, {
      method: 'POST',
      headers,
      credentials: 'include',
      signal: controller.signal,
    });
    const body: unknown = await response.json().catch((cause) => {
      if (controller.signal.aborted) throw cause;
      return undefined;
    });
    if (!response.ok) {
      const detail = isRecord(body) && isRecord(body.error) ? body.error.message : undefined;
      const message = typeof detail === 'string' && detail.trim()
        ? `${detail.trim()}（退出未确认，请重试）`
        : `退出登录失败（HTTP ${response.status}），服务端登录状态可能仍有效，请重试`;
      throw new ApiError(message, response.status, 'LOGOUT_FAILED');
    }
    if (response.redirected || !isRecord(body) || body.logged_out !== true) {
      throw new ApiError('服务端未确认退出登录，请重试', response.status, 'LOGOUT_UNCONFIRMED');
    }
  } catch (cause) {
    if (controller.signal.aborted) {
      throw new ApiError('退出登录超时，服务端登录状态可能仍有效，请重试', 0, 'LOGOUT_TIMEOUT');
    }
    if (cause instanceof ApiError) throw cause;
    throw new ApiError('无法连接服务，服务端登录状态可能仍有效，请重试退出', 0, 'LOGOUT_NETWORK_ERROR');
  } finally {
    window.clearTimeout(timeout);
  }
  logout();
}

/** GPU APIs use {data,error,request_id}; direct responses remain readable during backend rollout. */
export function unwrapGpuResponse<T>(value: ApiEnvelope<T> | T): T {
  if (!isRecord(value) || (!Object.prototype.hasOwnProperty.call(value, 'data') && !Object.prototype.hasOwnProperty.call(value, 'error'))) return value as T;
  const envelope = value as ApiEnvelope<T>;
  if (envelope.error) {
    const error = typeof envelope.error === 'string' ? { message: envelope.error } : envelope.error;
    throw new ApiError(error.message || 'GPU 服务请求失败', 200, error.code || 'GPU_API_ERROR', envelope.request_id, error.detail);
  }
  return envelope.data as T;
}

export async function apiFetch<T>(path: string, init: RequestInit = {}, timeoutMs = 15000): Promise<T> {
  const headers = new Headers(init.headers);
  if (init.body && !(init.body instanceof FormData)) headers.set('Content-Type', 'application/json');
  const token = sessionToken();
  if (token) headers.set('Authorization', `Bearer ${token}`);
  const controller = new AbortController();
  const timeout = window.setTimeout(() => controller.abort(), timeoutMs);
  const abortParent = () => controller.abort();
  init.signal?.addEventListener('abort', abortParent, { once: true });
  let response: Response;
  try {
    response = await fetch(`${API_BASE}${path}`, { ...init, headers, credentials: 'include', signal: controller.signal });
  } catch (cause) {
    if (controller.signal.aborted) throw new ApiError(init.signal?.aborted ? '请求已取消' : '请求超时或网络中断，请刷新后再试', 0, 'NETWORK_TIMEOUT');
    throw cause;
  } finally {
    window.clearTimeout(timeout);
    init.signal?.removeEventListener('abort', abortParent);
  }
  const text = await response.text();
  let body: unknown = undefined;
  try { body = text ? JSON.parse(text) : undefined; } catch { body = text; }
  if (!response.ok) {
    const data = isRecord(body) ? body : {};
    const error = isRecord(data.error) ? data.error : data;
    if (response.status === 401) logout();
    throw new ApiError(
      String(error.message || `请求失败（${response.status}）`),
      response.status,
      String(error.code || 'HTTP_ERROR'),
      typeof data.request_id === 'string' ? data.request_id : undefined,
      error.detail,
    );
  }
  return unwrapGpuResponse<T>(body as ApiEnvelope<T> | T);
}

export const apiPost = (body: unknown): RequestInit => ({
  method: 'POST',
  body: JSON.stringify(body),
});

export const apiWrite = (method: 'POST' | 'PATCH', body: unknown, idempotencyKey: string): RequestInit => ({
  method,
  headers: { 'Idempotency-Key': idempotencyKey },
  body: JSON.stringify(body),
});

export function apiMessage(error: unknown): string {
  return error instanceof Error ? error.message : '网络连接失败，请稍后重试';
}

export interface AuthConfig {
  oidc_enabled: boolean;
  provider_name: string;
  auto_redirect: boolean;
  password_enabled: boolean;
  login_url: string | null;
}

const DEFAULT_AUTH_CONFIG: AuthConfig = {
  oidc_enabled: false,
  provider_name: 'Authentik',
  auto_redirect: false,
  password_enabled: true,
  login_url: null,
};

export async function getAuthConfig(timeoutMs = 8000): Promise<AuthConfig> {
  const controller = new AbortController();
  const timeout = window.setTimeout(() => controller.abort(), timeoutMs);
  try {
    const response = await fetch(`${API_BASE}/api/auth/config`, {
      method: 'GET',
      credentials: 'include',
      signal: controller.signal,
    });
    if (!response.ok) return { ...DEFAULT_AUTH_CONFIG };
    const body: unknown = await response.json().catch(() => undefined);
    if (!isRecord(body)) return { ...DEFAULT_AUTH_CONFIG };
    const oidcEnabled = body.oidc_enabled === true;
    const providerName = typeof body.provider_name === 'string' && body.provider_name.trim()
      ? body.provider_name.trim()
      : 'Authentik';
    const loginUrl = typeof body.login_url === 'string' && body.login_url.trim()
      ? body.login_url.trim()
      : null;
    return {
      oidc_enabled: oidcEnabled && Boolean(loginUrl),
      provider_name: providerName,
      auto_redirect: oidcEnabled && Boolean(loginUrl) && body.auto_redirect === true,
      password_enabled: body.password_enabled !== false,
      login_url: oidcEnabled ? loginUrl : null,
    };
  } catch {
    return { ...DEFAULT_AUTH_CONFIG };
  } finally {
    window.clearTimeout(timeout);
  }
}

export async function restoreSession(timeoutMs = 8000): Promise<string | null> {
  const controller = new AbortController();
  const timeout = window.setTimeout(() => controller.abort(), timeoutMs);
  try {
    const response = await fetch(`${API_BASE}/api/auth/session`, {
      method: 'POST',
      credentials: 'include',
      signal: controller.signal,
    });
    if (!response.ok) return null;
    const body: unknown = await response.json().catch(() => undefined);
    if (!isRecord(body) || typeof body.access_token !== 'string' || !body.access_token) {
      return null;
    }
    try {
      sessionStorage.setItem(TOKEN_KEY, body.access_token);
    } catch {
      /* storage can be unavailable in private mode */
    }
    return body.access_token;
  } catch {
    return null;
  } finally {
    window.clearTimeout(timeout);
  }
}

export function buildOidcLoginUrl(loginUrl: string, nextPath = '/', reauthenticate = false): string {
  const base = `${API_BASE}${loginUrl}`;
  const params = new URLSearchParams();
  if (nextPath && nextPath !== '/') params.set('next', nextPath);
  if (reauthenticate) params.set('reauthenticate', 'true');
  const query = params.toString();
  if (!query) return base;
  const sep = base.includes('?') ? '&' : '?';
  return `${base}${sep}${query}`;
}

export async function login(password: string): Promise<string> {
  const result = await apiFetch<{ access_token?: string }>('/api/auth/login', apiPost({ password }));
  if (!result.access_token) throw new ApiError('登录响应没有本站 access_token');
  sessionStorage.setItem(TOKEN_KEY, result.access_token);
  return result.access_token;
}

export async function reauthSession(password: string, timeoutMs = 10000): Promise<{ access_token: string; reauth_expires_in: number }> {
  const headers = new Headers({ 'Content-Type': 'application/json' });
  const token = sessionToken();
  if (token) headers.set('Authorization', `Bearer ${token}`);
  const controller = new AbortController();
  const timeout = window.setTimeout(() => controller.abort(), timeoutMs);
  let response: Response;
  try {
    response = await fetch(`${API_BASE}/api/auth/reauth`, {
      method: 'POST',
      headers,
      body: JSON.stringify({ password }),
      credentials: 'include',
      signal: controller.signal,
    });
  } catch (cause) {
    if (controller.signal.aborted) throw new ApiError('重认证请求超时，请重试', 0, 'NETWORK_TIMEOUT');
    throw cause;
  } finally {
    window.clearTimeout(timeout);
  }
  const text = await response.text();
  let body: unknown = undefined;
  try { body = text ? JSON.parse(text) : undefined; } catch { body = text; }
  if (!response.ok) {
    const data = isRecord(body) ? body : {};
    const error = isRecord(data.error) ? data.error : data;
    throw new ApiError(
      String(error.message || `重认证失败（${response.status}）`),
      response.status,
      String(error.code || 'REAUTH_FAILED'),
      typeof data.request_id === 'string' ? data.request_id : undefined,
      error.detail,
    );
  }
  if (!isRecord(body) || typeof body.access_token !== 'string' || !body.access_token) {
    throw new ApiError('重认证响应缺少有效会话令牌', response.status, 'REAUTH_INVALID_RESPONSE');
  }
  try {
    sessionStorage.setItem(TOKEN_KEY, body.access_token);
  } catch {
    /* storage can be unavailable in private mode */
  }
  return {
    access_token: body.access_token,
    reauth_expires_in: typeof body.reauth_expires_in === 'number' ? body.reauth_expires_in : 300,
  };
}
