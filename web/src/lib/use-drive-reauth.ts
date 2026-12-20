import { useCallback, useEffect, useState } from 'react';
import type { DriveEncryptionReauthState } from './drive-encryption-api';
import { ApiError } from './gpu-api';

// A fresh server response starts a new window. Job polling and ordinary
// rerenders must never extend the validity of a previous response.
export function useDriveReauth(info?: DriveEncryptionReauthState) {
  const [expired, setExpired] = useState<DriveEncryptionReauthState>();
  const recent = Boolean(info?.recent && info !== expired && info.expires_in_seconds > 0);
  useEffect(() => {
    if (!recent || !info) return;
    const timer = window.setTimeout(() => setExpired(info), info.expires_in_seconds * 1000);
    return () => window.clearTimeout(timer);
  }, [info, recent]);
  const checkReauthError = useCallback((cause: unknown) => {
    if (cause instanceof ApiError && cause.code === 'REAUTH_REQUIRED') setExpired(info);
  }, [info]);
  return { recent, checkReauthError };
}
