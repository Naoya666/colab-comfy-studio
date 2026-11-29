import { useEffect } from 'react';

let activeLockCount = 0;

export function lockModalScroll(): () => void {
  if (typeof document === 'undefined') return () => {};
  const root = document.documentElement;
  if (activeLockCount === 0) {
    const scrollbarWidth =
      typeof window !== 'undefined'
        ? Math.max(0, window.innerWidth - root.clientWidth)
        : 0;
    if (scrollbarWidth > 0) {
      root.style.setProperty('--modal-scrollbar-compensation', `${scrollbarWidth}px`);
    }
    root.dataset.modalOpen = 'true';
  }
  activeLockCount += 1;

  let released = false;
  return () => {
    if (released) return;
    released = true;
    activeLockCount = Math.max(0, activeLockCount - 1);
    if (activeLockCount === 0) {
      delete root.dataset.modalOpen;
      root.style.removeProperty('--modal-scrollbar-compensation');
    }
  };
}

export function useBodyScrollLock(locked: boolean): void {
  useEffect(() => {
    if (!locked) return;
    return lockModalScroll();
  }, [locked]);
}
