import { useCallback, useEffect, useRef } from 'react';
import type { CanvasViewportProps } from '../viewportProps';

export function useHoldBefore({ compareMode, onCycleCompare }: Pick<CanvasViewportProps, 'compareMode' | 'onCycleCompare'>) {
  const beforeHoldPrevModeRef = useRef<'none' | 'split' | null>(null);
  const latestRef = useRef({ compareMode, onCycleCompare });
  latestRef.current = { compareMode, onCycleCompare };
  const onHoldEnd = useCallback(() => {
    const restoreMode = beforeHoldPrevModeRef.current;
    if (restoreMode === null) return;
    beforeHoldPrevModeRef.current = null;
    if (latestRef.current.compareMode !== restoreMode) latestRef.current.onCycleCompare(restoreMode);
  }, []);
  useEffect(() => {
    window.addEventListener('pointerup', onHoldEnd);
    window.addEventListener('mouseup', onHoldEnd);
    window.addEventListener('blur', onHoldEnd);
    return () => {
      window.removeEventListener('pointerup', onHoldEnd);
      window.removeEventListener('mouseup', onHoldEnd);
      window.removeEventListener('blur', onHoldEnd);
    };
  }, [onHoldEnd]);
  const onHoldStart = useCallback(() => {
    if (beforeHoldPrevModeRef.current !== null) return;
    const { compareMode: cur, onCycleCompare: cycle } = latestRef.current;
    beforeHoldPrevModeRef.current = cur === 'before' ? 'none' : cur;
    if (cur !== 'before') cycle('before');
  }, []);
  return { onHoldStart, onHoldEnd };
}
