/**
 * Lightweight fire-and-forget renderer logger forwarding UI actions & frame
 * timing summaries to Main process `appLogger` with millisecond timestamps.
 */

export function logClientEvent(
  category: string,
  action: string,
  detail?: Record<string, unknown>,
  level: 'INFO' | 'WARN' | 'ERROR' = 'INFO',
): void {
  try {
    window.pixelmaster?.logEvent?.({
      level,
      category,
      action,
      detail,
      timestampMs: Date.now(),
    });
  } catch {
    // Logging must never break UI interactions.
  }
}
