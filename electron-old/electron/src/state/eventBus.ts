/**
 * Strongly-typed Observer / Domain Event Bus for Electron Renderer.
 * Decouples UI actions, render telemetry, cache invalidation, and diagnostics
 * so producers never directly depend on logging, history, or side-effect consumers.
 */
import { logClientEvent } from '../utils/clientLogger';

export type EditorDomainEvent =
  | { type: 'photo:selected'; photoPath: string; cacheHit: boolean }
  | { type: 'param:committed'; tab: string; field: string; value?: number | boolean | string }
  | { type: 'compare:changed'; mode: 'none' | 'before' | 'split' }
  | {
      type: 'render:completed';
      kind: 'preview_draft' | 'preview_settled' | 'region_draft';
      strategy: string;
      wallMs: number;
      backendWallMs: number;
      nativeMs: number;
      ipcMs: number;
      size: string;
      retouch: boolean;
    }
  | { type: 'render:invalidated'; epoch: number };

export type EditorEventListener = (event: EditorDomainEvent) => void;

export class EditorEventBus {
  private listeners = new Set<EditorEventListener>();

  subscribe(listener: EditorEventListener): () => void {
    this.listeners.add(listener);
    return () => {
      this.listeners.delete(listener);
    };
  }

  emit(event: EditorDomainEvent): void {
    for (const listener of this.listeners) {
      try {
        listener(event);
      } catch {
        // Observer isolation: a failing subscriber must never break the render loop.
      }
    }
  }
}

export const editorEventBus = new EditorEventBus();

// Default Telemetry Observer: forwards all domain events to millisecond appLogger.
editorEventBus.subscribe((ev) => {
  switch (ev.type) {
    case 'photo:selected':
      logClientEvent('ACTION', 'photo_select', {
        file: ev.photoPath.split(/[\\/]/).pop() ?? ev.photoPath,
        previewCacheHit: ev.cacheHit,
      });
      break;
    case 'param:committed':
      logClientEvent('ACTION', 'param_commit', {
        tab: ev.tab,
        field: ev.field,
        ...(ev.value !== undefined ? { value: ev.value } : {}),
      });
      break;
    case 'compare:changed':
      logClientEvent('ACTION', 'compare_mode', { mode: ev.mode });
      break;
    case 'render:completed': {
      const slowThreshold = ev.kind === 'preview_settled' ? 150 : ev.kind === 'region_draft' ? 40 : 35;
      logClientEvent(
        'UI_RENDER',
        ev.kind,
        {
          strategy: ev.strategy,
          size: ev.size,
          wallMs: +ev.wallMs.toFixed(2),
          backendWallMs: +ev.backendWallMs.toFixed(2),
          nativeMs: +ev.nativeMs.toFixed(2),
          ipcMs: +ev.ipcMs.toFixed(2),
          retouch: ev.retouch,
        },
        ev.wallMs >= slowThreshold ? 'WARN' : 'INFO',
      );
      break;
    }
    case 'render:invalidated':
      logClientEvent('RENDER', 'pipeline_invalidated', { epoch: ev.epoch });
      break;
  }
});
