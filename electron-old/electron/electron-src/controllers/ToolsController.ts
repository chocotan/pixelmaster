import { bufferToUint8Array } from '../nativeBridge';
import type { LocalOverlayRequest } from '../../shared/renderProtocol';
import type { NativeBridge, TraceOperation, WithBridgeReset } from './ControllerPorts';

type ToolsBridge = Pick<NativeBridge,
  'getLocalOverlay' | 'getCustomMaskOverlay' | 'applyCustomMasks' | 'applyRemoveOperation' | 'liquifyCommand' |
  'liquifyFreezeOverlay' | 'liquifyWarpGrid' | 'repairCommand' |
  'aiRemoveCommand' | 'autoStraighten' | 'autoPerspective' | 'pickPointColor' | 'pickCustomMaskSample'>;
export interface ToolsControllerPorts {
  withBridgeReset: WithBridgeReset<ToolsBridge>;
  traceOp: TraceOperation;
}

export class ToolsController {
  constructor(private readonly ports: ToolsControllerPorts) {}

  getLocalOverlay(mask: number, semantic: number, request?: LocalOverlayRequest) {
    return this.ports.traceOp(
      'MASK', 'get_local_overlay',
      async () => {
        const out = await this.ports.withBridgeReset((b) => request
          ? b.getLocalOverlay(mask, semantic, request.paramsJson, request.sourcePath)
          : b.getLocalOverlay(mask, semantic));
        if (!out) return null;
        if (request && out.paramsJson !== request.paramsJson) {
          throw new Error('Native overlay did not confirm the requested projection parameters');
        }
        return { width: out.width, height: out.height, rgba: bufferToUint8Array(out.rgba),
          ...(request ? { photoEpoch: request.photoEpoch, recipeRevision: request.recipeRevision,
            geometryRevision: request.geometryRevision, paramsJson: out.paramsJson! } : {}),
        };
      },
      () => ({ mask, semantic }),
    );
  }

  getCustomMaskOverlay(docJson: string, slot: number, request: LocalOverlayRequest) {
    return this.ports.traceOp(
      'MASK', 'get_custom_mask_overlay',
      async () => {
        const out = await this.ports.withBridgeReset((b) =>
          b.getCustomMaskOverlay?.(docJson, slot, request.paramsJson, request.sourcePath),
        );
        if (!out) return null;
        if (out.paramsJson !== request.paramsJson) {
          throw new Error('Native custom overlay did not confirm the requested projection parameters');
        }
        return {
          width: out.width,
          height: out.height,
          rgba: bufferToUint8Array(out.rgba),
          photoEpoch: request.photoEpoch,
          recipeRevision: request.recipeRevision,
          geometryRevision: request.geometryRevision,
          paramsJson: out.paramsJson,
        };
      },
      () => ({ slot }),
    );
  }

  pickCustomMaskSample(nx: number, ny: number, paramsJson: string) {
    return this.ports.traceOp('MASK', 'pick_custom_mask_sample', () =>
      this.ports.withBridgeReset((b) => b.pickCustomMaskSample?.(nx, ny, paramsJson) ?? Promise.resolve([0.5, 0.5, 0.5, 0.5])),
    );
  }

  applyCustomMasks(docJson: string, cropJson: string | null) {
    return this.ports.traceOp('MASK', 'apply_custom_masks', () =>
      this.ports.withBridgeReset((b) => b.applyCustomMasks(docJson, cropJson)),
    );
  }

  applyRemove(opJson: string) {
    return this.ports.traceOp('TOOL', 'apply_remove', () => this.ports.withBridgeReset((b) => b.applyRemoveOperation(opJson)));
  }

  liquifyCommand(cmdJson: string) {
    return this.ports.traceOp('TOOL', 'liquify_cmd', () => this.ports.withBridgeReset((b) => b.liquifyCommand(cmdJson)));
  }

  liquifyFreezeOverlay(request: LocalOverlayRequest) {
    return this.ports.traceOp('TOOL', 'liquify_freeze_overlay', async () => {
      const out = await this.ports.withBridgeReset((b) => b.liquifyFreezeOverlay(request.paramsJson, request.sourcePath));
      if (!out) return null;
      if (out.paramsJson !== request.paramsJson) throw new Error('Native liquify overlay projection mismatch');
      return { width: out.width, height: out.height, rgba: bufferToUint8Array(out.rgba),
        photoEpoch: request.photoEpoch, recipeRevision: request.recipeRevision,
        geometryRevision: request.geometryRevision, paramsJson: out.paramsJson };
    });
  }

  liquifyWarpGrid(maxEdge?: number) {
    return this.ports.traceOp('TOOL', 'liquify_warp_grid', async () => {
      const out = await this.ports.withBridgeReset((b) => b.liquifyWarpGrid(maxEdge ?? 128));
      return out ? { width: out.width, height: out.height, data: bufferToUint8Array(out.data) } : null;
    });
  }


  repairCommand(cmdJson: string) {
    return this.ports.traceOp('TOOL', 'repair_cmd', () => this.ports.withBridgeReset((b) => b.repairCommand(cmdJson)));
  }

  aiRemoveCommand(cmdJson: string) {
    return this.ports.traceOp('TOOL', 'ai_remove_cmd', () => this.ports.withBridgeReset((b) => b.aiRemoveCommand(cmdJson)));
  }

  autoStraighten(paramsJson: string) {
    return this.ports.traceOp('TOOL', 'auto_straighten', () => this.ports.withBridgeReset((b) => b.autoStraighten(paramsJson)));
  }

  autoPerspective(paramsJson: string, mode: string) {
    return this.ports.traceOp(
      'TOOL', 'auto_perspective',
      async () => {
        const raw = await this.ports.withBridgeReset((b) => b.autoPerspective(paramsJson, mode));
        return JSON.parse(raw) as { straighten: number; keystoneV: number; keystoneH: number };
      },
      () => ({ mode }),
    );
  }

  pickPointColor(nx: number, ny: number, paramsJson: string) {
    return this.ports.traceOp('TOOL', 'pick_point_color', () =>
      this.ports.withBridgeReset((b) => b.pickPointColor(nx, ny, paramsJson)),
    );
  }
}
