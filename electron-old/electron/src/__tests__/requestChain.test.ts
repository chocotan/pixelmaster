import { describe, expect, it } from 'vitest';
import { buildRequestChain } from '../state/requestChain';
import {
  beginInteraction,
  finishTraceOutcome,
  markInteraction,
  markTraceUiPaint,
  traceIpc,
  type InteractionTrace,
} from '../state/interactionTrace';

const base: InteractionTrace = {
  traceId: 7,
  parentTraceId: 6,
  field: 'retouchNeutralGray',
  trigger: 'drag_input',
  tClickMs: 100,
  tInputMs: 100,
  tStrategyMs: 101,
  photoEpoch: 2,
  recipeRevision: 5,
  geometryRevision: 3,
};

describe('buildRequestChain & lifecycle outcomes', () => {
  it('separates renderer, main, and backend clock domains and excludes derived values from dominant', () => {
    const chain = buildRequestChain({
      ...base,
      tIpcStartMs: 105,
      tIpcEndMs: 330,
      tReactCommitMs: 332,
      tGlDrawMs: 333,
      tUiPaintMs: 341,
      mainProcess: { requestId: 42, wallMs: 222 },
      timings: {
        totalNativeMs: 220,
        maskAndRoiMs: 35,
        ortRunMs: 83,
        cpuResampleMs: 90,
        cacheStatus: 'miss',
        executionContract: {
          stageProviders: [
            { stageId: 'Retouch/Blemish', cacheOutcome: 'identity', executionProvider: 'Identity', hitMissReason: 'zero' },
            { stageId: 'Retouch/NeutralGray', cacheOutcome: 'miss_computed', executionProvider: 'Cuda', hitMissReason: 'ort_executed', gpuFallback: false },
          ],
        },
      },
    });
    expect(chain.outcome).toBe('presented');
    expect(chain.presented).toBe(true);
    expect(chain.mainRequestId).toBe(42);
    expect(chain.dominant.backend?.id).toBe('backend.ortRun');
    expect(chain.dominant.main).toMatchObject({ id: 'main.renderWall', domain: 'main', basis: 'measured', ms: 222 });
    expect(chain.dominant.renderer?.id).toBe('ipc.wall');
    expect(chain.segments.find((s) => s.id === 'backend.cpuResample')?.basis).toBe('derived');
    expect(chain.segments.find((s) => s.id === 'ipc.residual')).toMatchObject({ basis: 'derived', ms: 3 });
    expect(chain.stages).toHaveLength(1);
    expect(chain.identityStages).toBe(1);
    expect(chain.cacheStatus).toBe('miss');
    expect(chain.version).toEqual({ photoEpoch: 2, recipeRevision: 5, geometryRevision: 3 });
  });

  it('records cache hit and real presentation without fabricating missing measurements', async () => {
    const id = beginInteraction('drag_input', '质感磨皮', 'retouchNeutralGray');
    markInteraction(id, { photoEpoch: 3, recipeRevision: 9, geometryRevision: 4 });
    await traceIpc(id, async () => ({
      mainProcess: { requestId: 9, wallMs: 1.9 },
      timings: { totalNativeMs: 1.5, wgpuMs: 0.7, readbackMs: 0.6, cacheStatus: 'endpoint_hit' },
    }));
    markInteraction(id, { tGlDrawMs: performance.now() });
    markTraceUiPaint(id);
    const chain = buildRequestChain({
      ...base,
      tIpcStartMs: 10,
      tIpcEndMs: 14,
      tGlDrawMs: 15,
      tUiPaintMs: 17,
      timings: { totalNativeMs: 1.5, wgpuMs: 0.7, cacheStatus: 'endpoint_hit' },
    });
    expect(chain.outcome).toBe('presented');
    expect(chain.cacheStatus).toBe('endpoint_hit');
    expect(chain.segments.some((s) => s.id === 'backend.ortRun')).toBe(false);
  });

  it('records cancelled, errored, and stale/identity-mismatched outcomes', async () => {
    const cancelId = beginInteraction('drag_input', '小脸', 'faceSmall');
    await expect(traceIpc(cancelId, async () => { throw new Error('SDK operation cancelled (generation 1 -> 2)'); })).rejects.toThrow();
    const errId = beginInteraction('drag_input', '小脸', 'faceSmall');
    await expect(traceIpc(errId, async () => { throw new Error('wgpu device lost'); })).rejects.toThrow();
    const staleId = beginInteraction('drag_input', '小脸', 'faceSmall');
    const stale = finishTraceOutcome(staleId, 'stale_discarded', 'version mismatch');
    expect(stale?.outcome).toBe('stale_discarded');
    expect(stale?.presented).toBe(false);
    expect(stale?.outcomeReason).toBe('version mismatch');

    expect(buildRequestChain({ ...base, tIpcStartMs: 105 }).outcome).toBe('ipc_incomplete');
    expect(buildRequestChain(base).outcome).toBe('not_presented');
  });
});
