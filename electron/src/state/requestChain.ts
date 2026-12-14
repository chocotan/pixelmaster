import type { InteractionTrace } from './interactionTrace';

/**
 * Per-request chain: input -> IPC -> main process -> backend -> present, derived from one InteractionTrace.
 *
 * Rules that keep the numbers honest:
 *  - every segment carries its process clock domain (`renderer`, `main`, or `backend`);
 *    cross-process `performance.now()` values are never subtracted as absolute timestamps;
 *  - segments are never summed (backend stages nest and overlap);
 *  - `derived` segments are labelled and excluded from the dominant-stage choice;
 *  - missing measurements stay absent instead of becoming 0ms.
 */
export type ChainDomain = 'renderer' | 'main' | 'backend';
export type ChainBasis = 'measured' | 'derived';
export type ChainOutcome =
  | 'presented'
  | 'cancelled'
  | 'error'
  | 'stale_discarded'
  | 'ipc_incomplete'
  | 'not_presented';

export interface ChainSegment {
  id: string;
  domain: ChainDomain;
  basis: ChainBasis;
  ms: number;
  /** Segment that contains this one; backend children are inside `backend.total`. */
  parent?: string;
  note?: string;
}

export interface ChainStageOutcome {
  stageId: string;
  provider: string;
  cacheOutcome: string;
  reason: string;
  gpuFallback: boolean;
}

export interface RequestChain {
  traceId: number;
  parentTraceId?: number;
  transactionId?: number;
  trigger?: InteractionTrace['trigger'];
  mainRequestId?: number;
  field?: string;
  version: { photoEpoch?: number; recipeRevision?: number; geometryRevision?: number };
  outcome: ChainOutcome;
  outcomeReason?: string;
  presented: boolean;
  cacheStatus?: string;
  segments: ChainSegment[];
  /** Longest directly measured segment per domain; the first place to look. */
  dominant: Partial<Record<ChainDomain, ChainSegment>>;
  /** Longest directly measured fine-grained backend sub-span inside `dominant.backend`, when available. */
  dominantDetail?: ChainSegment;
  /** Non-identity stages only; identity/no-op stages are counted, not listed. */
  stages: ChainStageOutcome[];
  identityStages: number;
}

type Timings = Record<string, unknown>;
const num = (value: unknown): number | undefined => (typeof value === 'number' && Number.isFinite(value) ? value : undefined);

/** Backend durations reported by Rust directly. `cpuResampleMs` is a derived wall-minus-ORT aggregate. */
const BACKEND_MEASURED: ReadonlyArray<readonly [key: string, id: string]> = [
  ['preflightMs', 'backend.preflight'],
  ['prepareMs', 'backend.prepare'],
  ['cacheKeyMs', 'backend.cacheKey'],
  ['cacheRestoreMs', 'backend.cacheRestore'],
  ['cachePersistMs', 'backend.cachePersist'],
  ['maskAndRoiMs', 'backend.maskAndRoi'],
  ['ortLoadMs', 'backend.ortLoad'],
  ['ortRunMs', 'backend.ortRun'],
  ['l1Ms', 'backend.l1'],
  ['wgpuMs', 'backend.wgpu'],
  ['readbackMs', 'backend.readback'],
  ['lockWaitMs', 'backend.lockWait'],
  ['schedulerWaitMs', 'backend.schedulerWait'],
];
const BACKEND_DERIVED: ReadonlyArray<readonly [key: string, id: string, note: string]> = [
  ['cpuResampleMs', 'backend.cpuResample', 'ROI/tiled wall minus ORT/cache; includes endpoint prep, mask, delta projection, overlap'],
];

function span(id: string, from: number | undefined, to: number | undefined): ChainSegment | undefined {
  if (from === undefined || to === undefined || to < from) return undefined;
  return { id, domain: 'renderer', basis: 'measured', ms: to - from };
}

function stageOutcomes(timings: Timings | undefined): { stages: ChainStageOutcome[]; identityStages: number } {
  const providers = (timings?.executionContract as { stageProviders?: Array<Record<string, unknown>> } | undefined)?.stageProviders ?? [];
  const stages: ChainStageOutcome[] = [];
  let identityStages = 0;
  for (const stage of providers) {
    if (stage.cacheOutcome === 'identity') { identityStages += 1; continue; }
    stages.push({
      stageId: String(stage.stageId), provider: String(stage.executionProvider), cacheOutcome: String(stage.cacheOutcome),
      reason: String(stage.hitMissReason), gpuFallback: stage.gpuFallback === true,
    });
  }
  return { stages, identityStages };
}

const longest = (segments: ChainSegment[], domain: ChainDomain): ChainSegment | undefined =>
  segments
    .filter((s) => s.domain === domain && s.basis === 'measured' && (domain !== 'backend' || s.parent === 'backend.total'))
    .reduce<ChainSegment | undefined>((best, s) => (!best || s.ms > best.ms ? s : best), undefined);

function pushRawPrepareSpans(timings: Timings | undefined, segments: ChainSegment[]): void {
  const entries = timings?.rawPrepare;
  if (!Array.isArray(entries) || entries.length === 0) return;
  const agg = new Map<string, { parent: string; ms: number }>();
  const add = (id: string, parent: string, value: unknown) => {
    const ms = num(value);
    if (ms === undefined || ms <= 0) return;
    const prev = agg.get(id);
    if (prev) prev.ms += ms;
    else agg.set(id, { parent, ms });
  };
  for (const raw of entries) {
    if (!raw || typeof raw !== 'object') continue;
    const entry = raw as Record<string, unknown>;
    add('rawPrepare.wall', 'backend.prepare', entry.wallMs);
    add('rawPrepare.modelLoad', 'rawPrepare.wall', (entry.modelLoad as Record<string, unknown> | undefined)?.wallMs);
    const cal = entry.calibration as Record<string, unknown> | undefined;
    add('rawPrepare.calibration', 'rawPrepare.wall', (cal?.measurement as Record<string, unknown> | undefined)?.wallMs);
    const inf = entry.inference as Record<string, unknown> | undefined;
    add('rawPrepare.inference.wall', 'rawPrepare.wall', inf?.wallMs);
    add('rawPrepare.inference.ortRun', 'rawPrepare.inference.wall', inf?.runMs);
    add('rawPrepare.inference.inputCopy', 'rawPrepare.inference.wall', inf?.inputCopyMs);
    add('rawPrepare.inference.outputCopy', 'rawPrepare.inference.wall', inf?.outputCopyMs);
    const win = entry.windows as Record<string, unknown> | undefined;
    add('rawPrepare.windows.prepare', 'rawPrepare.wall', win?.prepareMs);
    add('rawPrepare.windows.inputReadback', 'rawPrepare.wall', win?.inputReadbackMs);
    add('rawPrepare.windows.outputUpload', 'rawPrepare.wall', win?.outputUploadMs);
    add('rawPrepare.windows.develop', 'rawPrepare.wall', win?.developMs);
    add('rawPrepare.windows.spoolWrite', 'rawPrepare.wall', win?.spoolWriteMs);
    const rep = entry.replay as Record<string, unknown> | undefined;
    add('rawPrepare.replay.operation', 'rawPrepare.wall', (rep?.operation as Record<string, unknown> | undefined)?.wallMs);
    add('rawPrepare.replay.sourceRead', 'rawPrepare.replay.operation', rep?.sourceReadMs);
    add('rawPrepare.replay.dcpPrepare', 'rawPrepare.replay.operation', rep?.dcpPrepareMs);
    add('rawPrepare.replay.dcpEncode', 'rawPrepare.replay.operation', rep?.dcpEncodeMs);
    add('rawPrepare.replay.blendReadback', 'rawPrepare.replay.operation', rep?.blendReadbackMs);
    add('rawPrepare.replay.spoolWrite', 'rawPrepare.replay.operation', rep?.spoolWriteMs);
    add('rawPrepare.sourceBuild', 'rawPrepare.wall', (entry.sourceBuild as Record<string, unknown> | undefined)?.wallMs);
    add('rawPrepare.publication', 'rawPrepare.wall', (entry.publication as Record<string, unknown> | undefined)?.wallMs);
  }
  for (const [id, { parent, ms }] of agg) {
    segments.push({ id, domain: 'backend', basis: 'measured', ms, parent });
  }
}

function pushBackendSpans(timings: Timings | undefined, segments: ChainSegment[]): void {
  const spans = timings?.spans;
  if (!Array.isArray(spans)) return;
  for (const raw of spans) {
    if (!raw || typeof raw !== 'object') continue;
    const item = raw as Record<string, unknown>;
    const id = typeof item.id === 'string' ? item.id : undefined;
    const ms = num(item.ms);
    if (!id || ms === undefined || ms <= 0) continue;
    const parent = typeof item.parent === 'string' ? item.parent : 'backend.total';
    const basis: ChainBasis = item.derived === true ? 'derived' : 'measured';
    segments.push({ id, domain: 'backend', basis, ms, parent });
  }
}

function findDominantDetail(segments: ChainSegment[], root: ChainSegment | undefined): ChainSegment | undefined {
  if (!root) return undefined;
  let current = root;
  let descended = false;
  for (let depth = 0; depth < 6; depth += 1) {
    const children = segments.filter(
      (s) => s.domain === 'backend' && s.basis === 'measured' && s.parent === current.id,
    );
    if (children.length === 0) break;
    const best = children.reduce((a, b) => (b.ms > a.ms ? b : a));
    current = best;
    descended = true;
  }
  return descended ? current : undefined;
}

export function buildRequestChain(trace: Readonly<InteractionTrace>): RequestChain {
  const timings = trace.timings as Timings | undefined;
  const segments: ChainSegment[] = [];
  const push = (segment: ChainSegment | undefined) => { if (segment) segments.push(segment); };

  push(span('input.queue', trace.tInputEventMs, trace.tInputMs));
  push(span('input.dispatch', trace.tInputMs ?? trace.tClickMs, trace.tStrategyMs));
  push(span('viewport.queue', trace.tViewportQueuedMs, trace.tViewportDequeuedMs));
  push(span('ipc.wall', trace.tIpcStartMs, trace.tIpcEndMs));
  push(span('present.reactCommit', trace.tIpcEndMs, trace.tReactCommitMs));
  push(span('present.glDraw', trace.tReactCommitMs, trace.tGlDrawMs));
  push(span('present.paint', trace.tGlDrawMs, trace.tUiPaintMs));

  const mainWall = num(trace.mainProcess?.wallMs);
  if (mainWall !== undefined && mainWall >= 0) {
    segments.push({ id: 'main.renderWall', domain: 'main', basis: 'measured', ms: mainWall, note: 'Electron main ViewportPortHandler render wall' });
  }

  const total = num(timings?.totalNativeMs);
  const backendWall = num(timings?.backendWallMs);
  if (total !== undefined) {
    segments.push({ id: 'backend.total', domain: 'backend', basis: 'measured', ms: total, note: 'Rust totalNativeMs; children nest inside and may overlap' });
    for (const [key, id] of BACKEND_MEASURED) {
      const ms = num(timings?.[key]);
      if (ms !== undefined && ms > 0) segments.push({ id, domain: 'backend', basis: 'measured', ms, parent: 'backend.total' });
    }
    for (const [key, id, note] of BACKEND_DERIVED) {
      const ms = num(timings?.[key]);
      if (ms !== undefined && ms > 0) segments.push({ id, domain: 'backend', basis: 'derived', ms, parent: 'backend.total', note });
    }
    pushBackendSpans(timings, segments);
    pushRawPrepareSpans(timings, segments);
  }
  if (backendWall !== undefined) {
    segments.push({ id: 'backend.wall', domain: 'backend', basis: 'measured', ms: backendWall, note: 'Rust request wall as reported by the render service' });
  }
  // Two duration measurements from different clocks: the residual is labelled derived, never measured.
  const ipc = segments.find((s) => s.id === 'ipc.wall');
  const lowerBound = mainWall ?? total;
  if (ipc && lowerBound !== undefined && ipc.ms >= lowerBound) {
    segments.push({
      id: 'ipc.residual',
      domain: 'renderer',
      basis: 'derived',
      ms: ipc.ms - lowerBound,
      note: mainWall !== undefined
        ? 'ipc.wall minus main.renderWall: renderer/main MessagePort serialization & scheduling overhead'
        : 'ipc.wall minus backend.total: serialization, port hop, main-process scheduling and any backend time outside totalNativeMs',
    });
  }

  const outcome: ChainOutcome = trace.tUiPaintMs !== undefined
    ? 'presented'
    : trace.terminalOutcome
      ?? (trace.tIpcStartMs !== undefined && trace.tIpcEndMs === undefined ? 'ipc_incomplete' : 'not_presented');
  const dominant: RequestChain['dominant'] = {};
  for (const domain of ['renderer', 'main', 'backend'] as const) {
    const pick = longest(segments, domain);
    if (pick) dominant[domain] = pick;
  }
  const dominantDetail = findDominantDetail(segments, dominant.backend);

  return {
    traceId: trace.traceId,
    parentTraceId: trace.parentTraceId,
    transactionId: trace.transactionId,
    trigger: trace.trigger,
    mainRequestId: trace.mainProcess?.requestId,
    field: trace.field,
    version: { photoEpoch: trace.photoEpoch, recipeRevision: trace.recipeRevision, geometryRevision: trace.geometryRevision },
    outcome,
    outcomeReason: trace.terminalReason,
    presented: outcome === 'presented',
    cacheStatus: trace.cacheStatus ?? (typeof timings?.cacheStatus === 'string' ? timings.cacheStatus : undefined),
    segments,
    dominant,
    dominantDetail,
    ...stageOutcomes(timings),
  };
}
