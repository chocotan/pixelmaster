import type { RawProfileCounters, RawRunStats, RenderStageTimings } from '../index';

export function rawTimingContract(timings: RenderStageTimings): number {
  const raw: RawProfileCounters | undefined = timings.rawPrepare?.[0];
  if (!raw) return 0;
  const image: RawRunStats = raw.inference;
  const calibration: RawRunStats = raw.calibration.runs;
  const provider: string | undefined = raw.provider?.graphProviders.join('+');
  const uuid: string | null | undefined = raw.provider?.gpuUuid;
  const model: string | undefined = raw.provider?.model;
  const ordinal: number | null | undefined = raw.provider?.selectedCudaDeviceId;
  void [provider, uuid, model, ordinal, raw.success, raw.sourceBuild.completed, raw.publication.completed];
  return image.runMs + calibration.runMs;
}
