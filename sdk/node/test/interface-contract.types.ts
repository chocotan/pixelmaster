import type { Capabilities, ExportResult, Photo, ProgressCallback, RendererIdentity } from '..';

function consumeCapabilities(caps: Capabilities) {
  const identity: RendererIdentity | null | undefined = caps.rendererIdentity;
  const observedBackend: string | undefined = identity?.backend;
  const f32: 'rgba-f32' | undefined = caps.hdrExport?.pixelFormat;
  const sourceF16: 'rgba-f16' | undefined = caps.hdrExport?.sourceDecodePixelFormat;
  return [observedBackend, f32, sourceF16, caps.exportFormats, caps.renderBackends];
}
function consumeExport(result: ExportResult) {
  const peak: number | undefined = result.hdrColorMetadata?.peakLinear;
  const white: [number, number] | undefined = result.hdrColorMetadata?.whiteXy;
  return [peak, white];
}
async function subscribe(photo: Photo) {
  const callback: ProgressCallback = (error, event) => {
    if (error) throw error;
    const sequence: number | undefined = event?.seq;
    const generation: string | null | undefined = event?.cancellationGeneration;
    void generation;
    void sequence;
  };
  photo.onProgress(callback);
  const snapshot = await photo.revisionSnapshot();
  const cancellation = photo.cancellationState();
  const generation: string = cancellation.generation;
  if (snapshot?.backend?.backend === 'wgpu') {
    const sourceId: string = snapshot.backend.source_content[0];
    const tensorRevision: string | undefined = snapshot.sdk.raw?.transaction.tensor_revision;
    void [sourceId, tensorRevision];
  }
  void generation;
  consumeCapabilities(await photo.capabilities());
  consumeExport(await photo.export({ path: 'photo.exr' }));
  photo.onProgress(null);
  await photo.close();
}
const legacyCapabilities: Capabilities = { sdkVersion: '0.1.0', sdkAbiVersion: 1, recipeVersion: 1,
  pixelFormat: 'rgba8', colorSpace: 'srgb', cacheEnabled: false, modelsConfigured: false, missingModels: [] };
const legacyExport: ExportResult = { outPath: 'old.png', width: 1, height: 1, ms: 0, bytesWritten: 10 };
consumeCapabilities(legacyCapabilities);
consumeExport(legacyExport);
void subscribe;
