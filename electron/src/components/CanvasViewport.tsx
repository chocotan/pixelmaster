import { editorActions, useEditorStore } from '../store/editorStore';
import { AiCreativeOverlay } from './canvas/AiCreativeOverlay';
import { EmptyCanvas, UpdatingStatus } from './canvas/CanvasStatus';
import { CropOverlay } from './canvas/CropOverlay';
import { BottomCompareButton, BottomZoomPill } from './canvas/FloatingToolbars';
import { LiveLiquifyCanvasOverlay } from './canvas/LiveLiquifyCanvasOverlay';
import { LiveRepairStrokeOverlay } from './canvas/LiveRepairStrokeOverlay';
import { LocalMaskOverlay } from './canvas/LocalMaskOverlay';
import { MaskAndBrushOverlay } from './canvas/MaskAndBrushOverlay';
import { useHoldBefore } from './canvas/gestures/useHoldBefore';
import { useCanvasLayout } from './canvas/presentation/useCanvasLayout';
import { useViewportCanvas } from './canvas/presentation/useViewportCanvas';
import { ManualTools } from './canvas/toolbars/ManualTools';
import { PasserbyToolbar } from './canvas/toolbars/PasserbyToolbar';
import { TopRightPresets } from './canvas/toolbars/Presets';
import { useCanvasInteractions } from './canvas/useCanvasInteractions';
import type { CanvasViewportProps } from './canvas/viewportProps';

export type { LiveGpuColorDelta, LiveGpuWarpGrid } from './canvas/webglRenderer';

export function CanvasViewport(props: CanvasViewportProps) {
  const { compareMode, crop, liquifyDeltaGrid } = props;
  const layout = useCanvasLayout(props);
  const ix = useCanvasInteractions(props, layout);
  const { editorUi, canvasTool, ai, repair, mask } = ix;
  const { canvasRef, imageRect, cpuClonePreview, showingCropPreview } = useViewportCanvas(layout, ix.splitPos, repair.clonePreview);
  const holdBefore = useHoldBefore(props);
  const presets = useEditorStore(s => s.presets);
  const liquifyMeshGrid = useEditorStore(s => s.liquifyMeshGrid);
  const frame = { frameWidth: layout.logicalSize.width, frameHeight: layout.logicalSize.height };
  const splitX = imageRect.left + ix.splitPos * imageRect.width;

  return (
    <div className="relative flex flex-1 min-w-0 select-none">
      {layout.hasRenderablePhoto && layout.activeTab !== 'crop' && (
        <ManualTools
          canvasTool={canvasTool}
          editorUi={editorUi}
          repairSource={repair.source}
          hasAlignedOffset={repair.hasAlignedOffset}
          pickingRepairSource={repair.pickingSource}
          onTogglePickRepairSource={() => repair.setPickingSource(v => !v)}
          onResetRepairAligned={repair.resetAligned}
          onClearRepairSource={repair.clearSource}
          onCanvasToolChange={props.onCanvasToolChange}
          onLiquifyAction={props.onLiquifyAction}
          onRepairAction={props.onRepairAction}
          onOpenAiCreativeTab={props.onOpenAiCreativeTab}
        />
      )}
      <main
        ref={layout.containerRef}
        {...ix.handlers}
        className="flex-1 relative pm-canvas-stage bg-pm-stage overflow-hidden flex items-center justify-center select-none"
      >
        {!layout.hasRenderablePhoto ? (
          <EmptyCanvas onAddPhotos={props.onAddPhotos} onAddFolder={props.onAddFolder} />
        ) : (
          <>
            <TopRightPresets
              presets={presets}
              onApplyPreset={props.onApplyPreset}
              onSavePreset={props.onSavePreset}
              onDeletePreset={props.onDeletePreset}
              onClearHover={ix.clearHover}
            />
            {ai.passerbyEditing && (
              <PasserbyToolbar
                editorUi={editorUi}
                onAiInvertMask={props.onAiInvertMask}
                onAiClearTargetMask={props.onAiClearTargetMask}
              />
            )}

            <div className="absolute inset-0 overflow-hidden" style={{ cursor: ix.cursor }}>
              <canvas
                ref={canvasRef}
                data-testid="pm-viewport-canvas"
                className="absolute inset-0 w-full h-full block"
              />
              <div
                className="absolute inset-0 pointer-events-none"
                style={{
                  visibility: compareMode === 'before' ? 'hidden' : undefined,
                  clipPath: compareMode === 'split' ? `inset(0 0 0 ${splitX + 1}px)` : undefined,
                }}
              >
                {canvasTool === 'liquify' && (
                  <LiveLiquifyCanvasOverlay
                    afterSlot={layout.presented.afterViewport}
                    overviewSlot={props.presenter.getCameraOverview()}
                    overlaySlot={layout.presented.overlayMask}
                    imageRect={imageRect}
                    viewportSize={layout.containerSize}
                    deltaGrid={liquifyDeltaGrid ?? null}
                    visible={compareMode !== 'before' && Boolean(liquifyDeltaGrid)}
                    zoom={layout.zoom}
                  />
                )}
                {canvasTool === 'remove' && (
                  <LiveRepairStrokeOverlay
                    afterSlot={layout.presented.afterViewport}
                    overviewSlot={props.presenter.getCameraOverview()}
                    imageRect={imageRect}
                    viewportSize={layout.containerSize}
                    repairDrag={repair.drag}
                    hoverPreview={cpuClonePreview}
                    pendingRepairStroke={props.pendingRepairStroke}
                    repairMode={editorUi.repairMode}
                    blendMode={repair.blendMode}
                    radiusNorm={repair.radius}
                    feather={repair.feather}
                    opacity={repair.strokeOpacity}
                    visible={compareMode !== 'before'}
                  />
                )}
                <div
                  ref={ix.imageBoxRef}
                  data-testid="pm-image-box"
                  className="absolute pointer-events-none"
                  style={imageRect}
                >
                  {layout.activeTab === 'aiCreative' && canvasTool === 'none' && (
                    <AiCreativeOverlay
                      {...frame}
                      displayWidth={imageRect.width}
                      mode={editorUi.aiCreativeMode}
                      showMaskOverlay={editorUi.aiShowMaskOverlay}
                      state={props.aiCreativeState}
                      boxDrag={ai.boxDrag}
                      brushDrag={ai.brushDrag}
                      brushHover={ix.spacePanning ? null : ai.hover}
                    />
                  )}
                  <MaskAndBrushOverlay
                    {...frame}
                    displayWidth={imageRect.width}
                    displayHeight={imageRect.height}
                    canvasTool={canvasTool}
                    editorUi={editorUi}
                    liquifyRadiusNorm={ix.liquify.radius}
                    repairRadiusNorm={repair.radius}
                    repairDrag={repair.drag}
                    pendingRepairStroke={props.pendingRepairStroke}
                    repairSource={repair.source}
                    activeRepairOffset={repair.offset}
                    pickingRepairSource={repair.pickingSource}
                    altPressed={ix.altPressed}
                    liquifyWarpGrid={liquifyMeshGrid}
                    toolHover={ix.toolHover}
                  />
                  <LocalMaskOverlay
                    {...frame}
                    displayWidth={imageRect.width}
                    sourceSize={layout.sourceSize}
                    crop={crop}
                    handlesEnabled={mask.active && !ix.spacePanning}
                    altPressed={ix.altPressed}
                    maskDrawArmed={mask.armed && !ix.spacePanning}
                    customMaskUi={ix.customMaskUi}
                    maskDrag={mask.maskDrag}
                    maskHover={mask.maskHover}
                    onStartMaskHandleDrag={mask.handleStartMaskHandleDrag}
                    onFlipLinearGradient={mask.handleFlipLinearGradient}
                  />
                  {layout.activeTab === 'crop' && layout.displayCropEditing && (
                    <CropOverlay
                      {...frame}
                      displayWidth={imageRect.width}
                      crop={crop}
                      guide={editorUi.cropGuide}
                      straightenToolActive={editorUi.cropStraightenTool}
                      rotating={ix.crop.rotating}
                      straightenLine={ix.crop.line}
                      onHandleDown={ix.crop.onHandleDown}
                      onRotateDown={ix.crop.onRotateDown}
                      onConfirm={props.onConfirmComposition}
                    />
                  )}
                </div>
              </div>
            </div>

            <UpdatingStatus
              processing={layout.processing && !showingCropPreview}
              isOriginalProcessing={layout.isOriginalProcessing}
              aiBusyHint={
                layout.activeTab === 'aiCreative' && props.aiCreativeState?.busy
                  ? props.aiCreativeState.hint ?? 'AI 正在处理中...'
                  : null
              }
            />
            <BottomZoomPill
              zoom={layout.zoom}
              baseScale={layout.computedImgRect?.baseScale ?? 1}
              pan={layout.pan}
              onZoomFit={props.onZoomFit}
              onZoomChange={(nextZoom) => {
                editorActions.setZoom(nextZoom);
                editorActions.setPan({ x: 0, y: 0 });
              }}
            />
            <BottomCompareButton compareMode={compareMode} onCycleCompare={props.onCycleCompare} {...holdBefore} />
          </>
        )}
      </main>
    </div>
  );
}
