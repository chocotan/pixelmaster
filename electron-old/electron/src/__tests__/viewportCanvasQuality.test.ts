import { afterEach, describe, expect, it, vi } from 'vitest';
import { drawPresentedSnapshot } from '../components/canvas/webglRenderer';
import { AtomicPresenter, type TextureSlotState } from '../viewport/AtomicPresenter';

afterEach(() => vi.unstubAllGlobals());

describe('CPU canvas fallback workbench quality and ROI mapping', () => {
  it('prepares and presents a screen-matched first frame when WebGL2 is unavailable', () => {
    vi.stubGlobal('window', { devicePixelRatio: 2 });
    vi.stubGlobal('ImageData', class { constructor(public data: Uint8ClampedArray, public width: number, public height: number) {} });
    const ctx = { setTransform: vi.fn(), fillRect: vi.fn(), drawImage: vi.fn() };
    const tmpCtx = { putImageData: vi.fn() };
    const tmp = { width: 0, height: 0, getContext: () => tmpCtx };
    vi.stubGlobal('document', { documentElement: { dataset: {} }, createElement: () => tmp });
    const canvas = { width: 0, height: 0, getContext: (kind: string) => kind === '2d' ? ctx : null } as unknown as HTMLCanvasElement;
    const presenter = new AtomicPresenter();
    const version = presenter.getTarget().version;
    const fullSize = { width: 40, height: 40 };
    const validRect = { x: 0, y: 0, ...fullSize };
    presenter.setTarget({ version, canvasSize: fullSize, visibleRect: validRect,
      targetDensity: 0.2, needsNeutral: false, cropEditing: false });
    presenter.stageTexture({ role: 'after', width: 8, height: 8, rgba: new Uint8Array(8 * 8 * 4),
      fullSize, validRect, version, quality: 'exact' });
    drawPresentedSnapshot({ canvas, glStateRef: { current: null }, glFailedRef: { current: true },
      snapshot: presenter.getPresented(), staged: presenter.getStaged(),
      markUploaded: (role, digest) => presenter.markUploadedToGl(role, digest),
      commitReady: () => presenter.commitReady(), getProcessing: presenter.getProcessing,
      cropEditing: false, compareMode: 'none', splitPos: 0.5,
      containerSize: { width: 4, height: 4 }, computedImgRect: { left: 0, top: 0, width: 4, height: 4 }, zoom: 1,
    });
    expect(tmpCtx.putImageData).toHaveBeenCalledOnce();
    expect(presenter.getPresented().afterViewport?.width).toBe(8);
    expect(ctx.drawImage).toHaveBeenCalledWith(tmp, 0, 0, 8, 8);
  });

  it.each([1, 2])('places a sharp ROI at its source bounds instead of stretching it into a full image at DPR%d', (dpr) => {
    vi.stubGlobal('window', { devicePixelRatio: dpr });
    vi.stubGlobal('ImageData', class { constructor(public data: Uint8ClampedArray, public width: number, public height: number) {} });
    const ctx = { setTransform: vi.fn(), fillRect: vi.fn(), drawImage: vi.fn(), imageSmoothingEnabled: true };
    const tmpCtx = { putImageData: vi.fn() };
    const tmp = { width: 0, height: 0, getContext: () => tmpCtx };
    vi.stubGlobal('document', { documentElement: { dataset: {} }, createElement: () => tmp });
    const canvas = { width: 0, height: 0, getContext: (kind: string) => kind === '2d' ? ctx : null } as unknown as HTMLCanvasElement;
    const presenter = new AtomicPresenter();
    const slot: TextureSlotState = {
      role: 'after', width: 40, height: 40, rgba: new Uint8Array(40 * 40 * 4),
      validRect: { x: 100, y: 100, width: 40, height: 40 }, fullSize: { width: 400, height: 300 },
      contentDigest: 'sharp-roi', quality: 'exact', version: presenter.getTarget().version,
      uploadedToGl: true, visibleRectCovered: true, targetDensityMet: true,
    };
    const snapshot = { ...presenter.getPresented(), afterViewport: slot };
    const draw = () => drawPresentedSnapshot({
      canvas, glStateRef: { current: null }, glFailedRef: { current: true },
      snapshot, staged: presenter.getStaged(), markUploaded: vi.fn(),
      commitReady: () => ({ promotedRoles: [], snapshot }), getProcessing: presenter.getProcessing,
      cropEditing: false, compareMode: 'none', splitPos: 0.5,
      containerSize: { width: 40, height: 40 },
      computedImgRect: { left: -100, top: -100, width: 400, height: 300 }, zoom: 8,
    });
    draw();
    expect(ctx.drawImage).toHaveBeenCalledWith(tmp, 0, 0, 40 * dpr, 40 * dpr);
    // The same pixels cannot be reused as a low-resolution full-frame proxy.
    snapshot.afterViewport = { ...slot, validRect: { x: 0, y: 0, width: 400, height: 300 } };
    ctx.drawImage.mockClear();
    draw();
    expect(ctx.drawImage).not.toHaveBeenCalled();
    expect(ctx.fillRect).toHaveBeenCalled();
  });
});
