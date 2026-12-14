import type { CropRect } from '../../../state/cropMath';
import type { PresentationView, TextureSlotState } from '../../../viewport/AtomicPresenter';

const cpuImages = new WeakMap<Uint8Array, { image: HTMLCanvasElement; digest: string }>();
export function prepareCpu(slot: TextureSlotState): HTMLCanvasElement | null {
  const cached = cpuImages.get(slot.rgba);
  if (cached && cached.digest === slot.contentDigest && cached.image.width === slot.width && cached.image.height === slot.height)
    return cached.image;
  const image = document.createElement('canvas'); image.width = slot.width; image.height = slot.height;
  const context = image.getContext('2d'); if (!context) return null;
  const rgba = slot.rgba.buffer instanceof ArrayBuffer
    ? new Uint8ClampedArray(slot.rgba.buffer, slot.rgba.byteOffset, slot.rgba.byteLength) : new Uint8ClampedArray(slot.rgba);
  context.putImageData(new ImageData(rgba, slot.width, slot.height), 0, 0);
  cpuImages.set(slot.rgba, { image, digest: slot.contentDigest });
  return image;
}

export function drawCpuCanvas(
  canvas: HTMLCanvasElement, photo: TextureSlotState | null, neutral: TextureSlotState | null,
  overlay: TextureSlotState | null,
  imageRect: PresentationView['imageRect'], dpr: number, zoom: number,
  compare: PresentationView['compareMode'], splitPos: number, selection?: CropRect,
) {
  const { width, height } = canvas;
  const context = canvas.getContext('2d'); if (!context) return false;
  context.setTransform(1, 0, 0, 1, 0, 0); context.fillStyle = '#121214'; context.fillRect(0, 0, width, height);
  const draw = (slot: TextureSlotState | null) => {
    if (!slot) return;
    const image = prepareCpu(slot); if (!image) return;
    context.imageSmoothingEnabled = zoom < 4;
    if (selection) {
      context.drawImage(image, selection.x * image.width, selection.y * image.height,
        selection.width * image.width, selection.height * image.height,
        imageRect.left * dpr, imageRect.top * dpr, imageRect.width * dpr, imageRect.height * dpr);
      return;
    }
    context.drawImage(image, (imageRect.left + imageRect.width * slot.validRect.x / slot.fullSize.width) * dpr,
      (imageRect.top + imageRect.height * slot.validRect.y / slot.fullSize.height) * dpr,
      imageRect.width * slot.validRect.width / slot.fullSize.width * dpr,
      imageRect.height * slot.validRect.height / slot.fullSize.height * dpr);
  };
  const drawOverlay = () => {
    if (!overlay) return;
    const image = prepareCpu(overlay); if (!image) return;
    context.imageSmoothingEnabled = true;
    context.drawImage(image, imageRect.left * dpr, imageRect.top * dpr, imageRect.width * dpr, imageRect.height * dpr);
  };
  if (compare === 'before') draw(neutral);
  else if (compare === 'split') {
    const split = (imageRect.left + splitPos * imageRect.width) * dpr;
    context.save(); context.beginPath(); context.rect(0, 0, split, height); context.clip(); draw(neutral); context.restore();
    context.save(); context.beginPath(); context.rect(split, 0, width - split, height); context.clip(); draw(photo); drawOverlay(); context.restore();
  } else {
    draw(photo);
    drawOverlay();
  }
  return true;
}
