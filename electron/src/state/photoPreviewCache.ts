import type { CropSettings, RenderFrame } from '../types/editor';

export interface CachedPhotoPreview {
  frame: RenderFrame;
  crop: CropSettings;
}

const MAX_CACHED_PHOTOS = 8;

/**
 * Bounded host-RAM LRU cache of the latest rendered preview frame per photo path
 * (PixCake EffectCache style, 0 GPU VRAM) so switching back and forth between
 * recently edited photos in the filmstrip shows the edited frame in 0 ms.
 */
class PhotoPreviewLruCache {
  private map = new Map<string, CachedPhotoPreview>();

  get(photoPath: string): CachedPhotoPreview | null {
    const hit = this.map.get(photoPath);
    if (!hit) return null;
    this.map.delete(photoPath);
    this.map.set(photoPath, hit);
    return hit;
  }

  set(photoPath: string, entry: CachedPhotoPreview): void {
    this.map.delete(photoPath);
    this.map.set(photoPath, entry);
    while (this.map.size > MAX_CACHED_PHOTOS) {
      const oldest = this.map.keys().next().value;
      if (oldest === undefined) break;
      this.map.delete(oldest);
    }
  }

  delete(photoPath: string): void {
    this.map.delete(photoPath);
  }

  clear(): void {
    this.map.clear();
  }
}

export const photoPreviewCache = new PhotoPreviewLruCache();
