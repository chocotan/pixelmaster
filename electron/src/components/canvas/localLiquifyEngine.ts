/**
 * Zero-IPC 120 FPS Local Manual Liquify Engine (exact algorithmic mirror of Rust `pm-sdk/src/liquify/mod.rs`).
 *
 * Runs brush dabs directly on a pre-allocated interleaved `RG32F` `Float32Array` warp grid and
 * `freeze` mask in the renderer process (~0.15 ms per dab) so WebGL2 can upload via `texSubImage2D`
 * and render at locked 120 FPS with Catmull-Rom bicubic sharpness and zero Electron IPC lag.
 */

import type { LiquifyDabPayload } from '../../services/nativeClient';

const DENSITY_LUT_LEN = 256;

function buildDensityLut(): Float32Array {
  const lut = new Float32Array(DENSITY_LUT_LEN);
  for (let i = 0; i < DENSITY_LUT_LEN; i++) {
    const t = i / (DENSITY_LUT_LEN - 1);
    const s = Math.max(0, Math.min(1, 1 - t));
    lut[i] = s * s * (3 - 2 * s);
  }
  return lut;
}

const SHARED_DENSITY_LUT = buildDensityLut();

function sampleLut(t: number): number {
  const clamped = t < 0 ? 0 : t > 1 ? 1 : t;
  const pos = clamped * (DENSITY_LUT_LEN - 1);
  const i0 = Math.floor(pos);
  const i1 = i0 + 1 < DENSITY_LUT_LEN ? i0 + 1 : DENSITY_LUT_LEN - 1;
  const f = pos - i0;
  return SHARED_DENSITY_LUT[i0] + (SHARED_DENSITY_LUT[i1] - SHARED_DENSITY_LUT[i0]) * f;
}

function edgePinWeight(u: number, v: number): number {
  const d = Math.min(u, 1 - u, v, 1 - v);
  const t = Math.max(0, Math.min(1, d / 0.04));
  return t * t * (3 - 2 * t);
}

export interface LocalLiquifyApplyResult {
  warpDirty: boolean;
  freezeDirty: boolean;
  active: boolean;
  hasFreeze: boolean;
}

export class LocalLiquifyEngine {
  public width = 0;
  public height = 0;
  /** Interleaved `(du, dv)` RG32F buffer uploaded directly to WebGL2 `u_warpGrid`. */
  public grid: Float32Array = new Float32Array(2);
  /** Per-texel movability mask: `1.0` = unfrozen, `0.0` = frozen. */
  public freeze: Float32Array = new Float32Array(1);
  /** Ruby semi-transparent RGBA overlay reflecting `1 - freeze` for instant 120 FPS freeze painting. */
  public overlayRgba: Uint8Array = new Uint8Array(4);
  public pinEdges = false;
  public active = false;
  public hasFreeze = false;
  public warpVersion = 1;
  public overlayVersion = 1;

  // Scratch buffers reused across dabs to avoid GC pressure during 120 FPS strokes.
  private scratchDx: Float32Array = new Float32Array(0);
  private scratchDy: Float32Array = new Float32Array(0);

  /** Synchronize local buffers from authoritative Rust warp grid & freeze overlay. */
  public syncFromBackend(
    grid: { width: number; height: number; data: Float32Array } | null,
    freezeOverlay: { width: number; height: number; rgba: Uint8Array } | null,
    pinEdges: boolean,
    fallbackDims?: { width?: number; height?: number },
  ): void {
    let w = grid?.width ?? freezeOverlay?.width ?? fallbackDims?.width ?? 256;
    let h = grid?.height ?? freezeOverlay?.height ?? fallbackDims?.height ?? 256;
    // Keep interactive renderer grid ≤ 384 on the long edge while preserving exact aspect ratio
    if (!grid && (w > 384 || h > 384)) {
      const scale = 384 / Math.max(w, h);
      w = Math.round(w * scale);
      h = Math.round(h * scale);
    }
    w = Math.max(16, w);
    h = Math.max(16, h);
    const n = w * h;
    if (this.width !== w || this.height !== h || this.grid.length !== n * 2) {
      this.width = w;
      this.height = h;
      this.grid = new Float32Array(n * 2);
      this.freeze = new Float32Array(n);
      this.overlayRgba = new Uint8Array(n * 4);
    }
    this.pinEdges = pinEdges;

    if (grid && grid.width === w && grid.height === h && grid.data.length === n * 2) {
      this.grid.set(grid.data);
    } else {
      this.grid.fill(0);
    }

    this.freeze.fill(1.0);
    this.overlayRgba.fill(0);
    if (freezeOverlay && freezeOverlay.width > 0 && freezeOverlay.height > 0) {
      const fw = freezeOverlay.width;
      const fh = freezeOverlay.height;
      const src = freezeOverlay.rgba;
      for (let y = 0; y < h; y++) {
        const sy = Math.min(fh - 1, Math.floor(((y + 0.5) * fh) / h));
        for (let x = 0; x < w; x++) {
          const sx = Math.min(fw - 1, Math.floor(((x + 0.5) * fw) / w));
          const a = src[(sy * fw + sx) * 4 + 3] ?? 0;
          if (a > 0) {
            const frozen = Math.min(1, a / 128);
            const idx = y * w + x;
            this.freeze[idx] = Math.max(0, 1 - frozen);
            const off = idx * 4;
            this.overlayRgba[off] = 238;
            this.overlayRgba[off + 1] = 43;
            this.overlayRgba[off + 2] = 91;
            this.overlayRgba[off + 3] = Math.round(frozen * 128);
          }
        }
      }
    }
    this.recomputeFlags();
    this.warpVersion += 1;
    this.overlayVersion += 1;
  }

  public setPinEdges(pin: boolean): void {
    this.pinEdges = pin;
  }

  private recomputeFlags(): void {
    let anyWarp = false;
    for (let i = 0; i < this.grid.length; i++) {
      if (Math.abs(this.grid[i]) > 1e-6) {
        anyWarp = true;
        break;
      }
    }
    let anyFreeze = false;
    for (let i = 0; i < this.freeze.length; i++) {
      if (this.freeze[i] < 0.995) {
        anyFreeze = true;
        break;
      }
    }
    this.active = anyWarp;
    this.hasFreeze = anyFreeze;
  }

  private sampleFieldBilinear(u: number, v: number): [number, number] {
    const w = this.width;
    const h = this.height;
    const fx = Math.max(0, Math.min(w - 1, u * w - 0.5));
    const fy = Math.max(0, Math.min(h - 1, v * h - 0.5));
    const x0 = Math.floor(fx);
    const y0 = Math.floor(fy);
    const x1 = x0 + 1 < w ? x0 + 1 : w - 1;
    const y1 = y0 + 1 < h ? y0 + 1 : h - 1;
    const tx = fx - x0;
    const ty = fy - y0;
    const g = this.grid;
    const i00 = (y0 * w + x0) * 2;
    const i10 = (y0 * w + x1) * 2;
    const i01 = (y1 * w + x0) * 2;
    const i11 = (y1 * w + x1) * 2;
    const dx0 = g[i00] + (g[i10] - g[i00]) * tx;
    const dx1 = g[i01] + (g[i11] - g[i01]) * tx;
    const dy0 = g[i00 + 1] + (g[i10 + 1] - g[i00 + 1]) * tx;
    const dy1 = g[i01 + 1] + (g[i11 + 1] - g[i01 + 1]) * tx;
    return [dx0 + (dx1 - dx0) * ty, dy0 + (dy1 - dy0) * ty];
  }

  private composeWarp(
    u: number,
    v: number,
    srcU: number,
    srcV: number,
    dstU: number,
    dstV: number,
  ): [number, number] {
    const cu = dstU < 0 ? 0 : dstU > 1 ? 1 : dstU;
    const cv = dstV < 0 ? 0 : dstV > 1 ? 1 : dstV;
    const [fdu, fdv] = this.sampleFieldBilinear(cu, cv);
    let resU = cu + fdu;
    let resV = cv + fdv;
    if (dstU >= 1 || dstU <= 0) resU = srcU - (u - dstU);
    if (dstV >= 1 || dstV <= 0) resV = srcV - (v - dstV);
    return [
      resU < -0.5 ? -0.5 : resU > 1.5 ? 1.5 : resU,
      resV < -0.5 ? -0.5 : resV > 1.5 ? 1.5 : resV,
    ];
  }

  /** Apply a batch of brush dabs synchronously in local RAM (~0.1-0.3 ms). */
  public applyDabs(dabs: LiquifyDabPayload[]): LocalLiquifyApplyResult {
    let warpDirty = false;
    let freezeDirty = false;
    if (this.width <= 0 || this.height <= 0) {
      return { warpDirty: false, freezeDirty: false, active: this.active, hasFreeze: this.hasFreeze };
    }
    for (let i = 0; i < dabs.length; i++) {
      const dab = dabs[i];
      const res = this.applyOneDab(dab);
      if (res === 'warp') warpDirty = true;
      else if (res === 'freeze') freezeDirty = true;
    }
    if (warpDirty) {
      this.warpVersion += 1;
      this.recomputeFlags();
    }
    if (freezeDirty) {
      this.overlayVersion += 1;
      this.recomputeFlags();
    }
    return {
      warpDirty,
      freezeDirty,
      active: this.active,
      hasFreeze: this.hasFreeze,
    };
  }

  private applyOneDab(dab: LiquifyDabPayload): 'none' | 'warp' | 'freeze' {
    this.pinEdges = Boolean(dab.pinEdges);
    const fw = this.width;
    const fh = this.height;
    const minDim = Math.min(fw, fh);
    const radius = Math.max(2, Math.max(0.002, Math.min(0.5, dab.radius)) * minDim);
    const radius2 = radius * radius;
    const cx = dab.x * fw;
    const cy = dab.y * fh;
    const pressure = Math.max(0.01, Math.min(1, dab.pressure ?? 0.5));
    const rate = Math.max(0.01, Math.min(1, dab.rate ?? 0.6));
    const direction = (dab.direction ?? 1) < 0 ? -1 : 1;

    const x0 = Math.max(0, Math.min(fw - 1, Math.floor(cx - radius)));
    const x1 = Math.max(0, Math.min(fw - 1, Math.ceil(cx + radius)));
    const y0 = Math.max(0, Math.min(fh - 1, Math.floor(cy - radius)));
    const y1 = Math.max(0, Math.min(fh - 1, Math.ceil(cy + radius)));
    if (x0 > x1 || y0 > y1) return 'none';

    if (dab.mode === 'freeze' || dab.mode === 'thaw') {
      const target = dab.mode === 'freeze' ? 0 : 1;
      const strength = Math.max(0.05, Math.min(1, 0.35 + 0.65 * pressure));
      const frz = this.freeze;
      const ov = this.overlayRgba;
      for (let y = y0; y <= y1; y++) {
        const sy = y + 0.5;
        const dy = sy - cy;
        for (let x = x0; x <= x1; x++) {
          const sx = x + 0.5;
          const dx = sx - cx;
          const dl2 = dx * dx + dy * dy;
          if (dl2 > radius2) continue;
          const dens = sampleLut(dl2 / radius2);
          const w = Math.min(1, dens * strength);
          const idx = y * fw + x;
          const next = frz[idx] * (1 - w) + target * w;
          frz[idx] = next;
          const frozen = Math.max(0, Math.min(1, 1 - next));
          const off = idx * 4;
          if (frozen > 0.01) {
            ov[off] = 238;
            ov[off + 1] = 43;
            ov[off + 2] = 91;
            ov[off + 3] = Math.round(frozen * 128);
          } else {
            ov[off + 3] = 0;
          }
        }
      }
      return 'freeze';
    }

    const bw = x1 - x0 + 1;
    const bh = y1 - y0 + 1;
    const boxLen = bw * bh;
    if (this.scratchDx.length < boxLen) {
      this.scratchDx = new Float32Array(boxLen);
      this.scratchDy = new Float32Array(boxLen);
    }
    const nextDx = this.scratchDx;
    const nextDy = this.scratchDy;
    const g = this.grid;
    for (let ry = 0; ry < bh; ry++) {
      const rowStart = ((y0 + ry) * fw + x0) * 2;
      const dstStart = ry * bw;
      for (let rx = 0; rx < bw; rx++) {
        nextDx[dstStart + rx] = g[rowStart + rx * 2];
        nextDy[dstStart + rx] = g[rowStart + rx * 2 + 1];
      }
    }

    const pointDiffX = (dab.dx ?? 0) * fw;
    const pointDiffY = (dab.dy ?? 0) * fh;
    const effPressurePush = Math.max(0.1, Math.min(1.25, 0.35 + 0.9 * pressure));
    const effPressureRadial = Math.max(0.01, Math.min(0.35, 0.04 + 0.2 * pressure * rate));
    const effPressureTwirl = Math.max(0.01, Math.min(0.25, 0.03 + 0.16 * pressure * rate));
    const effPressureReconstruct = Math.max(0.05, Math.min(0.75, 0.12 + 0.55 * pressure));
    const frz = this.freeze;
    const pin = this.pinEdges;
    let modified = false;

    for (let y = y0; y <= y1; y++) {
      const sy = y + 0.5;
      const v = sy / fh;
      const dyc = sy - cy;
      for (let x = x0; x <= x1; x++) {
        const sx = x + 0.5;
        const dxc = sx - cx;
        const dl2 = dxc * dxc + dyc * dyc;
        if (dl2 > radius2) continue;
        const idx = y * fw + x;
        const freezeW = frz[idx];
        if (freezeW <= 1e-4) continue;
        const u = sx / fw;
        const edgeW = pin ? edgePinWeight(u, v) : 1;
        if (edgeW <= 1e-4) continue;

        const d2Rate = dl2 / radius2;
        const density = sampleLut(d2Rate);
        const mask = freezeW * edgeW * direction;
        const srcU = g[idx * 2] + u;
        const srcV = g[idx * 2 + 1] + v;
        const outIdx = (y - y0) * bw + (x - x0);

        if (dab.mode === 'reconstruct') {
          const density3 = density * (1 + d2Rate * d2Rate);
          const scale3 = Math.min(1, density3 * effPressureReconstruct * freezeW);
          nextDx[outIdx] = srcU - (srcU - u) * scale3 - u;
          nextDy[outIdx] = srcV - (srcV - v) * scale3 - v;
          modified = true;
          continue;
        }

        let dstU = u;
        let dstV = v;
        if (dab.mode === 'push') {
          const scale1 = density * effPressurePush * freezeW * edgeW;
          dstU = u - (pointDiffX * scale1) / fw;
          dstV = v - (pointDiffY * scale1) / fh;
        } else if (dab.mode === 'pushLeft') {
          const scale2 = density * effPressurePush * mask;
          dstU = u - (pointDiffY * scale2) / fw;
          dstV = v + (pointDiffX * scale2) / fh;
        } else if (dab.mode === 'twirl') {
          const d25 = d2Rate * d2Rate * d2Rate * d2Rate * d2Rate;
          const density5 = density * (1 - d25) * (1 + d2Rate * d2Rate);
          const scale5 = density5 * effPressureTwirl * mask;
          dstU = u - (-dyc / fw) * scale5;
          dstV = v - (dxc / fh) * scale5;
        } else if (dab.mode === 'pucker') {
          const dl = Math.sqrt(dl2);
          const dlSafe = Math.max(1e-4, dl);
          const dx6 = u - cx / fw;
          const dy6 = v - cy / fh;
          const invDlr = Math.max(0, Math.min(1, 1 - dl / radius));
          const scale6 = density * effPressureRadial * freezeW * edgeW;
          const densityRate6 =
            1 -
            Math.pow(invDlr, (1 - rate) * 30 + 3.25) -
            Math.pow(Math.pow(4, -invDlr), 2) * (1 - rate);
          const maxDiffX6 = ((radius * dx6) / dlSafe - dx6) * fw * densityRate6;
          const maxDiffY6 = ((radius * dy6) / dlSafe - dy6) * fh * densityRate6;
          const stepX6 = maxDiffX6 / fw - (srcU - u);
          const stepY6 = maxDiffY6 / fh - (srcV - v);
          let dlr6 = 1 - invDlr;
          if (dlr6 > 0.3391) {
            dlr6 = 36 * Math.pow(dlr6 + 0.0694 - 0.4, 2) + 0.25 - 0.0434;
          } else {
            dlr6 = 0.446 * Math.pow(Math.max(0, dlr6), 0.7);
          }
          dlr6 = rate * ((dlr6 + 0.1) * 2) + 1 - rate;
          dstU = u + stepX6 * scale6 * dlr6;
          dstV = v + stepY6 * scale6 * dlr6;
        } else if (dab.mode === 'bloat') {
          const dl = Math.sqrt(dl2);
          const scale7 = density * effPressureRadial * freezeW * edgeW;
          const dlr7 = Math.max(0, Math.min(1, dl / radius));
          const densityRate7 = 1 - Math.pow(dlr7, rate * rate * 12 + 2.5);
          const maxDiffX7 = (-dxc / fw) * densityRate7;
          const maxDiffY7 = (-dyc / fh) * densityRate7;
          const stepX7 = maxDiffX7 - (srcU - u);
          const stepY7 = maxDiffY7 - (srcV - v);
          dstU = u + stepX7 * scale7;
          dstV = v + stepY7 * scale7;
        }

        const [resU, resV] = this.composeWarp(u, v, srcU, srcV, dstU, dstV);
        nextDx[outIdx] = resU - u;
        nextDy[outIdx] = resV - v;
        modified = true;
      }
    }

    if (modified) {
      for (let ry = 0; ry < bh; ry++) {
        const rowStart = ((y0 + ry) * fw + x0) * 2;
        const srcStart = ry * bw;
        for (let rx = 0; rx < bw; rx++) {
          g[rowStart + rx * 2] = nextDx[srcStart + rx];
          g[rowStart + rx * 2 + 1] = nextDy[srcStart + rx];
        }
      }
      return 'warp';
    }
    return 'none';
  }
}
