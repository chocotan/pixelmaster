import type { LiveGpuWarpGrid } from '../../components/canvas/webglRenderer';
import type { LiquifyDabPayload } from '../../services/nativeClient';

const MAX_LIVE_EDGE = 256;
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

const DENSITY_LUT = buildDensityLut();

function sampleLut(t: number): number {
  const pos = Math.max(0, Math.min(1, t)) * (DENSITY_LUT_LEN - 1);
  const i0 = Math.floor(pos);
  const i1 = Math.min(DENSITY_LUT_LEN - 1, i0 + 1);
  const f = pos - i0;
  return DENSITY_LUT[i0] + (DENSITY_LUT[i1] - DENSITY_LUT[i0]) * f;
}

function edgePinWeight(u: number, v: number): number {
  const margin = 0.04;
  const d = Math.min(u, 1 - u, v, 1 - v);
  const t = Math.max(0, Math.min(1, d / margin));
  return t * t * (3 - 2 * t);
}

function computeFieldSize(sourceW: number, sourceH: number): [number, number] {
  const sw = Math.max(1, Math.round(sourceW));
  const sh = Math.max(1, Math.round(sourceH));
  const longEdge = Math.max(sw, sh);
  if (longEdge <= MAX_LIVE_EDGE) return [sw, sh];
  const scale = MAX_LIVE_EDGE / longEdge;
  return [
    Math.max(32, Math.min(MAX_LIVE_EDGE, Math.round(sw * scale))),
    Math.max(32, Math.min(MAX_LIVE_EDGE, Math.round(sh * scale))),
  ];
}

function sampleChannelBilinear(
  data: Float32Array,
  w: number,
  h: number,
  u: number,
  v: number,
): number {
  const fx = Math.max(0, Math.min(w - 1, u * w - 0.5));
  const fy = Math.max(0, Math.min(h - 1, v * h - 0.5));
  const x0 = Math.floor(fx);
  const y0 = Math.floor(fy);
  const x1 = Math.min(w - 1, x0 + 1);
  const y1 = Math.min(h - 1, y0 + 1);
  const tx = fx - x0;
  const ty = fy - y0;
  const top = data[y0 * w + x0] + (data[y0 * w + x1] - data[y0 * w + x0]) * tx;
  const bot = data[y1 * w + x0] + (data[y1 * w + x1] - data[y1 * w + x0]) * tx;
  return top + (bot - top) * ty;
}

/**
 * Zero-latency synchronous client-side mirror of `rust/pm-sdk/src/liquify/mod.rs`.
 * Runs directly on every pointermove (<0.05 ms/dab) so the WebGL2 live preview follows
 * the brush at full display refresh rate without waiting on native IPC or Session mutexes.
 */
export class LiveLiquifyField {
  width = 0;
  height = 0;
  dx = new Float32Array(0);
  dy = new Float32Array(0);
  freeze = new Float32Array(0);
  pinEdges = false;
  private scratchDx = new Float32Array(0);
  private scratchDy = new Float32Array(0);
  private exportBuf = new Float32Array(0);

  reset(sourceW: number, sourceH: number): void {
    const [fw, fh] = computeFieldSize(sourceW, sourceH);
    const n = fw * fh;
    this.width = fw;
    this.height = fh;
    this.dx = new Float32Array(n);
    this.dy = new Float32Array(n);
    this.freeze = new Float32Array(n);
    this.freeze.fill(1.0);
    this.pinEdges = false;
    this.exportBuf = new Float32Array(n * 2);
  }

  ensureSize(sourceW: number, sourceH: number): void {
    const [fw, fh] = computeFieldSize(sourceW, sourceH);
    if (this.width === fw && this.height === fh && this.dx.length === fw * fh) return;
    if (this.width === 0 || this.height === 0) {
      this.reset(sourceW, sourceH);
      return;
    }
    const oldW = this.width;
    const oldH = this.height;
    const oldDx = this.dx;
    const oldDy = this.dy;
    const oldFreeze = this.freeze;
    const n = fw * fh;
    const nextDx = new Float32Array(n);
    const nextDy = new Float32Array(n);
    const nextFreeze = new Float32Array(n);
    for (let y = 0; y < fh; y++) {
      const v = (y + 0.5) / fh;
      for (let x = 0; x < fw; x++) {
        const u = (x + 0.5) / fw;
        const i = y * fw + x;
        nextDx[i] = sampleChannelBilinear(oldDx, oldW, oldH, u, v);
        nextDy[i] = sampleChannelBilinear(oldDy, oldW, oldH, u, v);
        nextFreeze[i] = sampleChannelBilinear(oldFreeze, oldW, oldH, u, v);
      }
    }
    this.width = fw;
    this.height = fh;
    this.dx = nextDx;
    this.dy = nextDy;
    this.freeze = nextFreeze;
    this.exportBuf = new Float32Array(n * 2);
  }

  syncWarpGrid(grid: LiveGpuWarpGrid | null, fallbackW = 256, fallbackH = 256): void {
    if (!grid || grid.width <= 0 || grid.height <= 0 || grid.data.length !== grid.width * grid.height * 2) {
      this.ensureSize(fallbackW, fallbackH);
      this.dx.fill(0);
      this.dy.fill(0);
      return;
    }
    this.ensureSize(grid.width, grid.height);
    const gw = grid.width;
    const gh = grid.height;
    const fw = this.width;
    const fh = this.height;
    const src = grid.data;
    if (gw === fw && gh === fh) {
      for (let i = 0; i < fw * fh; i++) {
        this.dx[i] = src[i * 2];
        this.dy[i] = src[i * 2 + 1];
      }
      return;
    }
    for (let y = 0; y < fh; y++) {
      const fy = Math.max(0, Math.min(gh - 1, ((y + 0.5) / fh) * gh - 0.5));
      const y0 = Math.floor(fy);
      const y1 = Math.min(gh - 1, y0 + 1);
      const ty = fy - y0;
      for (let x = 0; x < fw; x++) {
        const fx = Math.max(0, Math.min(gw - 1, ((x + 0.5) / fw) * gw - 0.5));
        const x0 = Math.floor(fx);
        const x1 = Math.min(gw - 1, x0 + 1);
        const tx = fx - x0;
        const i00 = (y0 * gw + x0) * 2;
        const i10 = (y0 * gw + x1) * 2;
        const i01 = (y1 * gw + x0) * 2;
        const i11 = (y1 * gw + x1) * 2;
        const dst = y * fw + x;
        this.dx[dst] =
          (src[i00] * (1 - tx) + src[i10] * tx) * (1 - ty) +
          (src[i01] * (1 - tx) + src[i11] * tx) * ty;
        this.dy[dst] =
          (src[i00 + 1] * (1 - tx) + src[i10 + 1] * tx) * (1 - ty) +
          (src[i01 + 1] * (1 - tx) + src[i11 + 1] * tx) * ty;
      }
    }
  }

  clearFreeze(): void {
    this.freeze.fill(1.0);
  }

  syncFreezeFromOverlay(overlay: { width: number; height: number; rgba: Uint8Array } | null, hasFreeze: boolean): void {
    if (!hasFreeze) {
      this.freeze.fill(1.0);
      return;
    }
    if (!overlay || overlay.width <= 0 || overlay.height <= 0 || this.width <= 0 || this.height <= 0) return;
    const ow = overlay.width;
    const oh = overlay.height;
    const rgba = overlay.rgba;
    if (rgba.byteLength !== ow * oh * 4) return;
    const fw = this.width;
    const fh = this.height;
    for (let y = 0; y < fh; y++) {
      const sy = Math.min(oh - 1, Math.floor(((y + 0.5) / fh) * oh));
      for (let x = 0; x < fw; x++) {
        const sx = Math.min(ow - 1, Math.floor(((x + 0.5) / fw) * ow));
        const alpha = rgba[(sy * ow + sx) * 4 + 3];
        this.freeze[y * fw + x] = Math.max(0, Math.min(1, 1 - alpha / 128));
      }
    }
  }

  private composeWarp(
    u: number,
    v: number,
    srcU: number,
    srcV: number,
    dstU: number,
    dstV: number,
  ): [number, number] {
    const cu = Math.max(0, Math.min(1, dstU));
    const cv = Math.max(0, Math.min(1, dstV));
    const fdu = sampleChannelBilinear(this.dx, this.width, this.height, cu, cv);
    const fdv = sampleChannelBilinear(this.dy, this.width, this.height, cu, cv);
    let resU = cu + fdu;
    let resV = cv + fdv;
    if (dstU >= 1 || dstU <= 0) resU = srcU - (u - dstU);
    if (dstV >= 1 || dstV <= 0) resV = srcV - (v - dstV);
    return [
      Math.max(-0.5, Math.min(1.5, resU)),
      Math.max(-0.5, Math.min(1.5, resV)),
    ];
  }

  applyDabs(dabs: readonly LiquifyDabPayload[]): boolean {
    if (this.width <= 0 || this.height <= 0 || dabs.length === 0) return false;
    let anyModified = false;
    for (const dab of dabs) {
      if (this.applySingleDab(dab)) anyModified = true;
    }
    return anyModified;
  }

  private applySingleDab(dab: LiquifyDabPayload): boolean {
    const fw = this.width;
    const fh = this.height;
    const meshW = fw;
    const meshH = fh;
    const minDim = Math.min(meshW, meshH);
    this.pinEdges = Boolean(dab.pinEdges);

    const radius = Math.max(2.0, Math.max(0.002, Math.min(0.5, dab.radius)) * minDim);
    const radius2 = radius * radius;
    const cx = dab.x * meshW;
    const cy = dab.y * meshH;
    const pressure = Math.max(0.01, Math.min(1.0, dab.pressure ?? 0.5));
    const rate = Math.max(0.01, Math.min(1.0, dab.rate ?? 0.6));
    const direction = (dab.direction ?? 1.0) < 0 ? -1.0 : 1.0;

    const x0 = Math.max(0, Math.min(fw - 1, Math.floor(cx - radius)));
    const x1 = Math.max(0, Math.min(fw - 1, Math.ceil(cx + radius)));
    const y0 = Math.max(0, Math.min(fh - 1, Math.floor(cy - radius)));
    const y1 = Math.max(0, Math.min(fh - 1, Math.ceil(cy + radius)));
    if (x0 > x1 || y0 > y1) return false;

    if (dab.mode === 'freeze' || dab.mode === 'thaw') {
      const target = dab.mode === 'freeze' ? 0.0 : 1.0;
      const strength = Math.max(0.05, Math.min(1.0, 0.35 + 0.65 * pressure));
      for (let y = y0; y <= y1; y++) {
        const sy = y + 0.5;
        for (let x = x0; x <= x1; x++) {
          const sx = x + 0.5;
          const dl = Math.hypot(sx - cx, sy - cy);
          if (dl > radius) continue;
          const d2 = Math.max(0, Math.min(1, (dl * dl) / radius2));
          const dens = sampleLut(d2);
          const w = Math.max(0, Math.min(1, dens * strength));
          const idx = y * fw + x;
          this.freeze[idx] = this.freeze[idx] * (1 - w) + target * w;
        }
      }
      return true;
    }

    const bw = x1 - x0 + 1;
    const bh = y1 - y0 + 1;
    const need = bw * bh;
    if (this.scratchDx.length < need) {
      this.scratchDx = new Float32Array(need);
      this.scratchDy = new Float32Array(need);
    }
    const nextDx = this.scratchDx;
    const nextDy = this.scratchDy;
    for (let ry = 0; ry < bh; ry++) {
      const srcOff = (y0 + ry) * fw + x0;
      const dstOff = ry * bw;
      nextDx.set(this.dx.subarray(srcOff, srcOff + bw), dstOff);
      nextDy.set(this.dy.subarray(srcOff, srcOff + bw), dstOff);
    }

    const pointDiffX = (dab.dx ?? 0) * meshW;
    const pointDiffY = (dab.dy ?? 0) * meshH;
    const effPressurePush = Math.max(0.14, Math.min(1.0, 0.14 + 0.86 * Math.pow(pressure, 0.65)));
    const effPressureRadial = Math.max(0.01, Math.min(0.35, 0.01 + 0.23 * pressure * rate));
    const effPressureTwirl = Math.max(0.01, Math.min(0.25, 0.01 + 0.18 * pressure * rate));
    const effPressureReconstruct = Math.max(0.02, Math.min(0.75, 0.03 + 0.64 * pressure));
    const effPressureSmooth = Math.max(0.02, Math.min(0.65, 0.03 + 0.58 * pressure));

    let smoothAvgX = 0;
    let smoothAvgY = 0;
    let smoothGainX = 0.1;
    let smoothGainY = 0.1;
    if (dab.mode === 'smooth') {
      let sumX = 0;
      let sumY = 0;
      let count = 0;
      for (let y = y0; y <= y1; y++) {
        const sy = y + 0.5;
        for (let x = x0; x <= x1; x++) {
          const sx = x + 0.5;
          if (Math.hypot(sx - cx, sy - cy) <= radius) {
            const idx = y * fw + x;
            sumX += this.dx[idx];
            sumY += this.dy[idx];
            count += 1;
          }
        }
      }
      if (count > 0) {
        smoothAvgX = sumX / count;
        smoothAvgY = sumY / count;
        let varX = 0;
        let varY = 0;
        for (let y = y0; y <= y1; y++) {
          const sy = y + 0.5;
          for (let x = x0; x <= x1; x++) {
            const sx = x + 0.5;
            if (Math.hypot(sx - cx, sy - cy) <= radius) {
              const idx = y * fw + x;
              const vx = this.dx[idx] - smoothAvgX;
              const vy = this.dy[idx] - smoothAvgY;
              varX += vx * vx;
              varY += vy * vy;
            }
          }
        }
        const sdPxX = Math.min(6.0, Math.sqrt(varX / count) * meshW);
        const sdPxY = Math.min(6.0, Math.sqrt(varY / count) * meshH);
        smoothGainX = Math.max(0.05, Math.min(0.95, Math.pow(1.5, sdPxX) - 0.9));
        smoothGainY = Math.max(0.05, Math.min(0.95, Math.pow(1.5, sdPxY) - 0.9));
      }
    }

    let modified = false;
    for (let y = y0; y <= y1; y++) {
      const sy = y + 0.5;
      const v = sy / meshH;
      for (let x = x0; x <= x1; x++) {
        const sx = x + 0.5;
        const dl = Math.hypot(sx - cx, sy - cy);
        if (dl > radius) continue;
        const u = sx / meshW;
        const d2Rate = Math.max(0, Math.min(1, (dl * dl) / radius2));
        const density = sampleLut(d2Rate);
        const idx = y * fw + x;
        const freezeW = this.freeze[idx];
        if (freezeW <= 1e-4) continue;
        const edgeW = this.pinEdges ? edgePinWeight(u, v) : 1.0;
        if (edgeW <= 1e-4) continue;
        const mask = freezeW * edgeW * direction;
        const srcU = this.dx[idx] + u;
        const srcV = this.dy[idx] + v;
        const outIdx = (y - y0) * bw + (x - x0);

        if (dab.mode === 'reconstruct') {
          const density3 = density * (1 + d2Rate * d2Rate);
          const scale3 = Math.max(0, Math.min(1, density3 * effPressureReconstruct * freezeW));
          const dstU = srcU - (srcU - u) * scale3;
          const dstV = srcV - (srcV - v) * scale3;
          nextDx[outIdx] = dstU - u;
          nextDy[outIdx] = dstV - v;
          modified = true;
        } else if (dab.mode === 'smooth') {
          const density4 = density * (1 + d2Rate * d2Rate);
          const scale4 = Math.max(0, Math.min(1, density4 * effPressureSmooth * freezeW * edgeW));
          nextDx[outIdx] = this.dx[idx] - (this.dx[idx] - smoothAvgX) * scale4 * smoothGainX;
          nextDy[outIdx] = this.dy[idx] - (this.dy[idx] - smoothAvgY) * scale4 * smoothGainY;
          modified = true;
        } else if (dab.mode === 'push') {
          const scale1 = Math.sqrt(density) * effPressurePush * freezeW * edgeW;
          const dstU = u - (pointDiffX * scale1) / meshW;
          const dstV = v - (pointDiffY * scale1) / meshH;
          const [resU, resV] = this.composeWarp(u, v, srcU, srcV, dstU, dstV);
          nextDx[outIdx] = resU - u;
          nextDy[outIdx] = resV - v;
          modified = true;
        } else if (dab.mode === 'pushLeft') {
          const scale2 = Math.sqrt(density) * effPressurePush * mask;
          const dstU = u - (pointDiffY * scale2) / meshW;
          const dstV = v + (pointDiffX * scale2) / meshH;
          const [resU, resV] = this.composeWarp(u, v, srcU, srcV, dstU, dstV);
          nextDx[outIdx] = resU - u;
          nextDy[outIdx] = resV - v;
          modified = true;
        } else if (dab.mode === 'twirl') {
          const density5 = density * (1 - Math.pow(d2Rate, 5)) * (1 + d2Rate * d2Rate);
          const scale5 = density5 * effPressureTwirl * mask;
          const dx5 = sx - cx;
          const dy5 = sy - cy;
          const dstU = u - (-dy5 / meshW) * scale5;
          const dstV = v - (dx5 / meshH) * scale5;
          const [resU, resV] = this.composeWarp(u, v, srcU, srcV, dstU, dstV);
          nextDx[outIdx] = resU - u;
          nextDy[outIdx] = resV - v;
          modified = true;
        } else if (dab.mode === 'pucker') {
          const dlSafe = Math.max(1e-4, dl);
          const dx6 = u - cx / meshW;
          const dy6 = v - cy / meshH;
          const invDlr6 = Math.max(0, Math.min(1, 1 - dl / radius));
          const scale6 = density * effPressureRadial * freezeW * edgeW;
          const p4 = Math.pow(4.0, -invDlr6);
          const densityRate6 = Math.max(
            0,
            1 - Math.pow(invDlr6, (1 - rate) * 30 + 3.25) - p4 * p4 * (1 - rate),
          );
          const maxDiffX6 = ((radius * dx6) / dlSafe - dx6) * meshW * densityRate6;
          const maxDiffY6 = ((radius * dy6) / dlSafe - dy6) * meshH * densityRate6;
          const stepX6 = maxDiffX6 / meshW - (srcU - u);
          const stepY6 = maxDiffY6 / meshH - (srcV - v);
          let dlr6 = 1 - invDlr6;
          if (dlr6 > 0.3391) {
            const t = dlr6 + 0.0694 - 0.4;
            dlr6 = 36 * t * t + 0.25 - 0.0434;
          } else {
            dlr6 = 0.446 * Math.pow(Math.max(0, dlr6), 0.7);
          }
          dlr6 = (dlr6 + 0.1) * 2.0;
          dlr6 = rate * dlr6 + 1 - rate;
          const dstU = u + stepX6 * scale6 * dlr6;
          const dstV = v + stepY6 * scale6 * dlr6;
          const [resU, resV] = this.composeWarp(u, v, srcU, srcV, dstU, dstV);
          nextDx[outIdx] = resU - u;
          nextDy[outIdx] = resV - v;
          modified = true;
        } else if (dab.mode === 'bloat') {
          const dx7 = sx - cx;
          const dy7 = sy - cy;
          const scale7 = density * effPressureRadial * freezeW * edgeW;
          const dlr7 = Math.max(0, Math.min(1, dl / radius));
          const densityRate7 = 1 - Math.pow(dlr7, rate * rate * 12 + 2.5);
          const maxDiffX7 = (-dx7 / meshW) * densityRate7;
          const maxDiffY7 = (-dy7 / meshH) * densityRate7;
          const stepX7 = maxDiffX7 - (srcU - u);
          const stepY7 = maxDiffY7 - (srcV - v);
          const dstU = u + stepX7 * scale7;
          const dstV = v + stepY7 * scale7;
          const [resU, resV] = this.composeWarp(u, v, srcU, srcV, dstU, dstV);
          nextDx[outIdx] = resU - u;
          nextDy[outIdx] = resV - v;
          modified = true;
        }
      }
    }

    if (modified) {
      for (let ry = 0; ry < bh; ry++) {
        const dstOff = (y0 + ry) * fw + x0;
        const srcOff = ry * bw;
        this.dx.set(nextDx.subarray(srcOff, srcOff + bw), dstOff);
        this.dy.set(nextDy.subarray(srcOff, srcOff + bw), dstOff);
      }
    }
    return modified;
  }

  exportGrid(version: number): LiveGpuWarpGrid | null {
    const n = this.width * this.height;
    if (n <= 0) return null;
    if (this.exportBuf.length !== n * 2) {
      this.exportBuf = new Float32Array(n * 2);
    }
    const data = new Float32Array(n * 2);
    let maxAbs = 0;
    for (let i = 0; i < n; i++) {
      const x = this.dx[i];
      const y = this.dy[i];
      data[i * 2] = x;
      data[i * 2 + 1] = y;
      const m = Math.max(Math.abs(x), Math.abs(y));
      if (m > maxAbs) maxAbs = m;
    }
    if (maxAbs < 1e-6) return null;
    return { width: this.width, height: this.height, data, version };
  }
}
