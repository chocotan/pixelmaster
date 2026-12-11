import net from 'node:net';
import zlib from 'node:zlib';

/**
 * Find an ephemeral unused TCP port on 127.0.0.1.
 */
export async function findFreePort() {
  return new Promise((resolve, reject) => {
    const srv = net.createServer();
    srv.unref();
    srv.on('error', reject);
    srv.listen(0, '127.0.0.1', () => {
      const addr = srv.address();
      const port = typeof addr === 'object' && addr ? addr.port : 0;
      srv.close((err) => (err ? reject(err) : resolve(port)));
    });
  });
}

/**
 * Poll Chromium's remote debugging HTTP endpoint until a page target appears.
 */
export async function waitForCdpTargets(port, timeoutMs = 20000) {
  const deadline = Date.now() + timeoutMs;
  const url = `http://127.0.0.1:${port}/json/list`;
  let lastErr = null;
  while (Date.now() < deadline) {
    try {
      const res = await fetch(url);
      if (res.ok) {
        const list = await res.json();
        const pages = Array.isArray(list)
          ? list.filter(
              (t) =>
                t &&
                t.type === 'page' &&
                typeof t.webSocketDebuggerUrl === 'string' &&
                !String(t.url || '').startsWith('devtools://'),
            )
          : [];
        if (pages.length > 0) return pages;
      }
    } catch (err) {
      lastErr = err;
    }
    await new Promise((r) => setTimeout(r, 150));
  }
  throw new Error(
    `Timed out waiting for CDP page target on port ${port}${lastErr ? `: ${lastErr}` : ''}`,
  );
}

function paethPredictor(a, b, c) {
  const p = a + b - c;
  const pa = Math.abs(p - a);
  const pb = Math.abs(p - b);
  const pc = Math.abs(p - c);
  if (pa <= pb && pa <= pc) return a;
  if (pb <= pc) return b;
  return c;
}

/**
 * Zero-dependency PNG decoder (8-bit RGB / RGBA / Grayscale / Grayscale+Alpha)
 * for Chromium `Page.captureScreenshot` PNG buffers.
 */
export function decodePng(pngBuffer) {
  const buf = Buffer.isBuffer(pngBuffer) ? pngBuffer : Buffer.from(pngBuffer);
  if (buf.length < 8) throw new Error('Invalid PNG: too short');
  const sig = [0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a];
  for (let i = 0; i < 8; i += 1) {
    if (buf[i] !== sig[i]) throw new Error('Invalid PNG signature');
  }

  let offset = 8;
  let width = 0;
  let height = 0;
  let bitDepth = 0;
  let colorType = 0;
  let interlace = 0;
  const idatChunks = [];

  while (offset + 8 <= buf.length) {
    const length = buf.readUInt32BE(offset);
    const type = buf.toString('ascii', offset + 4, offset + 8);
    const dataStart = offset + 8;
    const dataEnd = dataStart + length;
    if (dataEnd + 4 > buf.length) throw new Error(`Truncated PNG chunk ${type}`);
    if (type === 'IHDR') {
      width = buf.readUInt32BE(dataStart);
      height = buf.readUInt32BE(dataStart + 4);
      bitDepth = buf[dataStart + 8];
      colorType = buf[dataStart + 9];
      interlace = buf[dataStart + 12];
    } else if (type === 'IDAT') {
      idatChunks.push(buf.subarray(dataStart, dataEnd));
    } else if (type === 'IEND') {
      break;
    }
    offset = dataEnd + 4;
  }

  if (width <= 0 || height <= 0) throw new Error('PNG missing IHDR dimensions');
  if (bitDepth !== 8) throw new Error(`Unsupported PNG bitDepth=${bitDepth}`);
  if (interlace !== 0) throw new Error(`Unsupported interlaced PNG`);

  const bppMap = { 0: 1, 2: 3, 4: 2, 6: 4 };
  const bpp = bppMap[colorType];
  if (!bpp) throw new Error(`Unsupported PNG colorType=${colorType}`);

  const raw = zlib.inflateSync(Buffer.concat(idatChunks));
  const stride = width * bpp;
  const expected = height * (1 + stride);
  if (raw.length < expected) {
    throw new Error(`PNG IDAT length ${raw.length} < expected ${expected}`);
  }

  const recon = new Uint8Array(height * stride);
  for (let y = 0; y < height; y += 1) {
    const rowIn = y * (1 + stride);
    const rowOut = y * stride;
    const filter = raw[rowIn];
    for (let x = 0; x < stride; x += 1) {
      const val = raw[rowIn + 1 + x];
      const a = x >= bpp ? recon[rowOut + x - bpp] : 0;
      const b = y > 0 ? recon[rowOut - stride + x] : 0;
      const c = y > 0 && x >= bpp ? recon[rowOut - stride + x - bpp] : 0;
      let out;
      if (filter === 0) out = val;
      else if (filter === 1) out = (val + a) & 0xff;
      else if (filter === 2) out = (val + b) & 0xff;
      else if (filter === 3) out = (val + ((a + b) >> 1)) & 0xff;
      else if (filter === 4) out = (val + paethPredictor(a, b, c)) & 0xff;
      else throw new Error(`Unsupported PNG filter ${filter}`);
      recon[rowOut + x] = out;
    }
  }

  const rgba = new Uint8Array(width * height * 4);
  if (colorType === 6) {
    rgba.set(recon);
  } else if (colorType === 2) {
    for (let i = 0, j = 0; i < width * height; i += 1, j += 3) {
      const o = i * 4;
      rgba[o] = recon[j];
      rgba[o + 1] = recon[j + 1];
      rgba[o + 2] = recon[j + 2];
      rgba[o + 3] = 255;
    }
  } else if (colorType === 4) {
    for (let i = 0, j = 0; i < width * height; i += 1, j += 2) {
      const o = i * 4;
      const g = recon[j];
      rgba[o] = g;
      rgba[o + 1] = g;
      rgba[o + 2] = g;
      rgba[o + 3] = recon[j + 1];
    }
  } else {
    for (let i = 0; i < width * height; i += 1) {
      const o = i * 4;
      const g = recon[i];
      rgba[o] = g;
      rgba[o + 1] = g;
      rgba[o + 2] = g;
      rgba[o + 3] = 255;
    }
  }
  return { width, height, rgba };
}

/**
 * Sample an evenly spaced grid of pixels from decoded RGBA image data and summarize RGB stats.
 */
export function summarizeRgbaRegion(decoded, grid = 9) {
  const { width, height, rgba } = decoded;
  const samples = [];
  let sumR = 0;
  let sumG = 0;
  let sumB = 0;
  let maxRgb = 0;
  const stepN = Math.max(2, grid);
  for (let gy = 1; gy <= stepN; gy += 1) {
    const py = Math.min(height - 1, Math.max(0, Math.round((gy / (stepN + 1)) * height)));
    for (let gx = 1; gx <= stepN; gx += 1) {
      const px = Math.min(width - 1, Math.max(0, Math.round((gx / (stepN + 1)) * width)));
      const idx = (py * width + px) * 4;
      const r = rgba[idx];
      const g = rgba[idx + 1];
      const b = rgba[idx + 2];
      samples.push([r, g, b]);
      sumR += r;
      sumG += g;
      sumB += b;
      if (r > maxRgb) maxRgb = r;
      if (g > maxRgb) maxRgb = g;
      if (b > maxRgb) maxRgb = b;
    }
  }
  const n = Math.max(1, samples.length);
  const mean = [sumR / n, sumG / n, sumB / n];
  let varSum = 0;
  let maxFlatGrayDist = 0;
  for (const [r, g, b] of samples) {
    varSum += (r - mean[0]) ** 2 + (g - mean[1]) ** 2 + (b - mean[2]) ** 2;
    const dist = Math.abs(r - 84) + Math.abs(g - 84) + Math.abs(b - 84);
    if (dist > maxFlatGrayDist) maxFlatGrayDist = dist;
  }
  const stdDev = Math.sqrt(varSum / (n * 3));
  return {
    width,
    height,
    samples,
    mean,
    maxRgb,
    stdDev,
    isNonBlack: maxRgb > 15 && mean[0] + mean[1] + mean[2] > 12,
    isFlatGray84: stdDev < 1.5 && maxFlatGrayDist < 12,
  };
}

export function meanPixelAbsDiff(a, b) {
  if (a?.rgba && b?.rgba) {
    const len = Math.min(a.rgba.length, b.rgba.length);
    if (len === 0) return 0;
    let diff = 0;
    let pixels = 0;
    for (let i = 0; i + 2 < len; i += 4) {
      diff += (Math.abs(a.rgba[i] - b.rgba[i]) + Math.abs(a.rgba[i + 1] - b.rgba[i + 1]) + Math.abs(a.rgba[i + 2] - b.rgba[i + 2])) / 3;
      pixels += 1;
    }
    return pixels > 0 ? diff / pixels : 0;
  }
  const len = Math.min(a.samples.length, b.samples.length);
  if (len === 0) return 0;
  let diff = 0;
  for (let i = 0; i < len; i += 1) {
    diff +=
      (Math.abs(a.samples[i][0] - b.samples[i][0]) +
        Math.abs(a.samples[i][1] - b.samples[i][1]) +
        Math.abs(a.samples[i][2] - b.samples[i][2])) /
      3;
  }
  return diff / len;
}

export function diffDecodedRgbaStats(a, b) {
  const len = Math.min(a.rgba.length, b.rgba.length);
  if (len < 4) return { meanDiff: 0, maxDiff: 0, changedGt2: 0, totalPixels: 0 };
  let sum = 0;
  let maxDiff = 0;
  let changedGt2 = 0;
  let pixels = 0;
  for (let i = 0; i + 2 < len; i += 4) {
    const dr = Math.abs(a.rgba[i] - b.rgba[i]);
    const dg = Math.abs(a.rgba[i + 1] - b.rgba[i + 1]);
    const db = Math.abs(a.rgba[i + 2] - b.rgba[i + 2]);
    const pxMean = (dr + dg + db) / 3;
    const pxMax = Math.max(dr, dg, db);
    sum += pxMean;
    if (pxMax > maxDiff) maxDiff = pxMax;
    if (pxMax >= 2) changedGt2 += 1;
    pixels += 1;
  }
  return {
    meanDiff: pixels > 0 ? sum / pixels : 0,
    maxDiff,
    changedGt2,
    totalPixels: pixels,
  };
}

/**
 * Minimal zero-dependency Chrome DevTools Protocol WebSocket client using Node's built-in WebSocket.
 */
export class CdpClient {
  constructor(ws) {
    this.ws = ws;
    this.nextId = 1;
    this.pending = new Map();
    this.listeners = new Map();

    ws.addEventListener('message', (event) => {
      const msg = JSON.parse(typeof event.data === 'string' ? event.data : String(event.data));
      if (typeof msg.id === 'number') {
        const entry = this.pending.get(msg.id);
        if (!entry) return;
        this.pending.delete(msg.id);
        clearTimeout(entry.timer);
        if (msg.error) {
          entry.reject(new Error(`CDP ${entry.method} failed: ${msg.error.message || JSON.stringify(msg.error)}`));
        } else {
          entry.resolve(msg.result ?? {});
        }
      } else if (msg.method) {
        const set = this.listeners.get(msg.method);
        if (set) {
          for (const cb of set) cb(msg.params ?? {});
        }
      }
    });

    ws.addEventListener('close', (ev) => {
      for (const [, entry] of this.pending) {
        clearTimeout(entry.timer);
        entry.reject(
          new Error(
            `CDP socket closed during ${entry.method} (code=${ev.code} wasClean=${ev.wasClean} reason=${ev.reason || ''})`,
          ),
        );
      }
      this.pending.clear();
    });
  }

  static async connect(wsUrl, timeoutMs = 15000) {
    const ws = new WebSocket(wsUrl);
    await new Promise((resolve, reject) => {
      const timer = setTimeout(() => reject(new Error(`Timed out connecting to ${wsUrl}`)), timeoutMs);
      ws.addEventListener('open', () => {
        clearTimeout(timer);
        resolve();
      });
      ws.addEventListener('error', (err) => {
        clearTimeout(timer);
        reject(new Error(`WebSocket connection error: ${err?.message || String(err)}`));
      });
    });
    const client = new CdpClient(ws);
    await client.send('Page.enable');
    await client.send('Runtime.enable');
    return client;
  }

  on(method, cb) {
    let set = this.listeners.get(method);
    if (!set) {
      set = new Set();
      this.listeners.set(method, set);
    }
    set.add(cb);
  }

  off(method, cb) {
    this.listeners.get(method)?.delete(cb);
  }

  send(method, params = {}, timeoutMs = 30000) {
    if (this.ws.readyState !== WebSocket.OPEN) {
      return Promise.reject(new Error(`CDP socket not open for ${method}`));
    }
    const id = this.nextId++;
    return new Promise((resolve, reject) => {
      const timer = setTimeout(() => {
        this.pending.delete(id);
        reject(new Error(`CDP ${method} timed out after ${timeoutMs}ms`));
      }, timeoutMs);
      this.pending.set(id, { method, resolve, reject, timer });
      this.ws.send(JSON.stringify({ id, method, params }));
    });
  }

  async evaluate(expression, { awaitPromise = true, returnByValue = true, timeoutMs = 30000 } = {}) {
    const res = await this.send(
      'Runtime.evaluate',
      { expression, awaitPromise, returnByValue },
      timeoutMs,
    );
    if (res.exceptionDetails) {
      const desc =
        res.exceptionDetails.exception?.description ||
        res.exceptionDetails.text ||
        JSON.stringify(res.exceptionDetails);
      throw new Error(`Runtime.evaluate exception: ${desc}`);
    }
    return res.result?.value;
  }

  async mouseMove(x, y, buttons = 0) {
    await this.send('Input.dispatchMouseEvent', {
      type: 'mouseMoved',
      x,
      y,
      button: buttons ? 'left' : 'none',
      buttons,
    });
  }

  async mouseDown(x, y, button = 'left') {
    await this.send('Input.dispatchMouseEvent', {
      type: 'mousePressed',
      x,
      y,
      button,
      buttons: button === 'left' ? 1 : 2,
      clickCount: 1,
    });
  }

  async mouseUp(x, y, button = 'left') {
    await this.send('Input.dispatchMouseEvent', {
      type: 'mouseReleased',
      x,
      y,
      button,
      buttons: 0,
      clickCount: 1,
    });
  }

  async click(x, y) {
    await this.mouseMove(x, y, 0);
    await this.mouseDown(x, y, 'left');
    await this.mouseUp(x, y, 'left');
  }

  async drag(x1, y1, x2, y2, { steps = 8, stepDelayMs = 16, holdMs = 0 } = {}) {
    await this.mouseMove(x1, y1, 0);
    await this.mouseDown(x1, y1, 'left');
    for (let i = 1; i <= steps; i += 1) {
      const t = i / steps;
      const x = x1 + (x2 - x1) * t;
      const y = y1 + (y2 - y1) * t;
      await this.mouseMove(x, y, 1);
      if (stepDelayMs > 0) await new Promise((r) => setTimeout(r, stepDelayMs));
    }
    if (holdMs > 0) await new Promise((r) => setTimeout(r, holdMs));
    await this.mouseUp(x2, y2, 'left');
  }

  async captureScreenshot({ clip, maxDim = 400 } = {}) {
    const params = { format: 'png' };
    if (clip) {
      const w = Math.max(1, Math.floor(clip.width));
      const h = Math.max(1, Math.floor(clip.height));
      const scale = maxDim > 0 ? Math.min(1, maxDim / Math.max(w, h)) : 1;
      params.clip = {
        x: Math.max(0, Math.floor(clip.x)),
        y: Math.max(0, Math.floor(clip.y)),
        width: w,
        height: h,
        scale,
      };
    }
    const res = await this.send('Page.captureScreenshot', params);
    return Buffer.from(res.data, 'base64');
  }

  async captureRgbaRegion(rect, maxDim = 512) {
    const png = await this.captureScreenshot({ clip: rect, maxDim });
    return decodePng(png);
  }

  async sampleRegionPixels(rect, grid = 9) {
    const png = await this.captureScreenshot({ clip: rect, maxDim: 360 });
    return summarizeRgbaRegion(decodePng(png), grid);
  }

  async readCanvasWebGlCenterPixels(selector = 'canvas') {
    return this.evaluate(`(() => {
      const canvas = document.querySelector(${JSON.stringify(selector)});
      if (!canvas) return null;
      const gl = canvas.getContext('webgl2');
      if (!gl) return { width: canvas.width, height: canvas.height, webgl: false };
      return new Promise((resolve) => {
        requestAnimationFrame(() => {
          const w = gl.drawingBufferWidth;
          const h = gl.drawingBufferHeight;
          const px = new Uint8Array(4);
          gl.readPixels(Math.floor(w / 2), Math.floor(h / 2), 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, px);
          resolve({ width: w, height: h, webgl: true, center: [px[0], px[1], px[2], px[3]] });
        });
      });
    })()`);
  }

  close() {
    try {
      this.ws.close();
    } catch {
      // ignore close errors
    }
  }
}
