const { app, BrowserWindow } = require('electron');
const fs = require('node:fs');
const path = require('node:path');
process.env.PM_ELECTRON_LIBRARY_ONLY = '1';
const { registerIpc } = require('../dist-electron/main.js');

const repoRoot = path.resolve(__dirname, '../..');
const rawPath = path.join(repoRoot, 'example-arw/DSC08947.ARW');
const outJpg = '/tmp/pm-electron-smoke-export.jpg';

app.commandLine.appendSwitch('no-sandbox');
app.commandLine.appendSwitch('disable-gpu-sandbox');

app.whenReady().then(async () => {
  registerIpc();
  const win = new BrowserWindow({
    width: 1440,
    height: 920,
    show: false,
    webPreferences: {
      preload: path.join(__dirname, '../dist-electron/preload.js'),
      contextIsolation: true,
      nodeIntegration: false,
      sandbox: false,
    },
  });

  process.argv.push(`--open=${rawPath}`);
  await win.loadFile(path.join(__dirname, '../dist/index.html'));

  const result = await win.webContents.executeJavaScript(`
    (async () => {
      const waitFor = async (fn, ms = 30000) => {
        const deadline = Date.now() + ms;
        while (Date.now() < deadline) {
          const val = fn();
          if (val) return val;
          await new Promise((r) => setTimeout(r, 100));
        }
        throw new Error('Timed out waiting for condition');
      };

      const canvas = await waitFor(() => {
        const c = document.querySelector('canvas');
        return c && c.width > 500 && c.height > 500 ? c : null;
      });
      const ctx = canvas.getContext('2d');
      const baselinePx = Array.from(ctx.getImageData(Math.floor(canvas.width / 2), Math.floor(canvas.height / 2), 1, 1).data);

      // Run real AI face/pose/mask analysis
      const ai = await window.pixelmaster.analyzePhoto();

      // Switch to Portrait tab and confirm newly wired controls appear
      const buttons = Array.from(document.querySelectorAll('button'));
      const portraitTab = buttons.find((b) => b.textContent && b.textContent.includes('人像'));
      portraitTab.click();
      await new Promise((r) => setTimeout(r, 100));
      const hasBodySlim = document.body.innerText.includes('AI 全身瘦身');
      const hasSilkworm = document.body.innerText.includes('卧蚕提亮');
      const hasLongLegs = document.body.innerText.includes('大长腿');

      // Render adjusted frame via real IPC with fade + silkworm + exposure
      const def = JSON.parse(await window.pixelmaster.defaultParamsJson());
      const adjusted = { ...def, exposure: 0.7, fade: 60, silkworm: 75, bodySlim: 40, softGlow: 35 };
      const adjFrame = await window.pixelmaster.renderPreview({
        paramsJson: JSON.stringify(adjusted),
        curvesJson: null,
        localCurvesJson: null,
        maxWidth: 1024,
        maxHeight: 1024,
        neutralCompare: false,
      });

      const exp = await window.pixelmaster.exportPhoto({
        outPath: ${JSON.stringify(outJpg)},
        paramsJson: JSON.stringify(adjusted),
        curvesJson: null,
        localCurvesJson: null,
        format: 'jpg',
        quality: 92,
      });

      return {
        canvasWidth: canvas.width,
        canvasHeight: canvas.height,
        baselinePx,
        ai,
        hasBodySlim,
        hasSilkworm,
        hasLongLegs,
        adjWidth: adjFrame.width,
        adjHeight: adjFrame.height,
        adjRgbaLen: adjFrame.rgba.length,
        adjGpuMs: adjFrame.gpuMs,
        exp,
      };
    })()
  `);

  if (!result.hasBodySlim || !result.hasSilkworm || !result.hasLongLegs) {
    throw new Error('Missing expected portrait UI labels in Electron DOM');
  }
  if (!fs.existsSync(outJpg) || fs.statSync(outJpg).size < 100000) {
    throw new Error('Exported JPEG missing or unexpectedly small');
  }
  fs.unlinkSync(outJpg);
  console.log('ELECTRON_E2E_PASS:', JSON.stringify(result));
  app.exit(0);
}).catch((err) => {
  console.error('ELECTRON_E2E_FAIL:', err);
  app.exit(1);
});
