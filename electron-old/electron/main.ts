import { app, BrowserWindow, dialog } from 'electron';
import path from 'node:path';
import { appLogger } from './electron-src/appLogger';
import { exportQueue } from './electron-src/exportQueue';
import { registerIpc } from './electron-src/ipcHandlers';
import { ensureBridge } from './electron-src/nativeBridge';
import { windowCloseCoordinator } from './electron-src/windowCloseCoordinator';

export { registerIpc };

function failStartup(error: unknown) {
  appLogger.error('APP', 'startup_failed', { error: error instanceof Error ? error.stack : String(error) });
  appLogger.flushSync();
  dialog.showErrorBox('PixelMaster Studio 启动失败', `${String(error)}\n\n日志：${appLogger.getCurrentLogFile()}`);
  app.exit(1);
}

function createWindow() {
  const win = new BrowserWindow({
    width: 1560,
    height: 980,
    minWidth: 1120,
    minHeight: 720,
    backgroundColor: '#121215',
    title: 'PixelMaster Studio',
    webPreferences: {
      preload: path.join(__dirname, 'preload.js'),
      contextIsolation: true,
      nodeIntegration: false,
      sandbox: false,
    },
  });

  windowCloseCoordinator.attachWindow(win);

  const loading = process.env.VITE_DEV_SERVER_URL
    ? win.loadURL(process.env.VITE_DEV_SERVER_URL)
    : win.loadFile(path.resolve(__dirname, '../dist/index.html'));
  if (process.platform === 'win32') void loading.catch(failStartup);
}

if (process.env.PM_ELECTRON_LIBRARY_ONLY !== '1') {
  process.on('uncaughtException', (err) => {
    appLogger.error('APP', 'uncaught_exception', { error: err?.stack || String(err) });
    appLogger.flushSync();
  });
  process.on('unhandledRejection', (reason) => {
    appLogger.error('APP', 'unhandled_rejection', { error: String(reason) });
  });

  const startup = app.whenReady().then(() => {
    appLogger.logStartup();
    if (process.platform === 'win32') ensureBridge();
    registerIpc();
    createWindow();
    app.on('activate', () => {
      if (BrowserWindow.getAllWindows().length === 0) {
        createWindow();
      }
    });
  });
  if (process.platform === 'win32') void startup.catch(failStartup);

  app.on('before-quit', (event) => {
    windowCloseCoordinator.handleBeforeQuit(
      event,
      () => BrowserWindow.getAllWindows(),
      async () => {
        appLogger.info('APP', 'session_quit');
        appLogger.flushSync();
        await exportQueue.shutdown();
      },
      () => app.exit(0),
    );
  });

  app.on('window-all-closed', () => {
    if (process.platform !== 'darwin') {
      app.quit();
    }
  });
}
