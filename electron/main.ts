import { app, BrowserWindow } from 'electron';
import path from 'node:path';
import { appLogger } from './electron-src/appLogger';
import { exportQueue } from './electron-src/exportQueue';
import { registerIpc } from './electron-src/ipcHandlers';
import { windowCloseCoordinator } from './electron-src/windowCloseCoordinator';

export { registerIpc };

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

  if (process.env.VITE_DEV_SERVER_URL) {
    void win.loadURL(process.env.VITE_DEV_SERVER_URL);
  } else {
    void win.loadFile(path.resolve(__dirname, '../dist/index.html'));
  }
}

if (process.env.PM_ELECTRON_LIBRARY_ONLY !== '1') {
  process.on('uncaughtException', (err) => {
    appLogger.error('APP', 'uncaught_exception', { error: err?.stack || String(err) });
    appLogger.flushSync();
  });
  process.on('unhandledRejection', (reason) => {
    appLogger.error('APP', 'unhandled_rejection', { error: String(reason) });
  });

  void app.whenReady().then(() => {
    appLogger.logStartup();
    registerIpc();
    createWindow();
    app.on('activate', () => {
      if (BrowserWindow.getAllWindows().length === 0) {
        createWindow();
      }
    });
  });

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
