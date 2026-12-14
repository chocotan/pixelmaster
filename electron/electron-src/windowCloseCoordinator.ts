import type { BrowserWindow, Dialog, Event as ElectronEvent } from 'electron';

export type CloseRequestReason = 'window-close' | 'app-quit';

export interface CloseConfirmResponse {
  allowClose: boolean;
  error?: string;
}

interface PendingCloseRequest {
  requestId: number;
  win: BrowserWindow;
  resolve: (response: CloseConfirmResponse) => void;
  timer: NodeJS.Timeout;
}

const DEFAULT_CLOSE_TIMEOUT_MS = 15_000;

export class WindowCloseCoordinator {
  private nextRequestId = 1;
  private approvedWindows = new WeakSet<BrowserWindow>();
  private inFlightByWindow = new WeakMap<BrowserWindow, Promise<CloseConfirmResponse>>();
  private pendingRequests = new Map<number, PendingCloseRequest>();
  private quitPromise: Promise<boolean> | null = null;
  private quittingConfirmed = false;

  constructor(private readonly timeoutMs = DEFAULT_CLOSE_TIMEOUT_MS) {}

  isApproved(win: BrowserWindow): boolean {
    return this.approvedWindows.has(win);
  }

  attachWindow(win: BrowserWindow): void {
    win.on('close', (event) => {
      if (this.quittingConfirmed || this.approvedWindows.has(win)) return;
      event.preventDefault();
      void this.confirmWindowClose(win, 'window-close').then((res) => {
        if (!res.allowClose || win.isDestroyed()) return;
        this.approvedWindows.add(win);
        win.close();
      });
    });

    win.on('closed', () => {
      for (const [id, entry] of this.pendingRequests) {
        if (entry.win !== win) continue;
        clearTimeout(entry.timer);
        this.pendingRequests.delete(id);
        entry.resolve({ allowClose: false, error: 'Window closed before save confirmation' });
      }
    });
  }

  confirmWindowClose(win: BrowserWindow, reason: CloseRequestReason): Promise<CloseConfirmResponse> {
    if (this.approvedWindows.has(win)) {
      return Promise.resolve({ allowClose: true });
    }
    if (win.isDestroyed() || win.webContents.isDestroyed()) {
      return Promise.resolve({ allowClose: true });
    }
    const existing = this.inFlightByWindow.get(win);
    if (existing) return existing;

    const requestId = this.nextRequestId++;
    const promise = new Promise<CloseConfirmResponse>((resolve) => {
      const timer = setTimeout(() => {
        const entry = this.pendingRequests.get(requestId);
        if (!entry) return;
        this.pendingRequests.delete(requestId);
        resolve({ allowClose: false, error: '保存确认超时，已阻止关闭窗口，请重试保存。' });
      }, this.timeoutMs);

      this.pendingRequests.set(requestId, { requestId, win, resolve, timer });
      try {
        win.webContents.send('pm:app:closeRequest', requestId, reason);
      } catch (err) {
        clearTimeout(timer);
        this.pendingRequests.delete(requestId);
        resolve({ allowClose: false, error: String(err) });
      }
    }).finally(() => {
      if (this.inFlightByWindow.get(win) === promise) {
        this.inFlightByWindow.delete(win);
      }
    });

    this.inFlightByWindow.set(win, promise);
    return promise;
  }

  /** Only an active matching requestId may settle its pending confirmation; stale responses are ignored. */
  handleCloseResponse(requestId: number, response: CloseConfirmResponse): void {
    const entry = this.pendingRequests.get(requestId);
    if (!entry) return;
    clearTimeout(entry.timer);
    this.pendingRequests.delete(requestId);
    entry.resolve({
      allowClose: Boolean(response?.allowClose),
      error: typeof response?.error === 'string' ? response.error : undefined,
    });
  }

  handleBeforeQuit(
    event: ElectronEvent,
    getWindows: () => BrowserWindow[],
    onApprovedQuit: () => Promise<void>,
    onExit: () => void,
  ): void {
    if (this.quittingConfirmed) return;
    event.preventDefault();
    if (this.quitPromise) return;

    this.quitPromise = (async () => {
      const windows = getWindows().filter((w) => !w.isDestroyed());
      for (const win of windows) {
        if (this.approvedWindows.has(win)) continue;
        const res = await this.confirmWindowClose(win, 'app-quit');
        if (!res.allowClose) {
          return false;
        }
        this.approvedWindows.add(win);
      }
      this.quittingConfirmed = true;
      await onApprovedQuit();
      onExit();
      return true;
    })().finally(() => {
      if (!this.quittingConfirmed) {
        this.quitPromise = null;
      }
    });
  }

  async promptUnsavedCloseDialog(
    win: BrowserWindow | undefined,
    dialog: Dialog,
  ): Promise<'save' | 'discard' | 'cancel'> {
    const options: Electron.MessageBoxOptions = {
      type: 'warning',
      title: '存在未保存的编辑',
      message: '当前照片尚未归属任何工程，关闭前是否保存为新工程？',
      detail: '选择“保存为工程”将创建新工程并保存当前所有编辑；选择“放弃更改”将直接关闭窗口。',
      buttons: ['保存为工程', '放弃更改', '取消'],
      defaultId: 0,
      cancelId: 2,
      noLink: true,
    };
    const { response } = win && !win.isDestroyed()
      ? await dialog.showMessageBox(win, options)
      : await dialog.showMessageBox(options);
    if (response === 0) return 'save';
    if (response === 1) return 'discard';
    return 'cancel';
  }
}

export const windowCloseCoordinator = new WindowCloseCoordinator();
