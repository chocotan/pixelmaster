//! Latest-only thumbnail requests, independent from full viewport rendering.
use super::Foreground;
use anyhow::Result;
use std::{
    path::PathBuf,
    sync::{mpsc, Arc, Condvar, Mutex},
    thread,
};

const THUMBNAIL_EDGE: u32 = 1600;

enum Request {
    Load { source: u64, path: PathBuf },
    Stop,
}

#[derive(Default)]
struct Pending {
    request: Mutex<Option<Request>>,
    ready: Condvar,
}

impl Pending {
    fn replace(&self, request: Request) {
        let mut pending = self.request.lock().unwrap_or_else(|e| e.into_inner());
        *pending = Some(request);
        self.ready.notify_one();
    }

    fn take(&self) -> Request {
        let mut pending = self.request.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            if let Some(request) = pending.take() {
                return request;
            }
            pending = self.ready.wait(pending).unwrap_or_else(|e| e.into_inner());
        }
    }
}

pub(super) struct FastPreview {
    pending: Arc<Pending>,
    images: mpsc::Receiver<(u64, egui::ColorImage)>,
}

impl FastPreview {
    pub(super) fn start(
        ctx: egui::Context,
        foreground: Arc<Foreground>,
    ) -> Result<(Self, thread::JoinHandle<()>)> {
        let pending = Arc::new(Pending::default());
        let requests = pending.clone();
        let (send, images) = mpsc::channel();
        let handle = thread::Builder::new()
            .name("pm-fast-preview".into())
            .stack_size(4 << 20)
            .spawn(move || {
                while let Request::Load { source, path } = requests.take() {
                    if foreground.current() != source {
                        continue;
                    }
                    let Ok(raw) = pm_engine::decode::thumbnail(&path, THUMBNAIL_EDGE) else {
                        continue;
                    };
                    if foreground.current() != source {
                        continue;
                    }
                    let Ok(img) = image::load_from_memory(&raw) else {
                        continue;
                    };
                    if foreground.current() != source {
                        continue;
                    }
                    let rgb = img.into_rgb8();
                    let pixels = egui::ColorImage::from_rgb(
                        [rgb.width() as usize, rgb.height() as usize],
                        &rgb,
                    );
                    let _ = send.send((source, pixels));
                    ctx.request_repaint();
                }
            })?;
        Ok((Self { pending, images }, handle))
    }

    pub(super) fn request(&self, source: u64, path: PathBuf) {
        if source != 0 {
            self.pending.replace(Request::Load { source, path });
        }
    }

    pub(super) fn stop(&self) {
        self.pending.replace(Request::Stop);
    }

    pub(super) fn poll(&self) -> Option<(u64, egui::ColorImage)> {
        let mut latest = None;
        while let Ok(item) = self.images.try_recv() {
            latest = Some(item);
        }
        latest
    }
}
