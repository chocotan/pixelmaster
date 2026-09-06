use std::{collections::{HashMap, HashSet}, path::PathBuf, sync::{atomic::{AtomicU64, Ordering}, mpsc, Arc, Mutex}, thread};

use gpui_kit::{Image, ImageFormat};

#[derive(Clone)]
pub struct ThumbnailCache {
    images: Arc<Mutex<HashMap<PathBuf, Arc<Image>>>>,
    pending: Arc<Mutex<HashSet<PathBuf>>>,
    tx: mpsc::Sender<PathBuf>,
    revision: Arc<AtomicU64>,
}

impl ThumbnailCache {
    pub fn new() -> Self {
        let (tx, rx) = mpsc::channel::<PathBuf>();
        let images = Arc::new(Mutex::new(HashMap::new()));
        let pending = Arc::new(Mutex::new(HashSet::new()));
        let worker_images = images.clone();
        let worker_pending = pending.clone();
        let revision = Arc::new(AtomicU64::new(0));
        let worker_revision = revision.clone();
        thread::Builder::new()
            .name("pixelmaster-thumbnails".into())
            .spawn(move || {
                while let Ok(path) = rx.recv() {
                    if let Ok(bytes) = pm_engine::thumbnail(&path, 256) {
                        worker_images
                            .lock()
                            .expect("thumbnail cache lock")
                            .insert(path.clone(), Arc::new(Image::from_bytes(ImageFormat::Jpeg, bytes)));
                        worker_revision.fetch_add(1, Ordering::Release);
                    }
                    worker_pending
                        .lock()
                        .expect("thumbnail pending lock")
                        .remove(&path);
                }
            })
            .expect("failed to start thumbnail thread");
        Self {
            images,
            pending,
            tx,
            revision,
        }
    }

    pub fn revision(&self) -> u64 {
        self.revision.load(Ordering::Acquire)
    }

    pub fn request(&self, path: &PathBuf) {
        if self.images.lock().expect("thumbnail cache lock").contains_key(path) {
            return;
        }
        let mut pending = self.pending.lock().expect("thumbnail pending lock");
        if !pending.insert(path.clone()) {
            return;
        }
        if self.tx.send(path.clone()).is_err() {
            pending.remove(path);
        }
    }

    pub fn get(&self, path: &PathBuf) -> Option<Arc<Image>> {
        self.images
            .lock()
            .expect("thumbnail cache lock")
            .get(path)
            .cloned()
    }
}
