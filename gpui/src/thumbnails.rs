use std::{
    collections::{BTreeMap, HashMap, HashSet},
    hash::Hash,
    path::PathBuf,
    sync::{
        atomic::{AtomicU64, Ordering},
        mpsc, Arc, Mutex,
    },
    thread,
};

use gpui_kit::{canvas, Image, ImageFormat, IntoElement, Styled};

const MAX_PENDING: usize = 32;
const MAX_FAILURES: usize = 256;

// Adapted from LightCraft crates/preview/src/lru.rs, MIT.
// Copyright (c) 2026 ArtCraft Team and the LightCraft contributors.
// See docs/third-party/lightcraft-LICENSE-MIT.txt.
// Only the operations used by these two caches are retained.
struct Lru<K, V> {
    map: HashMap<K, (V, usize, u64)>,
    order: BTreeMap<u64, K>,
    tick: u64,
    cost: usize,
    budget: usize,
}

impl<K: Eq + Hash + Clone, V> Lru<K, V> {
    fn new(budget: usize) -> Self {
        Self {
            map: HashMap::new(),
            order: BTreeMap::new(),
            tick: 0,
            cost: 0,
            budget,
        }
    }

    fn contains(&self, key: &K) -> bool {
        self.map.contains_key(key)
    }

    fn peek(&self, key: &K) -> Option<&V> {
        self.map.get(key).map(|entry| &entry.0)
    }

    fn get(&mut self, key: &K) -> Option<&V> {
        let entry = self.map.get_mut(key)?;
        self.order.remove(&entry.2);
        self.tick += 1;
        entry.2 = self.tick;
        self.order.insert(self.tick, key.clone());
        Some(&entry.0)
    }

    fn insert(&mut self, key: K, value: V, cost: usize) {
        if let Some((_, old_cost, tick)) = self.map.remove(&key) {
            self.order.remove(&tick);
            self.cost -= old_cost;
        }
        self.tick += 1;
        self.order.insert(self.tick, key.clone());
        self.map.insert(key, (value, cost, self.tick));
        self.cost += cost;
        while self.cost > self.budget && self.map.len() > 1 {
            let Some((_, oldest)) = self.order.pop_first() else {
                break;
            };
            if let Some((_, cost, _)) = self.map.remove(&oldest) {
                self.cost -= cost;
            }
        }
    }
}

#[derive(Clone)]
pub struct ThumbnailCache {
    images: Arc<Mutex<Lru<PathBuf, Arc<Image>>>>,
    pending: Arc<Mutex<HashSet<PathBuf>>>,
    failed: Arc<Mutex<Lru<PathBuf, ()>>>,
    tx: mpsc::Sender<PathBuf>,
    revision: Arc<AtomicU64>,
}

impl ThumbnailCache {
    pub fn new() -> Self {
        let (tx, rx) = mpsc::channel::<PathBuf>();
        let images = Arc::new(Mutex::new(Lru::new(pm_render_contract::memory::rendered_budget(
            pm_render_contract::memory::cache_share(pm_render_contract::memory::budget())))));
        let pending = Arc::new(Mutex::new(HashSet::new()));
        let failed = Arc::new(Mutex::new(Lru::new(MAX_FAILURES)));
        let worker_failed = failed.clone();
        let worker_images = images.clone();
        let worker_pending = pending.clone();
        let revision = Arc::new(AtomicU64::new(0));
        let worker_revision = revision.clone();
        thread::Builder::new()
            .name("pixelmaster-thumbnails".into())
            .spawn(move || {
                while let Ok(path) = rx.recv() {
                    if let Ok(bytes) = pm_render_contract::memory::in_background(||pm_engine::thumbnail(&path, 256)) {
                        // Account for the JPEG and a worst-case 256-square RGBA decode.
                        // This bounds our retained images, not GPUI's separate texture cache.
                        let cost = bytes.len().saturating_add(256 * 256 * 4);
                        worker_images.lock().expect("thumbnail cache lock").insert(
                            path.clone(),
                            Arc::new(Image::from_bytes(ImageFormat::Jpeg, bytes)),
                            cost,
                        );
                    } else {
                        worker_failed.lock().expect("thumbnail failed lock").insert(
                            path.clone(),
                            (),
                            1,
                        );
                    }
                    worker_revision.fetch_add(1, Ordering::Release);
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
            failed,
            tx,
            revision,
        }
    }

    pub fn revision(&self) -> u64 {
        self.revision.load(Ordering::Acquire)
    }

    pub fn request(&self, path: &PathBuf) {
        if self.is_failed(path)
            || self
                .images
                .lock()
                .expect("thumbnail cache lock")
                .get(path)
                .is_some()
        {
            return;
        }
        let mut pending = self.pending.lock().expect("thumbnail pending lock");
        if pending.len() >= MAX_PENDING || !pending.insert(path.clone()) {
            return;
        }
        if self.tx.send(path.clone()).is_err() {
            pending.remove(path);
        }
    }

    /// Attach to a relative item; prepaint includes the scroll container's clip.
    pub fn visible_request(&self, path: PathBuf) -> impl IntoElement {
        let cache = self.clone();
        canvas(
            move |bounds, window, _| {
                if bounds.intersects(&window.content_mask().bounds) {
                    cache.request(&path);
                }
            },
            |_, _, _, _| {},
        )
        .absolute()
        .top_0()
        .left_0()
        .size_full()
    }

    pub fn is_failed(&self, path: &PathBuf) -> bool {
        self.failed
            .lock()
            .expect("thumbnail failed lock")
            .contains(path)
    }

    pub fn get(&self, path: &PathBuf) -> Option<Arc<Image>> {
        self.images
            .lock()
            .expect("thumbnail cache lock")
            .peek(path)
            .cloned()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn missing_thumbnail_reaches_a_terminal_state() {
        let cache = ThumbnailCache::new();
        let path =
            std::env::temp_dir().join(format!("pixelmaster-missing-{}.raw", std::process::id()));
        assert!(!path.exists());
        cache.request(&path);
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(3);
        while cache.revision() == 0 && std::time::Instant::now() < deadline {
            thread::sleep(std::time::Duration::from_millis(10));
        }
        assert!(cache.is_failed(&path));
        assert_eq!(cache.revision(), 1);
        assert!(cache.get(&path).is_none());
        cache.request(&path);
        assert_eq!(cache.revision(), 1);
    }

    #[test]
    fn cache_evicts_by_cost_and_keeps_recently_used_images() {
        let mut cache = Lru::new(6);
        cache.insert("a", 1, 3);
        cache.insert("b", 2, 3);
        assert_eq!(cache.get(&"a"), Some(&1));
        cache.insert("c", 3, 3);
        assert!(!cache.contains(&"b"));
        assert!(cache.cost <= cache.budget);
        cache.insert("a", 4, 2);
        assert_eq!(cache.cost, 5);
        cache.insert("large", 5, 10);
        assert_eq!(cache.map.len(), 1);
        assert_eq!(cache.get(&"large"), Some(&5));
    }

    #[test]
    fn offscreen_reads_preserve_recency_and_visible_requests_touch() {
        let cache = ThumbnailCache::new();
        let paths = ["a", "b", "c", "d"].map(PathBuf::from);
        let image = Arc::new(Image::from_bytes(ImageFormat::Jpeg, Vec::<u8>::new()));
        {
            let mut images = cache.images.lock().unwrap();
            *images = Lru::new(2);
            images.insert(paths[0].clone(), image.clone(), 1);
            images.insert(paths[1].clone(), image.clone(), 1);
        }
        assert!(cache.get(&paths[0]).is_some());
        assert!(cache.get(&paths[0]).is_some());
        cache
            .images
            .lock()
            .unwrap()
            .insert(paths[2].clone(), image.clone(), 1);
        assert!(cache.get(&paths[0]).is_none());
        assert!(cache.get(&paths[1]).is_some());
        cache.request(&paths[1]);
        assert!(cache.pending.lock().unwrap().is_empty());
        cache
            .images
            .lock()
            .unwrap()
            .insert(paths[3].clone(), image, 1);
        assert!(cache.get(&paths[1]).is_some());
        assert!(cache.get(&paths[2]).is_none());
    }

    #[test]
    fn full_pending_queue_can_retry_after_room_is_available() {
        let cache = ThumbnailCache::new();
        let path = PathBuf::from("queue-retry.raw");
        let mut pending = cache.pending.lock().unwrap();
        pending.extend((0..MAX_PENDING).map(|i| PathBuf::from(format!("queued-{i}"))));
        drop(pending);
        cache.request(&path);
        assert!(!cache.pending.lock().unwrap().contains(&path));
        cache.pending.lock().unwrap().clear();
        cache.request(&path);
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(3);
        while cache.revision() == 0 && std::time::Instant::now() < deadline {
            thread::sleep(std::time::Duration::from_millis(10));
        }
        assert!(cache.is_failed(&path));
    }
}
