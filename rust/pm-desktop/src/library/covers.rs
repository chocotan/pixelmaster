use crate::i18n::is_en;
use egui::{self, ColorImage, TextureHandle};
use std::{
    collections::{HashMap, HashSet, VecDeque},
    path::{Path, PathBuf},
    sync::{mpsc, Arc, Condvar, Mutex},
    thread,
};

type Image = Result<ColorImage, String>;

const COVER_WORKERS: usize = 4;
const COVER_QUEUE_CAP: usize = 64;
const COVER_CACHE_MAX: usize = 192;
const COVER_CACHE_KEEP: usize = 128;

#[derive(Default)]
struct QueueState {
    pending: VecDeque<PathBuf>,
    in_flight: HashSet<PathBuf>,
    closed: bool,
}

#[derive(Default)]
struct SharedQueue {
    state: Mutex<QueueState>,
    wake: Condvar,
}

struct CoverPool {
    shared: Arc<SharedQueue>,
    rx: mpsc::Receiver<(PathBuf, Image)>,
}

impl Drop for CoverPool {
    fn drop(&mut self) {
        let mut state = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
        state.closed = true;
        state.pending.clear();
        drop(state);
        self.shared.wake.notify_all();
    }
}

impl CoverPool {
    fn new(ctx: egui::Context) -> Self {
        let shared = Arc::new(SharedQueue::default());
        let (tx, rx) = mpsc::channel();
        for idx in 0..COVER_WORKERS {
            let queue = Arc::clone(&shared);
            let tx = tx.clone();
            let ctx = ctx.clone();
            let _ = thread::Builder::new()
                .name(format!("pm-cover-{idx}"))
                .spawn(move || loop {
                    let next = {
                        let mut guard = queue.state.lock().unwrap_or_else(|e| e.into_inner());
                        loop {
                            if guard.closed {
                                return;
                            }
                            // LIFO: 优先解码当前视口最后请求的可见项目封面，快速跳过已滚出视口的旧项。
                            if let Some(path) = guard.pending.pop_back() {
                                break path;
                            }
                            guard = queue.wake.wait(guard).unwrap_or_else(|e| e.into_inner());
                        }
                    };
                    let decoded = decode(&next).map_err(|e| format!("{e:#}"));
                    {
                        let mut guard = queue.state.lock().unwrap_or_else(|e| e.into_inner());
                        guard.in_flight.remove(&next);
                    }
                    if tx.send((next, decoded)).is_err() {
                        return;
                    }
                    ctx.request_repaint();
                });
        }
        Self { shared, rx }
    }

    fn request(&self, path: &Path) {
        let mut guard = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
        if guard.closed {
            return;
        }
        if guard.in_flight.contains(path) {
            // 若仍在排队尚未开始解码，将其提升到队尾（最高优先级）。
            if let Some(pos) = guard.pending.iter().position(|p| p == path) {
                if let Some(item) = guard.pending.remove(pos) {
                    guard.pending.push_back(item);
                }
            }
            return;
        }
        if guard.pending.len() >= COVER_QUEUE_CAP {
            if let Some(evicted) = guard.pending.pop_front() {
                guard.in_flight.remove(&evicted);
            }
        }
        let owned = path.to_owned();
        guard.in_flight.insert(owned.clone());
        guard.pending.push_back(owned);
        drop(guard);
        self.shared.wake.notify_one();
    }
}

#[derive(Default)]
pub(super) struct Covers {
    ready: HashMap<PathBuf, (u64, Result<TextureHandle, String>)>,
    pool: Option<CoverPool>,
    generation: u64,
}

fn decode(path: &Path) -> anyhow::Result<ColorImage> {
    anyhow::ensure!(
        path.is_file(),
        "{}",
        if is_en() {
            format!("Cover source missing or drive disconnected: {}", path.display())
        } else {
            format!("封面原图缺失或移动硬盘未连接 {}", path.display())
        }
    );
    let jpeg = pm_engine::decode::thumbnail(path, 360)?;
    let rgb = image::load_from_memory(&jpeg)?.into_rgb8();
    Ok(ColorImage::from_rgb(
        [rgb.width() as usize, rgb.height() as usize],
        &rgb,
    ))
}

impl Covers {
    pub fn poll(&mut self, ctx: &egui::Context) {
        let Some(pool) = &self.pool else {
            return;
        };
        while let Ok((path, result)) = pool.rx.try_recv() {
            self.generation = self.generation.wrapping_add(1);
            let texture = result.map(|image| {
                ctx.load_texture("project-cover", image, egui::TextureOptions::LINEAR)
            });
            self.ready.insert(path, (self.generation, texture));
        }
    }

    /// 刷新项目列表时保留已解码的封面纹理（避免重命名/删除/下拉菜单闪烁），仅清理失败项以便重连硬盘后自动重试。
    pub fn retain_on_refresh(&mut self) {
        self.ready.retain(|_, (_, entry)| entry.is_ok());
    }

    /// 精确移除单个已删除项目的封面缓存条目，不影响其余项目缩略图。
    pub fn remove(&mut self, path: &Path) {
        self.ready.remove(path);
    }

    // 并行调度当前可见视口的封面，滚动后按 LIFO 优先响应当前屏幕。
    pub fn get(
        &mut self,
        ctx: &egui::Context,
        path: &Path,
    ) -> Option<&Result<TextureHandle, String>> {
        if !self.ready.contains_key(path) {
            let pool = self.pool.get_or_insert_with(|| CoverPool::new(ctx.clone()));
            pool.request(path);
        }
        self.ready.get(path).map(|(_, entry)| entry)
    }

    pub fn trim(&mut self, visible_items: &[&super::list::Item]) {
        if self.ready.len() <= COVER_CACHE_MAX {
            return;
        }
        let visible: HashSet<_> = visible_items
            .iter()
            .filter_map(|item| item.photos.as_ref().ok()?.cover.as_deref())
            .collect();
        let mut ranks: Vec<u64> = self
            .ready
            .iter()
            .filter(|(k, _)| !visible.contains(k.as_path()))
            .map(|(_, (gen, _))| *gen)
            .collect();
        ranks.sort_unstable();
        let keep_extra = COVER_CACHE_KEEP.saturating_sub(visible.len());
        let min_gen = ranks
            .get(ranks.len().saturating_sub(keep_extra))
            .copied()
            .unwrap_or(u64::MAX);
        self.ready
            .retain(|key, (gen, _)| visible.contains(key.as_path()) || *gen >= min_gen);
    }
}
