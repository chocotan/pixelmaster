use super::Desktop;
use crate::{
    beauty,
    filmstrip::THUMB_EDGE,
    i18n::{is_en, tr},
    models,
};
use pm_sdk::{BackgroundCacheHandle, CancellationToken, PipelineCacheSlotKind, Session};
use std::{
    path::PathBuf,
    sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering},
        mpsc, Arc, Mutex, OnceLock,
    },
    thread,
    time::{Duration, Instant},
};

// 串行保护不同轮次后台准备线程：取消旧任务时主线程零阻塞，新任务在后台排队等待旧 C++ 解码结束。
static PREP_GATE: OnceLock<Mutex<()>> = OnceLock::new();

#[derive(Default)]
pub(super) struct Preparation {
    run: Option<Run>,
    total: usize,
    done: usize,
    cached: usize,
    failed: usize,
    error: Option<String>,
    cancelled: bool,
}

struct Photo {
    path: PathBuf,
    effects: anyhow::Result<Vec<beauty::Effect>>,
}

struct Run {
    cancel: CancellationToken,
    events: mpsc::Receiver<Event>,
    active_cursor: Arc<AtomicUsize>,
    foreground_busy: Arc<AtomicBool>,
}

impl Drop for Run {
    fn drop(&mut self) {
        // 非阻塞取消：绝不在主 UI 线程调用 worker.join()，防止 LibRaw 解码期间卡顿 1–2 秒。
        self.cancel.cancel();
    }
}

#[derive(Debug)]
enum Event {
    Photo(Result<bool, String>),
    InitFailed(String),
    Cancelled,
    Finished,
}

fn pick_next_outward(remaining: &[Option<Photo>], center: usize) -> Option<usize> {
    let n = remaining.len();
    if n == 0 {
        return None;
    }
    let center = center.min(n - 1);
    if remaining[center].is_some() {
        return Some(center);
    }
    for dist in 1..n {
        if let Some(right) = center.checked_add(dist).filter(|&i| i < n) {
            if remaining[right].is_some() {
                return Some(right);
            }
        }
        if let Some(left) = center.checked_sub(dist) {
            if remaining[left].is_some() {
                return Some(left);
            }
        }
    }
    None
}

impl Desktop {
    pub(super) fn prepare_project(&mut self, ctx: &egui::Context) {
        if let Some(run) = &self.workspace.preparation.run {
            run.cancel.cancel();
            return;
        }
        let Some(doc) = self.doc.as_ref() else { return };
        let photos = doc
            .project
            .photos
            .iter()
            .map(|photo| Photo {
                path: photo.path.clone(),
                effects: pm_sdk::validate_retouch_availability(&photo.params)
                    .map(|()| beauty::active_models(&photo.params).collect()),
            })
            .collect();
        let cache = self
            .strip
            .cache
            .clone()
            .or_else(|| self.worker.cache_handle());
        match Preparation::start(ctx.clone(), photos, self.editor.index, cache) {
            Ok(preparation) => {
                self.workspace.preparation = preparation;
            }
            Err(error) => {
                self.error = Some(if is_en() {
                    format!("Failed to start project preparation · {error}")
                } else {
                    format!("无法开始准备项目 · {error}")
                });
            }
        }
    }
}

impl Preparation {
    fn start(
        ctx: egui::Context,
        photos: Vec<Photo>,
        initial_index: usize,
        cache: Option<BackgroundCacheHandle>,
    ) -> std::io::Result<Self> {
        let (tx, events) = mpsc::channel();
        let total = photos.len();
        let cancel = CancellationToken::default();
        let token = cancel.clone();
        let active_cursor = Arc::new(AtomicUsize::new(initial_index));
        let cursor_ref = Arc::clone(&active_cursor);
        let foreground_busy = Arc::new(AtomicBool::new(false));
        let fg_ref = Arc::clone(&foreground_busy);

        thread::Builder::new()
            .name("pm-project-prep".into())
            .stack_size(8 << 20)
            .spawn(move || {
                let trace = std::env::var_os("PM_DESKTOP_TRACE").is_some();
                let finish = |event| {
                    if trace {
                        eprintln!("[project-prep] result={event:?} total={total}");
                    }
                    let _ = tx.send(event);
                    ctx.request_repaint();
                };
                let gate = PREP_GATE.get_or_init(|| Mutex::new(()));
                let _guard = gate.lock().unwrap_or_else(|e| e.into_inner());
                if cancel.is_cancelled() {
                    return finish(Event::Cancelled);
                }

                // Gallery preparation can acquire the compute device without a display session.
                let config = models::config(PipelineCacheSlotKind::Worker);
                let retouch_dir = config.retouch_models_dir.clone();
                let cache = match cache {
                    Some(cache) => cache,
                    None => match Session::new(config) {
                        Ok(session) => session.background_cache_handle(),
                        Err(e) => {
                            return finish(Event::InitFailed(if is_en() {
                                format!("Failed to initialize cache · {e:#}")
                            } else {
                                format!("初始化缓存失败 · {e:#}")
                            }));
                        }
                    },
                };
                // 每轮准备仅捕获一次模型目录快照，避免 2,000 张项目重复扫描 4,000 次。
                let catalog = match pm_sdk::ModelCatalogSnapshot::capture() {
                    Ok(snapshot) => snapshot,
                    Err(e) => {
                        return finish(Event::InitFailed(if is_en() {
                            format!("Failed to read models directory · {e:#}")
                        } else {
                            format!("读取模型目录失败 · {e:#}")
                        }));
                    }
                };
                let _catalog_guard = catalog.enter();

                let mut remaining: Vec<Option<Photo>> = photos.into_iter().map(Some).collect();
                // 动态以当前浏览照片为中心向外扩散（center, +1, -1, +2, -2...），并在前台切图时主动让路。
                while pick_next_outward(&remaining, cursor_ref.load(Ordering::Acquire)).is_some() {
                    if cancel.is_cancelled() {
                        return finish(Event::Cancelled);
                    }
                    let yield_start = Instant::now();
                    while fg_ref.load(Ordering::Acquire)
                        && yield_start.elapsed() < Duration::from_millis(1500)
                    {
                        if cancel.is_cancelled() {
                            return finish(Event::Cancelled);
                        }
                        thread::sleep(Duration::from_millis(25));
                    }
                    // 让路结束后再次读取最新焦点的照片，优先服务用户刚切到的位置。
                    let Some(index) =
                        pick_next_outward(&remaining, cursor_ref.load(Ordering::Acquire))
                    else {
                        break;
                    };
                    let Some(Photo { path, effects }) = remaining[index].take() else {
                        continue;
                    };
                    if cancel.is_cancelled() {
                        return finish(Event::Cancelled);
                    }
                    if trace {
                        eprintln!("[project-prep] request={index} scope=Base total={total}");
                    }
                    let prepare = || {
                        let effects = effects?;
                        models::verify_beauty(&catalog, retouch_dir.as_deref(), effects)?;
                        cache.prepare_local_photo(&path, THUMB_EDGE, &cancel)
                    };
                    let result = match prepare() {
                        Err(e) if e.is::<pm_sdk::SdkCancellation>() || cancel.is_cancelled() => {
                            return finish(Event::Cancelled);
                        }
                        Err(e) => Err(format!("{} · {e:#}", path.display())),
                        Ok(hit) => Ok(hit),
                    };
                    if trace {
                        eprintln!(
                            "[project-prep] scope=Base cached={result:?} file={} request={index}",
                            path.file_name().unwrap_or_default().to_string_lossy()
                        );
                    }
                    if tx.send(Event::Photo(result)).is_err() {
                        return;
                    }
                    ctx.request_repaint();
                }
                finish(Event::Finished);
            })?;
        Ok(Self {
            total,
            run: Some(Run {
                cancel: token,
                events,
                active_cursor,
                foreground_busy,
            }),
            ..Default::default()
        })
    }

    pub(super) fn set_active(&self, active_index: usize) {
        if let Some(run) = &self.run {
            run.active_cursor.store(active_index, Ordering::Release);
        }
    }

    pub(super) fn steer(&self, active_index: usize, foreground_busy: bool) {
        if let Some(run) = &self.run {
            run.active_cursor.store(active_index, Ordering::Release);
            run.foreground_busy.store(foreground_busy, Ordering::Release);
        }
    }

    pub fn running(&self) -> bool {
        self.run.is_some()
    }

    pub fn active_status(&self) -> Option<(usize, usize, bool)> {
        let run = self.run.as_ref()?;
        Some((self.done, self.total, run.cancel.is_cancelled()))
    }

    pub fn cancel(&self) {
        if let Some(run) = &self.run {
            run.cancel.cancel();
        }
    }

    pub fn can_retry(&self) -> bool {
        !self.running() && (self.cancelled || self.error.is_some())
    }

    pub fn label(&self) -> String {
        let Some(run) = &self.run else {
            return tr("准备整个项目").into();
        };
        if run.cancel.is_cancelled() {
            return tr("正在取消…").into();
        }
        if self.total >= 100 {
            let percent = self.done as u128 * 100 / self.total as u128;
            return if is_en() {
                format!("{percent}% · Cancel")
            } else {
                format!("{percent}% · 取消")
            };
        }
        if is_en() {
            format!("{}/{} · Cancel", self.done, self.total)
        } else {
            format!("{}/{} · 取消", self.done, self.total)
        }
    }

    pub fn poll(&mut self) -> Option<String> {
        let run = self.run.as_ref()?;
        loop {
            match run.events.try_recv() {
                Ok(Event::Photo(result)) => {
                    self.done += 1;
                    match result {
                        Ok(hit) => self.cached += usize::from(hit),
                        Err(error) => {
                            self.failed += 1;
                            self.error.get_or_insert(error);
                        }
                    }
                }
                Ok(Event::InitFailed(error)) => {
                    self.error = Some(error);
                    break;
                }
                Ok(Event::Cancelled) => {
                    self.cancelled = true;
                    break;
                }
                Ok(Event::Finished) => break,
                Err(mpsc::TryRecvError::Empty) => return None,
                Err(mpsc::TryRecvError::Disconnected) => {
                    self.error = Some(tr("项目准备意外中断").into());
                    break;
                }
            }
        }
        self.run = None;
        let prepared = self.done - self.failed;
        Some(if self.cancelled {
            if is_en() {
                format!("Preparation canceled · {prepared}/{} ready", self.total)
            } else {
                format!("已取消准备 · 成功 {prepared}/{} 张", self.total)
            }
        } else if self.error.is_some() {
            if is_en() {
                format!("Preparation incomplete · {prepared}/{} ready", self.total)
            } else {
                format!("准备未完成 · 成功 {prepared}/{} 张", self.total)
            }
        } else if is_en() {
            format!("Project prepared · {prepared} photo(s) ready")
        } else {
            format!("项目准备完成 · 成功 {prepared} 张")
        })
    }
}
