use egui::{self, ColorImage, TextureHandle};
use std::{
    collections::HashMap,
    path::{Path, PathBuf},
    sync::mpsc,
    thread,
};

type Image = Result<ColorImage, String>;

#[derive(Default)]
pub(super) struct Covers {
    ready: HashMap<PathBuf, Result<TextureHandle, String>>,
    pending: Option<(PathBuf, mpsc::Receiver<Image>)>,
}

fn decode(path: &Path) -> anyhow::Result<ColorImage> {
    anyhow::ensure!(
        path.is_file(),
        "封面原图缺失或不是普通文件 {}",
        path.display()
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
        let Some((path, rx)) = &self.pending else {
            return;
        };
        let result = match rx.try_recv() {
            Ok(image) => image,
            Err(mpsc::TryRecvError::Empty) => return,
            Err(_) => Err("缩略图加载中断".into()),
        };
        let texture = result
            .map(|image| ctx.load_texture("project-cover", image, egui::TextureOptions::LINEAR));
        self.ready.insert(path.clone(), texture);
        self.pending = None;
    }

    // 只调度当前可见的封面，滚动后不积压 RAW 解码任务。
    pub fn get(
        &mut self,
        ctx: &egui::Context,
        path: &Path,
    ) -> Option<&Result<TextureHandle, String>> {
        if self.pending.is_none() && !self.ready.contains_key(path) {
            let (tx, rx) = mpsc::channel();
            let ctx = ctx.clone();
            let source = path.to_owned();
            match thread::Builder::new()
                .name("pm-cover".into())
                .spawn(move || {
                    let _ = tx.send(decode(&source).map_err(|e| format!("{e:#}")));
                    ctx.request_repaint();
                }) {
                Ok(_) => self.pending = Some((path.to_owned(), rx)),
                Err(e) => {
                    self.ready.insert(path.to_owned(), Err(e.to_string()));
                }
            }
        }
        self.ready.get(path)
    }

    pub fn trim(&mut self, items: &[super::list::Item]) {
        if self.ready.len() > 64 {
            let visible: std::collections::HashSet<_> = items
                .iter()
                .filter_map(|item| item.photos.as_ref().ok()?.cover.as_deref())
                .collect();
            self.ready.retain(|key, _| visible.contains(key.as_path()));
        }
    }
}
