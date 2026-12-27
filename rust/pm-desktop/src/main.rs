mod adjust;
mod ai_remove;
mod app;
mod beauty;
mod canvas;
mod composition;
mod diagnostics;
mod display;
mod export;
mod filmstrip;
mod i18n;
mod icons;
mod layout;
mod library;
mod masks;
mod models;
mod render;
mod stroke_preview;
mod style;
mod tools;
mod trace;
mod widgets;
mod window;

use std::path::PathBuf;

fn main() -> anyhow::Result<()> {
    i18n::init();
    if std::env::args_os().nth(1).as_deref() == Some(std::ffi::OsStr::new("--check-models")) {
        let config = models::config(pm_sdk::PipelineCacheSlotKind::Worker);
        let states = models::beauty_availability(config.retouch_models_dir.as_deref());
        let mut unavailable = 0;
        for (key, state) in &states {
            if !state.is_available() {
                eprintln!("{key}: {state:?}");
                unavailable += 1;
            }
        }
        println!("beauty={} unavailable={unavailable}", states.len());
        anyhow::ensure!(unavailable == 0, "missing or invalid beauty models");
        return Ok(());
    }
    window::run(std::env::args_os().skip(1).map(PathBuf::from).collect())
}
