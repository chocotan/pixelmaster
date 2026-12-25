mod adjust;
mod ai_remove;
mod app;
mod beauty;
mod canvas;
mod composition;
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
    window::run(std::env::args_os().skip(1).map(PathBuf::from).collect())
}
