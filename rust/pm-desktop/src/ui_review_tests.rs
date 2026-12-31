//! Headless UI layout & translation smoke regression tests (#37).

use crate::{
    adjust,
    composition::Composition,
    i18n::{self, Lang},
    icons,
    library::{widgets::Palette, Library},
    style,
};
use egui::{pos2, vec2, RawInput, Rect};
use pm_engine::{crop::SourceSize, AdjustParams};

struct RestoreLang(Lang);
impl Drop for RestoreLang {
    fn drop(&mut self) {
        i18n::set_lang_transient(self.0);
    }
}

fn run_headless_frame(
    ctx: &egui::Context,
    viewport: [f32; 2],
    mut build_ui: impl FnMut(&egui::Context),
) -> egui::FullOutput {
    let raw = RawInput {
        screen_rect: Some(Rect::from_min_size(pos2(0.0, 0.0), vec2(viewport[0], viewport[1]))),
        ..Default::default()
    };
    ctx.run(raw, |ctx| build_ui(ctx))
}

#[test]
fn headless_key_panels_render_across_locales_and_viewports_without_panic() {
    let _guard = RestoreLang(i18n::current_lang());
    for dark in [true, false] {
        for lang in [Lang::Zh, Lang::En] {
            i18n::set_lang_transient(lang);
            for viewport in [[1440.0, 900.0], [1920.0, 1080.0]] {
                let ctx = egui::Context::default();
                icons::install(&ctx);
                style::theme(&ctx, dark);
                assert_eq!(
                    Palette::get(&ctx).light,
                    !dark,
                    "palette light flag mismatch for dark={dark}"
                );

                let mut lib = Library::default();
                let mut comp = Composition::new(
                    AdjustParams::default(),
                    SourceSize {
                        width: 6000,
                        height: 4000,
                    },
                );
                comp.guided_mode = true;
                let mut slider_val = 25.0f32;
                let mut select_idx = 1.0f32;
                let mut seg_idx = 0usize;
                let mut checked = true;

                let out = run_headless_frame(&ctx, viewport, |ctx| {
                    egui::SidePanel::right("test_comp")
                        .exact_width(310.0)
                        .show(ctx, |ui| {
                            let _ = comp.panel(ui, 56.0);
                        });
                    egui::SidePanel::left("test_adjust")
                        .exact_width(260.0)
                        .show(ctx, |ui| {
                            let p = Palette::get(ctx);
                            let seg_rect = ui.allocate_exact_size(vec2(220.0, 28.0), egui::Sense::hover()).0;
                            let _ = p.segmented(
                                ui,
                                seg_rect,
                                ui.id().with("seg"),
                                &["A", "B", "C"],
                                &mut seg_idx,
                            );
                            let chk_rect = ui.allocate_exact_size(vec2(220.0, 22.0), egui::Sense::hover()).0;
                            let _ = p.checkbox(
                                ui,
                                chk_rect,
                                ui.id().with("chk"),
                                &mut checked,
                                crate::i18n::tr("同步范围"),
                                true,
                            );
                            let _ = adjust::select(
                                ui,
                                crate::i18n::tr("白平衡算法"),
                                &mut select_idx,
                                &["经典曲线", "CIE Ohno 正交"],
                            );
                            let _ = adjust::slider(
                                ui,
                                crate::i18n::tr("祛紫绿边"),
                                &mut slider_val,
                                0.0..=100.0,
                                0.0,
                                0,
                            );
                        });
                    egui::CentralPanel::default().show(ctx, |ui| {
                        let _ = lib.show(ui);
                    });
                });
                assert!(
                    !out.shapes.is_empty(),
                    "expected tessellated shapes for dark={dark} lang={lang:?} viewport={viewport:?}"
                );
            }
        }
    }
}
