//! Camera Creative Look UI panel (in-camera Sony `.ARW` looks & imported `.ARW` looks).

use crate::{
    i18n::{is_en, tr},
    widgets::{button, button_with_id, Look},
};
use egui::{vec2, Align2, FontId, Id, Rect, Ui};
use pm_engine::{
    project::PhotoEntry,
    sony_sr2::{
        available_donor_looks, import_donor_arw, list_donor_cameras, remove_donor_camera,
        CreativeLookIlluminant, CreativeLookSource, SonyLookCode,
    },
    AdjustParams,
};
use pm_sdk::LoadedPhotoInfo;
use rfd::FileDialog;

use super::{
    slider::ResetSlider,
    widgets::{row, Palette},
};

const CL_STATUS_ID: &str = "pm-creative-look-status";
const CL_IMPORT_RX: &str = "pm-creative-look-import-rx";

type LookImportRx =
    std::sync::Arc<std::sync::Mutex<std::sync::mpsc::Receiver<Result<(String, usize), String>>>>;

#[derive(Clone, Debug)]
struct AvailableLookEntry {
    code: SonyLookCode,
    source: CreativeLookSource,
    donor_model: Option<String>,
    is_shot_look: bool,
}

fn trace_event(event: &str) {
    if std::env::var_os("PM_DESKTOP_TRACE").is_some() {
        eprintln!("[pm-desktop] creative_look {event}");
    }
}

pub(super) fn has_available_looks(info: &LoadedPhotoInfo, p: &AdjustParams) -> bool {
    let has_native = info.sony_sr2.as_ref().is_some_and(|sr2| {
        sr2.native_looks
            .iter()
            .any(|raw| SonyLookCode::from_sr2_name(raw).is_some())
    });
    has_native || !available_donor_looks().is_empty() || p.creative_look_id > 0.5
}

pub(super) fn modified_count(p: &AdjustParams) -> usize {
    let active = p.creative_look_id > 0.5;
    usize::from(active)
        + usize::from(active && (p.creative_look_strength - 100.0).abs() > 1e-3)
        + usize::from(active && p.creative_look_illuminant > 0.5)
}

fn collect_available_looks(info: &LoadedPhotoInfo) -> Vec<AvailableLookEntry> {
    let mut entries = Vec::new();
    let shot_code = info
        .sony_sr2
        .as_ref()
        .and_then(|s| s.shot_look.as_deref())
        .and_then(SonyLookCode::from_sr2_name);

    if let Some(sr2) = info.sony_sr2.as_ref() {
        for raw_code in &sr2.native_looks {
            if let Some(code) = SonyLookCode::from_sr2_name(raw_code) {
                if !entries.iter().any(|e: &AvailableLookEntry| e.code == code) {
                    entries.push(AvailableLookEntry {
                        code,
                        source: CreativeLookSource::InCamera,
                        donor_model: None,
                        is_shot_look: shot_code == Some(code),
                    });
                }
            }
        }
    }

    for donor in available_donor_looks() {
        if !entries.iter().any(|e| e.code == donor.code) {
            entries.push(AvailableLookEntry {
                code: donor.code,
                source: CreativeLookSource::Bridged,
                donor_model: Some(donor.donor_model),
                is_shot_look: false,
            });
        }
    }

    entries
}

fn look_label(code: SonyLookCode) -> &'static str {
    if is_en() {
        code.label_en()
    } else {
        code.label_zh()
    }
}

fn illuminant_label(mode: CreativeLookIlluminant) -> &'static str {
    if is_en() {
        mode.label_en()
    } else {
        mode.label_zh()
    }
}

fn source_badge_text(source: CreativeLookSource) -> &'static str {
    match source {
        CreativeLookSource::InCamera => tr("机身原生"),
        CreativeLookSource::Bridged => tr("跨机外观"),
    }
}

/// Compact `.ARW` camera look import button (reused in Creative Look tab and Profile footer).
/// Returns `(params_changed, imported_new_library)`.
pub(super) fn import_look_button(ui: &mut Ui, photo: &mut PhotoEntry) -> (bool, bool) {
    let mut changed = false;
    let mut imported = false;
    let status_id = Id::new(CL_STATUS_ID);
    let rx_id = Id::new(CL_IMPORT_RX);
    if let Some(rx_arc) = ui.ctx().data(|d| d.get_temp::<LookImportRx>(rx_id)) {
        let mut done = false;
        if let Ok(rx) = rx_arc.lock() {
            match rx.try_recv() {
                Ok(Ok((model, count))) => {
                    let msg = if is_en() {
                        format!("Imported {model} ({count} looks)")
                    } else {
                        format!("已导入 {model}（{count} 套外观）")
                    };
                    ui.ctx().data_mut(|d| d.insert_temp(status_id, msg));
                    trace_event(&format!("import_donor model={model} looks={count}"));
                    imported = true;
                    if photo.params.creative_look_id > 0.5 {
                        changed = true;
                    }
                    done = true;
                }
                Ok(Err(err)) => {
                    if !err.is_empty() {
                        ui.ctx().data_mut(|d| d.insert_temp(status_id, err));
                    }
                    done = true;
                }
                Err(std::sync::mpsc::TryRecvError::Disconnected) => done = true,
                Err(std::sync::mpsc::TryRecvError::Empty) => {}
            }
        }
        if done {
            ui.ctx().data_mut(|d| d.remove::<LookImportRx>(rx_id));
        }
    }

    let import_busy = ui.ctx().data(|d| d.get_temp::<LookImportRx>(rx_id)).is_some();
    let import_row = row(ui, 26.0);
    let import_tip = tr(
        "从任意 Sony .ARW 照片导入内置创意外观至本地外观库（如 FL / FL2 / FL3）",
    );
    let clicked = ui
        .add_enabled_ui(!import_busy, |ui| {
            button(
                ui,
                import_row,
                "folder",
                if import_busy {
                    "正在导入相机外观…"
                } else {
                    "导入相机外观 (.ARW)"
                },
                import_tip,
                if import_busy { Look::Off } else { Look::Box },
            )
            .clicked()
        })
        .inner;
    if clicked && !import_busy {
        let (tx, rx) = std::sync::mpsc::channel();
        let ctx = ui.ctx().clone();
        ui.ctx().data_mut(|d| {
            d.insert_temp(
                rx_id,
                std::sync::Arc::new(std::sync::Mutex::new(rx)),
            );
        });
        std::thread::Builder::new()
            .name("pm-arw-look-import".into())
            .spawn(move || {
                let res = if let Some(arw_path) = FileDialog::new()
                    .set_title(tr("导入相机外观 (.ARW)"))
                    .add_filter("Sony RAW (.arw)", &["arw", "ARW"])
                    .pick_file()
                {
                    match import_donor_arw(&arw_path) {
                        Ok(summary) => Ok((summary.camera_model, summary.looks.len())),
                        Err(err) => Err(if is_en() {
                            format!("Import failed: {err}")
                        } else {
                            format!("导入失败：{err}")
                        }),
                    }
                } else {
                    Err(String::new())
                };
                let _ = tx.send(res);
                ctx.request_repaint();
            })
            .ok();
    }
    (changed, imported)
}

pub(super) fn section(ui: &mut Ui, photo: &mut PhotoEntry, info: &LoadedPhotoInfo) -> bool {
    let mut changed = false;
    let palette = Palette::get(ui.ctx());
    ui.spacing_mut().item_spacing.y = 8.0;

    let entries = collect_available_looks(info);
    let active_code = SonyLookCode::from_f32(photo.params.creative_look_id);
    let active_entry = active_code.and_then(|c| entries.iter().find(|e| e.code == c));

    // Top provenance header row
    if let Some(entry) = active_entry {
        let hdr = row(ui, 22.0);
        ui.painter().text(
            hdr.left_center(),
            Align2::LEFT_CENTER,
            look_label(entry.code),
            FontId::proportional(12.5),
            palette.secondary,
        );
        let badge_txt = source_badge_text(entry.source);
        let galley = ui.painter().layout_no_wrap(
            badge_txt.to_owned(),
            FontId::proportional(10.5),
            if entry.source == CreativeLookSource::InCamera {
                palette.accent
            } else {
                palette.secondary
            },
        );
        let bw = galley.size().x + 12.0;
        let badge_rect = Rect::from_min_size(
            egui::pos2(hdr.right() - bw, hdr.center().y - 9.5),
            vec2(bw, 19.0),
        );
        let fill = if entry.source == CreativeLookSource::InCamera {
            palette.chip_selected_bg
        } else {
            palette.chip_bg
        };
        let stroke = if entry.source == CreativeLookSource::InCamera {
            egui::Stroke::new(1.0_f32, palette.chip_selected_border)
        } else if palette.light {
            egui::Stroke::new(1.0_f32, palette.line_subtle)
        } else {
            egui::Stroke::NONE
        };
        ui.painter().rect(
            badge_rect,
            crate::style::R_XS,
            fill,
            stroke,
            egui::StrokeKind::Inside,
        );
        ui.painter().galley(
            egui::pos2(
                badge_rect.center().x - galley.size().x * 0.5,
                badge_rect.center().y - galley.size().y * 0.5,
            ),
            galley,
            if entry.source == CreativeLookSource::InCamera {
                palette.accent
            } else {
                palette.secondary
            },
        );
        let tip = match (&entry.source, &entry.donor_model) {
            (CreativeLookSource::InCamera, _) => {
                tr("使用当前照片内嵌的相机外观预设").to_owned()
            }
            (CreativeLookSource::Bridged, Some(model)) => {
                if is_en() {
                    format!("From imported {model} camera look")
                } else {
                    format!("来自已导入的 {model} 相机外观")
                }
            }
            (CreativeLookSource::Bridged, None) => {
                tr("来自已导入的相机外观库").to_owned()
            }
        };
        ui.interact(
            badge_rect,
            ui.id().with("creative-look-source-badge"),
            egui::Sense::hover(),
        )
        .on_hover_text(tip);
    } else if let Some(shot) = info
        .sony_sr2
        .as_ref()
        .and_then(|s| s.shot_look.as_deref())
        .and_then(SonyLookCode::from_sr2_name)
    {
        let note = if is_en() {
            format!("In-camera shot look: {}", shot.code())
        } else {
            format!("机内拍摄外观：{}", shot.code())
        };
        ui.label(
            egui::RichText::new(note)
                .size(11.5)
                .color(palette.subtle),
        );
    }

    if !entries.is_empty() {
        // Compact 4-column pill grid: "无" + all genuinely available looks.
        let mut pills: Vec<Option<&AvailableLookEntry>> = Vec::with_capacity(entries.len() + 1);
        pills.push(None);
        for e in &entries {
            pills.push(Some(e));
        }

        const COLS: usize = 4;
        let gap = 4.0;
        for chunk in pills.chunks(COLS) {
            let line = row(ui, 26.0);
            let pill_w = ((line.width() - gap * (COLS as f32 - 1.0)) / COLS as f32).max(36.0);
            for (idx, item) in chunk.iter().enumerate() {
                let rect = Rect::from_min_size(
                    egui::pos2(line.left() + idx as f32 * (pill_w + gap), line.top()),
                    vec2(pill_w, line.height()),
                );
                match item {
                    None => {
                        let selected = active_code.is_none();
                        let resp = button_with_id(
                            ui,
                            ui.id().with("cl-pill-none"),
                            rect,
                            "",
                            "无",
                            "关闭创意外观，恢复默认色彩渲染",
                            if selected { Look::Active } else { Look::Box },
                        );
                        if resp.clicked() && !selected {
                            photo.params.creative_look_id = 0.0;
                            changed = true;
                            trace_event("select id=0 code=NONE");
                        }
                    }
                    Some(entry) => {
                        let selected = active_code == Some(entry.code);
                        let code_str = entry.code.code();
                        let tip = match (&entry.source, &entry.donor_model) {
                            (CreativeLookSource::InCamera, _) => {
                                if is_en() {
                                    if entry.is_shot_look {
                                        format!("{} · In-Camera (Shot Look)", entry.code.label_en())
                                    } else {
                                        format!("{} · In-Camera", entry.code.label_en())
                                    }
                                } else if entry.is_shot_look {
                                    format!("{} · 机身原生（拍摄外观）", entry.code.label_zh())
                                } else {
                                    format!("{} · 机身原生", entry.code.label_zh())
                                }
                            }
                            (CreativeLookSource::Bridged, Some(model)) => {
                                if is_en() {
                                    format!("{} · Imported ({model})", entry.code.label_en())
                                } else {
                                    format!("{} · 跨机外观（{model}）", entry.code.label_zh())
                                }
                            }
                            (CreativeLookSource::Bridged, None) => {
                                look_label(entry.code).to_owned()
                            }
                        };
                        let resp = button_with_id(
                            ui,
                            ui.id().with(("cl-pill", entry.code.id())),
                            rect,
                            "",
                            code_str,
                            "",
                            if selected { Look::Active } else { Look::Box },
                        )
                        .on_hover_text(tip);

                        // Subtle corner dot marks either the in-camera shot look (accent) or bridged look (subtle).
                        if !selected && (entry.is_shot_look || entry.source == CreativeLookSource::Bridged) {
                            let dot_color = if entry.is_shot_look {
                                palette.accent
                            } else {
                                palette.subtle
                            };
                            ui.painter().circle_filled(
                                egui::pos2(rect.right() - 5.0, rect.top() + 5.0),
                                2.0,
                                dot_color,
                            );
                        }

                        if resp.clicked() {
                            if selected {
                                photo.params.creative_look_id = 0.0;
                                changed = true;
                                trace_event("toggle_off id=0");
                            } else {
                                photo.params.creative_look_id = entry.code.id() as f32;
                                if photo.params.creative_look_strength <= 1e-3 {
                                    photo.params.creative_look_strength = 100.0;
                                }
                                changed = true;
                                trace_event(&format!(
                                    "select id={} code={} source={:?}",
                                    entry.code.id(),
                                    code_str,
                                    entry.source
                                ));
                            }
                        }
                    }
                }
            }
        }

        // Whole-image Strength slider (0..100%)
        if let Some(code) = active_code {
            let prev_str = photo.params.creative_look_strength;
            if (ResetSlider {
                unit: "%",
                ..Default::default()
            }
            .show(
                ui,
                "外观强度",
                &mut photo.params.creative_look_strength,
                0.0..=100.0,
                100.0,
                0,
            )) {
                changed = true;
                if (photo.params.creative_look_strength - prev_str).abs() > 0.5 {
                    trace_event(&format!(
                        "strength={:.1}",
                        photo.params.creative_look_strength
                    ));
                }
            }

            // 4-mode Illuminant chroma calibration selector (hidden for BW / SE).
            if !code.is_monochrome() {
                let lbl_row = row(ui, 18.0);
                ui.painter().text(
                    lbl_row.left_center(),
                    Align2::LEFT_CENTER,
                    tr("光源色度校准"),
                    FontId::proportional(12.0),
                    palette.secondary,
                );
                let current_illum =
                    CreativeLookIlluminant::from_f32(photo.params.creative_look_illuminant);
                let illum_row = row(ui, 24.0);
                let igap = 4.0;
                let iw = ((illum_row.width() - igap * 3.0) / 4.0).max(40.0);
                for (idx, mode) in CreativeLookIlluminant::ALL.iter().enumerate() {
                    let rect = Rect::from_min_size(
                        egui::pos2(illum_row.left() + idx as f32 * (iw + igap), illum_row.top()),
                        vec2(iw, illum_row.height()),
                    );
                    let selected = current_illum == *mode;
                    let resp = button_with_id(
                        ui,
                        ui.id().with(("cl-illum", mode.as_u8())),
                        rect,
                        "",
                        illuminant_label(*mode),
                        "",
                        if selected { Look::Active } else { Look::Box },
                    );
                    if resp.clicked() && !selected {
                        photo.params.creative_look_illuminant = mode.as_f32();
                        changed = true;
                        trace_event(&format!("illuminant={:?}", mode));
                    }
                }
            }
        }
    }

    // `.ARW` camera look import button + imported camera chips.
    let status_id = Id::new(CL_STATUS_ID);
    let (btn_changed, _) = import_look_button(ui, photo);
    changed |= btn_changed;

    let donors = list_donor_cameras();
    if !donors.is_empty() {
        for donor in &donors {
            let line = row(ui, 22.0);
            let rm_w = 22.0;
            let text_rect = Rect::from_min_max(
                line.min,
                egui::pos2((line.right() - rm_w - 4.0).max(line.left() + 40.0), line.bottom()),
            );
            let summary_txt = if is_en() {
                format!("Imported: {} ({})", donor.camera_model, donor.looks.len())
            } else {
                format!("已导入：{}（{} 套）", donor.camera_model, donor.looks.len())
            };
            let galley = ui.painter().layout_no_wrap(
                summary_txt,
                FontId::proportional(11.0),
                palette.subtle,
            );
            ui.painter().with_clip_rect(text_rect).galley(
                egui::pos2(text_rect.left(), text_rect.center().y - galley.size().y * 0.5),
                galley,
                palette.subtle,
            );
            let rm_rect = Rect::from_min_size(
                egui::pos2(line.right() - rm_w, line.center().y - 10.0),
                vec2(rm_w, 20.0),
            );
            if button_with_id(
                ui,
                ui.id().with(("cl-rm-donor", &donor.id)),
                rm_rect,
                "",
                "×",
                "移除已导入的相机外观库",
                Look::Box,
            )
            .clicked()
            {
                if remove_donor_camera(&donor.id).unwrap_or(false) {
                    if photo.params.creative_look_id > 0.5 {
                        changed = true;
                    }
                    trace_event(&format!("remove_donor id={}", donor.id));
                }
            }
        }
    }

    if let Some(status) = ui.ctx().data(|d| d.get_temp::<String>(status_id)) {
        ui.label(
            egui::RichText::new(status)
                .size(11.0)
                .color(palette.subtle),
        );
    }

    changed
}
