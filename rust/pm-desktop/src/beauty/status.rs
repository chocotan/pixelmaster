//! Beauty panel header status banner and selectable-face derivation.
use super::availability::Checks;
use crate::{
    icons,
    library::widgets::Palette,
    masks::Masks,
    render::Worker,
    widgets::{at, button, Look},
};
use egui::{vec2, Align2, FontId, Rect, Sense, Ui};

#[derive(Default)]
pub(super) struct PortraitStatus {
    pub(super) ready: bool,
    pub(super) faces_count: u32,
    pub(super) selectable_faces: Vec<u32>,
}

pub(super) fn derive_selectable_faces(faces: u32, slot_faces: [i32; 4], out: &mut Vec<u32>) {
    out.clear();
    for &face_id in &slot_faces {
        // Backend accepts integer face indices in 0..=3 with an active semantic slot.
        if (0..=3).contains(&face_id) {
            let idx = face_id as u32;
            if idx < faces && !out.contains(&idx) {
                out.push(idx);
            }
        }
    }
    out.sort_unstable();
}

/// Keep the status outside the scroll area, at the same height as Adjust's tabs.
#[allow(clippy::too_many_arguments)]
pub(super) fn render_status(
    ui: &mut Ui,
    rect: Rect,
    checks: &mut Checks,
    status: &mut PortraitStatus,
    masks: &mut Masks,
    loaded: bool,
    failed: bool,
    worker: &Worker,
) {
    checks.poll();
    let palette = Palette::get(ui.ctx());
    let portrait = if loaded {
        masks.portrait_counts()
    } else {
        None
    };
    let unavailable = checks.unavailable_count();
    let (faces, poses, slot_faces) = match portrait {
        Some(Ok((f, p, sf))) => (f, p, sf),
        _ => (0, 0, [-1; 4]),
    };
    status.faces_count = faces;
    derive_selectable_faces(faces, slot_faces, &mut status.selectable_faces);
    let ready = matches!(portrait, Some(Ok(_))) && checks.is_ready();
    if ready && !status.ready && std::env::var_os("PM_DESKTOP_TRACE").is_some() {
        eprintln!(
            "[beauty] ready faces={faces} poses={poses} selectable={:?} unavailable={unavailable}",
            status.selectable_faces
        );
    }
    status.ready = ready;
    let (title, error): (String, Option<String>) = match portrait {
        Some(Ok((0, 0, _))) => ("未检测到人脸，面部精修不生效".into(), None),
        Some(Ok((0, p, _))) => (format!("未检测到人脸 · {p} 姿态"), None),
        Some(Ok((n, p, _))) => (format!("已识别 {n} 人脸 · {p} 姿态"), None),
        Some(Err(reason)) => ("人像识别失败".into(), Some(reason.to_owned())),
        None if loaded => ("正在识别人像区域…".into(), None),
        None if failed => ("照片预览失败".into(), None),
        None => ("等待照片预览".into(), None),
    };
    let subtitle: String = if error.is_some() {
        "悬停查看原因，或重试识别".into()
    } else if checks.is_pending() {
        "正在检查美颜模型…".into()
    } else if let Some(reason) = checks.failed_reason() {
        reason.to_owned()
    } else if unavailable > 0 && failed {
        "可重置对应分组以恢复预览".into()
    } else if unavailable > 0 {
        format!("{unavailable} 项模型不可用，悬停滑块查看原因")
    } else if failed {
        "请重试预览，或重置对应分组".into()
    } else {
        "按住 \\ 查看原图".into()
    };
    let issue = error.is_some() || unavailable > 0 || checks.failed_reason().is_some();
    let icon = Rect::from_center_size(rect.left_center() + vec2(8., 0.), vec2(16., 16.));
    if issue || failed {
        icons::paint(ui.painter(), icon, "info", ui.visuals().error_fg_color);
    } else if !ready {
        ui.put(icon, egui::Spinner::new().size(14.));
    } else {
        icons::paint(ui.painter(), icon, "smile", palette.text);
    }
    let text = at(rect, 24., 0., rect.width() - 60., rect.height());
    let painter = ui.painter_at(text);
    painter.text(
        text.left_center() - vec2(0., 9.),
        Align2::LEFT_CENTER,
        title,
        FontId::proportional(12.),
        palette.text,
    );
    painter.text(
        text.left_center() + vec2(0., 10.),
        Align2::LEFT_CENTER,
        subtitle,
        FontId::proportional(11.),
        if issue || failed {
            ui.visuals().error_fg_color
        } else if palette.light {
            palette.subtle
        } else {
            palette.muted
        },
    );
    if let Some(ref reason) = error {
        ui.interact(text, ui.id().with("portrait-error"), Sense::hover())
            .on_hover_text(reason);
    }
    let action_rect = Rect::from_center_size(rect.right_center() - vec2(14., 0.), vec2(28., 28.));
    if issue {
        let retry_analysis = error.is_some();
        let hint = if retry_analysis {
            "重试人像识别"
        } else {
            "重新检查美颜模型"
        };
        if button(ui, action_rect, "refresh-cw", "", hint, Look::Box).clicked() {
            if retry_analysis {
                masks.retry_portrait();
            } else if checks.recheck(worker) {
                status.ready = false;
            }
            ui.ctx().request_repaint();
        }
    } else if ready && loaded {
        if button(ui, action_rect, "refresh-cw", "", "重新识别人像", Look::Flat).clicked() {
            masks.reanalyze_portrait();
            ui.ctx().request_repaint();
        }
    }
}
