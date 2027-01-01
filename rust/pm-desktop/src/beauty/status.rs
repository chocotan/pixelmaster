//! Beauty panel header status banner and selectable-face derivation.
use super::availability::Checks;
use crate::{
    i18n::{is_en, tr, tr_str},
    icons,
    library::widgets::Palette,
    masks::Masks,
    render::Worker,
    widgets::{at, Btn, Look},
};
use egui::{vec2, Align2, FontId, Rect, Sense, Ui};

#[derive(Default)]
pub(super) struct PortraitStatus {
    pub(super) ready: bool,
    pub(super) analysis_settled: bool,
    pub(super) faces_count: u32,
    pub(super) selectable_faces: Vec<u32>,
    pub(super) face_roles: Vec<pm_sdk::PersonRolePrediction>,
}

pub(super) fn derive_selectable_faces(faces: u32, slot_faces: impl AsRef<[i32]>, out: &mut Vec<u32>) {
    out.clear();
    for &face_id in slot_faces.as_ref() {
        if (0..pm_render_contract::semantics::PERSON_SLOTS as i32).contains(&face_id) {
            let idx = face_id as u32;
            if idx < faces && !out.contains(&idx) {
                out.push(idx);
            }
        }
    }
    out.sort_unstable();
}

/// Poll portrait analysis & beauty model checks; render a compact status strip ONLY when loading,
/// failing, or when no face / missing models need user attention (keeping the Beauty tab spotless).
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
) -> bool {
    checks.poll();
    let palette = Palette::get(ui.ctx());
    let portrait = if loaded {
        masks.portrait_counts()
    } else {
        None
    };
    let unavailable = checks.unavailable_count();
    let (faces, poses, slot_faces) = match &portrait {
        Some(Ok((f, p, sf))) => (*f, *p, sf.as_slice()),
        _ => (0, 0, &[][..]),
    };
    status.faces_count = faces;
    status.analysis_settled = matches!(portrait, Some(Ok(_)));
    derive_selectable_faces(faces, slot_faces, &mut status.selectable_faces);
    status.face_roles = if status.analysis_settled && faces > 0 {
        pm_sdk::active_photo_face_roles(faces as usize)
    } else {
        Vec::new()
    };
    let ready = status.analysis_settled && checks.is_ready();
    if ready && !status.ready && std::env::var_os("PM_DESKTOP_TRACE").is_some() {
        let role_tags: Vec<&'static str> = status
            .face_roles
            .iter()
            .map(|r| r.role.label_en())
            .collect();
        eprintln!(
            "[beauty] ready faces={faces} poses={poses} selectable={:?} roles={role_tags:?} unavailable={unavailable}",
            status.selectable_faces
        );
    }
    status.ready = ready;
    let error: Option<String> = match &portrait {
        Some(Err(reason)) => Some((*reason).to_owned()),
        _ => None,
    };
    let issue = error.is_some() || unavailable > 0 || checks.failed_reason().is_some();
    // Normal ready state with faces detected: hide the verbose status box so person avatars & sliders sit right below the header!
    if ready && loaded && !failed && !issue && faces > 0 {
        return false;
    }
    let title: String = match portrait {
        Some(Ok((0, 0, _))) => tr("未检测到人脸，面部精修不生效").into(),
        Some(Ok((0, p, _))) => {
            if is_en() {
                format!("No face · {p} pose(s)")
            } else {
                format!("未检测到人脸 · {p} 姿态")
            }
        }
        Some(Ok((n, p, _))) => {
            if is_en() {
                format!("{n} face(s) · {p} pose(s)")
            } else {
                format!("已识别 {n} 人脸 · {p} 姿态")
            }
        }
        Some(Err(_)) => tr("人像识别失败").into(),
        None if loaded => tr("正在识别人像区域…").into(),
        None if failed => tr("照片预览失败").into(),
        None => tr("等待照片预览").into(),
    };
    let subtitle: Option<String> = if error.is_some() {
        Some(tr("悬停查看原因，或点击右侧重试").into())
    } else if checks.is_pending() {
        Some(tr("正在检查美颜模型…").into())
    } else if let Some(reason) = checks.failed_reason() {
        Some(tr_str(reason).into_owned())
    } else if unavailable > 0 {
        Some(if is_en() {
            format!("{unavailable} model(s) unavailable")
        } else {
            format!("{unavailable} 项模型不可用")
        })
    } else if failed {
        Some(tr("请重试预览或重置对应分组").into())
    } else {
        None
    };
    ui.painter().rect_filled(rect, 6, palette.inset);
    let icon = Rect::from_center_size(rect.left_center() + vec2(14., 0.), vec2(15., 15.));
    if issue || failed {
        icons::paint(ui.painter(), icon, "info", ui.visuals().error_fg_color);
    } else if !ready {
        ui.put(icon, egui::Spinner::new().size(13.));
    } else {
        icons::paint(ui.painter(), icon, "smile", palette.secondary);
    }
    let text = at(rect, 28., 0., rect.width() - 60., rect.height());
    let painter = ui.painter_at(text);
    if let Some(sub) = subtitle {
        painter.text(
            text.left_center() - vec2(0., 7.),
            Align2::LEFT_CENTER,
            title,
            FontId::proportional(11.5),
            palette.text,
        );
        painter.text(
            text.left_center() + vec2(0., 8.),
            Align2::LEFT_CENTER,
            sub,
            FontId::proportional(10.5),
            if issue || failed {
                ui.visuals().error_fg_color
            } else {
                palette.subtle
            },
        );
    } else {
        painter.text(
            text.left_center(),
            Align2::LEFT_CENTER,
            title,
            FontId::proportional(12.),
            palette.secondary,
        );
    }
    if let Some(ref reason) = error {
        ui.interact(text, ui.id().with("portrait-error"), Sense::hover())
            .on_hover_text(reason);
    }
    let action_rect = Rect::from_center_size(rect.right_center() - vec2(16., 0.), vec2(26., 26.));
    if issue {
        let retry_analysis = error.is_some();
        let hint = if retry_analysis {
            "重试人像识别"
        } else {
            "重新检查美颜模型"
        };
        if Btn::icon("refresh-cw", hint)
            .show(ui, action_rect, Look::Flat)
            .clicked()
        {
            if retry_analysis {
                masks.retry_portrait();
            } else if checks.recheck(worker) {
                status.ready = false;
            }
            ui.ctx().request_repaint();
        }
    } else if ready && loaded {
        if Btn::icon("refresh-cw", "重新识别人像")
            .show(ui, action_rect, Look::Flat)
            .clicked()
        {
            masks.reanalyze_portrait();
            ui.ctx().request_repaint();
        }
    }
    true
}
