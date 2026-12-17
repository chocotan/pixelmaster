use super::{Control, SECTIONS};
use crate::{
    adjust, icons,
    library::widgets::Palette,
    masks::Masks,
    models::{Availability, BeautyAvailability},
    render::{Command, Worker},
    widgets::{at, button, Look},
};
use egui::{vec2, Align2, FontId, Rect, Sense, Ui};
use pm_engine::project::PhotoEntry;
use std::sync::mpsc;

pub struct Panel {
    checks: Checks,
    ready: bool,
    has_faces: bool,
}

enum Checks {
    Pending(mpsc::Receiver<BeautyAvailability>),
    Ready(BeautyAvailability),
    Failed(String),
}

impl Checks {
    fn start(worker: &Worker) -> Self {
        let (send, recv) = mpsc::channel();
        match worker.submit(Command::CheckBeauty(send)) {
            Ok(()) => Self::Pending(recv),
            Err(err) => Self::Failed(err.to_string()),
        }
    }

    fn poll(&mut self) {
        if let Self::Pending(recv) = self {
            match recv.try_recv() {
                Ok(result) => *self = Self::Ready(result),
                Err(mpsc::TryRecvError::Disconnected) => {
                    *self = Self::Failed("模型检查中断".into())
                }
                Err(mpsc::TryRecvError::Empty) => (),
            }
        }
    }

    fn disabled_reason(&self, key: &str) -> Option<String> {
        match self {
            Self::Ready(map) => match map.get(key) {
                Some(Availability::Available) => None,
                Some(Availability::Unreviewed(reason)) => {
                    Some(format!("模型 {key} 校验失败 · {reason}"))
                }
                _ => Some(format!("缺少模型 retouch/{key}.onnx，请检查精修模型目录")),
            },
            Self::Failed(reason) => Some(reason.clone()),
            Self::Pending(_) => Some("正在检查美颜模型…".into()),
        }
    }
}

impl Panel {
    pub fn new(worker: &Worker) -> Self {
        Self {
            checks: Checks::start(worker),
            ready: false,
            has_faces: false,
        }
    }

    pub fn recheck(&mut self, worker: &Worker) {
        if !matches!(self.checks, Checks::Pending(_)) {
            self.checks = Checks::start(worker);
            self.ready = false;
        }
    }

    /// Keep the status outside the scroll area, at the same height as Adjust's tabs.
    pub fn status(
        &mut self,
        ui: &mut Ui,
        rect: Rect,
        masks: &mut Masks,
        loaded: bool,
        failed: bool,
        worker: &Worker,
    ) {
        self.checks.poll();
        let palette = Palette::get(ui.ctx());
        let portrait = if loaded {
            masks.portrait_status()
        } else {
            None
        };
        let unavailable = match &self.checks {
            Checks::Ready(map) => map
                .values()
                .filter(|a| !matches!(a, Availability::Available))
                .count(),
            _ => 0,
        };
        self.has_faces = matches!(portrait, Some(Ok(n)) if n > 0);
        let ready = matches!(portrait, Some(Ok(_))) && matches!(self.checks, Checks::Ready(_));
        if ready && !self.ready && std::env::var_os("PM_DESKTOP_TRACE").is_some() {
            eprintln!(
                "[beauty] ready faces={} unavailable={unavailable}",
                portrait.and_then(Result::ok).unwrap_or_default()
            );
        }
        self.ready = ready;
        let (title, error) = match portrait {
            Some(Ok(0)) => ("未检测到人脸，面部精修不生效".into(), None),
            Some(Ok(n)) => (format!("已识别 {n} 张人脸"), None),
            Some(Err(reason)) => ("人像识别失败".into(), Some(reason)),
            None if loaded => ("正在识别人像区域…".into(), None),
            None if failed => ("照片预览失败".into(), None),
            None => ("等待照片预览".into(), None),
        };
        let subtitle = match &self.checks {
            _ if error.is_some() => "悬停查看原因，或重试识别".into(),
            Checks::Pending(_) => "正在检查美颜模型…".into(),
            Checks::Failed(reason) => reason.clone(),
            _ if unavailable > 0 && failed => "可重置对应分组以恢复预览".into(),
            _ if unavailable > 0 => format!("{unavailable} 项模型不可用，悬停滑块查看原因"),
            _ if failed => "请重试预览，或重置对应分组".into(),
            _ => "按住 \\ 查看原图".into(),
        };
        let issue = error.is_some() || unavailable > 0 || matches!(self.checks, Checks::Failed(_));
        let icon = Rect::from_center_size(rect.left_center() + vec2(8., 0.), vec2(16., 16.));
        if issue || failed {
            icons::paint(ui.painter(), icon, "info", ui.visuals().error_fg_color);
        } else if !ready {
            ui.put(icon, egui::Spinner::new().size(14.));
        } else {
            icons::paint(ui.painter(), icon, "smile", palette.text);
        }
        let text = at(rect, 24., 0., rect.width() - 64., rect.height());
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
        if let Some(reason) = error {
            ui.interact(text, ui.id().with("portrait-error"), Sense::hover())
                .on_hover_text(reason);
        }
        if issue {
            let retry = Rect::from_center_size(rect.right_center() - vec2(14., 0.), vec2(28., 28.));
            let retry_analysis = error.is_some();
            let hint = if retry_analysis {
                "重试人像识别"
            } else {
                "重新检查美颜模型"
            };
            if button(ui, retry, "refresh-cw", "", hint, Look::Box).clicked() {
                if retry_analysis {
                    masks.retry_portrait();
                } else {
                    self.recheck(worker);
                }
                ui.ctx().request_repaint();
            }
        }
    }

    pub fn controls(
        &self,
        ui: &mut Ui,
        photo: &mut PhotoEntry,
        comparing: bool,
    ) -> Option<&'static str> {
        let mut changed = None;
        let p = &mut photo.params;
        ui.push_id(("beauty", &photo.path), |ui| {
            ui.spacing_mut().item_spacing = egui::Vec2::ZERO;
            for section in SECTIONS {
                let count = section
                    .fields()
                    .filter(|c| (c.value)(p) != c.default)
                    .count();
                let reset = adjust::section_with_count(ui, section.title, true, count, |ui| {
                    for &(title, controls) in section.groups {
                        if !title.is_empty() {
                            let rect = ui.allocate_space(vec2(ui.available_width(), 24.)).1;
                            ui.painter().text(
                                rect.left_center(),
                                Align2::LEFT_CENTER,
                                title,
                                FontId::proportional(11.),
                                Palette::get(ui.ctx()).subtle,
                            );
                        }
                        for c in controls {
                            ui.push_id(c.label, |ui| {
                                let id = ui.id().with("details");
                                let mut open = ui.data(|d| d.get_temp::<bool>(id)).unwrap_or(false);
                                let reason = self.unavailable(c);
                                let mut rect = Rect::NOTHING;
                                let details = (!c.children.is_empty()).then_some(&mut rect);
                                if self.control(ui, c, p, reason.as_deref(), comparing, details) {
                                    changed = Some(c.label);
                                }
                                if !rect.is_positive() {
                                    return;
                                }
                                let response = ui
                                    .interact(rect, id, Sense::click())
                                    .on_hover_cursor(egui::CursorIcon::PointingHand)
                                    .on_hover_text(format!(
                                        "{}{}细项",
                                        if open { "收起" } else { "展开" },
                                        c.label
                                    ));
                                if response.clicked() {
                                    open = !open;
                                    ui.data_mut(|d| d.insert_temp(id, open));
                                }
                                let palette = Palette::get(ui.ctx());
                                let modified = c
                                    .children
                                    .iter()
                                    .any(|child| (child.value)(p) != child.default);
                                icons::paint(
                                    ui.painter(),
                                    rect.shrink(3.),
                                    if open {
                                        "chevron-down"
                                    } else {
                                        "chevron-right"
                                    },
                                    if modified {
                                        crate::style::ACCENT
                                    } else if response.hovered() {
                                        palette.text
                                    } else {
                                        palette.subtle
                                    },
                                );
                                if open {
                                    ui.indent(id.with("children"), |ui| {
                                        for child in c.children {
                                            let block =
                                                if child.models.is_empty() && c.models == ["qyd"] {
                                                    if p.retouch_qyd > 0. {
                                                        self.checks.disabled_reason("qyd")
                                                    } else if p.dark_circle > 0. {
                                                        self.checks.disabled_reason("hyq")
                                                    } else {
                                                        Some("先调整祛黑眼圈或祛眼袋".into())
                                                    }
                                                } else if child.models.is_empty() {
                                                    reason.clone()
                                                } else {
                                                    self.unavailable(child)
                                                };
                                            if self.control(
                                                ui,
                                                child,
                                                p,
                                                block.as_deref(),
                                                comparing,
                                                None,
                                            ) {
                                                changed = Some(child.label);
                                            }
                                        }
                                    });
                                }
                            });
                        }
                    }
                });
                if reset && count != 0 && !comparing {
                    for c in section.fields() {
                        *(c.field)(p) = c.default;
                    }
                    changed = Some(section.title);
                }
            }
        });
        changed
    }

    fn unavailable(&self, c: &Control) -> Option<String> {
        if c.min < 0. {
            return (!self.has_faces).then(|| "未检测到人脸".into());
        }
        c.models
            .iter()
            .find_map(|key| self.checks.disabled_reason(key))
    }

    fn control(
        &self,
        ui: &mut Ui,
        c: &Control,
        p: &mut pm_engine::AdjustParams,
        reason: Option<&str>,
        comparing: bool,
        details: Option<&mut Rect>,
    ) -> bool {
        let enabled = (self.ready || c.min < 0.) && reason.is_none();
        let value = (c.field)(p);
        let row = ui.add_enabled_ui(enabled, |ui| {
            if c.toggle {
                let mut checked = *value > 0.5;
                if adjust::beauty_switch(ui, c.label, &mut checked, c.hint) && !comparing {
                    *value = if checked { 100. } else { 0. };
                    return true;
                }
                return false;
            }
            adjust::beauty_slider(
                ui,
                c.label,
                value,
                c.min..=100.,
                c.default,
                comparing,
                details,
            )
        });
        if let Some(reason) = reason {
            ui.interact(
                row.response.rect,
                row.response.id.with("reason"),
                Sense::hover(),
            )
            .on_hover_text(reason);
        } else if let Some(hint) = c.hint {
            row.response.on_hover_text(hint);
        }
        row.inner
    }
}
