use super::GROUPS;
use crate::{
    adjust, icons,
    library::widgets::Palette,
    masks::Masks,
    models::{Availability, BeautyAvailability},
    render::{Command, Worker},
    style::ACCENT,
    widgets::{at, button, Look},
};
use egui::{vec2, Align2, FontId, Rect, Sense, Ui};
use pm_engine::project::PhotoEntry;
use std::sync::mpsc;

pub struct Panel {
    checks: Checks,
    ready: bool,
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

    pub fn controls(&self, ui: &mut Ui, photo: &mut PhotoEntry) -> Option<&'static str> {
        let mut changed = None;
        let p = &mut photo.params;
        ui.push_id(("beauty", &photo.path), |ui| {
            ui.spacing_mut().item_spacing = egui::Vec2::ZERO;
            for &(title, effects) in GROUPS {
                let reset = adjust::section_with_default(ui, title, true, |ui| {
                    for effect in effects {
                        let reason = self.checks.disabled_reason(effect.key);
                        if self.slider(ui, effect.label, (effect.slider)(p), reason.as_deref()) {
                            changed = Some(effect.label);
                        }
                        if effect.key == "qyd" {
                            let inactive =
                                (p.retouch_qyd <= 0.).then_some("先调整祛眼袋，再设置卧蚕保护");
                            if self.slider(
                                ui,
                                "卧蚕保护",
                                &mut p.retouch_wocan_keep,
                                reason.as_deref().or(inactive),
                            ) {
                                changed = Some("卧蚕保护");
                            }
                        }
                    }
                });
                // Keep reset usable for a reopened recipe whose model is now missing.
                if reset {
                    for effect in effects {
                        let value = (effect.slider)(p);
                        if *value != 0. {
                            *value = 0.;
                            changed = Some(title);
                        }
                        if effect.key == "qyd" && p.retouch_wocan_keep != 0. {
                            p.retouch_wocan_keep = 0.;
                            changed = Some(title);
                        }
                    }
                }
            }
        });
        changed
    }

    fn slider(&self, ui: &mut Ui, label: &str, value: &mut f32, reason: Option<&str>) -> bool {
        let enabled = self.ready && reason.is_none();
        let row = ui.add_enabled_ui(enabled, |ui| {
            adjust::slider(ui, label, value, 0.0..=100., 0., 0)
        });
        if let Some(reason) = reason {
            ui.interact(
                row.response.rect,
                row.response.id.with("reason"),
                Sense::hover(),
            )
            .on_hover_text(reason);
        } else if enabled && label == "卧蚕保护" {
            ui.painter().text(
                row.response.rect.left_top() + vec2(58., 12.),
                Align2::LEFT_CENTER,
                "随祛眼袋生效",
                FontId::proportional(10.),
                if ui.visuals().dark_mode {
                    ACCENT
                } else {
                    Palette::get(ui.ctx()).accent_hover
                },
            );
        }
        row.inner
    }
}
