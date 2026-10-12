//! Independent crop transaction view. Subscribe to CropEvent and connect to the
//! render bridge/project in the host. No image samples or project writes here.
use crate::theme;
use gpui_kit::{
    component::{
        button::{Button, ButtonVariants},
        input::{Input, InputEvent, InputState},
        menu::{DropdownMenu, PopupMenu, PopupMenuItem},
        slider::{Slider, SliderEvent, SliderState, SliderValue},
        Sizable,
    },
    div, px, AppContext, Context, Entity, EventEmitter, InteractiveElement, IntoElement,
    MouseButton, ParentElement, Render, StatefulInteractiveElement, Styled, Window,
};
// Host may replace this with `pub use pm_engine::crop as model` after exporting
// the engine module. The same source is used until that shared integration lands.
use model::{CropAspect, CropHandle, CropSettings, SourceSize};
pub use pm_engine::crop as model;

#[derive(Clone, Debug)]
pub enum CropEvent {
    Guide(super::crop_guides::CropGuide, u8),
    /// Transient draft: schedule a sharp interactive render, no disk write.
    Preview(CropSettings),
    /// Slider release / numeric commit requests final quality without persisting.
    FinishPreview(CropSettings),
    /// One undo step/persist, then native quality render.
    Apply(CropSettings),
    /// Restore transaction baseline, leave crop mode.
    Cancel(CropSettings),
    /// Next source-normalized pointer pair is passed to straighten_line().
    StraightenTool(bool),
    AutoStraighten,
}
pub struct CropPanel {
    source: SourceSize,
    baseline: CropSettings,
    draft: CropSettings,
    guide: super::crop_guides::CropGuide,
    guide_orientation: u8,
    locked_aspect: CropAspect,
    straighten_active: bool,
    angle: Entity<SliderState>,
    inputs: Vec<Entity<InputState>>,
    dirty_inputs: [bool; 3],
    focused_inputs: [bool; 3],
    error: Option<String>,
    sync_inputs: bool,
    subscriptions: Vec<gpui_kit::Subscription>,
    aspect_popup:Option<gpui_kit::WeakEntity<PopupMenu>>,
}
impl EventEmitter<CropEvent> for CropPanel {}
impl CropPanel {
    pub fn new(
        source: SourceSize,
        settings: CropSettings,
        cx: &mut Context<Self>,
    ) -> Result<Self, String> {
        settings.frame(source)?;
        let angle = cx.new(|_| {
            SliderState::new()
                .min(-45.0)
                .max(45.0)
                .step(0.01)
                .default_value(settings.straighten as f32)
        });
        let subscription = cx.subscribe(&angle, |panel, _, event, cx| {
            if let SliderEvent::Change(SliderValue::Single(value)) = event {
                let mut next = panel.draft;
                next.straighten = *value as f64;
                panel.preview(next, cx);
            }
            if matches!(event, SliderEvent::Release(_)) {
                cx.emit(CropEvent::FinishPreview(panel.draft));
            }
        });
        Ok(Self {
            source,
            baseline: settings,
            draft: settings,
            guide: super::crop_guides::CropGuide::Thirds,
            guide_orientation: 0,
            locked_aspect: CropAspect::Original,
            straighten_active: false,
            angle,
            inputs: Vec::new(),
            dirty_inputs: [false; 3],
            focused_inputs: [false; 3],
            error: None,
            sync_inputs: true,
            subscriptions: vec![subscription],
            aspect_popup:None,
        })
    }
    pub fn settings(&self) -> CropSettings {
        self.draft
    }
    pub fn source(&self) -> SourceSize {
        self.source
    }
    /// Switch photo/start a new transaction. Never carry a draft across photos.
    pub fn begin(
        &mut self,
        source: SourceSize,
        settings: CropSettings,
        cx: &mut Context<Self>,
    ) -> Result<(), String> {
        settings.frame(source)?;
        self.source = source;
        self.baseline = settings;
        self.draft = settings;
        self.straighten_active = false;
        self.locked_aspect = if matches!(settings.aspect, CropAspect::Free) {
            CropAspect::Original
        } else {
            settings.aspect
        };
        self.dirty_inputs = [false; 3];
        self.focused_inputs = [false; 3];
        self.error = None;
        self.sync_inputs = true;
        cx.notify();
        Ok(())
    }
    pub fn preview(&mut self, next: CropSettings, cx: &mut Context<Self>) {
        match next.constrained(self.source) {
            Ok(next) => {
                self.draft = next;
                if !matches!(next.aspect, CropAspect::Free) {
                    self.locked_aspect = next.aspect;
                }
                self.error = None;
                self.sync_inputs = true;
                cx.emit(CropEvent::Preview(next));
            }
            Err(error) => self.error = Some(error),
        }
        cx.notify();
    }
    /// Host retains the original settings at pointer-down and supplies cumulative
    /// deltas. This avoids drift and repeated resampling during a drag.
    pub fn drag(
        &mut self,
        start: CropSettings,
        handle: CropHandle,
        delta: [f64; 2],
        cx: &mut Context<Self>,
    ) {
        match model::drag_crop(start, handle, delta, self.source) {
            Ok(next) => self.preview(next, cx),
            Err(error) => {
                self.error = Some(error);
                cx.notify();
            }
        }
    }
    pub fn straighten_line(&mut self, a: [f64; 2], b: [f64; 2], cx: &mut Context<Self>) {
        self.straighten_active = false;
        match self.draft.straighten_line(a, b, self.source) {
            Ok(next) => self.preview(next, cx),
            Err(error) => {
                self.error = Some(error);
                cx.notify();
            }
        }
    }

    pub fn auto_result(&mut self, result: Result<f64, String>, cx: &mut Context<Self>) {
        match result {
            Ok(angle) => {
                let mut next = self.draft;
                next.straighten = angle;
                self.preview(next, cx);
            }
            Err(error) => {
                self.error = Some(error);
                cx.notify();
            }
        }
    }
    pub fn apply(&mut self, cx: &mut Context<Self>) {
        match self.draft.frame(self.source) {
            Ok(_) => {
                self.baseline = self.draft;
                cx.emit(CropEvent::Apply(self.draft));
            }
            Err(error) => self.error = Some(error),
        }
        cx.notify();
    }
    pub fn cancel(&mut self, cx: &mut Context<Self>) {
        // LightCraft exits crop with Esc without undoing the visible edit.
        self.baseline = self.draft;
        self.straighten_active = false;
        self.error = None;
        self.sync_inputs = true;
        cx.emit(CropEvent::Apply(self.draft));
        cx.notify();
    }
    fn rotate(&mut self, clockwise: bool, cx: &mut Context<Self>) {
        match self.draft.rotate_quarter(clockwise, self.source) {
            Ok(next) => self.preview(next, cx),
            Err(error) => {
                self.error = Some(error);
                cx.notify();
            }
        }
    }
    fn ensure_inputs(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if !self.inputs.is_empty() {
            return;
        }
        for index in 0..3 {
            let input = cx.new(|cx| InputState::new(window, cx));
            let subscription = cx.subscribe_in(
                &input,
                window,
                move |panel, input, event: &InputEvent, _, cx| {
                    match event {
                        InputEvent::Focus => panel.focused_inputs[index] = true,
                        InputEvent::Change => panel.dirty_inputs[index] = true,
                        InputEvent::Blur => panel.focused_inputs[index] = false,
                        _ => {}
                    }
                    if matches!(
                        event,
                        InputEvent::PressEnter {
                            secondary: false,
                            ..
                        } | InputEvent::Blur
                    ) && panel.dirty_inputs[index]
                    {
                        if index > 0 {
                            if matches!(
                                event,
                                InputEvent::PressEnter {
                                    secondary: false,
                                    ..
                                }
                            ) {
                                panel.apply_custom(cx);
                            }
                            return;
                        }
                        panel.dirty_inputs[index] = false;
                        let text = input.read(cx).value();
                        let result = text
                            .trim()
                            .trim_end_matches('°')
                            .trim()
                            .replace(',', ".")
                            .parse::<f64>();
                        let mut next = panel.draft;
                        match result {
                            Ok(value) if value.is_finite() => {
                                next.straighten =
                                    (value.clamp(-45.0, 45.0) * 100.0).round() / 100.0;
                                panel.preview(next, cx);
                                if panel.error.is_none() {
                                    cx.emit(CropEvent::FinishPreview(panel.draft));
                                }
                            }
                            _ => {
                                panel.error = Some("请输入有效数字".into());
                                panel.sync_inputs = true;
                                cx.notify();
                            }
                        }
                    }
                },
            );
            self.inputs.push(input);
            self.subscriptions.push(subscription);
        }
    }
    fn apply_custom(&mut self, cx: &mut Context<Self>) {
        let value = |index: usize| {
            self.inputs[index]
                .read(cx)
                .value()
                .trim()
                .replace(',', ".")
                .parse::<f64>()
        };
        match (value(1), value(2)) {
            (Ok(width), Ok(height)) => {
                let mut next = self.draft;
                next.aspect = CropAspect::Custom { width, height };
                self.dirty_inputs[1] = false;
                self.dirty_inputs[2] = false;
                self.preview(next, cx);
                if self.error.is_none() {
                    cx.emit(CropEvent::FinishPreview(self.draft));
                    if let Some(popup)=self.aspect_popup.take().and_then(|popup|popup.upgrade()) {
                        popup.update(cx,|_,cx|cx.emit(gpui_kit::DismissEvent));
                    }
                }
            }
            _ => {
                self.error = Some("请输入有效的宽高比例".into());
                cx.notify();
            }
        }
    }
}
impl Render for CropPanel {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        self.ensure_inputs(window, cx);
        if self.sync_inputs {
            self.angle.update(cx, |state, cx| {
                state.set_value(
                    SliderValue::Single(self.draft.straighten as f32),
                    window,
                    cx,
                )
            });
            let (w, h) = match self.draft.aspect {
                CropAspect::Custom { width, height } => (width, height),
                _ => (3.0, 2.0),
            };
            for (index, (input, value)) in self
                .inputs
                .iter()
                .zip([self.draft.straighten, w, h])
                .enumerate()
            {
                if self.focused_inputs[index] || self.dirty_inputs[index] {
                    continue;
                }
                input.update(cx, |state, cx| {
                    state.set_value(format!("{value:.2}"), window, cx)
                });
            }
            self.sync_inputs = false;
        }
        let choices = [
            ("自由", CropAspect::Free),
            ("原始", CropAspect::Original),
            ("1 × 1", CropAspect::Square),
            ("4 × 5 / 8 × 10", CropAspect::FourFive),
            ("8.5 × 11", CropAspect::EightFiveEleven),
            ("5 × 7", CropAspect::FiveSeven),
            (
                "2 × 3 / 4 × 6",
                CropAspect::Custom {
                    width: 2.0,
                    height: 3.0,
                },
            ),
            ("4 × 3", CropAspect::FourThree),
            ("16 × 9", CropAspect::SixteenNine),
            ("16 × 10", CropAspect::SixteenTen),
        ];
        let label = choices
            .iter()
            .find(|(_, aspect)| *aspect == self.draft.aspect)
            .map(|(label, _)| (*label).to_owned())
            .unwrap_or_else(|| "自定义".into());
        let view = cx.entity();
        let width = self.inputs[1].clone();
        let height = self.inputs[2].clone();
        let aspects = Button::new("crop-aspect-menu")
            .label(format!("{label} ▾"))
            .dropdown_menu(move |mut menu, _, menu_cx| {
                let popup=menu_cx.entity().downgrade();
                view.update(menu_cx,|panel,_|panel.aspect_popup=Some(popup));
                for (label, aspect) in choices {
                    let view = view.clone();
                    menu = menu.item(PopupMenuItem::new(label).on_click(move |_, _, cx| {
                        view.update(cx, |panel, cx| {
                            let mut next = panel.draft;
                            next.aspect = aspect;
                            panel.preview(next, cx);
                        });
                    }));
                }
                let view = view.clone();
                let width = width.clone();
                let height = height.clone();
                menu.separator().item(PopupMenuItem::element(move |_, _| {
                    div()
                        .p_2()
                        .flex()
                        .flex_col()
                        .gap_2()
                        .child("自定义")
                        .child(
                            div()
                                .flex()
                                .gap_1()
                                .items_center()
                                .child(Input::new(&width).w(px(75.0)))
                                .child("×")
                                .child(Input::new(&height).w(px(75.0))),
                        )
                        .child(Button::new("crop-custom-apply").label("应用").on_click({
                            let view = view.clone();
                            move |_, _, cx| {
                                view.update(cx, |panel, cx| panel.apply_custom(cx));
                            }
                        }))
                }))
            });
        let rotate = div().flex().gap_2().children(
            [("向左 90°", false), ("向右 90°", true)]
                .into_iter()
                .enumerate()
                .map(|(i, (label, right))| {
                    div()
                        .id(("crop-turn", i))
                        .flex_1()
                        .h(px(30.0))
                        .flex()
                        .items_center()
                        .justify_center()
                        .bg(theme::rgb(theme::RAISED_BG))
                        .on_click(cx.listener(move |panel, _, _, cx| panel.rotate(right, cx)))
                        .child(label)
                }),
        );
        let flips = div().flex().gap_2().children(
            [
                ("水平翻转", self.draft.flip_h),
                ("垂直翻转", self.draft.flip_v),
            ]
            .into_iter()
            .enumerate()
            .map(|(i, (label, active))| {
                div()
                    .id(("crop-flip", i))
                    .flex_1()
                    .h(px(30.0))
                    .flex()
                    .items_center()
                    .justify_center()
                    .bg(theme::rgb(if active {
                        theme::ACCENT
                    } else {
                        theme::RAISED_BG
                    }))
                    .on_click(cx.listener(move |panel, _, _, cx| {
                        let mut next = panel.draft;
                        if i == 0 {
                            next.flip_h = !next.flip_h;
                        } else {
                            next.flip_v = !next.flip_v;
                        }
                        panel.preview(next, cx);
                    }))
                    .child(label)
            }),
        );
        div()
            .w_full()
            .flex()
            .flex_col()
            .gap_3()
            .p_3()
            .bg(theme::rgb(theme::PANEL_BG))
            .text_sm()
            .text_color(theme::rgb(theme::TEXT_PRIMARY))
            .capture_key_down(
                cx.listener(|panel, event: &gpui_kit::KeyDownEvent, window, cx| {
                    if event.keystroke.key == "escape" && panel.focused_inputs[0] {
                        panel.inputs[0].update(cx, |state, cx| {
                            state.set_value(format!("{:.2}", panel.draft.straighten), window, cx)
                        });
                        panel.dirty_inputs[0] = false;
                        panel.focused_inputs[0] = false;
                        window.blur(cx);
                        cx.stop_propagation();
                        cx.notify();
                    }
                }),
            )
            .child(div().child("裁剪").text_base())
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .child("比例")
                    .child(aspects)
                    .child(
                        Button::new("crop-aspect-lock")
                            .label(if matches!(self.draft.aspect, CropAspect::Free) {
                                "解锁"
                            } else {
                                "锁定"
                            })
                            .on_click(cx.listener(|panel, _, _, cx| {
                                let mut next = panel.draft;
                                next.aspect = if matches!(next.aspect, CropAspect::Free) {
                                    panel.locked_aspect
                                } else {
                                    CropAspect::Free
                                };
                                panel.preview(next, cx);
                            })),
                    ),
            )
            .child(rotate)
            .child(flips)
            .child(
                div()
                    .flex()
                    .justify_between()
                    .child(
                        Button::new("crop-aspect-swap")
                            .ghost()
                            .small()
                            .label("交换比例")
                            .on_click(cx.listener(|panel, _, _, cx| {
                                let mut next = panel.draft;
                                if let Ok(Some(ratio)) =
                                    next.aspect.ratio(panel.source, next.quarter_turns)
                                {
                                    next.aspect = CropAspect::Custom {
                                        width: 1.0,
                                        height: ratio,
                                    };
                                    panel.preview(next, cx);
                                }
                            })),
                    )
                    .child(
                        Button::new("crop-reset")
                            .ghost()
                            .small()
                            .label("重置")
                            .on_click(cx.listener(|panel, _, _, cx| {
                                panel.preview(CropSettings::default(), cx)
                            })),
                    ),
            )
            .child(
                div()
                    .text_color(theme::rgb(theme::TEXT_SECONDARY))
                    .child("拉直"),
            )
            .child(Slider::new(&self.angle))
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .child("角度")
                    .child(
                        div()
                            .flex()
                            .gap_1()
                            .items_center()
                            .child(div().w(px(88.0)).child(Input::new(&self.inputs[0])))
                            .child("°"),
                    ),
            )
            .child(
                div()
                    .flex()
                    .gap_2()
                    .child(
                        div()
                            .id("crop-straighten")
                            .h(px(30.0))
                            .flex()
                            .items_center()
                            .justify_center()
                            .flex_1()
                            .bg(theme::rgb(if self.straighten_active {
                                theme::ACCENT
                            } else {
                                theme::RAISED_BG
                            }))
                            .text_color(theme::rgb(if self.straighten_active {
                                theme::ON_ACCENT
                            } else {
                                theme::TEXT_PRIMARY
                            }))
                            .on_mouse_down(
                                MouseButton::Left,
                                cx.listener(|panel, event: &gpui_kit::MouseDownEvent, _, cx| {
                                    if event.click_count >= 2 {
                                        panel.straighten_active = false;
                                        cx.emit(CropEvent::StraightenTool(false));
                                        cx.emit(CropEvent::AutoStraighten);
                                    } else {
                                        panel.straighten_active = !panel.straighten_active;
                                        cx.emit(CropEvent::StraightenTool(panel.straighten_active));
                                    }
                                    cx.notify();
                                }),
                            )
                            .child("拉直工具"),
                    )
                    .child(
                        div()
                            .id("crop-auto-straighten")
                            .px_2()
                            .py_2()
                            .cursor_pointer()
                            .text_sm()
                            .child("自动")
                            .on_click(
                                cx.listener(|_, _, _, cx| cx.emit(CropEvent::AutoStraighten)),
                            ),
                    ),
            )
            .child(
                div()
                    .text_color(theme::rgb(theme::TEXT_SECONDARY))
                    .child("叠加参考线"),
            )
            .children(
                super::crop_guides::CropGuide::ALL
                    .chunks(4)
                    .enumerate()
                    .map(|(row, guides)| {
                        div()
                            .flex()
                            .gap_1()
                            .children(guides.iter().copied().enumerate().map(
                                |(column, (guide, label))| {
                                    div()
                                        .id(("crop-guide", row * 4 + column))
                                        .flex_1()
                                        .h(px(28.0))
                                        .flex()
                                        .items_center()
                                        .justify_center()
                                        .text_xs()
                                        .bg(theme::rgb(if self.guide == guide {
                                            theme::ACCENT
                                        } else {
                                            theme::RAISED_BG
                                        }))
                                        .text_color(theme::rgb(if self.guide == guide {
                                            theme::ON_ACCENT
                                        } else {
                                            theme::TEXT_SECONDARY
                                        }))
                                        .child(label)
                                        .on_click(cx.listener(move |panel, _, _, cx| {
                                            panel.guide = guide;
                                            cx.emit(CropEvent::Guide(
                                                guide,
                                                panel.guide_orientation,
                                            ));
                                            cx.notify();
                                        }))
                                },
                            ))
                    }),
            )
            .children(
                matches!(
                    self.guide,
                    super::crop_guides::CropGuide::Triangle | super::crop_guides::CropGuide::Spiral
                )
                .then(|| {
                    Button::new("crop-guide-orientation")
                        .ghost()
                        .small()
                        .label("翻转叠加方向")
                        .on_click(cx.listener(|panel, _, _, cx| {
                            panel.guide_orientation = (panel.guide_orientation + 1) % 4;
                            cx.emit(CropEvent::Guide(panel.guide, panel.guide_orientation));
                            cx.notify();
                        }))
                }),
            )
            .children(
                self.error
                    .clone()
                    .map(|error| div().text_color(theme::rgb(0xff7878)).child(error)),
            )
    }
}
