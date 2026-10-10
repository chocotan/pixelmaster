//! Independent crop transaction view. Subscribe to CropEvent and connect to the
//! render bridge/project in the host. No image samples or project writes here.
use crate::theme;
use gpui_kit::{
    component::{
        input::{Input, InputEvent, InputState},
        slider::{Slider, SliderEvent, SliderState, SliderValue},
    },
    div, px, AppContext, Context, Entity, EventEmitter, InteractiveElement, IntoElement,
    ParentElement, Render, StatefulInteractiveElement, Styled, Window,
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
    StraightenTool,
    AutoStraighten,
}
pub struct CropPanel {
    source: SourceSize,
    baseline: CropSettings,
    draft: CropSettings,
    guide: super::crop_guides::CropGuide,
    guide_orientation: u8,
    angle: Entity<SliderState>,
    inputs: Vec<Entity<InputState>>,
    dirty_inputs: [bool; 3],
    focused_inputs: [bool; 3],
    error: Option<String>,
    sync_inputs: bool,
    subscriptions: Vec<gpui_kit::Subscription>,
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
            angle,
            inputs: Vec::new(),
            dirty_inputs: [false; 3],
            focused_inputs: [false; 3],
            error: None,
            sync_inputs: true,
            subscriptions: vec![subscription],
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
        self.draft = self.baseline;
        self.error = None;
        self.sync_inputs = true;
        cx.emit(CropEvent::Cancel(self.baseline));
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
                        panel.dirty_inputs[index] = false;
                        let text = input.read(cx).value();
                        let result = text.trim().parse::<f64>();
                        let mut next = panel.draft;
                        match result {
                            Ok(value) if value.is_finite() => {
                                if index == 0 {
                                    next.straighten = value;
                                } else {
                                    let (mut width, mut height) = match next.aspect {
                                        CropAspect::Custom { width, height } => (width, height),
                                        _ => (1.0, 1.0),
                                    };
                                    if index == 1 {
                                        width = value;
                                    } else {
                                        height = value;
                                    }
                                    next.aspect = CropAspect::Custom { width, height };
                                }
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
                _ => (1.0, 1.0),
            };
            for (index, (input, value)) in self
                .inputs
                .iter()
                .zip([self.draft.straighten, w, h])
                .enumerate()
            {
                if self.focused_inputs[index] {
                    continue;
                }
                input.update(cx, |state, cx| {
                    state.set_value(format!("{value:.2}"), window, cx)
                });
            }
            self.sync_inputs = false;
        }
        let choices = [
            ("原始", CropAspect::Original),
            ("自由", CropAspect::Free),
            ("1:1", CropAspect::Square),
            ("4:5", CropAspect::FourFive),
            ("8.5:11", CropAspect::EightFiveEleven),
            ("5:7", CropAspect::FiveSeven),
            ("4:3", CropAspect::FourThree),
            ("3:2", CropAspect::ThreeTwo),
            ("16:9", CropAspect::SixteenNine),
            ("16:10", CropAspect::SixteenTen),
            (
                "自定义",
                CropAspect::Custom {
                    width: 1.0,
                    height: 1.0,
                },
            ),
        ];
        let aspects = choices
            .into_iter()
            .enumerate()
            .map(|(index, (label, aspect))| {
                let active =
                    std::mem::discriminant(&self.draft.aspect) == std::mem::discriminant(&aspect);
                div()
                    .id(("crop-aspect", index))
                    .h(px(28.0))
                    .px_2()
                    .flex()
                    .items_center()
                    .justify_center()
                    .bg(theme::rgb(if active {
                        theme::ACCENT
                    } else {
                        theme::RAISED_BG
                    }))
                    .text_color(theme::rgb(if active {
                        theme::ON_ACCENT
                    } else {
                        theme::TEXT_SECONDARY
                    }))
                    .on_click(cx.listener(move |panel, _, _, cx| {
                        let mut next = panel.draft;
                        next.aspect = aspect;
                        panel.preview(next, cx);
                    }))
                    .child(label)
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
        let custom = matches!(self.draft.aspect, CropAspect::Custom { .. }).then(|| {
            div()
                .flex()
                .gap_2()
                .items_center()
                .child(Input::new(&self.inputs[1]))
                .child(":")
                .child(Input::new(&self.inputs[2]))
        });
        let native = self
            .draft
            .frame(self.source)
            .map(|f| f.native_size())
            .unwrap_or((0, 0));
        div()
            .w_full()
            .flex()
            .flex_col()
            .gap_3()
            .p_3()
            .bg(theme::rgb(theme::PANEL_BG))
            .text_sm()
            .text_color(theme::rgb(theme::TEXT_PRIMARY))
            .child(div().child("裁剪与旋转").text_base())
            .child(
                div().flex().flex_wrap().gap_1().children(
                    super::crop_guides::CropGuide::ALL
                        .into_iter()
                        .enumerate()
                        .map(|(i, (guide, label))| {
                            div()
                                .id(("crop-guide", i))
                                .px_2()
                                .py_1()
                                .text_xs()
                                .bg(theme::rgb(if self.guide == guide {
                                    theme::RAISED_BORDER
                                } else {
                                    theme::PANEL_BG
                                }))
                                .child(label)
                                .on_click(cx.listener(move |panel, _, _, cx| {
                                    panel.guide = guide;
                                    cx.emit(CropEvent::Guide(guide, panel.guide_orientation));
                                    cx.notify();
                                }))
                        }),
                ),
            )
            .child(
                div()
                    .id("crop-guide-orientation")
                    .px_2()
                    .py_1()
                    .text_xs()
                    .child("翻转叠加方向")
                    .on_click(cx.listener(|panel, _, _, cx| {
                        panel.guide_orientation = (panel.guide_orientation + 1) % 4;
                        cx.emit(CropEvent::Guide(panel.guide, panel.guide_orientation));
                        cx.notify();
                    })),
            )
            .child(
                div()
                    .text_color(theme::rgb(theme::TEXT_SECONDARY))
                    .child("比例"),
            )
            .child(div().flex().flex_wrap().gap_1().children(aspects))
            .children(custom)
            .child(rotate)
            .child(flips)
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .child("拉直角度")
                    .child(div().w(px(88.0)).child(Input::new(&self.inputs[0]))),
            )
            .child(Slider::new(&self.angle))
            .child(
                div()
                    .id("crop-straighten")
                    .h(px(30.0))
                    .flex()
                    .items_center()
                    .justify_center()
                    .bg(theme::rgb(theme::RAISED_BG))
                    .on_click(cx.listener(|_, _, _, cx| cx.emit(CropEvent::StraightenTool)))
                    .child("画线拉直"),
            )
            .child(
                div()
                    .id("crop-auto-straighten")
                    .px_2()
                    .py_2()
                    .cursor_pointer()
                    .text_sm()
                    .child("自动拉直")
                    .on_click(cx.listener(|_, _, _, cx| cx.emit(CropEvent::AutoStraighten))),
            )
            .child(
                div()
                    .text_xs()
                    .text_color(theme::rgb(theme::TEXT_SECONDARY))
                    .child(format!("输出 {} × {} 像素", native.0, native.1)),
            )
            .children(
                self.error
                    .clone()
                    .map(|error| div().text_color(theme::rgb(0xff7878)).child(error)),
            )
            .child(
                div()
                    .flex()
                    .gap_2()
                    .child(
                        div()
                            .id("crop-reset")
                            .flex_1()
                            .h(px(30.0))
                            .flex()
                            .items_center()
                            .justify_center()
                            .bg(theme::rgb(theme::RAISED_BG))
                            .on_click(cx.listener(|panel, _, _, cx| {
                                panel.preview(CropSettings::default(), cx)
                            }))
                            .child("重置"),
                    )
                    .child(
                        div()
                            .id("crop-cancel")
                            .flex_1()
                            .h(px(30.0))
                            .flex()
                            .items_center()
                            .justify_center()
                            .bg(theme::rgb(theme::RAISED_BG))
                            .on_click(cx.listener(|panel, _, _, cx| panel.cancel(cx)))
                            .child("取消"),
                    )
                    .child(
                        div()
                            .id("crop-apply")
                            .flex_1()
                            .h(px(30.0))
                            .flex()
                            .items_center()
                            .justify_center()
                            .bg(theme::rgb(theme::ACCENT))
                            .on_click(cx.listener(|panel, _, _, cx| panel.apply(cx)))
                            .child("应用"),
                    ),
            )
    }
}
