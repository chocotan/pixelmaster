use std::sync::Arc;

use gpui_kit::{
    component::{
        input::{Input, InputEvent, InputState},
        slider::{Slider, SliderEvent, SliderState, SliderValue},
    },
    div, px, AppContext, Context, Entity, Focusable, InteractiveElement, IntoElement, MouseButton,
    MouseDownEvent, ParentElement, Render, StatefulInteractiveElement, Styled, Window,
};
use pm_engine::AdjustParams;

use crate::{
    bridge::RenderBridge,
    state::{EditorState, ProjectState},
    theme,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ParamField {
    Exposure,
    Contrast,
    Brightness,
    Highlights,
    Shadows,
    Whites,
    Blacks,
    Kelvin,
    Tint,
    Vibrance,
    Saturation,
    Texture,
    Clarity,
    Dehaze,
    CalibRh,
    CalibRs,
    CalibGh,
    CalibGs,
    CalibBh,
    CalibBs,
    SkinSmooth,
    Blemish,
    KeepTexture,
    Deoil,
    SkinTexture,
    SkinGlow,
    SkinWhiten,
    SkinRuddy,
    FaceBright,
    FaceSkinUniform,
    BodySkinUniform,
    DarkCircle,
    TeethWhite,
    EyeBright,
    EyeRed,
    FaceSlim,
    FaceSmall,
    VFace,
    ChinLen,
    ChinSharp,
    EyeSize,
    EyeDist,
    NoseSize,
    MouthSize,
    MouthWidth,
    Local { record: u8, index: u8 },
}

impl ParamField {
    pub const fn label(self) -> &'static str {
        match self {
            Self::Exposure => "曝光",
            Self::Contrast => "对比度",
            Self::Brightness => "亮度",
            Self::Highlights => "高光",
            Self::Shadows => "阴影",
            Self::Whites => "白色",
            Self::Blacks => "黑色",
            Self::Kelvin => "色温",
            Self::Tint => "色调",
            Self::Vibrance => "自然饱和度",
            Self::Saturation => "饱和度",
            Self::Texture => "纹理",
            Self::Clarity => "清晰度",
            Self::Dehaze => "去雾",
            Self::CalibRh => "红色色相",
            Self::CalibRs => "红色饱和",
            Self::CalibGh => "绿色色相",
            Self::CalibGs => "绿色饱和",
            Self::CalibBh => "蓝色色相",
            Self::CalibBs => "蓝色饱和",
            Self::SkinSmooth => "磨皮",
            Self::Blemish => "祛斑祛痘",
            Self::KeepTexture => "质感保留",
            Self::Deoil => "祛油光",
            Self::SkinTexture => "皮肤纹理",
            Self::SkinGlow => "光泽度",
            Self::SkinWhiten => "美白",
            Self::SkinRuddy => "红润",
            Self::FaceBright => "面部提亮",
            Self::FaceSkinUniform => "面部肤色统一",
            Self::BodySkinUniform => "身体肤色统一",
            Self::DarkCircle => "祛黑眼圈",
            Self::TeethWhite => "牙齿美白",
            Self::EyeBright => "亮眼",
            Self::EyeRed => "祛红血丝",
            Self::FaceSlim => "瘦脸",
            Self::FaceSmall => "小脸",
            Self::VFace => "V脸",
            Self::ChinLen => "下巴长短",
            Self::ChinSharp => "尖下巴",
            Self::EyeSize => "大眼",
            Self::EyeDist => "眼距",
            Self::NoseSize => "鼻子大小",
            Self::MouthSize => "嘴巴大小",
            Self::MouthWidth => "嘴宽",
            Self::Local { index: 0, .. } => "曝光",
            Self::Local { index: 1, .. } => "对比度",
            Self::Local { index: 2, .. } => "亮度",
            Self::Local { index: 3, .. } => "高光",
            Self::Local { index: 4, .. } => "阴影",
            Self::Local { index: 5, .. } => "白色",
            Self::Local { index: 6, .. } => "黑色",
            Self::Local { index: 7, .. } => "纹理",
            Self::Local { index: 8, .. } => "清晰度",
            Self::Local { index: 9, .. } => "祛雾",
            Self::Local { index: 10, .. } => "自然饱和度",
            Self::Local { index: 11, .. } => "饱和度",
            Self::Local { .. } => "局部调整",
        }
    }

    pub const fn range(self) -> (f32, f32, f32) {
        match self {
            Self::Exposure => (-5.0, 5.0, 0.01),
            Self::SkinSmooth
            | Self::Blemish
            | Self::KeepTexture
            | Self::Deoil
            | Self::SkinGlow
            | Self::SkinWhiten
            | Self::SkinRuddy
            | Self::FaceBright
            | Self::FaceSkinUniform
            | Self::BodySkinUniform
            | Self::DarkCircle
            | Self::TeethWhite
            | Self::EyeBright
            | Self::EyeRed => (0.0, 100.0, 1.0),
            Self::Local { index: 0, .. } => (-5.0, 5.0, 0.01),
            Self::Local { .. } => (-100.0, 100.0, 1.0),
            Self::Kelvin => (0.0, 12000.0, 50.0),
            _ => (-100.0, 100.0, 1.0),
        }
    }

    pub const fn get(self, p: &AdjustParams) -> f32 {
        match self {
            Self::Exposure => p.exposure,
            Self::Contrast => p.contrast,
            Self::Brightness => p.brightness,
            Self::Highlights => p.highlights,
            Self::Shadows => p.shadows,
            Self::Whites => p.whites,
            Self::Blacks => p.blacks,
            Self::Kelvin => p.kelvin,
            Self::Tint => p.tint,
            Self::Vibrance => p.vibrance,
            Self::Saturation => p.saturation,
            Self::Texture => p.texture,
            Self::Clarity => p.clarity,
            Self::Dehaze => p.dehaze,
            Self::CalibRh => p.calib_rh,
            Self::CalibRs => p.calib_rs,
            Self::CalibGh => p.calib_gh,
            Self::CalibGs => p.calib_gs,
            Self::CalibBh => p.calib_bh,
            Self::CalibBs => p.calib_bs,
            Self::SkinSmooth => p.skin_smooth,
            Self::Blemish => p.blemish,
            Self::KeepTexture => p.keep_texture,
            Self::Deoil => p.deoil,
            Self::SkinTexture => p.skin_texture,
            Self::SkinGlow => p.skin_glow,
            Self::SkinWhiten => p.skin_whiten,
            Self::SkinRuddy => p.skin_ruddy,
            Self::FaceBright => p.face_bright,
            Self::FaceSkinUniform => p.face_skin_uniform,
            Self::BodySkinUniform => p.body_skin_uniform,
            Self::DarkCircle => p.dark_circle,
            Self::TeethWhite => p.teeth_white,
            Self::EyeBright => p.eye_bright,
            Self::EyeRed => p.eye_red,
            Self::FaceSlim => p.face_slim,
            Self::FaceSmall => p.face_small,
            Self::VFace => p.v_face,
            Self::ChinLen => p.chin_len,
            Self::ChinSharp => p.chin_sharp,
            Self::EyeSize => p.eye_size,
            Self::EyeDist => p.eye_dist,
            Self::NoseSize => p.nose_size,
            Self::MouthSize => p.mouth_size,
            Self::MouthWidth => p.mouth_width,
            Self::Local { record, index } => {
                p.lt_adjustment_bank[record as usize * 12 + index as usize]
            }
        }
    }

    pub const fn set(self, p: &mut AdjustParams, value: f32) {
        match self {
            Self::Exposure => p.exposure = value,
            Self::Contrast => p.contrast = value,
            Self::Brightness => p.brightness = value,
            Self::Highlights => p.highlights = value,
            Self::Shadows => p.shadows = value,
            Self::Whites => p.whites = value,
            Self::Blacks => p.blacks = value,
            Self::Kelvin => p.kelvin = value,
            Self::Tint => p.tint = value,
            Self::Vibrance => p.vibrance = value,
            Self::Saturation => p.saturation = value,
            Self::Texture => p.texture = value,
            Self::Clarity => p.clarity = value,
            Self::Dehaze => p.dehaze = value,
            Self::CalibRh => p.calib_rh = value,
            Self::CalibRs => p.calib_rs = value,
            Self::CalibGh => p.calib_gh = value,
            Self::CalibGs => p.calib_gs = value,
            Self::CalibBh => p.calib_bh = value,
            Self::CalibBs => p.calib_bs = value,
            Self::SkinSmooth => p.skin_smooth = value,
            Self::Blemish => p.blemish = value,
            Self::KeepTexture => p.keep_texture = value,
            Self::Deoil => p.deoil = value,
            Self::SkinTexture => p.skin_texture = value,
            Self::SkinGlow => p.skin_glow = value,
            Self::SkinWhiten => p.skin_whiten = value,
            Self::SkinRuddy => p.skin_ruddy = value,
            Self::FaceBright => p.face_bright = value,
            Self::FaceSkinUniform => p.face_skin_uniform = value,
            Self::BodySkinUniform => p.body_skin_uniform = value,
            Self::DarkCircle => p.dark_circle = value,
            Self::TeethWhite => p.teeth_white = value,
            Self::EyeBright => p.eye_bright = value,
            Self::EyeRed => p.eye_red = value,
            Self::FaceSlim => p.face_slim = value,
            Self::FaceSmall => p.face_small = value,
            Self::VFace => p.v_face = value,
            Self::ChinLen => p.chin_len = value,
            Self::ChinSharp => p.chin_sharp = value,
            Self::EyeSize => p.eye_size = value,
            Self::EyeDist => p.eye_dist = value,
            Self::NoseSize => p.nose_size = value,
            Self::MouthSize => p.mouth_size = value,
            Self::MouthWidth => p.mouth_width = value,
            Self::Local { record, index } => {
                p.lt_adjustment_bank[record as usize * 12 + index as usize] = value
            }
        }
    }

    pub const fn is_geometry(self) -> bool {
        matches!(
            self,
            Self::FaceSlim
                | Self::FaceSmall
                | Self::VFace
                | Self::ChinLen
                | Self::ChinSharp
                | Self::EyeSize
                | Self::EyeDist
                | Self::NoseSize
                | Self::MouthSize
                | Self::MouthWidth
        )
    }
    pub const fn is_ai(self) -> bool {
        matches!(
            self,
            Self::SkinSmooth
                | Self::Blemish
                | Self::KeepTexture
                | Self::Deoil
                | Self::SkinTexture
                | Self::SkinGlow
                | Self::SkinWhiten
                | Self::SkinRuddy
                | Self::FaceBright
                | Self::FaceSkinUniform
                | Self::BodySkinUniform
                | Self::DarkCircle
                | Self::TeethWhite
                | Self::EyeBright
                | Self::EyeRed
                | Self::FaceSlim
                | Self::FaceSmall
                | Self::VFace
                | Self::ChinLen
                | Self::ChinSharp
                | Self::EyeSize
                | Self::EyeDist
                | Self::NoseSize
                | Self::MouthSize
                | Self::MouthWidth
        )
    }

    pub const fn default(self) -> f32 {
        match self {
            Self::Kelvin => 0.0,
            Self::Exposure => 0.0,
            Self::KeepTexture => 50.0,
            Self::Local { .. } => 0.0,
            _ => 0.0,
        }
    }
}

pub struct ResetSlider {
    pub field: ParamField,
    project: Entity<ProjectState>,
    editor: Entity<EditorState>,
    bridge: Arc<RenderBridge>,
    slider: Entity<SliderState>,
    pending_value: Option<f32>,
    input: Option<Entity<InputState>>,
    input_subscription: Option<gpui_kit::Subscription>,
    editing: bool,
    _subscriptions: Vec<gpui_kit::Subscription>,
}

impl ResetSlider {
    pub fn new(
        cx: &mut Context<Self>,
        project: Entity<ProjectState>,
        editor: Entity<EditorState>,
        bridge: Arc<RenderBridge>,
        field: ParamField,
    ) -> Self {
        let (min, max, step) = field.range();
        let initial = field.get(&editor.read(cx).params);
        if field == ParamField::KeepTexture {
            eprintln!(
                "[pixelmaster] slider init label={} value={initial:.0}",
                field.label()
            );
        }
        let slider = cx.new(|_| {
            SliderState::new()
                .min(min)
                .max(max)
                .step(step)
                .default_value(initial)
        });
        let editor_for_slider = editor.clone();
        let project_for_slider = project.clone();
        let bridge_for_slider = bridge.clone();
        let editor_for_observe = editor.clone();
        let observe = cx.observe(&editor_for_observe, move |view, editor, cx| {
            let value = field.get(&editor.read(cx).params);
            if (view.slider.read(cx).value().end() - value).abs() > field.range().2 * 0.5 {
                view.pending_value = Some(value);
                cx.notify();
            }
        });
        let subscription = cx.subscribe(&slider, move |_slider, _, event, cx| {
            let SliderEvent::Change(SliderValue::Single(value)) = event else {
                return;
            };
            editor_for_slider.update(cx, |state, cx| {
                field.set(&mut state.params, *value);
                cx.notify();
            });
            let params = editor_for_slider.read(cx).params;
            if let Err(error) = bridge_for_slider.submit_render(params, 1536, 1024) {
                eprintln!("[pixelmaster] {} submit failed: {error}", field.label());
            }
            if field.is_geometry() {
                if let Err(error) = bridge_for_slider.refresh_geometry(params) {
                    eprintln!("[pixelmaster] geometry submit failed: {error}");
                }
            }
            Self::persist(&project_for_slider, &editor_for_slider, cx);
        });
        Self {
            field,
            project,
            editor,
            bridge,
            slider,
            pending_value: None,
            input: None,
            input_subscription: None,
            editing: false,
            _subscriptions: vec![subscription, observe],
        }
    }

    fn persist(
        project: &Entity<ProjectState>,
        editor: &Entity<EditorState>,
        cx: &mut Context<Self>,
    ) {
        project.update(cx, |state, cx| {
            if let Some(index) = state.current {
                state.sync_from_editor(index, &editor.read(cx));
                cx.notify();
            }
        });
    }

    fn reset(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.editing = false;
        self.slider.update(cx, |slider, cx| {
            slider.set_value(self.field.default(), window, cx)
        });
        self.editor.update(cx, |state, cx| {
            self.field.set(&mut state.params, self.field.default());
            cx.notify();
        });
        eprintln!(
            "[pixelmaster] slider reset label={} value={:+.2}",
            self.field.label(),
            self.field.default()
        );
        let params = self.editor.read(cx).params;
        let _ = self.bridge.submit_render(params, 1536, 1024);
        Self::persist(&self.project.clone(), &self.editor.clone(), cx);
    }

    fn apply_value(&mut self, value: f32, window: &mut Window, cx: &mut Context<Self>) {
        let (min, max, _) = self.field.range();
        let value = value.clamp(min, max);
        self.slider
            .update(cx, |slider, cx| slider.set_value(value, window, cx));
        self.editor.update(cx, |state, cx| {
            self.field.set(&mut state.params, value);
            eprintln!(
                "[pixelmaster] param applied field={} value={value:.2}",
                self.field.label()
            );
            cx.notify();
        });
        if let Err(error) = self
            .bridge
            .submit_render(self.editor.read(cx).params, 1536, 1024)
        {
            eprintln!(
                "[pixelmaster] {} submit failed: {error}",
                self.field.label()
            );
        }
        Self::persist(&self.project, &self.editor, cx);
    }

    fn begin_edit(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        eprintln!("[pixelmaster] slider begin edit label={}", self.field.label());
        let Some(input) = self.input.clone() else {
            return;
        };
        let value = self.edit_value(cx);
        input.update(cx, |input, cx| input.set_value(value, window, cx));
        self.editing = true;
        input.read(cx).focus_handle(cx).focus(window, cx);
        cx.notify();
    }

    fn commit_input(&mut self, text: &str, window: &mut Window, cx: &mut Context<Self>) {
        if !self.editing {
            return;
        }
        self.editing = false;
        if let Ok(value) = text.trim().parse::<f32>() {
            self.apply_value(value, window, cx);
        } else {
            cx.notify();
        }
    }

    fn cancel_input(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if !self.editing {
            return;
        }
        self.editing = false;
        let value = self.edit_value(cx);
        if let Some(input) = self.input.clone() {
            input.update(cx, |input, cx| input.set_value(value, window, cx));
        }
        cx.notify();
    }

    fn edit_value(&self, cx: &Context<Self>) -> String {
        let value = self.slider.read(cx).value().end();
        match self.field {
            ParamField::Exposure => format!("{value:+.2}"),
            ParamField::Kelvin => format!("{value:.0}"),
            _ => format!("{value:+.0}"),
        }
    }

    fn ensure_input(&mut self, window: &mut Window, cx: &mut Context<Self>) -> Entity<InputState> {
        if let Some(input) = self.input.clone() {
            return input;
        }
        let input = cx.new(|cx| InputState::new(window, cx));
        let subscription = cx.subscribe_in(
            &input,
            window,
            move |view, input, event: &InputEvent, window, cx| match event {
                InputEvent::PressEnter {
                    secondary: false, ..
                } => {
                    let text = input.read(cx).value();
                    view.commit_input(&text, window, cx);
                }
                InputEvent::Blur => {
                    let text = input.read(cx).value();
                    view.commit_input(&text, window, cx);
                }
                _ => {}
            },
        );
        self.input = Some(input.clone());
        self.input_subscription = Some(subscription);
        input
    }
}

impl Render for ResetSlider {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        if let Some(value) = self.pending_value.take() {
            if (self.slider.read(cx).value().end() - value).abs() > self.field.range().2 * 0.5 {
                self.slider
                    .update(cx, |slider, cx| slider.set_value(value, window, cx));
            }
        }
        let view = cx.entity();
        let input = self.ensure_input(window, cx);
        let current_value = self.slider.read(cx).value().end();
        let edit_value = self.edit_value(cx);
        if !self.editing && input.read(cx).value() != edit_value {
            input.update(cx, |input, cx| {
                input.set_value(edit_value.clone(), window, cx)
            });
        }
        let value = match self.field {
            ParamField::Exposure => format!("{current_value:+.2}"),
            ParamField::Kelvin if current_value == 0.0 => "原照设置".into(),
            ParamField::Kelvin => format!("{current_value:.0} K"),
            _ if current_value == 0.0 => "0".into(),
            _ => format!("{current_value:+.0}"),
        };
        let view_for_edit = view.clone();
        let view_for_reset = view.clone();
        let view_for_keys = view.clone();
        let slider_color = theme::rgb(if self.field.is_ai() {
            theme::AI_ACCENT
        } else {
            theme::ACCENT
        });
        let value_element = if self.editing {
            Input::new(&input)
                .appearance(false)
                .bordered(false)
                .focus_bordered(false)
                .w(px(64.0))
                .flex_shrink_0()
                .into_any_element()
        } else {
            div()
                .id("slider-value")
                .w(px(64.0))
                .flex_shrink_0()
                .text_right()
                .child(value)
                .on_click(move |_, window, cx| {
                    view_for_edit.update(cx, |slider, cx| slider.begin_edit(window, cx));
                })
                .into_any_element()
        };
        div()
            .h(px(theme::ROW_H))
            .flex()
            .items_center()
            .gap_2()
            .capture_any_mouse_down(move |event: &MouseDownEvent, window, cx| {
                if event.click_count >= 2 {
                    view_for_reset.update(cx, |slider, cx| slider.reset(window, cx));
                    cx.stop_propagation();
                }
            })
            .on_key_down(move |event, window, cx| {
                if event.keystroke.key == "escape" {
                    view_for_keys.update(cx, |slider, cx| slider.cancel_input(window, cx));
                    cx.stop_propagation();
                }
            })
            .child(
                div()
                    .w(px(76.0))
                    .text_color(theme::rgb(theme::TEXT_SECONDARY))
                    .text_sm()
                    .child(self.field.label()),
            )
            .child(
                Slider::new(&self.slider)
                    .h(px(theme::ROW_H))
                    .flex_1()
                    .bg(slider_color)
                    .text_color(theme::rgb(theme::TEXT_PRIMARY)),
            )
            .child(value_element)
    }
}
