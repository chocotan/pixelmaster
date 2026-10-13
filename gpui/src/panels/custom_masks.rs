//! Construct with the same Entity<CustomMaskSession> as MaskCanvas. The host
//! mounts its existing 12 ResetSliders at session.state.selected_record(), using
//! ParamField::Local {record,index}; observe SelectionChanged to rebind them.
use crate::{masks::*, theme};
use gpui_kit::{
    component::{
        button::{Button, ButtonVariants},
        input::{Input, InputEvent, InputState},
        Disableable, Sizable,
    },
    div, px, AppContext, Context, Entity, Focusable, InteractiveElement, IntoElement, ParentElement, Render,
    StatefulInteractiveElement, Styled, Window,
};

const FIELDS: [MaskField; 12] = [
    MaskField::Amount,
    MaskField::Radius,
    MaskField::RadiusX,
    MaskField::RadiusY,
    MaskField::Feather,
    MaskField::Density,
    MaskField::Lower,
    MaskField::Upper,
    MaskField::Tolerance,
    MaskField::Red,
    MaskField::Green,
    MaskField::Blue,
];

#[derive(Clone, Debug)]
pub enum CustomMasksEvent {
    SwitchToLocalTone(usize, usize),
}

impl gpui_kit::EventEmitter<CustomMasksEvent> for CustomMasksPanel {}

pub struct CustomMasksPanel {
    session: Entity<CustomMaskSession>,
    inputs: Vec<Entity<InputState>>,
    focused: [bool; 13],
    dirty: [bool; 13],
    input_target: (Option<usize>, Option<usize>),
    subscriptions: Vec<gpui_kit::Subscription>,
}
impl CustomMasksPanel {
    pub fn new(session: Entity<CustomMaskSession>, cx: &mut Context<Self>) -> Self {
        let observer = cx.observe(&session, |_, _, cx| cx.notify());
        Self {
            session,
            inputs: vec![],
            focused: [false; 13],
            dirty: [false; 13],
            input_target: (None, None),
            subscriptions: vec![observer],
        }
    }
    pub fn selected_record(&self, cx: &gpui_kit::App) -> Option<u8> {
        self.session.read(cx).state.selected_record()
    }
    fn ensure_inputs(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if !self.inputs.is_empty() {
            return;
        }
        for index in 0..13 {
            let input = cx.new(|cx| InputState::new(window, cx));
            self.subscriptions.push(cx.subscribe_in(
                &input,
                window,
                move |panel, input, event: &InputEvent, window, cx| {
                    if std::env::var_os("PM_UI_TRACE").is_some() {
                        let label=match event {InputEvent::Focus=>"focus",InputEvent::Blur=>"blur",InputEvent::Change=>"change",InputEvent::PressEnter {..}=>"enter",_=>"other"};
                        eprintln!("[pixelmaster] mask input index={index} event={label} value={}",input.read(cx).value());
                    }
                    match event {
                        InputEvent::Focus => panel.focused[index] = true,
                        InputEvent::Blur => panel.focused[index] = false,
                        InputEvent::Change => panel.dirty[index] = true,
                        _ => {}
                    }
                    if matches!(
                        event,
                        InputEvent::PressEnter {
                            secondary: false,
                            ..
                        } | InputEvent::Blur
                    ) && panel.dirty[index]
                    {
                        panel.dirty[index] = false;
                        let text = input.read(cx).value().to_string();
                        panel.session.update(cx, |s, cx| {
                            if index == 0 {
                                s.edit(cx, |state| {
                                    let slot = state.selected_slot.ok_or("请先选择蒙版")?;
                                    state.names[slot] = text.trim().to_string();
                                    Ok(MaskAction::Edit)
                                });
                            } else {
                                match text.trim().parse::<f32>() {
                                    Ok(v) => s.set_field(FIELDS[index - 1], v, cx),
                                    Err(_) => {
                                        s.error = Some("请输入有效数字".into());
                                        cx.notify();
                                    }
                                }
                            }
                        });
                        if matches!(event,InputEvent::PressEnter {..}) {
                            panel.focused[index]=false;
                            window.blur(cx);
                        }
                        cx.notify();
                    }
                },
            ));
            self.inputs.push(input);
        }
    }
}
fn operation_label(op: CustomMaskOperation) -> &'static str {
    match op {
        CustomMaskOperation::Add => "添加区域",
        CustomMaskOperation::Subtract => "减少区域",
        CustomMaskOperation::Intersect => "相交",
    }
}
fn geometry_label(g: &CustomMaskGeometry) -> &'static str {
    match g {
        CustomMaskGeometry::Brush { .. } => "画笔",
        CustomMaskGeometry::Linear { .. } => "线性",
        CustomMaskGeometry::Radial { .. } => "径向",
        CustomMaskGeometry::LuminanceRange { .. } => "亮度范围",
        CustomMaskGeometry::ColorRange { .. } => "颜色范围",
        CustomMaskGeometry::Semantic { .. } => "AI 区域",
        CustomMaskGeometry::InvertPrevious => "反转基础范围",
    }
}
impl Render for CustomMasksPanel {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        self.ensure_inputs(window, cx);
        let session = self.session.read(cx);
        let selected = session.state.selected_slot;
        let name = selected
            .map(|i| session.state.names[i].clone())
            .unwrap_or_default();
        let values: F32Values = FIELDS.map(|f| f.value(session));
        let active = session.state.active;
        let names = session.state.names.clone();
        let visible = selected.is_some_and(|i| session.state.document.slots[i].visible);
        let invert = selected.is_some_and(|i| session.state.document.slots[i].invert);
        let overlay = session.state.overlay;
        let tool = session.tool;
        let op = session
            .state
            .component()
            .map(|c| c.operation)
            .unwrap_or(session.operation);
        let selected_component = session.state.selected_component;
        let components = selected
            .map(|i| session.state.document.slots[i].components.clone())
            .unwrap_or_default();
        let error = session.error.clone();
        let picking = session.picking;
        let can_pick = matches!(
            session.state.component().map(|c| &c.geometry),
            Some(CustomMaskGeometry::ColorRange { .. })
        );
        let target = (selected, selected_component);
        let changed_target = target != self.input_target;
        self.input_target = target;
        for i in 0..13 {
            if (self.focused[i] || self.dirty[i] || self.inputs[i].read(cx).focus_handle(cx).is_focused(window)) && !changed_target {
                continue;
            }
            let value = if i == 0 {
                name.clone()
            } else {
                values[i - 1].map(|v| format!("{v:.5}")).unwrap_or_default()
            };
            if self.inputs[i].read(cx).value().as_ref() != value {
                self.inputs[i].update(cx, |input, cx| input.set_value(value, window, cx));
                self.dirty[i] = false;
            }
        }
        let create = self.session.clone();
        let duplicate = self.session.clone();
        let duplicate_inverted=self.session.clone();
        let delete = self.session.clone();
        let visibility = self.session.clone();
        let inversion = self.session.clone();
        let overlay_session = self.session.clone();
        let picking_session = self.session.clone();
        let remove = self.session.clone();
        let slots = (0..8).filter(|i| active[*i]).map(|i| {
            let session = self.session.clone();
            Button::new(("custom-slot", i))
                .ghost()
                .small()
                .w_full()
                .label(names[i].clone())
                .bg(theme::rgb(if selected == Some(i) {
                    theme::ACCENT
                } else {
                    theme::PANEL_BG
                }))
                .text_color(theme::rgb(if selected==Some(i) {theme::ON_ACCENT} else {theme::TEXT_PRIMARY}))
                .border_1().border_color(theme::rgb(if selected==Some(i) {theme::ACCENT} else {theme::HAIRLINE}))
                .on_click(move |_, _, cx| session.update(cx, |s, cx| s.select(i, None, cx)))
        });
        let tools = MaskTool::ALL.into_iter().enumerate().map(|(i, t)| {
            let session = self.session.clone();
            Button::new(("custom-tool", i))
                .ghost()
                .small()
                .label(t.label())
                .disabled(selected.is_none())
                .bg(theme::rgb(if tool == t {
                    theme::ACCENT
                } else {
                    theme::PANEL_BG
                }))
                .text_color(theme::rgb(if tool==t {theme::ON_ACCENT} else {theme::TEXT_PRIMARY}))
                .border_1().border_color(theme::rgb(if tool==t {theme::ACCENT} else {theme::HAIRLINE}))
                .on_click(move |_, _, cx| {
                    session.update(cx, |s, cx| {
                        if s.state.selected_slot.is_none() {
                            s.edit(cx,MaskUiState::create);
                            return;
                        }
                        s.tool = t;
                        s.state.selected_component = None;
                        s.draft = None;
                        s.picking = false;
                        if matches!(t, MaskTool::Luminance | MaskTool::Color) {
                            let component = CustomMaskComponent {
                                operation: s.operation,
                                geometry: t.geometry([0.5; 2], s.radius, s.feather, s.density),
                            };
                            s.edit(cx, |state| {
                                state.add(component)?;
                                Ok(MaskAction::Edit)
                            });
                        } else {
                            s.selection_changed(cx);
                        }
                    })
                })
        });
        let operations = [
            CustomMaskOperation::Add,
            CustomMaskOperation::Subtract,
            CustomMaskOperation::Intersect,
        ]
        .into_iter()
        .enumerate()
        .map(|(i, operation)| {
            let session = self.session.clone();
            Button::new(("custom-operation", i))
                .ghost()
                .small()
                .label(operation_label(operation))
                .disabled(selected.is_none())
                .bg(theme::rgb(if operation == op {
                    theme::ACCENT
                } else {
                    theme::PANEL_BG
                }))
                .text_color(theme::rgb(if operation==op {theme::ON_ACCENT} else {theme::TEXT_PRIMARY}))
                .border_1().border_color(theme::rgb(if operation==op {theme::ACCENT} else {theme::HAIRLINE}))
                .on_click(move |_, _, cx| {
                    session.update(cx, |s, cx| {
                        s.operation = operation;
                        // Add/subtract starts a new region; it must never
                        // rewrite the operation of the selected base region.
                        s.state.selected_component=None;
                        s.draft=None;s.picking=false;
                        s.tool=MaskTool::Brush;
                        s.selection_changed(cx);
                    })
                })
        });
        let rows = FIELDS
            .into_iter()
            .enumerate()
            .filter(|(i, _)| values[*i].is_some() && selected.is_some())
            .map(|(i, field)| {
                let reset = self.session.clone();
                let default = match field {
                    MaskField::Amount | MaskField::Density | MaskField::Upper => 1.0,
                    MaskField::Radius | MaskField::RadiusX | MaskField::RadiusY => 0.03,
                    MaskField::Feather => {
                        if matches!(
                            components
                                .get(selected_component.unwrap_or(usize::MAX))
                                .map(|c| &c.geometry),
                            Some(
                                CustomMaskGeometry::LuminanceRange { .. }
                                    | CustomMaskGeometry::ColorRange { .. }
                            )
                        ) {
                            0.1
                        } else {
                            0.5
                        }
                    }
                    MaskField::Tolerance => 0.1,
                    MaskField::Red | MaskField::Green | MaskField::Blue => 0.18,
                    _ => 0.0,
                };
                div()
                    .flex()
                    .items_center()
                    .gap_2()
                    .child(div().flex_1().text_sm().child(field.label()))
                    .child(
                        div()
                            .w(px(96.0))
                            .child(Input::new(&self.inputs[i + 1]).small()),
                    )
                    .child(
                        Button::new(("custom-reset", i))
                            .ghost()
                            .small()
                            .label("重置")
                            .on_click(move |_, _, cx| {
                                reset.update(cx, |s, cx| s.set_field(field, default, cx))
                            }),
                    )
            });
        let component_rows = components.iter().enumerate().map(|(i, c)| {
            let session = self.session.clone();
            let slot = selected.unwrap();
            Button::new(("custom-component", i))
                .ghost()
                .small()
                .w_full()
                .label(format!(
                    "{} · {} · {}",
                    i + 1,
                    operation_label(c.operation),
                    geometry_label(&c.geometry)
                ))
                .bg(theme::rgb(if selected_component == Some(i) {
                    theme::ACCENT
                } else {
                    theme::PANEL_BG
                }))
                .text_color(theme::rgb(if selected_component==Some(i) {theme::ON_ACCENT} else {theme::TEXT_PRIMARY}))
                .border_1().border_color(theme::rgb(if selected_component==Some(i) {theme::ACCENT} else {theme::HAIRLINE}))
                .on_click(move |_, _, cx| session.update(cx, |s, cx| s.select(slot, Some(i), cx)))
        });
        let view_ai = cx.entity();
        let active_count = active.iter().filter(|v| **v).count();
        div().id("custom-masks-controls").w_full().flex_shrink_0().flex().flex_col().gap_2p5().p_3()
            .text_color(theme::rgb(theme::TEXT_PRIMARY))
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap_2()
                            .child(
                                div()
                                    .text_color(theme::rgb(theme::TEXT_PRIMARY))
                                    .text_sm()
                                    .font_weight(gpui_kit::FontWeight::SEMIBOLD)
                                    .child("蒙版"),
                            )
                            .child(
                                div()
                                    .px_1p5()
                                    .py_0p5()
                                    .rounded(px(3.0))
                                    .bg(theme::rgb(theme::MANUAL_BADGE_BG))
                                    .border_1()
                                    .border_color(theme::rgb(theme::MANUAL_BADGE_BORDER))
                                    .text_xs()
                                    .text_color(theme::rgb(theme::MANUAL_BADGE_FG))
                                    .child(format!("{active_count}/8 几何选区")),
                            ),
                    )
                    .child(
                        Button::new("switch-to-ai-masks")
                            .ghost()
                            .small()
                            .h(px(22.0))
                            .px_2()
                            .rounded(px(3.0))
                            .bg(theme::rgb(theme::AI_BADGE_BG))
                            .border_1()
                            .border_color(theme::rgb(theme::AI_BADGE_BORDER))
                            .text_xs()
                            .text_color(theme::rgb(theme::AI_BADGE_FG))
                            .label("选择人物区域")
                            .on_click(move |_, _, cx| {
                                view_ai.update(cx, |_, cx| {
                                    cx.emit(CustomMasksEvent::SwitchToLocalTone(0, 0));
                                });
                            }),
                    ),
            )
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap_1()
                    .child(
                        div()
                            .text_xs()
                            .text_color(theme::rgb(theme::TEXT_SECONDARY))
                            .child("AI 快捷选区："),
                    )
                    .child({
                        let view_person = cx.entity();
                        Button::new("quick-ai-person")
                            .ghost()
                            .small()
                            .h(px(22.0))
                            .px_1p5()
                            .rounded(px(3.0))
                            .bg(theme::rgb(theme::CARD_SURFACE))
                            .border_1()
                            .border_color(theme::rgb(theme::CARD_BORDER))
                            .text_xs()
                            .text_color(theme::rgb(theme::AI_BADGE_FG))
                            .label("👤 所有人")
                            .on_click(move |_, _, cx| {
                                view_person.update(cx, |_, cx| {
                                    cx.emit(CustomMasksEvent::SwitchToLocalTone(0, 0));
                                });
                            })
                    })
                    .child({
                        let view_bg = cx.entity();
                        Button::new("quick-ai-bg")
                            .ghost()
                            .small()
                            .h(px(22.0))
                            .px_1p5()
                            .rounded(px(3.0))
                            .bg(theme::rgb(theme::CARD_SURFACE))
                            .border_1()
                            .border_color(theme::rgb(theme::CARD_BORDER))
                            .text_xs()
                            .text_color(theme::rgb(theme::AI_BADGE_FG))
                            .label("🌄 背景")
                            .on_click(move |_, _, cx| {
                                view_bg.update(cx, |_, cx| {
                                    cx.emit(CustomMasksEvent::SwitchToLocalTone(1, 0));
                                });
                            })
                    })
                    .child({
                        let view_face = cx.entity();
                        Button::new("quick-ai-face")
                            .ghost()
                            .small()
                            .h(px(22.0))
                            .px_1p5()
                            .rounded(px(3.0))
                            .bg(theme::rgb(theme::CARD_SURFACE))
                            .border_1()
                            .border_color(theme::rgb(theme::CARD_BORDER))
                            .text_xs()
                            .text_color(theme::rgb(theme::AI_BADGE_FG))
                            .label("🎭 面部皮肤")
                            .on_click(move |_, _, cx| {
                                view_face.update(cx, |_, cx| {
                                    cx.emit(CustomMasksEvent::SwitchToLocalTone(0, 3));
                                });
                            })
                    })
            )
            .child(div().flex().flex_wrap().gap_1()
                .child(Button::new("custom-create").ghost().small().label("新建蒙版").on_click(move |_,_,cx|create.update(cx,|s,cx|s.edit(cx,MaskUiState::create))))
                .child(Button::new("custom-duplicate").ghost().small().label("复制").disabled(selected.is_none()).on_click(move |_,_,cx|duplicate.update(cx,|s,cx|s.edit(cx,MaskUiState::duplicate))))
                .child(Button::new("custom-duplicate-inverted").ghost().small().label("复制并反转").disabled(selected.is_none()).on_click(move |_,_,cx|duplicate_inverted.update(cx,|s,cx|s.edit(cx,MaskUiState::duplicate_inverted))))
                .child(Button::new("custom-delete").ghost().small().label("删除蒙版").disabled(selected.is_none()).on_click(move |_,_,cx|delete.update(cx,|s,cx|s.edit(cx,MaskUiState::delete)))))
            .children(slots)
            .child(div().text_sm().child(if selected.is_some() {"名称（回车确认）"} else {"新建蒙版后绘制或添加范围组件"}))
            .child(Input::new(&self.inputs[0]).small().disabled(selected.is_none()))
            .child(div().flex().flex_wrap().gap_1()
                .child(Button::new("custom-visible").ghost().small().disabled(selected.is_none()).label(if visible {"隐藏蒙版"} else {"显示蒙版"}).on_click(move |_,_,cx|visibility.update(cx,|s,cx|s.edit(cx,|state|{let i=state.selected_slot.ok_or("请先选择蒙版")?;state.document.slots[i].visible=!state.document.slots[i].visible;Ok(MaskAction::Edit)}))))
                .child(Button::new("custom-invert").ghost().small().disabled(selected.is_none()).label(if invert {"取消反转"} else {"反转"}).on_click(move |_,_,cx|inversion.update(cx,|s,cx|s.edit(cx,|state|{let i=state.selected_slot.ok_or("请先选择蒙版")?;state.document.slots[i].invert=!state.document.slots[i].invert;Ok(MaskAction::Edit)}))))
                .child(Button::new("custom-overlay").ghost().small().disabled(selected.is_none()).label(if overlay {"隐藏蒙版范围"} else {"显示蒙版范围"}).on_click(move |_,_,cx|overlay_session.update(cx,|s,cx|s.edit(cx,|state|{state.overlay=!state.overlay;Ok(MaskAction::Edit)})))))
            .child(div().flex().flex_wrap().gap_1().children(tools))
            .child(div().flex().flex_wrap().gap_1().children(operations))
            .children(rows)
            .child(Button::new("custom-pick").ghost().small().disabled(!can_pick).label(if picking {"点击照片采样线性 RGB…"} else {"从原始照片拾取颜色"}).on_click(move |_,_,cx|picking_session.update(cx,|s,cx|{s.picking=true;s.draft=None;cx.notify();})))
            .child(div().text_xs().text_color(theme::rgb(theme::TEXT_SECONDARY)).child("选择添加或减少区域，再在照片上绘制。拖动选中区域的控制点可调整范围。"))
            .children(error.into_iter().map(|e|div().text_sm().child(e)))
            .child(div().text_sm().child(format!("组件 · {}（全图上限 256）",components.len())))
            .children(component_rows)
            .child(Button::new("custom-remove-component").ghost().small().disabled(selected_component.is_none()).label("删除选中组件").on_click(move |_,_,cx|remove.update(cx,|s,cx|s.edit(cx,|state|{let slot=state.selected_slot.ok_or("请先选择蒙版")?;let i=state.selected_component.ok_or("请先选择组件")?;state.document.slots[slot].components.remove(i);state.selected_component=None;Ok(MaskAction::Edit)}))))
    }
}
type F32Values = [Option<f32>; 12];
