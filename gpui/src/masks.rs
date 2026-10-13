//! UI metadata only. Persist `MaskUiState` at photo.localMasks["customDocument"].
//! Subscribe to MaskChange: apply action to records 102..109, install state,
//! enqueue document/diagnostic_slot, then commit ONE history entry. Requests do
//! not create history. Pick results must match slot/component before application.
use gpui_kit::{Context, EventEmitter};
pub use pm_render_contract::{
    CustomMaskColorSpace, CustomMaskComponent, CustomMaskDocument, CustomMaskGeometry,
    CustomMaskOperation, CustomMaskSlot, MAX_CUSTOM_MASK_COMPONENTS, MAX_CUSTOM_MASK_POINTS,
};
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct MaskUiState {
    pub version: u32,
    pub document: CustomMaskDocument,
    pub names: [String; 8],
    pub active: [bool; 8],
    pub selected_slot: Option<usize>,
    pub selected_component: Option<usize>,
    pub overlay: bool,
}
impl Default for MaskUiState {
    fn default() -> Self {
        Self {
            version: 1,
            document: Default::default(),
            names: std::array::from_fn(|i| format!("蒙版 {}", i + 1)),
            active: [false; 8],
            selected_slot: None,
            selected_component: None,
            overlay: false,
        }
    }
}
impl MaskUiState {
    pub fn validate(&self) -> Result<(), String> {
        if self.version != 1
            || self
                .names
                .iter()
                .any(|s| s.trim().is_empty() || s.chars().count() > 80)
        {
            return Err("蒙版名称须为 1–80 个字符，文件版本须为 1".into());
        }
        self.document.validate().map_err(|e| e.to_string())?;
        if self
            .document
            .slots
            .iter()
            .enumerate()
            .any(|(i, s)| !self.active[i] && !s.components.is_empty())
        {
            return Err("未启用的蒙版包含组件".into());
        }
        if let Some(i) = self.selected_slot {
            if i >= 8 || !self.active[i] {
                return Err("选中的蒙版不存在".into());
            }
            if self
                .selected_component
                .is_some_and(|c| c >= self.document.slots[i].components.len())
            {
                return Err("选中的组件不存在".into());
            }
        } else if self.selected_component.is_some() {
            return Err("组件未关联蒙版".into());
        }
        Ok(())
    }
    /// Missing active flags in older UI snapshots are inferred from geometry.
    pub fn from_local_masks(value: &serde_json::Value) -> Result<Self, String> {
        let Some(value) = value.get("customDocument") else {
            return Ok(Self::default());
        };
        let mut state: Self = serde_json::from_value(value.clone()).map_err(|e| e.to_string())?;
        if value.get("active").is_none() {
            state.active = std::array::from_fn(|i| !state.document.slots[i].components.is_empty());
        }
        state.validate()?;
        Ok(state)
    }
    pub fn selected_record(&self) -> Option<u8> {
        self.selected_slot.map(|i| 102 + i as u8)
    }
    pub fn diagnostic_slot(&self) -> Option<u8> {
        if self.overlay {
            self.selected_slot.map(|i| i as u8)
        } else {
            None
        }
    }
    pub fn component(&self) -> Option<&CustomMaskComponent> {
        self.document
            .slots
            .get(self.selected_slot?)?
            .components
            .get(self.selected_component?)
    }
    fn component_mut(&mut self) -> Option<&mut CustomMaskComponent> {
        self.document
            .slots
            .get_mut(self.selected_slot?)?
            .components
            .get_mut(self.selected_component?)
    }
    pub fn create(&mut self) -> Result<MaskAction, String> {
        let i = self
            .active
            .iter()
            .position(|v| !v)
            .ok_or("最多 8 个蒙版；请删除一个后再新建")?;
        self.active[i] = true;
        self.document.slots[i] = Default::default();
        self.names[i] = format!("蒙版 {}", i + 1);
        self.selected_slot = Some(i);
        self.selected_component = None;
        Ok(MaskAction::ClearSlot { slot: i as u8 })
    }
    pub fn delete(&mut self) -> Result<MaskAction, String> {
        let i = self.selected_slot.ok_or("请先选择蒙版")?;
        self.active[i] = false;
        self.document.slots[i] = Default::default();
        self.selected_slot = self.active.iter().position(|v| *v);
        self.selected_component = None;
        Ok(MaskAction::ClearSlot { slot: i as u8 })
    }
    pub fn duplicate(&mut self) -> Result<MaskAction, String> {
        let from = self.selected_slot.ok_or("请先选择蒙版")?;
        let to = self
            .active
            .iter()
            .position(|v| !v)
            .ok_or("最多 8 个蒙版；请删除一个后再复制")?;
        self.document.slots[to] = self.document.slots[from].clone();
        self.active[to] = true;
        self.names[to] = format!(
            "{} 副本",
            self.names[from].chars().take(76).collect::<String>()
        );
        self.selected_slot = Some(to);
        self.selected_component = None;
        self.validate()?;
        Ok(MaskAction::CopyFromTo {
            from: from as u8,
            to: to as u8,
        })
    }
    pub fn duplicate_inverted(&mut self)->Result<MaskAction,String> {
        let action=self.duplicate()?;
        let to=self.selected_slot.ok_or("复制后的蒙版不存在")?;
        self.document.slots[to].invert=!self.document.slots[to].invert;
        self.names[to]=format!("{} · 反转",self.names[to].chars().take(74).collect::<String>());
        self.validate()?;Ok(action)
    }
    pub fn add(&mut self, component: CustomMaskComponent) -> Result<(), String> {
        let i = self.selected_slot.ok_or("请先新建或选择蒙版")?;
        if self.document.slots[i].invert {
            self.document.slots[i].components.push(CustomMaskComponent {
                operation:CustomMaskOperation::Add,geometry:CustomMaskGeometry::InvertPrevious,
            });
            self.document.slots[i].invert=false;
        }
        self.document.slots[i].components.push(component);
        self.selected_component = Some(self.document.slots[i].components.len() - 1);
        self.validate()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MaskTool {
    Brush,
    Linear,
    Radial,
    Luminance,
    Color,
}
impl MaskTool {
    pub const ALL: [Self; 5] = [
        Self::Brush,
        Self::Linear,
        Self::Radial,
        Self::Luminance,
        Self::Color,
    ];
    pub fn label(self) -> &'static str {
        match self {
            Self::Brush => "画笔",
            Self::Linear => "线性",
            Self::Radial => "径向",
            Self::Luminance => "亮度范围",
            Self::Color => "颜色范围",
        }
    }
    pub fn geometry(
        self,
        p: [f32; 2],
        radius: f32,
        feather: f32,
        density: f32,
    ) -> CustomMaskGeometry {
        match self {
            Self::Brush => CustomMaskGeometry::Brush {
                points: vec![p],
                radius,
                feather,
                density,
            },
            Self::Linear => CustomMaskGeometry::Linear {
                start: p,
                end: p,
                feather,
                density,
            },
            Self::Radial => CustomMaskGeometry::Radial {
                center: p,
                radii: [radius; 2],
                feather,
                density,
            },
            Self::Luminance => CustomMaskGeometry::LuminanceRange {
                lower: 0.0,
                upper: 1.0,
                feather: 0.1,
                density,
            },
            Self::Color => CustomMaskGeometry::ColorRange {
                color_space: CustomMaskColorSpace::LinearSrgb,
                rgb: [0.18; 3],
                tolerance: 0.1,
                feather: 0.1,
                density,
            },
        }
    }
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum MaskAction {
    TransferRecord {from:u8,to:u8,remove_source:bool},
    Edit,
    ClearSlot { slot: u8 },
    CopyFromTo { from: u8, to: u8 },
}
#[derive(Clone, Debug)]
pub struct MaskChange {
    pub state: MaskUiState,
    pub action: MaskAction,
}
#[derive(Clone, Debug)]
pub enum MaskRequest {
    /// Source-normalized pixel-center position. Host samples immutable linear
    /// source RGB, never the graded preview. Pass this token back to apply_pick.
    PickColor {
        source_point: [f32; 2],
        slot: usize,
        component: usize,
        token: u64,
    },
    OverlayChanged {
        diagnostic_slot: Option<u8>,
    },
    SelectionChanged {
        slot: Option<usize>,
        component: Option<usize>,
        record: Option<u8>,
    },
}
#[derive(Clone, Copy, Debug)]
pub enum MaskField {
    Amount,
    Radius,
    RadiusX,
    RadiusY,
    Feather,
    Density,
    Lower,
    Upper,
    Tolerance,
    Red,
    Green,
    Blue,
}
impl MaskField {
    pub fn label(self) -> &'static str {
        match self {
            Self::Amount => "蒙版强度",
            Self::Radius => "半径（短边比例）",
            Self::RadiusX => "水平半径（宽度比例）",
            Self::RadiusY => "垂直半径（高度比例）",
            Self::Feather => "羽化",
            Self::Density => "密度",
            Self::Lower => "亮度下限",
            Self::Upper => "亮度上限",
            Self::Tolerance => "颜色容差",
            Self::Red => "线性 R",
            Self::Green => "线性 G",
            Self::Blue => "线性 B",
        }
    }
    pub fn value(self, s: &CustomMaskSession) -> Option<f32> {
        if matches!(self, Self::Amount) {
            return s
                .state
                .selected_slot
                .map(|i| s.state.document.slots[i].amount);
        }
        if s.state.component().is_none() {
            return match self {
                Self::Radius => Some(s.radius),
                Self::Feather => Some(s.feather),
                Self::Density => Some(s.density),
                _ => None,
            };
        }
        match (&s.state.component()?.geometry, self) {
            (CustomMaskGeometry::Brush { radius, .. }, Self::Radius) => Some(*radius),
            (CustomMaskGeometry::Radial { radii, .. }, Self::RadiusX) => Some(radii[0]),
            (CustomMaskGeometry::Radial { radii, .. }, Self::RadiusY) => Some(radii[1]),
            (
                CustomMaskGeometry::Brush { feather, .. }
                | CustomMaskGeometry::Linear { feather, .. }
                | CustomMaskGeometry::Radial { feather, .. }
                | CustomMaskGeometry::LuminanceRange { feather, .. }
                | CustomMaskGeometry::ColorRange { feather, .. },
                Self::Feather,
            ) => Some(*feather),
            (
                CustomMaskGeometry::Brush { density, .. }
                | CustomMaskGeometry::Linear { density, .. }
                | CustomMaskGeometry::Radial { density, .. }
                | CustomMaskGeometry::LuminanceRange { density, .. }
                | CustomMaskGeometry::ColorRange { density, .. },
                Self::Density,
            ) => Some(*density),
            (CustomMaskGeometry::LuminanceRange { lower, .. }, Self::Lower) => Some(*lower),
            (CustomMaskGeometry::LuminanceRange { upper, .. }, Self::Upper) => Some(*upper),
            (CustomMaskGeometry::ColorRange { tolerance, .. }, Self::Tolerance) => Some(*tolerance),
            (CustomMaskGeometry::ColorRange { rgb, .. }, Self::Red) => Some(rgb[0]),
            (CustomMaskGeometry::ColorRange { rgb, .. }, Self::Green) => Some(rgb[1]),
            (CustomMaskGeometry::ColorRange { rgb, .. }, Self::Blue) => Some(rgb[2]),
            _ => None,
        }
    }
    pub fn set(self, state: &mut MaskUiState, value: f32) -> Result<(), String> {
        if !value.is_finite() {
            return Err("请输入有限数字".into());
        }
        if matches!(self, Self::Amount) {
            let i = state.selected_slot.ok_or("请先选择蒙版")?;
            state.document.slots[i].amount = value;
            return Ok(());
        }
        let g = &mut state.component_mut().ok_or("请先选择组件")?.geometry;
        match (g, self) {
            (CustomMaskGeometry::Brush { radius, .. }, Self::Radius) => *radius = value,
            (CustomMaskGeometry::Radial { radii, .. }, Self::RadiusX) => radii[0] = value,
            (CustomMaskGeometry::Radial { radii, .. }, Self::RadiusY) => radii[1] = value,
            (
                CustomMaskGeometry::Brush { feather, .. }
                | CustomMaskGeometry::Linear { feather, .. }
                | CustomMaskGeometry::Radial { feather, .. }
                | CustomMaskGeometry::LuminanceRange { feather, .. }
                | CustomMaskGeometry::ColorRange { feather, .. },
                Self::Feather,
            ) => *feather = value,
            (
                CustomMaskGeometry::Brush { density, .. }
                | CustomMaskGeometry::Linear { density, .. }
                | CustomMaskGeometry::Radial { density, .. }
                | CustomMaskGeometry::LuminanceRange { density, .. }
                | CustomMaskGeometry::ColorRange { density, .. },
                Self::Density,
            ) => *density = value,
            (CustomMaskGeometry::LuminanceRange { lower, .. }, Self::Lower) => *lower = value,
            (CustomMaskGeometry::LuminanceRange { upper, .. }, Self::Upper) => *upper = value,
            (CustomMaskGeometry::ColorRange { tolerance, .. }, Self::Tolerance) => {
                *tolerance = value
            }
            (CustomMaskGeometry::ColorRange { rgb, .. }, Self::Red) => rgb[0] = value,
            (CustomMaskGeometry::ColorRange { rgb, .. }, Self::Green) => rgb[1] = value,
            (CustomMaskGeometry::ColorRange { rgb, .. }, Self::Blue) => rgb[2] = value,
            _ => return Err("该组件不支持此参数".into()),
        }
        Ok(())
    }
}
pub struct CustomMaskSession {
    pub state: MaskUiState,
    pub tool: MaskTool,
    pub operation: CustomMaskOperation,
    pub radius: f32,
    pub feather: f32,
    pub density: f32,
    pub error: Option<String>,
    pub busy:bool,
    pub picking: bool,
    pub draft: Option<CustomMaskComponent>,
    pick_token: u64,
}
impl EventEmitter<MaskChange> for CustomMaskSession {}
impl EventEmitter<MaskRequest> for CustomMaskSession {}
impl CustomMaskSession {
    pub fn new(state: MaskUiState) -> Self {
        let error = state.validate().err();
        Self {
            state: if error.is_some() {
                Default::default()
            } else {
                state
            },
            tool: MaskTool::Brush,
            operation: CustomMaskOperation::Add,
            radius: 0.03,
            feather: 0.5,
            density: 1.0,
            error,
            busy:false,
            picking: false,
            draft: None,
            pick_token: 0,
        }
    }
    pub fn replace_state(&mut self, state: MaskUiState, cx: &mut Context<Self>) {
        match state.validate() {
            Ok(()) => {
                self.state = state;
                self.draft = None;
                self.picking = false;
                self.pick_token += 1;
                self.error = None;
            }
            Err(e) => self.error = Some(e),
        }
        self.selection_changed(cx);
    }
    pub fn selection_changed(&self, cx: &mut Context<Self>) {
        cx.emit(MaskRequest::SelectionChanged {
            slot: self.state.selected_slot,
            component: self.state.selected_component,
            record: self.state.selected_record(),
        });
        cx.emit(MaskRequest::OverlayChanged {
            diagnostic_slot: self.state.diagnostic_slot(),
        });
        cx.notify();
    }
    /// Clone/validate before installation: failed edits never partially alter state.
    pub fn edit(
        &mut self,
        cx: &mut Context<Self>,
        change: impl FnOnce(&mut MaskUiState) -> Result<MaskAction, String>,
    ) {
        if self.busy {
            self.error=Some("正在应用蒙版，请稍后继续编辑。".into());cx.notify();return;
        }
        let mut next = self.state.clone();
        match change(&mut next).and_then(|a| next.validate().map(|_| a)) {
            Ok(action) => {
                self.state = next;
                self.error = None;
                self.pick_token += 1;
                self.draft = None;
                self.picking = false;
                cx.emit(MaskChange {
                    state: self.state.clone(),
                    action,
                });
                self.selection_changed(cx);
            }
            Err(e) => {
                self.error = Some(e);
                cx.notify();
            }
        }
    }
    pub fn select(&mut self, slot: usize, component: Option<usize>, cx: &mut Context<Self>) {
        if slot < 8
            && self.state.active[slot]
            && component.is_none_or(|i| i < self.state.document.slots[slot].components.len())
        {
            self.state.selected_slot = Some(slot);
            self.state.selected_component = component;
            self.draft = None;
            self.picking = false;
            self.pick_token += 1;
            self.selection_changed(cx);
        }
    }
    pub fn set_field(&mut self, field: MaskField, value: f32, cx: &mut Context<Self>) {
        if !matches!(field, MaskField::Amount) && self.state.component().is_none() {
            let valid = value.is_finite()
                && match field {
                    MaskField::Radius => (1.0 / 16384.0..=1.0).contains(&value),
                    MaskField::Feather | MaskField::Density => (0.0..=1.0).contains(&value),
                    _ => false,
                };
            if valid {
                match field {
                    MaskField::Radius => self.radius = value,
                    MaskField::Feather => self.feather = value,
                    MaskField::Density => self.density = value,
                    _ => {}
                };
                self.error = None;
            } else {
                self.error = Some("画笔参数超出范围".into());
            }
            cx.notify();
            return;
        }
        self.edit(cx, |s| {
            field.set(s, value)?;
            Ok(MaskAction::Edit)
        });
    }
    pub fn pick(&mut self, source_point: [f32; 2], cx: &mut Context<Self>) {
        if !source_point
            .iter()
            .all(|v| v.is_finite() && (0.0..=1.0).contains(v))
        {
            return;
        }
        if matches!(
            self.state.component().map(|c| &c.geometry),
            Some(CustomMaskGeometry::ColorRange { .. })
        ) {
            self.pick_token += 1;
            self.picking = false;
            cx.emit(MaskRequest::PickColor {
                source_point,
                slot: self.state.selected_slot.unwrap(),
                component: self.state.selected_component.unwrap(),
                token: self.pick_token,
            });
            cx.notify();
        }
    }
    pub fn apply_pick(
        &mut self,
        slot: usize,
        component: usize,
        token: u64,
        result: Result<[f32; 3], String>,
        cx: &mut Context<Self>,
    ) {
        if token != self.pick_token
            || self.state.selected_slot != Some(slot)
            || self.state.selected_component != Some(component)
        {
            return;
        }
        match result {
            Ok(rgb) => self.edit(cx, |s| {
                if let Some(CustomMaskComponent {
                    geometry: CustomMaskGeometry::ColorRange { rgb: color, .. },
                    ..
                }) = s.component_mut()
                {
                    *color = rgb;
                    Ok(MaskAction::Edit)
                } else {
                    Err("颜色组件已不存在".into())
                }
            }),
            Err(e) => {
                self.error = Some(e);
                cx.notify();
            }
        }
    }
}
