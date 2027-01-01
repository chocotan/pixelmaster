//! Logical bindings shared by the input handlers, menus and shortcut sheet.
//! Each owner still decides whether its tool, selection and text focus allow input.
use egui::{Context, InputState, Key, KeyboardShortcut, Modifiers};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum ShortcutScope {
    Global,
    Library,
    Develop,
    Gallery,
    Masks,
    Crop,
    Relight,
    ManualTool,
}

/// A shortcut scope determines where a binding works. Its activity policy
/// determines whether the command may leave the current tool.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum ActivityPolicy {
    RequiresSettled,
    CancelsActive,
    NonExclusive,
}

#[derive(Clone, Copy)]
pub(crate) enum CommandId {
    Help,
    Save,
    Import,
    OpenProject,
    FindProject,
    Undo,
    Redo,
    CopySettings,
    PasteSettings,
    SyncSettings,
    Export,
    QuickExport,
    SelectAll,
    ToggleInspector,
    CompareOriginal,
    Split,
    ToggleCrop,
    ToggleZoom,
    GalleryView,
    DevelopView,
    FlagPicked,
    FlagRejected,
    FlagPending,
    Fit,
    ActualSize,
    DoubleSize,
    ZoomIn,
    ZoomOut,
    MaskOverlay,
    MaskSubtract,
    MaskDelete,
    MaskSmaller,
    MaskLarger,
    LessFeather,
    MoreFeather,
    CropGuide,
    SwapRatio,
    CropApply,
    CropCancel,
    LightGuides,
    ToolApply,
    ToolCancel,
    BrushSmaller,
    BrushLarger,
    LessPressure,
    MorePressure,
}

struct CommandMeta {
    scope: ShortcutScope,
    policy: ActivityPolicy,
    binding: KeyboardShortcut,
}

impl CommandId {
    // The policy governs leaving the *previous* activity. Apply and undo act
    // on the active tool directly, including selection replay and local history.
    pub(crate) fn activity_policy(self) -> ActivityPolicy {
        self.meta().policy
    }

    fn meta(self) -> CommandMeta {
        use ActivityPolicy::*;
        use ShortcutScope::*;
        let cmd = Modifiers::COMMAND;
        let shift_cmd = cmd | Modifiers::SHIFT;
        let plain = Modifiers::NONE;
        let (scope, policy, modifiers, key) = match self {
            Self::Help => (Global, NonExclusive, plain, Key::Questionmark),
            Self::Save => (Global, NonExclusive, cmd, Key::S),
            Self::Import => (Global, NonExclusive, cmd, Key::O),
            Self::OpenProject => (Library, NonExclusive, cmd, Key::O),
            Self::FindProject => (Library, NonExclusive, cmd, Key::F),
            Self::Undo => (Global, NonExclusive, cmd, Key::Z),
            Self::Redo => (Global, NonExclusive, shift_cmd, Key::Z),
            Self::CopySettings => (Global, NonExclusive, shift_cmd, Key::C),
            Self::PasteSettings => (Global, RequiresSettled, shift_cmd, Key::V),
            Self::SyncSettings => (Global, RequiresSettled, shift_cmd, Key::S),
            Self::Export => (Global, RequiresSettled, cmd, Key::E),
            Self::QuickExport => (Global, RequiresSettled, shift_cmd, Key::E),
            Self::SelectAll => (Global, NonExclusive, cmd, Key::A),
            Self::ToggleInspector => (Develop, NonExclusive, plain, Key::Tab),
            Self::CompareOriginal => (Develop, NonExclusive, plain, Key::Backslash),
            Self::Split => (Develop, NonExclusive, plain, Key::Y),
            Self::ToggleCrop => (Develop, RequiresSettled, plain, Key::C),
            Self::ToggleZoom => (Develop, NonExclusive, plain, Key::Z),
            Self::GalleryView => (Develop, RequiresSettled, plain, Key::G),
            Self::DevelopView => (Gallery, NonExclusive, plain, Key::D),
            Self::FlagPicked => (Global, NonExclusive, plain, Key::P),
            Self::FlagRejected => (Global, NonExclusive, plain, Key::X),
            Self::FlagPending => (Global, NonExclusive, plain, Key::U),
            Self::Fit => (Develop, NonExclusive, cmd, Key::Num0),
            Self::ActualSize => (Develop, NonExclusive, cmd, Key::Num1),
            Self::DoubleSize => (Develop, NonExclusive, cmd, Key::Num2),
            Self::ZoomIn => (Develop, NonExclusive, cmd, Key::Plus),
            Self::ZoomOut => (Develop, NonExclusive, cmd, Key::Minus),
            Self::MaskOverlay => (Masks, NonExclusive, plain, Key::O),
            Self::MaskSubtract => (Masks, NonExclusive, plain, Key::E),
            Self::MaskDelete => (Masks, NonExclusive, plain, Key::Delete),
            Self::MaskSmaller => (Masks, NonExclusive, plain, Key::OpenBracket),
            Self::MaskLarger => (Masks, NonExclusive, plain, Key::CloseBracket),
            Self::LessFeather => (Masks, NonExclusive, Modifiers::SHIFT, Key::OpenBracket),
            Self::MoreFeather => (Masks, NonExclusive, Modifiers::SHIFT, Key::CloseBracket),
            Self::CropGuide => (Crop, NonExclusive, plain, Key::O),
            Self::SwapRatio => (Crop, NonExclusive, plain, Key::X),
            Self::CropApply => (Crop, NonExclusive, plain, Key::Enter),
            Self::CropCancel => (Crop, CancelsActive, plain, Key::Escape),
            Self::LightGuides => (Relight, NonExclusive, plain, Key::H),
            Self::ToolApply => (ManualTool, NonExclusive, plain, Key::Enter),
            Self::ToolCancel => (ManualTool, CancelsActive, plain, Key::Escape),
            Self::BrushSmaller => (ManualTool, NonExclusive, plain, Key::OpenBracket),
            Self::BrushLarger => (ManualTool, NonExclusive, plain, Key::CloseBracket),
            Self::LessPressure => (ManualTool, NonExclusive, Modifiers::SHIFT, Key::OpenBracket),
            Self::MorePressure => (
                ManualTool,
                NonExclusive,
                Modifiers::SHIFT,
                Key::CloseBracket,
            ),
        };
        CommandMeta {
            scope,
            policy,
            binding: KeyboardShortcut::new(modifiers, key),
        }
    }

    pub(crate) fn binding(self) -> KeyboardShortcut {
        self.meta().binding
    }

    pub(crate) fn key(self) -> Key {
        self.binding().logical_key
    }

    pub(crate) fn label(self) -> String {
        let binding = self.binding();
        let key = match binding.logical_key {
            Key::Escape => "Esc",
            key => key.symbol_or_name(),
        };
        let mut label = String::new();
        if binding.modifiers.command {
            label.push_str(crate::style::COMMAND_KEY);
            label.push('+');
        }
        if binding.modifiers.shift {
            label.push_str("Shift+");
        }
        label.push_str(key);
        label
    }

    /// The action name is already translated. Never replace words in user data.
    pub(crate) fn hint(self, action: &str) -> String {
        format!("{action}  {}", self.label())
    }

    pub(crate) fn hint_if(self, action: &str, enabled: bool) -> String {
        if enabled {
            self.hint(action)
        } else {
            action.to_owned()
        }
    }
}

/// Group adjacent keys which use the same modifiers, as in Ctrl+0 / 1 / 2.
pub(crate) fn labels(commands: &[CommandId]) -> String {
    let mut text = String::new();
    let mut previous = None;
    for &command in commands {
        let binding = command.binding();
        if !text.is_empty() {
            text.push_str(" / ");
        }
        if previous == Some(binding.modifiers) && !binding.modifiers.is_none() {
            text.push_str(binding.logical_key.symbol_or_name());
        } else {
            text.push_str(&command.label());
        }
        previous = Some(binding.modifiers);
    }
    text
}

impl ShortcutScope {
    pub(crate) fn consume(self, ctx: &Context, command: CommandId) -> bool {
        ctx.input_mut(|input| self.take(input, command))
    }

    pub(crate) fn take(self, input: &mut InputState, command: CommandId) -> bool {
        let meta = command.meta();
        if self != meta.scope {
            return false;
        }
        if input.consume_shortcut(&meta.binding) {
            return true;
        }
        match command {
            CommandId::Help => {
                input.consume_key(Modifiers::SHIFT, Key::Questionmark)
                    || input.consume_key(Modifiers::SHIFT, Key::Slash)
                    || input.consume_key(Modifiers::NONE, Key::F1)
            }
            CommandId::Redo => input.consume_key(Modifiers::COMMAND, Key::Y),
            CommandId::ZoomIn => input.consume_key(Modifiers::COMMAND, Key::Equals),
            _ => false,
        }
    }

    /// Toggles ignore key repeat and require the exact modifier combination.
    pub(crate) fn pressed_once(self, ctx: &Context, command: CommandId) -> bool {
        let meta = command.meta();
        self == meta.scope && ctx.input_mut(|input| {
            let pressed = input.events.iter().any(|event| matches!(
                event,
                egui::Event::Key { key, pressed: true, repeat: false, modifiers, .. }
                if *key == meta.binding.logical_key && modifiers.matches_exact(meta.binding.modifiers)
            ));
            pressed && input.consume_shortcut(&meta.binding)
        })
    }
}
