//! Canvas tool transitions. Only an explicit Apply/Discard resolves an AI draft.
//! A command that just inspects the active tool never closes it.
use super::{tools, Activity, Desktop, Tool, ToolDecision};
use crate::{
    i18n::tr,
    shortcuts::{ActivityPolicy, CommandId},
};
use pm_sdk::CancellationToken;

/// Own one subscriber's interest. Dropping a photo or replacing a preparation
/// cancels only that subscription. The worker still owns its thread and queue.
pub(super) struct ActivityTaskGuard {
    interest: Option<CancellationToken>,
}

impl ActivityTaskGuard {
    pub(super) fn new(interest: CancellationToken) -> Self {
        Self {
            interest: Some(interest),
        }
    }

    pub(super) fn is_cancelled(&self) -> bool {
        self.interest
            .as_ref()
            .is_some_and(CancellationToken::is_cancelled)
    }

    pub(super) fn cancel(&self) {
        if let Some(token) = self.interest.as_ref().filter(|t| !t.is_cancelled()) {
            token.cancel();
        }
    }

    pub(super) fn owns(&self, token: &CancellationToken) -> bool {
        // check_stamp verifies token identity as well as its operation generation.
        self.interest
            .as_ref()
            .is_some_and(|active| active.check_stamp(&token.capture()).is_ok())
    }

    pub(super) fn complete(mut self) {
        self.interest = None;
    }
}

impl Drop for ActivityTaskGuard {
    fn drop(&mut self) {
        self.cancel();
    }
}

impl Desktop {
    pub(super) fn dismiss_tool_exit(&mut self) {
        self.workspace.tool_exit = false;
        self.workspace.tool_discard = false;
    }

    pub(super) fn has_tool_edits(&self) -> bool {
        let Some(photo) = self.photo() else {
            return false;
        };
        match &self.editor.activity {
            Activity::Adjust => false,
            Activity::Compose(draft) => draft.changed(&photo.params),
            Activity::Manual { tool, before } => {
                let key = if *tool == Tool::Liquify {
                    "manualLiquify"
                } else {
                    tools::REPAIR_KEY
                };
                photo.tool_state[key] != before[key]
            }
            Activity::AiRemove { before } => {
                photo.tool_state[tools::REPAIR_KEY] != before[tools::REPAIR_KEY]
            }
        }
    }

    pub(super) fn tool_in_progress(&self) -> bool {
        self.editor.is_modal_busy()
            || self.editor.tools.stroke_active()
            || self.editor.ai_remove.gesture_active()
    }

    pub(super) fn has_tool_draft(&self) -> bool {
        self.editor.activity.is_ai_removing() && self.editor.ai_remove.has_selection()
            || self.has_tool_edits()
    }

    /// Toolbar, menu and keyboard invocations of the same command share a policy.
    pub(super) fn prepare_command(&mut self, command: CommandId) -> bool {
        self.prepare_activity(command.activity_policy())
    }

    /// Photo changes, navigation and history jumps have no independent key binding.
    pub(super) fn settle_activity(&mut self) -> bool {
        self.prepare_activity(ActivityPolicy::RequiresSettled)
    }

    fn prepare_activity(&mut self, policy: ActivityPolicy) -> bool {
        let decision = match policy {
            ActivityPolicy::NonExclusive => return true,
            ActivityPolicy::RequiresSettled => ToolDecision::Apply,
            ActivityPolicy::CancelsActive => ToolDecision::Discard,
        };
        if self.editor.activity.manual().is_some() {
            return self.leave_manual(decision);
        }
        if self.tool_in_progress() {
            self.notify(tr("请先完成当前工具操作"));
            return false;
        }
        // An AI selection may still need replay or erasing. Neither navigation
        // nor the first Cancel may decide what happens to it.
        if self.editor.activity.is_ai_removing() && self.has_tool_draft() {
            self.workspace.folded = false;
            self.workspace.tool_exit = true;
            self.workspace.tool_discard = false;
            return false;
        }
        self.complete_tool(decision)
    }

    pub(super) fn request_tool_exit(&mut self) {
        if self.editor.activity.manual().is_some() {
            self.close_tool(ToolDecision::Discard);
        } else if self.workspace.tool_exit {
            self.dismiss_tool_exit();
        } else {
            let command = if self.editor.activity.is_composing() {
                CommandId::CropCancel
            } else {
                CommandId::ToolCancel
            };
            self.prepare_command(command);
        }
    }

    /// Called after any draft confirmation. An untouched crop may have normalized
    /// its aspect on entry and must not create a history step on the way out.
    pub(super) fn complete_tool(&mut self, mut decision: ToolDecision) -> bool {
        if self.tool_in_progress() {
            self.notify(tr("请先完成当前工具操作"));
            return false;
        }
        if decision == ToolDecision::Apply
            && self.editor.activity.is_composing()
            && !self.has_tool_edits()
        {
            decision = ToolDecision::Discard;
        }
        if decision == ToolDecision::Apply && self.workspace.tool_discard {
            self.dismiss_tool_exit();
            return false;
        }
        self.dismiss_tool_exit();
        match &self.editor.activity {
            Activity::Adjust => true,
            Activity::Compose(_) => self.finish_crop(decision),
            Activity::Manual { .. } => {
                self.finish_manual(decision);
                true
            }
            Activity::AiRemove { .. } => self.finish_ai_remove(decision),
        }
    }
}
