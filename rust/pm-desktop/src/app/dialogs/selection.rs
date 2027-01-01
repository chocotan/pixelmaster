//! Transient batch selection. The preview belongs to the open source revision,
//! while the last mask mode is a workspace preference shared with copy/paste.
use super::groups::{GroupCounts, SyncGroup};
use super::transfer::measure_source_groups;
use super::*;
use crate::filmstrip::BatchView;
use crate::i18n::{is_en, tr};
use egui::Ui;

const WIDTH: f32 = 520.;

#[derive(PartialEq, Eq)]
struct SourceRevision {
    source: u64,
    index: usize,
    edit: u64,
    is_raw: bool,
}

#[derive(Default)]
pub(in crate::app) struct SyncDialog {
    revision: Option<SourceRevision>,
    scope: BatchScope,
    include_hidden: bool,
    groups: SyncGroups,
    counts: GroupCounts,
}

enum DialogAction {
    Continue,
    Close,
    Submit,
}

impl Desktop {
    pub(super) fn sync_dialog(&mut self, ctx: &egui::Context, p: Palette) {
        let Some(mut selection) = self.workspace.sync.take() else {
            return;
        };
        let active = self.editor.index;
        let Some((doc, source)) = self
            .doc
            .as_ref()
            .and_then(|doc| doc.project.photos.get(active).map(|source| (doc, source)))
        else {
            self.error = Some(tr("无法同步 · 当前源片不可用，请重新选择照片").into());
            return;
        };
        let revision = SourceRevision {
            source: self.editor.source,
            index: active,
            edit: self.editor.edit,
            is_raw: self.photo_is_raw(),
        };
        let thumbnail = self.strip.cached_thumbnail(&source.path);
        let batch = self.strip.batch(doc, active).excluding_source();
        if let Err(err) = selection.prepare(revision, source, batch) {
            self.error = Some(err.to_string());
            return;
        }
        let modal = p.dialog(egui::Id::new("sync")).show(ctx, |ui| {
            ui.set_width(WIDTH);
            ui.spacing_mut().item_spacing = egui::vec2(10., 10.);
            let close = header(ui, p, source, thumbnail, batch);
            separator(ui, p);
            selection.choose_scope(ui, p, batch);
            separator(ui, p);
            selection.choose_groups(ui, p, &mut self.workspace.sync_mask_mode);
            separator(ui, p);
            let count = selection.target_summary(ui, p, batch, doc);
            let enabled = count > 0 && selection.groups.any() && !self.editor.is_modal_busy();
            let action = footer(ui, p, count, enabled);
            if close {
                DialogAction::Close
            } else {
                action
            }
        });
        match modal.inner {
            DialogAction::Submit => {
                let targets = batch.targets(selection.scope, selection.include_hidden);
                if let Err(err) = self.sync_to(&targets, selection.groups) {
                    self.error = Some(if is_en() {
                        format!("Sync failed · {err:#}")
                    } else {
                        format!("同步失败 · {err:#}")
                    });
                }
            }
            DialogAction::Continue if !modal.should_close() => {
                self.workspace.sync = Some(selection)
            }
            _ => {}
        }
    }
}

impl SyncDialog {
    fn prepare(
        &mut self,
        revision: SourceRevision,
        source: &PhotoEntry,
        batch: BatchView<'_>,
    ) -> Result<()> {
        if self.revision.as_ref() == Some(&revision) {
            return Ok(());
        }
        self.counts = measure_source_groups(source, revision.is_raw)?;
        self.groups = self.counts.default_safe_selection();
        (self.scope, self.include_hidden) = batch.smart_sync_scope();
        self.revision = Some(revision);
        Ok(())
    }

    fn choose_scope(&mut self, ui: &mut Ui, p: Palette, batch: BatchView<'_>) {
        ui.label(
            egui::RichText::new(tr("同步范围"))
                .font(crate::style::medium_font(ui.ctx(), 12.5))
                .color(p.secondary),
        );
        let previous_scope = self.scope;
        let scopes: Vec<BatchScope> = BatchScope::SCOPES
            .into_iter()
            .filter(|&s| s != BatchScope::Current)
            .collect();
        let scope_rows = scopes.len().div_ceil(3);
        let scope_gap = 6.;
        let scope_cell_w = (WIDTH - scope_gap * 2.) / 3.;
        let (scope_area, _) = ui.allocate_exact_size(
            egui::vec2(
                WIDTH,
                scope_rows as f32 * 30. + (scope_rows - 1) as f32 * scope_gap,
            ),
            egui::Sense::hover(),
        );
        for (i, scope) in scopes.into_iter().enumerate() {
            let (count, hidden) = batch.counts(scope);
            let scope_label = scope.label();
            let label = if hidden > 0 {
                if is_en() {
                    format!("{scope_label} ({count} · {hidden} hidden)")
                } else {
                    format!("{scope_label} ({count} · 隐藏 {hidden})")
                }
            } else {
                format!("{scope_label} ({count})")
            };
            let r = egui::Rect::from_min_size(
                egui::pos2(
                    scope_area.left() + (i % 3) as f32 * (scope_cell_w + scope_gap),
                    scope_area.top() + (i / 3) as f32 * (30. + scope_gap),
                ),
                egui::vec2(scope_cell_w, 30.),
            );
            if p.option_pill(ui, r, &label, self.scope == scope, count > 0)
                .clicked()
                && count > 0
            {
                self.scope = scope;
            }
        }
        if self.scope != previous_scope {
            self.include_hidden = false;
        }
        let (_, hidden) = batch.counts(self.scope);
        if hidden > 0 {
            let (chk_r, _) = ui.allocate_exact_size(egui::vec2(WIDTH, 24.), egui::Sense::hover());
            let chk_label = if is_en() {
                format!("Include {hidden} hidden photo(s)")
            } else {
                format!("包含 {hidden} 张隐藏照片")
            };
            p.checkbox(
                ui,
                chk_r,
                ui.id().with("sync-include-hidden"),
                &mut self.include_hidden,
                &chk_label,
                true,
            );
        } else {
            self.include_hidden = false;
        }
    }

    fn choose_groups(&mut self, ui: &mut Ui, p: Palette, mode: &mut MaskSyncMode) {
        self.group_actions(ui, p);
        self.group_cards(ui, p);
        if self.groups[SyncGroup::LocalMasks] {
            mask_options(ui, p, mode, &self.counts.masks);
        }
        if self.counts.has_unmodified_checked(self.groups) {
            ui.colored_label(p.warning, tr("已选未改分组将重置目标对应项"));
        }
    }

    fn group_actions(&mut self, ui: &mut Ui, p: Palette) {
        let (hdr_row, _) = ui.allocate_exact_size(egui::vec2(WIDTH, 24.), egui::Sense::hover());
        ui.painter().text(
            hdr_row.left_center(),
            egui::Align2::LEFT_CENTER,
            tr("同步参数组"),
            crate::style::medium_font(ui.ctx(), 12.5),
            p.secondary,
        );
        let bw_none = if is_en() { 54. } else { 52. };
        let bw_all = 44.;
        let bw_mod = if is_en() { 96. } else { 68. };
        let r_none = egui::Rect::from_min_size(
            egui::pos2(hdr_row.right() - bw_none, hdr_row.top()),
            egui::vec2(bw_none, 24.),
        );
        let r_all = egui::Rect::from_min_size(
            egui::pos2(r_none.left() - bw_all - 6., hdr_row.top()),
            egui::vec2(bw_all, 24.),
        );
        let r_mod = egui::Rect::from_min_size(
            egui::pos2(r_all.left() - bw_mod - 6., hdr_row.top()),
            egui::vec2(bw_mod, 24.),
        );
        if crate::widgets::button(ui, r_mod, "", "仅选已改", "", crate::widgets::Look::Box)
            .clicked()
        {
            self.groups = self.counts.default_safe_selection();
        }
        if crate::widgets::button(ui, r_all, "", "全选", "", crate::widgets::Look::Box).clicked()
        {
            self.groups = SyncGroups::all();
        }
        if crate::widgets::button(ui, r_none, "", "全不选", "", crate::widgets::Look::Box).clicked()
        {
            self.groups = SyncGroups::default();
        }
    }

    fn group_cards(&mut self, ui: &mut Ui, p: Palette) {
        let card_gap = 8.;
        let card_w = (WIDTH - card_gap) * 0.5;
        let card_h = 34.;
        let card_rows = SyncGroup::ALL.len().div_ceil(2);
        let (grid_rect, _) = ui.allocate_exact_size(
            egui::vec2(
                WIDTH,
                card_rows as f32 * card_h + (card_rows - 1) as f32 * card_gap,
            ),
            egui::Sense::hover(),
        );

        for (i, group) in SyncGroup::ALL.into_iter().enumerate() {
            let card_r = egui::Rect::from_min_size(
                egui::pos2(
                    grid_rect.left() + (i % 2) as f32 * (card_w + card_gap),
                    grid_rect.top() + (i / 2) as f32 * (card_h + card_gap),
                ),
                egui::vec2(card_w, card_h),
            );

            let checked = &mut self.groups[group];
            let n = self.counts.modified[group];
            let active = *checked;
            let fill = if active {
                p.chip_selected_bg
            } else {
                p.chip_bg
            };
            let stroke = if active {
                egui::Stroke::new(1.0_f32, p.chip_selected_border)
            } else if p.light {
                egui::Stroke::new(1.0_f32, p.line_subtle)
            } else {
                egui::Stroke::NONE
            };
            ui.painter().rect(
                card_r,
                crate::style::R_SM,
                fill,
                stroke,
                egui::StrokeKind::Inside,
            );
            let inner_r = card_r.shrink2(egui::vec2(10., 0.));
            let resp = p.checkbox(
                ui,
                inner_r,
                ui.id().with(("sync-group-card", i)),
                checked,
                "",
                true,
            );
            if let Some(tip) = group.tooltip() {
                resp.on_hover_text(tip);
            }
            let title_font = if active {
                crate::style::medium_font(ui.ctx(), 12.5)
            } else {
                egui::FontId::proportional(12.5)
            };
            let title_fg = if active || n > 0 { p.text } else { p.secondary };
            ui.painter().text(
                egui::pos2(inner_r.left() + 24., card_r.center().y),
                egui::Align2::LEFT_CENTER,
                group.title(),
                title_font,
                title_fg,
            );
            let (badge_text, badge_font, badge_fg) = if n > 0 {
                (
                    format!("{n}"),
                    crate::style::medium_font(ui.ctx(), 11.5),
                    p.accent,
                )
            } else {
                (
                    if is_en() {
                        "(unchanged)".into()
                    } else {
                        "(未改)".into()
                    },
                    egui::FontId::proportional(11.),
                    p.muted,
                )
            };
            ui.painter().text(
                egui::pos2(inner_r.right(), card_r.center().y),
                egui::Align2::RIGHT_CENTER,
                badge_text,
                badge_font,
                badge_fg,
            );
        }
    }

    fn target_summary(
        &self,
        ui: &mut Ui,
        p: Palette,
        batch: BatchView<'_>,
        doc: &Document,
    ) -> usize {
        let scope = self.scope;
        let (total, hidden) = batch.counts(scope);
        let visible = total - hidden;
        let included = if self.include_hidden { hidden } else { 0 };
        let count = visible + included;
        let summary_line = if included > 0 {
            if is_en() {
                format!("{visible} visible · {included} hidden · Syncing {count} total")
            } else {
                format!("可见 {visible} 张 · 包含隐藏 {included} 张 · 最终同步 {count} 张")
            }
        } else if is_en() {
            format!("Syncing {count} photo(s)")
        } else {
            format!("最终同步 {count} 张")
        };
        ui.label(
            egui::RichText::new(summary_line)
                .font(crate::style::medium_font(ui.ctx(), 12.5))
                .color(p.text),
        );
        ui.horizontal(|ui| {
            ui.colored_label(p.subtle, tr("目标"));
            if count == 0 {
                ui.colored_label(p.subtle, tr("暂无照片"));
            }
            let preview_w = if count == 1 { 420. } else { 156. };
            for index in batch
                .preview(scope, self.include_hidden)
                .into_iter()
                .flatten()
            {
                let path = &doc.project.photos[index].path;
                let name = path.file_name().unwrap_or_default().to_string_lossy();
                ui.add_sized([preview_w, 20.], egui::Label::new(name.as_ref()).truncate())
                    .on_hover_text(path.display().to_string());
            }
            if count > 2 {
                ui.colored_label(
                    p.subtle,
                    if is_en() {
                        format!("+{} more", count - 2)
                    } else {
                        format!("另 {} 张", count - 2)
                    },
                );
            }
        });
        let any_group = self.groups.any();
        if count == 0 {
            ui.colored_label(p.warning, batch.empty_reason(scope));
        } else if !any_group {
            ui.colored_label(p.warning, tr("请选择至少一组参数"));
        }

        count
    }
}

fn separator(ui: &mut Ui, p: Palette) {
    let (line, _) = ui.allocate_exact_size(egui::vec2(WIDTH, 1.), egui::Sense::hover());
    ui.painter()
        .hline(line.x_range(), line.center().y, (1., p.line_subtle));
}

fn header(
    ui: &mut Ui,
    p: Palette,
    source: &PhotoEntry,
    thumbnail: Option<egui::load::SizedTexture>,
    batch: BatchView<'_>,
) -> bool {
    let source_name = source
        .path
        .file_name()
        .unwrap_or_default()
        .to_string_lossy()
        .into_owned();
    let source_path_str = source.path.display().to_string();
    let (hdr, _) = ui.allocate_exact_size(egui::vec2(WIDTH, 28.), egui::Sense::hover());
    ui.painter().text(
        hdr.left_center(),
        egui::Align2::LEFT_CENTER,
        tr("批量同步设置"),
        crate::style::medium_font(ui.ctx(), 16.),
        p.text,
    );
    let close = p
        .icon_button(
            ui,
            egui::Rect::from_min_size(
                egui::pos2(hdr.right() - 26., hdr.center().y - 13.),
                egui::vec2(26., 26.),
            ),
            "x",
            "关闭  Esc",
        )
        .clicked();
    ui.horizontal(|ui| {
        if let Some(texture) = thumbnail {
            let (frame, _) = ui.allocate_exact_size(egui::vec2(72., 48.), egui::Sense::hover());
            ui.painter()
                .rect_filled(frame, crate::style::R_SM, p.gallery_well);
            let size = texture.size * (frame.size() / texture.size).min_elem();
            egui::Image::new(texture)
                .corner_radius(crate::style::R_SM)
                .paint_at(ui, egui::Rect::from_center_size(frame.center(), size));
        }
        ui.vertical(|ui| {
            ui.add(
                egui::Label::new(
                    egui::RichText::new(if is_en() {
                        format!("Source · {source_name}")
                    } else {
                        format!("源片 · {source_name}")
                    })
                    .font(crate::style::medium_font(ui.ctx(), 13.))
                    .color(p.text),
                )
                .truncate(),
            )
            .on_hover_text(&source_path_str);
            ui.colored_label(p.subtle, batch.selection_label());
        });
    });

    close
}

fn mask_options(ui: &mut Ui, p: Palette, mode: &mut MaskSyncMode, report: &LocalMaskSyncReport) {
    let (mode_row, _) = ui.allocate_exact_size(egui::vec2(WIDTH, 30.), egui::Sense::hover());
    ui.painter().text(
        mode_row.left_center(),
        egui::Align2::LEFT_CENTER,
        tr("蒙版同步策略"),
        egui::FontId::proportional(12.),
        p.secondary,
    );
    let seg_r = egui::Rect::from_min_max(
        egui::pos2(mode_row.left() + 92., mode_row.top()),
        mode_row.right_bottom(),
    );
    let mut mode_idx = match *mode {
        MaskSyncMode::Replace => 0,
        MaskSyncMode::Append => 1,
    };
    if p.segmented(
        ui,
        seg_r,
        ui.id().with("sync-mask-mode"),
        &["替换现有蒙版", "叠加保留现有蒙版"],
        &mut mode_idx,
    ) {
        let (next_mode, tag, label) = if mode_idx == 0 {
            (MaskSyncMode::Replace, "replace", "替换现有蒙版")
        } else {
            (MaskSyncMode::Append, "append", "叠加保留现有蒙版")
        };
        *mode = next_mode;
        crate::trace::ui_trigger("sync_mask_mode", tag, label);
    }

    let skipped_total = report.skipped_photo_bound_count();
    let syncable = report.syncable_count();
    if skipped_total > 0 {
        let notice = if is_en() {
            format!(
            "Note: {skipped_total} hand-brushed/click/single-person mask(s) will be skipped; {} semantic/range mask(s) recompute dynamically on targets.",
            syncable
        )
        } else {
            format!(
            "提示：将自动跳过 {skipped_total} 个手绘/点选/单人蒙版；{} 个 AI 语义与范围蒙版将在目标图动态重算。",
            syncable
        )
        };
        let resp = ui.colored_label(p.secondary, notice);
        if !report.skipped_names.is_empty() {
            let skipped_list = report.skipped_names.join("、");
            resp.on_hover_text(if is_en() {
                format!("Skipped: {skipped_list}")
            } else {
                format!("跳过列表：{skipped_list}")
            });
        }
    } else if syncable > 0 {
        ui.colored_label(
            p.subtle,
            tr("AI 主体、背景、天空、渐变与范围蒙版将在目标照片自动动态重算"),
        );
    }
}

fn footer(ui: &mut Ui, p: Palette, count: usize, enabled: bool) -> DialogAction {
    ui.add_space(2.);
    let (footer, _) =
        ui.allocate_exact_size(egui::vec2(ui.available_width(), 34.), egui::Sense::hover());
    let action = footer.with_min_x(footer.right() - 108.);
    let cancel = footer
        .with_min_x(action.left() - 88.)
        .with_max_x(action.left() - 10.);
    let cancel = p
        .button(ui, cancel, "取消", false, crate::style::R_SM, true)
        .clicked();
    let enter_submit = enabled
        && !crate::widgets::editing_text(ui.ctx())
        && ui.input_mut(|i| i.consume_key(egui::Modifiers::NONE, egui::Key::Enter));
    if (p
        .button(ui, action, "开始同步", true, crate::style::R_SM, enabled)
        .on_hover_text(if is_en() {
            format!("Sync to {count} photo(s)  Enter")
        } else {
            format!("同步到 {count} 张照片  Enter")
        })
        .clicked()
        || enter_submit)
        && enabled
    {
        DialogAction::Submit
    } else if cancel {
        DialogAction::Close
    } else {
        DialogAction::Continue
    }
}
