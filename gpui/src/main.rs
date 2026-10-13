mod bridge;
mod masks;
mod panels;
mod presets;
mod project;
mod remove;
mod state;
mod theme;
mod thumbnails;
mod widgets;

use bridge::RenderBridge;
use gpui_kit::{
    component::{
        button::{Button, ButtonVariants},
        menu::{DropdownMenu,PopupMenuItem},
        Disableable, FocusTrapElement, Icon, IconName, Root, Sizable, Theme, ThemeMode, WindowExt,
    },
    *,
};
use panels::{
    adjustment::AdjustmentPanel,
    canvas::CanvasView,
    export::ExportPanel,
    filmstrip::FilmstripPanel,
    gallery::GalleryPanel,
    local_tone::{LocalTonePanel, SEMANTICS},
    portrait::PortraitPanel,
};
use state::{
    AppEntities, AppMode, EditorState, EngineStatus, ExportState, InspectorTab, ProjectState,AnalysisStatus,
    RenderState,
};
use std::{env, path::PathBuf, sync::Arc};
use theme::rgb;
use widgets::{histogram::HistogramView, icon_button, section};

struct PixelMaster {
    entities: AppEntities,
    bridge: Arc<RenderBridge>,
    canvas: Entity<CanvasView>,
    histogram: Entity<HistogramView>,
    adjustment: Entity<AdjustmentPanel>,
    custom_masks:Entity<panels::custom_masks::CustomMasksPanel>,
    mask_session:Entity<masks::CustomMaskSession>,
    mask_canvas:Entity<panels::mask_canvas::MaskCanvas>,
    mask_rows:Vec<Entity<widgets::reset_slider::ResetSlider>>,
    mask_record:Option<u8>,
    mask_generation:u64,
    mask_pending:bool,
    mask_overlay_pending:bool,
    mask_epoch:u64,
    crop: Entity<panels::crop::CropPanel>,
    history: Entity<panels::history::HistoryPanel>,
    remove_session: Entity<panels::remove::RemoveSession>,
    remove_epoch: u64,
    remove_pending: Option<crate::remove::RemoveDocument>,
    remove: Entity<panels::remove::RemovePanel>,
    remove_canvas: Entity<panels::remove::RemoveCanvas>,
    portrait: Entity<PortraitPanel>,
    local_tone: Entity<LocalTonePanel>,
    gallery: Entity<GalleryPanel>,
    filmstrip: Entity<FilmstripPanel>,
    export: Entity<ExportPanel>,
    /// Editor-only panel preferences: left, right, filmstrip.
    editor_panels: [bool; 3],
    /// Library-only: project sidebar.
    library_sidebar: bool,
    /// Lightroom-style mask navigator floating over the editing canvas.
    mask_panel_open: bool,
    mask_focus:FocusHandle,
    left_sections: [bool; 3],
    _keyboard: Subscription,
    _state_subscriptions: Vec<Subscription>,
}

impl PixelMaster {
    fn new(cx: &mut Context<Self>, entities: AppEntities, bridge: Arc<RenderBridge>) -> Self {
        let canvas = cx.new(|cx| {
            CanvasView::new(
                cx,
                entities.render.clone(),
                entities.editor.clone(),
                entities.project.clone(),
                bridge.clone(),
            )
        });
        let histogram = cx.new(|cx| HistogramView::new(cx, entities.render.clone()));
        let adjustment = cx.new(|cx| {
            AdjustmentPanel::new(
                cx,
                entities.project.clone(),
                entities.editor.clone(),
                entities.render.clone(),
                bridge.clone(),
            )
        });
        let crop = cx.new(|cx| {
            panels::crop::CropPanel::new(
                pm_engine::crop::SourceSize {
                    width: 1,
                    height: 1,
                },
                pm_engine::crop::CropSettings::default(),
                cx,
            )
            .expect("identity crop is valid")
        });
        let crop_events = cx.subscribe(&crop, |view, _, event: &panels::crop::CropEvent, cx| {
            use panels::crop::CropEvent;
            let (settings, commit, exit) = match event {
                CropEvent::AutoStraighten => {
                    let _ = view
                        .bridge
                        .auto_straighten(view.entities.editor.read(cx).params);
                    return;
                }
                CropEvent::Guide(guide, orient) => {
                    view.canvas
                        .update(cx, |v, cx| v.set_crop_guide(*guide, *orient, cx));
                    return;
                }
                CropEvent::Preview(crop) | CropEvent::FinishPreview(crop) => (*crop, false, false),
                CropEvent::Apply(crop) => (*crop, true, true),
                CropEvent::Cancel(crop) => (*crop, false, true),
                CropEvent::StraightenTool(active) => {
                    view.canvas.update(cx, |v, cx| v.start_straighten(*active,cx));
                    return;
                }
            };
            view.entities.editor.update(cx, |editor, cx| {
                editor.params.crop = settings;
                if exit {
                    editor.inspector_tab = InspectorTab::Adjust;
                }
                cx.notify();
            });
            if commit {
                let editor = view.entities.editor.clone();
                view.entities.project.update(cx, |project, cx| {
                    if let Some(index) = project.current {
                        project.sync_from_editor_named(index, editor.read(cx), Some("裁剪与旋转"));
                    }
                    cx.notify();
                });
            }
            if exit {
                view.canvas.update(cx, |v, cx| v.set_crop_tool(None, cx));
                let _ = view
                    .bridge
                    .submit_render(view.entities.editor.read(cx).params, 4096, 4096);
            }
            cx.notify();
        });
        let history = cx.new(|cx| panels::history::HistoryPanel::new(cx, entities.project.clone()));
        let mask_session=cx.new(|_|masks::CustomMaskSession::new(Default::default()));
        let custom_masks=cx.new(|cx|panels::custom_masks::CustomMasksPanel::new(mask_session.clone(),cx));
        let mask_canvas=cx.new(|cx|panels::mask_canvas::MaskCanvas::new(mask_session.clone(),cx));
        let mask_events=cx.subscribe(&mask_session,|view,_,change:&masks::MaskChange,cx| {
            view.queue_mask_edit(change.state.clone(),change.action,cx);
        });
        let mask_requests=cx.subscribe(&mask_session,|view,_,request:&masks::MaskRequest,cx| {
            match request {
                masks::MaskRequest::SelectionChanged {record,..}=>{
                    view.bind_mask_record(*record,cx);
                    if !view.mask_pending {
                        let state=view.mask_session.read(cx).state.clone();
                        view.entities.editor.update(cx,|editor,cx| {
                            let mut value=editor.local_masks.clone().and_then(|v|v.as_object().cloned()).unwrap_or_default();
                            value.insert("customDocument".into(),serde_json::to_value(state).expect("validated mask state"));
                            editor.local_masks=Some(serde_json::Value::Object(value));cx.notify();
                        });
                    }
                },
                masks::MaskRequest::OverlayChanged {diagnostic_slot}=>view.refresh_custom_overlay(*diagnostic_slot,cx),
                masks::MaskRequest::PickColor {source_point,slot,component,token}=> {
                    view.pick_custom_color(*source_point,*slot,*component,*token,cx);
                }
            }
        });
        let remove_session = cx.new(|_| {
            let lama_path = bridge::models_directory_for_ui().join("lama_fp32_512.onnx");
            let lama_available = lama_path.is_file()
                && pm_ai::model_manifest::verify_model_path("lama_fp32_512.onnx", &lama_path)
                    .is_ok();
            panels::remove::RemoveSession::new(Default::default(), lama_available)
        });
        let remove = cx.new(|cx| panels::remove::RemovePanel::new(remove_session.clone(), cx));
        let remove_canvas =
            cx.new(|cx| panels::remove::RemoveCanvas::new(remove_session.clone(), cx));
        let remove_events = cx.subscribe(
            &remove_session,
            |view, _, event: &panels::remove::RemoveChange, cx| {
                view.commit_remove_document(event.0.clone(),cx);
            },
        );
        let remove_requests = cx.subscribe(
            &remove_session,
            |view, session, request: &panels::remove::RemoveRequest, cx| match request {
                panels::remove::RemoveRequest::RefreshSource { index, avoid } => {
                    let document = session.read(cx).tool.document.clone();
                    match view.bridge.refresh_remove_source(document, *index, *avoid) {
                        Ok(candidates) => {
                            session.update(cx, |session, cx| {
                                let Some(spot) = session.tool.document.spots.get_mut(*index) else {
                                    return;
                                };
                                if let Some(offset) = candidates.first().copied() {
                                    spot.source_offset = Some(offset);
                                    session.tool.selected = Some(*index);
                                    session.changed(cx);
                                } else {
                                    session.tool.error = Some("没有找到合适的源点".into());
                                    cx.notify();
                                }
                            });
                        }
                        Err(error) => {
                            session.update(cx, |session, cx| {
                                session.tool.error = Some(format!("自动选择源点失败：{error:#}"));
                                cx.notify();
                            });
                        }
                    }
                }
                panels::remove::RemoveRequest::FindDust => {
                    let sensitivity=session.read(cx).tool.visualize_threshold;
                    let before=session.read(cx).tool.document.clone();
                    let source_epoch=view.bridge.current_epoch();
                    match view.bridge.find_remove_dust(sensitivity) {
                        Ok(receiver) => {
                            let session=session.clone();
                            session.update(cx,|s,cx| { s.tool.error=Some("正在检测灰尘…".into()); cx.notify(); });
                            cx.spawn(async move |view,cx| {
                                let result=loop {
                                    match receiver.try_recv() {
                                        Ok(result) => break result,
                                        Err(std::sync::mpsc::TryRecvError::Disconnected) => break Err(anyhow::anyhow!("render thread stopped")),
                                        Err(std::sync::mpsc::TryRecvError::Empty) => cx.background_executor().timer(std::time::Duration::from_millis(16)).await,
                                    }
                                };
                                let _=view.update(cx,|view,cx| {
                                    if source_epoch!=view.bridge.current_epoch() { return; }
                                    session.update(cx,|s,cx| {
                                        if s.tool.document!=before { s.tool.error=Some("检测期间修复已改变，请重新检测".into()); cx.notify(); return; }
                                        match result {
                                            Ok(spots) if spots.is_empty() => { s.tool.error=Some("没有发现灰尘斑点".into()); cx.notify(); }
                                            Ok(spots) => {
                                                let mut document=s.tool.document.clone();
                                                document.spots.extend(spots);
                                                if let Err(error)=document.validate() {
                                                    s.tool.error=Some(format!("灰尘候选无法加入当前修复：{error:#}"));
                                                    cx.notify();
                                                    return;
                                                }
                                                s.tool.document=document;
                                                s.tool.error=None;
                                                s.changed(cx);
                                            }
                                            Err(error) => { s.tool.error=Some(format!("灰尘检测失败：{error:#}")); cx.notify(); }
                                        }
                                    });
                                });
                            }).detach();
                        }
                        Err(error) => session.update(cx,|s,cx| { s.tool.error=Some(format!("灰尘检测失败：{error:#}")); cx.notify(); }),
                    }
                }
                panels::remove::RemoveRequest::Visualize { enabled,threshold } => {
                    let params=view.entities.editor.read(cx).params;
                    if let Err(error)=view.bridge.visualize_remove(enabled.then_some(*threshold),params) {
                        session.update(cx,|s,cx| { s.tool.error=Some(format!("斑点可视化失败：{error:#}")); cx.notify(); });
                    }
                }
            },
        );
        let history_events = cx.subscribe(
            &history,
            |view, _, action: &project::history::HistoryAction, cx| {
                view.apply_history(*action, cx);
            },
        );
        let portrait = cx.new(|cx| {
            PortraitPanel::new(
                cx,
                entities.project.clone(),
                entities.editor.clone(),
                entities.render.clone(),
                bridge.clone(),
            )
        });
        let local_tone = cx.new(|cx| {
            LocalTonePanel::new(
                cx,
                entities.project.clone(),
                entities.editor.clone(),
                entities.render.clone(),
                bridge.clone(),
                Some(mask_session.clone()),
            )
        });
        let gallery = cx.new(|cx| {
            GalleryPanel::new(
                cx,
                entities.project.clone(),
                entities.editor.clone(),
                bridge.clone(),
            )
        });
        let custom_mask_events=cx.subscribe(&custom_masks,|view,_,event:&panels::custom_masks::CustomMasksEvent,cx| {
            match *event {
                panels::custom_masks::CustomMasksEvent::SwitchToLocalTone(mask,semantic)=>{
                    view.activate_mask_editor(InspectorTab::LocalTone,cx);
                    view.local_tone.update(cx,|panel,cx|panel.create_target(mask,semantic,cx));
                }
            }
        });
        let local_mask_events=cx.subscribe(&local_tone,|view,_,event:&panels::local_tone::LocalToneEvent,cx| {
            if let panels::local_tone::LocalToneEvent::EditMask(action)=event {
                view.edit_selected_mask(action,cx);return;
            }
            view.activate_mask_editor(InspectorTab::CustomMasks,cx);
            match *event {
                panels::local_tone::LocalToneEvent::EditMask(_)=>{},
                panels::local_tone::LocalToneEvent::SwitchToCustomMasks=>{},
                panels::local_tone::LocalToneEvent::SelectSlot(slot)=>view.mask_session.update(cx,|session,cx|session.select(slot,None,cx)),
                panels::local_tone::LocalToneEvent::CreateTool(tool)=>view.create_mask_tool(tool,cx),
            }
        });
        let filmstrip = cx.new(|cx| {
            FilmstripPanel::new(
                cx,
                entities.project.clone(),
                entities.editor.clone(),
                bridge.clone(),
            )
        });
        let export = cx.new(|cx| {
            ExportPanel::new(
                cx,
                entities.project.clone(),
                entities.export.clone(),
                bridge.clone(),
            )
        });
        let keyboard = cx.observe_keystrokes({
            let editor = entities.editor.clone();
            let canvas = canvas.clone();
            move |view, event, window, cx| {
                if window.has_focused_input(cx) {
                    return;
                }
                if event.action.is_none() && event.keystroke.key=="tab" {
                    if event.keystroke.modifiers.shift {window.focus_prev(cx);} else {window.focus_next(cx);}
                    cx.notify();return;
                }
                let editing = editor.read(cx).editing();
                if event.keystroke.key == "escape" && editor.read(cx).point_picker {
                    editor.update(cx, |editor, cx| {
                        editor.point_picker = false;
                        cx.notify();
                    });
                    return;
                }
                if editing && editor.read(cx).inspector_tab == InspectorTab::Crop {
                    match event.keystroke.key.as_str() {
                        "enter" => {
                            view.crop.update(cx, |panel, cx| panel.apply(cx));
                            return;
                        }
                        "escape" => {
                            view.crop.update(cx, |panel, cx| panel.cancel(cx));
                            return;
                        }
                        _ => {}
                    }
                }
                if editing && event.keystroke.modifiers.control {
                    match event.keystroke.key.as_str() {
                        "z" => {
                            view.apply_history(
                                if event.keystroke.modifiers.shift {
                                    project::history::HistoryAction::Redo
                                } else {
                                    project::history::HistoryAction::Undo
                                },
                                cx,
                            );
                            return;
                        }
                        "y" => {
                            view.apply_history(project::history::HistoryAction::Redo, cx);
                            return;
                        }
                        _ => {}
                    }
                }
                match event.keystroke.key.as_str() {
                    // Panel and compare shortcuts belong to the editing workspaces only.
                    "f6" if editing => {
                        view.editor_panels[2] = !view.editor_panels[2];
                        cx.notify();
                        return;
                    }
                    "f7" => {
                        if editing {
                            view.editor_panels[0] = !view.editor_panels[0];
                        } else if editor.read(cx).mode == AppMode::Library {
                            view.library_sidebar = !view.library_sidebar;
                        }
                        cx.notify();
                        return;
                    }
                    "f8" if editing => {
                        view.editor_panels[1] = !view.editor_panels[1];
                        cx.notify();
                        return;
                    }
                    "\\" | "backslash" if editing => {
                        canvas.update(cx, |v, cx| v.compare_start(cx));
                        return;
                    }
                    _ => {}
                }
                let mode = match event.keystroke.key.as_str() {
                    "1" => Some(AppMode::Library),
                    "2" => Some(AppMode::Develop),
                    "3" => Some(AppMode::AiRetouch),
                    "4" => Some(AppMode::Export),
                    _ => None,
                };
                if let Some(mode) = mode {
                    view.switch_mode(mode, cx);
                }
            }
        });
        let subscriptions = vec![
            crop_events,
            history_events,
            remove_events,
            remove_requests,
            mask_events,
            mask_requests,
            local_mask_events,
            custom_mask_events,
            cx.observe(&local_tone,|_,_,cx|cx.notify()),
            cx.observe(&entities.render, |view, _, cx| { view.sync_remove_session(cx);view.sync_mask_session(cx); cx.notify(); }),
            cx.observe(&entities.editor, |view, editor, cx| {
                view.sync_remove_session(cx);
                view.sync_mask_session(cx);
                if (editor.read(cx).mode!=AppMode::Develop || editor.read(cx).inspector_tab!=InspectorTab::Remove)
                    && view.remove_session.read(cx).tool.visualize_spots {
                    let params=editor.read(cx).params;
                    let _=view.bridge.visualize_remove(None,params);
                    view.remove_session.update(cx,|s,cx| { s.tool.visualize_spots=false; cx.notify(); });
                }
                let result = editor.read(cx).auto_crop_result.clone();
                if let Some(result) = result {
                    editor.update(cx, |editor, _| editor.auto_crop_result = None);
                    if view.entities.editor.read(cx).inspector_tab == InspectorTab::Crop {
                        view.crop
                            .update(cx, |panel, cx| panel.auto_result(result, cx));
                    }
                }
                cx.notify();
            }),
            cx.observe(&entities.project, |_, _, cx| cx.notify()),
            cx.observe(&entities.export, |_, _, cx| cx.notify()),
            cx.observe(&canvas, |_, _, cx| cx.notify()),
            cx.observe(&gallery, |_, _, cx| cx.notify()),
        ];
        Self {
            entities,
            bridge,
            canvas,
            histogram,
            adjustment,
            custom_masks,mask_session,mask_canvas,
            mask_rows:Vec::new(),mask_record:None,mask_generation:0,mask_pending:false,mask_overlay_pending:false,mask_epoch:0,
            crop,
            history,
            remove_session,
            remove_epoch: 0,
            remove_pending: None,
            remove,
            remove_canvas,
            portrait,
            local_tone,
            gallery,
            filmstrip,
            export,
            editor_panels: [true; 3],
            library_sidebar: true,
            mask_panel_open: false,
            mask_focus:cx.focus_handle(),
            left_sections: [true; 3],
            _keyboard: keyboard,
            _state_subscriptions: subscriptions,
        }
    }

    fn switch_mode(&mut self, mode: AppMode, cx: &mut Context<Self>) {
        self.finish_crop_if_open(cx);
        self.canvas.update(cx, |v, cx| v.set_crop_tool(None, cx));
        self.canvas
            .update(cx, |v, cx| v.set_remove_canvas(None, cx));
        self.canvas.update(cx,|v,cx|v.set_mask_canvas(None,cx));
        if mode != AppMode::AiRetouch {
            self.mask_panel_open = false;
        }
        // Entering export proposes the loaded project (or the library selection) as the batch target.
        if mode == AppMode::Export {
            let loaded = self
                .entities
                .project
                .read(cx)
                .store
                .as_ref()
                .and_then(|p| p.path.clone());
            let target = loaded.or_else(|| self.gallery.read(cx).selected.clone());
            self.export.update(cx, |v, cx| v.set_target(target, cx));
        }
        self.entities.editor.update(cx, |s, cx| {
            s.set_mode(mode);
            cx.notify();
        });
    }

    fn loaded_project(&self, cx: &App) -> Option<PathBuf> {
        self.entities
            .project
            .read(cx)
            .store
            .as_ref()
            .and_then(|p| p.path.clone())
    }

    fn project_name(&self, cx: &App) -> String {
        self.loaded_project(cx)
            .and_then(|p| p.file_stem().map(|s| s.to_string_lossy().into_owned()))
            .unwrap_or_else(|| "未打开工程".into())
    }

    fn file_name(&self, cx: &App) -> String {
        self.entities
            .project
            .read(cx)
            .source_path
            .as_ref()
            .and_then(|p| p.file_name())
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|| "未选择照片".into())
    }

    fn module(
        &self,
        id: &'static str,
        label: &'static str,
        mode: AppMode,
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        let active = self.entities.editor.read(cx).mode == mode;
        Button::new(id)
            .ghost()
            .h_full()
            .px_4()
            .rounded(px(0.0))
            .border_b_2()
            .border_color(rgb(if active { theme::ACCENT } else { theme::APP_BG }))
            .text_color(rgb(if active {
                theme::TEXT_PRIMARY
            } else {
                theme::TEXT_SECONDARY
            }))
            .label(label)
            .on_click(cx.listener(move |view, _, _, cx| view.switch_mode(mode, cx)))
    }

    fn header(&self, cx: &mut Context<Self>) -> impl IntoElement {
        div()
            .h(px(theme::HEADER_H))
            .flex_shrink_0()
            .px_5()
            .flex()
            .items_center()
            .gap_3()
            .bg(rgb(theme::APP_BG))
            .border_b_1()
            .border_color(rgb(0x101010))
            .child(
                div()
                    .size(px(30.0))
                    .border_1()
                    .border_color(rgb(theme::TEXT_SECONDARY))
                    .flex()
                    .items_center()
                    .justify_center()
                    .text_size(px(16.0))
                    .child("Pm"),
            )
            .child(
                div()
                    .flex()
                    .flex_col()
                    .child(
                        div()
                            .text_size(px(16.0))
                            .font_weight(FontWeight::SEMIBOLD)
                            .child("PixelMaster"),
                    )
                    .child(
                        div()
                            .text_size(px(10.0))
                            .text_color(rgb(theme::TEXT_SECONDARY))
                            .child("影像工作室"),
                    ),
            )
            .child(div().flex_1())
            .child(self.module("Library", "图库", AppMode::Library, cx))
            .child(self.module("Develop", "修改照片", AppMode::Develop, cx))
            .child(self.module("AI Retouch", "人像精修", AppMode::AiRetouch, cx))
            .child(self.module("Export", "导出", AppMode::Export, cx))
    }

    fn info_rows(rows: Vec<(&'static str, String)>) -> impl IntoElement {
        div()
            .flex()
            .flex_col()
            .gap_2()
            .children(rows.into_iter().map(|(label, value)| {
                div()
                    .flex()
                    .items_center()
                    .gap_2()
                    .text_size(px(11.0))
                    .child(
                        div()
                            .w(px(56.0))
                            .flex_shrink_0()
                            .text_color(rgb(theme::TEXT_SECONDARY))
                            .child(label),
                    )
                    .child(
                        div()
                            .flex_1()
                            .min_w_0()
                            .truncate()
                            .text_right()
                            .child(value),
                    )
            }))
    }

    fn photo_information(&self, cx: &App) -> impl IntoElement {
        let size = self.entities.render.read(cx).source_size;
        let project = self.entities.project.read(cx);
        let count = project.store.as_ref().map_or(0, |p| p.photos.len());
        let position = project
            .current
            .map_or("—".to_string(), |i| format!("{} / {count}", i + 1));
        Self::info_rows(vec![
            ("文件名", self.file_name(cx)),
            (
                "图像尺寸",
                if size.0 == 0 {
                    "—".into()
                } else {
                    format!("{} × {}", size.0, size.1)
                },
            ),
            ("工程", self.project_name(cx)),
            ("序号", position),
        ])
    }

    fn project_list(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let mode = self.entities.editor.read(cx).mode;
        let loaded = self.loaded_project(cx);
        let selected = if mode == AppMode::Library {
            self.gallery.read(cx).selected.clone()
        } else {
            loaded.clone()
        };
        let projects = self.entities.project.read(cx).summaries.clone();
        div()
            .flex()
            .flex_col()
            .children(projects.into_iter().enumerate().map(|(i, p)| {
                let gallery = self.gallery.clone();
                let export = self.export.clone();
                let active = selected.as_ref() == Some(&p.path);
                let is_loaded = loaded.as_ref() == Some(&p.path);
                let path = p.path.clone();
                Button::new(("sidebar-project", i))
                    .ghost()
                    .w_full()
                    .h(px(30.0))
                    .rounded(px(0.0))
                    .justify_start()
                    .bg(rgb(if active { 0x454545 } else { theme::PANEL_BG }))
                    .icon(if is_loaded {
                        IconName::FolderOpen
                    } else {
                        IconName::Folder
                    })
                    .label(p.name.clone())
                    .child(div().flex_1())
                    .child(
                        div()
                            .text_size(px(11.0))
                            .text_color(rgb(theme::TEXT_SECONDARY))
                            .child(p.photo_count.to_string()),
                    )
                    .small()
                    .tooltip(format!(
                        "{} · {} 张照片{}",
                        p.name,
                        p.photo_count,
                        if is_loaded { " · 编辑中" } else { "" }
                    ))
                    .on_click(move |_, _, cx| match mode {
                        // Library: select. Export: choose the batch target. Editors: switch the edited project in place.
                        AppMode::Library => gallery.update(cx, |v, cx| v.select(path.clone(), cx)),
                        AppMode::Export => {
                            export.update(cx, |v, cx| v.set_target(Some(path.clone()), cx))
                        }
                        _ => {
                            gallery.update(cx, |v, cx| {
                                v.load(path.clone(), cx);
                            });
                        }
                    })
            }))
    }

    fn side_panel(
        &self,
        id: &'static str,
        content: impl IntoElement,
        footer: Option<impl IntoElement>,
    ) -> impl IntoElement {
        div()
            .id(id)
            .w(px(theme::LEFT_W))
            .h_full()
            .flex_shrink_0()
            .flex()
            .flex_col()
            .bg(rgb(theme::PANEL_BG))
            .border_r_1()
            .border_color(rgb(0x101010))
            .child(
                div()
                    .id("left-scroll")
                    .flex_1()
                    .min_h_0()
                    .overflow_y_scroll()
                    .child(content),
            )
            .children(footer.map(|footer| {
                div()
                    .h(px(50.0))
                    .flex_shrink_0()
                    .px_3()
                    .flex()
                    .items_center()
                    .gap_2()
                    .border_t_1()
                    .border_color(rgb(theme::HAIRLINE))
                    .child(footer)
            }))
    }

    /// Library sidebar: project navigation and the selected project's summary.
    fn library_panel(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let selected = self.gallery.read(cx).selected.clone();
        let summary = selected.as_ref().and_then(|path| {
            self.entities
                .project
                .read(cx)
                .summaries
                .iter()
                .find(|s| &s.path == path)
                .cloned()
        });
        let loaded = self.loaded_project(cx);
        let details = match summary {
            Some(s) => Self::info_rows(vec![
                ("工程", s.name.clone()),
                ("照片", s.photo_count.to_string()),
                (
                    "封面",
                    s.cover_path
                        .as_ref()
                        .and_then(|p| p.file_name())
                        .map(|f| f.to_string_lossy().into_owned())
                        .unwrap_or_else(|| "—".into()),
                ),
                (
                    "状态",
                    if loaded.as_ref() == Some(&s.path) {
                        "编辑中".into()
                    } else {
                        "未打开".into()
                    },
                ),
            ])
            .into_any_element(),
            None => div()
                .text_size(px(11.0))
                .text_color(rgb(theme::TEXT_SECONDARY))
                .child("单击工程卡片或列表项以选择")
                .into_any_element(),
        };
        let content = div()
            .child(section(
                "projects-section",
                "工程",
                self.left_sections[1],
                self.project_list(cx),
                cx.listener(|v, _, _, cx| {
                    v.left_sections[1] = !v.left_sections[1];
                    cx.notify();
                }),
            ))
            .child(section(
                "selection-section",
                "所选工程",
                self.left_sections[2],
                details,
                cx.listener(|v, _, _, cx| {
                    v.left_sections[2] = !v.left_sections[2];
                    cx.notify();
                }),
            ));
        let gallery = self.gallery.clone();
        let target = selected.clone();
        let can_open = summary_has_photos(&self.entities, selected.as_ref(), cx);
        let open_gallery = self.gallery.clone();
        let open_target = selected.clone();
        let footer = div()
            .flex()
            .flex_1()
            .gap_2()
            .child(
                Button::new("sidebar-import")
                    .small()
                    .flex_1()
                    .icon(IconName::Plus)
                    .label(if selected.is_some() {
                        "添加照片"
                    } else {
                        "新建并导入"
                    })
                    .tooltip(if selected.is_some() {
                        "添加照片到所选工程"
                    } else {
                        "新建工程并导入照片"
                    })
                    .on_click(move |_, _, cx| {
                        gallery.update(cx, |v, cx| v.choose_photos(target.clone(), cx))
                    }),
            )
            .child(
                Button::new("sidebar-open")
                    .small()
                    .flex_1()
                    .icon(IconName::ExternalLink)
                    .label("打开编辑")
                    .disabled(!can_open)
                    .on_click(move |_, _, cx| {
                        if let Some(path) = open_target.clone() {
                            open_gallery.update(cx, |v, cx| v.open(path, cx));
                        }
                    }),
            );
        self.side_panel("library-panel", content, Some(footer))
    }

    /// Editor sidebar: navigator preview, project switcher and current photo details.
    fn editor_left_panel(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let source = self.entities.render.read(cx).frame.clone();
        let navigator = div()
            .h(px(166.0))
            .w_full()
            .bg(rgb(theme::APP_BG))
            .flex()
            .items_center()
            .justify_center()
            .children(source.map(|frame| img(frame).size_full().object_fit(ObjectFit::Contain)));
        let content = div()
            .child(section(
                "navigator-section",
                "预览",
                self.left_sections[0],
                navigator,
                cx.listener(|v, _, _, cx| {
                    v.left_sections[0] = !v.left_sections[0];
                    cx.notify();
                }),
            ))
            .child(section(
                "projects-section",
                "工程",
                self.left_sections[1],
                self.project_list(cx),
                cx.listener(|v, _, _, cx| {
                    v.left_sections[1] = !v.left_sections[1];
                    cx.notify();
                }),
            ))
            .child(section(
                "metadata-section",
                "照片信息",
                self.left_sections[2],
                self.photo_information(cx),
                cx.listener(|v, _, _, cx| {
                    v.left_sections[2] = !v.left_sections[2];
                    cx.notify();
                }),
            ));
        let gallery = self.gallery.clone();
        let target = self.loaded_project(cx);
        let footer = div()
            .flex()
            .flex_1()
            .gap_2()
            .child(
                Button::new("sidebar-import")
                    .small()
                    .flex_1()
                    .icon(IconName::Plus)
                    .label("添加照片")
                    .tooltip("添加照片到当前工程")
                    .disabled(target.is_none())
                    .on_click(move |_, _, cx| {
                        gallery.update(cx, |v, cx| v.choose_photos(target.clone(), cx))
                    }),
            )
            .child(
                Button::new("sidebar-export")
                    .small()
                    .flex_1()
                    .icon(IconName::ExternalLink)
                    .label("导出工程")
                    .on_click(cx.listener(|v, _, _, cx| v.switch_mode(AppMode::Export, cx))),
            );
        self.side_panel("editor-left-panel", content, Some(footer))
    }

    fn bind_mask_record(&mut self,record:Option<u8>,cx:&mut Context<Self>) {
        if self.mask_record==record {return;}
        self.mask_record=record;
        self.mask_rows=record.map(|record|(0..12).map(|index|cx.new(|cx|widgets::reset_slider::ResetSlider::new(cx,
            self.entities.project.clone(),self.entities.editor.clone(),self.bridge.clone(),
            widgets::reset_slider::ParamField::Local {record,index}))).collect()).unwrap_or_default();
        cx.notify();
    }

    fn sync_mask_session(&mut self,cx:&mut Context<Self>) {
        let epoch=self.bridge.current_epoch();
        let source_changed=epoch!=self.mask_epoch;
        if source_changed {
            self.mask_epoch=epoch;self.mask_generation+=1;self.mask_pending=false;self.mask_overlay_pending=false;
            self.mask_session.update(cx,|s,_|s.busy=false);
        }
        if self.mask_pending {return;}
        let value=self.entities.editor.read(cx).local_masks.clone().unwrap_or_default();
        match masks::MaskUiState::from_local_masks(&value) {
            Ok(state) if state!=self.mask_session.read(cx).state=>{
                let current=&self.mask_session.read(cx).state;
                // Overlay/render callbacks notify EditorState too. A selection
                // made from the list is live UI state and must not be replaced
                // by the last persisted selection when geometry is unchanged.
                if source_changed || state.document!=current.document || state.active!=current.active || state.names!=current.names {
                    self.mask_session.update(cx,|session,cx|session.replace_state(state,cx));
                }
            }
            Err(error)=>self.mask_session.update(cx,|s,cx|{s.error=Some(format!("恢复蒙版：{error}"));cx.notify();}),
            _=>{},
        }
        if !self.mask_overlay_pending && self.mask_session.read(cx).state.overlay
            && self.entities.editor.read(cx).inspector_tab==InspectorTab::CustomMasks
            && self.entities.editor.read(cx).mask_overlay.is_none()
            && matches!(self.entities.render.read(cx).engine_status,EngineStatus::Ready) {
            self.refresh_custom_overlay(self.mask_session.read(cx).state.diagnostic_slot(),cx);
        }
    }

    fn queue_mask_edit(&mut self,state:masks::MaskUiState,action:masks::MaskAction,cx:&mut Context<Self>) {
        let epoch=self.bridge.current_epoch();
        self.mask_generation+=1;let generation=self.mask_generation;self.mask_pending=true;
        self.mask_session.update(cx,|s,cx|{
            // The inspector switch can queue an editor observer carrying the
            // previous selection before MaskChange reaches the host. Install
            // this accepted candidate after entering pending state; observers
            // may no longer replace it with the old persisted UI snapshot.
            s.busy=true;s.replace_state(state.clone(),cx);cx.notify();
        });
        let crop=self.entities.editor.read(cx).params.crop;
        let receiver=match self.bridge.apply_custom_masks(state.document.clone(),state.diagnostic_slot(),crop) {
            Ok(receiver)=>receiver,
            Err(error)=>{self.mask_pending=false;self.mask_session.update(cx,|s,_|s.busy=false);self.sync_mask_session(cx);self.mask_session.update(cx,|s,cx|{s.error=Some(format!("蒙版应用失败：{error:#}"));cx.notify();});return;}
        };
        cx.spawn(async move |view,cx| {
            let result=loop {match receiver.try_recv() {
                Ok(result)=>break result,
                Err(std::sync::mpsc::TryRecvError::Disconnected)=>break Err(anyhow::anyhow!("render thread stopped")),
                Err(std::sync::mpsc::TryRecvError::Empty)=>cx.background_executor().timer(std::time::Duration::from_millis(16)).await,
            }};
            let _=view.update(cx,|view,cx| {
                if view.bridge.current_epoch()!=epoch || view.mask_generation!=generation {return;}
                view.mask_pending=false;
                view.mask_session.update(cx,|s,cx|{s.busy=false;cx.notify();});
                match result {
                    Ok(overlay)=>{
                        let mut state=state;
                        let current=&view.mask_session.read(cx).state;
                        if current.selected_slot.is_some_and(|slot|state.active[slot]) {
                            state.selected_slot=current.selected_slot;
                            state.selected_component=current.selected_component.filter(|&component|
                                state.selected_slot.is_some_and(|slot|component<state.document.slots[slot].components.len()));
                        }
                        view.entities.editor.update(cx,|editor,cx| {
                            match action {
                                masks::MaskAction::TransferRecord {from,to,remove_source}=>{
                                    let from=from as usize;let to=to as usize;
                                    let values=editor.params.lt_adjustment_bank[from*12..from*12+12].to_vec();
                                    editor.params.lt_adjustment_bank[to*12..to*12+12].copy_from_slice(&values);
                                    let values=editor.params.lt_hsl_bank[from*24..from*24+24].to_vec();
                                    editor.params.lt_hsl_bank[to*24..to*24+24].copy_from_slice(&values);
                                    editor.params.lt_curve_active[to]=editor.params.lt_curve_active[from];
                                    if let Some(curves)=editor.local_curves.get(&(from as u8)).cloned(){editor.local_curves.insert(to as u8,curves);}
                                    else {editor.local_curves.remove(&(to as u8));}
                                    if remove_source {Self::clear_mask_record(editor,from);}
                                }
                                masks::MaskAction::ClearSlot {slot}=>{
                                    let record=102+slot as usize;
                                    Self::clear_mask_record(editor,record);
                                }
                                masks::MaskAction::CopyFromTo {from,to}=>{
                                    let from=102+from as usize;let to=102+to as usize;
                                    let values=editor.params.lt_adjustment_bank[from*12..from*12+12].to_vec();
                                    editor.params.lt_adjustment_bank[to*12..to*12+12].copy_from_slice(&values);
                                    let values=editor.params.lt_hsl_bank[from*24..from*24+24].to_vec();
                                    editor.params.lt_hsl_bank[to*24..to*24+24].copy_from_slice(&values);
                                    editor.params.lt_curve_active[to]=editor.params.lt_curve_active[from];
                                    if let Some(curves)=editor.local_curves.get(&(from as u8)).cloned() {editor.local_curves.insert(to as u8,curves);}
                                    else {editor.local_curves.remove(&(to as u8));}
                                }
                                masks::MaskAction::Edit=>{},
                            }
                            let mut value=editor.local_masks.clone().and_then(|v|v.as_object().cloned()).unwrap_or_default();
                            value.insert("customDocument".into(),serde_json::to_value(&state).expect("validated mask state"));
                            editor.local_masks=Some(serde_json::Value::Object(value));
                            if editor.inspector_tab==InspectorTab::CustomMasks {
                                editor.mask_overlay=overlay;editor.mask_overlay_enabled=state.overlay;
                            }
                            cx.notify();
                        });
                        let editor=view.entities.editor.clone();
                        view.entities.project.update(cx,|project,cx| {if let Some(index)=project.current {project.sync_from_editor_named(index,editor.read(cx),Some("基础蒙版"));}cx.notify();});
                        let editor=view.entities.editor.read(cx);
                        let _=view.bridge.restore_editor(editor.params,&editor.curves,&editor.local_curves);
                        view.bind_mask_record(state.selected_record(),cx);
                    }
                    Err(error)=>{
                        view.sync_mask_session(cx);
                        view.mask_session.update(cx,|s,cx|{s.error=Some(format!("蒙版应用失败：{error:#}"));cx.notify();});
                    }
                }
            });
        }).detach();
    }

    fn refresh_custom_overlay(&mut self,slot:Option<u8>,cx:&mut Context<Self>) {
        if self.mask_pending || self.mask_overlay_pending || self.entities.editor.read(cx).inspector_tab!=InspectorTab::CustomMasks {return;}
        let epoch=self.bridge.current_epoch();let generation=self.mask_generation;
        let document=self.mask_session.read(cx).state.document.clone();
        let crop=self.entities.editor.read(cx).params.crop;
        let receiver=match self.bridge.apply_custom_masks(document,slot,crop) {Ok(r)=>r,Err(_)=>return};
        self.mask_overlay_pending=true;
        if std::env::var_os("PM_UI_TRACE").is_some() {eprintln!("[pixelmaster] custom overlay request epoch={epoch} generation={generation} slot={slot:?}");}
        cx.spawn(async move |view,cx| {
            let result=loop {match receiver.try_recv() {
                Ok(result)=>break result,
                Err(std::sync::mpsc::TryRecvError::Disconnected)=>break Err(anyhow::anyhow!("render thread stopped")),
                Err(std::sync::mpsc::TryRecvError::Empty)=>cx.background_executor().timer(std::time::Duration::from_millis(16)).await,
            }};
            let _=view.update(cx,|view,cx| {
                if view.bridge.current_epoch()!=epoch {return;}
                view.mask_overlay_pending=false;
                if view.mask_generation!=generation || view.mask_pending
                    || view.entities.editor.read(cx).inspector_tab!=InspectorTab::CustomMasks {return;}
                match result {
                    Ok(overlay)=>view.entities.editor.update(cx,|editor,cx|{editor.mask_overlay=overlay;editor.mask_overlay_enabled=slot.is_some();cx.notify();}),
                    Err(error)=>view.mask_session.update(cx,|s,cx|{eprintln!("[pixelmaster] custom overlay failed epoch={epoch}: {error:#}");s.error=Some(format!("蒙版叠加失败：{error:#}"));cx.notify();}),
                }
            });
        }).detach();
    }

    fn pick_custom_color(&mut self,point:[f32;2],slot:usize,component:usize,token:u64,cx:&mut Context<Self>) {
        let epoch=self.bridge.current_epoch();
        let receiver=match self.bridge.pick_mask_color(point) {Ok(r)=>r,Err(_)=>return};
        cx.spawn(async move |view,cx| {
            let result=loop {match receiver.try_recv() {
                Ok(result)=>break result,
                Err(std::sync::mpsc::TryRecvError::Disconnected)=>break Err(anyhow::anyhow!("render thread stopped")),
                Err(std::sync::mpsc::TryRecvError::Empty)=>cx.background_executor().timer(std::time::Duration::from_millis(16)).await,
            }};
            let _=view.update(cx,|view,cx| {
                if epoch!=view.bridge.current_epoch() {return;}
                view.mask_session.update(cx,|s,cx|s.apply_pick(slot,component,token,result.map_err(|e|format!("{e:#}")),cx));
            });
        }).detach();
    }

    fn sync_remove_session(&mut self, cx: &mut Context<Self>) {
        let epoch=self.bridge.current_epoch();
        let switched=epoch!=self.remove_epoch;
        self.remove_epoch=epoch;
        if switched { self.remove_pending=None; }
        if self.remove_pending.is_some() { return; }
        let document=self.entities.editor.read(cx).tool_state.as_ref()
            .map(crate::remove::from_tool_state).unwrap_or_default();
        if switched || self.remove_session.read(cx).tool.document!=document {
            self.remove_session.update(cx,|s,cx| {
                if switched { s.tool.visualize_spots=false; }
                s.replace_document(document,cx);
            });
        }
    }

    fn commit_remove_document(&mut self, document: crate::remove::RemoveDocument, cx: &mut Context<Self>) {
        let epoch=self.bridge.current_epoch();
        self.remove_pending=Some(document.clone());
        match self.bridge.apply_remove_checked(document.clone()) {
            Ok(receiver) => {
                cx.spawn(async move |view,cx| {
                    let result=loop {
                        match receiver.try_recv() {
                            Ok(result) => break Some(result),
                            Err(std::sync::mpsc::TryRecvError::Disconnected) => break None,
                            Err(std::sync::mpsc::TryRecvError::Empty) => cx.background_executor().timer(std::time::Duration::from_millis(16)).await,
                        }
                    };
                    let _=view.update(cx,|view,cx| {
                        if epoch!=view.bridge.current_epoch() || view.remove_pending.is_none() { return; }
                        let latest=view.remove_pending.as_ref()==Some(&document);
                        let (accepted,error)=result.unwrap_or_else(|| {
                            let previous=view.entities.editor.read(cx).tool_state.as_ref()
                                .map(crate::remove::from_tool_state).unwrap_or_default();
                            (previous,Some("render thread stopped".into()))
                        });
                        if latest {
                            view.remove_pending=None;
                            view.remove_session.update(cx,|s,cx| {
                                if error.is_some() { s.replace_document(accepted.clone(),cx); }
                                else { s.tool.document=accepted.clone(); cx.notify(); }
                                s.tool.error=error.clone();
                            });
                        }
                        if error.is_none() { view.accept_remove_document(accepted,cx); }
                    });
                }).detach();
            }
            Err(error) => {
                self.remove_pending=None;
                self.sync_remove_session(cx);
                self.remove_session.update(cx,|s,cx| { s.tool.error=Some(format!("移除修复失败：{error:#}")); cx.notify(); });
            }
        }
    }

    fn accept_remove_document(&mut self, document: crate::remove::RemoveDocument, cx: &mut Context<Self>) {
        self.entities.editor.update(cx,|editor,cx| {
            editor.tool_state=Some(crate::remove::into_tool_state(editor.tool_state.as_ref(),&document));
            cx.notify();
        });
        let editor=self.entities.editor.clone();
        self.entities.project.update(cx,|project,cx| {
            if let Some(index)=project.current { project.sync_from_editor_named(index,editor.read(cx),Some("移除修复")); }
            cx.notify();
        });
        let _=self.bridge.submit_render(self.entities.editor.read(cx).params,4096,4096);
    }

    fn apply_history(&mut self, action: project::history::HistoryAction, cx: &mut Context<Self>) {
        self.remove_pending=None;
        self.mask_generation+=1;self.mask_pending=false;self.mask_overlay_pending=false;
        self.mask_session.update(cx,|s,_|s.busy=false);
        let editor = self.entities.editor.clone();
        let snapshot = self.entities.project.update(cx, |project, cx| {
            let result = editor.update(cx, |editor, cx| {
                let result = project.apply_history(editor, action);
                cx.notify();
                result
            });
            cx.notify();
            result
        });
        if let Some(snapshot) = snapshot {
            self.entities.editor.update(cx, |editor, cx| {
                if editor.inspector_tab == InspectorTab::Crop {
                    editor.inspector_tab = InspectorTab::History;
                }
                cx.notify();
            });
            self.canvas.update(cx, |v, cx| v.set_crop_tool(None, cx));
            if let Err(error) = self.bridge.restore_editor(
                snapshot.params,
                &snapshot.curves,
                &snapshot.local_curves,
            ) {
                eprintln!("[pixelmaster] history render failed: {error}");
            }
            if let Err(error)=self.bridge.restore_remove(crate::remove::from_tool_state(&snapshot.tool_state),snapshot.params) {
                eprintln!("[pixelmaster] history Remove replay failed: {error}");
            }
            if let Err(error)=self.bridge.restore_custom_masks(&snapshot.local_masks,snapshot.params) {
                eprintln!("[pixelmaster] history mask replay failed: {error:#}");
            }
        }
    }

    fn finish_crop_if_open(&mut self, cx: &mut Context<Self>) {
        if self.entities.editor.read(cx).inspector_tab != InspectorTab::Crop {
            return;
        }
        let crop = self.crop.read(cx).settings();
        self.entities.editor.update(cx, |editor, cx| {
            editor.params.crop = crop;
            editor.inspector_tab = InspectorTab::Adjust;
            cx.notify();
        });
        let editor = self.entities.editor.clone();
        self.entities.project.update(cx, |project, cx| {
            if let Some(index) = project.current {
                project.sync_from_editor_named(index, editor.read(cx), Some("裁剪与旋转"));
            }
            cx.notify();
        });
        self.canvas.update(cx, |v, cx| v.set_crop_tool(None, cx));
        let _ = self
            .bridge
            .submit_render(self.entities.editor.read(cx).params, 4096, 4096);
    }

    fn open_crop(&mut self, cx: &mut Context<Self>) {
        if self.entities.editor.read(cx).inspector_tab == InspectorTab::Crop {
            return;
        }
        let (width, height) = self.entities.render.read(cx).source_size;
        if width == 0 || height == 0 {
            return;
        }
        let settings = self.entities.editor.read(cx).params.crop;
        if let Err(error) = self.crop.update(cx, |panel, cx| {
            panel.begin(pm_engine::crop::SourceSize { width, height }, settings, cx)
        }) {
            eprintln!("[pixelmaster] crop: {error}");
            return;
        }
        self.entities.editor.update(cx, |editor, cx| {
            editor.set_tool(AppMode::Develop, Some(InspectorTab::Crop));
            cx.notify();
        });
        let crop = self.crop.clone();
        self.canvas.update(cx, |v, cx| {
            v.fit(cx);
            v.set_crop_tool(Some(crop), cx);
        });
        let mut params = self.entities.editor.read(cx).params;
        params.crop = pm_engine::crop::CropSettings::default();
        let _ = self.bridge.submit_render(params, 4096, 4096);
    }

    fn create_mask_tool(&mut self,tool:masks::MaskTool,cx:&mut Context<Self>) {
        self.mask_session.update(cx,|session,cx| {
            session.tool=tool;
            let geometry=tool.geometry([0.5;2],session.radius,session.feather,session.density);
            session.edit(cx,|state| {
                let action=state.create()?;
                if matches!(tool,masks::MaskTool::Luminance|masks::MaskTool::Color) {
                    state.add(masks::CustomMaskComponent {operation:masks::CustomMaskOperation::Add,geometry})?;
                }
                Ok(action)
            });
        });
    }

    fn clear_mask_record(editor:&mut EditorState,record:usize) {
        editor.params.lt_adjustment_bank[record*12..record*12+12].fill(0.0);
        editor.params.lt_hsl_bank[record*24..record*24+24].fill(0.0);
        editor.params.lt_curve_active[record]=0;
        editor.local_curves.remove(&(record as u8));
        if let Some(value)=editor.local_masks.as_mut().and_then(serde_json::Value::as_object_mut) {
            value.remove(&project::record_key(record));
        }
    }

    fn edit_selected_mask(&mut self,action:&str,cx:&mut Context<Self>) {
        if self.mask_pending {return;}
        if self.entities.editor.read(cx).inspector_tab==InspectorTab::CustomMasks {
            self.mask_session.update(cx,|session,cx| {
                if matches!(action,"add"|"subtract") {
                    session.operation=if action=="add" {masks::CustomMaskOperation::Add} else {masks::CustomMaskOperation::Subtract};
                    session.tool=masks::MaskTool::Brush;session.state.selected_component=None;
                    session.draft=None;session.picking=false;session.selection_changed(cx);return;
                }
                session.edit(cx,|state|match action {
                    "delete"=>state.delete(),
                    "copy"=>state.duplicate(),
                    "copy-invert"=>state.duplicate_inverted(),
                    "invert"=>{let slot=state.selected_slot.ok_or("请先选择蒙版")?;state.document.slots[slot].invert=!state.document.slots[slot].invert;Ok(masks::MaskAction::Edit)},
                    "overlay"=>{state.overlay=!state.overlay;Ok(masks::MaskAction::Edit)},
                    _=>Err("未知蒙版操作".into()),
                });
            });return;
        }
        let local=self.local_tone.read(cx);let mask=local.selected_mask();let semantic=local.selected_semantic();
        if action=="overlay" {
            self.local_tone.update(cx,|panel,cx|panel.toggle_overlay(cx));return;
        }
        if action=="delete" {
            self.entities.editor.update(cx,|editor,cx|{Self::clear_mask_record(editor,mask*17+semantic);
                editor.mask_overlay=None;editor.mask_overlay_enabled=false;editor.mask_hover=None;cx.notify();});
            let editor=self.entities.editor.clone();
            self.entities.project.update(cx,|project,cx|{if let Some(index)=project.current {project.sync_from_editor_named(index,editor.read(cx),Some("删除蒙版"));}cx.notify();});
            let editor=self.entities.editor.read(cx);let _=self.bridge.restore_editor(editor.params,&editor.curves,&editor.local_curves);return;
        }
        if !matches!(self.entities.render.read(cx).analysis_status,AnalysisStatus::Ready {..}) {return;}
        let name=format!("{} · {}",panels::local_tone::MASKS[mask],SEMANTICS[semantic]);
        let remove_source=!matches!(action,"copy"|"copy-invert");
        self.activate_mask_editor(InspectorTab::CustomMasks,cx);
        self.mask_session.update(cx,|session,cx|{
            session.operation=if action=="subtract" {masks::CustomMaskOperation::Subtract} else {masks::CustomMaskOperation::Add};
            session.tool=masks::MaskTool::Brush;
            session.edit(cx,|state|{
                state.create()?;let slot=state.selected_slot.ok_or("未创建蒙版")?;
                state.names[slot]=format!("{name}{}",if remove_source {""} else {" 副本"});
                state.add(masks::CustomMaskComponent {operation:masks::CustomMaskOperation::Add,
                    geometry:masks::CustomMaskGeometry::Semantic {mask:mask as u8,semantic:semantic as u8}})?;
                state.document.slots[slot].invert=matches!(action,"invert"|"copy-invert");
                state.selected_component=None;state.overlay=true;
                Ok(masks::MaskAction::TransferRecord {from:(mask*17+semantic) as u8,to:102+slot as u8,remove_source})
            });
        });
    }

    fn activate_mask_editor(&mut self,tab:InspectorTab,cx:&mut Context<Self>) {
        self.finish_crop_if_open(cx);
        let params=self.entities.editor.read(cx).params;
        let _=self.bridge.visualize_remove(None,params);
        self.remove_session.update(cx,|s,cx|{s.tool.visualize_spots=false;cx.notify();});
        self.canvas.update(cx,|canvas,cx| {
            canvas.set_crop_tool(None,cx);canvas.set_remove_canvas(None,cx);
            canvas.set_mask_canvas((tab==InspectorTab::CustomMasks).then_some(self.mask_canvas.clone()),cx);
        });
        self.local_tone.update(cx,|panel,cx|panel.set_hover_target(None,cx));
        self.entities.editor.update(cx,|editor,cx| {
            editor.set_tool(AppMode::AiRetouch,Some(tab));
            editor.mask_hover=None;editor.mask_overlay=None;editor.mask_overlay_enabled=false;cx.notify();
        });
        self.mask_panel_open=true;
        if tab==InspectorTab::CustomMasks {
            self.refresh_custom_overlay(self.mask_session.read(cx).state.diagnostic_slot(),cx);
        } else {
            let local=self.local_tone.read(cx);
            let _=self.bridge.refresh_local_overlay(local.selected_mask() as u8,local.selected_semantic() as u8);
        }
        cx.notify();
    }

    fn tool_strip(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let mode = self.entities.editor.read(cx).mode;
        let tab = self.entities.editor.read(cx).inspector_tab;
        div()
            .id("editor-tool-strip")
            .w(px(44.0))
            .h_full()
            .flex_shrink_0()
            .flex()
            .flex_col()
            .items_center()
            .pt_3()
            .gap_3()
            .bg(rgb(theme::PANEL_BG))
            .border_l_1()
            .border_color(rgb(theme::HAIRLINE))
            .children(
                [
                    (
                        "tool-develop",
                        IconName::Settings2,
                        "编辑",
                        AppMode::Develop,
                        InspectorTab::Adjust,
                    ),
                    (
                        "tool-crop",
                        IconName::Frame,
                        "裁剪与旋转",
                        AppMode::Develop,
                        InspectorTab::Crop,
                    ),
                    (
                        "tool-local",
                        IconName::Eye,
                        "蒙版",
                        AppMode::AiRetouch,
                        InspectorTab::LocalTone,
                    ),
                    (
                        "tool-portrait",
                        IconName::User,
                        "AI 人像",
                        AppMode::AiRetouch,
                        InspectorTab::Portrait,
                    ),
                    (
                        "tool-history",
                        IconName::Undo,
                        "历史记录",
                        AppMode::Develop,
                        InspectorTab::History,
                    ),
                    (
                        "tool-remove",
                        IconName::Settings2,
                        "移除",
                        AppMode::Develop,
                        InspectorTab::Remove,
                    ),
                ]
                .into_iter()
                .map(|(id, icon, label, target_mode, target_tab)| {
                    icon_button(id, icon, label)
                        .bg(rgb(if mode == target_mode && (tab == target_tab ||
                            (target_tab==InspectorTab::LocalTone && tab==InspectorTab::CustomMasks)) {
                            theme::ACCENT
                        } else {
                            theme::PANEL_BG
                        }))
                        .text_color(rgb(if mode==target_mode && (tab==target_tab ||
                            (target_tab==InspectorTab::LocalTone && tab==InspectorTab::CustomMasks)) {theme::ON_ACCENT} else {theme::TEXT_PRIMARY}))
                        .on_click(cx.listener(move |view, _, window, cx| {
                            view.editor_panels[1] = true;
                            if target_tab == InspectorTab::LocalTone {
                                let current=view.entities.editor.read(cx).inspector_tab;
                                view.activate_mask_editor(if current==InspectorTab::CustomMasks {current} else {target_tab},cx);
                                view.mask_focus.focus(window,cx);
                                return;
                            }
                            if target_tab == InspectorTab::Crop {
                                view.open_crop(cx);
                                return;
                            }
                            view.finish_crop_if_open(cx);
                            if target_tab!=InspectorTab::Remove {
                                let params=view.entities.editor.read(cx).params;
                                let _=view.bridge.visualize_remove(None,params);
                                view.remove_session.update(cx,|s,cx| { s.tool.visualize_spots=false; cx.notify(); });
                            }
                            view.canvas.update(cx, |v, cx| v.set_crop_tool(None, cx));
                            view.canvas.update(cx, |v, cx| {
                                v.set_remove_canvas(
                                    (target_tab == InspectorTab::Remove)
                                        .then_some(view.remove_canvas.clone()),
                                    cx,
                                )
                            });
                            view.canvas.update(cx,|v,cx|v.set_mask_canvas(
                                (target_tab==InspectorTab::CustomMasks).then_some(view.mask_canvas.clone()),cx));
                            view.entities.editor.update(cx, |editor, cx| {
                                editor.set_tool(target_mode, Some(target_tab));
                                cx.notify();
                            });
                            if target_tab==InspectorTab::CustomMasks {
                                let slot=view.mask_session.read(cx).state.diagnostic_slot();
                                view.refresh_custom_overlay(slot,cx);
                            } else if target_tab==InspectorTab::LocalTone {
                                let local=view.local_tone.read(cx);
                                let _=view.bridge.refresh_local_overlay(local.selected_mask() as u8,local.selected_semantic() as u8);
                            }
                            view.mask_panel_open = target_tab == InspectorTab::LocalTone;
                            cx.notify();
                        }))
                }),
            )
    }

    fn inspector(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let editor = self.entities.editor.read(cx);
        let mode = editor.mode;
        let tab = editor.inspector_tab;
        let ready = matches!(
            self.entities.render.read(cx).engine_status,
            EngineStatus::Ready
        );
        let body = if !ready {
            div()
                .p_3()
                .text_sm()
                .text_color(rgb(theme::TEXT_SECONDARY))
                .child(match self.entities.render.read(cx).engine_status {
                    EngineStatus::Loading => "正在加载照片…",
                    EngineStatus::WorkerDown(_) => "渲染器不可用",
                    _ => "尚未打开照片",
                })
                .into_any_element()
        } else if tab == InspectorTab::Crop {
            self.crop.clone().into_any_element()
        } else if tab == InspectorTab::History {
            self.history.clone().into_any_element()
        } else if tab == InspectorTab::Remove {
            self.remove.clone().into_any_element()
        } else if matches!(tab,InspectorTab::LocalTone|InspectorTab::CustomMasks) {
            div().h_full().min_h_0().flex().flex_col()
                .child(div().p_2().flex_shrink_0().child(Button::new("open-unified-masks").primary().w_full().label("蒙版列表")
                    .on_click(cx.listener(|view,_,window,cx|{view.mask_panel_open=true;view.mask_focus.focus(window,cx);cx.notify();}))))
                .child(if tab==InspectorTab::CustomMasks {
                    div().id("mask-configuration-scroll").flex_1().min_h_0().overflow_y_scroll().flex().flex_col()
                        .child(self.custom_masks.clone())
                        .children(self.mask_record.map(|_|div().p_3().flex_shrink_0().flex().flex_col().gap_2()
                            .child("局部调整").children(self.mask_rows.iter().cloned())))
                        .into_any_element()
                } else {
                    div().flex_1().min_h_0().child(self.local_tone.clone()).into_any_element()
                })
                .into_any_element()
        } else if mode == AppMode::Develop {
            self.adjustment.clone().into_any_element()
        } else {
            self.portrait.clone().into_any_element()
        };
        let quality = self.canvas.read(cx).preview_quality(cx);
        div()
            .id("inspector")
            .w(px(theme::RIGHT_W))
            .h_full()
            .flex_shrink_0()
            .flex()
            .flex_col()
            .bg(rgb(theme::PANEL_BG))
            .border_l_1()
            .border_color(rgb(0x101010))
            .child(
                div()
                    .h(px(29.0))
                    .flex_shrink_0()
                    .px_3()
                    .flex()
                    .items_center()
                    .justify_between()
                    .text_size(px(12.0))
                    .child("直方图")
                    .child(div().text_color(rgb(theme::TEXT_SECONDARY)).child("RGB")),
            )
            .child(
                div()
                    .h(px(122.0))
                    .px_3()
                    .pb_2()
                    .flex_shrink_0()
                    .child(self.histogram.clone()),
            )
            .child(div().flex_1().min_h_0().overflow_hidden().child(body))
            .child(
                div()
                    .h(px(44.0))
                    .flex_shrink_0()
                    .px_3()
                    .flex()
                    .items_center()
                    .justify_between()
                    .border_t_1()
                    .border_color(rgb(theme::HAIRLINE))
                    .child(
                        div()
                            .text_xs()
                            .min_w_0()
                            .truncate()
                            .text_color(rgb(theme::TEXT_SECONDARY))
                            .child(quality.unwrap_or_else(|| "—".into())),
                    )
                    .child(
                        Button::new("photo-reset")
                            .small()
                            .flex_shrink_0()
                            .label("复位照片")
                            .disabled(!ready)
                            .on_click(cx.listener(|view, _, _, cx| view.reset_photo(cx))),
                    ),
            )
    }

    fn reset_photo(&self, cx: &mut Context<Self>) {
        let defaults = pm_engine::AdjustParams::default();
        let curves = std::array::from_fn(|_| vec![(0.0, 0.0), (1.0, 1.0)]);
        self.entities.editor.update(cx, |s, cx| {
            s.params = defaults;
            s.curves = curves.clone();
            s.local_curves.clear();
            s.mask_overlay_enabled = false;
            cx.notify();
        });
        let _ = self
            .bridge
            .restore_editor(defaults, &curves, &Default::default());
        let _ = self.bridge.refresh_geometry(defaults);
        self.entities.project.update(cx, |s, cx| {
            if let Some(i) = s.current {
                s.sync_from_editor(i, self.entities.editor.read(cx));
                cx.notify();
            }
        });
    }

    fn top_bar(
        &self,
        title: String,
        left_toggle: bool,
        right_toggle: bool,
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        let mode = self.entities.editor.read(cx).mode;
        let left_open = if mode == AppMode::Library {
            self.library_sidebar
        } else {
            self.editor_panels[0]
        };
        div()
            .h(px(36.0))
            .flex_shrink_0()
            .px_2()
            .flex()
            .items_center()
            .gap_2()
            .bg(rgb(theme::RAISED_BG))
            .children(left_toggle.then(|| {
                icon_button(
                    "left-toggle",
                    if left_open {
                        IconName::PanelLeftClose
                    } else {
                        IconName::PanelLeftOpen
                    },
                    "切换左侧面板",
                )
                .on_click(cx.listener(move |v, _, _, cx| {
                    if mode == AppMode::Library {
                        v.library_sidebar = !v.library_sidebar;
                    } else {
                        v.editor_panels[0] = !v.editor_panels[0];
                    }
                    cx.notify();
                }))
            }))
            .child(
                div()
                    .flex_1()
                    .min_w_0()
                    .truncate()
                    .text_size(px(11.0))
                    .text_color(rgb(theme::TEXT_SECONDARY))
                    .child(title),
            )
            .children(right_toggle.then(|| {
                icon_button(
                    "right-toggle",
                    if self.editor_panels[1] {
                        IconName::PanelRightClose
                    } else {
                        IconName::PanelRightOpen
                    },
                    "切换右侧面板",
                )
                .on_click(cx.listener(|v, _, _, cx| {
                    v.editor_panels[1] = !v.editor_panels[1];
                    cx.notify();
                }))
            }))
    }

    /// Image toolbar for the editing workspaces.
    fn image_toolbar(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let canvas = self.canvas.clone();
        let project = self.entities.project.read(cx);
        let count = project.store.as_ref().map_or(0, |p| p.photos.len());
        let current = project.current.map_or(0, |i| i + 1);
        let ready = matches!(
            self.entities.render.read(cx).engine_status,
            EngineStatus::Ready
        );
        let fitted = self.canvas.read(cx).is_fit();
        let zoom_percent=self.canvas.read(cx).zoom_percent(cx);
        div()
            .h(px(theme::TOOLBAR_H))
            .flex_shrink_0()
            .px_2()
            .flex()
            .items_center()
            .gap_2()
            .bg(rgb(theme::RAISED_BG))
            .child(
                icon_button("view-grid", IconName::LayoutDashboard, "返回图库")
                    .on_click(cx.listener(|v, _, _, cx| v.switch_mode(AppMode::Library, cx))),
            )
            .child(
                self.canvas
                    .read(cx)
                    .compare_button(self.canvas.clone(), ready),
            )
            .child(div().flex_1())
            .child(
                div()
                    .text_xs()
                    .text_color(rgb(theme::TEXT_SECONDARY))
                    .child(if count == 0 {
                        "无照片".to_string()
                    } else {
                        format!("{current} / {count}")
                    }),
            )
            .children(
                [
                    ("previous-photo", IconName::ChevronLeft, -1isize),
                    ("next-photo", IconName::ChevronRight, 1),
                ]
                .into_iter()
                .map(|(id, icon, delta)| {
                    let film = self.filmstrip.clone();
                    let next = if delta < 0 {
                        current.saturating_sub(2)
                    } else {
                        current
                    };
                    icon_button(id, icon, if delta < 0 { "上一张" } else { "下一张" })
                        .disabled(
                            count == 0
                                || (delta < 0 && current <= 1)
                                || (delta > 0 && current >= count),
                        )
                        .on_click(move |_, _, cx| film.update(cx, |v, cx| v.activate(next, cx)))
                }),
            )
            .child(
                Button::new("fit-photo")
                    .ghost()
                    .small()
                    .label("适合")
                    .disabled(!ready)
                    .bg(rgb(if fitted && ready {
                        theme::RAISED_BORDER
                    } else {
                        theme::RAISED_BG
                    }))
                    .on_click(move |_, _, cx| canvas.update(cx, |v, cx| v.fit(cx))),
            )
            .child(
                Button::new("actual-photo")
                    .ghost()
                    .small()
                    .label("100%")
                    .tooltip("按原图尺寸放大当前预览帧")
                    .disabled(!ready)
                    .bg(rgb(if ready && zoom_percent.is_some_and(|value|(value-100.0).abs()<0.5) {
                        theme::RAISED_BORDER
                    } else {
                        theme::RAISED_BG
                    }))
                    .on_click(cx.listener(|v, _, window, cx| {
                        v.canvas.update(cx, |v, cx| v.actual_size(window, cx))
                    })),
            )
            .child(div().id("photo-zoom-percent").min_w(px(62.0)).text_sm()
                .text_color(rgb(theme::TEXT_PRIMARY)).child(zoom_percent.map_or("—".into(),|value|format!("{value:.0}%"))))
    }

    fn filmstrip_bar(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let count = self
            .entities
            .project
            .read(cx)
            .store
            .as_ref()
            .map_or(0, |p| p.photos.len());
        let open = self.editor_panels[2];
        div()
            .h(px(if open {
                theme::FILM_H
            } else {
                theme::FILM_HEADER_H
            }))
            .flex_shrink_0()
            .flex()
            .flex_col()
            .bg(rgb(theme::PANEL_BG))
            .child(
                div()
                    .h(px(theme::FILM_HEADER_H))
                    .flex_shrink_0()
                    .flex()
                    .items_center()
                    .gap_2()
                    .px_3()
                    .border_t_1()
                    .border_color(rgb(0x101010))
                    .child(
                        icon_button(
                            "film-toggle",
                            if open {
                                IconName::ChevronDown
                            } else {
                                IconName::ChevronUp
                            },
                            "切换胶片带",
                        )
                        .on_click(cx.listener(|v, _, _, cx| {
                            v.editor_panels[2] = !v.editor_panels[2];
                            cx.notify();
                        })),
                    )
                    .child(Icon::new(IconName::FolderOpen).size(px(14.0)))
                    .child(
                        div()
                            .text_xs()
                            .text_color(rgb(theme::TEXT_SECONDARY))
                            .child(format!("{} · {} 张照片", self.project_name(cx), count)),
                    )
                    .child(div().flex_1())
                    .child(
                        div()
                            .text_xs()
                            .text_color(rgb(theme::TEXT_SECONDARY))
                            .child(self.file_name(cx)),
                    ),
            )
            .children(open.then(|| div().flex_1().min_h_0().child(self.filmstrip.clone())))
    }

    fn library_workspace(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let error = self.gallery.read(cx).error();
        div()
            .flex_1()
            .min_h_0()
            .flex()
            .children(self.library_sidebar.then(|| self.library_panel(cx)))
            .child(
                div()
                    .flex_1()
                    .min_w_0()
                    .min_h_0()
                    .flex()
                    .flex_col()
                    .child(self.top_bar(
                        format!(
                            "图库 · {} 个工程",
                            self.entities.project.read(cx).summaries.len()
                        ),
                        true,
                        false,
                        cx,
                    ))
                    .children(error.map(|message| {
                        div()
                            .px_5()
                            .py_2()
                            .text_sm()
                            .text_color(rgb(theme::HISTO_R))
                            .bg(rgb(theme::RAISED_BG))
                            .child(message)
                    }))
                    .child(
                        div()
                            .flex_1()
                            .min_h_0()
                            .flex()
                            .flex_col()
                            .child(self.gallery.clone()),
                    ),
            )
    }

    fn mask_floating_panel(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let (selected_mask, selected_semantic, created) = {
            let local = self.local_tone.read(cx);
            let created = (0..6)
                .flat_map(|mask| (0..SEMANTICS.len()).map(move |semantic| (mask, semantic)))
                .filter(|(mask, semantic)| local.target_exists(*mask, *semantic, cx))
                .collect::<Vec<_>>();
            (local.selected_mask(), local.selected_semantic(), created)
        };
        let custom_selected=self.entities.editor.read(cx).inspector_tab==InspectorTab::CustomMasks;
        let custom_state=&self.mask_session.read(cx).state;
        let custom_entries=custom_state.active.iter().enumerate().filter(|(_,active)|**active)
            .map(|(slot,_)|(slot,custom_state.names[slot].clone(),custom_state.selected_slot==Some(slot))).collect::<Vec<_>>();
        let created_count = created.len()+custom_entries.len();
        let local = self.local_tone.clone();
        let close_local = local.clone();
        let close = cx.listener(move |view, _, _, cx| {
            view.mask_panel_open = false;
            close_local.update(cx, |panel, cx| panel.set_hover_target(None, cx));
            cx.notify();
        });
        let rows = created
            .into_iter()
            .enumerate()
            .map(|(index, (mask, semantic))| {
                let hover_local = local.clone();
                let leave_local = local.clone();
                let active = !custom_selected && selected_mask == mask && selected_semantic == semantic;
                let scope = if mask == 0 {
                    "所有人".to_string()
                } else if mask == 1 {
                    "背景".to_string()
                } else {
                    format!("人物 {}", mask - 1)
                };
                let label = format!("{}{} · {}",if active {"✓ "} else {""},scope,SEMANTICS[semantic]);
                div().flex().items_center().child(Button::new(("floating-created-mask", index))
                    .ghost()
                    .flex_1()
                    .h(px(34.0))
                    .justify_start()
                    .px_2()
                    .bg(rgb(if active {
                        theme::ACCENT
                    } else {
                        theme::PANEL_BG
                    }))
                    .text_color(rgb(if active {
                        theme::ON_ACCENT
                    } else {
                        theme::TEXT_SECONDARY
                    }))
                    .label(label)
                    .on_click(cx.listener(move |view,_,_,cx| {
                        view.activate_mask_editor(InspectorTab::LocalTone,cx);
                        view.entities.editor.update(cx,|editor,cx|{editor.mask_overlay_enabled=true;cx.notify();});
                        view.local_tone.update(cx,|panel,cx|panel.select_mask(mask,semantic,cx));
                    }))
                    .on_hover(move |hovered, _, cx| {
                        if *hovered {
                            hover_local.update(cx, |panel, cx| {
                                panel.set_hover_target(Some((mask, semantic)), cx)
                            });
                        } else {
                            leave_local.update(cx, |panel, cx| panel.set_hover_target(None, cx));
                        }
                    }))
                    .child(self.mask_row_menu(index,Some((mask,semantic)),None,cx))
            }).collect::<Vec<_>>();
        let custom_rows=custom_entries.into_iter().map(|(slot,name,selected)| {
            let active=custom_selected && selected;
            div().flex().items_center().child(Button::new(("floating-custom-mask",slot)).ghost().flex_1().h(px(34.0)).justify_start().px_2()
                .bg(rgb(if active {theme::ACCENT} else {theme::PANEL_BG}))
                .text_color(rgb(if active {theme::ON_ACCENT} else {theme::TEXT_PRIMARY}))
                .label(format!("{}{name}",if active {"✓ "} else {""}))
                .on_click(cx.listener(move |view,_,_,cx| {
                    view.activate_mask_editor(InspectorTab::CustomMasks,cx);
                    view.mask_session.update(cx,|s,cx|{s.select(slot,None,cx);s.edit(cx,|state|{state.overlay=true;Ok(masks::MaskAction::Edit)});});
                })))
                .child(self.mask_row_menu(102+slot,None,Some(slot),cx))
        }).collect::<Vec<_>>();
        div()
            .id("masks-floating-panel")
            .absolute()
            .top(px(38.0))
            .right(if self.editor_panels[1] {
                px(theme::RIGHT_W + 44.0 + 12.0)
            } else {
                px(44.0 + 12.0)
            })
            .w(px(300.0))
            .h(px(360.0))
            .flex()
            .flex_col()
            .bg(rgb(theme::PANEL_BG))
            .border_1()
            .border_color(rgb(theme::ACCENT))
            .shadow_lg()
            .child(
                div()
                    .h(px(42.0))
                    .flex_shrink_0()
                    .px_3()
                    .flex()
                    .items_center()
                    .border_b_1()
                    .border_color(rgb(theme::HAIRLINE))
                    .child(
                        div()
                            .flex_1()
                            .flex()
                            .items_center()
                            .gap_2()
                            .child(div().text_sm().child("蒙版列表"))
                            .child(
                                div()
                                    .px_1p5()
                                    .py_0p5()
                                    .rounded(px(3.0))
                                    .bg(rgb(theme::RAISED_BG))
                                    .text_xs()
                                    .text_color(rgb(theme::TEXT_SECONDARY))
                                    .child(format!("{created_count} 个蒙版")),
                            ),
                    )
                    .child(
                        Button::new("masks-floating-close")
                            .ghost()
                            .small()
                            .label("×")
                            .tooltip("关闭蒙版面板")
                            .on_click(close),
                    ),
            )
            .child(
                div()
                    .id("masks-scroll")
                    .flex_1()
                    .min_h_0()
                    .overflow_y_scroll()
                    .px_2()
                    .children(rows)
                    .children(custom_rows)
                    .children((created_count==0).then(||div().py_1().text_xs().text_color(rgb(theme::TEXT_SECONDARY)).child("暂无蒙版"))),
            )
            .focus_trap("unified-mask-focus",&self.mask_focus)
    }

    fn mask_row_menu(&self,id:usize,ai:Option<(usize,usize)>,slot:Option<usize>,cx:&mut Context<Self>)->impl IntoElement {
        let view=cx.entity();
        Button::new(("mask-row-actions",id)).ghost().small().label("⋯").tooltip("编辑蒙版")
            .disabled(self.mask_pending)
            .dropdown_menu(move |mut menu,_,_|{
                for (action,label) in [("overlay","显示 / 隐藏蒙版范围"),("add","添加区域"),("subtract","减少区域"),
                    ("copy","复制蒙版"),("copy-invert","复制并反转蒙版"),("invert","反转蒙版"),("delete","删除蒙版")] {
                    let view=view.clone();menu=menu.item(PopupMenuItem::new(label).on_click(move |_,_,cx|view.update(cx,|view,cx|{
                        if let Some((mask,semantic))=ai {
                            view.activate_mask_editor(InspectorTab::LocalTone,cx);
                            view.local_tone.update(cx,|panel,cx|panel.select_mask(mask,semantic,cx));
                        } else if let Some(slot)=slot {
                            view.activate_mask_editor(InspectorTab::CustomMasks,cx);
                            view.mask_session.update(cx,|session,cx|session.select(slot,None,cx));
                        }
                        view.edit_selected_mask(action,cx);
                    })));
                }
                menu
            })
    }

    fn editor_workspace(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let error = self.gallery.read(cx).error();
        div()
            .relative()
            .flex_1()
            .min_h_0()
            .flex()
            .flex_col()
            .child(
                div()
                    .flex_1()
                    .min_h_0()
                    .flex()
                    .children(self.editor_panels[0].then(|| self.editor_left_panel(cx)))
                    .child(
                        div()
                            .flex_1()
                            .min_w_0()
                            .min_h_0()
                            .flex()
                            .flex_col()
                            .child(self.top_bar(
                                format!("{} / {}", self.project_name(cx), self.file_name(cx)),
                                true,
                                true,
                                cx,
                            ))
                            .children(error.map(|message| {
                                div()
                                    .px_3()
                                    .py_1()
                                    .text_xs()
                                    .text_color(rgb(theme::HISTO_R))
                                    .bg(rgb(theme::RAISED_BG))
                                    .child(message)
                            }))
                            .child(
                                div()
                                    .flex_1()
                                    .min_h_0()
                                    .flex()
                                    .flex_col()
                                    .child(self.canvas.clone()),
                            )
                            .child(self.image_toolbar(cx)),
                    )
                    .children(self.editor_panels[1].then(|| self.inspector(cx)))
                    .child(self.tool_strip(cx)),
            )
            .child(self.filmstrip_bar(cx))
            .children(self.mask_panel_open.then(|| self.mask_floating_panel(cx)))
    }

    fn export_workspace(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let content = div().child(section(
            "projects-section",
            "选择要导出的工程",
            true,
            self.project_list(cx),
            |_, _, _| {},
        ));
        div()
            .flex_1()
            .min_h_0()
            .flex()
            .child(self.side_panel("export-panel", content, None::<Div>))
            .child(
                div()
                    .flex_1()
                    .min_w_0()
                    .min_h_0()
                    .flex()
                    .flex_col()
                    .child(self.top_bar("导出".into(), false, false, cx))
                    .child(
                        div()
                            .flex_1()
                            .min_h_0()
                            .flex()
                            .flex_col()
                            .child(self.export.clone()),
                    ),
            )
    }
}

fn summary_has_photos(entities: &AppEntities, path: Option<&PathBuf>, cx: &App) -> bool {
    path.is_some_and(|path| {
        entities
            .project
            .read(cx)
            .summaries
            .iter()
            .any(|s| &s.path == path && s.photo_count > 0)
    })
}

impl Render for PixelMaster {
    fn render(&mut self, _: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let gallery = self.gallery.clone();
        let canvas = self.canvas.clone();
        let mode = self.entities.editor.read(cx).mode;
        let workspace = match mode {
            AppMode::Library => self.library_workspace(cx).into_any_element(),
            AppMode::Export => self.export_workspace(cx).into_any_element(),
            _ => self.editor_workspace(cx).into_any_element(),
        };
        let root = div()
            .id("pixelmaster-root")
            .size_full()
            .flex()
            .flex_col()
            .text_color(rgb(theme::TEXT_PRIMARY))
            .bg(rgb(theme::APP_BG))
            .on_key_up(move |event, _, cx| {
                if matches!(event.keystroke.key.as_str(), "\\" | "backslash") {
                    canvas.update(cx, |v, cx| v.compare_end(cx));
                }
            });
        // Dropping files anywhere in the editors adds to the edited project; the
        // library routes drops through its own selection-aware handler.
        let root = if mode == AppMode::Library {
            root
        } else {
            let target = self.loaded_project(cx);
            root.on_drop::<ExternalPaths>(move |paths, _, cx| {
                if target.is_some() {
                    gallery.update(cx, |v, cx| v.import_paths(paths.paths().to_vec(), cx))
                }
            })
        };
        root.child(self.header(cx)).child(workspace)
    }
}

struct DiagnosticLogger;
impl log::Log for DiagnosticLogger {
    fn enabled(&self, m: &log::Metadata<'_>) -> bool {
        m.level() <= log::Level::Warn
    }
    fn log(&self, r: &log::Record<'_>) {
        if self.enabled(r.metadata()) {
            eprintln!("[{}] {}: {}", r.level(), r.target(), r.args());
        }
    }
    fn flush(&self) {}
}

fn main() {
    static LOGGER: DiagnosticLogger = DiagnosticLogger;
    let _ = log::set_logger(&LOGGER);
    log::set_max_level(log::LevelFilter::Warn);
    let mut args = env::args().skip(1);
    let mut positional = None;
    let mut grab_path = None;
    while let Some(arg) = args.next() {
        if arg == "--grab" {
            grab_path = args.next().map(PathBuf::from);
        } else if positional.is_none() {
            positional = Some(arg);
        }
    }
    let source_path = positional.map(|path| {
        let path = PathBuf::from(path);
        if path.exists() {
            path
        } else {
            env::current_dir().unwrap_or_default().join("..").join(path)
        }
    });
    gpui_kit::application()
        .with_assets(gpui_kit::assets::Assets)
        .run(move |cx| {
            gpui_kit::init(cx);
            Theme::change(ThemeMode::Dark, None, cx);
            theme::install_component_theme(cx);
            cx.spawn(async move |cx| {
                cx.open_window(
                    WindowOptions {
                        window_bounds: Some(WindowBounds::Windowed(Bounds {
                            origin: point(px(0.0), px(0.0)),
                            size: size(px(1440.0), px(900.0)),
                        })),
                        window_min_size: Some(size(px(1440.0), px(900.0))),
                        ..Default::default()
                    },
                    |window, cx| {
                        window.set_window_title("PixelMaster");
                        let project = cx.new(|_| ProjectState::default());
                        let editor = cx.new(|_| EditorState::default());
                        if source_path.is_some() {
                            editor.update(cx, |s, _| s.set_mode(AppMode::Develop));
                        }
                        let render = cx.new(|_| RenderState::default());
                        let export = cx.new(|_| ExportState::default());
                        let entities = AppEntities {
                            project,
                            editor: editor.clone(),
                            render: render.clone(),
                            export: export.clone(),
                        };
                        let saves = entities.project.read(cx).save_debouncer.clone();
                        window.on_window_should_close(cx, move |window, cx| {
                            if std::env::var_os("PM_UI_TRACE").is_some() {
                                eprintln!("[pixelmaster] window close requested");
                            }
                            if let Err(error) = saves.flush() {
                                window.push_notification(
                                    (
                                        gpui_kit::component::notification::NotificationType::Error,
                                        format!("保存失败，窗口未关闭：{error:#}"),
                                    ),
                                    cx,
                                );
                                false
                            } else {
                                true
                            }
                        });
                        let mut bridge = RenderBridge::new();
                        bridge.start_event_pump(
                            entities.project.clone(),
                            render,
                            editor.clone(),
                            export,
                            cx,
                            grab_path.clone(),
                        );
                        let bridge = Arc::new(bridge);
                        let app = cx.new(|cx| PixelMaster::new(cx, entities, bridge.clone()));
                        if let Some(path) = source_path.clone() {
                            if let Err(error) = bridge.load_source(path) {
                                eprintln!("[pixelmaster] load request failed: {error}");
                            } else if let Err(error) =
                                bridge.submit_render(pm_engine::AdjustParams::default(), 1536, 1024)
                            {
                                eprintln!("[pixelmaster] initial render request failed: {error}");
                            }
                        }
                        cx.new(|cx| Root::new(app, window, cx))
                    },
                )
                .expect("failed to open PixelMaster window");
            })
            .detach();
        });
}
