use super::*;
use super::activity::ActivityTaskGuard;

/// A preliminary frame is part of the same numbered request. Its final reply
/// (including cancellation) releases all of the request's UI state at once.
pub(super) struct PreviewTask {
    seq: u64,
    target: Target,
    topology: u64,
    started: Instant,
    cancelled: bool,
    preliminary: bool,
}

impl PreviewTask {
    fn matches(&self, seq: u64, target: Target) -> bool {
        self.seq == seq && self.target == target
    }

    pub(super) fn elapsed(&self) -> Duration {
        self.started.elapsed()
    }
}

impl PhotoSession {
    pub(super) fn ai_preview_pending(&self) -> bool {
        self.requested.as_ref().is_some_and(|task| task.preliminary)
    }

    pub(super) fn cancel_preview(&mut self, worker: &Worker) {
        if let Some(task) = self.requested.as_mut().filter(|task| !task.cancelled) {
            worker.cancel_render(task.seq);
            task.cancelled = true;
        }
    }

    fn finish_preview(&mut self, seq: u64, target: Target) -> Option<PreviewTask> {
        self.requested.take_if(|task| task.matches(seq, target))
    }

    pub(super) fn analysis_pending(&self) -> bool {
        self.analysis_task.as_ref().is_some_and(|task| !task.is_cancelled())
    }

    pub(super) fn start_analysis(
        &mut self,
        worker: &Worker,
        force: bool,
        interest: pm_sdk::CancellationToken,
    ) -> Result<()> {
        worker.analyze(self.source, force, interest.clone())?;
        self.analysis_task = Some(ActivityTaskGuard::new(interest));
        self.tools.local_masks_pending = true;
        self.ai_remove.analysis_pending = true;
        Ok(())
    }

    fn finish_analysis(&mut self) {
        if let Some(task) = self.analysis_task.take() {
            task.complete();
        }
        self.tools.local_masks_pending = false;
        self.ai_remove.analysis_pending = false;
    }

    fn accept_pending_analysis(&mut self, ctx: &egui::Context) {
        if let Some(frame) = self.pending_frame_analysis.take() {
            self.accept_analysis(ctx, &frame);
        }
    }

    pub(super) fn leave_portrait(&mut self, ctx: &egui::Context) {
        self.local_opened = None;
        self.masks.leave_local();
        // Stop blocking the current view, but keep same-photo recognition alive.
        self.tools.local_masks_pending = false;
        self.accept_pending_analysis(ctx);
    }

    fn advance_analysis(&mut self, id: u64) {
        self.analysis_rev = id;
        self.canvas.invalidate_comparison();
        self.overlay_rev += 1;
        self.overlay_fingerprint = None;
        self.overlay_cache.clear();
        self.overlay_requested = None;
        self.overlay_shown = None;
        self.canvas.set_overlay(None);
        self.masks.invalidate_projection();
    }

    fn accept_analysis(
        &mut self,
        ctx: &egui::Context,
        (id, summary, snapshot): &render::InstalledAnalysis,
    ) {
        if *id > self.analysis_rev {
            self.advance_analysis(*id);
        }
        self.masks.set_analysis(Ok(summary.clone()));
        self.masks
            .set_person_previews(ctx, &snapshot.person_previews);
    }
}

/// Active AI retouch stage-topology signature: hashes WHICH retouch stages are active
/// (plus crop/geometry/lens/local-mask presence) while ignoring continuous slider degree
/// magnitudes so dragging a slider (e.g. EyeBag 1 -> 80) doesn't repeatedly kill & restart
/// degree-independent neural detection.
fn active_stage_topology(photo: &PhotoEntry) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    let active_beauty = crate::beauty::is_active(&photo.params);
    active_beauty.hash(&mut h);
    if active_beauty {
        for eff in crate::beauty::active_models(&photo.params) {
            eff.key.hash(&mut h);
        }
        photo.params.active_face.to_bits().hash(&mut h);
        (photo.params.role_beauty_enabled > 0.5).hash(&mut h);
        photo.params.active_role_filter.hash(&mut h);
        photo.params.face_role_overrides.hash(&mut h);
        (photo.params.makeup_protect > 0.5).hash(&mut h);
        (photo.params.retouch_beard_protect > 0.5).hash(&mut h);
    }
    if let Ok(bytes) = serde_json::to_vec(&photo.params.crop) {
        bytes.hash(&mut h);
    }
    photo.dcp_profile_path().hash(&mut h);
    photo.global_lut_path().hash(&mut h);
    photo.color_match_ref_path().hash(&mut h);
    photo.lens_profile_override().hash(&mut h);
    photo.local_masks.is_null().hash(&mut h);
    photo.local_pro_grading().is_empty().hash(&mut h);
    h.finish()
}

fn should_defer_moving_overview(
    view_moving: bool,
    gesture: bool,
    target: Target,
    restore: bool,
    has_current_overview: bool,
) -> bool {
    // A wheel burst can cross the fit threshold repeatedly. Don't overwrite a
    // current overview with a smaller draft of exactly the same edit, while
    // always allowing zoomed region tiles (`target.region.is_some()`) to schedule.
    view_moving
        && !gesture
        && target.region.is_none()
        && !target.split
        && !restore
        && has_current_overview
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum InFlightAction {
    Keep,
    Cancel,
    WakeAfterMs(u64),
}

#[allow(clippy::too_many_arguments)]
fn evaluate_in_flight(
    in_flight: Target,
    target: Target,
    gesture: bool,
    beauty_active: bool,
    topology_matches: bool,
    can_cancel_same_photo: bool,
    already_cancelled: bool,
    elapsed: Option<Duration>,
) -> InFlightAction {
    let switched_photo = in_flight.source != target.source;
    let mode_switched = target.original != in_flight.original
        || target.split != in_flight.split
        || target.liquify_compare != in_flight.liquify_compare;
    let pure_viewport_move = !switched_photo
        && !mode_switched
        && target.edit == in_flight.edit
        && target.region != in_flight.region
        && !gesture;
    // Degree-only drag on already-active AI stages: NEVER kill the in-flight neural
    // detection every 250ms! Let it finish populating the SDK cache, then render the
    // final degree in <20ms. When `!beauty_active`, disjoint viewport regions are
    // never treated as uncancellable `same_ai_topology`.
    let same_ai_topology =
        !switched_photo && !mode_switched && beauty_active && topology_matches;
    let stale_settled = !in_flight.interactive && target != in_flight && !same_ai_topology;
    let interactive_budget = if pure_viewport_move {
        Duration::from_millis(60)
    } else {
        Duration::from_millis(250)
    };
    let stale_interactive = in_flight.interactive
        && target != in_flight
        && (mode_switched
            || (!same_ai_topology && elapsed.is_some_and(|d| d >= interactive_budget)));
    if !already_cancelled
        && (switched_photo || (can_cancel_same_photo && (stale_settled || stale_interactive)))
    {
        InFlightAction::Cancel
    } else if in_flight.interactive
        && target != in_flight
        && !already_cancelled
        && !same_ai_topology
        && can_cancel_same_photo
    {
        InFlightAction::WakeAfterMs(if pure_viewport_move { 20 } else { 50 })
    } else {
        InFlightAction::Keep
    }
}

impl Desktop {
    pub(crate) fn local_panel_presented(&mut self, at: Instant) {
        let e = &mut self.editor;
        let Some(start) = e.local_opened else { return };
        if e.adjustment != Adjustment::Local || !e.activity.is_adjust() || self.workspace.folded {
            e.local_opened = None;
            return;
        }
        let first = std::mem::take(&mut e.local_first_frame);
        let state = e.masks.analysis_status_name();
        if first || !e.tools.local_masks_pending {
            let ms = (at - start).as_secs_f64() * 1000.;
            render::mask_timing(
                e.source,
                format_args!("panel first={first} state={state} click_to_present_ms={ms:.2}"),
            );
        }
        if !e.tools.local_masks_pending {
            e.local_opened = None;
        }
    }

    pub(super) fn restore_comparison(&mut self) {
        let e = &mut self.editor;
        let target = e.target();
        if (e.restore_tools && !target.original) || e.tool_pending || e.activity.is_composing() {
            return;
        }
        if !e
            .canvas
            .displayed
            .is_some_and(|shown| shown.original != target.original)
        {
            return;
        }
        let start = e.changed_at.take().unwrap_or_else(Instant::now);
        if e.failed == Some(target) || !e.canvas.restore_comparison(target) {
            return;
        }
        e.sdk_ms = 0.;
        let (trace_id, _) = crate::trace::active_or_new("compare_restore", "texture");
        self.presented = Some((trace_id, target.source, target.edit, start));
        if self.display.trace {
            eprintln!(
                "[compare] source={} edit={} original={} path=texture",
                target.source, target.edit, target.original
            );
        }
    }

    pub(super) fn direct_preview(&mut self) {
        let e = &mut self.editor;
        if e.activity.is_composing() {
            return;
        }
        let Some(size) = e.canvas.size else {
            return;
        };
        let mut target = e.target();
        // A wheel or pan moves the view but does not make the edit approximate.
        // Reuse a settled texture or submit an exact GPU tile without the settle delay.
        if e.canvas.view_moving()
            && !e.gesture
            && !target.original
            && !target.split
            && !target.liquify_compare
            && !e.canvas.displayed.is_some_and(|shown| shown.interactive)
        {
            target.interactive = false;
        }
        if !e.restore_tools && !e.tool_pending && e.failed.is_none() && !e.gesture {
            let start = Instant::now();
            if e.canvas.restore_zoom(target) {
                let ms = start.elapsed().as_secs_f64() * 1000.;
                e.sdk_ms = ms;
                let (trace_id, _) = crate::trace::active_or_new("zoom_restore", "cache");
                self.presented = Some((
                    trace_id,
                    target.source,
                    target.edit,
                    e.changed_at.take().unwrap_or(start),
                ));
                if self.display.trace {
                    eprintln!("[view-cache] target={target:?} restore_ms={ms:.4}");
                }
                return;
            }
        }
        if self.display.fallback_only
            || e.requested.is_some()
            || e.tools.local_masks_pending
            || e.restore_tools
            || e.tool_pending
            || target.original
            || target.liquify_compare
            || target.split
            || e.failed.is_some()
            || e.canvas.displayed == Some(target)
        {
            return;
        }
        let start = e.changed_at.unwrap_or_else(Instant::now);
        let raw_photo = &self.doc.as_ref().unwrap().project.photos[e.index];
        let photo_cow = if self.workspace.inspector == workspace::InspectorTab::History {
            e.preview_photo(raw_photo)
        } else {
            std::borrow::Cow::Borrowed(raw_photo)
        };
        let photo: &PhotoEntry = &photo_cow;
        // Zoom regions with active portrait retouch may only project settled cached tiles directly;
        // pure-GPU 3D relighting and full-canvas overview L3 edits route directly to GPU when preview L2 is materialized.
        if crate::beauty::requires_portrait_retouch(&photo.params)
            && target.region.is_some()
            && (target.interactive
                || e.canvas.displayed.is_none_or(|shown| {
                    shown.source != target.source || shown.edit != target.edit || shown.interactive
                }))
        {
            return;
        }
        let cached_doc = e.cached_mask_doc(photo);
        let submit = Instant::now();
        match self
            .display
            .grade(&self.worker, photo, cached_doc.as_deref(), target, size)
        {
            Ok(Some(id)) => {
                let e = &mut self.editor;
                e.sdk_ms = submit.elapsed().as_secs_f64() * 1000.;
                e.last_e2e_ms = start.elapsed().as_secs_f64() * 1000.;
                if let Ok(extent) = target.extent(size) {
                    crate::diagnostics::record_timing(
                        "direct_gpu_grade",
                        e.sdk_ms,
                        Some((extent.width, extent.height)),
                        if target.interactive { "interactive" } else { "settled" },
                    );
                }
                let (trace_id, _) = crate::trace::active_or_new("direct_grade", "gpu");
                crate::trace::emit(
                    trace_id,
                    "direct_gpu_grade",
                    vec![
                        ("source", target.source.into()),
                        ("edit", target.edit.into()),
                        ("interactive", target.interactive.into()),
                        ("encode_submit_ms", e.sdk_ms.into()),
                        ("since_ui_ms", e.last_e2e_ms.into()),
                    ],
                );
                e.canvas.accept_direct(id, target);
                if e.liquify_commit_until_edit.is_some_and(|expected| {
                    target.edit >= expected
                        && !target.interactive
                        && !target.original
                        && !target.liquify_compare
                        && !target.split
                }) {
                    e.liquify_commit_until_edit = None;
                }
                e.changed_at = None;
                self.presented = Some((trace_id, target.source, target.edit, start));
                if self.display.trace {
                    let extent = target.extent(size).expect("validated display extent");
                    eprintln!("[direct] source={} edit={} interactive={} ev={:.2} encode_submit_ms={:.3} parameter_to_submit_ms={:.3} size={}x{}",target.source,target.edit,target.interactive,photo.params.exposure,e.sdk_ms,start.elapsed().as_secs_f64()*1000.,extent.width,extent.height);
                }
            }
            Ok(None) => (),
            Err(err) => {
                eprintln!("[preview] texture path unavailable, using composited viewport: {err:#}")
            }
        }
    }

    pub(super) fn sync_overlay(&mut self) {
        let Some(photo) = self
            .doc
            .as_ref()
            .and_then(|d| d.project.photos.get(self.editor.index))
        else {
            self.editor.overlay_shown = None;
            self.editor.canvas.set_overlay(None);
            return;
        };
        let e = &mut self.editor;
        let slot = e.desired_overlay();
        if slot.is_some() || (e.adjustment == Adjustment::Local && e.masks.handles_canvas()) {
            e.sync_overlay_revision(photo);
        }
        let Some(slot) = slot.filter(|_| !e.restore_tools) else {
            e.overlay_shown = None;
            e.canvas.set_overlay(None);
            return;
        };
        if e.overlay_shown != Some(slot) {
            e.canvas.set_overlay(None);
            e.overlay_shown = Some(slot);
        }
        if let Some(cached) = e.overlay_cache.get(&slot) {
            e.canvas.set_overlay(cached.clone());
            return;
        }
        if e.info.is_none() || e.tool_pending || e.overlay_requested.is_some() {
            return;
        }
        let key = render::OverlayKey {
            source: e.source,
            revision: e.overlay_rev,
            slot,
        };
        let cmd = render::Command::Overlay {
            key,
            photo: Box::new(render::snapshot(photo, false)),
        };
        if self.worker.submit(cmd).is_ok() {
            e.overlay_requested = Some(key);
        }
    }

    pub(super) fn schedule(&mut self, ctx: &egui::Context) {
        if self.editor.activity.is_ai_removing() {
            if let Some(spec) = self.editor.ai_remove.take_debounced_preview() {
                self.submit_ai_remove(ctx, spec);
            } else if let Some(delay) = self.editor.ai_remove.next_repaint_delay() {
                ctx.request_repaint_after(delay);
            }
        }
        // An ordinary queued panel request can use the in-flight result. A
        // user-forced reanalysis must supersede it instead of being overwritten.
        if self.editor.info.is_some()
            && !self.editor.ai_preview_pending()
            && !(self.editor.analysis_pending() && self.editor.masks.can_accept_frame_summary())
        {
            if let Some((force, interest)) = self.editor.masks.take_analysis_request() {
                if let Err(err) = self.editor.start_analysis(&self.worker, force, interest) {
                    self.editor.masks.set_analysis(Err(err.to_string()));
                }
            }
        }
        let (topology, beauty_active) = {
            let Some(photo) = self.photo() else {
                return;
            };
            (
                active_stage_topology(photo),
                crate::beauty::is_active(&photo.params),
            )
        };
        if self.editor.tool_pending {
            return;
        }
        let target = self.editor.target();
        if let Some(task) = &self.editor.requested {
            let in_flight = task.target;
            // If `按住原图` is already satisfied from cached `original_view`, keep any in-flight
            // edited render running in the background so releasing `按住原图` doesn't restart AI!
            if target.original && self.editor.canvas.displayed == Some(target) {
                return;
            }
            let can_cancel_same_photo = self.editor.info.is_some()
                && !self.editor.tools.local_masks_pending
                && !task.preliminary;
            match evaluate_in_flight(
                in_flight,
                target,
                self.editor.gesture,
                beauty_active,
                topology == task.topology,
                can_cancel_same_photo,
                task.cancelled,
                Some(task.elapsed()),
            ) {
                InFlightAction::Cancel => {
                    self.editor.cancel_preview(&self.worker);
                }
                InFlightAction::WakeAfterMs(ms) => {
                    ctx.request_repaint_after(Duration::from_millis(ms));
                }
                InFlightAction::Keep => {}
            }
            return;
        }
        // Rapid culling switches (<140ms between switches): show instant fast proxy first
        // and debounce launching full LibRaw RAW demosaic by 55ms so fast Left/Right taps
        // never stall behind obsolete full-res decodes.
        if self.editor.info.is_none() && self.editor.rapid_switch {
            let elapsed = self
                .editor
                .last_switch_at
                .map_or(Duration::MAX, |t| t.elapsed());
            if elapsed < Duration::from_millis(55) {
                ctx.request_repaint_after(Duration::from_millis(55) - elapsed);
                return;
            }
            self.editor.rapid_switch = false;
        }
        // Wait 1 UI layout frame on initial open when transitioning from Library -> Editor so
        // the right inspector panel settles its width before locking the first preview edge.
        if self.editor.info.is_none() {
            let prev = self.editor.last_open_edge.replace(target.edge);
            if prev != Some(target.edge) {
                ctx.request_repaint();
                return;
            }
        }
        let (mut snapshot, start, trace_id, restore) = {
            let Some(photo) = self.photo() else {
                return;
            };
            let e = &self.editor;
            // Neutral viewports omit manual layers. Leave their replay pending for the edited view.
            let restore = e.restore_tools && !target.original;
            if e.failed == Some(target) || (e.canvas.displayed == Some(target) && !restore) {
                return;
            }
            if should_defer_moving_overview(
                e.canvas.view_moving(),
                e.gesture,
                target,
                restore,
                e.canvas.has_current_overview(
                    target.source,
                    target.edit,
                    target.original,
                    target.liquify_compare,
                ),
            ) {
                return;
            }
            let mut snapshot = if self.workspace.inspector == workspace::InspectorTab::History {
                let preview = e.preview_photo(photo);
                render::snapshot(&preview, restore || e.info.is_none())
            } else {
                render::snapshot(photo, restore || e.info.is_none())
            };
            if let Activity::Compose(draft) = &e.activity {
                snapshot.params = draft.preview();
            }
            let (trace_id, active_at) = crate::trace::active_or_new("render", "viewport");
            let start = e.changed_at.map_or(active_at, |t| t.max(active_at));
            (snapshot, start, trace_id, restore)
        };
        self.editor.changed_at = None;
        let _ = &mut snapshot;
        crate::trace::emit(
            trace_id,
            "render_submit",
            vec![
                ("source", target.source.into()),
                ("edit", target.edit.into()),
                ("interactive", target.interactive.into()),
                ("original", target.original.into()),
                ("split", target.split.into()),
                ("edge", target.edge.into()),
            ],
        );
        match self.worker.submit_render(
            trace_id,
            target,
            Box::new(snapshot),
            restore,
            start,
        ) {
            Ok(seq) => {
                self.editor.requested = Some(PreviewTask {
                    seq, target, topology, started: Instant::now(),
                    cancelled: false, preliminary: false,
                });
                ctx.request_repaint_after(Duration::from_millis(150));
            }
            Err(err) => {
                self.editor.failed = Some(target);
                self.error = Some(err.to_string());
            }
        }
    }

    pub(super) fn poll_worker(&mut self, ctx: &egui::Context) {
        // Mask installation can satisfy and cancel a subscriber before the
        // analysis thread replies. That thread deliberately suppresses stale events.
        if self.editor.analysis_task.as_ref().is_some_and(ActivityTaskGuard::is_cancelled) {
            self.editor.finish_analysis();
            self.editor.accept_pending_analysis(ctx);
        }
        if let Some((source, img)) = self.worker.poll_fast_preview() {
            if source == self.editor.source {
                self.editor.canvas.seed_proxy_image(ctx, source, img);
            }
        }
        while let Ok(event) = self.worker.events.try_recv() {
            match event {
                Event::PreviewAnalysis(source, interest, result)
                    if source == self.editor.source && !interest.is_cancelled() =>
                {
                    let e = &mut self.editor;
                    if e.tools.local_masks_pending || e.analysis_rev != 0 {
                        continue;
                    }
                    match result {
                        Ok(installed) => e.accept_analysis(ctx, &installed),
                        Err(err) => {
                            if let Some(info) = &mut e.info {
                                info.ai_analysis = None;
                            }
                            e.masks.set_analysis(Err(format!("{err:#}")));
                        }
                    }
                }
                Event::Analysis(source, interest, result)
                    if source == self.editor.source
                        && self.editor.analysis_task.as_ref().is_some_and(|task| task.owns(&interest)) =>
                {
                    let e = &mut self.editor;
                    e.finish_analysis();
                    // A newer render can arrive while the analysis thread persists its result.
                    if let Some(frame) = e.pending_frame_analysis.take() {
                        if !result.as_ref().is_ok_and(|installed| installed.0 > frame.0) {
                            if let Err(err) = &result {
                                self.error = Some(if crate::i18n::is_en() {
                                    format!("Detection failed; keeping current image: {err:#}")
                                } else {
                                    format!("识别失败，保留当前画面：{err:#}")
                                });
                            }
                            e.accept_analysis(ctx, &frame);
                            continue;
                        }
                    }
                    match result {
                        Ok(installed) => {
                            let (id, summary, _) = &installed;
                            if *id < e.analysis_rev {
                                continue;
                            }
                            if self.display.trace {
                                eprintln!("[local-masks] source={source} install={id} {summary:?}");
                            }
                            e.accept_analysis(ctx, &installed);
                            if e.activity.is_ai_removing() && e.ai_remove.protect_enabled {
                                e.ai_remove.analysis_ready = true;
                                e.ai_remove.schedule_preview_debounce();
                            }
                            e.edit += 1;
                            e.failed = None;
                        }
                        Err(err) => {
                            eprintln!("[local-masks] source={source} {err:#}");
                            crate::diagnostics::record_error("analysis", &format!("{err:#}"));
                            e.masks.set_analysis(Err(format!("{err:#}")));
                        }
                    }
                }
                Event::PreliminaryRender(seq, target, f) => {
                    let e = &mut self.editor;
                    let Some(task) = e.requested.as_mut().filter(|task| task.matches(seq, target) && !task.cancelled) else {
                        continue;
                    };
                    task.preliminary = true;
                    let ipc_ms = crate::trace::ms(f.replied_at);
                    let upload_start = Instant::now();
                    let trace_id = f.trace_id;
                    let frame_start = f.start;
                    e.info = Some(f.info.clone());
                    e.tools.set_size(f.canvas.width, f.canvas.height);
                    e.sdk_ms = f.sdk_ms;
                    e.last_e2e_ms = frame_start.elapsed().as_secs_f64() * 1000.;
                    if !self.workspace.gallery {
                        self.presented = Some((trace_id, target.source, target.edit, frame_start));
                    }
                    e.canvas.present_preliminary(ctx, *f);
                    let upload_ms = crate::trace::ms(upload_start);
                    crate::trace::emit(
                        trace_id,
                        "desktop_recv",
                        vec![
                            ("cmd", "PreliminaryRender".into()),
                            ("source", target.source.into()),
                            ("edit", target.edit.into()),
                            ("ipc_ms", ipc_ms.into()),
                            ("upload_ms", upload_ms.into()),
                            ("since_ui_ms", crate::trace::ms(frame_start).into()),
                        ],
                    );
                }
                Event::RenderCancelled(seq, target) => {
                    let e = &mut self.editor;
                    if e.finish_preview(seq, target).is_some() {
                        if target.original != e.target().original {
                            e.changed_at = None;
                        }
                        ctx.request_repaint();
                    }
                }
                Event::Render(seq, target, result) => {
                    let e = &mut self.editor;
                    let Some(task) = e.finish_preview(seq, target) else {
                        continue;
                    };
                    match result {
                        Ok(f) => {
                            let ipc_ms = crate::trace::ms(f.replied_at);
                            if f.analysis.as_ref().map_or(0, |a| a.0) < e.analysis_rev {
                                continue;
                            }
                            if !e.tools.local_masks_pending && e.masks.can_accept_frame_summary() {
                                if let Some(summary) = &f.info.ai_analysis {
                                    e.masks.set_analysis(Ok(summary.clone()));
                                }
                            }
                            e.info = Some(f.info.clone());
                            let current = e.target();
                            let latest = target == current;
                            let stash_while_comparing = !latest
                                && !target.original
                                && current.original
                                && target.source == current.source
                                && target.edit == current.edit
                                && target.edge == current.edge
                                && target.region == current.region
                                && !e.restore_tools
                                && !e.tool_pending
                                && !e.activity.is_composing();
                            if !latest
                                && !stash_while_comparing
                                && !(target.advances(current, e.canvas.displayed)
                                    && (e.canvas.size.is_none() || e.canvas.size == Some(f.canvas))
                                    && !e.restore_tools
                                    && !e.tool_pending
                                    && !e.activity.is_composing()
                                    && f.analysis.as_ref().map_or(0, |a| a.0) == e.analysis_rev)
                            {
                                if e.canvas.size.is_none() {
                                    e.canvas.set_authoritative_size(f.canvas);
                                    e.tools.set_size(f.canvas.width, f.canvas.height);
                                }
                                continue;
                            }
                            e.tools.set_size(f.canvas.width, f.canvas.height);
                            if let Some(installed) = &f.analysis {
                                if installed.0 > e.analysis_rev {
                                    if e.tools.local_masks_pending {
                                        e.advance_analysis(installed.0);
                                        e.pending_frame_analysis = Some(installed.clone());
                                    } else {
                                        e.accept_analysis(ctx, installed);
                                    }
                                    if self.display.trace {
                                        eprintln!(
                                            "[local-masks] frame source={} install={}",
                                            target.source, installed.0
                                        );
                                    }
                                }
                            }
                            if latest || stash_while_comparing {
                                if !target.original {
                                    e.restore_tools = false;
                                }
                                e.failed = None;
                                if latest {
                                    e.changed_at = None;
                                }
                            }
                            e.sdk_ms = f.sdk_ms;
                            e.last_e2e_ms = f.start.elapsed().as_secs_f64() * 1000.;
                            crate::diagnostics::record_timing(
                                "preview_render",
                                e.sdk_ms,
                                Some((f.canvas.width, f.canvas.height)),
                                if target.interactive { "interactive" } else { "settled" },
                            );
                            if self.display.trace {
                                eprintln!(
                                    "[present] source={} edit={} received_ms={:.3} interactive={} current_edit={}",
                                    target.source,
                                    target.edit,
                                    e.last_e2e_ms, target.interactive, current.edit
                                );
                            }
                            let trace_id = f.trace_id;
                            let frame_start = f.start;
                            if !self.workspace.gallery && !stash_while_comparing {
                                self.presented =
                                    Some((trace_id, target.source, target.edit, frame_start));
                            }
                            let upload_start = Instant::now();
                            let mut frame = *f;
                            if e.activity.manual() == Some(Tool::Liquify) {
                                // Pure spatial warping does not alter exposure/color; avoid histogram jitter per stroke.
                                frame.histogram = None;
                            }
                            if stash_while_comparing {
                                e.canvas.stash_edited(ctx, frame);
                            } else {
                                e.canvas.present(ctx, frame);
                            }
                            let upload_ms = crate::trace::ms(upload_start);
                            crate::trace::emit(
                                trace_id,
                                "desktop_recv",
                                vec![
                                    ("cmd", "Render".into()),
                                    ("source", target.source.into()),
                                    ("edit", target.edit.into()),
                                    ("ipc_ms", ipc_ms.into()),
                                    ("upload_ms", upload_ms.into()),
                                    ("sdk_ms", e.sdk_ms.into()),
                                    ("since_ui_ms", crate::trace::ms(frame_start).into()),
                                ],
                            );
                            if e.liquify_commit_until_edit.is_some_and(|expected| {
                                target.edit >= expected
                                    && !target.interactive
                                    && !target.original
                                    && !target.liquify_compare
                                    && !target.split
                            }) {
                                e.liquify_commit_until_edit = None;
                            }
                        }
                        Err(error) => {
                            // A failed reply can already be queued by the time
                            // cancellation is requested. Do not latch that error
                            // on the next edit. Completed pixels still use the
                            // original acceptance rules above.
                            if task.cancelled || target != e.target() {
                                continue;
                            }
                            if let Some(panel) = &mut e.beauty {
                                // A release may have been removed or replaced while the panel was open.
                                panel.recheck(&self.worker);
                            }
                            e.failed = Some(target);
                            crate::diagnostics::record_error("render", &format!("{error:#}"));
                            self.error = Some(if crate::i18n::is_en() {
                                format!("Preview failed · {error:#}")
                            } else {
                                format!("预览失败 · {error:#}")
                            });
                        }
                    }
                }
                Event::Overlay(key, result) => {
                    let e = &mut self.editor;
                    if key.source != e.source || e.overlay_requested != Some(key) {
                        continue;
                    }
                    e.overlay_requested = None;
                    if key.revision != e.overlay_rev {
                        // An in-flight mask may lag the pointer. Only the same slot
                        // and unchanged projection may display it while dragging.
                        if e.masks.dragging()
                            && e.overlay_shown == Some(key.slot)
                            && e.desired_overlay() == Some(key.slot)
                        {
                            if let Ok(Some(img)) = result {
                                e.canvas.set_overlay(Some(ctx.load_texture(
                                    "mask-overlay",
                                    img,
                                    egui::TextureOptions::LINEAR,
                                )));
                            }
                        }
                        continue;
                    }
                    match result {
                        Ok(pixels) => {
                            let handle = pixels.map(|img| {
                                ctx.load_texture("mask-overlay", img, egui::TextureOptions::LINEAR)
                            });
                            e.overlay_cache.insert(key.slot, handle.clone());
                            if e.desired_overlay() == Some(key.slot) {
                                e.overlay_shown = Some(key.slot);
                                e.canvas.set_overlay(handle);
                            }
                        }
                        Err(err) => {
                            e.overlay_cache.insert(key.slot, None);
                            eprintln!("[overlay] {err:#}");
                        }
                    }
                }
                Event::LiquifyBase(key, result) => {
                    if self.editor.liquify_base_requested == Some(key) {
                        self.editor.liquify_base_requested = None;
                    }
                    if key.source == self.editor.source {
                        match result {
                            Ok(img) => {
                                self.display.upload_liquify_base(key, &img);
                                ctx.request_repaint();
                            }
                            Err(err) => {
                                if self.display.trace {
                                    eprintln!("[liquify-base] {err:#}");
                                }
                            }
                        }
                    }
                }
                Event::Tool(source, result) if source == self.editor.source => {
                    self.finish_stroke(result)
                }
                Event::AiRemove(source, seq, result) if source == self.editor.source => {
                    self.finish_ai_remove_event(ctx, seq, result)
                }
                _ => (),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use pm_sdk::ViewportRect;

    fn sample_target(edit: u64, region: Option<ViewportRect>, interactive: bool) -> Target {
        Target {
            source: 1,
            edit,
            region,
            edge: 1600,
            original: false,
            liquify_compare: false,
            split: false,
            interactive,
        }
    }

    #[test]
    fn moving_overview_guard_defers_overview_but_never_blocks_zoom_tiles() {
        let overview = sample_target(1, None, true);
        let zoomed = sample_target(1, Some(ViewportRect::new(100, 100, 800, 600)), true);

        assert!(should_defer_moving_overview(true, false, overview, false, true));
        assert!(!should_defer_moving_overview(true, false, zoomed, false, true));
    }

    #[test]
    fn pure_viewport_pan_cancels_after_60ms_when_beauty_inactive() {
        let region_a = sample_target(1, Some(ViewportRect::new(0, 0, 800, 600)), true);
        let region_b = sample_target(1, Some(ViewportRect::new(400, 0, 800, 600)), true);

        // Before 60 ms: wait and wake promptly (20 ms).
        assert_eq!(
            evaluate_in_flight(
                region_a,
                region_b,
                false,
                false,
                true,
                true,
                false,
                Some(Duration::from_millis(30)),
            ),
            InFlightAction::WakeAfterMs(20)
        );
        // At 60 ms: cancel superseded viewport pan even if topology hash matches when !beauty_active.
        assert_eq!(
            evaluate_in_flight(
                region_a,
                region_b,
                false,
                false,
                true,
                true,
                false,
                Some(Duration::from_millis(60)),
            ),
            InFlightAction::Cancel
        );

        // An active slider edit gesture still respects the 250 ms budget.
        let edit_next = sample_target(2, Some(ViewportRect::new(0, 0, 800, 600)), true);
        assert_eq!(
            evaluate_in_flight(
                region_a,
                edit_next,
                true,
                false,
                true,
                true,
                false,
                Some(Duration::from_millis(100)),
            ),
            InFlightAction::WakeAfterMs(50)
        );
        assert_eq!(
            evaluate_in_flight(
                region_a,
                edit_next,
                true,
                false,
                true,
                true,
                false,
                Some(Duration::from_millis(250)),
            ),
            InFlightAction::Cancel
        );
    }
}
