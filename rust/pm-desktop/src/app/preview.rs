use super::*;

impl PhotoSession {
    pub(super) fn leave_portrait(&mut self, ctx: &egui::Context) {
        self.masks.leave_local();
        self.tools.local_masks_pending = false;
        // The render thread may already have installed a newer result while the
        // analysis thread was persisting. Its event is suppressed after cancellation.
        if let Some(frame) = self.pending_frame_analysis.take() {
            self.accept_analysis(ctx, &frame);
        }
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

impl Desktop {
    pub(super) fn restore_comparison(&mut self) {
        let e = &mut self.editor;
        if e.restore_tools || e.tool_pending || e.activity.is_composing() {
            return;
        }
        let target = e.target();
        if !e
            .canvas
            .displayed
            .is_some_and(|shown| shown.original != target.original)
        {
            return;
        }
        let start = *e.changed_at.get_or_insert_with(Instant::now);
        if e.failed == Some(target) || !e.canvas.restore_comparison(target) {
            return;
        }
        e.changed_at = None;
        e.sdk_ms = 0.;
        self.presented = Some((target.source, target.edit, start));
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
                self.presented = Some((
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
        let photo = &self.doc.as_ref().unwrap().project.photos[e.index];
        // Only a view change may project a completed portrait. Parameter edits
        // must pass through the worker's model checks and exact materialization.
        if (e.analysis_rev != 0 || crate::beauty::is_active(&photo.params))
            && (target.region.is_none()
                || target.interactive
                || e.canvas.displayed.is_none_or(|shown| {
                    shown.source != target.source || shown.edit != target.edit || shown.interactive
                }))
        {
            return;
        }
        let submit = Instant::now();
        match self.display.grade(&self.worker, photo, target, size) {
            Ok(Some(id)) => {
                e.sdk_ms = submit.elapsed().as_secs_f64() * 1000.;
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
                self.presented = Some((target.source, target.edit, start));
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
        if let Some((force, interest)) = self.editor.masks.take_analysis_request() {
            if let Err(err) = self.worker.analyze(self.editor.source, force, interest) {
                self.editor.masks.set_analysis(Err(err.to_string()));
            } else {
                self.editor.tools.local_masks_pending = true;
            }
        }
        let Some(photo) = self.photo() else {
            return;
        };
        if self.editor.tool_pending {
            return;
        }
        let target = self.editor.target();
        if let Some(in_flight) = self.editor.requested {
            let switched_photo = in_flight.source != target.source;
            let stale_settled = !in_flight.interactive && target != in_flight;
            let stale_interactive = in_flight.interactive
                && target != in_flight
                && (target.original != in_flight.original
                    || target.split != in_flight.split
                    || target.liquify_compare != in_flight.liquify_compare
                    || self
                        .editor
                        .requested_at
                        .is_some_and(|at| at.elapsed() >= Duration::from_millis(250)));
            let can_cancel_same_photo =
                self.editor.info.is_some() && !self.editor.tools.local_masks_pending;
            if !self.editor.requested_cancelled
                && (switched_photo || (can_cancel_same_photo && (stale_settled || stale_interactive)))
            {
                self.worker.cancel_render(self.editor.requested_seq);
                self.editor.requested_cancelled = true;
            } else if in_flight.interactive
                && target != in_flight
                && !self.editor.requested_cancelled
                && can_cancel_same_photo
            {
                // Wake up once the 250ms budget expires if an interactive frame gets stuck.
                ctx.request_repaint_after(Duration::from_millis(50));
            }
            return;
        }
        let e = &self.editor;
        if e.failed == Some(target) || (e.canvas.displayed == Some(target) && !e.restore_tools) {
            return;
        }
        // A wheel burst can cross the fit threshold repeatedly. Don't overwrite a
        // current overview with a smaller draft of exactly the same edit.
        if e.canvas.view_moving()
            && !e.gesture
            && !target.split
            && !e.restore_tools
            && e.canvas.has_current_overview(
                target.source,
                target.edit,
                target.original,
                target.liquify_compare,
            )
        {
            return;
        }
        let mut snapshot = render::snapshot(photo, e.restore_tools || e.info.is_none());
        if let Activity::Compose(draft) = &e.activity {
            snapshot.params = draft.preview();
        }
        match self.worker.submit_render(
            target,
            Box::new(snapshot),
            e.restore_tools,
            e.changed_at.unwrap_or_else(Instant::now),
        ) {
            Ok(seq) => {
                self.editor.requested = Some(target);
                self.editor.requested_seq = seq;
                self.editor.requested_at = Some(Instant::now());
                self.editor.requested_cancelled = false;
                ctx.request_repaint_after(Duration::from_millis(150));
            }
            Err(err) => {
                self.editor.failed = Some(target);
                self.error = Some(err.to_string());
            }
        }
    }

    pub(super) fn poll_worker(&mut self, ctx: &egui::Context) {
        while let Ok(event) = self.worker.events.try_recv() {
            match event {
                Event::Analysis(source, interest, result)
                    if source == self.editor.source && !interest.is_cancelled() =>
                {
                    let e = &mut self.editor;
                    e.tools.local_masks_pending = false;
                    // A newer render can arrive while the analysis thread persists its result.
                    if let Some(frame) = e.pending_frame_analysis.take() {
                        if !result.as_ref().is_ok_and(|installed| installed.0 > frame.0) {
                            if let Err(err) = &result {
                                self.error = Some(format!("识别失败，保留当前画面：{err:#}"));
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
                            e.masks.set_analysis(Err(format!("{err:#}")));
                        }
                    }
                }
                Event::RenderCancelled(seq, target) => {
                    let e = &mut self.editor;
                    if e.requested == Some(target) && e.requested_seq == seq {
                        e.requested = None;
                        e.requested_at = None;
                        e.requested_cancelled = false;
                        ctx.request_repaint();
                    }
                }
                Event::Render(seq, target, result) => {
                    let e = &mut self.editor;
                    if e.requested != Some(target) || e.requested_seq != seq {
                        continue;
                    }
                    e.requested = None;
                    e.requested_at = None;
                    e.requested_cancelled = false;
                    match result {
                        Ok(f) => {
                            if f.analysis.as_ref().map_or(0, |a| a.0) < e.analysis_rev {
                                continue;
                            }
                            if target.edit == e.edit {
                                e.restore_tools = false;
                            }
                            e.info = Some(f.info.clone());
                            let current = e.target();
                            let latest = target == current;
                            if !latest
                                && !(target.advances(current, e.canvas.displayed)
                                    && e.canvas.size == Some(f.canvas)
                                    && !e.restore_tools
                                    && !e.tool_pending
                                    && !e.activity.is_composing()
                                    && f.analysis.as_ref().map_or(0, |a| a.0) == e.analysis_rev)
                            {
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
                            if latest {
                                e.failed = None;
                                e.changed_at = None;
                            }
                            e.sdk_ms = f.sdk_ms;
                            if self.display.trace {
                                eprintln!(
                                    "[present] source={} edit={} received_ms={:.3} interactive={} current_edit={}",
                                    target.source,
                                    target.edit,
                                    f.start.elapsed().as_secs_f64() * 1000., target.interactive, current.edit
                                );
                            }
                            if !self.workspace.gallery {
                                self.presented = Some((target.source, target.edit, f.start));
                            }
                            let mut frame = *f;
                            if e.activity.manual() == Some(Tool::Liquify) {
                                // Pure spatial warping does not alter exposure/color; avoid histogram jitter per stroke.
                                frame.histogram = None;
                            }
                            e.canvas.present(ctx, frame);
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
                            if target != e.target() {
                                continue;
                            }
                            if let Some(panel) = &mut e.beauty {
                                // A release may have been removed or replaced while the panel was open.
                                panel.recheck(&self.worker);
                            }
                            e.failed = Some(target);
                            self.error = Some(format!("预览失败 · {error:#}"));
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
