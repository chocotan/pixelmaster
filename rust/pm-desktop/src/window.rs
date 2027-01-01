use crate::shortcuts::CommandId as Cmd;
use crate::{app::Desktop, style};
use anyhow::{ensure, Context, Result};
use egui::{ViewportCommand, ViewportId};
use egui_wgpu::{RenderState, WgpuConfiguration, WgpuSetupExisting};
use egui_winit::{accesskit_winit, winit};
use std::{
    num::NonZeroU32,
    path::PathBuf,
    sync::{mpsc, Arc},
    thread,
    time::{Duration, Instant},
};
use winit::{
    application::ApplicationHandler,
    event::WindowEvent,
    event_loop::{ActiveEventLoop, ControlFlow, EventLoop, EventLoopProxy},
    window::{Window, WindowId},
};

const ROOT: ViewportId = ViewportId::ROOT;
const IDLE_TRIM_AFTER: Duration = Duration::from_secs(30);

pub fn run(paths: Vec<PathBuf>) -> Result<()> {
    let event_loop = EventLoop::<Wake>::with_user_event().build()?;
    #[cfg(target_os = "macos")]
    install_quit_guard(event_loop.create_proxy())?;
    let mut runner = Runner {
        proxy: event_loop.create_proxy(),
        paths,
        studio: None,
        result: Ok(()),
    };
    event_loop.run_app(&mut runner)?;
    runner.result
}

#[cfg(target_os = "macos")]
fn install_quit_guard(proxy: EventLoopProxy<Wake>) -> Result<()> {
    use objc2::{
        class, ffi, msg_send,
        runtime::{AnyObject, Imp, Sel},
        sel,
    };
    use std::sync::OnceLock;

    static PROXY: OnceLock<EventLoopProxy<Wake>> = OnceLock::new();
    type ShouldTerminate = extern "C" fn(*mut AnyObject, Sel, *mut AnyObject) -> usize;
    extern "C" fn should_terminate(_: *mut AnyObject, _: Sel, _: *mut AnyObject) -> usize {
        // Cancel AppKit's immediate termination. Only the normal close path may exit winit.
        if let Some(proxy) = PROXY.get() {
            let _ = proxy.send_event(Wake::Quit);
        }
        0 // NSTerminateCancel
    }

    ensure!(PROXY.set(proxy).is_ok(), "quit guard already installed");
    // SAFETY: EventLoop::build installed and retains this delegate on the main thread.
    // Keep winit's delegate and callbacks; add only the absent NSUInteger(id, SEL, id) method.
    objc2::rc::autoreleasepool(|_| unsafe {
        let app: *mut AnyObject = msg_send![class!(NSApplication), sharedApplication];
        let delegate: *mut AnyObject = msg_send![app, delegate];
        let class = delegate
            .as_ref()
            .context("missing application delegate")?
            .class();
        let selector = sel!(applicationShouldTerminate:);
        ensure!(
            class.name() == c"WinitApplicationDelegate" && class.instance_method(selector).is_none(),
            "unexpected native quit handler"
        );
        let imp = std::mem::transmute::<ShouldTerminate, Imp>(should_terminate);
        ensure!(
            ffi::class_addMethod(
                std::ptr::from_ref(class).cast_mut(),
                selector,
                imp,
                c"Q@:@".as_ptr(),
            )
            .as_bool(),
            "could not install native quit guard"
        );
        // Refresh AppKit's cached optional delegate selectors.
        let _: () = msg_send![app, setDelegate: std::ptr::null_mut::<AnyObject>()];
        let _: () = msg_send![app, setDelegate: delegate];
        Ok(())
    })
}

enum Wake {
    #[cfg(target_os = "macos")]
    Quit,
    Repaint(Instant, u64),
    AccessKit(accesskit_winit::Event),
}

impl From<accesskit_winit::Event> for Wake {
    fn from(event: accesskit_winit::Event) -> Self {
        Self::AccessKit(event)
    }
}

struct Runner {
    proxy: EventLoopProxy<Wake>,
    paths: Vec<PathBuf>,
    studio: Option<Studio>,
    result: Result<()>,
}

struct Studio {
    window: Arc<Window>,
    input: egui_winit::State,
    desktop: Desktop,
    surface: wgpu::Surface<'static>,
    gpu: RenderState,
    config: wgpu::SurfaceConfiguration,
    sequence: u64,
    occluded: bool,
    last_activity: Instant,
    idle_trimmed: bool,
    repaint_at: Option<Instant>,
    wheel_at: Option<Instant>,
    textures: egui::TexturesDelta,
    trace: Option<Trace>,
}

async fn configure(
    window: Arc<Window>,
) -> Result<(
    wgpu::Surface<'static>,
    RenderState,
    wgpu::SurfaceConfiguration,
)> {
    let size = window.inner_size();
    let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
        backends: wgpu::Backends::VULKAN | wgpu::Backends::DX12 | wgpu::Backends::METAL,
        ..Default::default()
    });
    let surface = instance.create_surface(window)?;
    let presentation_only = crate::display::separate_device();
    let selector = if presentation_only {
        "PM_DISPLAY_GPU_INDEX"
    } else {
        "PM_GPU_INDEX"
    };
    let adapters = instance.enumerate_adapters(wgpu::Backends::all());
    if presentation_only && std::env::var_os("PM_GPU_INDEX").is_some() {
        // The separate compute adapter need not support the window surface.
        pm_gpu_engine::GpuContext::adapter_indices(&adapters, "PM_GPU_INDEX")?;
    }
    let mut errors = Vec::new();
    for index in pm_gpu_engine::GpuContext::adapter_indices(&adapters, selector)? {
        let adapter = &adapters[index];
        match configure_adapter(&instance, &surface, adapter, size, presentation_only).await {
            Ok((mut gpu, desc)) => {
                // RenderState::create re-enumerates, yielding different adapter handles.
                gpu.available_adapters = adapters;
                return Ok((surface, gpu, desc));
            }
            Err(error) => {
                let name = adapter.get_info().name;
                errors.push(format!("{selector}={index} ({name}): {error:#}"));
            }
        }
    }
    anyhow::bail!("no usable GPU for the window surface: {}", errors.join("; "))
}

async fn configure_adapter(
    instance: &wgpu::Instance,
    surface: &wgpu::Surface<'static>,
    adapter: &wgpu::Adapter,
    size: winit::dpi::PhysicalSize<u32>,
    presentation_only: bool,
) -> Result<(RenderState, wgpu::SurfaceConfiguration)> {
    ensure!(
        adapter.is_surface_supported(surface),
        "cannot present to this window"
    );
    let mut desc = surface
        .get_default_config(adapter, size.width.max(1), size.height.max(1))
        .context(crate::i18n::tr("窗口不支持当前 GPU"))?;
    let modes = surface.get_capabilities(adapter).present_modes;
    let present_mode = if std::env::var("PM_DESKTOP_IMMEDIATE").as_deref() == Ok("1")
        && modes.contains(&wgpu::PresentMode::Immediate)
    {
        wgpu::PresentMode::Immediate
    } else if modes.contains(&wgpu::PresentMode::Mailbox) {
        wgpu::PresentMode::Mailbox
    } else {
        wgpu::PresentMode::Fifo
    };

    let supported = adapter.limits();
    let limits = if presentation_only {
        // This device only draws egui and the RGBA frame from the compute device.
        wgpu::Limits {
            max_color_attachments: 1,
            ..wgpu::Limits::downlevel_webgl2_defaults()
                .using_resolution(supported.clone())
                .using_alignment(supported.clone())
        }
    } else {
        let mut limits = wgpu::Limits::default().using_resolution(supported.clone());
        limits.max_storage_buffer_binding_size = supported.max_storage_buffer_binding_size;
        limits.max_buffer_size = supported.max_buffer_size;
        limits
    };
    ensure!(limits.check_limits(&supported), "insufficient device limits");
    ensure!(
        desc.width.max(desc.height) <= limits.max_texture_dimension_2d,
        "window exceeds device texture limits"
    );
    let (device, queue) = adapter
        .request_device(
            &wgpu::DeviceDescriptor {
                label: Some("PixelMaster Studio"),
                required_features: adapter.features() & wgpu::Features::PIPELINE_CACHE,
                required_limits: limits,
                memory_hints: wgpu::MemoryHints::Performance,
            },
            None,
        )
        .await?;
    eprintln!(
        "[desktop] display={:?} present_mode={present_mode:?}",
        adapter.get_info()
    );
    let config = WgpuConfiguration {
        wgpu_setup: WgpuSetupExisting {
            instance: instance.clone(),
            adapter: adapter.clone(),
            device,
            queue,
        }
        .into(),
        ..Default::default()
    };
    let gpu = RenderState::create(&config, instance, Some(surface), None, 1, true).await?;
    desc.format = gpu.target_format;
    desc.present_mode = present_mode;
    desc.desired_maximum_frame_latency = 1;
    surface.configure(&gpu.device, &desc);
    Ok((gpu, desc))
}

impl Studio {
    fn settings_shortcut(&mut self, event: &winit::event::KeyEvent) -> bool {
        use winit::keyboard::{Key, KeyCode, PhysicalKey};
        let modifiers = self.input.egui_input().modifiers;
        if !event.state.is_pressed()
            || !modifiers.matches_exact(Cmd::CopySettings.binding().modifiers)
        {
            return false;
        }
        // Match egui-winit's logical-first mapping before it converts the press to Copy/Paste.
        let physical_key = match event.physical_key {
            PhysicalKey::Code(KeyCode::KeyC) => Some(Cmd::CopySettings.key()),
            PhysicalKey::Code(KeyCode::KeyV) => Some(Cmd::PasteSettings.key()),
            _ => None,
        };
        let key = match &event.logical_key {
            Key::Character(text) => egui::Key::from_name(text.as_str()).or(physical_key),
            Key::Unidentified(_) => physical_key,
            _ => None,
        };
        let Some(key) = key.filter(|&k| k == Cmd::CopySettings.key() || k == Cmd::PasteSettings.key()) else {
            return false;
        };
        if !self.desktop.accepts_settings_shortcuts(self.input.egui_ctx()) {
            return false;
        }
        if !event.repeat {
            self.input.egui_input_mut().events.push(egui::Event::Key {
                key,
                physical_key,
                pressed: true,
                repeat: false,
                modifiers,
            });
            self.window.request_redraw();
        }
        true
    }

    async fn new(
        events: &ActiveEventLoop,
        proxy: EventLoopProxy<Wake>,
        paths: Vec<PathBuf>,
    ) -> Result<Self> {
        let ctx = egui::Context::default();
        let viewport = egui::ViewportBuilder::default()
            .with_title("PixelMaster Studio")
            .with_inner_size(crate::layout::WINDOW)
            .with_min_inner_size(crate::layout::MIN_WINDOW)
            .with_drag_and_drop(true)
            .with_visible(false);
        let window = Arc::new(egui_winit::create_window(&ctx, events, &viewport)?);
        let (surface, gpu, config) = configure(window.clone()).await?;
        let mut input = egui_winit::State::new(
            ctx.clone(),
            ROOT,
            events,
            Some(window.scale_factor() as f32),
            window.theme(),
            Some(gpu.device.limits().max_texture_dimension_2d as usize),
        );
        input.init_accesskit(&window, proxy.clone());
        ctx.set_request_repaint_callback(move |info| {
            if let Some(at) = Instant::now().checked_add(info.delay) {
                let _ = proxy.send_event(Wake::Repaint(at, info.current_cumulative_pass_nr));
            }
        });
        style::install(&ctx);
        let trace = Trace::start(&gpu)?;
        let desktop = Desktop::new(ctx.clone(), paths, gpu.clone())?;
        egui_winit::update_viewport_info(
            input.egui_input_mut().viewports.entry(ROOT).or_default(),
            &ctx,
            &window,
            true,
        );
        window.set_visible(true);
        window.request_redraw();
        Ok(Self {
            window,
            input,
            desktop,
            surface,
            gpu,
            config,
            sequence: 0,
            occluded: false,
            last_activity: Instant::now(),
            idle_trimmed: false,
            repaint_at: None,
            wheel_at: None,
            textures: Default::default(),
            trace,
        })
    }

    fn draw(&mut self, events: &ActiveEventLoop, mut closing: bool) -> Result<()> {
        self.repaint_at = None;
        let size = self.window.inner_size();
        let drawable = NonZeroU32::new(size.width)
            .zip(NonZeroU32::new(size.height))
            .filter(|_| !self.occluded);
        if drawable.is_none() && !closing {
            return Ok(());
        }

        let ctx = self.input.egui_ctx().clone();
        let mut raw = self.input.take_egui_input(&self.window);
        if closing {
            raw.viewports
                .entry(ROOT)
                .or_default()
                .events
                .push(egui::ViewportEvent::Close);
        }
        let output = ctx.run(raw, |ctx| self.desktop.update(ctx));
        let present = self.desktop.take_present();
        if self.trace.is_some() && self.sequence.is_multiple_of(240) {
            eprintln!(
                "[paint] seq={} causes={:?}",
                self.sequence,
                ctx.repaint_causes()
            );
        }
        self.input
            .handle_platform_output(&self.window, output.platform_output);
        for command in &output.viewport_output[&ROOT].commands {
            match command {
                ViewportCommand::Close => closing = true,
                ViewportCommand::CancelClose => closing = false,
                _ => {}
            }
        }
        if closing {
            events.exit();
            return Ok(());
        }
        self.textures.append(output.textures_delta);
        let Some((width, height)) = drawable else {
            return Ok(());
        };
        let device = &self.gpu.device;
        let queue = &self.gpu.queue;
        if (self.config.width, self.config.height) != (width.get(), height.get()) {
            self.config.width = width.get();
            self.config.height = height.get();
            self.surface.configure(device, &self.config);
        }
        let primitives = ctx.tessellate(output.shapes, output.pixels_per_point);
        let acquire = Instant::now();
        let frame = match self.surface.get_current_texture() {
            Ok(f) => f,
            Err(wgpu::SurfaceError::OutOfMemory) => {
                anyhow::bail!("{}", crate::i18n::tr("窗口交换链显存不足"))
            }
            Err(err) => {
                eprintln!("[surface] {err}");
                if matches!(err, wgpu::SurfaceError::Lost | wgpu::SurfaceError::Outdated) {
                    self.surface.configure(device, &self.config);
                }
                self.repaint_at = Some(Instant::now() + Duration::from_millis(16));
                return Ok(());
            }
        };
        let acquired = Instant::now();
        let view = frame.texture.create_view(&Default::default());
        let screen = egui_wgpu::ScreenDescriptor {
            size_in_pixels: [width.get(), height.get()],
            pixels_per_point: output.pixels_per_point,
        };
        let mut encoder = device.create_command_encoder(&Default::default());
        let mut renderer = self.gpu.renderer.write();
        for (id, delta) in self.textures.set.drain(..) {
            renderer.update_texture(device, queue, id, &delta);
        }
        let draws = renderer.update_buffers(device, queue, &mut encoder, &primitives, &screen);
        {
            let pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("PixelMaster viewport and controls"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                ..Default::default()
            });
            renderer.render(&mut pass.forget_lifetime(), &primitives, &screen);
        }
        let commands = encoder.finish();
        let submit = Instant::now();
        queue.submit(draws.into_iter().chain([commands]));
        let submitted = Instant::now();
        for id in self.textures.free.drain(..) {
            renderer.free_texture(&id);
        }
        drop(renderer);
        self.sequence += 1;
        if let (Some(trace), Some((_, _, _, start))) = (&self.trace, present) {
            trace.watch(self.sequence, start);
        }
        self.window.pre_present_notify();
        let displaying = Instant::now();
        frame.present();
        let returned = Instant::now();
        self.desktop.local_panel_presented(returned);
        if let Some(wheel) = self.wheel_at.take() {
            eprintln!(
                "[wheel] seq={} to_submit_ms={:.3} to_present_ms={:.3}",
                self.sequence,
                (submitted - wheel).as_secs_f64() * 1000.,
                (returned - wheel).as_secs_f64() * 1000.,
            );
        }
        if let Some((trace_id, source, edit, start)) = present {
            let ms = |span: Duration| span.as_secs_f64() * 1000.;
            crate::trace::emit(
                trace_id,
                "frame_presented",
                vec![
                    ("seq", self.sequence.into()),
                    ("source", source.into()),
                    ("edit", edit.into()),
                    ("acquire_ms", ms(acquired - acquire).into()),
                    ("encode_ms", ms(submit - acquired).into()),
                    ("submit_ms", ms(submitted - submit).into()),
                    ("present_ms", ms(returned - displaying).into()),
                    ("e2e_ms", ms(returned.saturating_duration_since(start)).into()),
                ],
            );
            if self.trace.is_some() {
                let start_ns = std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap_or_default()
                    .as_nanos()
                    .saturating_sub(start.elapsed().as_nanos());
                eprintln!("[display] seq={} source={source} edit={edit} start_ns={start_ns} before_acquire_ms={:.3} acquire_ms={:.3} encode_ms={:.3} submit_ms={:.3} present_ms={:.3} present_return_ms={:.3}",self.sequence,ms(acquire-start),ms(acquired-acquire),ms(submit-acquired),ms(submitted-submit),ms(returned-displaying),ms(returned-start));
            }
        }
        Ok(())
    }
}

impl ApplicationHandler<Wake> for Runner {
    fn resumed(&mut self, events: &ActiveEventLoop) {
        if let Some(studio) = &self.studio {
            studio.window.request_redraw();
            return;
        }
        let paths = std::mem::take(&mut self.paths);
        match pollster::block_on(Studio::new(events, self.proxy.clone(), paths)) {
            Ok(studio) => self.studio = Some(studio),
            Err(error) => {
                self.result = Err(error);
                events.exit();
            }
        }
    }

    fn window_event(&mut self, events: &ActiveEventLoop, id: WindowId, event: WindowEvent) {
        let Some(studio) = &mut self.studio else {
            return;
        };
        if studio.window.id() != id {
            return;
        }
        // A system grab (for example a screenshot) can consume the matching
        // key/button releases. PointerGone alone does not end an egui drag.
        if matches!(
            event,
            WindowEvent::Focused(false) | WindowEvent::Occluded(true)
        ) {
            let ctx = studio.input.egui_ctx();
            ctx.stop_dragging();
            ctx.input_mut(|input| {
                input.pointer = Default::default();
                input.keys_down.clear();
                input.modifiers = Default::default();
            });
            let raw = studio.input.egui_input_mut();
            raw.modifiers = Default::default();
            raw.events.retain(|ev| {
                !matches!(
                    ev,
                    egui::Event::PointerButton { .. }
                        | egui::Event::PointerMoved(_)
                        | egui::Event::Key { .. }
                        | egui::Event::MouseWheel { .. }
                )
            });
            raw.events.push(egui::Event::PointerGone);
            studio.desktop.interrupt_input();
        }
        // Some window managers do not balance Occluded(true) after dismissing
        // a fullscreen overlay. A real return to this window can resume drawing.
        if studio.occluded
            && matches!(
                event,
                WindowEvent::Focused(true)
                    | WindowEvent::CursorEntered { .. }
                    | WindowEvent::MouseInput { .. }
                    | WindowEvent::CursorMoved { .. }
                    | WindowEvent::Resized(_)
            )
            && studio.window.is_minimized() != Some(true)
        {
            studio.occluded = false;
            studio.window.request_redraw();
        }
        if matches!(
            event,
            WindowEvent::MouseInput { .. }
                | WindowEvent::CursorMoved { .. }
                | WindowEvent::MouseWheel { .. }
                | WindowEvent::KeyboardInput { .. }
                | WindowEvent::DroppedFile(_)
                | WindowEvent::Touch(_)
                | WindowEvent::Focused(true)
        ) {
            studio.last_activity = Instant::now();
            studio.idle_trimmed = false;
        }
        if studio.trace.is_some() && matches!(event, WindowEvent::MouseWheel { .. }) {
            studio.wheel_at.get_or_insert_with(Instant::now);
        }
        if let WindowEvent::KeyboardInput {
            event,
            is_synthetic: false,
            ..
        } = &event
        {
            if studio.settings_shortcut(event) {
                return;
            }
        }
        let response = studio.input.on_window_event(&studio.window, &event);
        if let WindowEvent::Focused(focused) = event {
            if studio.trace.is_some() {
                eprintln!("[input] focused={focused} occluded={}", studio.occluded);
            }
        }
        match event {
            WindowEvent::Destroyed => {
                studio.desktop.emergency_autosave();
                return events.exit();
            }
            WindowEvent::RedrawRequested | WindowEvent::CloseRequested => {
                if let Err(error) =
                    studio.draw(events, matches!(event, WindowEvent::CloseRequested))
                {
                    studio.desktop.emergency_autosave();
                    self.result = Err(error);
                    events.exit();
                }
                return;
            }
            WindowEvent::Occluded(hidden) => {
                let newly_hidden = hidden && !studio.occluded;
                studio.occluded = hidden;
                if newly_hidden {
                    studio.desktop.trim_idle(true);
                    studio.idle_trimmed = true;
                } else if !hidden {
                    studio.last_activity = Instant::now();
                    studio.idle_trimmed = false;
                    studio.window.request_redraw();
                }
            }
            WindowEvent::Resized(_)
            | WindowEvent::ScaleFactorChanged { .. }
            | WindowEvent::Moved(_)
            | WindowEvent::Focused(_) => {
                let ctx = studio.input.egui_ctx().clone();
                let info = studio
                    .input
                    .egui_input_mut()
                    .viewports
                    .entry(ROOT)
                    .or_default();
                egui_winit::update_viewport_info(info, &ctx, &studio.window, false);
            }
            _ => {}
        }
        if response.repaint && !studio.occluded {
            studio.window.request_redraw();
        }
    }

    fn user_event(&mut self, _events: &ActiveEventLoop, event: Wake) {
        let Some(studio) = &mut self.studio else {
            return;
        };
        match event {
            #[cfg(target_os = "macos")]
            Wake::Quit => {
                studio.window.set_minimized(false);
                studio.window.focus_window();
                let id = studio.window.id();
                return self.window_event(_events, id, WindowEvent::CloseRequested);
            }
            Wake::Repaint(at, pass) => {
                if studio.occluded {
                    return;
                }
                if studio.input.egui_ctx().cumulative_pass_nr() > pass + 1 {
                    return;
                }
                if at > Instant::now() {
                    studio.repaint_at = Some(studio.repaint_at.map_or(at, |prev| prev.min(at)));
                    return;
                }
            }
            Wake::AccessKit(event) => {
                use accesskit_winit::WindowEvent::*;
                if event.window_id != studio.window.id() {
                    return;
                }
                match event.window_event {
                    InitialTreeRequested => studio.input.egui_ctx().enable_accesskit(),
                    ActionRequested(request) => studio.input.on_accesskit_action_request(request),
                    AccessibilityDeactivated => return studio.input.egui_ctx().disable_accesskit(),
                }
            }
        }
        studio.window.request_redraw();
    }

    fn about_to_wait(&mut self, events: &ActiveEventLoop) {
        let Some(studio) = &mut self.studio else {
            return;
        };
        if !studio.occluded && studio.repaint_at.is_some_and(|at| at <= Instant::now()) {
            if let Err(error) = studio.draw(events, false) {
                studio.desktop.emergency_autosave();
                self.result = Err(error);
                events.exit();
            }
        }
        // Minimized windows can stop receiving frames even without an Occluded event.
        let saving = studio.desktop.poll_save(studio.input.egui_ctx());
        let mut wake_at = if studio.occluded {
            None
        } else {
            studio.repaint_at
        };
        if !studio.idle_trimmed {
            let trim_at = studio.last_activity + IDLE_TRIM_AFTER;
            if Instant::now() >= trim_at {
                studio.desktop.trim_idle(false);
                studio.idle_trimmed = true;
            } else {
                wake_at = Some(wake_at.map_or(trim_at, |at| at.min(trim_at)));
            }
        }
        if (studio.occluded && studio.desktop.poll_background()) || saving {
            let poll_at = Instant::now() + Duration::from_millis(100);
            wake_at = Some(wake_at.map_or(poll_at, |at| at.min(poll_at)));
        }
        events.set_control_flow(wake_at.map_or(ControlFlow::Wait, ControlFlow::WaitUntil));
    }
}

struct Trace {
    queue: wgpu::Queue,
    tx: mpsc::Sender<Timing>,
    worker: Option<thread::JoinHandle<()>>,
}

impl Drop for Trace {
    fn drop(&mut self) {
        let _ = self.tx.send(Timing::Shutdown);
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

enum Timing {
    Submitted,
    Done(u64, f64),
    Shutdown,
}

impl Trace {
    fn start(gpu: &RenderState) -> Result<Option<Self>> {
        if std::env::var("PM_DESKTOP_TRACE").as_deref() != Ok("1") {
            return Ok(None);
        }
        let device = gpu.device.clone();
        let (tx, rx) = mpsc::channel();
        let worker = thread::Builder::new()
            .name("pm-display-trace".into())
            .spawn(move || Self::poll(device, rx))?;
        Ok(Some(Self {
            queue: gpu.queue.clone(),
            tx,
            worker: Some(worker),
        }))
    }

    fn watch(&self, seq: u64, start: Instant) {
        let _ = self.tx.send(Timing::Submitted);
        let tx = self.tx.clone();
        self.queue.on_submitted_work_done(move || {
            let _ = tx.send(Timing::Done(seq, start.elapsed().as_secs_f64() * 1000.));
        });
    }

    fn poll(device: wgpu::Device, rx: mpsc::Receiver<Timing>) {
        let mut pending = 0usize;
        loop {
            let message = if pending == 0 {
                rx.recv().ok()
            } else {
                device.poll(wgpu::Maintain::Poll);
                match rx.recv_timeout(Duration::from_millis(1)) {
                    Err(mpsc::RecvTimeoutError::Timeout) => continue,
                    result => result.ok(),
                }
            };
            match message {
                Some(Timing::Submitted) => pending += 1,
                Some(Timing::Done(seq, ms)) => {
                    pending -= 1;
                    eprintln!("[gpu-done] seq={seq} gpu_done_ms={ms:.3}");
                }
                Some(Timing::Shutdown) | None => {
                    device.poll(wgpu::Maintain::Wait);
                    break;
                }
            }
        }
    }
}
