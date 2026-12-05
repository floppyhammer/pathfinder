// pathfinder/demo/common/src/lib.rs
//
// Copyright © 2019 The Pathfinder Project Developers.
//
// Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
// http://www.apache.org/licenses/LICENSE-2.0> or the MIT license
// <LICENSE-MIT or http://opensource.org/licenses/MIT>, at your
// option. This file may not be copied, modified, or distributed
// except according to those terms.

//! A demo app for Pathfinder.

#[macro_use]
extern crate log;

use crate::camera::Camera;
use crate::concurrent::DemoExecutor;
use crate::ui::{DemoUIModel, DemoUIPresenter, ScreenshotInfo, ScreenshotType, UIAction};
use crate::window::{DataPath, Event, Keycode, View, Window, WindowSize};
use clap::{App, Arg};
use pathfinder_color::matrix::ColorMatrix;
use pathfinder_content::effects::{BlurDirection, PatternFilter};
use pathfinder_content::outline::Outline;
use pathfinder_content::pattern::Pattern;
use pathfinder_export::{Export, FileFormat};
use pathfinder_geometry::rect::{RectF, RectI};
use pathfinder_geometry::transform2d::Transform2F;
use pathfinder_geometry::vector::{vec2i, Vector2F, Vector2I};
use pathfinder_renderer::concurrent::scene_proxy::SceneProxy;
use pathfinder_renderer::gpu::options::RendererOptions;
use pathfinder_renderer::gpu::options::{DestFramebuffer, RendererLevel};
use pathfinder_renderer::gpu::renderer::{DebugUiPresenterInfo, Renderer};
use pathfinder_renderer::options::{BuildOptions, RenderTransform};
use pathfinder_renderer::paint::Paint;
use pathfinder_renderer::scene::{DrawPath, RenderTarget, Scene};
use pathfinder_resources::ResourceLoader;
use pathfinder_svg::SVGScene;
use pathfinder_ui::{MousePosition, UIEvent};
use std::fs::File;
use std::io::BufWriter;
use std::path::PathBuf;
use std::thread;
use std::time::Duration;
use usvg::{Options as UsvgOptions, Tree as SvgTree};


static DEFAULT_SVG_VIRTUAL_PATH: &'static str = "svg/Ghostscript_Tiger.svg";

// How much the scene is scaled when a scale gesture is performed.
const CAMERA_SCALE_SPEED_2D: f32 = 6.0;
// How much the scene is scaled when a zoom button is clicked.
const CAMERA_ZOOM_AMOUNT_2D: f32 = 0.1;

const MESSAGE_TIMEOUT_SECS: u64 = 5;

pub mod window;

mod camera;
mod concurrent;
mod renderer;
mod ui;

enum Content {
    Svg(SvgTree),
}

pub struct DemoApp<W> where W: Window {
    pub window: W,
    pub should_exit: bool,
    pub options: Options,

    window_size: WindowSize,

    content: Content,
    scene_metadata: SceneMetadata,
    render_transform: Option<RenderTransform>,
    last_filter_transform: Option<Transform2F>,

    camera: Camera,
    frame_counter: u32,
    pending_screenshot_info: Option<ScreenshotInfo>,
    pub dirty: bool,
    expire_message_event_id: u32,
    message_epoch: u32,
    last_mouse_position: Vector2I,

    current_frame: Option<Frame>,

    ui_model: DemoUIModel,
    ui_presenter: DemoUIPresenter,

    scene_proxy: SceneProxy,
    renderer: Renderer,
}

impl<W> DemoApp<W> where W: Window {
    pub fn new(window: W, window_size: WindowSize, options: Options) -> DemoApp<W> {
        let expire_message_event_id = window.create_user_event_id();

        let device = window.device().clone();
        let resources = window.resource_loader();

        // Set up the executor.
        let executor = DemoExecutor::new(options.jobs);

        let mut ui_model = DemoUIModel::new(&options);

        let level = match options.renderer_level {
            Some(level) => level,
            None => RendererLevel::default_for_device(&device),
        };
        let viewport = window.viewport(View::Mono);
        let dest_framebuffer = DestFramebuffer::Default {
            viewport,
            window_size: window_size.device_size(),
        };
        let render_options = RendererOptions {
            dest: dest_framebuffer,
            background_color: None,
            show_debug_ui: true,
        };

        let filters = build_filters(&ui_model);

        let viewport = window.viewport(View::Mono);
        let mut content = load_scene(resources, &options.input_path);

        let (mut scene, message) = content.render(viewport.size(), &[], Transform2F::default());

        let renderer = Renderer::new(device, resources, level, render_options);
        let actual_level = renderer.level();
        ui_model.gpu_rendering_enabled = actual_level == RendererLevel::D3D11;

        let scene_metadata = SceneMetadata::new_clipping_view_box(&mut scene,
                                                                  viewport.size());
        let camera = Camera::new(scene_metadata.view_box, viewport.size());
        if !filters.is_empty() {
            let (filtered_scene, _) =
                content.render(viewport.size(), &filters, camera.transform);
            scene = filtered_scene;
            SceneMetadata::new_clipping_view_box(&mut scene, viewport.size());
        }

        let scene_proxy = SceneProxy::from_scene(scene, actual_level, executor);

        let mut message_epoch = 0;
        emit_message::<W>(
            &mut ui_model,
            &mut message_epoch,
            expire_message_event_id,
            message,
        );

        let ui_presenter = DemoUIPresenter::new(renderer.device(), resources);

        DemoApp {
            window,
            should_exit: false,
            options,

            window_size,

            content,
            scene_metadata,
            render_transform: None,
            last_filter_transform: if filters.is_empty() {
                None
            } else {
                Some(camera.transform)
            },

            camera,
            frame_counter: 0,
            pending_screenshot_info: None,
            dirty: true,
            expire_message_event_id,
            message_epoch,
            last_mouse_position: Vector2I::default(),

            current_frame: None,

            ui_presenter,
            ui_model,

            scene_proxy,
            renderer,
        }
    }

    pub fn set_surface_format(&mut self, format: wgpu::TextureFormat) {
        self.renderer
            .set_surface_format(self.window.resource_loader(), format);
    }

    pub fn prepare_frame(&mut self, events: Vec<Event>) -> u32 {
        // Clear dirty flag.
        self.dirty = false;

        // Handle events.
        let ui_events = self.handle_events(events);

        // Update the scene.
        self.build_scene();

        // Save the frame.
        //
        // FIXME(pcwalton): This is super ugly.
        let transform = self.render_transform.clone().unwrap();
        self.current_frame = Some(Frame::new(transform, ui_events));

        // Prepare to render the frame.
        self.prepare_frame_rendering()
    }

    fn build_scene(&mut self) {
        let filters = build_filters(&self.ui_model);
        if !filters.is_empty() && self.last_filter_transform != Some(self.camera.transform) {
            let viewport_size = self.window.viewport(View::Mono).size();
            let (mut scene, _) =
                self.content.render(viewport_size, &filters, self.camera.transform);
            self.scene_metadata =
                SceneMetadata::new_clipping_view_box(&mut scene, viewport_size);
            self.scene_proxy.replace_scene(scene);
            self.last_filter_transform = Some(self.camera.transform);
        }

        self.render_transform = Some(RenderTransform::Transform2D(self.camera.transform));

        let build_options = BuildOptions {
            transform: self.render_transform.clone().unwrap(),
            dilation: Vector2F::zero(),
            subpixel_aa_enabled: false,
        };

        self.scene_proxy.build(build_options);
        /*
        self.render_command_stream =    
            Some(self.scene_proxy.build_with_stream(build_options, self.renderer.gpu_features()));
            */
    }

    fn handle_events(&mut self, events: Vec<Event>) -> Vec<UIEvent> {
        let mut ui_events = vec![];
        self.dirty = false;

        for event in events {
            match event {
                Event::Quit { .. } | Event::KeyDown(Keycode::Escape) => {
                    self.should_exit = true;
                    self.dirty = true;
                }
                Event::WindowResized(new_size) => {
                    self.window_size = new_size;
                    let viewport = self.window.viewport(View::Mono);
                    self.scene_proxy.set_view_box(RectF::new(Vector2F::zero(),
                                                             viewport.size().to_f32()));
                    self.renderer.options_mut().dest =
                        DestFramebuffer::full_window(self.window_size.device_size());
                    self.renderer.dest_framebuffer_size_changed();
                    self.dirty = true;
                }
                Event::MouseDown(new_position) => {
                    let mouse_position = self.process_mouse_position(new_position);
                    ui_events.push(UIEvent::MouseDown(mouse_position));
                }
                Event::MouseUp => {
                    ui_events.push(UIEvent::MouseUp);
                }
                Event::MouseMoved(new_position) => {
                    self.process_mouse_position(new_position);
                }
                Event::MouseDragged(new_position) => {
                    let mouse_position = self.process_mouse_position(new_position);
                    ui_events.push(UIEvent::MouseDragged(mouse_position));
                    self.dirty = true;
                }
                Event::Zoom(d_dist, position) => {
                    let scale_factor = self.window_size.scale_factor;
                    let position = position.to_f32() * scale_factor;
                    let scale_delta = 1.0 + d_dist * CAMERA_SCALE_SPEED_2D;
                    self.camera.transform = self.camera.transform
                        .translate(-position)
                        .scale(scale_delta)
                        .translate(position);
                }
                Event::KeyDown(Keycode::Tab) => {
                    self.options.ui = match self.options.ui {
                        UIVisibility::None => UIVisibility::Stats,
                        UIVisibility::Stats => UIVisibility::All,
                        UIVisibility::All => UIVisibility::None,
                    }
                }

                Event::OpenData(ref data_path) => {
                    let viewport = self.window.viewport(View::Mono);
                    let filters = build_filters(&self.ui_model);
                    self.content = load_scene(self.window.resource_loader(), data_path);

                    let (mut scene, message) =
                        self.content.render(viewport.size(), &[], Transform2F::default());
                    self.ui_model.message = message;

                    let viewport_size = viewport.size();
                    self.scene_metadata =
                        SceneMetadata::new_clipping_view_box(&mut scene, viewport_size);
                    self.camera = Camera::new(self.scene_metadata.view_box, viewport_size);

                    if !filters.is_empty() {
                        let (mut filtered_scene, _) =
                            self.content.render(viewport_size, &filters, self.camera.transform);
                        SceneMetadata::new_clipping_view_box(&mut filtered_scene, viewport_size);
                        scene = filtered_scene;
                        self.last_filter_transform = Some(self.camera.transform);
                    } else {
                        self.last_filter_transform = None;
                    }

                    self.scene_proxy.replace_scene(scene);

                    self.dirty = true;
                }

                Event::User {
                    message_type: event_id,
                    message_data: expected_epoch,
                } if event_id == self.expire_message_event_id
                    && expected_epoch as u32 == self.message_epoch =>
                {
                    self.ui_model.message = String::new();
                    self.dirty = true;
                }
                _ => continue,
            }
        }

        ui_events
    }

    fn process_mouse_position(&mut self, new_position: Vector2I) -> MousePosition {
        let absolute = new_position;
        let relative = absolute - self.last_mouse_position;
        self.last_mouse_position = absolute;
        MousePosition { absolute, relative }
    }

    pub fn finish_drawing_frame(&mut self) {
        self.maybe_take_screenshot();

        let frame = self.current_frame.take().unwrap();
        for ui_event in &frame.ui_events {
            self.dirty = true;
            self.renderer
                .debug_ui_presenter_mut()
                .debug_ui_presenter
                .ui_presenter
                .event_queue
                .push(*ui_event);
        }

        self.renderer.debug_ui_presenter_mut().debug_ui_presenter.ui_presenter.mouse_position =
            self.last_mouse_position.to_f32();

        let mut ui_action = UIAction::None;
        if self.options.ui == UIVisibility::All {
            let intermediate_view = self.renderer.intermediate_dest_texture().view.clone();
            let DebugUiPresenterInfo { device, allocator, debug_ui_presenter } =
                self.renderer.debug_ui_presenter_mut();
            debug_ui_presenter.ui_presenter.set_render_target(Some(intermediate_view));
            self.ui_presenter.update(device,
                                     allocator,
                                     &mut self.window,
                                     debug_ui_presenter,
                                     &mut ui_action,
                                     &mut self.ui_model);
            debug_ui_presenter.draw(device, allocator);
        }

        self.handle_ui_events(frame, &mut ui_action);

        self.renderer.device().end_commands();

        // Blit the intermediate texture to the screen surface using render pass
        if let Some(surface_handle) = self.window.get_current_surface() {
            self.renderer.blit_to_surface(surface_handle.view(), surface_handle.size());
        }
        self.frame_counter += 1;
    }

    fn maybe_take_screenshot(&mut self) {
        match self.pending_screenshot_info.take() {
            None => {}
            Some(ScreenshotInfo { kind: ScreenshotType::PNG, path }) => {
                self.take_raster_screenshot(path)
            }
            Some(ScreenshotInfo { kind: ScreenshotType::SVG, path }) => {
                // FIXME(pcwalton): This won't work on Android.
                let mut writer = BufWriter::new(File::create(path).unwrap());
                self.scene_proxy.copy_scene().export(&mut writer, FileFormat::SVG).unwrap();
            }
        }
    }

    fn handle_ui_events(&mut self, mut frame: Frame, ui_action: &mut UIAction) {
        frame.ui_events = self.renderer
                              .debug_ui_presenter_mut()
                              .debug_ui_presenter
                              .ui_presenter
                              .event_queue
                              .drain();

        self.handle_ui_action(ui_action);

        for ui_event in frame.ui_events {
            if let UIEvent::MouseDragged(position) = ui_event {
                self.camera.transform = self
                    .camera
                    .transform
                    .translate(position.relative.to_f32());
            }
        }
    }

    fn handle_ui_action(&mut self, ui_action: &mut UIAction) {
        match ui_action {
            UIAction::None => {}
            UIAction::ModelChanged => self.dirty = true,
            UIAction::EffectsChanged => {
                let viewport_size = self.window.viewport(View::Mono).size();
                let filters = build_filters(&self.ui_model);
                let (mut scene, _) =
                    self.content.render(viewport_size, &filters, self.camera.transform);
                self.scene_metadata =
                    SceneMetadata::new_clipping_view_box(&mut scene, viewport_size);
                self.last_filter_transform = if filters.is_empty() {
                    None
                } else {
                    Some(self.camera.transform)
                };
                self.scene_proxy.replace_scene(scene);
                self.dirty = true;
            }
            UIAction::RendererLevelChanged => {
                let new_level = if self.ui_model.gpu_rendering_enabled {
                    RendererLevel::D3D11
                } else {
                    RendererLevel::D3D9
                };
                self.renderer.set_level(new_level);
                let actual_level = self.renderer.level();
                self.scene_proxy.set_renderer_level(actual_level);
                self.ui_model.gpu_rendering_enabled = actual_level == RendererLevel::D3D11;
                self.dirty = true;
            }
            UIAction::TakeScreenshot(ref info) => {
                self.pending_screenshot_info = Some((*info).clone());
                self.dirty = true;
            }
            UIAction::ZoomIn => {
                let scale = 1.0 + CAMERA_ZOOM_AMOUNT_2D;
                let center = center_of_window(&self.window_size);
                self.camera.transform = self
                    .camera
                    .transform
                    .translate(-center)
                    .scale(scale)
                    .translate(center);
                self.dirty = true;
            }
            UIAction::ZoomOut => {
                let scale = 1.0 - CAMERA_ZOOM_AMOUNT_2D;
                let center = center_of_window(&self.window_size);
                self.camera.transform = self
                    .camera
                    .transform
                    .translate(-center)
                    .scale(scale)
                    .translate(center);
                self.dirty = true;
            }
            UIAction::ZoomActualSize => {
                let viewport_size = self.window.viewport(View::Mono).size();
                let origin =
                    viewport_size.to_f32() * 0.5 - self.scene_metadata.view_box.size() * 0.5;
                self.camera.transform = Transform2F::from_scale(1.0).translate(origin);
                self.dirty = true;
            }
            UIAction::Rotate(theta) => {
                let old_rotation = self.camera.transform.rotation();
                let center = center_of_window(&self.window_size);
                self.camera.transform = self
                    .camera
                    .transform
                    .translate(-center)
                    .rotate(*theta - old_rotation)
                    .translate(center);
            }
        }
    }
}

#[derive(Clone)]
pub struct Options {
    pub jobs: Option<usize>,
    pub input_path: DataPath,
    pub ui: UIVisibility,
    pub background_color: BackgroundColor,
    pub high_performance_gpu: bool,
    pub renderer_level: Option<RendererLevel>,
    hidden_field_for_future_proofing: (),
}

impl Default for Options {
    fn default() -> Self {
        Options {
            jobs: None,
            input_path: DataPath::Default,
            ui: UIVisibility::All,
            background_color: BackgroundColor::Light,
            high_performance_gpu: false,
            renderer_level: None,
            hidden_field_for_future_proofing: (),
        }
    }
}

impl Options {
    pub fn command_line_overrides(&mut self) {
        let matches = App::new("demo")
            .arg(
                Arg::with_name("jobs")
                    .short("j")
                    .long("jobs")
                    .value_name("THREADS")
                    .takes_value(true)
                    .help("Number of threads to use"),
            )
            .arg(
                Arg::with_name("ui")
                    .short("u")
                    .long("ui")
                    .takes_value(true)
                    .possible_values(&["none", "stats", "all"])
                    .help("How much UI to show"),
            )
            .arg(
                Arg::with_name("background")
                    .short("b")
                    .long("background")
                    .takes_value(true)
                    .possible_values(&["light", "dark", "transparent"])
                    .help("The background color to use"),
            )
            .arg(
                Arg::with_name("high-performance-gpu")
                    .short("g")
                    .long("high-performance-gpu")
                    .help("Use the high-performance (discrete) GPU, if available")
            )
            .arg(
                Arg::with_name("level")
                    .long("level")
                    .short("l")
                    .help("Set the renderer feature level as a Direct3D version equivalent")
                    .takes_value(true)
                    .possible_values(&["9", "11"])
            )
            .arg(
                Arg::with_name("INPUT")
                    .help("Path to the SVG file to render")
                    .index(1),
            )
            .get_matches();

        if let Some(jobs) = matches.value_of("jobs") {
            self.jobs = jobs.parse().ok();
        }

        if let Some(ui) = matches.value_of("ui") {
            self.ui = match ui {
                "none" => UIVisibility::None,
                "stats" => UIVisibility::Stats,
                _ => UIVisibility::All,
            };
        }

        if let Some(background_color) = matches.value_of("background") {
            self.background_color = match background_color {
                "light" => BackgroundColor::Light,
                "dark" => BackgroundColor::Dark,
                _ => BackgroundColor::Transparent,
            };
        }

        if matches.is_present("high-performance-gpu") {
            self.high_performance_gpu = true;
        }

        if let Some(renderer_level) = matches.value_of("level") {
            if renderer_level == "11" {
                self.renderer_level = Some(RendererLevel::D3D11);
            } else if renderer_level == "9" {
                self.renderer_level = Some(RendererLevel::D3D9);
            }
        }

        if let Some(path) = matches.value_of("INPUT") {
            self.input_path = DataPath::Path(PathBuf::from(path));
        };
    }
}

#[derive(Clone, Copy, PartialEq)]
pub enum UIVisibility {
    None,
    Stats,
    All,
}

impl Content {
    fn render(
        &mut self,
        viewport_size: Vector2I,
        filters: &[PatternFilter],
        camera_transform: Transform2F,
    ) -> (Scene, String) {
        match *self {
            Content::Svg(ref tree) => {
                let built_svg = build_svg_tree(tree, viewport_size, filters, camera_transform);
                let message = get_svg_building_message(&built_svg);
                (built_svg.scene, message)
            }
        }
    }
}

fn load_scene(resource_loader: &dyn ResourceLoader,
              input_path: &DataPath,)
              -> Content {
    let data = match *input_path {
        DataPath::Default => resource_loader.slurp(DEFAULT_SVG_VIRTUAL_PATH).unwrap(),
        DataPath::Resource(ref name) => resource_loader.slurp(name).unwrap(),
        DataPath::Path(ref path) => std::fs::read(path).unwrap().into()
    };

    if let Ok(tree) = SvgTree::from_data(&data, &UsvgOptions::default().to_ref()) {
        Content::Svg(tree)
    } else {
        panic!("can't load data");
    }
}

fn build_svg_tree(
    tree: &SvgTree,
    viewport_size: Vector2I,
    filters: &[PatternFilter],
    camera_transform: Transform2F,
) -> SVGScene {
    if filters.is_empty() {
        return SVGScene::from_tree_and_scene(tree, Scene::new());
    }

    let mut scene = Scene::new();
    let mut current_rt_id =
        scene.push_render_target(RenderTarget::new(viewport_size, "Filter0".to_owned()));
    let mut built_svg = SVGScene::from_tree_and_scene(tree, scene);

    let inv_transform = camera_transform.inverse();
    let full_rect = Outline::from_rect(
        inv_transform * RectI::new(vec2i(0, 0), viewport_size).to_f32(),
    );
    for (index, &filter) in filters.iter().enumerate() {
        built_svg.scene.pop_render_target();

        let next_rt_id = if index + 1 < filters.len() {
            Some(built_svg.scene.push_render_target(RenderTarget::new(
                viewport_size,
                format!("Filter{}", index + 1),
            )))
        } else {
            None
        };

        let mut pattern = Pattern::from_render_target(current_rt_id, viewport_size);
        pattern.apply_transform(inv_transform);
        pattern.set_filter(Some(filter));
        let paint_id = built_svg.scene.push_paint(&Paint::from_pattern(pattern));
        built_svg.scene.push_draw_path(DrawPath::new(full_rect.clone(), paint_id));

        if let Some(next_id) = next_rt_id {
            current_rt_id = next_id;
        }
    }

    built_svg
}

fn center_of_window(window_size: &WindowSize) -> Vector2F {
    window_size.device_size().to_f32() * 0.5
}

fn get_svg_building_message(built_svg: &SVGScene) -> String {
    if built_svg.result_flags.is_empty() {
        return String::new();
    }
    format!(
        "Warning: These features in the SVG are unsupported: {}.",
        built_svg.result_flags
    )
}

fn emit_message<W>(
    ui_model: &mut DemoUIModel,
    message_epoch: &mut u32,
    expire_message_event_id: u32,
    message: String,
) where
    W: Window,
{
    if message.is_empty() {
        return;
    }

    ui_model.message = message;
    let expected_epoch = *message_epoch + 1;
    *message_epoch = expected_epoch;
    thread::spawn(move || {
        thread::sleep(Duration::from_secs(MESSAGE_TIMEOUT_SECS));
        W::push_user_event(expire_message_event_id, expected_epoch);
    });
}

struct Frame {
    transform: RenderTransform,
    ui_events: Vec<UIEvent>,
}

impl Frame {
    fn new(transform: RenderTransform, ui_events: Vec<UIEvent>) -> Frame {
        Frame { transform, ui_events }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum BackgroundColor {
    Light = 0,
    Dark = 1,
    Transparent = 2,
}

impl BackgroundColor {
    fn as_str(&self) -> &'static str {
        match *self {
            BackgroundColor::Light => "Light",
            BackgroundColor::Dark => "Dark",
            BackgroundColor::Transparent => "Transparent",
        }
    }
}

struct SceneMetadata {
    view_box: RectF,
}

impl SceneMetadata {
    // FIXME(pcwalton): The fact that this mutates the scene is really ugly!
    // Can we simplify this?
    fn new_clipping_view_box(scene: &mut Scene, viewport_size: Vector2I) -> SceneMetadata {
        let view_box = scene.view_box();
        scene.set_view_box(RectF::new(Vector2F::zero(), viewport_size.to_f32()));
        SceneMetadata { view_box }
    }
}

fn build_filters(ui_model: &DemoUIModel) -> Vec<PatternFilter> {
    let mut filters = Vec::new();
    if ui_model.blur_effect_enabled {
        const BLUR_SIGMA: f32 = 4.0;
        filters.push(PatternFilter::Blur {
            direction: BlurDirection::X,
            sigma: BLUR_SIGMA,
        });
        filters.push(PatternFilter::Blur {
            direction: BlurDirection::Y,
            sigma: BLUR_SIGMA,
        });
    }
    if ui_model.hue_rotate_effect_enabled {
        filters.push(PatternFilter::ColorMatrix(ColorMatrix::hue_rotate(
            std::f32::consts::FRAC_PI_2,
        )));
    }
    if ui_model.grayscale_effect_enabled {
        filters.push(PatternFilter::ColorMatrix(ColorMatrix::saturate(0.0)));
    }
    filters
}
