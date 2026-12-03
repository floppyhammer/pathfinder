// pathfinder/examples/canvas_moire/src/main.rs
//
// Copyright © 2026 The Pathfinder Project Developers.
//
// Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
// http://www.apache.org/licenses/LICENSE-2.0> or the MIT license
// <LICENSE-MIT or http://opensource.org/licenses/MIT>, at your
// option. This file may not be copied, modified, or distributed
// except according to those terms.

use pathfinder_canvas::{Canvas, CanvasFontContext, CanvasRenderingContext2D, FillStyle, Path2D};
use pathfinder_color::{ColorF, ColorU};
use pathfinder_geometry::vector::{vec2f, vec2i, Vector2F, Vector2I};
use pathfinder_gpu::Device as PathfinderDevice;
use pathfinder_renderer::concurrent::rayon::RayonExecutor;
use pathfinder_renderer::concurrent::scene_proxy::SceneProxy;
use pathfinder_renderer::gpu::options::{DestFramebuffer, RendererLevel, RendererOptions};
use pathfinder_renderer::gpu::renderer::Renderer;
use pathfinder_renderer::options::BuildOptions;
use pathfinder_resources::embedded::EmbeddedResourceLoader;
use std::f32;
use std::f32::consts::PI;
use std::sync::Arc;
use winit::application::ApplicationHandler;
use winit::event::WindowEvent;
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::window::{Window, WindowId};

const VELOCITY: f32 = 0.02;
const OUTER_RADIUS: f32 = 64.0;
const INNER_RADIUS: f32 = 48.0;

// FIXME(pcwalton): Adding more circles causes clipping problems. Fix them!
const CIRCLE_COUNT: u32 = 12;

const CIRCLE_SPACING: f32 = 48.0;
const CIRCLE_THICKNESS: f32 = 16.0;

const COLOR_CYCLE_SPEED: f32 = 0.0025;

struct MoireApp {
    window: Option<Arc<Window>>,
    surface: Option<wgpu::Surface<'static>>,
    device: Option<Arc<wgpu::Device>>,
    config: Option<wgpu::SurfaceConfiguration>,
    moire_renderer: Option<MoireRenderer>,
}

impl ApplicationHandler for MoireApp {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_some() {
            return;
        }

        let window_size = vec2i(1067, 800);
        let window = Arc::new(
            event_loop
                .create_window(
                    Window::default_attributes()
                        .with_title("Moire example")
                        .with_inner_size(winit::dpi::LogicalSize::new(
                            window_size.x() as f64,
                            window_size.y() as f64,
                        )),
                )
                .unwrap(),
        );

        // Create a wgpu instance, surface, adapter, device, and queue.
        let instance = wgpu::Instance::default();
        let surface = instance.create_surface(window.clone()).unwrap();
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::LowPower,
            compatible_surface: Some(&surface),
            force_fallback_adapter: false,
        }))
        .unwrap();

        let mut required_features = wgpu::Features::empty();
        if adapter
            .features()
            .contains(wgpu::Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES)
        {
            required_features |= wgpu::Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES;
        }

        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: None,
            required_features,
            required_limits: wgpu::Limits::default(),
            memory_hints: Default::default(),
            experimental_features: wgpu::ExperimentalFeatures::disabled(),
            trace: wgpu::Trace::default(),
        }))
        .unwrap();

        let device = Arc::new(device);
        let queue = Arc::new(queue);

        // Configure the surface.
        let mut config = surface
            .get_default_config(
                &adapter,
                window.inner_size().width,
                window.inner_size().height,
            )
            .unwrap();
        let surface_caps = surface.get_capabilities(&adapter);
        config.format = surface_caps
            .formats
            .iter()
            .copied()
            .find(|f| !f.is_srgb())
            .unwrap_or(config.format);
        surface.configure(&device, &config);

        // Create a Pathfinder GPU device.
        let pathfinder_device = PathfinderDevice::new(
            device.clone(),
            queue.clone(),
            adapter.get_info().name,
            adapter.get_info().backend.to_str().to_string(),
        );

        // Get the real size of the window, taking HiDPI into account.
        let physical_size = window.inner_size();
        let framebuffer_size = vec2i(physical_size.width as i32, physical_size.height as i32);

        // Create our renderers.
        let level = RendererLevel::default_for_device(&pathfinder_device);
        let options = RendererOptions {
            background_color: Some(ColorF::white()),
            dest: DestFramebuffer::full_window(framebuffer_size),
            ..RendererOptions::default()
        };
        let mut renderer = Renderer::new(pathfinder_device, &EmbeddedResourceLoader, level, options);
        renderer.set_surface_format(&EmbeddedResourceLoader, config.format);
        let moire_renderer = MoireRenderer::new(renderer, window_size, framebuffer_size);

        self.window = Some(window);
        self.surface = Some(surface);
        self.device = Some(device);
        self.config = Some(config);
        self.moire_renderer = Some(moire_renderer);
    }

    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        _window_id: WindowId,
        event: WindowEvent,
    ) {
        let (Some(window), Some(surface), Some(device), Some(config), Some(moire_renderer)) = (
            self.window.as_ref(),
            self.surface.as_ref(),
            self.device.as_ref(),
            self.config.as_mut(),
            self.moire_renderer.as_mut(),
        ) else {
            return;
        };

        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::RedrawRequested => {
                let physical_size = window.inner_size();
                if physical_size.width == 0 || physical_size.height == 0 {
                    return;
                }
                let framebuffer_size =
                    vec2i(physical_size.width as i32, physical_size.height as i32);
                moire_renderer.drawable_size = framebuffer_size;
                moire_renderer.device_pixel_ratio =
                    framebuffer_size.x() as f32 / moire_renderer.window_size.x() as f32;

                moire_renderer.render();

                // Release renderer allocated GPU resources.
                moire_renderer.renderer.device().end_commands();

                // Blit to the surface.
                match surface.get_current_texture() {
                    wgpu::CurrentSurfaceTexture::Success(surface_texture) => {
                        let view = surface_texture
                            .texture
                            .create_view(&wgpu::TextureViewDescriptor::default());
                        moire_renderer
                            .renderer
                            .blit_to_surface(&view, framebuffer_size);
                        surface_texture.present();
                    }
                    _ => {}
                }
            }
            WindowEvent::Resized(physical_size) => {
                if physical_size.width > 0 && physical_size.height > 0 {
                    config.width = physical_size.width;
                    config.height = physical_size.height;
                    surface.configure(device, config);
                    moire_renderer.renderer.dest_framebuffer_size_changed();
                    window.request_redraw();
                }
            }
            _ => {}
        }
    }

    fn about_to_wait(&mut self, _event_loop: &ActiveEventLoop) {
        if let Some(window) = self.window.as_ref() {
            window.request_redraw();
        }
    }
}

fn main() {
    // Open a window.
    let event_loop = EventLoop::new().unwrap();
    event_loop.set_control_flow(ControlFlow::Poll);

    let mut app = MoireApp {
        window: None,
        surface: None,
        device: None,
        config: None,
        moire_renderer: None,
    };
    event_loop.run_app(&mut app).unwrap();
}

struct MoireRenderer {
    renderer: Renderer,
    font_context: CanvasFontContext,
    scene: SceneProxy,
    frame: i32,
    window_size: Vector2I,
    drawable_size: Vector2I,
    device_pixel_ratio: f32,
    colors: ColorGradient,
}

impl MoireRenderer {
    fn new(renderer: Renderer, window_size: Vector2I, drawable_size: Vector2I) -> MoireRenderer {
        let level = renderer.level();
        MoireRenderer {
            renderer,
            font_context: CanvasFontContext::from_system_source(),
            scene: SceneProxy::new(level, RayonExecutor),
            frame: 0,
            window_size,
            drawable_size,
            device_pixel_ratio: drawable_size.x() as f32 / window_size.x() as f32,
            colors: ColorGradient::new(),
        }
    }

    fn render(&mut self) {
        // Calculate animation values.
        let time = self.frame as f32;
        let (sin_time, cos_time) = (f32::sin(time * VELOCITY), f32::cos(time * VELOCITY));
        let color_time = time * COLOR_CYCLE_SPEED;
        let background_color = self.colors.sample(color_time);
        let foreground_color = self.colors.sample(color_time + 0.5);

        // Calculate outer and inner circle centers (circle and Leminscate of Gerono respectively).
        let window_center = self.window_size.to_f32() * 0.5;
        let outer_center = window_center + vec2f(sin_time, cos_time) * OUTER_RADIUS;
        let inner_center = window_center + vec2f(1.0, sin_time) * (cos_time * INNER_RADIUS);

        // Clear to background color.
        self.renderer.options_mut().background_color = Some(background_color);

        // Make a canvas.
        let mut canvas =
            Canvas::new(self.drawable_size.to_f32()).get_context_2d(self.font_context.clone());
        canvas.set_line_width(CIRCLE_THICKNESS * self.device_pixel_ratio);
        canvas.set_stroke_style(FillStyle::Color(foreground_color.to_u8()));
        canvas.set_global_alpha(0.75);

        // Draw circles.
        self.draw_circles(&mut canvas, outer_center);
        self.draw_circles(&mut canvas, inner_center);

        // Build and render scene.
        self.scene.replace_scene(canvas.into_canvas().into_scene());

        self.renderer.options_mut().dest = DestFramebuffer::full_window(self.drawable_size);
        self.scene
            .build_and_render(&mut self.renderer, BuildOptions::default());

        self.frame += 1;
    }

    fn draw_circles(&self, canvas: &mut CanvasRenderingContext2D, mut center: Vector2F) {
        center *= self.device_pixel_ratio;
        for index in 0..CIRCLE_COUNT {
            let radius = (index + 1) as f32 * CIRCLE_SPACING * self.device_pixel_ratio;
            let mut path = Path2D::new();
            path.ellipse(center, radius, 0.0, 0.0, PI * 2.0);
            canvas.stroke_path(path);
        }
    }
}

struct ColorGradient([ColorF; 5]);

impl ColorGradient {
    fn new() -> ColorGradient {
        // Extracted from https://stock.adobe.com/69426938/
        ColorGradient([
            ColorU::from_u32(0x024873ff).to_f32(),
            ColorU::from_u32(0x03658cff).to_f32(),
            ColorU::from_u32(0x0388a6ff).to_f32(),
            ColorU::from_u32(0xf28e6bff).to_f32(),
            ColorU::from_u32(0xd95a4eff).to_f32(),
        ])
    }

    fn sample(&self, mut t: f32) -> ColorF {
        let count = self.0.len();
        t *= count as f32;
        let (lo, hi) = (t.floor() as usize % count, t.ceil() as usize % count);
        self.0[lo].lerp(self.0[hi], f32::fract(t))
    }
}
