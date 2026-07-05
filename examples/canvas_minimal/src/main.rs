// pathfinder/examples/canvas_minimal/src/main.rs
//
// Copyright © 2026 The Pathfinder Project Developers.
//
// Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
// http://www.apache.org/licenses/LICENSE-2.0> or the MIT license
// <LICENSE-MIT or http://opensource.org/licenses/MIT>, at your
// option. This file may not be copied, modified, or distributed
// except according to those terms.

use pathfinder_canvas::{Canvas, CanvasFontContext, FillStyle, Path2D};
use pathfinder_color::{ColorF, ColorU};
use pathfinder_content::fill::FillRule;
use pathfinder_content::gradient::Gradient;
use pathfinder_content::pattern::{Image, Pattern};
use pathfinder_geometry::line_segment::LineSegment2F;
use pathfinder_geometry::rect::RectF;
use pathfinder_geometry::vector::{vec2f, vec2i};
use pathfinder_gpu::Device as PathfinderDevice;
use pathfinder_renderer::concurrent::rayon::RayonExecutor;
use pathfinder_renderer::concurrent::scene_proxy::SceneProxy;
use pathfinder_renderer::gpu::options::{DestFramebuffer, RendererLevel, RendererOptions};
use pathfinder_renderer::gpu::renderer::Renderer;
use pathfinder_renderer::options::BuildOptions;
use pathfinder_resources::embedded::EmbeddedResourceLoader;
use pathfinder_resources::ResourceLoader;
use std::sync::Arc;
use winit::event::{Event, WindowEvent};
use winit::event_loop::{ControlFlow, EventLoop};
use winit::window::WindowBuilder;

fn main() {
    // Open a window.
    let event_loop = EventLoop::new().unwrap();
    let window = Arc::new(
        WindowBuilder::new()
            .with_title("Minimal example")
            .with_inner_size(winit::dpi::LogicalSize::new(640.0, 480.0))
            .build(&event_loop)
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
    config.format = wgpu::TextureFormat::Rgba8Unorm;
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

    // Create a Pathfinder renderer.
    let level = RendererLevel::default_for_device(&pathfinder_device);
    let options = RendererOptions {
        dest: DestFramebuffer::full_window(framebuffer_size),
        background_color: Some(ColorF::white()),
        ..RendererOptions::default()
    };
    let resource_loader = EmbeddedResourceLoader::new();
    let mut renderer = Renderer::new(pathfinder_device, &resource_loader, level, options);

    let font_context = CanvasFontContext::from_system_source();

    event_loop
        .run(move |event, window_target| {
            window_target.set_control_flow(ControlFlow::Wait);

            match event {
                Event::WindowEvent {
                    event: WindowEvent::CloseRequested,
                    ..
                } => window_target.exit(),
                Event::WindowEvent {
                    event: WindowEvent::RedrawRequested,
                    ..
                } => {
                    let physical_size = window.inner_size();
                    if physical_size.width == 0 || physical_size.height == 0 {
                        return;
                    }
                    let framebuffer_size =
                        vec2i(physical_size.width as i32, physical_size.height as i32);

                    // Make a canvas. We're going to draw a house.
                    let mut canvas =
                        Canvas::new(framebuffer_size.to_f32()).get_context_2d(font_context.clone());

                    // Set line width.
                    canvas.set_line_width(10.0);

                    // TEST: Clip path.
                    let mut path = Path2D::new();
                    path.ellipse(
                        vec2f(150.0, 150.0),
                        vec2f(100.0, 100.0),
                        0.0,
                        0.0,
                        std::f32::consts::PI * 2.0,
                    );
                    canvas.clip_path(path, FillRule::Winding);

                    // TEST: Draw image.
                    let data = resource_loader.slurp("textures/area-lut.png").unwrap();
                    let img = image::load_from_memory(&data).unwrap();
                    let rgba = img.to_rgba8();
                    let image = Image::from_image_buffer(rgba);
                    let image_size = image.size().to_f32();
                    let pattern = Pattern::from_image(image);
                    canvas.draw_image(pattern, RectF::new(vec2f(0.0, 0.0), image_size));

                    // TEST: Shadow.
                    // Draw walls.
                    canvas.set_shadow_color(ColorU::black());
                    canvas.set_shadow_blur(16.0);
                    canvas.stroke_rect(RectF::new(vec2f(75.0, 140.0), vec2f(150.0, 110.0)));
                    canvas.set_shadow_blur(0.0);

                    // Draw door.
                    canvas.fill_rect(RectF::new(vec2f(130.0, 190.0), vec2f(40.0, 60.0)));

                    // Draw roof.
                    let mut path = Path2D::new();
                    path.move_to(vec2f(50.0, 140.0));
                    path.line_to(vec2f(150.0, 60.0));
                    path.line_to(vec2f(250.0, 140.0));
                    path.close_path();

                    // TEST: Gradient.
                    let mut gradient = Gradient::linear(LineSegment2F::new(
                        vec2f(50.0, 140.0),
                        vec2f(250.0, 140.0),
                    ));
                    gradient.add_color_stop(ColorU::new(255, 0, 0, 255), 0.0);
                    gradient.add_color_stop(ColorU::new(0, 0, 255, 255), 0.5);
                    gradient.add_color_stop(ColorU::new(0, 0, 255, 0), 1.0);
                    canvas.set_stroke_style(FillStyle::Gradient(gradient));
                    canvas.stroke_path(path);

                    // Render the canvas to screen.
                    let mut scene = SceneProxy::from_scene(
                        canvas.into_canvas().into_scene(),
                        renderer.level(),
                        RayonExecutor,
                    );

                    renderer.options_mut().dest = DestFramebuffer::full_window(framebuffer_size);
                    scene.build_and_render(&mut renderer, BuildOptions::default());

                    // Release renderer allocated GPU resources.
                    renderer.device().end_commands();

                    // Blit the intermediate texture to the surface.
                    match surface.get_current_texture() {
                        wgpu::CurrentSurfaceTexture::Success(surface_texture) => {
                            let view = surface_texture
                                .texture
                                .create_view(&wgpu::TextureViewDescriptor::default());
                            renderer.blit_to_surface(&view, framebuffer_size);
                            surface_texture.present();
                        }
                        _ => {}
                    }
                }
                Event::WindowEvent {
                    event: WindowEvent::Resized(physical_size),
                    ..
                } => {
                    if physical_size.width > 0 && physical_size.height > 0 {
                        config.width = physical_size.width;
                        config.height = physical_size.height;
                        surface.configure(&device, &config);
                        window.request_redraw();
                    }
                }
                Event::AboutToWait => {
                    window.request_redraw();
                }
                _ => {}
            }
        })
        .unwrap();
}
