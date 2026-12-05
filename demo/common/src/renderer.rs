// pathfinder/demo/common/src/renderer.rs
//
// Copyright © 2019 The Pathfinder Project Developers.
//
// Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
// http://www.apache.org/licenses/LICENSE-2.0> or the MIT license
// <LICENSE-MIT or http://opensource.org/licenses/MIT>, at your
// option. This file may not be copied, modified, or distributed
// except according to those terms.

//! Rendering functionality for the demo.

use crate::window::{View, Window};
use crate::{DemoApp, UIVisibility};
use image::ColorType;
use pathfinder_geometry::rect::RectI;
use pathfinder_geometry::vector::Vector2I;
use pathfinder_gpu::TextureData;
use pathfinder_renderer::gpu::options::{DestFramebuffer, RendererOptions};
use std::path::PathBuf;

impl<W> DemoApp<W> where W: Window {
    pub fn prepare_frame_rendering(&mut self) -> u32 {
        // Make the context current.
        self.window.make_current(View::Mono);

        let clear_color = Some(self.ui_model.background_color().to_f32());
        let window_size = self.window_size.device_size();
        *self.renderer.options_mut() = RendererOptions {
            dest: DestFramebuffer::Default {
                viewport: self.window.viewport(View::Mono),
                window_size,
            },
            background_color: clear_color,
            show_debug_ui: self.options.ui != UIVisibility::None,
        };

        1
    }

    pub fn draw_scene(&mut self) {
        self.window.make_current(View::Mono);
        self.render_vector_scene();
    }

    pub fn begin_compositing(&mut self) {
        self.renderer.device().begin_commands();
    }

    pub fn composite_scene(&mut self, _render_scene_index: u32) {}

    #[allow(deprecated)]
    fn render_vector_scene(&mut self) {
        self.renderer.device().begin_commands();
        self.renderer.disable_depth();

        // Issue render commands!
        self.scene_proxy.render(&mut self.renderer);

        self.renderer.device().end_commands();
    }

    pub fn take_raster_screenshot(&mut self, path: PathBuf) {
        let drawable_size = self.window_size.device_size();
        let viewport = RectI::new(Vector2I::default(), drawable_size);
        let texture = self.renderer.intermediate_dest_texture();
        let texture_data_receiver =
            self.renderer.device().read_texture_pixels(texture, viewport);
        let pixels = match self.renderer.device().recv_texture_data(&texture_data_receiver) {
            TextureData::U8(pixels) => pixels,
            _ => panic!("Unexpected pixel format for screenshot!"),
        };
        image::save_buffer(
            path,
            &pixels,
            drawable_size.x() as u32,
            drawable_size.y() as u32,
            ColorType::Rgba8,
        )
        .unwrap();
    }
}
