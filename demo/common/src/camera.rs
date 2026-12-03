// pathfinder/demo/common/src/camera.rs
//
// Copyright © 2019 The Pathfinder Project Developers.
//
// Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
// http://www.apache.org/licenses/LICENSE-2.0> or the MIT license
// <LICENSE-MIT or http://opensource.org/licenses/MIT>, at your
// option. This file may not be copied, modified, or distributed
// except according to those terms.

//! Camera management code for the demo.

use pathfinder_geometry::rect::RectF;
use pathfinder_geometry::transform2d::Transform2F;
use pathfinder_geometry::vector::Vector2I;

pub struct Camera {
    pub transform: Transform2F,
}

impl Camera {
    pub fn new(view_box: RectF, viewport_size: Vector2I) -> Camera {
        let scale = i32::min(viewport_size.x(), viewport_size.y()) as f32 *
            scale_factor_for_view_box(view_box);
        let origin = viewport_size.to_f32() * 0.5 - view_box.size() * (scale * 0.5);
        Camera {
            transform: Transform2F::from_scale(scale).translate(origin),
        }
    }
}

pub fn scale_factor_for_view_box(view_box: RectF) -> f32 {
    1.0 / f32::min(view_box.size().x(), view_box.size().y())
}
