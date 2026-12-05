// pathfinder/demo/android/rust/src/lib.rs
//
// Copyright © 2019 The Pathfinder Project Developers.
//
// Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
// http://www.apache.org/licenses/LICENSE-2.0> or the MIT license
// <LICENSE-MIT or http://opensource.org/licenses/MIT>, at your
// option. This file may not be copied, modified, or distributed
// except according to those terms.

#[macro_use]
extern crate lazy_static;

use jni::objects::{GlobalRef, JByteBuffer, JClass, JObject, JString, JValue};
use jni::{JNIEnv, JavaVM};
use pathfinder_demo::window::{DataPath, Event, SurfaceTextureHandle, View, Window, WindowSize};
use pathfinder_demo::{DemoApp, Options};
use pathfinder_geometry::rect::RectI;
use pathfinder_geometry::vector::{vec2i, Vector2I};
use pathfinder_gpu::{Device as PathfinderDevice, Texture};
use pathfinder_resources::ResourceLoader;
use raw_window_handle::{
    AndroidDisplayHandle, AndroidNdkWindowHandle, RawDisplayHandle, RawWindowHandle,
};
use std::cell::RefCell;
use std::io::Error as IOError;
use std::mem;
use std::os::raw::c_void;
use std::path::PathBuf;
use std::ptr::NonNull;
use std::sync::{Arc, Mutex};

#[link(name = "android")]
extern "C" {
    fn ANativeWindow_fromSurface(
        env: *mut jni::sys::JNIEnv,
        surface: jni::sys::jobject,
    ) -> *mut c_void;
    fn ANativeWindow_release(window: *mut c_void);
}

#[link(name = "log")]
extern "C" {
    fn __android_log_write(
        prio: std::os::raw::c_int,
        tag: *const std::os::raw::c_char,
        text: *const std::os::raw::c_char,
    ) -> std::os::raw::c_int;
}

fn log_android(msg: &str) {
    if let (Ok(tag), Ok(text)) = (
        std::ffi::CString::new("PathfinderRust"),
        std::ffi::CString::new(msg),
    ) {
        unsafe {
            __android_log_write(6, tag.as_ptr(), text.as_ptr());
        }
    }
}

lazy_static! {
    static ref EVENT_QUEUE: Mutex<Vec<Event>> = Mutex::new(vec![]);
}

thread_local! {
    static DEMO_APP: RefCell<Option<DemoApp<WindowImpl>>> = RefCell::new(None);
    static JAVA_ACTIVITY: RefCell<Option<JavaActivity>> = RefCell::new(None);
    static JAVA_RESOURCE_LOADER: RefCell<Option<JavaResourceLoader>> = RefCell::new(None);
}

static RESOURCE_LOADER: AndroidResourceLoader = AndroidResourceLoader;

#[no_mangle]
pub unsafe extern "system" fn Java_graphics_pathfinder_pathfinderdemo_PathfinderDemoRenderer_init(
    env: JNIEnv,
    _class: JClass,
    activity: JObject,
    loader: JObject,
    surface: JObject,
    width: i32,
    height: i32,
    scale_factor: f32,
) {
    std::panic::set_hook(Box::new(|info| {
        log_android(&format!("PANIC: {}", info));
    }));

    let native_window = ANativeWindow_fromSurface(env.get_native_interface(), surface.into_inner());
    let Some(native_window_ptr) = NonNull::new(native_window) else {
        return;
    };

    JAVA_ACTIVITY.with(|java_activity| {
        *java_activity.borrow_mut() = Some(JavaActivity::new(env.clone(), activity));
    });
    JAVA_RESOURCE_LOADER.with(|java_resource_loader| {
        *java_resource_loader.borrow_mut() = Some(JavaResourceLoader::new(env, loader));
    });

    let instance = wgpu::Instance::default();
    let raw_display_handle = RawDisplayHandle::Android(AndroidDisplayHandle::new());
    let raw_window_handle =
        RawWindowHandle::AndroidNdk(AndroidNdkWindowHandle::new(native_window_ptr));
    let wgpu_surface = instance
        .create_surface_unsafe(wgpu::SurfaceTargetUnsafe::RawHandle {
            raw_display_handle: Some(raw_display_handle),
            raw_window_handle,
        })
        .expect("Failed to create wgpu surface from ANativeWindow");

    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface: Some(&wgpu_surface),
        force_fallback_adapter: false,
    }))
    .expect("Failed to find an appropriate wgpu adapter");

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
    .expect("Failed to create wgpu device");

    let device = Arc::new(device);
    let queue = Arc::new(queue);

    let pathfinder_device = PathfinderDevice::new(
        device.clone(),
        queue.clone(),
        adapter.get_info().name,
        adapter.get_info().backend.to_str().to_string(),
    );

    let mut config = wgpu_surface
        .get_default_config(&adapter, width.max(1) as u32, height.max(1) as u32)
        .expect("Surface is not supported by adapter");
    let surface_caps = wgpu_surface.get_capabilities(&adapter);
    config.format = surface_caps
        .formats
        .iter()
        .copied()
        .find(|f| !f.is_srgb())
        .unwrap_or(config.format);
    wgpu_surface.configure(&device, &config);

    let surface_format = config.format;
    let window = WindowImpl {
        native_window,
        surface: wgpu_surface,
        device,
        queue,
        pathfinder_device,
        config: RefCell::new(config),
        scale_factor: scale_factor.max(1.0),
    };
    let window_size = WindowSize {
        physical_size: vec2i(width, height),
        scale_factor: scale_factor.max(1.0),
    };
    let options = Options::default();

    DEMO_APP.with(|demo_app| {
        let mut app = DemoApp::new(window, window_size, options);
        app.set_surface_format(surface_format);
        *demo_app.borrow_mut() = Some(app);
    });
}

#[no_mangle]
pub unsafe extern "system" fn Java_graphics_pathfinder_pathfinderdemo_PathfinderDemoRenderer_renderFrame(
    _env: JNIEnv,
    _class: JClass,
) {
    DEMO_APP.with(|demo_app| {
        let mut event_queue = EVENT_QUEUE.lock().unwrap();
        let events = mem::replace(&mut *event_queue, vec![]);
        drop(event_queue);

        if let Some(ref mut demo_app) = *demo_app.borrow_mut() {
            let scene_count = demo_app.prepare_frame(events);
            demo_app.draw_scene();
            demo_app.begin_compositing();
            for scene_index in 0..scene_count {
                demo_app.composite_scene(scene_index);
            }
            demo_app.finish_drawing_frame();
        }
    })
}

#[no_mangle]
pub unsafe extern "system" fn Java_graphics_pathfinder_pathfinderdemo_PathfinderDemoRenderer_shutdown(
    _env: JNIEnv,
    _class: JClass,
) {
    DEMO_APP.with(|demo_app| {
        *demo_app.borrow_mut() = None;
    });
    JAVA_ACTIVITY.with(|java_activity| {
        *java_activity.borrow_mut() = None;
    });
    JAVA_RESOURCE_LOADER.with(|java_resource_loader| {
        *java_resource_loader.borrow_mut() = None;
    });
}

#[no_mangle]
pub unsafe extern "system" fn Java_graphics_pathfinder_pathfinderdemo_PathfinderDemoRenderer_pushWindowResizedEvent(
    _env: JNIEnv,
    _class: JClass,
    width: i32,
    height: i32,
    scale_factor: f32,
) {
    if width <= 0 || height <= 0 {
        return;
    }
    DEMO_APP.with(|demo_app| {
        if let Some(ref mut demo_app) = *demo_app.borrow_mut() {
            let mut config = demo_app.window.config.borrow_mut();
            config.width = width as u32;
            config.height = height as u32;
            demo_app.window.surface.configure(&demo_app.window.device, &config);
        }
    });
    EVENT_QUEUE
        .lock()
        .unwrap()
        .push(Event::WindowResized(WindowSize {
            physical_size: vec2i(width, height),
            scale_factor: scale_factor.max(1.0),
        }))
}

#[no_mangle]
pub unsafe extern "system" fn Java_graphics_pathfinder_pathfinderdemo_PathfinderDemoRenderer_pushMouseDownEvent(
    _: JNIEnv,
    _: JClass,
    x: i32,
    y: i32,
) {
    EVENT_QUEUE.lock().unwrap().push(Event::MouseDown(vec2i(x, y)))
}

#[no_mangle]
pub unsafe extern "system" fn Java_graphics_pathfinder_pathfinderdemo_PathfinderDemoRenderer_pushMouseUpEvent(
    _: JNIEnv,
    _: JClass,
) {
    EVENT_QUEUE.lock().unwrap().push(Event::MouseUp)
}

#[no_mangle]
pub unsafe extern "system" fn Java_graphics_pathfinder_pathfinderdemo_PathfinderDemoRenderer_pushMouseDraggedEvent(
    _: JNIEnv,
    _: JClass,
    x: i32,
    y: i32,
) {
    EVENT_QUEUE
        .lock()
        .unwrap()
        .push(Event::MouseDragged(vec2i(x, y)))
}

#[no_mangle]
pub unsafe extern "system" fn Java_graphics_pathfinder_pathfinderdemo_PathfinderDemoRenderer_pushZoomEvent(
    _: JNIEnv,
    _: JClass,
    factor: f32,
    center_x: i32,
    center_y: i32,
) {
    EVENT_QUEUE
        .lock()
        .unwrap()
        .push(Event::Zoom(factor, vec2i(center_x, center_y)))
}

#[no_mangle]
pub unsafe extern "system" fn Java_graphics_pathfinder_pathfinderdemo_PathfinderDemoRenderer_pushOpenSVGEvent(
    env: JNIEnv,
    _: JClass,
    string: JObject,
) {
    let string: String = env.get_string(JString::from(string)).unwrap().into();
    EVENT_QUEUE
        .lock()
        .unwrap()
        .push(Event::OpenData(DataPath::Resource(string)))
}

struct WindowImpl {
    native_window: *mut c_void,
    surface: wgpu::Surface<'static>,
    device: Arc<wgpu::Device>,
    #[allow(dead_code)]
    queue: Arc<wgpu::Queue>,
    pathfinder_device: PathfinderDevice,
    config: RefCell<wgpu::SurfaceConfiguration>,
    #[allow(dead_code)]
    scale_factor: f32,
}

impl Drop for WindowImpl {
    fn drop(&mut self) {
        if !self.native_window.is_null() {
            unsafe {
                ANativeWindow_release(self.native_window);
            }
            self.native_window = std::ptr::null_mut();
        }
    }
}

impl Window for WindowImpl {
    fn device(&self) -> &PathfinderDevice {
        &self.pathfinder_device
    }

    fn present(&mut self) {}

    fn present_texture(&mut self, _texture: &Texture) {}

    fn get_current_surface(&mut self) -> Option<SurfaceTextureHandle> {
        let surface_texture = match self.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(st) => st,
            wgpu::CurrentSurfaceTexture::Suboptimal(st) => st,
            wgpu::CurrentSurfaceTexture::Timeout => return None,
            wgpu::CurrentSurfaceTexture::Outdated => {
                let config = self.config.borrow().clone();
                self.surface.configure(self.device.as_ref(), &config);
                return None;
            }
            wgpu::CurrentSurfaceTexture::Lost
            | wgpu::CurrentSurfaceTexture::Occluded
            | wgpu::CurrentSurfaceTexture::Validation => return None,
        };

        let config = self.config.borrow();
        let size = vec2i(config.width as i32, config.height as i32);
        Some(SurfaceTextureHandle::new(surface_texture, size))
    }

    fn make_current(&mut self, _view: View) {}

    fn viewport(&self, _view: View) -> RectI {
        let config = self.config.borrow();
        RectI::new(
            Vector2I::zero(),
            vec2i(config.width as i32, config.height as i32),
        )
    }

    fn resource_loader(&self) -> &dyn ResourceLoader {
        &RESOURCE_LOADER
    }

    fn create_user_event_id(&self) -> u32 {
        0
    }

    fn push_user_event(_message_type: u32, _message_data: u32) {}

    fn present_open_svg_dialog(&mut self) {
        JAVA_ACTIVITY.with(|java_activity| {
            let mut java_activity = java_activity.borrow_mut();
            let java_activity = java_activity.as_mut().unwrap();
            let env = java_activity.vm.get_env().unwrap();
            env.call_method(
                java_activity.activity.as_obj(),
                "presentOpenSVGDialog",
                "()V",
                &[],
            )
            .unwrap();
        });
    }

    fn run_save_dialog(&self, _extension: &str) -> Result<PathBuf, ()> {
        Err(())
    }
}

struct AndroidResourceLoader;

impl ResourceLoader for AndroidResourceLoader {
    fn slurp(&self, path: &str) -> Result<Vec<u8>, IOError> {
        JAVA_RESOURCE_LOADER.with(|java_resource_loader| {
            let java_resource_loader = java_resource_loader.borrow();
            let java_resource_loader = java_resource_loader.as_ref().unwrap();
            let loader = java_resource_loader.loader.as_obj();
            let env = java_resource_loader.vm.get_env().unwrap();
            match env
                .call_method(
                    loader,
                    "slurp",
                    "(Ljava/lang/String;)Ljava/nio/ByteBuffer;",
                    &[JValue::Object(*env.new_string(path).unwrap())],
                )
                .unwrap()
            {
                JValue::Object(object) => {
                    if object.is_null() {
                        return Err(IOError::new(
                            std::io::ErrorKind::NotFound,
                            format!("Resource not found: {}", path),
                        ));
                    }
                    let byte_buffer = JByteBuffer::from(object);
                    Ok(Vec::from(
                        env.get_direct_buffer_address(byte_buffer).unwrap(),
                    ))
                }
                _ => panic!("Unexpected return value!"),
            }
        })
    }
}

struct JavaActivity {
    activity: GlobalRef,
    vm: JavaVM,
}

impl JavaActivity {
    fn new(env: JNIEnv, activity: JObject) -> JavaActivity {
        JavaActivity {
            activity: env.new_global_ref(activity).unwrap(),
            vm: env.get_java_vm().unwrap(),
        }
    }
}

struct JavaResourceLoader {
    loader: GlobalRef,
    vm: JavaVM,
}

impl JavaResourceLoader {
    fn new(env: JNIEnv, loader: JObject) -> JavaResourceLoader {
        JavaResourceLoader {
            loader: env.new_global_ref(loader).unwrap(),
            vm: env.get_java_vm().unwrap(),
        }
    }
}
