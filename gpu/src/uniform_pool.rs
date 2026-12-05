// pathfinder/gpu/src/uniform_pool.rs
//
// Copyright © 2026 The Pathfinder Project Developers.
//
// Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
// http://www.apache.org/licenses/LICENSE-2.0> or the MIT license
// <LICENSE-MIT or http://opensource.org/licenses/MIT>, at your
// option. This file may not be copied, modified, or distributed
// except according to those terms.

//! A ring-buffered uniform staging pool for high-frequency per-draw uniforms
//! using `has_dynamic_offset: true` bind groups.

/// Default size of each uniform ring chunk (256 KiB = 1024 slots at 256-byte alignment).
const DEFAULT_CHUNK_SIZE: u64 = 256 * 1024;

/// Number of `queue.submit()` calls to wait before reusing a uniform chunk.
const MAX_SUBMITS_IN_FLIGHT: u64 = 4;

struct UniformChunk {
    id: u64,
    buffer: wgpu::Buffer,
    size: u64,
    cursor: u64,
    last_used_submit: Option<u64>,
}

/// A sub-allocation inside a [`UniformPool`] chunk.
pub struct UniformAllocation {
    /// Stable identifier of the backing [`wgpu::Buffer`] chunk (suitable as a BindGroup cache key).
    pub chunk_id: u64,
    /// The backing uniform buffer.
    pub buffer: wgpu::Buffer,
    /// Dynamic byte offset to pass to `RenderPass::set_bind_group`.
    pub offset: u32,
    /// Byte size of the allocated uniform struct.
    pub size: u64,
}

/// Ring-buffered pool of uniform buffers that avoids per-draw buffer/bind-group creation
/// and prevents `queue.write_buffer` overwrite hazards within and across submissions.
pub struct UniformPool {
    chunks: Vec<UniformChunk>,
    active_chunk_index: Option<usize>,
    next_chunk_id: u64,
    current_submit: u64,
    min_alignment: u64,
    default_chunk_size: u64,
}

impl UniformPool {
    pub fn new(device: &wgpu::Device) -> UniformPool {
        let min_alignment = (device.limits().min_uniform_buffer_offset_alignment as u64).max(32);
        UniformPool {
            chunks: Vec::new(),
            active_chunk_index: None,
            next_chunk_id: 0,
            current_submit: 0,
            min_alignment,
            default_chunk_size: DEFAULT_CHUNK_SIZE,
        }
    }

    pub fn allocate<T: bytemuck::Pod>(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        data: &T,
    ) -> UniformAllocation {
        self.allocate_bytes(device, queue, bytemuck::bytes_of(data))
    }

    pub fn allocate_bytes(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        bytes: &[u8],
    ) -> UniformAllocation {
        let raw_size = bytes.len() as u64;
        let aligned_size = align_up(raw_size.max(1), self.min_alignment);

        let chunk_idx = self.ensure_active_chunk(device, aligned_size);
        let chunk = &mut self.chunks[chunk_idx];
        let offset = chunk.cursor;
        chunk.cursor += aligned_size;

        queue.write_buffer(&chunk.buffer, offset, bytes);

        UniformAllocation {
            chunk_id: chunk.id,
            buffer: chunk.buffer.clone(),
            offset: offset as u32,
            size: raw_size,
        }
    }

    /// Must be called whenever the command queue is submitted (`Device::end_commands`).
    /// Retires the active chunk so the next submission writes to a fresh chunk,
    /// preventing `queue.write_buffer` from racing with in-flight GPU work.
    pub fn on_submit(&mut self) {
        if let Some(idx) = self.active_chunk_index {
            if self.chunks[idx].cursor > 0 {
                self.chunks[idx].last_used_submit = Some(self.current_submit);
                self.active_chunk_index = None;
            }
        }
        self.current_submit += 1;
    }

    fn ensure_active_chunk(&mut self, device: &wgpu::Device, required_size: u64) -> usize {
        if let Some(idx) = self.active_chunk_index {
            let chunk = &self.chunks[idx];
            if chunk.cursor + required_size <= chunk.size {
                return idx;
            }
            // Current chunk is full; retire it for this submission.
            self.chunks[idx].last_used_submit = Some(self.current_submit);
            self.active_chunk_index = None;
        }

        // Try to recycle a chunk that has been idle for at least MAX_SUBMITS_IN_FLIGHT submits.
        for (idx, chunk) in self.chunks.iter_mut().enumerate() {
            let is_free = match chunk.last_used_submit {
                None => true,
                Some(submit) => self.current_submit.saturating_sub(submit) >= MAX_SUBMITS_IN_FLIGHT,
            };
            if is_free && chunk.size >= required_size {
                chunk.cursor = 0;
                chunk.last_used_submit = None;
                self.active_chunk_index = Some(idx);
                return idx;
            }
        }

        // Allocate a new chunk.
        let size = self.default_chunk_size.max(required_size);
        let id = self.next_chunk_id;
        self.next_chunk_id += 1;

        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Uniform Ring Pool Chunk"),
            size,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        self.chunks.push(UniformChunk {
            id,
            buffer,
            size,
            cursor: 0,
            last_used_submit: None,
        });
        let idx = self.chunks.len() - 1;
        self.active_chunk_index = Some(idx);
        idx
    }
}

#[inline]
fn align_up(value: u64, alignment: u64) -> u64 {
    debug_assert!(alignment.is_power_of_two());
    (value + alignment - 1) & !(alignment - 1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_align_up() {
        assert_eq!(align_up(1, 256), 256);
        assert_eq!(align_up(16, 256), 256);
        assert_eq!(align_up(256, 256), 256);
        assert_eq!(align_up(257, 256), 512);
        assert_eq!(align_up(64, 32), 64);
    }

    #[test]
    fn test_uniform_pool_ring_and_recycling() {
        let instance = wgpu::Instance::default();
        let adapter = match futures_or_block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default())) {
            Ok(a) => a,
            Err(_) => return, // Skip if no GPU adapter in test environment.
        };
        let (device, queue) = match futures_or_block_on(adapter.request_device(&wgpu::DeviceDescriptor::default())) {
            Ok(dq) => dq,
            Err(_) => return,
        };

        let mut pool = UniformPool::new(&device);
        let min_align = pool.min_alignment;
        // Use a small chunk size for testing rollover & recycling.
        pool.default_chunk_size = min_align * 2;

        // Two allocations fit in chunk 0.
        let a0 = pool.allocate(&device, &queue, &[1.0f32, 0.0, 0.0, 1.0]);
        let a1 = pool.allocate(&device, &queue, &[0.0f32, 1.0, 0.0, 1.0]);
        assert_eq!(a0.chunk_id, 0);
        assert_eq!(a0.offset, 0);
        assert_eq!(a1.chunk_id, 0);
        assert_eq!(a1.offset as u64, min_align);

        // Third allocation in the same submission overflows chunk 0 -> creates chunk 1.
        let a2 = pool.allocate(&device, &queue, &[0.0f32, 0.0, 1.0, 1.0]);
        assert_eq!(a2.chunk_id, 1);
        assert_eq!(a2.offset, 0);

        // Advance MAX_SUBMITS_IN_FLIGHT submissions so chunk 0 becomes recyclable.
        for _ in 0..MAX_SUBMITS_IN_FLIGHT {
            pool.on_submit();
            let _ = pool.allocate(&device, &queue, &[1.0f32; 4]);
        }

        // Next submit should now be able to recycle chunk 0.
        pool.on_submit();
        let recycled = pool.allocate(&device, &queue, &[0.5f32; 4]);
        assert_eq!(recycled.chunk_id, 0);
        assert_eq!(recycled.offset, 0);
    }

    fn futures_or_block_on<F: std::future::Future>(fut: F) -> F::Output {
        use std::task::{Context, Poll, RawWaker, RawWakerVTable, Waker};
        fn noop(_: *const ()) {}
        fn clone(p: *const ()) -> RawWaker {
            RawWaker::new(p, &VTABLE)
        }
        static VTABLE: RawWakerVTable = RawWakerVTable::new(clone, noop, noop, noop);
        let waker = unsafe { Waker::from_raw(RawWaker::new(std::ptr::null(), &VTABLE)) };
        let mut cx = Context::from_waker(&waker);
        let mut fut = Box::pin(fut);
        loop {
            match fut.as_mut().poll(&mut cx) {
                Poll::Ready(val) => return val,
                Poll::Pending => std::thread::yield_now(),
            }
        }
    }
}
