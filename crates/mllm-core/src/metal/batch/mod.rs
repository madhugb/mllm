use std::ffi::c_void;
use std::ptr::NonNull;

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{
    MTLBarrierScope, MTLCommandBuffer, MTLCommandEncoder, MTLComputeCommandEncoder,
};

use super::buffer::MetalBuffer;
use super::context::{InFlightCmd, MetalContext, check_cmd_buf_status};

mod attention;
mod deltanet;
mod gemma4_vis;
mod gguf;
mod kv_quant;
mod linear;
mod linear_fused;
mod moe;
mod norm_rope;

pub use kv_quant::KvQuantMode;

pub struct MetalBatch<'a> {
    pub(super) ctx: &'a MetalContext,
    pub(super) cmd_buf: Retained<ProtocolObject<dyn MTLCommandBuffer>>,
    pub(super) encoder: Retained<ProtocolObject<dyn MTLComputeCommandEncoder>>,
    pub(super) is_serial: bool,
}

impl<'a> MetalBatch<'a> {
    #[inline]
    pub(super) fn set_buf(&self, buf: &MetalBuffer, index: usize) {
        unsafe {
            self.encoder
                .setBuffer_offset_atIndex(Some(&*buf.raw), buf.offset, index);
        }
    }

    #[inline]
    pub(super) fn set_buf_with_extra_offset(
        &self,
        buf: &MetalBuffer,
        extra_offset: usize,
        index: usize,
    ) {
        unsafe {
            self.encoder.setBuffer_offset_atIndex(
                Some(&*buf.raw),
                buf.offset + extra_offset,
                index,
            );
        }
    }

    #[inline]
    pub(super) fn set_bytes<T: Copy>(&self, val: &T, index: usize) {
        unsafe {
            let ptr = NonNull::new(val as *const T as *mut c_void).unwrap();
            self.encoder
                .setBytes_length_atIndex(ptr, std::mem::size_of::<T>(), index);
        }
    }

    #[inline]
    pub fn barrier(&self) {
        if !self.is_serial {
            self.encoder
                .memoryBarrierWithScope(MTLBarrierScope::Buffers);
        }
    }

    pub fn commit_and_wait(self) {
        self.encoder.endEncoding();
        self.cmd_buf.commit();
        self.cmd_buf.waitUntilCompleted();
        check_cmd_buf_status(&self.cmd_buf);
    }

    /// Commits asynchronously with an `MTLEvent` signal so the next command buffer can be
    /// encoded immediately without stalling the GPU (zero inter-token bubble!).
    pub fn commit_pipelined(self) -> InFlightCmd {
        self.encoder.endEncoding();
        if !self.is_serial {
            let next_val = self.ctx.event_val.get() + 1;
            self.ctx.event_val.set(next_val);
            self.cmd_buf
                .encodeSignalEvent_value(&self.ctx.event, next_val);
        }
        self.cmd_buf.commit();
        InFlightCmd {
            cmd_buf: self.cmd_buf,
        }
    }
}
