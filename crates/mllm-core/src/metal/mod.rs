use objc2_metal::MTLResourceOptions;

mod batch;
mod buffer;
mod context;
mod params;
mod pipelines;
#[cfg(test)]
mod tests;

pub use batch::{KvQuantMode, MetalBatch};
pub use buffer::{
    GgmlQuantType, MetalBuffer, MetalStackedMoeWeights, MetalWeightMatrix, packed_q4_g64_row_bytes,
};
pub use context::{InFlightCmd, MetalContext};

pub(self) const METALLIB_BYTES: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/mllm.metallib"));

/// Default Apple Silicon buffer options: unified memory shared between CPU & GPU,
/// with automatic driver hazard tracking disabled (we place explicit memory barriers).
pub(self) const SHARED_UNTRACKED: MTLResourceOptions = MTLResourceOptions(
    MTLResourceOptions::StorageModeShared.0 | MTLResourceOptions::HazardTrackingModeUntracked.0,
);
