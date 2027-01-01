use objc2_metal::{MTLComputeCommandEncoder, MTLSize};

use super::MetalBatch;
use crate::metal::buffer::{GgmlQuantType, MetalBuffer};

#[repr(C)]
#[derive(Clone, Copy)]
struct GgufLinearParams {
    seq_len: u32,
    out_features: u32,
    in_features: u32,
    has_linear_bias: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct GgufEmbedParams {
    seq_len: u32,
    hidden_size: u32,
    vocab_size: u32,
}

impl<'a> MetalBatch<'a> {
    #[allow(clippy::too_many_arguments)]
    pub fn encode_gguf_linear(
        &self,
        x: &MetalBuffer,
        seq_len: usize,
        weight: &MetalBuffer,
        quant_type: GgmlQuantType,
        out_features: usize,
        in_features: usize,
        bias: Option<&MetalBuffer>,
        out: &MetalBuffer,
        out_f32: bool,
    ) {
        let pso_name = match (quant_type, out_f32) {
            (GgmlQuantType::Q8_0, false) => "qmv_gguf_q8_0",
            (GgmlQuantType::Q8_0, true) => "qmv_gguf_q8_0_f32out",
            (GgmlQuantType::Q4K, false) => "qmv_gguf_q4_k",
            (GgmlQuantType::Q4K, true) => "qmv_gguf_q4_k_f32out",
            (GgmlQuantType::Q6K, false) => "qmv_gguf_q6_k",
            (GgmlQuantType::Q6K, true) => "qmv_gguf_q6_k_f32out",
        };
        let pipe = self.ctx.lazy_pso(pso_name);
        let bias_buf = bias.unwrap_or(&self.ctx.dummy_buf);
        let params = GgufLinearParams {
            seq_len: seq_len as u32,
            out_features: out_features as u32,
            in_features: in_features as u32,
            has_linear_bias: u32::from(bias.is_some()),
        };
        self.encoder.setComputePipelineState(&pipe);
        self.set_buf(x, 0);
        self.set_buf(weight, 1);
        self.set_buf(bias_buf, 2);
        self.set_buf(out, 3);
        self.set_bytes(&params, 4);
        self.encoder.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: out_features.div_ceil(4),
                height: seq_len,
                depth: 1,
            },
            MTLSize {
                width: 128,
                height: 1,
                depth: 1,
            },
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn encode_gguf_embedding_at_offset(
        &self,
        weight: &MetalBuffer,
        quant_type: GgmlQuantType,
        vocab_size: usize,
        hidden_size: usize,
        token_ids: &MetalBuffer,
        token_id_byte_offset: usize,
        seq_len: usize,
        out: &MetalBuffer,
    ) {
        let (pso_name, blocks_per_row) = match quant_type {
            GgmlQuantType::Q8_0 => ("embedding_gguf_q8_0", hidden_size / 32),
            GgmlQuantType::Q4K => ("embedding_gguf_q4_k", hidden_size / 256),
            GgmlQuantType::Q6K => ("embedding_gguf_q6_k", hidden_size / 256),
        };
        let pipe = self.ctx.lazy_pso(pso_name);
        let params = GgufEmbedParams {
            seq_len: seq_len as u32,
            hidden_size: hidden_size as u32,
            vocab_size: vocab_size as u32,
        };
        self.encoder.setComputePipelineState(&pipe);
        self.set_buf_with_extra_offset(token_ids, token_id_byte_offset, 0);
        self.set_buf(weight, 1);
        self.set_buf(out, 2);
        self.set_bytes(&params, 3);
        self.encoder.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: blocks_per_row,
                height: seq_len,
                depth: 1,
            },
            MTLSize {
                width: 32,
                height: 1,
                depth: 1,
            },
        );
    }
}
