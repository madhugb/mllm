// ============================================================================
// C-ABI Parameter Structs (exact match to shaders/mllm.metal)
// ============================================================================

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct EmbedQuantParams {
    pub(super) seq_len: u32,
    pub(super) hidden_size: u32,
    pub(super) group_size: u32,
    pub(super) bits: u32,
    pub(super) scale_is_bf16: u32,
    pub(super) bias_is_bf16: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct EmbedDenseParams {
    pub(super) seq_len: u32,
    pub(super) hidden_size: u32,
    pub(super) dtype_tag: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct RmsNormParams {
    pub(super) rows: u32,
    pub(super) dim: u32,
    pub(super) eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct RopeParams {
    pub(super) n_heads: u32,
    pub(super) head_dim: u32,
    pub(super) start_pos: u32,
    pub(super) seq_len: u32,
    pub(super) max_seq_len: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct LinearQuantParams {
    pub(super) seq_len: u32,
    pub(super) out_features: u32,
    pub(super) in_features: u32,
    pub(super) group_size: u32,
    pub(super) bits: u32,
    pub(super) scale_is_bf16: u32,
    pub(super) bias_is_bf16: u32,
    pub(super) has_linear_bias: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct QkvQuantParams {
    pub(super) q_out: u32,
    pub(super) k_out: u32,
    pub(super) v_out: u32,
    pub(super) in_features: u32,
    pub(super) group_size: u32,
    pub(super) has_q_bias: u32,
    pub(super) has_k_bias: u32,
    pub(super) has_v_bias: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct LinearDenseParams {
    pub(super) seq_len: u32,
    pub(super) out_features: u32,
    pub(super) in_features: u32,
    pub(super) dtype_tag: u32,
    pub(super) has_linear_bias: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct SdpaParams {
    pub(super) n_heads: u32,
    pub(super) n_kv_heads: u32,
    pub(super) head_dim: u32,
    pub(super) start_pos: u32,
    pub(super) seq_len: u32,
    pub(super) max_seq_len: u32,
    pub(super) scale: f32,
    pub(super) num_splits: u32,
}

