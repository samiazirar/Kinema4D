# `wan_i2v` model notes

## Rotary attention helpers

- `_apply_wan_rotary_complex(hidden_states, freqs)`
  Applies Wan rotary embeddings through the original complex-valued path. This
  remains the reference implementation for regression tests.
- `_apply_wan_rotary_real_adjacent_pairs(hidden_states, freqs)`
  Applies the same Wan rotary embeddings with the adjacent-pair real-valued
  formulation used by `PATH_B_REAL_ROTARY=1`.
- `_apply_wan_rotary(hidden_states, freqs)`
  Dispatches between the complex reference path and the real-valued
  adjacent-pair path based on `PATH_B_REAL_ROTARY`.
- `_scaled_dot_product_attention_realrotary(query, key, value, attention_mask)`
  Runs SDPA for the rotary path. When `PATH_B_REAL_ROTARY=1`, it makes Q/K/V
  contiguous and pins the call to flash-attention so the bf16 backward kernel
  does not dispatch into the cuDNN path that crashes at Kinema4D training
  shapes.
- `WanAttnProcessor2_0.__call__(...)`
  Builds Wan attention Q/K/V tensors, applies rotary embeddings for
  self-attention, and routes rotary SDPA through
  `_scaled_dot_product_attention_realrotary()`.
