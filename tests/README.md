# Tests

## Rotary regression coverage

- `test_realrotary.py`
  Verifies `_apply_wan_rotary_real_adjacent_pairs()` matches the complex-valued
  Wan rotary implementation for the Kinema4D latent layout `(1, 16, 13, 60,
  180)`.
- `test_realrotary_backward.py`
  Verifies the bf16 realrotary backward path in two ways:
  `test_real_rotary_backward_matches_math_reference()` compares flash-attention
  forward/backward against math SDPA on a smaller CUDA reference shape, and
  `test_real_rotary_backward_training_shape_no_crash()` runs a subprocess on the
  full training sequence length (`35100`) so a kernel SIGSEGV is reported as a
  pytest failure instead of taking down the whole suite.
