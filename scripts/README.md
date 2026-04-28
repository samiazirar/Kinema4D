# Scripts

- `run_realrotary_backward_tests.sh`
  Runs the Kinema4D realrotary regression suite under the required
  `PATH_B_REAL_ROTARY=1` and `PATH_B_ENABLE_CUDNN_SDP=1` environment gates. This
  is the canonical entrypoint for local container checks and for the Marvin
  SLURM repro job.

## Accelerate / DeepSpeed configs

- `configs_acc/4gpu.yaml`
  Single-node four-GPU DeepSpeed launcher used by Path-B telemetry, compile,
  and speedup smoke jobs.
- `configs_zero/zero2_actoffload.yaml`
  ZeRO-2 plus activation checkpoint CPU offload config. Its
  `train_micro_batch_size_per_gpu` is `auto` so the launcher `--batch_size`
  flag controls the intended per-GPU micro-batch; hardcoding `1` here masks
  `--batch_size 2` smoke tests and invalidates the claimed throughput result.
