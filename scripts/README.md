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
  `train_micro_batch_size_per_gpu` and `gradient_accumulation_steps` values are
  `auto` so the launcher controls the intended per-GPU micro-batch and
  accumulation count. Hardcoding either value here masks JURECA smoke settings
  and can turn a memory-safe `--batch_size 1 --gradient_accumulation_steps 2`
  run into an unintended `bs2/ga1` OOM.
