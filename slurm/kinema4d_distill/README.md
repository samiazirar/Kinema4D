# `kinema4d_distill` slurm jobs

- `realrotary_repro_marvin.slurm`
  Runs `tests/test_realrotary_backward.py` inside the shared
  `pytorch-2.5-cuda124.sif` image on Marvin's `sgpu_short` partition with
  `PATH_B_REAL_ROTARY=1` and `PATH_B_ENABLE_CUDNN_SDP=1`. This is the canonical
  one-GPU repro job for the bf16 realrotary backward SIGSEGV. The SLURM file
  is submitted from `repo_kinema4d_distill`, but it binds the actual Kinema4D
  vendor checkout at `${CONTACTFLOW_RUN_ROOT}/repo_kinema4d/vendors/Kinema4D`
  unless `KINEMA4D_VENDOR_ROOT` overrides it. On 2026-04-28, `sinfo` reports
  that Marvin's A100 nodes live on `sgpu_*`; `mlgpu_devel` currently exposes
  A40 nodes instead, and `sgpu_devel` was intermittently unavailable at submit
  time, so this repro job targets the schedulable A100 queue `sgpu_short`. The
  job bootstraps `pytest` into
  `${CONTACTFLOW_RUN_ROOT}/python_extras/kinema4d_realrotary_repro` so the SIF
  remains runnable without manual environment surgery.
