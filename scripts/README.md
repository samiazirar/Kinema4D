# Scripts

- `run_realrotary_backward_tests.sh`
  Runs the Kinema4D realrotary regression suite under the required
  `PATH_B_REAL_ROTARY=1` and `PATH_B_ENABLE_CUDNN_SDP=1` environment gates. This
  is the canonical entrypoint for local container checks and for the Marvin
  SLURM repro job.
