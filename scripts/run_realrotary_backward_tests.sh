#!/bin/bash

set -euo pipefail

export PYTHONPATH="${PYTHONPATH:-$PWD}"
export PYTHONNOUSERSITE=1
export PATH_B_REAL_ROTARY="${PATH_B_REAL_ROTARY:-1}"
export PATH_B_ENABLE_CUDNN_SDP="${PATH_B_ENABLE_CUDNN_SDP:-1}"

if [[ "$#" -eq 0 ]]; then
  set -- tests/test_realrotary.py tests/test_realrotary_backward.py -q
fi

python -m pytest "$@"
