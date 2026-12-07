#!/usr/bin/env bash
# Isolated dependency for the 40056 image (Python 3.11, CANN 9.0.0).
set -eo pipefail
cd "$(dirname "$0")"
if [[ ! -d deps/triton ]]; then
    python3 -m pip install --target deps --no-deps triton-ascend==3.2.0
fi
# The installed runtime headers lack this optional SIMT limit. Remove only
# that registration from the private wheel used for this 910B experiment.
sed -i '/{"WARP_STACK_SIZE", rtLimitType_t::RT_LIMIT_TYPE_SIMT_WARP_STACK_SIZE}/d' deps/triton/backends/ascend/npu_utils.cpp
bash build.sh
