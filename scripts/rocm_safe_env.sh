#!/usr/bin/env bash

# Conservative defaults for the current ROCm stack on gfx1151 (Strix Halo).
# Source this before running ROCm-heavy inference paths.
unset MIOPEN_DEBUG_FIND_ONLY_SOLVER
export HSA_OVERRIDE_GFX_VERSION="${HSA_OVERRIDE_GFX_VERSION:-11.0.0}"
export MIOPEN_FIND_MODE=1
export MIOPEN_FIND_ENFORCE=SEARCH
export MIOPEN_ENABLE_LOGGING=0
export HSA_ENABLE_SDMA=0
export TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1
