# Source this in every shell on the pod:  . scripts/runpod/env.sh
# Everything heavy lives on the network volume (/workspace) so it survives pod restarts.
WS="${WORKSPACE:-/workspace}"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
# The pod's own variables (HF_TOKEN, HM_TP, ...): SSH sessions do not inherit the container's env.
if [ -f /etc/rp_environment ]; then . /etc/rp_environment; fi
if [ -f "$REPO/.env" ]; then set -a; . "$REPO/.env"; set +a; fi
export HF_HOME="${HF_HOME:-$WS/hf}"
export HM_RUNS="${HM_RUNS:-$WS/runs}"
export HM_LEAN_PROJECT="${HM_LEAN_PROJECT:-$REPO/lean}"
export ELAN_HOME="${ELAN_HOME:-$WS/.elan}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-$WS/.cache/uv}"
export HM_VENV="${HM_VENV:-$WS/venvs/hermes-maia}"
export PATH="$ELAN_HOME/bin:$HOME/.local/bin:$PATH"
if [ -f "$HM_VENV/bin/activate" ]; then . "$HM_VENV/bin/activate"; fi
# Blackwell GPUs (B200/B300) compile some kernels on first use (FlashInfer in vLLM, causal-conv1d).
# Build them with the system CUDA 13 toolkit. PyTorch's pip CUDA headers (13.0) never exactly match
# an installed compiler, and CCCL refuses any mismatch unless its check is switched off. Pods with a
# CUDA 12 image are left as they are.
if /usr/local/cuda/bin/nvcc --version 2>/dev/null | grep -q "release 1[3-9]\."; then
  export CUDA_HOME=/usr/local/cuda PATH="/usr/local/cuda/bin:$PATH"
  export NVCC_PREPEND_FLAGS="-DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK"
fi
export FLASHINFER_WORKSPACE_BASE="${FLASHINFER_WORKSPACE_BASE:-$WS}"  # compiled kernels survive restarts
