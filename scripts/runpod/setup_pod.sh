#!/usr/bin/env bash
# One-time (idempotent) setup of a RunPod pod for hermes-maia. Run from the repo root:
#     bash scripts/runpod/setup_pod.sh
# Installs onto the network volume, so a new pod with the same volume only re-runs the quick checks
# and the Lean copy.
#   * Python 3.12 venv with the [gpu] extra (vLLM, transformers, peft, ...)
#   * elan + Lean v4.15.0, Mathlib v4.15.0 with its prebuilt cache (~5 GB), hm_lean_server
#   * a copy of all that on the container disk, where Lean starts much faster (redone on each pod)
#   * a self-test: Lean verifies and canonicalizes a small Mathlib proof
set -euo pipefail
cd "$(dirname "$0")/../.."
. scripts/runpod/env.sh

echo "== Python"
if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi
if [ ! -f "$HM_VENV/bin/activate" ]; then
  uv venv --python 3.12 "$HM_VENV"
fi
. "$HM_VENV/bin/activate"
uv pip install -e ".[gpu]"
# Fast kernels for Qwen3.5/3.8's Gated DeltaNet layers when training with transformers. Without
# them transformers falls back to a correct but much slower implementation, so do not fail on it.
uv pip install flash-linear-attention causal-conv1d \
  || echo "WARNING: fast Gated DeltaNet kernels not installed; teacher fine-tuning will be slow"

echo "== Lean"
if ! command -v elan >/dev/null 2>&1; then
  curl -sSfL https://raw.githubusercontent.com/leanprover/elan/master/elan-init.sh \
    | sh -s -- -y --default-toolchain none --no-modify-path
fi
(
  cd lean
  [ -f lake-manifest.json ] || lake update   # first time: resolve Mathlib v4.15.0 (fetches its cache too)
  lake exe cache get
  lake build hm_lean_server
)

echo "== Lean on the container disk (see env.sh; copied again on each new pod)"
if hm_use_local_lean; then
  echo "Lean runs from $HM_LEAN_LOCAL"
elif hm_copy_lean_local && hm_use_local_lean; then
  echo "Copied Lean to $HM_LEAN_LOCAL"
else
  export HM_LEAN_PROJECT="$PWD/lean" ELAN_HOME="$WS/.elan"
  echo "WARNING: could not copy Lean to $HM_LEAN_LOCAL; Lean servers will start slowly"
fi

echo "== Self-test"
python -m hermes_maia.lean.selftest

if [ -n "${HF_TOKEN:-}" ]; then
  # Download a real file: a gated repo's metadata is readable even without access.
  python - <<'EOF'
from huggingface_hub import hf_hub_download
for m in ("meta-llama/Llama-3.1-8B-Instruct", "meta-llama/Llama-3.3-70B-Instruct"):
    try:
        hf_hub_download(m, "config.json")
        print(f"HF token can download {m}")
    except Exception as e:
        print(f"WARNING: HF token cannot download {m}: {str(e).splitlines()[-1][:200]}")
EOF
else
  echo "WARNING: HF_TOKEN is not set; the Llama students are gated on Hugging Face."
fi
echo "Setup done. In new shells: . scripts/runpod/env.sh"
