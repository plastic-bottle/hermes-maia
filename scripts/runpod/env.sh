# Source this in every shell on the pod:  . scripts/runpod/env.sh
# Everything heavy lives on the network volume (/workspace) so it survives pod restarts.
WS="${WORKSPACE:-/workspace}"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
if [ -f "$REPO/.env" ]; then set -a; . "$REPO/.env"; set +a; fi
export HF_HOME="${HF_HOME:-$WS/hf}"
export HM_RUNS="${HM_RUNS:-$WS/runs}"
export HM_LEAN_PROJECT="${HM_LEAN_PROJECT:-$REPO/lean}"
export ELAN_HOME="${ELAN_HOME:-$WS/.elan}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-$WS/.cache/uv}"
export HM_VENV="${HM_VENV:-$WS/venvs/hermes-maia}"
export PATH="$ELAN_HOME/bin:$HOME/.local/bin:$PATH"
if [ -f "$HM_VENV/bin/activate" ]; then . "$HM_VENV/bin/activate"; fi
