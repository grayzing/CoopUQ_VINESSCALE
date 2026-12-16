#!/bin/bash
# Prepare a Google Colab VM (Ubuntu 22.04, root) for CoopUQ evaluations.
#
#   bash cosim/colab/setup_vm.sh            RL environment + Unity builds
#   bash cosim/colab/setup_vm.sh --ns3      ... and ns-3 + 5G-LENA + Sionna RT (cosim/install_ns3.sh, ~20-40 min)
#
# Creates  <repo>/.venv              Python 3.10 with the versions of the tested local environment
#          <repo>/unity_envs/        the released builds, from Hugging Face
#          $DEPS (/content/ns3-cosim-deps by default) with --ns3
# Every step is skipped when its result is already there, so the script can be re-run.
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
DEPS=${DEPS:-/content/ns3-cosim-deps}
WITH_NS3=0; [ "${1:-}" = "--ns3" ] && WITH_NS3=1
export DEBIAN_FRONTEND=noninteractive
# the Colab kernel sets UV_SYSTEM_PYTHON=true (uv would ignore our venvs) and PYTHONPATH=/env/python (its own 3.12 packages), MPLBACKEND (the notebook backend)
unset UV_SYSTEM_PYTHON UV_CONSTRAINT UV_BUILD_CONSTRAINT UV_BREAK_SYSTEM_PACKAGES PYTHONPATH MPLBACKEND
export PATH="$HOME/.local/bin:$PATH"
cd "$REPO"
t0=$(date +%s)
log() { echo "[setup $(( $(date +%s) - t0 ))s] $*"; }

# 1. system packages: ffmpeg for the videos, LLVM for Dr.Jit's CPU backend (Sionna RT without a GPU)
log "apt"
apt-get -qq update >/dev/null
apt-get -qq install -y ffmpeg llvm git build-essential >/dev/null
command -v uv >/dev/null || { curl -LsSf https://astral.sh/uv/install.sh | sh >/dev/null; }

# 2. RL environment (mlagents-envs 1.1.0 pins numpy 1.23.5, which needs Python <= 3.11)
if ! .venv/bin/python -c "import torch, mlagents_envs, UnityPy, matplotlib" 2>/dev/null; then
    log "RL venv"
    uv venv -q --clear --python 3.10 .venv
    VIRTUAL_ENV=$REPO/.venv uv pip install -q torch==2.14.1 --index-url https://download.pytorch.org/whl/cpu
    VIRTUAL_ENV=$REPO/.venv uv pip install -q -r cosim/colab/requirements-rl.txt
fi
.venv/bin/python -c "import torch, numpy, mlagents_envs, setproctitle, UnityPy, matplotlib; print('RL env OK', torch.__version__, numpy.__version__)"

# 3. Unity builds
if ! ls unity_envs/iid_1_n3.x86_64 >/dev/null 2>&1; then
    log "Unity builds"
    .venv/bin/hf download tasl-lab/CoopUQ-unity-envs CoopUQ_unity_envs.tar.gz --repo-type dataset --local-dir . >/dev/null
    tar -xzf CoopUQ_unity_envs.tar.gz
    rm -f CoopUQ_unity_envs.tar.gz
    chmod +x unity_envs/*.x86_64
fi

# 4. ns-3 + 5G-LENA + Sionna RT
if [ $WITH_NS3 = 1 ]; then
    if ! ls "$DEPS"/ns-3.49/build/scratch/ns3*-coopuq-nr-cosim* >/dev/null 2>&1; then
        log "ns-3 (cosim/install_ns3.sh)"
        # found here, not by install_ns3.sh's `ldconfig | awk ...; exit`, which can fail with SIGPIPE under pipefail
        export DRJIT_LIBLLVM_PATH=${DRJIT_LIBLLVM_PATH:-$(ls /usr/lib/x86_64-linux-gnu/libLLVM*.so* 2>/dev/null | head -n 1)}
        JOBS=$(nproc) bash cosim/install_ns3.sh "$DEPS"
    fi
    source "$DEPS/env.sh"
    # the scenario is linked from the repository: rebuild it when it changed (a no-op otherwise)
    (cd "$NS3_DIR" && "$DEPS/sionna-env/bin/python" ./ns3 build coopuq-nr-cosim >/dev/null)
    log "ns-3 OK: $NS3_DIR"
fi
log "done"
