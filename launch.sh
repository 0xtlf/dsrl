#!/bin/bash
# launch.sh — DSRL GR00T training launch script
# Usage: bash launch.sh from the project root directory.
#
# This script sets up and launches all components needed for a DSRL GR00T training run:
#
#   1. Prerequisites (run once before opening any terminals):
#      - Installs tmux if not present (via apt-get)
#      - Initializes the ETHRC-Humanoid-Isaac-GR00T git submodule if not checked out
#      - Installs the gr00t Python package into the local venv if not importable
#
#   2. Opens a tmux session ("dsrl-gr00t") with 3 windows:
#      - Window 1 | 1-rl-agent     : Runs rl.py (transition replay buffer server on port 5556)
#      - Window 2 | 2-gr00t-server : Docker container running the GR00T inference server
#                                    (loads nvidia/GR00T-N1.6-G1-PnPAppleToPlate)
#      - Window 3 | 3-isaac-sim    : Docker container that installs sim dependencies,
#                                    runs the WholeBodyControl setup script, then launches
#                                    rollout_policy.py (5 envs, 10 episodes)
#
#   Windows 2 and 3 both use the gr00t-spark Docker image with GPU passthrough.
#   Window 3's setup script takes several minutes, giving the inference server (Window 2)
#   time to finish loading before rollout begins.
#
#   tmux keybindings:
#      Ctrl-b 1/2/3  — switch between windows
#      Ctrl-b d      — detach (session keeps running in the background)

set -e

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SESSION="dsrl-gr00t"

# ─── Colors ──────────────────────────────────────────────────────────────────
RED='\033[0;31m'; GREEN='\033[0;32m'; YELLOW='\033[1;33m'; NC='\033[0m'
info()  { echo -e "${GREEN}[INFO]${NC}  $*"; }
warn()  { echo -e "${YELLOW}[WARN]${NC}  $*"; }
error() { echo -e "${RED}[ERROR]${NC} $*"; exit 1; }

# ─── Prerequisites ────────────────────────────────────────────────────────────

# 1. tmux
if ! command -v tmux &>/dev/null; then
    warn "tmux not found — installing via apt-get..."
    sudo apt-get update -qq && sudo apt-get install -y tmux
    info "tmux installed."
fi

# 2. Submodule
info "Checking submodule ETHRC-Humanoid-Isaac-GR00T..."
cd "$ROOT_DIR"
if [ ! -f "ETHRC-Humanoid-Isaac-GR00T/gr00t/eval/run_gr00t_server.py" ]; then
    warn "Submodule not initialized — running: git submodule update --init ETHRC-Humanoid-Isaac-GR00T"
    git submodule update --init ETHRC-Humanoid-Isaac-GR00T
    info "Submodule ready."
else
    info "Submodule already initialized."
fi

# 3. gr00t Python package (check inside the project venv if present)
info "Checking gr00t Python package..."
cd "$ROOT_DIR/rl"
PYTHON_BIN="python3"
if [ -f "$ROOT_DIR/venv/bin/python3" ]; then
    PYTHON_BIN="$ROOT_DIR/venv/bin/python3"
fi
if ! $PYTHON_BIN -c "import gr00t" 2>/dev/null; then
    warn "gr00t not importable — installing: pip install -e ../ETHRC-Humanoid-Isaac-GR00T"
    $PYTHON_BIN -m pip install -e "$ROOT_DIR/ETHRC-Humanoid-Isaac-GR00T"
    info "gr00t installed."
else
    info "gr00t package already available."
fi

# ─── tmux session ─────────────────────────────────────────────────────────────

info "Starting tmux session '${SESSION}'..."
tmux kill-session -t "$SESSION" 2>/dev/null && warn "Killed existing session." || true

# ── Window 1: RL agent ────────────────────────────────────────────────────────
tmux new-session -d -s "$SESSION" -n "1-rl-agent" -x 220 -y 50
tmux send-keys -t "$SESSION:1-rl-agent" \
    "cd '$ROOT_DIR/rl' && echo '[Window 1] Starting rl.py...' && ($PYTHON_BIN rl.py --transition_port 5556)" \
    Enter

# ── Window 2: GR00T inference server (Terminal 3 in the brief) ───────────────
# Start this before the sim so the server is ready when rollout begins.
tmux new-window -t "$SESSION" -n "2-gr00t-server"
tmux send-keys -t "$SESSION:2-gr00t-server" "cd '$ROOT_DIR/ETHRC-Humanoid-Isaac-GR00T'" Enter
tmux send-keys -t "$SESSION:2-gr00t-server" \
    "sudo docker run -it --rm \
  --runtime nvidia --gpus all \
  --ipc=host \
  --ulimit memlock=-1 \
  --ulimit stack=67108864 \
  --network host \
  -v \"\$(pwd)\":/workspace/repo \
  -v \"\${HOME}/.cache/huggingface\":/root/.cache/huggingface \
  -w /workspace/repo \
  -e HF_TOKEN=\"\${HF_TOKEN:-}\" \
  gr00t-spark \
  python gr00t/eval/run_gr00t_server.py \
    --model-path nvidia/GR00T-N1.6-G1-PnPAppleToPlate \
    --embodiment-tag UNITREE_G1 \
    --use-sim-policy-wrapper" \
    Enter

# ── Window 3: Isaac sim setup + rollout (Terminal 2 in the brief) ─────────────
# The setup script takes several minutes, which gives the gr00t server time to load.
tmux new-window -t "$SESSION" -n "3-isaac-sim"
tmux send-keys -t "$SESSION:3-isaac-sim" "cd '$ROOT_DIR/ETHRC-Humanoid-Isaac-GR00T'" Enter
tmux send-keys -t "$SESSION:3-isaac-sim" \
    "sudo docker run -it --rm \
  --runtime nvidia --gpus all \
  --ipc=host \
  --ulimit memlock=-1 \
  --ulimit stack=67108864 \
  --network host \
  -v \"\$(pwd)\":/workspace/repo \
  -v \"\${HOME}/.cache/huggingface\":/root/.cache/huggingface \
  -w /workspace/repo \
  gr00t-spark bash -c \
    'git config --global --add safe.directory /workspace/repo/external_dependencies/GR00T-WholeBodyControl \
     && apt-get update -qq \
     && apt-get install -y git-lfs libegl1-mesa-dev libglu1-mesa \
     && git lfs install \
     && bash gr00t/eval/sim/GR00T-WholeBodyControl/setup_GR00T_WholeBodyControl.sh \
     && gr00t/eval/sim/GR00T-WholeBodyControl/GR00T-WholeBodyControl_uv/.venv/bin/python \
          gr00t/eval/rollout_policy.py \
          --n_episodes 10 \
          --max_episode_steps=1440 \
          --env_name gr00tlocomanip_g1_sim/LMPnPAppleToPlateDC_G1_gear_wbc \
          --n_action_steps 20 \
          --n_envs 5 \
          --policy_client_host localhost \
          --policy_client_port 5555 \
          --transition_host localhost \
          --transition_port 5556'" \
    Enter

# ─── Attach ───────────────────────────────────────────────────────────────────
echo ""
info "All windows launched. Attaching to session '${SESSION}'..."
echo -e "  ${YELLOW}Ctrl-b 1${NC}  → Window 1: RL agent"
echo -e "  ${YELLOW}Ctrl-b 2${NC}  → Window 2: GR00T inference server"
echo -e "  ${YELLOW}Ctrl-b 3${NC}  → Window 3: Isaac sim setup + rollout"
echo -e "  ${YELLOW}Ctrl-b d${NC}  → Detach (session keeps running)"
echo ""

tmux attach-session -t "$SESSION"
