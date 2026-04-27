# dsrl_gr00t

Diffusion Steering via Reinforcement Learning (DSRL) on top of the [NVIDIA GR00T N1.6](https://github.com/ETHRoboticsClub/ETHRC-Humanoid-Isaac-GR00T) humanoid policy. A frozen GR00T diffusion policy is steered by a learned latent-noise actor trained with off-policy RL, without touching the diffusion weights.

## Architecture

```
Isaac Sim ──► rollout_policy.py ──(ZMQ PUSH)──► rl/ ──► DSRLAgent
                    │                                          │
                    └──► GR00T policy server (REQ/REP) ◄──────┘
                                                        (noise injected via SteerableActionHead)
```

Three networks are trained: `ActionCritic Q^A`, `LatentCritic Q^W` (distilled from `Q^A` through the frozen diffusion policy), and `LatentActor π^W` (maximises `Q^W`).

## Setup

**Prerequisites:** Python 3.10–3.12, CUDA 12.8, [uv](https://docs.astral.sh/uv/getting-started/installation/)

> **Note:** You may need a Hugging Face token to download the checkpoint:
> ```bash
> export HF_TOKEN="hf_your_token_here"
> ```

---

## Part 1 — GR00T Evaluation (PnPAppleToPlate checkpoint)

*Built on top of the original tutorial (generic, no DSRL, not Spark specific): [GR00T-WholeBodyControl](https://github.com/NVIDIA/Isaac-GR00T/tree/main/examples/GR00T-WholeBodyControl)*

This part runs the pre-trained `nvidia/GR00T-N1.6-G1-PnPAppleToPlate` checkpoint in simulation, with no RL training involved for a Spark setup.

### Terminal 1 — Set up the evaluation simulation environment

```bash
# -- If you have not done it yet, launch a container --
sudo docker run -it --rm --runtime nvidia --gpus all \
  --ipc=host \
  --ulimit memlock=-1 \
  --ulimit stack=67108864 \
  --network host \
  -v "$(pwd)":/workspace/repo \
  -v "${HOME}/.cache/huggingface":/root/.cache/huggingface \
  -w /workspace/repo \
  gr00t-spark \
  bash
```
Once inside the container run:
```bash
apt-get install -y git-lfs
git lfs install
apt-get update
apt-get install libegl1-mesa-dev libglu1-mesa
```
then launch with:
```bash
bash gr00t/eval/sim/GR00T-WholeBodyControl/setup_GR00T_WholeBodyControl.sh
```

> **Troubleshooting:** If you see `"Not in a Git repository."`, run this before re-running the previous command:
> ```bash
> git config --global --add safe.directory /workspace/repo/external_dependencies/GR00T-WholeBodyControl
> ```

### Terminal 2 — Launch the GR00T policy server

```bash
sudo docker run -it --rm --runtime nvidia --gpus all \
  --ipc=host \
  --ulimit memlock=-1 \
  --ulimit stack=67108864 \
  --network host \
  -v "$(pwd)":/workspace/repo \
  -v "${HOME}/.cache/huggingface":/root/.cache/huggingface \
  -w /workspace/repo \
  -e HF_TOKEN="${HF_TOKEN:-}" \
  gr00t-spark \
  python gr00t/eval/run_gr00t_server.py \
    --model-path nvidia/GR00T-N1.6-G1-PnPAppleToPlate \
    --embodiment-tag UNITREE_G1 \
    --use-sim-policy-wrapper
```

Note the port number printed in this terminal — you may need it in Terminal 1.

### Terminal 1 — Launch the rollout client

```bash
gr00t/eval/sim/GR00T-WholeBodyControl/GR00T-WholeBodyControl_uv/.venv/bin/python \
  gr00t/eval/rollout_policy.py \
  --n_episodes 10 \
  --max_episode_steps=1440 \
  --env_name gr00tlocomanip_g1_sim/LMPnPAppleToPlateDC_G1_gear_wbc \
  --n_action_steps 20 \
  --n_envs 5 \
  --policy_client_host localhost \
  --policy_client_port 5555 \
  --transition_host localhost \
  --transition_port 5556
```

> **Note:** If the port in Terminal 2 differs from `5555`, update `--policy_client_port` accordingly.

> ⚠️ **Do not stop the terminals above.** Part 2 requires the policy server (Terminal 2) and the rollout client (Terminal 1) to keep running — the DSRL trainer connects to the same ZMQ stream of transitions produced by the rollout.
---

## Part 2 — DSRL Training

With the policy server and rollout client still running, open a **new terminal** (Terminal 3) and start the DSRL trainer. It receives transitions from Isaac Sim over ZMQ and updates the policy via `DSRLAgent`.

### Terminal 3 - Start the RL trainer 

Waits for transitions over ZMQ before starting training:

```bash
python rl/rl.py \
  --checkpoint_path /path/to/gr00t_checkpoint \
  --embodiment_tag gr1 \
  --transition_port 5556
```

The trainer initialises lazily once `--min_transitions_before_training` (default 1000) transitions have been collected.

## Development

Format code before committing:

```bash
uvx ruff format rl/
```

## Key files

| File | Description |
|---|---|
| `rl/rl.py` | Main training loop, ZMQ receiver, lazy agent init |
| `rl/dsrl_agent.py` | Three-network DSRL update (Q^A, Q^W, π^W) |
| `rl/diffusion_policy_wrapper.py` | Frozen GR00T wrapper with latent noise injection |
| `rl/config.py` | All hyperparameters |
| `patches/0001-*.patch` | Adds `TransitionSender` to GR00T's rollout loop |
