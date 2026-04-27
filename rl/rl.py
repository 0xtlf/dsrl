"""RL training process: receives environment transitions and stores them in a replay buffer.

Communication protocol
----------------------
rollout_policy.py (PUSH)  ──►  rl.py (PULL)

Message types (msgpack-serialised via MsgSerializer):
  reset  {"type": "reset", "obs": <dict of np.ndarray>}
  step   {"type": "step",
          "obs": <dict>, "actions": <dict>,
          "next_obs": <dict>, "rewards": <np.ndarray>,
          "terminations": <np.ndarray>, "truncations": <np.ndarray>}

Usage
-----
  python rl/rl.py --transition_port 5556
"""

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np
import zmq

# Allow importing MsgSerializer from the GR00T package when it is on PYTHONPATH.
sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "ETHRC-Humanoid-Isaac-GR00T")
)
from config import DSRLConfig
from dsrl_agent import DSRLAgent
from gr00t.policy.server_client import (  # noqa: E402  # type: ignore[import]
    MsgSerializer,
)
from replay_buffer import ReplayBuffer

# ---------------------------------------------------------------------------
# Transition receiver
# ---------------------------------------------------------------------------


class TransitionReceiver:
    """Listens on a ZeroMQ PULL socket for transitions sent by rollout_policy.py.

    Args:
        host: Interface to bind on (use "*" for all interfaces).
        port: TCP port to listen on.
    """

    def __init__(self, host: str = "*", port: int = 5556):
        self.context = zmq.Context()
        self.socket = self.context.socket(zmq.PULL)
        self.socket.bind(f"tcp://{host}:{port}")
        print(f"[TransitionReceiver] Listening on tcp://{host}:{port}")

    def recv(self, timeout_ms: int = 1000) -> dict | None:
        """Try to receive one message.

        Args:
            timeout_ms: How long to wait before returning None.

        Returns:
            Deserialised message dict, or None if no message arrived in time.
        """
        if self.socket.poll(timeout_ms):
            raw = self.socket.recv()
            return MsgSerializer.from_bytes(raw)
        return None

    def close(self) -> None:
        self.socket.close()
        self.context.term()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Main training loop
# ---------------------------------------------------------------------------


def run(
    transition_port: int = 5556,
    transition_host: str = "*",
    replay_capacity: int = 1_000_000,
    min_transitions_before_training: int = 1000,
    batch_size: int = 256,
    log_interval: int = 1000,
    buffer_path: str = "replay_buffer.npz",
    save_interval: int = 10_000,
    train_every_n_steps: int = 1,
    checkpoint_dir: str = "checkpoints",
    checkpoint_interval: int = 10_000,
) -> None:
    """Receive transitions. Store them in a replay buffer. Perform training updates when enough data is available.

    The DSRLAgent is initialised lazily on the first received transition so that
    obs_space and action_dim can be inferred from the data.

    Args:
        transition_port: Port on which to listen for transitions.
        transition_host: Interface to bind (default all interfaces).
        replay_capacity: Maximum replay buffer size.
        min_transitions_before_training: Minimum stored transitions before
            the training step is called for the first time.
        batch_size: Number of transitions per training update.
        log_interval: Print buffer stats every this many received transitions.
        buffer_path: File path for saving/restoring the replay buffer (npz).
        save_interval: Save the buffer every this many received transitions.
        train_every_n_steps: Perform one gradient update per this many env
            transitions received.  Decouples update frequency from ZeroMQ
            message batching and parallel-env count.  Default 1 = standard
            SAC 1:1 UTD ratio.
        checkpoint_dir: Directory where agent weight checkpoints are written.
        checkpoint_interval: Save agent weights every this many transitions.
    """
    config = DSRLConfig(
        batch_size=batch_size,
        replay_capacity=replay_capacity,
        min_transitions_before_training=min_transitions_before_training,
        log_interval=log_interval,
        transition_port=transition_port,
        transition_host=transition_host,
        buffer_path=buffer_path,
        save_interval=save_interval,
        train_every_n_steps=train_every_n_steps,
        checkpoint_dir=checkpoint_dir,
        checkpoint_interval=checkpoint_interval,
    )

    receiver = TransitionReceiver(host=transition_host, port=transition_port)

    # Ensure the agent checkpoint directory exists.
    _ckpt_dir = Path(checkpoint_dir)
    _ckpt_dir.mkdir(parents=True, exist_ok=True)
    _ckpt_path = _ckpt_dir / "agent.pt"

    # Restore buffer from disk if a checkpoint exists.
    _buf_path = Path(buffer_path)
    if _buf_path.exists():
        print(f"[rl.py] Loading replay buffer from {_buf_path} …")
        buffer = ReplayBuffer.load(_buf_path, capacity=replay_capacity)
        print(f"[rl.py] Restored {len(buffer):,} transitions from checkpoint.")
    else:
        buffer = ReplayBuffer(capacity=replay_capacity)

    agent: DSRLAgent | None = None
    _agent_restored = False  # True once we have attempted to load from _ckpt_path

    total_received = 0
    total_episodes = 0

    print("[rl.py] Waiting for transitions…")
    try:
        while True:
            msg = receiver.recv(timeout_ms=1000)
            if msg is None:
                continue

            msg_type = msg.get("type")

            if msg_type == "reset":
                total_episodes += 1

            elif msg_type == "step":
                buffer.add(
                    obs=msg["obs"],
                    actions=msg["actions"],
                    next_obs=msg["next_obs"],
                    rewards=msg["rewards"],
                    terminations=msg["terminations"],
                    truncations=msg["truncations"],
                )
                n_new = int(np.asarray(msg["rewards"]).shape[0])
                total_received += n_new

                if total_received % log_interval < n_new:
                    print(
                        f"[rl.py] buffer={len(buffer):,}  transitions={total_received:,}  episodes={total_episodes}"
                    )

                # Periodic buffer checkpoint.
                if total_received % save_interval < n_new:
                    buffer.save(_buf_path)
                    print(
                        f"[rl.py] Buffer checkpoint saved → {_buf_path}  ({len(buffer):,} transitions)"
                    )

                if (
                    len(buffer) >= min_transitions_before_training
                    and len(buffer) >= batch_size
                    and (total_received // train_every_n_steps)
                    > ((total_received - n_new) // train_every_n_steps)
                ):
                    # Lazily build the agent once we know the obs / action shapes.
                    if agent is None:
                        agent = _build_agent(buffer, config)
                        print(f"[rl.py] DSRLAgent initialised — device={config.device}")
                        if not _agent_restored and _ckpt_path.exists():
                            agent.load(str(_ckpt_path))
                            print(f"[rl.py] Agent weights restored from {_ckpt_path}")
                        _agent_restored = True

                    metrics = _training_step(buffer, agent, config)

                    if total_received % log_interval < n_new:
                        metrics_str = "  ".join(
                            f"{k}={v:.4f}" for k, v in metrics.items()
                        )
                        print(f"[rl.py] {metrics_str}")

                    # Periodic agent checkpoint.
                    if total_received % checkpoint_interval < n_new:
                        agent.save(str(_ckpt_path))
                        print(
                            f"[rl.py] Agent checkpoint saved → {_ckpt_path}  (transitions={total_received:,})"
                        )

            else:
                print(f"[rl.py] Unknown message type: {msg_type!r}")

    except KeyboardInterrupt:
        print("[rl.py] Interrupted.")
    finally:
        print(
            f"[rl.py] Saving replay buffer ({len(buffer):,} transitions) → {_buf_path}"
        )
        buffer.save(_buf_path)
        receiver.close()


def _build_agent(buffer: ReplayBuffer, config: DSRLConfig) -> DSRLAgent:
    """Construct a DSRLAgent by inferring shapes from a sample batch.

    Args:
        buffer: Replay buffer containing at least one transition.
        config: DSRLConfig hyperparameters.

    Returns:
        Initialised DSRLAgent ready for training.
    """
    sample = buffer.sample(1)

    obs_space = {k: v.shape[1:] for k, v in sample["obs"].items()}
    action_dim = int(sum(v.reshape(1, -1).shape[1] for v in sample["actions"].values()))
    action_dim = int(sum(v.reshape(1, -1).shape[1] for v in sample["actions"].values()))

    def _dummy_diffusion_policy(state, *_):
        """Placeholder diffusion policy — replace with the real model."""
        # Returns zeros matching (B, action_dim); the real policy should be
        # loaded here and kept frozen during training.
        return state.new_zeros(state.shape[0], action_dim)

    return DSRLAgent(
        obs_space=obs_space,
        action_dim=action_dim,
        diffusion_policy_fn=_dummy_diffusion_policy,
        config=config,
    )


def _training_step(
    buffer: ReplayBuffer, agent: DSRLAgent, config: DSRLConfig
) -> dict[str, Any]:
    """Sample a batch and run one DSRL update step.

    Args:
        buffer: Replay buffer to sample from.
        agent:  Initialised DSRLAgent.
        config: DSRLConfig (provides batch_size).

    Returns:
        Dict of scalar metrics from DSRLAgent.update().
    """
    batch = buffer.sample(config.batch_size)
    return agent.update(batch)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="DSRL training process")
    parser.add_argument("--transition_port", type=int, default=5556)
    parser.add_argument("--transition_host", type=str, default="*")
    parser.add_argument("--replay_capacity", type=int, default=1_000_000)
    parser.add_argument("--min_transitions_before_training", type=int, default=1000)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--log_interval", type=int, default=1000)
    parser.add_argument("--buffer_path", type=str, default="replay_buffer.npz")
    parser.add_argument("--save_interval", type=int, default=10_000)
    parser.add_argument(
        "--train_every_n_steps",
        type=int,
        default=1,
        help="Perform one gradient update per this many env transitions (UTD ratio = 1/N).",
    )
    parser.add_argument("--checkpoint_dir", type=str, default="checkpoints")
    parser.add_argument(
        "--checkpoint_interval",
        type=int,
        default=10_000,
        help="Save agent weights every this many received transitions.",
    )
    args = parser.parse_args()

    run(
        transition_port=args.transition_port,
        transition_host=args.transition_host,
        replay_capacity=args.replay_capacity,
        min_transitions_before_training=args.min_transitions_before_training,
        batch_size=args.batch_size,
        log_interval=args.log_interval,
        buffer_path=args.buffer_path,
        save_interval=args.save_interval,
        train_every_n_steps=args.train_every_n_steps,
        checkpoint_dir=args.checkpoint_dir,
        checkpoint_interval=args.checkpoint_interval,
    )
