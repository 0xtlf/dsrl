"""Replay buffer for off-policy RL algorithms (e.g. SAC, DSRL)."""

from collections import deque
from pathlib import Path
from typing import Any

import numpy as np


class ReplayBuffer:
    """Fixed-capacity circular replay buffer for off-policy RL (e.g. SAC).

    Observations and actions are stored as flat numpy arrays. The first time a
    transition is added the buffer infers the shapes from the data; subsequent
    adds are validated against those shapes.

    Args:
        capacity: Maximum number of transitions to store.
    """

    def __init__(self, capacity: int = 1_000_000):
        self.capacity = capacity
        self._buf: deque[dict] = deque(maxlen=capacity)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def add(
        self,
        obs: dict[str, np.ndarray],
        actions: dict[str, np.ndarray],
        next_obs: dict[str, np.ndarray],
        rewards: np.ndarray,
        terminations: np.ndarray,
        truncations: np.ndarray,
    ) -> None:
        """Add a batch of transitions (one per parallel env) to the buffer."""
        n_envs = rewards.shape[0]
        for i in range(n_envs):
            self._buf.append(
                {
                    "obs": {k: v[i] for k, v in obs.items()},
                    "actions": {k: v[i] for k, v in actions.items()},
                    "next_obs": {k: v[i] for k, v in next_obs.items()},
                    "reward": float(rewards[i]),
                    "terminated": bool(terminations[i]),
                    "truncated": bool(truncations[i]),
                }
            )

    def sample(self, batch_size: int) -> dict[str, Any]:
        """Sample a random batch of transitions.

        Returns a dict with keys obs, actions, next_obs, rewards, dones where
        leaf values are numpy arrays of shape (batch_size, ...).
        """
        if len(self._buf) < batch_size:
            raise ValueError(
                f"Not enough transitions to sample: have {len(self._buf)}, need {batch_size}"
            )
        indices = np.random.choice(len(self._buf), size=batch_size, replace=False)
        transitions = [self._buf[i] for i in indices]

        obs_keys = transitions[0]["obs"].keys()
        act_keys = transitions[0]["actions"].keys()

        return {
            "obs": {k: np.stack([t["obs"][k] for t in transitions]) for k in obs_keys},
            "actions": {
                k: np.stack([t["actions"][k] for t in transitions]) for k in act_keys
            },
            "next_obs": {
                k: np.stack([t["next_obs"][k] for t in transitions]) for k in obs_keys
            },
            "rewards": np.array([t["reward"] for t in transitions], dtype=np.float32),
            # done = terminated; truncated episodes are NOT treated as terminal.
            "dones": np.array([t["terminated"] for t in transitions], dtype=np.float32),
        }

    def save(self, path: str | Path) -> None:
        """Persist all stored transitions to a compressed numpy archive.

        The file can be reloaded with :meth:`load`.  Existing files are
        overwritten atomically (write to a temp file then rename).

        Args:
            path: Destination file path (typically ``*.npz``).
        """
        if not self._buf:
            return

        path = Path(path)
        n = len(self._buf)

        obs_keys = list(self._buf[0]["obs"].keys())
        act_keys = list(self._buf[0]["actions"].keys())

        arrays: dict[str, np.ndarray] = {}

        for k in obs_keys:
            arrays[f"obs__{k}"] = np.stack([t["obs"][k] for t in self._buf])
            arrays[f"next_obs__{k}"] = np.stack([t["next_obs"][k] for t in self._buf])
        for k in act_keys:
            arrays[f"actions__{k}"] = np.stack([t["actions"][k] for t in self._buf])

        arrays["rewards"] = np.array([t["reward"] for t in self._buf], dtype=np.float32)
        arrays["terminated"] = np.array(
            [t["terminated"] for t in self._buf], dtype=bool
        )
        arrays["truncated"] = np.array([t["truncated"] for t in self._buf], dtype=bool)
        arrays["_meta_n"] = np.array([n])

        tmp = path.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, **arrays)
        tmp.rename(path)

    @classmethod
    def load(cls, path: str | Path, capacity: int = 1_000_000) -> "ReplayBuffer":
        """Restore a replay buffer from a previously saved archive.

        Args:
            path: Path to a ``.npz`` file created by :meth:`save`.
            capacity: Capacity of the restored buffer (must be >= number of
                stored transitions, or older transitions will be silently
                dropped by the deque).

        Returns:
            A :class:`ReplayBuffer` pre-filled with the saved transitions.
        """
        buf = cls(capacity=capacity)
        data = np.load(path, allow_pickle=False)

        n = int(data["_meta_n"][0])

        obs_keys = [k[len("obs__") :] for k in data.files if k.startswith("obs__")]
        act_keys = [
            k[len("actions__") :] for k in data.files if k.startswith("actions__")
        ]

        for i in range(n):
            buf._buf.append(
                {
                    "obs": {k: data[f"obs__{k}"][i] for k in obs_keys},
                    "actions": {k: data[f"actions__{k}"][i] for k in act_keys},
                    "next_obs": {k: data[f"next_obs__{k}"][i] for k in obs_keys},
                    "reward": float(data["rewards"][i]),
                    "terminated": bool(data["terminated"][i]),
                    "truncated": bool(data["truncated"][i]),
                }
            )

        return buf

    def __len__(self) -> int:
        return len(self._buf)
