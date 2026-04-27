"""Neural network modules for DSRL.

Implements three networks:
  - StateEncoder:  Flattens a dict of observation arrays into a 1D tensor.
  - ActionCritic:  Double Q-network Q^A(s, a) over physical actions.
  - LatentCritic:  Double Q-network Q^W(s, w) over latent noise vectors.
  - LatentActor:   Stochastic policy π^W(s) → w in the latent noise space.
"""

from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Normal


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _build_mlp(
    input_dim: int, output_dim: int, hidden_dim: int, n_hidden: int
) -> nn.Sequential:
    """Construct a ReLU MLP with n_hidden hidden layers of width hidden_dim."""
    layers: list[nn.Module] = [nn.Linear(input_dim, hidden_dim), nn.ReLU()]
    for _ in range(n_hidden - 1):
        layers += [nn.Linear(hidden_dim, hidden_dim), nn.ReLU()]
    layers.append(nn.Linear(hidden_dim, output_dim))
    return nn.Sequential(*layers)


# ---------------------------------------------------------------------------
# State encoder
# ---------------------------------------------------------------------------


class StateEncoder(nn.Module):
    """Encodes a dict of observation arrays into a flat 1D tensor.

    Observation keys are sorted for deterministic ordering. All values are cast
    to float32 and concatenated along the feature dimension.

    Args:
        obs_space: Mapping from observation key to shape tuple (not including
            the batch dimension).
        device: PyTorch device string; tensors are moved here in forward().
    """

    def __init__(self, obs_space: Dict[str, Tuple[int, ...]], device: str):
        super().__init__()
        self.obs_keys: list[str] = sorted(obs_space.keys())
        self._device = device
        self.obs_dim: int = int(sum(np.prod(shape) for shape in obs_space.values()))

    def forward(self, obs: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Concatenate all observation tensors into a single flat tensor.

        Args:
            obs: Mapping from key to tensor of shape (B, *feature_shape).

        Returns:
            Float tensor of shape (B, obs_dim).
        """
        parts: list[torch.Tensor] = []
        for k in self.obs_keys:
            t = obs[k].to(self._device).float()
            parts.append(t.reshape(t.shape[0], -1))
        return torch.cat(parts, dim=-1)


# ---------------------------------------------------------------------------
# Action Critic  Q^A(s, a)
# ---------------------------------------------------------------------------


class ActionCritic(nn.Module):
    """Twin Delayed Double Q-network over physical actions Q^A(s, a).

    Two independent Q-heads (Q1, Q2) mitigate overestimation bias.  The caller
    should take min(Q1, Q2) when computing target values.

    Args:
        state_dim: Dimensionality of the flat state vector.
        action_dim: Dimensionality of the physical action vector.
        hidden_dim: Width of hidden layers.
        n_hidden: Number of hidden layers per Q-head.
    """

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        hidden_dim: int,
        n_hidden: int,
    ):
        super().__init__()
        input_dim = state_dim + action_dim
        self.q1 = _build_mlp(input_dim, 1, hidden_dim, n_hidden)
        self.q2 = _build_mlp(input_dim, 1, hidden_dim, n_hidden)

    def forward(
        self, state: torch.Tensor, action: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute both Q-values.

        Args:
            state:  Float tensor of shape (B, state_dim).
            action: Float tensor of shape (B, action_dim).

        Returns:
            Tuple (Q1, Q2), each of shape (B, 1).
        """
        x = torch.cat([state, action], dim=-1)
        return self.q1(x), self.q2(x)

    def q_min(self, state: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """Return element-wise min(Q1, Q2) for conservative target estimation.

        Args:
            state:  Float tensor of shape (B, state_dim).
            action: Float tensor of shape (B, action_dim).

        Returns:
            Float tensor of shape (B, 1).
        """
        q1, q2 = self.forward(state, action)
        return torch.min(q1, q2)


# ---------------------------------------------------------------------------
# Latent-Noise Critic  Q^W(s, w)
# ---------------------------------------------------------------------------


class LatentCritic(nn.Module):
    """Twin Delayed Double Q-network over latent noise vectors Q^W(s, w).

    Mirrors ActionCritic but conditions on the latent noise w instead of the
    physical action a.  Used for the distillation step and actor update.

    Args:
        state_dim:  Dimensionality of the flat state vector.
        latent_dim: Dimensionality of the latent noise vector w.
        hidden_dim: Width of hidden layers.
        n_hidden:   Number of hidden layers per Q-head.
    """

    def __init__(
        self,
        state_dim: int,
        latent_dim: int,
        hidden_dim: int,
        n_hidden: int,
    ):
        super().__init__()
        input_dim = state_dim + latent_dim
        self.q1 = _build_mlp(input_dim, 1, hidden_dim, n_hidden)
        self.q2 = _build_mlp(input_dim, 1, hidden_dim, n_hidden)

    def forward(
        self, state: torch.Tensor, noise: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute both Q-values.

        Args:
            state: Float tensor of shape (B, state_dim).
            noise: Float tensor of shape (B, latent_dim).

        Returns:
            Tuple (Q1, Q2), each of shape (B, 1).
        """
        x = torch.cat([state, noise], dim=-1)
        return self.q1(x), self.q2(x)

    def q_min(self, state: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        """Return element-wise min(Q1, Q2).

        Args:
            state: Float tensor of shape (B, state_dim).
            noise: Float tensor of shape (B, latent_dim).

        Returns:
            Float tensor of shape (B, 1).
        """
        q1, q2 = self.forward(state, noise)
        return torch.min(q1, q2)


# ---------------------------------------------------------------------------
# Latent-Noise Actor  π^W(s)
# ---------------------------------------------------------------------------


class LatentActor(nn.Module):
    """Stochastic Gaussian policy in the latent noise space π^W(s) → w.

    Outputs a mean μ and log-std log σ for a diagonal Gaussian.  Sampling uses
    PyTorch's ``rsample()`` (reparameterization trick) so gradients flow from
    Q^W back through w to the actor parameters.

    Args:
        state_dim:   Dimensionality of the flat state vector.
        latent_dim:  Dimensionality of the latent noise vector w.
        hidden_dim:  Width of hidden layers in the shared trunk.
        n_hidden:    Number of hidden layers.
        log_std_min: Lower clamp applied to the log-std head output.
        log_std_max: Upper clamp applied to the log-std head output.
    """

    def __init__(
        self,
        state_dim: int,
        latent_dim: int,
        hidden_dim: int,
        n_hidden: int,
        log_std_min: float = -20.0,
        log_std_max: float = 2.0,
    ):
        super().__init__()
        self.log_std_min = log_std_min
        self.log_std_max = log_std_max

        # Shared feature trunk
        trunk_layers: list[nn.Module] = [nn.Linear(state_dim, hidden_dim), nn.ReLU()]
        for _ in range(n_hidden - 1):
            trunk_layers += [nn.Linear(hidden_dim, hidden_dim), nn.ReLU()]
        self.trunk = nn.Sequential(*trunk_layers)

        # Separate output heads for mean and log-std
        self.mean_head = nn.Linear(hidden_dim, latent_dim)
        self.log_std_head = nn.Linear(hidden_dim, latent_dim)

    def forward(self, state: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute the Gaussian parameters for the latent distribution.

        Args:
            state: Float tensor of shape (B, state_dim).

        Returns:
            Tuple (mean, log_std), each of shape (B, latent_dim).
        """
        h = self.trunk(state)
        mean = self.mean_head(h)
        log_std = self.log_std_head(h).clamp(self.log_std_min, self.log_std_max)
        return mean, log_std

    def sample(
        self, state: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample w ~ π^W(s) via the reparameterization trick.

        Gradients flow through ``w`` back to the actor parameters (mean_head,
        log_std_head, trunk) enabling policy gradient via Q^W.

        The caller receives ``mean`` and ``log_std`` so that the analytical
        KL-divergence against N(0, I) can be computed without an extra forward
        pass::

            KL = 0.5 * sum(μ² + σ² - 1 - 2·log σ)

        Args:
            state: Float tensor of shape (B, state_dim).

        Returns:
            Tuple of:
              - w:       Sampled latent noise via rsample(), shape (B, latent_dim).
              - mean:    Distribution mean μ, shape (B, latent_dim).
              - log_std: Distribution log-std log σ, shape (B, latent_dim).
        """
        mean, log_std = self.forward(state)
        std = log_std.exp()
        dist = Normal(mean, std)
        w = dist.rsample()  # reparameterization: w = μ + ε·σ,  ε ~ N(0,I)
        return w, mean, log_std
