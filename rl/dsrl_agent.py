"""DSRL Agent — Diffusion Steering via Reinforcement Learning.

Implements the three-network DSRL training loop:
  1. Action Critic update  (TD backup via target Q^A)
  2. Latent Critic update  (distillation from Q^A through the frozen diffusion policy)
  3. Actor update          (maximise Q^W with frozen critic parameters)
  4. Polyak target updates (soft update of Q^A_target and Q^W_target)
"""

import copy
from typing import Any, Callable, Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from config import DSRLConfig
from networks import ActionCritic, LatentActor, LatentCritic, StateEncoder


class DSRLAgent:
    """DSRL agent that trains a latent-noise actor to steer a frozen diffusion policy.

    Architecture
    ------------
    - Q^A  (ActionCritic):  Double Q-network conditioned on (s, a), where a is
      a physical robot action.  Trained via standard TD backup.
    - Q^W  (LatentCritic):  Double Q-network conditioned on (s, w), where w is
      a latent noise vector.  Trained by distilling Q^A through the diffusion
      policy: Q^W(s,w) ← Q^A(s, π_dp(s,w)).
    - π^W  (LatentActor):   Gaussian policy in the latent space.  Trained to
      maximise Q^W(s, w) via the reparameterization trick.

    Both Q^A and Q^W maintain frozen target networks updated via Polyak averaging.

    Args:
        obs_space:            Mapping from obs key to shape tuple (no batch dim).
        action_dim:           Dimensionality of the physical action vector.
        diffusion_policy_fn:  Callable ``(state, noise) -> action`` representing
                              the frozen diffusion policy π_dp.  Gradients are
                              never propagated through this callable.
        config:               DSRLConfig with all hyperparameters.
    """

    def __init__(
        self,
        obs_space: Dict[str, Tuple[int, ...]],
        action_dim: int,
        diffusion_policy_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
        config: DSRLConfig,
    ):
        self.config = config
        self.device = torch.device(config.device)
        self._diffusion_policy_fn = diffusion_policy_fn

        # ------------------------------------------------------------------ #
        # Networks                                                             #
        # ------------------------------------------------------------------ #
        self.state_encoder = StateEncoder(obs_space, config.device).to(self.device)
        state_dim: int = self.state_encoder.obs_dim

        self.action_critic = ActionCritic(
            state_dim, action_dim, config.hidden_dim, config.n_hidden_layers
        ).to(self.device)

        self.latent_critic = LatentCritic(
            state_dim, config.latent_dim, config.hidden_dim, config.n_hidden_layers
        ).to(self.device)

        self.actor = LatentActor(
            state_dim,
            config.latent_dim,
            config.hidden_dim,
            config.n_hidden_layers,
            config.log_std_min,
            config.log_std_max,
        ).to(self.device)

        # ------------------------------------------------------------------ #
        # Target networks (Polyak-averaged copies, never directly trained)    #
        # ------------------------------------------------------------------ #
        self.action_critic_target = copy.deepcopy(self.action_critic).to(self.device)
        self.latent_critic_target = copy.deepcopy(self.latent_critic).to(self.device)

        for p in self.action_critic_target.parameters():
            p.requires_grad = False
        for p in self.latent_critic_target.parameters():
            p.requires_grad = False

        # ------------------------------------------------------------------ #
        # Optimizers                                                           #
        # ------------------------------------------------------------------ #
        self.action_critic_optimizer = torch.optim.Adam(
            self.action_critic.parameters(), lr=config.action_critic_lr
        )
        self.latent_critic_optimizer = torch.optim.Adam(
            self.latent_critic.parameters(), lr=config.latent_critic_lr
        )
        self.actor_optimizer = torch.optim.Adam(
            self.actor.parameters(), lr=config.actor_lr
        )

    # ---------------------------------------------------------------------- #
    # Diffusion policy interface                                               #
    # ---------------------------------------------------------------------- #

    def diffusion_policy(
        self, state: torch.Tensor, noise: torch.Tensor
    ) -> torch.Tensor:
        """Query the frozen diffusion policy π_dp(s, w) → physical action a.

        Wraps ``_diffusion_policy_fn`` inside ``torch.no_grad()`` so gradients
        are never propagated through the diffusion model.

        Args:
            state: Flat state tensor of shape (B, state_dim).
            noise: Latent noise tensor of shape (B, latent_dim).

        Returns:
            Physical action tensor of shape (B, action_dim).
        """
        with torch.no_grad():
            return self._diffusion_policy_fn(state, noise)

    # ---------------------------------------------------------------------- #
    # Main update                                                              #
    # ---------------------------------------------------------------------- #

    def update(self, batch: Dict[str, Any]) -> Dict[str, float]:
        """Perform one full DSRL gradient update step.

        Steps executed in order:
          1. Action Critic update  (TD learning from replay data)
          2. Latent Critic update  (distillation from Q^A via π_dp)
          3. Actor update          (maximise Q^W)
          4. Polyak soft updates of Q^A_target and Q^W_target

        Args:
            batch: Dict produced by ReplayBuffer.sample(), containing:
                - obs      (dict[str, np.ndarray]):  shape (B, *obs_shape)
                - actions  (dict[str, np.ndarray]):  shape (B, *act_shape)
                - next_obs (dict[str, np.ndarray]):  shape (B, *obs_shape)
                - rewards  (np.ndarray):             shape (B,)
                - dones    (np.ndarray):             shape (B,)

        Returns:
            Dict of scalar metrics suitable for logging to TensorBoard / wandb:
              - loss/action_critic
              - loss/latent_critic
              - loss/actor
              - loss/kl_divergence  (KL of π^W from N(0,I); rising value signals prior drift)
              - q/mean_action_critic
              - q/mean_latent_critic
        """
        # ---- Convert numpy arrays to device tensors ---- #
        obs_t: Dict[str, torch.Tensor] = {
            k: torch.tensor(v, dtype=torch.float32, device=self.device)
            for k, v in batch["obs"].items()
        }
        next_obs_t: Dict[str, torch.Tensor] = {
            k: torch.tensor(v, dtype=torch.float32, device=self.device)
            for k, v in batch["next_obs"].items()
        }

        # Flatten all action keys into a single vector per transition
        action_parts = [
            torch.tensor(v, dtype=torch.float32, device=self.device).reshape(
                v.shape[0], -1
            )
            for v in batch["actions"].values()
        ]
        actions = torch.cat(action_parts, dim=-1)  # (B, action_dim)

        rewards = torch.tensor(
            batch["rewards"], dtype=torch.float32, device=self.device
        ).unsqueeze(-1)  # (B, 1)
        dones = torch.tensor(
            batch["dones"], dtype=torch.float32, device=self.device
        ).unsqueeze(-1)  # (B, 1)

        # ---- Encode observations into flat state vectors ---- #
        state = self.state_encoder(obs_t)  # (B, state_dim)
        next_state = self.state_encoder(next_obs_t)  # (B, state_dim)

        # ---- Training steps ---- #
        ac_loss, mean_q_a = self._update_action_critic(
            state, actions, rewards, dones, next_state
        )
        lc_loss, mean_q_w = self._update_latent_critic(state)
        actor_loss, kl_div = self._update_actor(state)

        # ---- Soft target updates ---- #
        self._soft_update(self.action_critic, self.action_critic_target)
        self._soft_update(self.latent_critic, self.latent_critic_target)

        return {
            "loss/action_critic": ac_loss,
            "loss/latent_critic": lc_loss,
            "loss/actor": actor_loss,
            "loss/kl_divergence": kl_div,
            "q/mean_action_critic": mean_q_a,
            "q/mean_latent_critic": mean_q_w,
        }

    # ---------------------------------------------------------------------- #
    # Individual update steps                                                  #
    # ---------------------------------------------------------------------- #

    def _update_action_critic(
        self,
        state: torch.Tensor,
        actions: torch.Tensor,
        rewards: torch.Tensor,
        dones: torch.Tensor,
        next_state: torch.Tensor,
    ) -> Tuple[float, float]:
        """Update Q^A via one-step TD backup.

        Target:
            y = r + γ · (1 - done) · min(Q^A_t1(s', a'), Q^A_t2(s', a'))
        where a' = π_dp(s', w'),  w' ~ π^W(s').

        Loss:
            MSE(Q^A_1(s, a), y) + MSE(Q^A_2(s, a), y)

        Args:
            state:      (B, state_dim)
            actions:    (B, action_dim)  — actions recorded in the replay buffer
            rewards:    (B, 1)
            dones:      (B, 1)
            next_state: (B, state_dim)

        Returns:
            Tuple of (scalar TD loss, mean Q-value for logging).
        """
        with torch.no_grad():
            # Sample next latent noise from actor (no grad needed here)
            next_w, _, _ = self.actor.sample(next_state)
            # Decode to physical action via frozen diffusion policy
            next_action = self.diffusion_policy(next_state, next_w)
            # Conservative target: use min over twin heads of target network
            q1_tgt, q2_tgt = self.action_critic_target(next_state, next_action)
            y = (
                rewards + self.config.gamma * (1.0 - dones) * torch.min(q1_tgt, q2_tgt)
            ).detach()

        q1, q2 = self.action_critic(state, actions)
        loss = F.mse_loss(q1, y) + F.mse_loss(q2, y)

        self.action_critic_optimizer.zero_grad()
        loss.backward()
        self.action_critic_optimizer.step()

        mean_q = ((q1 + q2) / 2.0).detach().mean().item()
        return loss.item(), mean_q

    def _update_latent_critic(self, state: torch.Tensor) -> Tuple[float, float]:
        """Update Q^W via distillation from Q^A through the frozen diffusion policy.

        For each state s in the batch, sample M noise vectors w ~ N(0, I).

        Distillation target (no gradients through π_dp or Q^A):
            y_distill = min(Q^A_1(s, π_dp(s, w)), Q^A_2(s, π_dp(s, w)))

        Loss:
            MSE(Q^W_1(s, w), y_distill) + MSE(Q^W_2(s, w), y_distill)

        Args:
            state: (B, state_dim)

        Returns:
            Tuple of (scalar distillation loss, mean Q^W value for logging).
        """
        B = state.shape[0]
        M = self.config.noise_samples

        # Draw M i.i.d. Gaussian noise vectors per state → (B·M, latent_dim)
        w = torch.randn(B * M, self.config.latent_dim, device=self.device)

        # Expand each state M times to align with w → (B·M, state_dim)
        state_expanded = state.unsqueeze(1).expand(B, M, -1).reshape(B * M, -1)

        # Compute distillation targets — stop gradients through π_dp and Q^A
        with torch.no_grad():
            action_dp = self.diffusion_policy(state_expanded, w)  # (B·M, action_dim)
            q1_a, q2_a = self.action_critic(state_expanded, action_dp)
            y_distill = torch.min(q1_a, q2_a)  # (B·M, 1)

        q1_w, q2_w = self.latent_critic(state_expanded, w)
        loss = F.mse_loss(q1_w, y_distill) + F.mse_loss(q2_w, y_distill)

        self.latent_critic_optimizer.zero_grad()
        loss.backward()
        self.latent_critic_optimizer.step()

        mean_q = ((q1_w + q2_w) / 2.0).detach().mean().item()
        return loss.item(), mean_q

    def _update_actor(self, state: torch.Tensor) -> Tuple[float, float]:
        """Update π^W by maximising Q^W(s, w) with KL regularization to N(0, I).

        Because the frozen diffusion policy expects w ~ N(0, I), we penalise the
        actor for drifting away from that prior using the analytical KL divergence
        for a diagonal Gaussian::

            KL(N(μ,σ²) ‖ N(0,I)) = 0.5 · Σ(μ² + σ² - 1 - 2·log σ)

        Freezes Q^W parameters during the backward pass so that only π^W
        receives gradient updates.  Sampling uses the reparameterization trick
        so gradients flow from Q^W through w back to the actor.

        Loss:
            L_actor = -mean[ min(Q^W_1(s,w), Q^W_2(s,w)) ] + β_kl · mean[KL]
        where w ~ π^W(s) via rsample().

        Args:
            state: (B, state_dim)

        Returns:
            Tuple of (scalar actor loss, mean KL divergence for logging).
        """
        # Freeze latent critic parameters: only actor parameters are updated
        for p in self.latent_critic.parameters():
            p.requires_grad = False

        # Sample w and retrieve distribution parameters for analytical KL
        w, mean, log_std = self.actor.sample(state)  # grad flows through w → actor

        # Analytical KL: KL(N(μ,σ²) ‖ N(0,I)) = 0.5·Σ(μ² + σ² - 1 - 2·log σ)
        kl_div = 0.5 * (mean.pow(2) + log_std.exp().pow(2) - 1.0 - 2.0 * log_std)
        # Sum over latent dimensions, shape → (B, 1)
        kl_div = kl_div.sum(dim=-1, keepdim=True)

        q1_w, q2_w = self.latent_critic(state, w)
        actor_loss = -torch.min(q1_w, q2_w).mean() + self.config.beta_kl * kl_div.mean()

        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        self.actor_optimizer.step()

        # Unfreeze latent critic for subsequent distillation updates
        for p in self.latent_critic.parameters():
            p.requires_grad = True

        return actor_loss.item(), kl_div.detach().mean().item()

    # ---------------------------------------------------------------------- #
    # Polyak averaging                                                         #
    # ---------------------------------------------------------------------- #

    def _soft_update(self, online: nn.Module, target: nn.Module) -> None:
        """Apply Polyak averaging: θ_target ← τ·θ_online + (1-τ)·θ_target.

        Args:
            online: The actively trained network.
            target: The slowly-updated target network.
        """
        tau = self.config.tau
        with torch.no_grad():
            for p_o, p_t in zip(online.parameters(), target.parameters()):
                p_t.data.mul_(1.0 - tau)
                p_t.data.add_(tau * p_o.data)

    # ---------------------------------------------------------------------- #
    # Persistence                                                              #
    # ---------------------------------------------------------------------- #

    def save(self, path: str) -> None:
        """Checkpoint all network and optimiser states.

        Args:
            path: File path for the ``.pt`` checkpoint.
        """
        torch.save(
            {
                "action_critic": self.action_critic.state_dict(),
                "action_critic_target": self.action_critic_target.state_dict(),
                "latent_critic": self.latent_critic.state_dict(),
                "latent_critic_target": self.latent_critic_target.state_dict(),
                "actor": self.actor.state_dict(),
                "action_critic_optimizer": self.action_critic_optimizer.state_dict(),
                "latent_critic_optimizer": self.latent_critic_optimizer.state_dict(),
                "actor_optimizer": self.actor_optimizer.state_dict(),
            },
            path,
        )

    def load(self, path: str) -> None:
        """Restore all network and optimiser states from a checkpoint.

        Args:
            path: File path of a checkpoint saved by :meth:`save`.
        """
        ckpt = torch.load(path, map_location=self.device)
        self.action_critic.load_state_dict(ckpt["action_critic"])
        self.action_critic_target.load_state_dict(ckpt["action_critic_target"])
        self.latent_critic.load_state_dict(ckpt["latent_critic"])
        self.latent_critic_target.load_state_dict(ckpt["latent_critic_target"])
        self.actor.load_state_dict(ckpt["actor"])
        self.action_critic_optimizer.load_state_dict(ckpt["action_critic_optimizer"])
        self.latent_critic_optimizer.load_state_dict(ckpt["latent_critic_optimizer"])
        self.actor_optimizer.load_state_dict(ckpt["actor_optimizer"])
