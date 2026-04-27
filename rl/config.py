"""DSRL hyperparameter configuration via dataclasses."""

from dataclasses import dataclass, field

import torch


@dataclass
class DSRLConfig:
    """All hyperparameters for the DSRL training run.

    Attributes:
        actor_lr: Learning rate for the latent-noise actor π^W.
        action_critic_lr: Learning rate for the action critic Q^A.
        latent_critic_lr: Learning rate for the latent-noise critic Q^W.
        gamma: Discount factor γ ∈ (0, 1].
        tau: Target-network smoothing coefficient τ for Polyak averaging.
        latent_dim: Dimensionality of the latent noise vector w.
        hidden_dim: Width of MLP hidden layers.
        n_hidden_layers: Number of hidden layers in each MLP.
        batch_size: Number of transitions per gradient update (B).
        noise_samples: Number of noise vectors sampled per state during the
            latent-critic distillation step (M).
        beta_kl: Weight for the KL-divergence penalty in the actor loss.
            Keeps π^W close to the N(0,I) prior expected by the diffusion policy.
        replay_capacity: Maximum number of transitions stored in the replay buffer.
        min_transitions_before_training: Warm-up transitions before training starts.
        device: PyTorch device string ("cuda", "cpu", or "mps").
        log_std_min: Lower clamp for actor log-std output.
        log_std_max: Upper clamp for actor log-std output.
        transition_port: ZeroMQ port for receiving env transitions.
        transition_host: ZeroMQ interface to bind on.
        log_interval: Print buffer stats every this many received transitions.
        buffer_path: File path for saving/loading the replay buffer (.npz).
        save_interval: Save the replay buffer every this many transitions.
        checkpoint_dir: Directory where agent weight checkpoints are written.
        checkpoint_interval: Save agent weights every this many transitions.
    """

    # --- Learning rates ---
    actor_lr: float = 3e-4
    action_critic_lr: float = 3e-4
    latent_critic_lr: float = 3e-4

    # --- RL hyperparameters ---
    gamma: float = 0.99
    tau: float = 0.005

    # --- Architecture ---
    latent_dim: int = 64
    hidden_dim: int = 256
    n_hidden_layers: int = 2

    # --- Training ---
    batch_size: int = 256
    noise_samples: int = 16  # M
    beta_kl: float = 0.1  # KL-divergence weight keeping π^W close to N(0,I)
    # One gradient update is performed per this many env transitions received.
    # Default of 1 gives the standard SAC 1:1 UTD ratio, independent of the
    # number of parallel environments or ZeroMQ message batching.
    train_every_n_steps: int = 1

    # --- Replay buffer ---
    replay_capacity: int = 1_000_000
    min_transitions_before_training: int = 1000

    # --- Device (auto-detected if not overridden) ---
    device: str = field(
        default_factory=lambda: (
            "cuda"
            if torch.cuda.is_available()
            else "mps"
            if torch.backends.mps.is_available()
            else "cpu"
        )
    )

    # --- Actor distribution bounds ---
    log_std_min: float = -20.0
    log_std_max: float = 2.0

    # --- ZeroMQ ---
    transition_port: int = 5556
    transition_host: str = "*"
    log_interval: int = 1000

    # --- Checkpointing ---
    buffer_path: str = "replay_buffer.npz"  # Path for saving/loading the replay buffer
    save_interval: int = 10_000  # Save the buffer every this many transitions
    checkpoint_dir: str = "checkpoints"  # Directory for agent weight checkpoints (.pt)
    checkpoint_interval: int = 10_000  # Save agent weights every this many transitions
