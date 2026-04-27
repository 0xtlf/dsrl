# Add visual state input to DSRL networks

## Overview

Currently $\pi^W$, $Q^A$, and $Q^W$ only observe raw proprioceptive joint angles (29 dims), leaving them blind to scene content such as object positions and task phase. Adding a lightweight trainable CNN vision encoder that projects raw camera frames to a compact embedding (B, 64) and concatenating it with the joint state will give all three networks the visual grounding they need to learn context-sensitive noise steering. This mirrors the approach taken in `dsrl_pi0`, where a ResNet34 + spatial softmax encoder is trained jointly with the SAC actor and critic.

## Why not use the GR00T VLM backbone features?

The EAGLE-2B backbone already computes rich visual+language embeddings internally, but reusing them as policy state is impractical for three reasons:

1. **Size.** The backbone outputs `(B, seq_len, backbone_embedding_dim)` — a sequence of thousands of tokens. Flattening this as MLP input is dimensionally intractable, and average-pooling discards most spatial structure.
2. **Transport and memory.** Backbone features are computed server-side. Returning them over ZMQ, storing them per transition in the replay buffer, and batching them at training time would add megabytes per transition and make the buffer memory-prohibitive at scale.
3. **No RL adaptation.** The VLM is frozen. Its representation is optimised for language-conditioned imitation, not for value estimation. A jointly-trained lightweight encoder can adapt its features toward the RL objective.

## Architecture diagrams

### Before: proprioception only

```mermaid
flowchart LR
    subgraph obs_dict["obs_dict (from replay buffer)"]
        V1["video.ego_view\nuint8 (B,H,W,3)"]
        V2["video.tpp_view\nuint8 (B,H,W,3)"]
        S1["state.left_arm · float32 (B,7)"]
        S2["state.right_arm · float32 (B,7)"]
        S3["state.waist    · float32 (B,3)"]
        S4["state.left_hand · float32 (B,D)"]
        S5["state.right_hand· float32 (B,D)"]
        T["task · list[str]"]
    end

    V1 -. unused by networks .- X1[ ]:::hidden
    V2 -. unused by networks .- X2[ ]:::hidden
    T  -. unused by networks .- X3[ ]:::hidden

    S1 & S2 & S3 & S4 & S5 --> SE["StateEncoder\nflatten + concat\n(B, ~29)"]

    SE --> pi["π^W  LatentActor\n(B, ~29) → w (B, 64)"]
    SE --> QW["Q^W  LatentCritic\n(B, ~29+64)  → Q"]
    SE --> QA["Q^A  ActionCritic\n(B, ~29+29)  → Q"]

    classDef hidden display:none
```

### After: proprioception + single RGB frame

```mermaid
flowchart LR
    subgraph obs_dict["obs_dict (from replay buffer)"]
        V1["video.ego_view\nuint8 (B,H,W,3)"]
        V2["video.tpp_view\nuint8 (B,H,W,3)"]
        S1["state.left_arm · float32 (B,7)"]
        S2["state.right_arm · float32 (B,7)"]
        S3["state.waist    · float32 (B,3)"]
        S4["state.left_hand · float32 (B,D)"]
        S5["state.right_hand· float32 (B,D)"]
        T["task · list[str]"]
    end

    T -. unused by networks .- X3[ ]:::hidden
    V2 -. unused by networks .- X4[ ]:::hidden

    V1 --> VE["VisionEncoder\nCNN + flatten + Linear\n(B,H,W,3) → (B,64)"]

    S1 & S2 & S3 & S4 & S5 --> SE["StateEncoder\nflatten + concat\n(B, ~29)"]

    VE & SE --> CAT["concat\n(B, ~93)"]

    CAT --> pi["π^W  LatentActor\n(B, ~93) → w (B, 64)"]
    CAT --> QW["Q^W  LatentCritic\n(B, ~93+64) → Q"]
    CAT --> QA["Q^A  ActionCritic\n(B, ~93+29) → Q"]

    classDef hidden display:none
```

## Implementation details

### `rl/networks.py`

Add a `VisionEncoder` module. Keep it shallow so it is trainable from scratch alongside the RL networks:

```python
class VisionEncoder(nn.Module):
    def __init__(self, in_channels: int, output_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, 32, 8, stride=4), nn.ReLU(),
            nn.Conv2d(32, 64, 4, stride=2),           nn.ReLU(),
            nn.Conv2d(64, 64, 3, stride=1),            nn.ReLU(),
            nn.Flatten(),
            # input to Linear depends on image size — computed dynamically
        )
        # add a final nn.Linear(cnn_out_dim, output_dim) after dry-run
```

Modify `StateEncoder` to accept an optional `VisionEncoder` and concatenate its output:

```python
# rl/networks.py  StateEncoder.__init__
self.obs_dim = proprioceptive_dim + vision_output_dim   # was: proprioceptive_dim only
```

The forward pass becomes:
```python
# rl/networks.py  StateEncoder.forward
prop = torch.cat([obs[k].reshape(B, -1) for k in self.obs_keys], dim=-1)
vis  = self.vision_encoder(image_tensor)   # (B, 64)
return torch.cat([prop, vis], dim=-1)      # (B, ~29 + 64 = ~93)
```

### `rl/config.py`

Add three new fields:

```python
vision_encoder_dim: int = 64        # output dim of the CNN
image_obs_keys: list[str] = field(  # which obs keys are uint8 camera frames
    default_factory=lambda: ["video.ego_view"]
)
image_height: int = 84
image_width:  int = 84
```

### `rl/dsrl_agent.py`

- `_to_numeric_tensor` currently filters out uint8 arrays (`np.issubdtype(v.dtype, np.floating)`). Add a parallel `_to_image_tensor` that picks only the `image_obs_keys`, stacks channels, and normalises to `[0, 1]`.
- Pass both tensors to `StateEncoder.forward`.
- Add `vision_encoder` parameters to all three optimisers (or give it a dedicated optimiser).

```python
# dsrl_agent.py  DSRLAgent.__init__
self.vision_encoder = VisionEncoder(
    in_channels=3 * len(config.image_obs_keys),
    output_dim=config.vision_encoder_dim,
).to(self.device)

# include in all three optimisers or add a shared encoder optimiser
```

```python
# dsrl_agent.py  DSRLAgent.update — replace the existing _to_numeric_tensor call
state      = self.state_encoder(obs_t,      image_t)       # (B, ~93)
next_state = self.state_encoder(next_obs_t, next_image_t)  # (B, ~93)
```

### `rl/rl.py`

In `_build_agent`, resize and pass image arrays to the `StateEncoder` so it can infer `in_channels` and spatial dims:

```python
# rl/rl.py  _build_agent
image_obs_space = {
    k: v.shape[1:]
    for k, v in sample["obs"].items()
    if isinstance(v, np.ndarray) and np.issubdtype(v.dtype, np.uint8)
    and k in config.image_obs_keys
}
```

## Tasks

- [ ] Verify that uint8 image arrays (`video.*` keys) are already stored in `ReplayBuffer` — they arrive in `msg["obs"]` and `buffer.add` stores the full obs dict without filtering (`replay_buffer.py:39-48`). Confirm their shape and dtype from a live rollout log.
- [ ] Decide on input resolution (`image_height`, `image_width`) and whether to resize images in the rollout process or lazily at training time in the encoder forward pass.
- [ ] Implement `VisionEncoder` in `rl/networks.py`. Do a dry-run with a dummy tensor to compute the flattened CNN output dim before the final `nn.Linear`.
- [ ] Modify `StateEncoder.__init__` and `forward` in `rl/networks.py` to accept and encode the image tensor, extending `obs_dim` by `vision_encoder_dim`.
- [ ] Add `vision_encoder_dim`, `image_obs_keys`, `image_height`, `image_width` to `DSRLConfig` in `rl/config.py`.
- [ ] Update `DSRLAgent.__init__` in `rl/dsrl_agent.py` to instantiate `VisionEncoder` and include its parameters in the optimisers.
- [ ] Add `_to_image_tensor` helper in `DSRLAgent.update` and wire it into both `state` and `next_state` encoding.
- [ ] Update `_build_agent` in `rl/rl.py` to pass `image_obs_space` to `DSRLAgent`.
- [ ] Update `DSRLConfig` CLI args in `rl/rl.py` argparse block.
- [ ] Sanity-check network input/output dims end-to-end: proprioceptive ~29 + visual 64 = ~93 for all three networks.
