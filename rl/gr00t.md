# Client

We are analyzing the file that runs the client, which sends observations to the server, receives actions from it, applies them in the dedicated environment, and collects the rewards, next observations, etc.

### Analyzed file

- File: Isaac-GR00T/gr00t/eval/rollout_policy.py

## High-level overview

### Wrapper config

TODO

### Gr00t Policy

Directly call the policy wrapper and store it in a variable.

```python
from gr00t.policy.server_client import PolicyClient
policy = PolicyClient(host=policy_client_host, port=policy_client_port)
```

### Rollout Policy

This is the main function which runs policy rollouts in parallel environments.

At the beginning, when you have not executed something, you obtain an observation like this:

```python
observations, _ = env.reset()
```

You then send those observations to the policy server which outputs the next actions to execute.
These actions are executed in the environment and we obtain the following next observations, rewards, terminations, truncations etc:

```python
policy.get_action(observations)
next_obs, rewards, terminations, truncations, env_infos = env.step(actions)
...
observations = next_obs
```

Summary: obs/reward is from the environment and action is from the policy.

### TODO

- ✅ Fetch obs, rewards etc from this class then send it to our RL API.
- ✅ Our RL API processes it
- ✅ Implement the SAC agent

---

# Server

_File: gr00t/policy/server_client.py_

The inference server spins up a ZeroMQ socket and listens for incoming requests.
It wraps all calls to the chosen policy. We'll need to check how to handle that correctly when modifying the noise.
It should work like this: We modify the base policy which sits in another file (gr00t.policy.gr00t_policy import Gr00tPolicy) then this server class wraps it as expected and the noise has already been modified.

_File: gr00t/policy/gr00t_policy.py_

The description of the class says it all.

```python
class Gr00tPolicy(BasePolicy):
    """Core policy class for Gr00t model inference.

    This policy handles the end-to-end inference pipeline:
    1. Validates input observations
    2. Processes observations with pretrained VLA processor
    3. Runs model inference
    4. Decodes and returns actions

    The policy expects observations with specific modalities (video, state, language)
    and returns actions in the format defined by the model's modality configuration.
    """
```

The main function of interest is: \_get_action.
It computes actions from observations. Here is the pipeline: \
 1. Unbatch observations into individual samples \
 2. Convert each to VLAStepData and process \
 3. Collate into model input batch \
 4. Run model inference \
 5. Decode and unnormalize actions

It takes as input the batched observation and returns a tuple of (actions_dict, info_dict)

The heart of the action generation happens here:

```python
self.model.get_action(**collated_inputs)
```

The model is taken from:

```python
model = AutoModel.from_pretrained("nvidia/GR00T-N1.6-G1-PnPAppleToPlate") # This corresponds to: https://huggingface.co/nvidia/GR00T-N1.6-G1-PnPAppleToPlate
model.eval()  # Set model to evaluation mode
model.to(device=device, dtype=torch.bfloat16)
```

### TODO

- Understand how the action is sampled. It calls directly the model using the transformers library (HF) but I don't understand how to modify the noise sampling. Claude suggested to overwrite directly the function in the gr00t_policy.py but we have to verify this.
- Implement a ZMQ Pull socket which listens to our ZMQ push socket from our DSRL implementation
- Implement a pipeline to launch and handle communication between sockets
