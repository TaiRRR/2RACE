from pathlib import Path
import os

REVISION = "2RACE_EDGE_TRUSTED_LOADER_V1"

def load_checkpoint(path, *, map_location="cpu"):
    if map_location != "cpu":
        raise ValueError("FULL_EDGE boundary restoration must first load on CPU")
    checkpoint = Path(path).expanduser().resolve(strict=True)
    if not checkpoint.is_file():
        raise FileNotFoundError(str(checkpoint))
    forced = os.environ.get("TORCH_FORCE_WEIGHTS_ONLY_LOAD", "").lower()
    if forced in ("1", "y", "yes", "true"):
        raise RuntimeError("Unset TORCH_FORCE_WEIGHTS_ONLY_LOAD before loading boundary checkpoints")
    import torch
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if type(payload) is not dict or payload.get("schema") != "TMC_EDGE_DDQN_BOUNDARY_V2":
        raise ValueError("Expected a complete TMC_EDGE_DDQN_BOUNDARY_V2 checkpoint")
    required = {"identity", "config", "training_context", "specifications", "online", "target",
                "optimizers", "replay", "replay_capacity", "updates", "joint_steps",
                "optimizer_step_reservations", "rng", "torch_rng", "python_global_rng",
                "numpy_rng", "batch_size", "frozen", "next_episode_boundary", "uncommitted_episode"}
    missing = required - payload.keys()
    if missing:
        raise ValueError("Incomplete FULL_EDGE boundary: " + ", ".join(sorted(missing)))
    context = payload["training_context"]
    seed = context.get("victim_seed")
    if (context.get("environment") != "edge"
            or type(seed) is not int or seed not in range(5)
            or payload["config"].get("seed") != seed):
        raise ValueError("Checkpoint does not match expected 5-seed (0..4) FULL_EDGE boundary")
    return payload
