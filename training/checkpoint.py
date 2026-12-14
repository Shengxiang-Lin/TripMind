"""Training state serialization and exact random-state restoration."""
from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import torch

TRAINING_STATE_FILE = "training_state.pt"


def _torch_load(path: Path):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def _move_optimizer_state(optimizer: torch.optim.Optimizer, device: torch.device) -> None:
    for state in optimizer.state.values():
        for key, value in list(state.items()):
            if torch.is_tensor(value):
                state[key] = value.to(device)


def _capture_rng_state() -> dict[str, Any]:
    state: dict[str, Any] = {
        "python_random_state": random.getstate(),
        "torch_rng_state": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda_rng_state_all"] = torch.cuda.get_rng_state_all()
    return state


def _restore_rng_state(state: dict[str, Any]) -> None:
    if state.get("python_random_state") is not None:
        random.setstate(state["python_random_state"])
    if state.get("torch_rng_state") is not None:
        torch.set_rng_state(state["torch_rng_state"])
    if torch.cuda.is_available() and state.get("cuda_rng_state_all") is not None:
        torch.cuda.set_rng_state_all(state["cuda_rng_state_all"])


def _save_training_state(
    checkpoint_dir: Path,
    *,
    optimizer: torch.optim.Optimizer,
    scheduler,
    epoch_completed: int,
    global_step: int,
    best_metric: float,
    history: list[dict[str, Any]],
    run_config: dict[str, Any],
    micro_steps_completed: int = 0,
    running_loss: float = 0.0,
    running_acc: float = 0.0,
) -> None:
    payload = {
        "schema_version": 1,
        "epoch_completed": int(epoch_completed),
        "micro_steps_completed": int(micro_steps_completed),
        "running_loss": float(running_loss),
        "running_acc": float(running_acc),
        "global_step": int(global_step),
        "best_metric": float(best_metric),
        "history": history,
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "run_config": run_config,
        "rng": _capture_rng_state(),
    }
    torch.save(payload, checkpoint_dir / TRAINING_STATE_FILE)
    (checkpoint_dir / "progress.json").write_text(
        json.dumps(
            {
                "global_step": global_step,
                "epoch_completed": epoch_completed,
                "micro_steps_completed": micro_steps_completed,
                "state_written": True,
            }
        )
    )
