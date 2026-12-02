"""Train the maintained nineteen-negative input ablations with resumable scheduling."""

from pathlib import Path
from datetime import datetime
import argparse
import json
import os
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tripmind.runtime import ensure_runtime

if __name__ == "__main__":
    ensure_runtime()
from filelock import FileLock
from training.prepare_data import GROUPS, digest, prepare_ablations, verify_dataset
from tripmind.config import get_config, resolve_project_path


def atomic_json(path, value):
    fd, name = tempfile.mkstemp(prefix=".status-", dir=path.parent)
    try:
        with os.fdopen(fd, "w") as stream:
            json.dump(value, stream, indent=2)
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


def is_live(status, output):
    process = Path("/proc") / str(status.get("pid", 0))
    try:
        return (process / "stat").read_text().split()[2] != "Z" and str(output).encode() in (
            process / "cmdline"
        ).read_bytes()
    except OSError:
        return False


def recovery_checkpoint(output):
    candidates = []
    for name in ["last", "recovery-0", "recovery-1"]:
        directory = output / name
        if (
            not (directory / "training_state.pt").is_file()
            or not (directory / "progress.json").is_file()
        ):
            continue
        progress = json.loads((directory / "progress.json").read_text())
        if progress.get("state_written"):
            candidates.append((progress["global_step"], directory))
    return max(candidates, default=(0, None), key=lambda item: item[0])[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", default=None, help="Experiment directory containing one run per input variant"
    )
    parser.add_argument("--data-root", default="data/processed/preference")
    parser.add_argument("--devices", nargs="+", default=["cuda:0"])
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Adopt live workers or resume complete recovery checkpoints",
    )
    names = [
        "epochs",
        "max_train_contexts_per_source",
        "max_validation_contexts_per_source",
        "batch_size",
        "gradient_accumulation_steps",
        "seed",
        "max_length",
    ]
    for name in names:
        parser.add_argument("--" + name.replace("_", "-"), type=int, default=None)
    args = parser.parse_args()
    os.chdir(ROOT)
    output = resolve_project_path(
        args.output or f"models/runs/experiment-{datetime.now():%Y%m%d-%H%M%S}"
    )
    source = resolve_project_path(args.data_root)
    verify_dataset(source)
    data = prepare_ablations(source)
    config = get_config()["training"]["preference"]
    parameters = {
        name: getattr(args, name) if getattr(args, name) is not None else config[name]
        for name in names
    }
    protocol = dict(
        schema_version=1,
        groups=list(GROUPS),
        negatives_per_positive=19,
        candidates_per_context=20,
        source_manifest_sha256=digest(source / "manifest.json"),
        training_defaults=config,
        parameters=parameters,
        selection_metric=config["selection_metric"],
        min_improvement=config["min_improvement"],
    )
    output.mkdir(parents=True, exist_ok=True)
    with FileLock(str(output / ".experiment.lock"), timeout=1):
        protocol_file = output / "experiment.json"
        if protocol_file.exists():
            if not args.resume:
                raise SystemExit("Experiment exists; use --resume or a new --output")
            if json.loads(protocol_file.read_text()) != protocol:
                raise SystemExit("Resume configuration or dataset differs")
        else:
            if any(p.name != ".experiment.lock" for p in output.iterdir()):
                raise SystemExit("Refusing to overwrite a nonempty experiment directory")
            atomic_json(protocol_file, protocol)
        state_file = output / "status.json"
        states = json.loads(state_file.read_text()) if state_file.exists() else {}
        pending = list(GROUPS)
        active = {}
        children = {}
        while pending or active:
            for group in list(pending):
                run = output / group
                summary = run / "train_summary.json"
                if (
                    summary.exists()
                    and json.loads(summary.read_text())["completed_epochs"] >= parameters["epochs"]
                ):
                    states[group] = dict(stage="trained")
                    pending.remove(group)
                elif is_live(states.get(group, {}), run):
                    active[group] = states[group]["device"]
                    pending.remove(group)
            for group, device in list(active.items()):
                run = output / group
                if is_live(states[group], run):
                    continue
                summary = run / "train_summary.json"
                passed = (
                    summary.exists()
                    and json.loads(summary.read_text())["completed_epochs"] >= parameters["epochs"]
                )
                states[group]["stage"] = "trained" if passed else "failed"
                if group in children:
                    children[group].wait()
                del active[group]
                atomic_json(state_file, states)
                if not passed:
                    raise SystemExit(
                        f"{group} failed; inspect {output/group}.log and resume after resolving the error"
                    )
            for device in args.devices:
                if device in active.values() or not pending:
                    continue
                group = pending.pop(0)
                run = output / group
                command = [
                    sys.executable,
                    "-u",
                    "-m",
                    "training.train",
                    "--data-root",
                    str(data[group]),
                    "--output",
                    str(run),
                    "--device",
                    device,
                ]
                command.extend(["--model", config["base_model"]])
                for name in (
                    "learning_rate",
                    "weight_decay",
                    "warmup_ratio",
                    "max_grad_norm",
                    "history_char_limit",
                    "history_dropout",
                    "profile_dropout",
                    "lora_rank",
                    "checkpoint_every_steps",
                ):
                    command.extend(["--" + name.replace("_", "-"), str(config[name])])
                command.append(
                    "--gradient-checkpointing"
                    if config["gradient_checkpointing"]
                    else "--no-gradient-checkpointing"
                )
                if config["disable_cudnn_sdp"]:
                    command.append("--disable-cudnn-sdp")
                for name, value in parameters.items():
                    command.extend(["--" + name.replace("_", "-"), str(value)])
                command.extend(
                    [
                        "--selection-metric",
                        config["selection_metric"],
                        "--min-improvement",
                        str(config["min_improvement"]),
                        "--early-stopping-patience",
                        str(config["early_stopping_patience"]),
                    ]
                )
                if run.exists() and any(run.iterdir()):
                    checkpoint = recovery_checkpoint(run)
                    if not args.resume or checkpoint is None:
                        raise SystemExit(f"No complete recovery checkpoint for {group}")
                    command.extend(["--resume-from", str(checkpoint)])
                env = dict(
                    os.environ,
                    PYTHONUNBUFFERED="1",
                    OMP_NUM_THREADS="4",
                    MKL_NUM_THREADS="4",
                    TOKENIZERS_PARALLELISM="false",
                )
                with (output / (group + ".log")).open("a") as log:
                    child = subprocess.Popen(
                        command,
                        stdin=subprocess.DEVNULL,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        env=env,
                        cwd=ROOT,
                        start_new_session=True,
                    )
                children[group] = child
                active[group] = device
                states[group] = dict(
                    stage="training", pid=child.pid, device=device, command=command
                )
                atomic_json(state_file, states)
            atomic_json(state_file, states)
            if pending or active:
                time.sleep(3)
        print("EXPERIMENT COMPLETED", output)


if __name__ == "__main__":
    main()
