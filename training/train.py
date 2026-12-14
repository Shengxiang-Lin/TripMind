from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tripmind.runtime import ensure_runtime

if __name__ == "__main__":
    ensure_runtime()

import torch
import torch.nn.functional as F
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import get_linear_schedule_with_warmup

from tripmind.config import get_config, resolve_project_path
from training.prepare_data import verify_dataset, validate_resume_manifest
from tripmind.preference_model import (
    PreferenceScoringModel,
    load_tokenizer,
    resolve_device,
)
# Keep the training entrypoint and checkpoint format stable.
from training.dataset import (
    PairCollator,
    PairwiseJsonlDataset,
    data_files,
    iter_sampled,
    source_counts,
)
from training.validation import evaluate
from training.checkpoint import (
    TRAINING_STATE_FILE,
    _move_optimizer_state,
    _restore_rng_state,
    _save_training_state,
    _torch_load,
)



def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train TripMind's GenUP category-preference scorer."
    )
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--model", default=None)
    parser.add_argument("--output", default=None)
    parser.add_argument(
        "--resume-from",
        default=None,
        help="Resume from a saved training checkpoint, e.g. models/runs/experiment/last.",
    )
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=None)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--weight-decay", type=float, default=None)
    parser.add_argument("--warmup-ratio", type=float, default=None)
    parser.add_argument("--max-grad-norm", type=float, default=None)
    parser.add_argument("--max-length", type=int, default=None)
    parser.add_argument("--history-char-limit", type=int, default=None)
    parser.add_argument("--history-dropout", type=float, default=None)
    parser.add_argument("--profile-dropout", type=float, default=None)
    parser.add_argument("--lora-rank", type=int, default=None)
    parser.add_argument("--history-format", choices=["sequence", "summary"], default=None)
    parser.add_argument(
        "--selection-metric", choices=["pairwise_accuracy", "sampled_ndcg"], default=None
    )
    parser.add_argument("--early-stopping-patience", type=int, default=None)
    parser.add_argument("--min-improvement", type=float, default=None)
    parser.add_argument("--gradient-checkpointing", action="store_true")
    parser.add_argument("--no-gradient-checkpointing", action="store_true")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--shuffle-buffer", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--max-train-contexts", type=int, default=None)
    parser.add_argument("--max-validation-contexts", type=int, default=3000)
    parser.add_argument("--max-train-contexts-per-source", type=int, default=None)
    parser.add_argument("--max-validation-contexts-per-source", type=int, default=None)
    parser.add_argument("--checkpoint-every-steps", type=int, default=None)
    parser.add_argument("--disable-cudnn-sdp", action="store_true")
    parser.add_argument("--log-every", type=int, default=20)
    return parser.parse_args()








def main() -> None:
    args = parse_args()
    pref = get_config().get("training", {}).get("preference", {})
    for option, fallback in [
        ("lora_rank", 8),
        ("early_stopping_patience", 0),
        ("min_improvement", 0.002),
        ("checkpoint_every_steps", 250),
    ]:
        if getattr(args, option) is None:
            setattr(args, option, pref.get(option, fallback))
    if args.max_train_contexts_per_source is None and args.max_train_contexts is None:
        args.max_train_contexts_per_source = pref.get("max_train_contexts_per_source", 384)
    if args.max_validation_contexts_per_source is None:
        args.max_validation_contexts_per_source = pref.get(
            "max_validation_contexts_per_source", 128
        )
    args.disable_cudnn_sdp = args.disable_cudnn_sdp or pref.get("disable_cudnn_sdp", True)
    if args.disable_cudnn_sdp:
        torch.backends.cuda.enable_cudnn_sdp(False)
    history_format = args.history_format or "sequence"
    requested_profile_dropout = args.profile_dropout
    args.profile_dropout = (
        args.profile_dropout
        if args.profile_dropout is not None
        else float(pref.get("profile_dropout", 0.25))
    )
    requested_selection_metric = args.selection_metric
    args.selection_metric = args.selection_metric or pref.get(
        "selection_metric", "pairwise_accuracy"
    )
    train_quota = args.max_train_contexts_per_source
    validation_quota = args.max_validation_contexts_per_source
    if args.max_train_contexts is not None and train_quota is not None:
        raise ValueError(
            "--max-train-contexts and --max-train-contexts-per-source are mutually exclusive"
        )
    for quota in (train_quota, validation_quota):
        if quota is not None and quota <= 0:
            raise ValueError("Per-source quotas must be positive")
    for split, quota in (("train", train_quota), ("validation", validation_quota)):
        if quota is None:
            print(
                f"Warning: {split} uses legacy file-order sampling; a global cap can exclude sources.",
                file=sys.stderr,
            )
    cfg = get_config()
    pref = cfg.get("training", {}).get("preference", {})

    seed = int(args.seed if args.seed is not None else pref.get("seed", 42))
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    data_root = resolve_project_path(
        args.data_root or pref.get("output_dir", "data/processed/preference")
    )
    output = resolve_project_path(
        args.output
        or (
            str(resolve_project_path(args.resume_from).parent)
            if args.resume_from
            else str(
                Path(pref.get("checkpoint_dir", "models/runs"))
                / datetime.now().strftime("%Y%m%d-%H%M%S")
            )
        )
    )
    if (
        output == resolve_project_path("models/preference")
        or output in resolve_project_path("models/preference").parents
        or resolve_project_path("models/preference") in output.parents
    ):
        raise ValueError("Training output must not overwrite the deployed model")
    if output.exists() and any(output.iterdir()) and not args.resume_from:
        raise ValueError("Nonempty training output; use --resume-from or a new --output")
    requested_base_model = args.model or pref.get("base_model", "Qwen/Qwen2.5-0.5B-Instruct")
    epochs = int(args.epochs if args.epochs is not None else pref.get("epochs", 3))
    batch_size = int(args.batch_size if args.batch_size is not None else pref.get("batch_size", 16))
    grad_accum = int(
        args.gradient_accumulation_steps
        if args.gradient_accumulation_steps is not None
        else pref.get("gradient_accumulation_steps", 1)
    )
    lr = float(
        args.learning_rate if args.learning_rate is not None else pref.get("learning_rate", 5e-5)
    )
    weight_decay = float(
        args.weight_decay if args.weight_decay is not None else pref.get("weight_decay", 0.01)
    )
    warmup_ratio = float(
        args.warmup_ratio if args.warmup_ratio is not None else pref.get("warmup_ratio", 0.05)
    )
    max_grad_norm = float(
        args.max_grad_norm if args.max_grad_norm is not None else pref.get("max_grad_norm", 1.0)
    )
    requested_max_length = int(
        args.max_length if args.max_length is not None else pref.get("max_length", 512)
    )
    requested_history_char_limit = int(
        args.history_char_limit
        if args.history_char_limit is not None
        else pref.get("history_char_limit", 1000)
    )
    history_dropout = float(
        args.history_dropout
        if args.history_dropout is not None
        else pref.get("history_dropout", 0.10)
    )
    gc_default = bool(pref.get("gradient_checkpointing", True))
    gradient_checkpointing = (
        False
        if args.no_gradient_checkpointing
        else True if args.gradient_checkpointing else gc_default
    )
    if args.early_stopping_patience < 0 or args.min_improvement < 0:
        raise ValueError("Early stopping settings must be nonnegative")
    if epochs < 1 or batch_size < 1 or grad_accum < 1:
        raise ValueError("epochs, batch_size and gradient accumulation must be positive")
    if not 0 <= args.profile_dropout <= 1 or args.lora_rank < 0:
        raise ValueError("profile dropout must be in [0,1] and lora rank nonnegative")
    if not 0 <= history_dropout <= 1:
        raise ValueError("history_dropout must be in [0,1]")

    train_paths = data_files(data_root, "train")
    validation_paths = data_files(data_root, "validation")
    first_epoch_paths = list(train_paths)
    random.Random(seed).shuffle(first_epoch_paths)
    sources = {
        "train_sources": source_counts(first_epoch_paths, args.max_train_contexts, train_quota),
        "validation_sources": source_counts(
            validation_paths, args.max_validation_contexts, validation_quota
        ),
    }
    train_contexts = sum(sources["train_sources"].values())

    verify_dataset(data_root)
    manifest_path = data_root / "manifest.json"
    manifest = (
        json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else {}
    )
    if manifest and manifest.get("evaluation_scope") != "sampled_cross_category_ranking_only":
        raise ValueError("Training expects the GenUP sampled cross-category dataset schema.")
    negatives_per_context = int(manifest.get("negatives_per_positive", 19))
    estimated_pairs = train_contexts * negatives_per_context
    batches_per_epoch = max(1, math.ceil(estimated_pairs / batch_size))
    optimizer_steps_per_epoch = max(1, math.ceil(batches_per_epoch / grad_accum))
    total_steps = optimizer_steps_per_epoch * epochs
    warmup_steps = int(total_steps * warmup_ratio)

    device = resolve_device(args.device)
    resume_dir = resolve_project_path(args.resume_from) if args.resume_from else None
    start_epoch = 0
    global_step = 0
    best_metric = -1.0
    history: list[dict[str, Any]] = []
    resume_micro_steps = 0
    resume_running_loss = 0.0
    resume_running_acc = 0.0
    resume_rng = None

    if resume_dir is not None:
        state_path = resume_dir / TRAINING_STATE_FILE
        if not state_path.is_file():
            raise FileNotFoundError(
                f"Resume state not found: {state_path}. Use a training 'last' checkpoint, not an inference-only checkpoint."
            )
        model, tokenizer, metadata = PreferenceScoringModel.load_checkpoint(
            resume_dir, device=device, for_training=True
        )
        history_format = metadata.get("history_format", "sequence")
        if args.history_format is not None and args.history_format != history_format:
            raise ValueError("history format cannot change when resuming")
        args.lora_rank = int(metadata.get("lora_rank", 0))
        stored_metric = metadata.get("selection_metric", "pairwise_accuracy")
        if requested_selection_metric is not None and requested_selection_metric != stored_metric:
            raise ValueError("selection metric cannot change when resuming")
        args.selection_metric = stored_metric
        base_model = str(metadata["base_model"])
        max_length = int(metadata.get("max_length", requested_max_length))
        history_char_limit = int(metadata.get("history_char_limit", requested_history_char_limit))
        if args.model is not None and args.model != base_model:
            raise ValueError("--model cannot change when resuming training")
        if args.max_length is not None and args.max_length != max_length:
            raise ValueError("--max-length cannot change when resuming training")
        if args.history_char_limit is not None and args.history_char_limit != history_char_limit:
            raise ValueError("--history-char-limit cannot change when resuming training")
        if gradient_checkpointing and hasattr(model.backbone, "gradient_checkpointing_enable"):
            model.backbone.gradient_checkpointing_enable()
            if hasattr(model.backbone, "enable_input_require_grads"):
                model.backbone.enable_input_require_grads()
        if hasattr(model.backbone.config, "use_cache"):
            model.backbone.config.use_cache = False
    else:
        base_model = requested_base_model
        max_length = requested_max_length
        history_char_limit = requested_history_char_limit
        tokenizer = load_tokenizer(base_model)
        model = PreferenceScoringModel.from_base_model(
            base_model,
            device=device,
            gradient_checkpointing=gradient_checkpointing,
            lora_rank=args.lora_rank,
        )

    print(
        "MODEL_PARAMETERS",
        json.dumps(
            {
                "trainable": sum(p.numel() for p in model.parameters() if p.requires_grad),
                "total": sum(p.numel() for p in model.parameters()),
            }
        ),
    )
    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad), lr=lr, weight_decay=weight_decay
    )
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )

    if resume_dir is not None:
        state = _torch_load(resume_dir / TRAINING_STATE_FILE)
        saved_config = state.get("run_config", {})
        if requested_profile_dropout is None:
            args.profile_dropout = float(saved_config.get("profile_dropout", args.profile_dropout))
        if args.history_dropout is None:
            history_dropout = float(saved_config.get("history_dropout", history_dropout))
        saved_hash = saved_config.get("dataset_manifest_sha256")
        validate_resume_manifest(data_root, resume_dir, saved_hash)
        if state.get("micro_steps_completed", 0):
            for key, current in [
                ("batch_size", batch_size),
                ("gradient_accumulation_steps", grad_accum),
                ("max_train_contexts_per_source", train_quota),
            ]:
                if key in saved_config and saved_config[key] != current:
                    raise ValueError(key + " cannot change for intra-epoch resume")
        optimizer.load_state_dict(state["optimizer_state_dict"])
        _move_optimizer_state(optimizer, device)
        scheduler.load_state_dict(state["scheduler_state_dict"])
        start_epoch = int(state.get("epoch_completed", 0))
        global_step = int(state.get("global_step", 0))
        best_metric = float(state.get("best_metric", -1.0))
        history = list(state.get("history", []))
        resume_micro_steps = int(state.get("micro_steps_completed", 0))
        resume_running_loss = float(state.get("running_loss", 0))
        resume_running_acc = float(state.get("running_acc", 0))
        resume_rng = state.get("rng", {})
        _restore_rng_state(resume_rng)
        print(
            f"Resumed from {resume_dir}: completed_epochs={start_epoch}, global_step={global_step}"
        )

    dataset = PairwiseJsonlDataset(
        train_paths,
        history_dropout=history_dropout,
        history_char_limit=history_char_limit,
        seed=seed,
        shuffle_buffer=args.shuffle_buffer,
        max_contexts=args.max_train_contexts,
        max_contexts_per_source=train_quota,
        profile_dropout=args.profile_dropout,
        history_format=history_format,
    )
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        collate_fn=PairCollator(tokenizer, max_length),
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )

    output.mkdir(parents=True, exist_ok=True)
    optimizer.zero_grad(set_to_none=True)

    run_config = {
        "data_root": str(data_root),
        "dataset_manifest_sha256": (
            hashlib.sha256(manifest_path.read_bytes()).hexdigest()
            if manifest_path.exists()
            else None
        ),
        "base_model": base_model,
        "epochs": epochs,
        "batch_size": batch_size,
        "gradient_accumulation_steps": grad_accum,
        "learning_rate": lr,
        "weight_decay": weight_decay,
        "warmup_ratio": warmup_ratio,
        "max_grad_norm": max_grad_norm,
        "max_length": max_length,
        "history_char_limit": history_char_limit,
        "history_dropout": history_dropout,
        "profile_dropout": args.profile_dropout,
        "lora_rank": args.lora_rank,
        "history_format": history_format,
        "selection_metric": args.selection_metric,
        "early_stopping_patience": args.early_stopping_patience,
        "min_improvement": args.min_improvement,
        "checkpoint_every_steps": args.checkpoint_every_steps,
        "disable_cudnn_sdp": args.disable_cudnn_sdp,
        "seed": seed,
        "max_train_contexts_per_source": train_quota,
        "max_validation_contexts_per_source": validation_quota,
        "evaluation_scope": "sampled_cross_category_ranking_only",
    }

    if resume_dir is not None:
        for key, value in run_config.items():
            if key in {"data_root", "dataset_manifest_sha256", "checkpoint_every_steps"}:
                continue
            if key in saved_config and saved_config[key] != value:
                raise ValueError(f"{key} cannot change when resuming; start a new experiment")

    print(
        json.dumps(
            {
                "device": str(device),
                "base_model": base_model,
                "train_contexts": train_contexts,
                **sources,
                "estimated_pairs": estimated_pairs,
                "epochs": epochs,
                "start_epoch": start_epoch,
                "batch_size": batch_size,
                "gradient_accumulation_steps": grad_accum,
                "total_optimizer_steps": total_steps,
                "history_dropout": history_dropout,
                "evaluation_scope": "sampled_cross_category_ranking_only",
            },
            indent=2,
        )
    )

    if start_epoch >= epochs:
        print(
            f"Nothing to do: checkpoint already completed {start_epoch} epochs (target={epochs})."
        )
        return

    stale_epochs = 0
    for epoch in range(start_epoch, epochs):
        dataset.set_epoch(epoch)
        model.train()
        resuming = epoch == start_epoch and resume_micro_steps > 0
        running_loss = resume_running_loss if resuming else 0.0
        running_acc = resume_running_acc if resuming else 0.0
        micro_steps = resume_micro_steps if resuming else 0
        iterator = iter(loader)
        if resuming:
            for _ in range(resume_micro_steps):
                next(iterator)
            _restore_rng_state(resume_rng or {})
            print("RESUMED_BATCH", resume_micro_steps, flush=True)
        progress = tqdm(
            iterator,
            initial=micro_steps,
            total=batches_per_epoch,
            desc=f"epoch {epoch + 1}/{epochs}",
            unit="batch",
            dynamic_ncols=True,
            mininterval=1.0,
        )
        for batch in progress:
            batch = {key: value.to(device, non_blocking=True) for key, value in batch.items()}
            local_batch = batch["input_ids"].size(0) // 2
            scores = model(batch["input_ids"], batch["attention_mask"])
            positive = scores[:local_batch]
            negative = scores[local_batch:]
            loss = F.softplus(negative - positive).mean()
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite training loss; checkpoint not advanced")
            (loss / grad_accum).backward()

            running_loss += float(loss.detach().cpu())
            running_acc += float((positive > negative).float().mean().detach().cpu())
            micro_steps += 1

            if micro_steps % grad_accum == 0:
                clip_grad_norm_(model.parameters(), max_grad_norm)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
                if args.checkpoint_every_steps and global_step % args.checkpoint_every_steps == 0:
                    slot = (global_step // args.checkpoint_every_steps) % 2
                    recovery = output / f"recovery-{slot}"
                    model.save_checkpoint(
                        recovery,
                        tokenizer,
                        base_model=base_model,
                        max_length=max_length,
                        history_char_limit=history_char_limit,
                        extra={
                            "lora_rank": args.lora_rank,
                            "history_format": history_format,
                            "selection_metric": args.selection_metric,
                            "disable_cudnn_sdp": args.disable_cudnn_sdp,
                        },
                    )
                    _save_training_state(
                        recovery,
                        optimizer=optimizer,
                        scheduler=scheduler,
                        epoch_completed=epoch,
                        global_step=global_step,
                        best_metric=best_metric,
                        history=history,
                        run_config=run_config,
                        micro_steps_completed=micro_steps,
                        running_loss=running_loss,
                        running_acc=running_acc,
                    )
                    print("RECOVERY_CHECKPOINT", str(recovery), "batch", micro_steps, flush=True)

            if micro_steps % args.log_every == 0:
                progress.set_postfix(
                    loss=f"{running_loss / micro_steps:.4f}",
                    pair_acc=f"{running_acc / micro_steps:.3f}",
                    step=global_step,
                )

        if micro_steps % grad_accum:
            clip_grad_norm_(model.parameters(), max_grad_norm)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            global_step += 1

        metrics = evaluate(
            model,
            tokenizer,
            validation_paths,
            device=device,
            max_length=max_length,
            history_char_limit=history_char_limit,
            max_contexts=args.max_validation_contexts,
            max_contexts_per_source=validation_quota,
            seed=seed,
            history_format=history_format,
        )
        no_history_metrics = (
            evaluate(
                model,
                tokenizer,
                validation_paths,
                device=device,
                max_length=max_length,
                history_char_limit=history_char_limit,
                max_contexts=args.max_validation_contexts,
                max_contexts_per_source=validation_quota,
                seed=seed,
                no_history=True,
                history_format=history_format,
            )
            if args.profile_dropout
            else None
        )
        epoch_row = {
            "epoch": epoch + 1,
            "train_loss": running_loss / max(1, micro_steps),
            "train_pairwise_accuracy": running_acc / max(1, micro_steps),
            "validation": metrics,
            "validation_no_history": no_history_metrics,
            "global_step": global_step,
        }
        history.append(epoch_row)
        print(json.dumps(epoch_row, indent=2))

        validation_accuracy = metrics["overall"][args.selection_metric]
        improved = validation_accuracy > best_metric + args.min_improvement
        if improved:
            best_metric = validation_accuracy
            stale_epochs = 0
        else:
            stale_epochs += 1

        save_extra = {
            "training_epoch": epoch + 1,
            "lora_rank": args.lora_rank,
            "history_format": history_format,
            "disable_cudnn_sdp": args.disable_cudnn_sdp,
            "selection_metric": args.selection_metric,
            "profile_dropout": args.profile_dropout,
            "history_dropout": history_dropout,
            "validation_metrics": metrics,
            "evaluation_scope": "sampled_cross_category_ranking_only",
            "same_category_ranking_supported": False,
        }
        last_dir = output / "last"
        model.save_checkpoint(
            last_dir,
            tokenizer,
            base_model=base_model,
            max_length=max_length,
            history_char_limit=history_char_limit,
            extra=save_extra,
        )
        _save_training_state(
            last_dir,
            optimizer=optimizer,
            scheduler=scheduler,
            epoch_completed=epoch + 1,
            global_step=global_step,
            best_metric=best_metric,
            history=history,
            run_config=run_config,
        )

        if improved:
            model.save_checkpoint(
                output / "best",
                tokenizer,
                base_model=base_model,
                max_length=max_length,
                history_char_limit=history_char_limit,
                extra=save_extra,
            )

        if args.early_stopping_patience and stale_epochs >= args.early_stopping_patience:
            print("Early stopping: validation did not improve", flush=True)
            break

    summary = {
        "base_model": base_model,
        "sources": sources,
        "run_config": run_config,
        "best_validation_metric": best_metric,
        "selection_metric": args.selection_metric,
        "completed_epochs": len(history),
        "stopped_early": len(history) < epochs,
        "best_validation_pairwise_accuracy": max(
            h["validation"]["overall"]["pairwise_accuracy"] for h in history
        ),
        "history": history,
        "best_checkpoint": str(output / "best"),
        "last_checkpoint": str(output / "last"),
        "resume_checkpoint": str(output / "last"),
        "evaluation_scope": "sampled_cross_category_ranking_only",
        "same_category_ranking_supported": False,
    }
    (output / "train_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print("Training complete:", output / "best")
    print("Resume checkpoint:", output / "last")


if __name__ == "__main__":
    main()
