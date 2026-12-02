"""Compare uninterrupted LoRA training with an intra-epoch resumed checkpoint."""

from pathlib import Path
import argparse, json, os, shutil, subprocess, sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tripmind.runtime import ensure_runtime

if __name__ == "__main__":
    ensure_runtime()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    (ROOT / "run").mkdir(exist_ok=True)
    import torch
    from safetensors.torch import load_file

    os.chdir(ROOT)
    import tempfile

    root = Path(tempfile.mkdtemp(prefix="resume-", dir=ROOT / "run"))
    data = root / "data"
    data.mkdir(parents=True, exist_ok=True)
    for split, count in [("train", 2), ("validation", 1)]:
        rows = (
            (ROOT / f"data/processed/preference/nyc-{split}.jsonl").read_text().splitlines()[:count]
        )
        (data / f"nyc-{split}.jsonl").write_text("\n".join(rows) + "\n")
    (data / "manifest.json").write_text(
        json.dumps(
            dict(
                evaluation_scope="sampled_cross_category_ranking_only",
                negatives_per_positive=19,
                artifacts={
                    p.name: __import__("hashlib").sha256(p.read_bytes()).hexdigest()
                    for p in data.glob("*.jsonl")
                },
            )
        )
    )
    common = [
        "training/train.py",
        "--data-root",
        str(data),
        "--model",
        "models/base/qwen2.5-0.5b-instruct",
        "--max-train-contexts-per-source",
        "2",
        "--max-validation-contexts-per-source",
        "1",
        "--epochs",
        "1",
        "--max-length",
        "256",
        "--history-char-limit",
        "1000",
        "--history-dropout",
        ".1",
        "--profile-dropout",
        ".25",
        "--lora-rank",
        "8",
        "--history-format",
        "sequence",
        "--selection-metric",
        "pairwise_accuracy",
        "--batch-size",
        "2",
        "--gradient-accumulation-steps",
        "1",
        "--learning-rate",
        ".00005",
        "--device",
        args.device,
        "--checkpoint-every-steps",
        "2",
        "--disable-cudnn-sdp",
    ]
    env = os.environ.copy()
    env.update(
        HF_HUB_OFFLINE="1", OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", TOKENIZERS_PARALLELISM="false"
    )
    for mode in ["full", "resumed"]:
        command = [sys.executable, "-u", *common, "--output", str(root / mode)]
        if mode == "resumed":
            command.extend(["--resume-from", str(root / "full/recovery-1")])
        with (root / f"{mode}.log").open("w") as log:
            result = subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT)
        if result.returncode:
            raise RuntimeError(mode + " fixture failed; inspect " + str(root / f"{mode}.log"))
    maxima = {}
    for name in ["score_head.safetensors", "backbone/adapter_model.safetensors"]:
        a = load_file(str(root / "full/last" / name))
        b = load_file(str(root / "resumed/last" / name))
        assert a.keys() == b.keys()
        maxima[name] = max(float((a[k] - b[k]).abs().max()) for k in a)
        for key in a:
            torch.testing.assert_close(a[key], b[key], rtol=1e-5, atol=1e-5)
    (ROOT / "reports/checks").mkdir(parents=True, exist_ok=True)
    (ROOT / "reports/checks/resume.json").write_text(
        json.dumps(dict(passed=True, max_differences=maxima), indent=2)
    )
    for mode in ["full", "resumed"]:
        shutil.copy2(root / f"{mode}.log", ROOT / f"reports/checks/resume-{mode}.log")
    assert root.resolve().is_relative_to((ROOT / "run").resolve()) and root.name.startswith(
        "resume-"
    )
    shutil.rmtree(root)
    print("INTRA_EPOCH_RESUME_CHECK_PASSED", maxima, flush=True)


if __name__ == "__main__":
    main()
