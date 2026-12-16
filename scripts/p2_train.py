#!/usr/bin/env python3
"""P2 training and evaluation for the pinned 34-class ESPDet-Pico model.

The repository previously shipped only host probes plus an upstream
`train.py`; there was no auditable local entry that produced a run directory,
an evidence record and a checkpoint hash. This adapter wraps the *pinned*
upstream training path (Ultralytics trainer + `nn.esp_tasks.custom_parse_model`)
without vendoring upstream source.

Subcommands
-----------
  probe  (P2-01)  Real DataLoader -> real YOLO box/cls/dfl loss -> backward ->
                  optimizer step on the actual labelled dataset. Records loss,
                  peak VRAM, iteration timing and exit code. This is the gate
                  that the synthetic graph smoke cannot satisfy.
  train  (P2-02/03) Scratch training. Never silently loads pretrained weights.
  eval   (P2-04)  FP32 held-out evaluation of one explicit checkpoint.

No dataset download, no pretrained weights, no CI execution.

Usage (inside the P2 container):
  python -m scripts.p2_train probe --model-yaml <model.yaml> --data <dataset.yaml> --run-dir runs/p2-probe-1
  python -m scripts.p2_train train --model-yaml <model.yaml> --data <dataset.yaml> --run-dir runs/p2-scratch-1
  python -m scripts.p2_train eval  --weights <best.pt> --data <dataset.yaml>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import subprocess
import sys
import time
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.data_contract import CLASS_NAMES, NUM_CLASSES, YAML_NAMES

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / "external" / "esp-detection"
LOCK = ROOT / "upstreams.lock.json"


# Optimisers verified to register every ESPDet custom module. `auto` is
# deliberately absent: it built MuSGD groups containing "0 weight" entries, so
# the convolutions never updated and best.pt stayed byte-identical to epoch 1.
ALLOWED_OPTIMIZERS = ("SGD", "Adam", "AdamW", "NAdam", "RAdam", "RMSProp")


class TrainError(ValueError):
    """Refuse to start training outside the approved P2 contract."""


# ---------------------------------------------------------------- provenance


def pinned_upstream_sha() -> str:
    deps = json.loads(LOCK.read_text(encoding="utf-8"))["dependencies"]
    return next(d["commit"] for d in deps if d["id"] == "esp-detection")


def git_head(path: Path) -> str | None:
    try:
        out = subprocess.run(
            ["git", "-C", str(path), "rev-parse", "HEAD"],
            capture_output=True, text=True, timeout=10, check=True,
        ).stdout.strip().lower()
    except (OSError, subprocess.SubprocessError):
        return None
    return out if len(out) == 40 else None


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def check_upstream() -> str:
    if not UPSTREAM.is_dir():
        raise TrainError(
            "Pinned upstream missing: run `bash scripts/p2_docker_host.sh source` first"
        )
    head = git_head(UPSTREAM)
    expected = pinned_upstream_sha()
    if head != expected:
        raise TrainError(f"ESP-Detection HEAD {head} != pinned {expected}")
    return head


def check_dataset(data: Path, num_classes: int = NUM_CLASSES) -> dict:
    if num_classes != NUM_CLASSES:
        raise TrainError("Only HaGRIDv2 34 classes are supported")
    if not data.is_file() or data.is_symlink():
        raise TrainError("dataset.yaml missing or symlinked")
    text = data.read_text(encoding="utf-8")
    if re.findall(r"^nc:[ \t]*(\d+)[ \t]*(?:#[^\n]*)?$", text, re.M) != [str(num_classes)]:
        raise TrainError(f"dataset.yaml must declare nc: {num_classes}")
    base = data.parent
    # Resolve the declared data root so a relative path still validates.
    root_line = next(
        (ln for ln in text.splitlines() if ln.strip().startswith("path:")), None
    )
    if root_line is None:
        raise TrainError("dataset.yaml missing a `path:` root")
    declared = root_line.split(":", 1)[1].strip()
    # Ultralytics writes either a bare path, a quoted path, or a JSON string.
    if declared.startswith('"'):
        try:
            declared = json.loads(declared)
        except json.JSONDecodeError as exc:
            raise TrainError("Invalid quoted dataset root") from exc
    elif declared.startswith("'"):
        declared = declared.strip("'")
    elif declared.startswith("={"):
        raise TrainError("Unsupported multi-key dataset root mapping")
    if not declared:
        raise TrainError("dataset.yaml has an empty `path:` root")
    declared = os.path.expandvars(os.path.expanduser(declared))
    root = Path(declared)
    if not root.is_absolute():
        root = (base / root).resolve()
    counts = {}
    for split in ("train", "val", "test"):
        folder = root / "images" / split
        if not folder.is_dir():
            raise TrainError(f"dataset split images/{split} missing")
        n = sum(1 for _ in folder.rglob("*.jpg"))
        if n == 0:
            raise TrainError(f"dataset split images/{split} is empty")
        counts[split] = n

    # Bind the manifest to the YAML that will actually be consumed. Without
    # this, editing classes, split paths or the data root leaves every image
    # and label hash intact, so a checksum-verified dataset can silently point
    # at a different class ordering or a different split.
    manifest_path = root / "manifest.aggregate.json"
    if not manifest_path.is_file():
        raise TrainError(
            "dataset is missing manifest.aggregate.json; refusing to train on an "
            "unverified directory"
        )
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise TrainError("dataset manifest is unreadable") from exc

    yaml_sha = hashlib.sha256(text.encode("utf-8")).hexdigest()
    recorded_yaml_sha = manifest.get("dataset_yaml_sha256")
    if recorded_yaml_sha is None:
        raise TrainError(
            "manifest does not record a dataset.yaml hash; rebuild the dataset "
            "with the current builder"
        )
    if recorded_yaml_sha != yaml_sha:
        raise TrainError(
            "dataset.yaml changed after the dataset was built; the manifest no "
            "longer describes this configuration"
        )
    if manifest.get("model_classes") != num_classes:
        raise TrainError(f"manifest does not describe a {num_classes}-class dataset")
    if manifest.get("class_names_ordered") != list(CLASS_NAMES) or not text.endswith(YAML_NAMES):
        raise TrainError("dataset.yaml and manifest must use the official HaGRIDv2 class order")
    recorded_split = manifest.get("by_split") or {}
    for split, n in counts.items():
        if recorded_split.get(split) != n:
            raise TrainError(
                f"manifest records {recorded_split.get(split)} {split} images but "
                f"{n} are present"
            )

    return {
        "dataset_yaml_sha256": yaml_sha,
        "dataset_manifest_sha256": hashlib.sha256(
            manifest_path.read_bytes()
        ).hexdigest(),
        "dataset_root": str(root),
        "images_per_split": counts,
        "dataset_p1_status": manifest.get("status"),
        "dataset_human_qa_status": manifest.get(
            "human_visual_decode_and_legal_qa_status"
        ),
        "dataset_p1_pass": manifest.get("P1_pass"),
    }


def require_training_clearance(dataset: dict, *, experimental: bool) -> None:
    """Separate an experimental probe from the formal training gate.

    Two independent conditions guard a formal run, because conflating them lets an
    unreviewed dataset become a deliverable model:

    * ``human_visual_decode_and_legal_qa_status`` — a human inspected sampled
      images and boxes (recorded by ``p1_dataset_qa``);
    * ``P1_pass`` — the dataset as a whole was accepted, which additionally
      requires a settled legal position.

    ``probe`` runs with ``experimental=True`` so the pipeline can be exercised on
    a candidate; it never produces a deliverable claim.
    """
    if experimental:
        return
    qa = dataset.get("dataset_human_qa_status")
    if qa not in ("PASS", "APPROVED"):
        raise TrainError(
            "formal training requires completed human visual decode QA; the "
            f"dataset reports {qa!r}. Run `python -m scripts.p1_dataset_qa` to "
            "review and sign off the dataset, or use `probe` for a pipeline test."
        )
    if dataset.get("dataset_p1_pass") is not True:
        raise TrainError(
            "formal training requires overall P1 acceptance; this manifest reports "
            f"P1_pass={dataset.get('dataset_p1_pass')!r}. Human visual QA being "
            "complete is necessary but not sufficient — the dataset must also be "
            "formally accepted (including the legal position)."
        )


def environment_snapshot() -> dict:
    import importlib.metadata as md

    def version(name: str) -> str | None:
        try:
            return md.version(name)
        except md.PackageNotFoundError:
            return None

    import torch

    snap = {
        "python": platform.python_version(),
        "torch": version("torch"),
        "torchvision": version("torchvision"),
        "ultralytics": version("ultralytics"),
        "numpy": version("numpy"),
        "opencv-python": version("opencv-python"),
        "torch_cuda_build": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version(),
        "cuda_available": bool(torch.cuda.is_available()),
    }
    if snap["cuda_available"]:
        snap["gpu"] = torch.cuda.get_device_name(0)
        snap["gpu_capability"] = list(torch.cuda.get_device_capability(0))
        snap["gpu_total_gib"] = round(
            torch.cuda.get_device_properties(0).total_memory / (1024 ** 3), 2
        )
        snap["torch_arch_list"] = torch.cuda.get_arch_list()
    snap["deterministic_algorithms_requested"] = True
    return snap


# ------------------------------------------------------------------- model


def load_model(yaml_path: Path | None = None, weights: Path | None = None):
    """Build a scratch net or load an explicit checkpoint.

    Requires the ESPDet custom head to be registered before any YOLO build or
    checkpoint load; otherwise the pinned architecture cannot be resolved.
    """
    if str(UPSTREAM) not in sys.path:
        sys.path.insert(0, str(UPSTREAM))
    import ultralytics.nn.tasks as tasks
    from ultralytics import YOLO
    from nn.esp_tasks import custom_parse_model

    tasks.parse_model = custom_parse_model
    if weights is not None:
        if not weights.is_file():
            raise TrainError("Checkpoint to evaluate does not exist")
        return YOLO(str(weights))
    if yaml_path is None or not yaml_path.is_file():
        raise TrainError("Scratch model YAML missing")
    return YOLO(str(yaml_path))


def check_model_classes(net, num_classes: int, *, checkpoint: bool = False) -> int:
    model = getattr(net, "model", None)
    yaml = getattr(model, "yaml", {}) or {}
    nc = int(yaml.get("nc", -1))
    if num_classes != NUM_CLASSES or nc != NUM_CLASSES:
        raise TrainError(f"Model has nc={nc}, expected {NUM_CLASSES}")
    if checkpoint:
        expected = dict(enumerate(CLASS_NAMES))
        if net.names != expected:
            raise TrainError("Checkpoint does not use the official HaGRIDv2 class order")
    return nc


# ------------------------------------------------------------------ runners


def _common_kwargs(args) -> dict:
    from scripts.p2_loaders import make_trainer

    return dict(
        trainer=make_trainer(args),
        cache=False,
        data=str(args.data),
        imgsz=args.imgsz,
        batch=args.batch,
        workers=args.workers,
        device=args.device,
        seed=args.seed,
        deterministic=True,
        amp=args.amp,
        project=str(args.run_dir.parent),
        name=args.run_dir.name,
        exist_ok=True,
        plots=False,
        val=True,
        verbose=True,
        # Augmentation is fixed explicitly so the run is reproducible.
        mosaic=args.mosaic,
        mixup=0.0,
        copy_paste=0.0,
        degrees=0.0,
        translate=0.1,
        scale=0.5,
        fliplr=0.5,
        flipud=0.0,
        close_mosaic=args.close_mosaic,
        # `optimizer=auto` builds MuSGD parameter groups that miss the ESPDet
        # custom modules (observed on the RTX 4080 host: "0 weight" groups), so
        # every convolution weight stayed frozen while the loss curve still
        # looked plausible and best.pt was byte-identical to initialisation.
        # Pin an explicit optimizer so all parameters get registered.
        optimizer=args.optimizer,
        lr0=args.lr0,
        lrf=args.lrf,
        momentum=0.9,
        weight_decay=0.0005,
        cos_lr=False,
    )


def _prepare_run_dir(run_dir: Path) -> None:
    """Create the run directory and refuse to continue if it already exists.

    Ultralytics treats `exist_ok=False` by *incrementing* the name (run2, run3,
    ...) rather than failing. Creating the directory here and passing that exact
    name means the trainer must reuse it, so a previous run can never be
    silently forked into a sibling directory that the evidence JSON would not
    describe. Observed on the owner host: `runs/p2-scratch-6000` requested while
    the weights landed in `runs/p2-scratch-60002`.
    """
    if run_dir.exists():
        raise TrainError(
            f"run directory already exists: {run_dir}; choose a new run id "
            "instead of reusing a previous run"
        )
    run_dir.mkdir(parents=True)


def _verify_save_dir(reported: str | None, expected: Path) -> None:
    """Fail if Ultralytics wrote somewhere other than the requested run dir."""
    if reported is None:
        raise TrainError("trainer did not report a save directory")
    got = Path(reported).resolve()
    want = expected.resolve()
    if got != want:
        raise TrainError(
            "trainer wrote to a different directory than requested "
            f"({got} != {want}); checkpoints and evidence would disagree"
        )


def _finalise(run_dir: Path, record: dict) -> dict:
    """Add checkpoint identities, write evidence JSON next to the run."""
    weights = run_dir / "weights"
    artifacts = {}
    if weights.is_dir():
        for name in ("best.pt", "last.pt"):
            file = weights / name
            if file.is_file():
                artifacts[name] = {
                    "path": str(file),
                    "bytes": file.stat().st_size,
                    "sha256": sha256_file(file),
                    "mtime_utc": time.strftime(
                        "%Y-%m-%dT%H:%M:%SZ", time.gmtime(file.stat().st_mtime)
                    ),
                }
    record["checkpoints"] = artifacts
    evidence = run_dir / "p2_evidence.json"
    evidence.write_text(
        json.dumps(record, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    record["evidence_json"] = str(evidence)
    return record


def run_probe(args) -> dict:
    """One short, explicitly bounded real-loss run (P2-01 gate).

    A probe is explicitly experimental: it exists to prove the pipeline moves
    real gradients on real labels. It may run against a candidate dataset whose
    human QA is still pending, which is why the clearance check below is passed
    ``experimental=True``. A formal `train` run may not.
    """
    upstream_sha = check_upstream()
    dataset = check_dataset(args.data, args.num_classes)
    require_training_clearance(dataset, experimental=True)
    scratch_yaml = args.model_yaml
    model = load_model(yaml_path=scratch_yaml)
    nc = check_model_classes(model, args.num_classes)

    _prepare_run_dir(args.run_dir)
    record = {
        "schema_version": 1,
        "kind": "p2_01_real_batch_probe",
        "status": "STARTED",
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "command": sys.argv,
        "upstream_esp_detection_sha": upstream_sha,
        "model": "ESPDet-Pico",
        "num_classes": nc,
        "input_hw": [args.imgsz, args.imgsz],
        "pretrained_weights_loaded": False,
        "environment": environment_snapshot(),
        **dataset,
    }
    started = time.time()
    try:
        result = model.train(epochs=args.epochs, **_common_kwargs(args))
    except Exception as exc:  # noqa: BLE001 - evidence must capture the failure
        record["status"] = "FAILED"
        record["error_type"] = type(exc).__name__
        record["error"] = str(exc)[:2000]
        record["duration_s"] = round(time.time() - started, 2)
        _finalise(args.run_dir, record)
        raise
    record["status"] = "COMPLETED"
    record["duration_s"] = round(time.time() - started, 2)
    record["epochs_requested"] = args.epochs
    actual_save_dir = str(getattr(result, "save_dir", args.run_dir))
    _verify_save_dir(actual_save_dir, args.run_dir)
    record["save_dir"] = actual_save_dir
    try:
        import torch

        if torch.cuda.is_available():
            record["peak_vram_mib"] = round(
                torch.cuda.max_memory_allocated(0) / (1024 ** 2), 2
            )
    except Exception:  # noqa: BLE001
        pass
    metrics = getattr(result, "results_dict", None)
    if isinstance(metrics, dict):
        record["validation_metrics"] = {
            str(k): (float(v) if isinstance(v, (int, float)) else v)
            for k, v in metrics.items()
        }
    return _finalise(args.run_dir, record)


def run_train(args) -> dict:
    if args.pretrained is not None:
        raise TrainError(
            "Scratch-only entry: pass no --pretrained. The P2 contract forbids an "
            "implicit or explicit pretrained start; use a documented fine-tune entry."
        )
    upstream_sha = check_upstream()
    dataset = check_dataset(args.data, args.num_classes)
    # 正式训练沿用人工 QA 和研究用途签核。
    require_training_clearance(dataset, experimental=False)
    model = load_model(yaml_path=args.model_yaml)
    nc = check_model_classes(model, args.num_classes)

    _prepare_run_dir(args.run_dir)
    record = {
        "schema_version": 1,
        "kind": "p2_scratch_training",
        "status": "STARTED",
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "command": sys.argv,
        "upstream_esp_detection_sha": upstream_sha,
        "model": "ESPDet-Pico",
        "num_classes": nc,
        "input_hw": [args.imgsz, args.imgsz],
        "pretrained_weights_loaded": False,
        "hyperparameters": {
            "epochs": args.epochs,
            "batch": args.batch,
            "workers": args.workers,
            "val_workers": args.val_workers,
            "prefetch_factor": args.prefetch_factor,
            "val_prefetch_factor": args.val_prefetch_factor,
            "optimizer": args.optimizer,
            "lr0": args.lr0,
            "lrf": args.lrf,
            "amp": args.amp,
            "seed": args.seed,
            "mosaic": args.mosaic,
            "close_mosaic": args.close_mosaic,
            "deterministic": True,
        },
        "environment": environment_snapshot(),
        **dataset,
    }
    started = time.time()
    try:
        result = model.train(epochs=args.epochs, **_common_kwargs(args))
    except Exception as exc:  # noqa: BLE001
        record["status"] = "FAILED"
        record["error_type"] = type(exc).__name__
        record["error"] = str(exc)[:2000]
        record["duration_s"] = round(time.time() - started, 2)
        _finalise(args.run_dir, record)
        raise
    record["status"] = "COMPLETED"
    record["duration_s"] = round(time.time() - started, 2)
    record["epochs_completed"] = args.epochs
    actual_save_dir = str(getattr(result, "save_dir", args.run_dir))
    _verify_save_dir(actual_save_dir, args.run_dir)
    record["save_dir"] = actual_save_dir
    try:
        import torch

        if torch.cuda.is_available():
            record["peak_vram_mib"] = round(
                torch.cuda.max_memory_allocated(0) / (1024 ** 2), 2
            )
    except Exception:  # noqa: BLE001
        pass
    metrics = getattr(result, "results_dict", None)
    if isinstance(metrics, dict):
        record["validation_metrics"] = {
            str(k): (float(v) if isinstance(v, (int, float)) else v)
            for k, v in metrics.items()
        }
    return _finalise(args.run_dir, record)


def run_eval(args) -> dict:
    upstream_sha = check_upstream()
    dataset = check_dataset(args.data, args.num_classes)
    model = load_model(weights=args.weights)
    nc = check_model_classes(model, args.num_classes, checkpoint=True)
    record = {
        "schema_version": 1,
        "kind": "p2_fp32_holdout_eval",
        "num_classes": nc,
        "status": "STARTED",
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "weights": str(args.weights),
        "weights_sha256": sha256_file(args.weights),
        "upstream_esp_detection_sha": upstream_sha,
        "split": args.split,
        "environment": environment_snapshot(),
        **dataset,
    }
    from scripts.p2_loaders import make_validator

    started = time.time()
    metrics = model.val(
        validator=make_validator(args, standalone=True),
        data=str(args.data),
        imgsz=args.imgsz,
        batch=args.batch,
        workers=args.workers,
        cache=False,
        device=args.device,
        split=args.split,
        plots=False,
        verbose=True,
    )
    record["status"] = "COMPLETED"
    record["duration_s"] = round(time.time() - started, 2)
    results = getattr(metrics, "results_dict", None)
    if isinstance(results, dict):
        record["metrics"] = {
            str(k): (float(v) if isinstance(v, (int, float)) else v)
            for k, v in results.items()
        }
    box = getattr(metrics, "box", None)
    maps = getattr(box, "maps", None)
    if maps is not None:
        try:
            record["per_class_ap50_95"] = [float(x) for x in list(maps)]
        except (TypeError, ValueError):
            pass
    out = args.run_dir or (args.weights.parent.parent / "eval")
    out.mkdir(parents=True, exist_ok=True)
    (out / "p2_eval.json").write_text(
        json.dumps(record, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    record["evidence_json"] = str(out / "p2_eval.json")
    return record


# --------------------------------------------------------------------- CLI


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    def shared(p):
        p.add_argument("--data", type=Path, required=True, help="P1-approved dataset.yaml")
        p.add_argument("--num-classes", type=int, choices=(NUM_CLASSES,), default=NUM_CLASSES)
        p.add_argument("--imgsz", type=int, default=224)
        p.add_argument("--batch", type=int, default=8)
        p.add_argument("--workers", type=int, default=4, help="训练/独立 eval 加载进程数")
        p.add_argument("--val-workers", type=int, default=2, help="训练期间验证加载进程数")
        p.add_argument("--prefetch-factor", type=int, default=2, help="训练/独立 eval 每进程预取批数")
        p.add_argument("--val-prefetch-factor", type=int, default=1, help="验证每进程预取批数；0 worker 时忽略")
        p.add_argument("--device", default="0")
        p.add_argument("--seed", type=int, default=20261022)
        p.add_argument("--amp", action="store_true", help="Off by default: FP32 baseline")
        p.add_argument("--mosaic", type=float, default=1.0)
        p.add_argument("--close-mosaic", type=int, default=0)
        p.add_argument("--optimizer", default="SGD",
                       choices=ALLOWED_OPTIMIZERS,
                       help="Explicit optimiser; 'auto' freezes ESPDet custom weights")
        p.add_argument("--lr0", type=float, default=0.01)
        p.add_argument("--lrf", type=float, default=0.01)

    p_probe = sub.add_parser("probe", help="bounded real-loss probe (P2-01)")
    shared(p_probe)
    p_probe.add_argument("--model-yaml", type=Path, required=True)
    p_probe.add_argument("--run-dir", type=Path, required=True)
    p_probe.add_argument("--epochs", type=int, default=1,
                         help="bounded experimental Demo epochs; does not clear formal P1 gate")

    p_train = sub.add_parser("train", help="scratch training run (P2-02/03)")
    shared(p_train)
    p_train.add_argument("--model-yaml", type=Path, required=True)
    p_train.add_argument("--run-dir", type=Path, required=True)
    p_train.add_argument("--epochs", type=int, default=200)
    p_train.add_argument("--pretrained", type=Path, default=None,
                         help="Forbidden: scratch-only entry point")

    p_eval = sub.add_parser("eval", help="FP32 held-out evaluation (P2-04)")
    shared(p_eval)
    p_eval.add_argument("--weights", type=Path, required=True)
    p_eval.add_argument("--split", default="test", choices=("val", "test"))
    p_eval.add_argument("--run-dir", type=Path, default=None)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.workers < 0 or args.val_workers < 0:
        raise SystemExit("workers 和 val-workers 不能为负数")
    if args.prefetch_factor < 1 or args.val_prefetch_factor < 1:
        raise SystemExit("prefetch-factor 必须至少为 1")
    if os.environ.get("CI") == "true" or os.environ.get("GITHUB_ACTIONS") == "true":
        raise SystemExit("BLOCKED: real training is forbidden in CI")
    try:
        if args.command == "probe":
            result = run_probe(args)
        elif args.command == "train":
            result = run_train(args)
        else:
            result = run_eval(args)
    except TrainError as exc:
        raise SystemExit(f"BLOCKED: {exc}")
    print(json.dumps(result, indent=2, sort_keys=True, ensure_ascii=False))


if __name__ == "__main__":
    main()
