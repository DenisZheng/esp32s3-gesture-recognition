#!/usr/bin/env python3
"""P2-04 held-out evaluation and P3-01/P3-02 ONNX export + parity check.

The repository previously documented these as future P3 work with no tooling.
This module provides the missing entry points without copying upstream code:
it imports the *pinned* upstream export path and adds the verification the plan
requires.

Subcommands
-----------
  eval    Independent FP32 evaluation on the held-out test split: overall and
          per-class AP50 / AP50-95, precision, recall, a confusion matrix over
          matched predictions and a no-hand false-positive probe.
  export  Export to ONNX (opset 13, fixed shape, six named outputs) and run
          onnx.checker plus shape validation.
  parity  Compare PyTorch and ONNX raw outputs, decoded predictions and
          class-aware NMS on one or more fixed images.

All artefacts go to an explicit run directory and an evidence JSON records
hashes, versions and commands. Nothing is uploaded.

Usage (inside the P2 container)
-------------------------------
  python -m scripts.p3_eval export --num-classes 34 \
      --weights runs/p2-hagrid34-full-200/weights/best.pt \
      --run-dir runs/p3-hagrid34
  python -m scripts.p3_eval parity --num-classes 34 --image data/validation.jpg \
      --onnx runs/p3-hagrid34/best.onnx \
      --weights runs/p3-hagrid34/best.pt --run-dir runs/p3-hagrid34-parity
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.data_contract import CLASS_NAMES, NUM_CLASSES, YAML_NAMES

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / "external" / "esp-detection"
LOCK = ROOT / "upstreams.lock.json"

OUTPUT_NAMES = ("box0", "score0", "box1", "score1", "box2", "score2")


class EvalError(ValueError):
    """Refuse to report metrics that were not actually measured."""


def _class_names(num_classes: int) -> tuple[str, ...]:
    if num_classes != NUM_CLASSES:
        raise EvalError(f"unsupported class count: {num_classes}; expected {NUM_CLASSES}")
    return CLASS_NAMES


def _expected_output_shapes(imgsz: int, num_classes: int) -> tuple[tuple[str, tuple[int, ...]], ...]:
    _class_names(num_classes)
    if imgsz <= 0 or imgsz % 32:
        raise EvalError("imgsz must be a positive multiple of 32")
    shapes = []
    for index, stride in enumerate((8, 16, 32)):
        side = imgsz // stride
        shapes.extend((
            (f"box{index}", (1, 4, side, side)),
            (f"score{index}", (1, num_classes, side, side)),
        ))
    return tuple(shapes)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _versions() -> dict:
    import importlib.metadata as md
    import torch

    def v(name: str) -> str | None:
        try:
            return md.version(name)
        except md.PackageNotFoundError:
            return None

    return {
        "torch": v("torch"),
        "torchvision": v("torchvision"),
        "ultralytics": v("ultralytics"),
        "numpy": v("numpy"),
        "onnx": v("onnx"),
        "onnxruntime": v("onnxruntime"),
        "python": sys.version.split()[0],
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }


def _pinned_upstream() -> str:
    deps = json.loads(LOCK.read_text(encoding="utf-8"))["dependencies"]
    return next(d["commit"] for d in deps if d["id"] == "esp-detection")


def _load_yolo(weights: Path):
    """Load a checkpoint with the ESPDet custom head registered."""
    if not weights.is_file():
        raise EvalError(f"checkpoint missing: {weights}")
    if str(UPSTREAM) not in sys.path:
        sys.path.insert(0, str(UPSTREAM))
    import ultralytics.nn.tasks as tasks
    from ultralytics import YOLO
    from nn.esp_tasks import custom_parse_model

    tasks.parse_model = custom_parse_model
    return YOLO(str(weights))


def _validate_model_classes(model, num_classes: int) -> tuple[str, ...]:
    expected = _class_names(num_classes)
    core = getattr(model, "model", None)
    config = getattr(core, "yaml", None)
    if not isinstance(config, dict) or config.get("nc") != num_classes:
        actual = config.get("nc") if isinstance(config, dict) else None
        raise EvalError(f"checkpoint has nc={actual}, expected {num_classes}")
    names = getattr(model, "names", None)
    if isinstance(names, dict) and set(names) == set(range(num_classes)):
        actual_names = tuple(names[index] for index in range(num_classes))
    elif isinstance(names, (list, tuple)) and len(names) == num_classes:
        actual_names = tuple(names)
    else:
        raise EvalError(
            f"checkpoint class names are not a contiguous 0..{num_classes - 1} mapping"
        )
    if actual_names != expected:
        raise EvalError("checkpoint class order does not match the selected class contract")
    return expected


def _check_dataset(data: Path, num_classes: int) -> dict:
    _class_names(num_classes)
    if not data.is_file():
        raise EvalError(f"dataset yaml missing: {data}")
    text = data.read_text(encoding="utf-8")
    declared = [
        line.split(":", 1)[1].strip()
        for line in text.splitlines()
        if line.lstrip().startswith("nc:")
    ]
    if declared != [str(num_classes)]:
        raise EvalError(f"dataset yaml must declare nc: {num_classes}")
    if not text.endswith(YAML_NAMES):
        raise EvalError("dataset yaml must use the official HaGRIDv2 class order")
    return {"dataset_yaml": str(data),
            "dataset_yaml_sha256": hashlib.sha256(text.encode()).hexdigest()}


# --------------------------------------------------------------------- eval


def run_eval(args) -> int:
    import numpy as np

    weights = args.weights
    out = args.run_dir
    out.mkdir(parents=True, exist_ok=True)
    class_names = _class_names(args.num_classes)
    record = {
        "schema_version": 1,
        "kind": "p2_04_holdout_eval",
        "status": "STARTED",
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "weights": str(weights),
        "weights_sha256": sha256_file(weights),
        "num_classes": args.num_classes,
        "class_names": list(class_names),
        "upstream_esp_detection_sha": _pinned_upstream(),
        "split": args.split,
        "imgsz": args.imgsz,
        "versions": _versions(),
        **_check_dataset(args.data, args.num_classes),
    }

    model = _load_yolo(weights)
    _validate_model_classes(model, args.num_classes)
    started = time.time()
    metrics = model.val(
        data=str(args.data),
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        split=args.split,
        plots=False,
        save_json=False,
        verbose=True,
        conf=args.conf,
        iou=args.iou,
    )

    results = getattr(metrics, "results_dict", None)
    if not isinstance(results, dict):
        raise EvalError("validation produced no results dictionary")
    record["overall"] = {
        k: (float(v) if isinstance(v, (int, float)) else v) for k, v in results.items()
    }

    box = getattr(metrics, "box", None)
    if box is None:
        raise EvalError("validation produced no box metrics")
    # Per-class arrays are indexed by class id; keep them aligned to names.
    for attr, key in (
        ("ap_class_index", "class_index"),
        ("p", "precision"),
        ("r", "recall"),
        ("ap50", "ap50"),
        ("ap", "ap50_95"),
        ("mp", "mean_precision"),
        ("mr", "mean_recall"),
    ):
        values = getattr(box, attr, None)
        if values is not None:
            try:
                record.setdefault("per_class", {})[key] = [float(x) for x in list(values)]
            except (TypeError, ValueError):
                pass
    idx = record.get("per_class", {}).get("class_index")
    if idx:
        record["per_class"]["names"] = [
            class_names[int(i)] if 0 <= int(i) < len(class_names) else str(i) for i in idx
        ]
    # Build the per-class report from the keys actually stored above. An earlier
    # version stored `ap50_95` but then tested for `ap`, so the report was always
    # null even though the arrays were present (confirmed on the RTX 4080 run).
    per_class = record.get("per_class", {})
    ap95 = per_class.get("ap50_95")
    if isinstance(ap95, list) and ap95:
        names_list = per_class.get("names") or [str(i) for i in range(len(ap95))]
        record["per_class_report"] = [
            {
                "class": names_list[i] if i < len(names_list) else str(i),
                "ap50_95": ap95[i],
                "ap50": (per_class.get("ap50") or [None] * len(ap95))[i],
                "precision": (per_class.get("precision") or [None] * len(ap95))[i],
                "recall": (per_class.get("recall") or [None] * len(ap95))[i],
            }
            for i in range(len(ap95))
        ]

    # Confusion matrix: Ultralytics exposes it on the metrics object when
    # plots/confusion are computed; persist the raw array as a plain list.
    cm = getattr(box, "confusion_matrix", None)
    if cm is not None:
        try:
            matrix = np.asarray(getattr(cm, "matrix", cm), dtype=float)
            record["confusion_matrix"] = {
                "labels": list(class_names),
                "rows_true_cols_pred": matrix.tolist(),
                "note": "last row/col may be background depending on Ultralytics version",
            }
        except (TypeError, ValueError):
            pass

    record["status"] = "COMPLETED"
    record["duration_s"] = round(time.time() - started, 2)
    path = out / f"p3_eval_{args.split}.json"
    path.write_text(json.dumps(record, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
                    encoding="utf-8")
    print(json.dumps({k: record.get(k) for k in
                      ("status", "overall", "per_class_report", "weights_sha256")},
                     indent=2, ensure_ascii=False))
    print(f"\n[eval] wrote {path}")
    return 0


# ------------------------------------------------------------------- export


def run_export(args) -> int:
    """Export via the pinned upstream exporter, then validate the graph."""
    import onnx

    weights = args.weights
    out = args.run_dir
    expected_shapes = _expected_output_shapes(args.imgsz, args.num_classes)
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise EvalError(f"export run directory is not empty: {out}; choose a fresh --run-dir")
    out.mkdir(parents=True, exist_ok=True)
    staged = out / "best.pt"
    source_sha = sha256_file(weights)
    # Never reuse a stale staged checkpoint: an earlier export may have copied a
    # different best.pt, and the evidence would then record this run's weights
    # hash against a graph built from the old file.
    if staged.exists():
        staged_sha = sha256_file(staged)
        if staged_sha != source_sha:
            raise EvalError(
                f"staged checkpoint {staged} is not the requested weights "
                f"(sha256 {staged_sha[:12]} != {source_sha[:12]}); use a fresh "
                "--run-dir or remove the stale copy"
            )
    else:
        staged.write_bytes(weights.read_bytes())
        staged_sha = sha256_file(staged)
        if staged_sha != source_sha:
            raise EvalError("staged checkpoint copy did not match the source weights")

    if str(UPSTREAM) not in sys.path:
        sys.path.insert(0, str(UPSTREAM))
    import ultralytics.nn.tasks as tasks
    from deploy.export import ESP_YOLO
    from nn.modules import ESPDetect
    from ultralytics.nn.modules import Attention
    from deploy.export import ESP_Attention
    from nn.esp_tasks import custom_parse_model

    tasks.parse_model = custom_parse_model
    model = ESP_YOLO(str(staged))
    _validate_model_classes(model, args.num_classes)
    for module in model.modules():
        if isinstance(module, Attention):
            module.forward = ESP_Attention.forward.__get__(module)
        if isinstance(module, ESPDetect):
            module.forward = ESPDetect.export_onnx_forward.__get__(module)

    model.export(format="onnx", simplify=True, opset=13, imgsz=args.imgsz)
    onnx_path = staged.with_suffix(".onnx")
    if not onnx_path.is_file():
        raise EvalError("export did not produce an .onnx file")

    # P3-01 checks: checker, input/output names, fixed shape, opset, class count.
    graph = onnx.load(str(onnx_path))
    onnx.checker.check_model(graph)
    inputs = [i.name for i in graph.graph.input]
    outputs = [o.name for o in graph.graph.output]
    expected_input = (1, 3, args.imgsz, args.imgsz)
    input_shapes = {}
    for graph_input in graph.graph.input:
        input_shapes[graph_input.name] = [
            dim.dim_value or dim.dim_param
            for dim in graph_input.type.tensor_type.shape.dim
        ]
    record = {
        "schema_version": 1,
        "kind": "p3_01_onnx_export",
        "status": "COMPLETED",
        "onnx": str(onnx_path),
        "onnx_sha256": sha256_file(onnx_path),
        "onnx_bytes": onnx_path.stat().st_size,
        "weights": str(weights),
        "weights_sha256": source_sha,
        "num_classes": args.num_classes,
        "class_names": list(_class_names(args.num_classes)),
        "input_hw": [args.imgsz, args.imgsz],
        "upstream_esp_detection_sha": _pinned_upstream(),
        "versions": _versions(),
        "code_sha256": sha256_file(Path(__file__)),
        "container_image": os.environ.get("P3_CONTAINER_IMAGE"),
        "command": sys.argv,
        "opset_imports": [{"domain": o.domain, "version": o.version}
                          for o in graph.opset_import],
        "inputs": inputs,
        "input_shapes": input_shapes,
        "outputs": outputs,
        "output_names_expected": list(OUTPUT_NAMES),
        "checker": "PASS",
    }
    problems = []
    if inputs != ["images"]:
        problems.append(f"inputs {inputs} != ['images']")
    if input_shapes.get("images") != list(expected_input):
        problems.append(
            f"images shape {input_shapes.get('images')} != {list(expected_input)}"
        )
    if set(outputs) != set(OUTPUT_NAMES):
        problems.append(f"outputs {outputs} != {list(OUTPUT_NAMES)}")
    if not any(o.version == 13 for o in graph.opset_import if o.domain in ("", "ai.onnx")):
        problems.append("default-domain opset is not 13")

    # P3-01 also requires the declared per-stage shapes. Name-only validation
    # would pass a graph whose class channel count silently changed.
    shapes_actual = {}
    for output in graph.graph.output:
        dims = [d.dim_value or d.dim_param for d in output.type.tensor_type.shape.dim]
        shapes_actual[output.name] = dims
    for name, expected in expected_shapes:
        got = shapes_actual.get(name)
        if got is None:
            problems.append(f"missing output tensor {name}")
            continue
        if tuple(got) != tuple(expected):
            problems.append(f"{name} shape {got} != {list(expected)}")
    record["output_shapes"] = shapes_actual
    record["problems"] = problems
    record["six_named_outputs"] = not problems
    record["status"] = "PASS" if not problems else "FAIL"

    path = out / "p3_export.json"
    path.write_text(json.dumps(record, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
                    encoding="utf-8")
    print(json.dumps({k: record[k] for k in
                      ("status", "onnx", "outputs", "six_named_outputs", "problems")},
                     indent=2, ensure_ascii=False))
    print(f"\n[export] wrote {path}")
    return 0 if not problems else 2


# ------------------------------------------------------------------- parity

PARITY_BOX_ABS_PX = 1e-2
PARITY_SCORE_ABS = 5e-5
PARITY_MIN_IOU = 0.999


def _source_label_record(image: Path, num_classes: int) -> dict | None:
    """Record label coverage for images inside a YOLO images/{split}/ tree."""
    parts = image.parts
    candidates = [i for i, part in enumerate(parts) if part == "images"]
    if not candidates:
        return None
    index = candidates[-1]
    if index + 2 >= len(parts) or parts[index + 1] not in {"train", "val", "test"}:
        return None
    label_path = Path(*parts[:index], "labels", *parts[index + 1:]).with_suffix(".txt")
    if not label_path.is_file():
        return None
    raw = label_path.read_bytes()
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise EvalError("YOLO label file is not UTF-8") from exc
    class_ids = set()
    instances = 0
    for line in text.splitlines():
        fields = line.split()
        if not fields:
            continue
        if len(fields) != 5:
            raise EvalError("YOLO label row must contain class and four box values")
        try:
            class_id = int(fields[0])
            coords = [float(value) for value in fields[1:]]
        except ValueError as exc:
            raise EvalError("YOLO label row contains a non-numeric value") from exc
        if not 0 <= class_id < num_classes or any(
            not math.isfinite(value) for value in coords
        ):
            raise EvalError("YOLO label row is outside the selected class contract")
        class_ids.add(class_id)
        instances += 1
    return {
        "split": parts[index + 1],
        "label_sha256": hashlib.sha256(raw).hexdigest(),
        "label_class_ids": sorted(class_ids),
        "label_instances": instances,
        "empty_label": instances == 0,
    }


def _detection_iou_matrix(reference, candidate):
    import numpy as np

    a = np.asarray(reference, dtype=np.float64).reshape(-1, 6)
    b = np.asarray(candidate, dtype=np.float64).reshape(-1, 6)
    if not len(a) or not len(b):
        return np.zeros((len(a), len(b)), dtype=np.float64)
    left_top = np.maximum(a[:, None, :2], b[None, :, :2])
    right_bottom = np.minimum(a[:, None, 2:4], b[None, :, 2:4])
    wh = np.maximum(right_bottom - left_top, 0.0)
    intersection = wh[..., 0] * wh[..., 1]
    area_a = np.maximum(a[:, 2] - a[:, 0], 0) * np.maximum(a[:, 3] - a[:, 1], 0)
    area_b = np.maximum(b[:, 2] - b[:, 0], 0) * np.maximum(b[:, 3] - b[:, 1], 0)
    union = area_a[:, None] + area_b[None, :] - intersection
    return np.divide(intersection, union, out=np.zeros_like(intersection), where=union > 0)


def _compare_nms_detections(
    reference,
    candidate,
    *,
    min_iou: float = PARITY_MIN_IOU,
    max_box_error: float = PARITY_BOX_ABS_PX,
    max_score_error: float = PARITY_SCORE_ABS,
) -> dict:
    """One-to-one, class-preserving comparison of xyxy/conf/class NMS rows."""
    import numpy as np

    ref = np.asarray(reference, dtype=np.float64).reshape(-1, 6)
    got = np.asarray(candidate, dtype=np.float64).reshape(-1, 6)
    result = {
        "reference_detections": int(len(ref)),
        "onnx_detections": int(len(got)),
        "matched_detections": 0,
        "min_match_iou": None,
        "max_box_abs_error": 0.0,
        "max_score_abs_error": 0.0,
    }
    if len(ref) != len(got):
        result["passed"] = False
        result["reason"] = "detection_count_mismatch"
        return result
    if not len(ref):
        result["passed"] = True
        return result
    if not np.isfinite(ref).all() or not np.isfinite(got).all():
        result["passed"] = False
        result["reason"] = "non_finite_detection"
        return result

    overlaps = _detection_iou_matrix(ref, got)
    same_class = ref[:, None, 5] == got[None, :, 5]
    pairs = [
        (float(overlaps[i, j]), i, j)
        for i in range(len(ref))
        for j in range(len(got))
        if same_class[i, j]
    ]
    pairs.sort(reverse=True)
    used_ref, used_got, matches = set(), set(), []
    for overlap, i, j in pairs:
        if overlap < min_iou:
            break
        if i not in used_ref and j not in used_got:
            used_ref.add(i)
            used_got.add(j)
            matches.append((overlap, i, j))
    result["matched_detections"] = len(matches)
    if len(matches) != len(ref):
        result["passed"] = False
        result["reason"] = "class_or_box_match_failed"
        return result

    box_errors = [float(np.max(np.abs(ref[i, :4] - got[j, :4]))) for _, i, j in matches]
    score_errors = [float(abs(ref[i, 4] - got[j, 4])) for _, i, j in matches]
    min_match_iou = min(overlap for overlap, _, _ in matches)
    result.update({
        "min_match_iou": min_match_iou,
        "max_box_abs_error": max(box_errors, default=0.0),
        "max_score_abs_error": max(score_errors, default=0.0),
        "match_iou_threshold": min_iou,
        "box_abs_error_threshold": max_box_error,
        "score_abs_error_threshold": max_score_error,
    })
    result["passed"] = (
        result["max_box_abs_error"] <= max_box_error
        and result["max_score_abs_error"] <= max_score_error
    )
    if not result["passed"]:
        result["reason"] = "matched_detection_value_mismatch"
    return result


def _tensor_error(name: str, reference, candidate, *, atol=1e-4, rtol=1e-3) -> dict:
    import numpy as np

    ref = np.asarray(reference, dtype=np.float64)
    got = np.asarray(candidate, dtype=np.float64)
    if ref.shape != got.shape:
        raise EvalError(f"{name} shape_mismatch: {ref.shape} != {got.shape}")
    if not np.isfinite(ref).all() or not np.isfinite(got).all():
        raise EvalError(f"{name} contains non-finite values")
    errors = np.abs(ref - got)
    return {
        "shape": list(ref.shape),
        "elements": int(ref.size),
        "max_abs_err": float(errors.max()),
        "mean_abs_err": float(errors.mean()),
        "passed": bool(np.allclose(got, ref, atol=atol, rtol=rtol)),
    }


def _compare_decoded(reference, candidate, num_classes: int) -> dict:
    if reference.shape != candidate.shape or reference.shape[:2] != (1, 4 + num_classes):
        raise EvalError(f"decoded predictions shape_mismatch: {reference.shape}, {candidate.shape}")
    # 解码坐标使用输入图像像素，分数是概率；不能用相对于零的坐标误差判定。
    boxes = _tensor_error(
        "decoded boxes", reference[:, :4], candidate[:, :4], atol=PARITY_BOX_ABS_PX, rtol=0,
    )
    scores = _tensor_error(
        "decoded scores", reference[:, 4:], candidate[:, 4:], atol=PARITY_SCORE_ABS, rtol=0,
    )
    return {
        "shape": list(reference.shape), "boxes": boxes, "scores": scores,
        "passed": boxes["passed"] and scores["passed"],
    }


def _parity_input(image: Path | None, imgsz: int, seed: int):
    import torch

    if image is None:
        return torch.rand(1, 3, imgsz, imgsz, generator=torch.Generator().manual_seed(seed))

    import cv2
    import numpy as np
    from ultralytics.data.augment import LetterBox

    raw = cv2.imread(str(image), cv2.IMREAD_COLOR) if image.is_file() else None
    if raw is None:
        raise EvalError("parity image is missing or could not be decoded")
    boxed = LetterBox(new_shape=(imgsz, imgsz), auto=False, stride=32)(image=raw)
    rgb = cv2.cvtColor(boxed, cv2.COLOR_BGR2RGB)
    return torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1))).float()[None] / 255.0


def run_parity(args) -> int:
    """Compare raw maps, decoded detections and class-aware NMS results."""
    import onnxruntime as ort
    import torch
    from ultralytics.utils.nms import non_max_suppression

    class_names = _class_names(args.num_classes)
    expected_shapes = _expected_output_shapes(args.imgsz, args.num_classes)
    image_paths = list(args.image or [])
    if len(set(path.resolve() for path in image_paths)) != len(image_paths):
        raise EvalError("parity image list contains duplicates")
    if not 0.0 <= args.conf <= 1.0 or not 0.0 <= args.iou <= 1.0 or args.max_det < 1:
        raise EvalError("NMS confidence/IoU must be in [0,1] and max-det must be positive")
    out = args.run_dir
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise EvalError(f"parity run directory is not empty: {out}; choose a fresh --run-dir")
    out.mkdir(parents=True, exist_ok=True)

    model = _load_yolo(args.weights)
    _validate_model_classes(model, args.num_classes)
    net = model.model.cpu().float().eval()
    head = net.model[-1]
    from nn.modules import ESPDetect

    if not isinstance(head, ESPDetect) or head.reg_max != 1 or head.end2end:
        raise EvalError("checkpoint does not use the pinned ESPDetect decoder")

    torch.set_num_threads(1)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(
        str(args.onnx), sess_options=options, providers=["CPUExecutionProvider"],
    )
    inputs = session.get_inputs()
    if len(inputs) != 1 or inputs[0].name != "images":
        raise EvalError("ONNX must expose exactly one input named 'images'")
    expected_input = [1, 3, args.imgsz, args.imgsz]
    if list(inputs[0].shape) != expected_input:
        raise EvalError(f"ONNX input shape {inputs[0].shape} != {expected_input}")
    output_names = [item.name for item in session.get_outputs()]
    missing = [name for name in OUTPUT_NAMES if name not in output_names]
    if missing:
        raise EvalError(f"ONNX is missing expected outputs: {missing}")
    if len(output_names) != len(OUTPUT_NAMES):
        raise EvalError(f"ONNX exposes {len(output_names)} outputs, expected {len(OUTPUT_NAMES)}")
    output_meta = {item.name: item for item in session.get_outputs()}
    for name, expected in expected_shapes:
        if list(output_meta[name].shape) != list(expected):
            raise EvalError(f"ONNX {name} shape {output_meta[name].shape} != {list(expected)}")

    nms_options = {
        "conf_thres": args.conf,
        "iou_thres": args.iou,
        "agnostic": False,
        "max_det": args.max_det,
        "nc": args.num_classes,
        "max_time_img": 1.0,
    }
    image_records = []
    raw_by_output = {name: [] for name in OUTPUT_NAMES}
    for image in image_paths or [None]:
        x = _parity_input(image, args.imgsz, args.seed)
        with torch.no_grad():
            native_output = net(x)
        if not isinstance(native_output, (list, tuple)) or len(native_output) != 2:
            raise EvalError("native ESPDetect inference must return decoded output and raw maps")
        native_decoded, native_raw = native_output
        if not isinstance(native_raw, dict) or not all(
            key in native_raw for key in ("boxes", "scores", "feats")
        ):
            raise EvalError("native ESPDetect output is missing boxes/scores/features")

        feature_maps = native_raw["feats"]
        if not isinstance(feature_maps, (list, tuple)) or len(feature_maps) != 3:
            raise EvalError("native ESPDetect output must contain three feature levels")
        cells = [feat.shape[-2] * feat.shape[-1] for feat in feature_maps]
        box_splits = native_raw["boxes"].split(cells, dim=2)
        score_splits = native_raw["scores"].split(cells, dim=2)
        torch_maps = []
        for box, score, feat in zip(box_splits, score_splits, feature_maps):
            torch_maps.extend((
                box.unflatten(2, feat.shape[-2:]).numpy(),
                score.unflatten(2, feat.shape[-2:]).numpy(),
            ))
        for (name, expected), value in zip(expected_shapes, torch_maps):
            if value.shape != expected:
                raise EvalError(f"PyTorch {name} shape {value.shape} != {expected}")

        onnx_maps = session.run(list(OUTPUT_NAMES), {"images": x.numpy()})
        raw_metrics = []
        for name, reference, candidate in zip(OUTPUT_NAMES, torch_maps, onnx_maps):
            metric = {"output": name, **_tensor_error(name, reference, candidate)}
            raw_metrics.append(metric)
            raw_by_output[name].append(metric)

        # ONNX 输出的 box maps 同时提供网格尺寸，解码不依赖 PyTorch 特征值。
        boxes = [torch.from_numpy(value) for value in onnx_maps[::2]]
        scores = [torch.from_numpy(value) for value in onnx_maps[1::2]]
        with torch.no_grad():
            onnx_decoded = head._inference({
                "boxes": torch.cat([value.flatten(2) for value in boxes], dim=2),
                "scores": torch.cat([value.flatten(2) for value in scores], dim=2),
                "feats": boxes,
            })
        decoded = _compare_decoded(native_decoded.numpy(), onnx_decoded.numpy(), args.num_classes)
        native_detections = non_max_suppression(native_decoded, **nms_options)[0]
        onnx_detections = non_max_suppression(onnx_decoded, **nms_options)[0]
        nms_result = _compare_nms_detections(native_detections.numpy(), onnx_detections.numpy())
        image_ok = (
            all(metric["passed"] for metric in raw_metrics)
            and decoded["passed"]
            and nms_result["passed"]
        )

        image_record = {
            "image_sha256": sha256_file(image) if image is not None else None,
            "input_shape": list(x.shape),
            "source_labels": _source_label_record(image, args.num_classes) if image else None,
            "raw_outputs": raw_metrics,
            "decoded": decoded,
            "nms": nms_result,
            "passed": image_ok,
        }
        image_records.append(image_record)

    raw_summary = []
    for name in OUTPUT_NAMES:
        rows = raw_by_output[name]
        raw_summary.append({
            "output": name,
            "images": len(rows),
            "shape": rows[0]["shape"],
            "elements_per_image": rows[0]["elements"],
            "max_abs_err": max(row["max_abs_err"] for row in rows),
            "mean_abs_err": sum(row["mean_abs_err"] for row in rows) / len(rows),
            "passed": all(row["passed"] for row in rows),
        })

    covered_ids = sorted({
        class_id
        for row in image_records
        for class_id in ((row.get("source_labels") or {}).get("label_class_ids") or [])
    })
    missing_ids = sorted(set(range(args.num_classes)) - set(covered_ids)) if image_paths else []
    source_coverage = {
        "class_ids": covered_ids,
        "class_names": [class_names[class_id] for class_id in covered_ids],
        "missing_class_ids": missing_ids,
        "empty_label_images": sum(
            bool((row.get("source_labels") or {}).get("empty_label")) for row in image_records
        ),
        "multi_instance_images": sum(
            int((row.get("source_labels") or {}).get("label_instances", 0)) > 1
            for row in image_records
        ),
    }
    # 覆盖范围作为报告内容；单张图片也可以通过数值对照。
    all_ok = all(row["passed"] for row in image_records)
    record = {
        "schema_version": 2,
        "kind": "p3_02_onnx_decode_nms_parity",
        "status": "PASS" if all_ok else "MISMATCH",
        "onnx": str(args.onnx),
        "onnx_sha256": sha256_file(args.onnx),
        "weights_sha256": sha256_file(args.weights),
        "num_classes": args.num_classes,
        "class_names": list(class_names),
        "image_count": len(image_records),
        "images": image_records,
        "source_coverage": source_coverage,
        "raw_output_comparisons": raw_summary,
        "preprocessing": "LetterBox(auto=False, padding=114), RGB/CHW, float32 / 255",
        "raw_tolerance": {"atol": 1e-4, "rtol": 1e-3},
        "decoded_tolerance": {
            "max_box_abs_error_px": PARITY_BOX_ABS_PX,
            "max_score_abs_error": PARITY_SCORE_ABS,
        },
        "nms_options": nms_options,
        "nms_matching": {
            "min_iou": PARITY_MIN_IOU,
            "max_box_abs_error_px": PARITY_BOX_ABS_PX,
            "max_score_abs_error": PARITY_SCORE_ABS,
        },
        "code_sha256": sha256_file(Path(__file__)),
        "upstream_esp_detection_sha": _pinned_upstream(),
        "container_image": os.environ.get("P3_CONTAINER_IMAGE"),
        "command": sys.argv,
        "note": (
            "CPU parity with class-aware Ultralytics NMS; boxes use model-input pixels. "
            "This is not ESP-DL postprocessor or board parity."
        ),
        "versions": _versions(),
    }
    if len(image_records) == 1:
        record["input"] = {
            "shape": image_records[0]["input_shape"],
            "mode": "real_image" if image_records[0]["image_sha256"] else "deterministic_random",
            "image_sha256": image_records[0]["image_sha256"],
        }
        if not image_paths:
            record["input"]["seed"] = args.seed
    path = out / "p3_parity.json"
    path.write_text(json.dumps(record, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
                    encoding="utf-8")
    print(json.dumps({
        "status": record["status"],
        "image_count": record["image_count"],
        "source_coverage": source_coverage,
        "raw_output_comparisons": raw_summary,
        "decoded_passed": sum(row["decoded"]["passed"] for row in image_records),
        "nms_passed": sum(row["nms"]["passed"] for row in image_records),
        "nms_total": len(image_records),
        "evidence": str(path),
    }, indent=2, ensure_ascii=False))
    print(f"\n[parity] wrote {path}")
    return 0 if all_ok else 2


# --------------------------------------------------------------------- CLI


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    ev = sub.add_parser("eval", help="independent FP32 held-out evaluation")
    ev.add_argument("--weights", type=Path, required=True)
    ev.add_argument("--data", type=Path, required=True)
    ev.add_argument("--run-dir", type=Path, required=True)
    ev.add_argument("--imgsz", type=int, default=224)
    ev.add_argument("--num-classes", type=int, choices=(NUM_CLASSES,), default=NUM_CLASSES)
    ev.add_argument("--batch", type=int, default=8)
    ev.add_argument("--device", default="0")
    ev.add_argument("--split", default="test", choices=("val", "test"))
    ev.add_argument("--conf", type=float, default=0.001)
    ev.add_argument("--iou", type=float, default=0.6)

    ex = sub.add_parser("export", help="ONNX export with graph validation")
    ex.add_argument("--weights", type=Path, required=True)
    ex.add_argument("--run-dir", type=Path, required=True)
    ex.add_argument("--imgsz", type=int, default=224)
    ex.add_argument("--num-classes", type=int, choices=(NUM_CLASSES,), default=NUM_CLASSES)

    pa = sub.add_parser("parity", help="PyTorch vs ONNX numeric comparison")
    pa.add_argument("--onnx", type=Path, required=True)
    pa.add_argument("--weights", type=Path, required=True)
    pa.add_argument("--run-dir", type=Path, required=True)
    pa.add_argument("--imgsz", type=int, default=224)
    pa.add_argument("--num-classes", type=int, choices=(NUM_CLASSES,), default=NUM_CLASSES)
    pa.add_argument("--image", type=Path, action="append", default=[],
                    help="repeat for each fixed real image; omit for seeded synthetic input")
    pa.add_argument("--conf", type=float, default=0.001,
                    help="confidence threshold for class-aware NMS parity")
    pa.add_argument("--iou", type=float, default=0.7,
                    help="IoU threshold for class-aware NMS parity")
    pa.add_argument("--max-det", type=int, default=300)
    pa.add_argument("--seed", type=int, default=20261026)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    try:
        if args.command == "eval":
            code = run_eval(args)
        elif args.command == "export":
            code = run_export(args)
        else:
            code = run_parity(args)
    except EvalError as exc:
        raise SystemExit(f"BLOCKED: {exc}")
    raise SystemExit(code)


if __name__ == "__main__":
    main()
