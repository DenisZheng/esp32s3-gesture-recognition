#!/usr/bin/env python3
"""离线核对 34 类模型、数据源和上游版本。"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.data_contract import CLASS_NAMES, HAGRID_COMPOUND_GESTURES, NUM_CLASSES, YAML_NAMES
from scripts.hagrid_policy import read_policy
UPSTREAM_IDS = {"esp-detection", "esp-dl", "esp-ppq", "hagrid", "esp-idf"}


def check() -> None:
    cfg = json.loads((ROOT / "configs/classes.json").read_text(encoding="utf-8"))
    assert cfg["num_classes"] == NUM_CLASSES == len(set(CLASS_NAMES)) == 34
    assert cfg["input_hw"] == [224, 224]
    assert cfg["model_architecture"] == "ESPDet-Pico"
    assert cfg["inference_model_count"] == 1
    assert cfg["input_type"] == "whole_camera_frame"
    assert cfg["separate_mobile_net_classifier"] is False
    assert [c["id"] for c in cfg["classes"]] == list(range(NUM_CLASSES))
    assert [c["name"] for c in cfg["classes"]] == list(CLASS_NAMES)
    assert [c["hagrid_source"] for c in cfg["classes"]] == list(CLASS_NAMES)
    assert cfg["negative_background_label"] == "no_hand"
    assert cfg["negative_background_is_detection_class"] is False
    assert cfg["two_hand_joint_box_allowed"] is True
    assert len(HAGRID_COMPOUND_GESTURES) == 7
    assert "no_hand" not in CLASS_NAMES and CLASS_NAMES[33] == "no_gesture"
    text = (ROOT / "configs/hagrid34.yaml").read_text(encoding="utf-8")
    assert re.findall(r"^nc: (\d+)$", text, re.M) == ["34"]
    assert text.endswith(YAML_NAMES)

    lock = json.loads((ROOT / "upstreams.lock.json").read_text(encoding="utf-8"))
    deps = lock["dependencies"]
    trained = lock["training_python_packages"]["verified_cuda"]
    assert trained["num_classes"] == NUM_CLASSES
    assert trained["esp_detection_commit"] == next(d for d in deps if d["id"] == "esp-detection")["commit"]
    assert {d["id"] for d in deps} == UPSTREAM_IDS
    assert len(deps) == len(UPSTREAM_IDS)
    for dep in deps:
        assert re.fullmatch(r"[0-9a-f]{40}", dep["commit"]), dep["id"]
        assert dep["url"].startswith("https://github.com/") and dep["url"].endswith(".git")
    assert next(d for d in deps if d["id"] == "esp-dl")["ref"] == "v3.3.14"
    assert next(d for d in deps if d["id"] == "esp-dl")["commit"] == "5acd1c9992af4afb0fa80c221a676982b11381b8"
    assert next(d for d in deps if d["id"] == "esp-idf")["ref"] == "v5.4.4"
    taxonomy = read_policy()
    assert taxonomy["source_commit"] == next(d for d in deps if d["id"] == "hagrid")["commit"]
    exp = json.loads((ROOT / "experiments/templates/experiment.json").read_text(encoding="utf-8"))
    assert exp["num_classes"] == NUM_CLASSES
    assert exp["metrics"]["map50"] is None, "Never invent experiment metrics"
    print("PASS: HaGRIDv2 34 classes, 7 compound gestures, source SHAs, experiment schema")


if __name__ == "__main__":
    check()
