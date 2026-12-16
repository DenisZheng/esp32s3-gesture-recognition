"""HaGRIDv2 34 类数据、标签与模型共用的约定。"""

from __future__ import annotations

import math
from collections.abc import Iterable

# 顺序对应锁定的 HaGRIDv2 constants.py。
HAGRID34_NAMES = (
    "grabbing", "grip", "holy", "point", "call", "three3", "timeout", "xsign",
    "hand_heart", "hand_heart2", "little_finger", "middle_finger",
    "take_picture", "dislike", "fist", "four", "like", "mute", "ok",
    "one", "palm", "peace", "peace_inverted", "rock", "stop",
    "stop_inverted", "three", "three2", "two_up", "two_up_inverted",
    "three_gun", "thumb_index", "thumb_index2", "no_gesture",
)
CLASS_NAMES = HAGRID34_NAMES
NUM_CLASSES = len(CLASS_NAMES)
SOURCE_TO_INDEX = {name: index for index, name in enumerate(CLASS_NAMES)}
HAGRID_COMPOUND_GESTURES = frozenset((
    "holy", "timeout", "xsign", "hand_heart", "hand_heart2", "take_picture", "thumb_index2",
))
YAML_NAMES = "names:\n" + "".join(f"  {i}: {name}\n" for i, name in enumerate(CLASS_NAMES))


class AnnotationError(ValueError):
    """Source annotation violates the strict per-hand label contract."""


def xywh_to_yolo(xywh: Iterable[float]) -> tuple[float, float, float, float]:
    """将普通手框或组合框的归一化左上角坐标转换为 YOLO 中心坐标。"""
    box = tuple(xywh)
    if len(box) != 4 or any(type(v) not in (int, float) for v in box):
        raise AnnotationError("Box must contain four numeric normalized coordinates")
    x, y, w, h = map(float, box)
    if not all(map(math.isfinite, (x, y, w, h))):
        raise AnnotationError("Box must be finite")
    epsilon = 1e-8
    if x < 0 or y < 0 or w <= 0 or h <= 0 or x + w > 1 + epsilon or y + h > 1 + epsilon:
        raise AnnotationError("Box must have positive area and lie within [0,1]")
    # Clamp only tiny floating-point overflows, never a materially invalid box.
    return (min(1.0, x + w / 2), min(1.0, y + h / 2), w, h)


def _yolo_row(class_id: int, box: Iterable[float]) -> str:
    c_x, c_y, width, height = xywh_to_yolo(box)
    return f"{class_id} {c_x:.9f} {c_y:.9f} {width:.9f} {height:.9f}"


def official_gesture_rows(item: dict, source: str) -> list[str]:
    """按 HaGRID 的手势检测标注转换，双手组合使用官方整组框。"""
    combined = source in HAGRID_COMPOUND_GESTURES
    if combined:
        boxes, labels = item.get("united_bbox"), item.get("united_label")
    else:
        if item.get("united_bbox") or item.get("united_label"):
            raise AnnotationError("Unexpected combined annotation for single-hand source")
        boxes, labels = item.get("bboxes"), item.get("labels")
    if (not isinstance(boxes, list) or not isinstance(labels, list)
            or not boxes or len(boxes) != len(labels) or source not in labels):
        raise AnnotationError("Missing or incomplete gesture boxes for source")
    for label in labels:
        if (not isinstance(label, str) or label not in SOURCE_TO_INDEX
                or (label in HAGRID_COMPOUND_GESTURES) != combined):
            raise AnnotationError("Invalid gesture label for box type")
    return [_yolo_row(SOURCE_TO_INDEX[label], box)
            for box, label in zip(boxes, labels)]


def assert_subject_disjoint(split_users: dict[str, set[str]]) -> None:
    """Fail on user overlap between all train/val/test splits; no IDs printed."""
    expected = {"train", "val", "test"}
    if set(split_users) != expected:
        raise AnnotationError("All three split groups must be provided")
    if not all(isinstance(v, set) for v in split_users.values()):
        raise AnnotationError("Split user sets must be sets")
    if any(not user for users in split_users.values() for user in users):
        raise AnnotationError("Empty user ID is invalid")
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        if split_users[a] & split_users[b]:
            raise AnnotationError(f"user_id leakage between {a} and {b}")
