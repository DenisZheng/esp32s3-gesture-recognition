"""核对 HaGRIDv2 官方 34 类顺序和双手组合来源。"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from scripts.data_contract import CLASS_NAMES, HAGRID_COMPOUND_GESTURES, NUM_CLASSES

ROOT = Path(__file__).resolve().parents[1]
POLICY_FILE = ROOT / "configs" / "hagrid_v2_source_policy.json"
OFFICIAL_SOURCES = frozenset(CLASS_NAMES)


class PolicyError(ValueError):
    """数据源和固定版本的类别约定不一致。"""


def read_policy(path: Path = POLICY_FILE) -> dict:
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise PolicyError("Cannot read HaGRIDv2 source policy") from exc
    if (
        not isinstance(doc, dict)
        or doc.get("schema_version") != 1
        or doc.get("source_commit") != "cade4dd4ba162832ef2b62b92d89d4d7a2dc2b75"
        or doc.get("model_class_count") != NUM_CLASSES
        or doc.get("source_category_count") != NUM_CLASSES
        or doc.get("no_hand_is_model_class") is not False
        or doc.get("raw_sources") != list(CLASS_NAMES)
        or doc.get("compound_sources") != [s for s in CLASS_NAMES if s in HAGRID_COMPOUND_GESTURES]
    ):
        raise PolicyError("Expected the pinned HaGRIDv2 class order and compound gestures")
    return doc


def policy_sha256(path: Path = POLICY_FILE) -> str:
    read_policy(path)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_requested_sources(sources: tuple[str, ...]) -> None:
    read_policy()
    if not sources or len(set(sources)) != len(sources):
        raise PolicyError("Select nonempty, unique HaGRIDv2 source categories")
    if set(sources) - OFFICIAL_SOURCES:
        raise PolicyError("Unknown source outside HaGRIDv2 34-class catalog")
