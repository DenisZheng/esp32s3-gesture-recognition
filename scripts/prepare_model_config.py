#!/usr/bin/env python3
"""从固定版本的上游模型生成 HaGRIDv2 34 类 YAML。

Does not vendor upstream code in this repository. Generated source still retains
upstream copyright/license and must comply with AGPL obligations.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.data_contract import NUM_CLASSES


def render(src: str, *, num_classes: int = NUM_CLASSES) -> str:
    if num_classes != NUM_CLASSES:
        raise ValueError("Only HaGRIDv2 34 classes are supported")
    declaration = f"nc: {NUM_CLASSES} # HaGRIDv2 gestures"
    new, count = re.subn(r"^nc:[ \t]*1[ \t]*(?:#.*)?$", declaration, src, flags=re.M)
    if count != 1 or len(re.findall(r"^nc:", src, re.M)) != 1:
        raise ValueError("Expected exactly one original 'nc: 1' declaration")
    if "ESPDetect, [nc]" not in new:
        raise ValueError("Not the expected upstream ESPDet-Pico architecture")
    return new


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--upstream-yaml", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--num-classes", type=int, choices=(NUM_CLASSES,), default=NUM_CLASSES)
    args = parser.parse_args()
    output = args.output or Path(f"runs/config/espdet_pico_{args.num_classes}.yaml")
    src = args.upstream_yaml.read_text(encoding="utf-8")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(render(src, num_classes=args.num_classes), encoding="utf-8")
    print(f"Generated ignored experimental config: {output}")


if __name__ == "__main__":
    main()
