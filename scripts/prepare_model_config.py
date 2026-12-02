#!/usr/bin/env python3
"""P2 helper: generate an ignored 10- or 34-class YAML from a pinned upstream file.

Does not vendor upstream code in this repository. Generated source still retains
upstream copyright/license and must comply with AGPL obligations.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path


def render(src: str, *, num_classes: int = 10) -> str:
    if num_classes not in (10, 34):
        raise ValueError("Supported class counts are 10 and 34")
    declaration = (
        "nc: 10 # ten hand gesture recognition classes" if num_classes == 10
        else "nc: 34 # HaGRIDv2 gestures"
    )
    new, count = re.subn(r"^nc:\s*1\s*(?:#.*)?$", declaration, src, count=1, flags=re.M)
    if count != 1:
        raise ValueError("Expected exactly one original 'nc: 1' declaration")
    if "ESPDetect, [nc]" not in new:
        raise ValueError("Not the expected upstream ESPDet-Pico architecture")
    return new


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--upstream-yaml", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--num-classes", type=int, choices=(10, 34), default=10)
    args = parser.parse_args()
    output = args.output or Path(f"runs/config/espdet_pico_{args.num_classes}.yaml")
    src = args.upstream_yaml.read_text(encoding="utf-8")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(render(src, num_classes=args.num_classes), encoding="utf-8")
    print(f"Generated ignored experimental config: {output}")


if __name__ == "__main__":
    main()
