"""Fraction of each planned line near dark ink in a 864 x 540 native replay."""

import json
import sys
from pathlib import Path

from PIL import Image


def ink(path):
    image = Image.open(path).convert("L")
    if image.size != (864, 540):
        raise ValueError(f"Unexpected dimensions {image.size}")
    pixels = image.load()
    # Ignore the toolbar, style panel, and initial circle including its outline.
    return {
        (x, y)
        for y in range(88, 510)
        for x in range(124, 844)
        if pixels[x, y] < 155 and abs((x - 432) ** 2 + (y - 292) ** 2 - 54**2) > 600
    }


def coverage(source, target):
    # Allow for pen smoothing and the hand-drawn line style at screenshot scale.
    offsets = [
        (i, j) for i in range(-5, 6) for j in range(-5, 6) if i * i + j * j <= 25
    ]
    hits = sum(any((x + i, y + j) in target for i, j in offsets) for x, y in source)
    return round(100 * hits / len(source), 1) if source else None


if __name__ == "__main__":
    root = Path(sys.argv[1])
    rows = []
    for path in sorted(root.glob("*-plan.png")):
        name = path.stem.removesuffix("-plan")
        replay = root / (name + "-replay.png")
        if replay.exists():
            plan, actual = ink(path), ink(replay)
            rows.append([name, coverage(plan, actual), coverage(actual, plan)])
    print(json.dumps(rows))
