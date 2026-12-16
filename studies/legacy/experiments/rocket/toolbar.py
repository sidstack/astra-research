"""Score the eleven central Excalidraw buttons on a fixed 1600x1000 screenshot."""

import json
import subprocess
import sys
from pathlib import Path

from PIL import Image

image = Path(sys.argv[1])
if Image.open(image).size != (1600, 1000):
    raise ValueError("The annotations require a 1600x1000 screenshot")
names = [
    "hand",
    "selection pointer",
    "rectangle",
    "diamond",
    "ellipse",
    "arrow",
    "straight line",
    "freehand pencil",
    "text",
    "image",
    "eraser",
]
rows = []
for i, name in enumerate(names):
    row = [name]
    for profile in ["strelka-chat", "strelka"]:
        output = subprocess.check_output(
            [
                "target/release/opendive",
                "--config",
                profile + ".toml",
                "ground",
                str(image),
                name + " tool button in the Excalidraw toolbar",
            ]
        )
        point = json.loads(output)["point"]
        if point:
            x, y = round(point[0] * 1.599), round(point[1] * 0.999)
            row.append([x, y, abs(x - (600 + 40 * i)) <= 17 and abs(y - 125) <= 17])
        else:
            row.append([None, None, False])
    rows.append(row)
print(json.dumps(rows))
