
from pathlib import Path
import csv
import random

from PIL import Image, ImageDraw, ImageOps

REPORT_DIR = Path("reports/eda")
INPUT_CSV = REPORT_DIR / "near_duplicates_cross_split.csv"
OUTPUT_IMAGE = REPORT_DIR / "near_duplicates_preview.jpg"

PAIR_COUNT = 20
THUMB_SIZE = (300, 200)
SEED = 42

with INPUT_CSV.open("r", encoding="utf-8", newline="") as file:
    rows = list(csv.DictReader(file))

if not rows:
    raise ValueError("No near-duplicate pairs found.")

# Sample across distance groups to avoid showing only pHash=0.
groups = {}

for row in rows:
    distance = int(row["phash_distance"])
    groups.setdefault(distance, []).append(row)

rng = random.Random(SEED)
selected = []

for distance in sorted(groups):
    candidates = groups[distance]
    rng.shuffle(candidates)

    selected.extend(candidates[:4])

selected = selected[:PAIR_COUNT]

CELL_WIDTH = 320
CELL_HEIGHT = 245

canvas = Image.new(
    "RGB",
    (CELL_WIDTH * 2, CELL_HEIGHT * len(selected)),
    "white"
)

draw = ImageDraw.Draw(canvas)

for index, row in enumerate(selected):
    y = index * CELL_HEIGHT

    for column, key in enumerate(("image_a", "image_b")):
        image_path = Path(row[key])

        with Image.open(image_path) as img:
            thumbnail = ImageOps.contain(
                img.convert("RGB"),
                THUMB_SIZE
            )

        x = column * CELL_WIDTH + 10
        canvas.paste(thumbnail, (x, y + 30))

    draw.text(
        (10, y + 5),
        f"Pair {index + 1} | "
        f"{row['split_a']} vs {row['split_b']} | "
        f"pHash={row['phash_distance']}",
        fill="black"
    )

canvas.save(OUTPUT_IMAGE, quality=90)

print(f"Total candidate pairs: {len(rows)}")
print(f"Preview pairs: {len(selected)}")
print(f"Saved preview: {OUTPUT_IMAGE}")
