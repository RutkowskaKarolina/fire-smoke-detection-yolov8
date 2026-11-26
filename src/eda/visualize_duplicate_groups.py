from pathlib import Path
from collections import defaultdict
import csv
import random

from PIL import Image, ImageDraw, ImageOps

INPUT_CSV = Path(
    "reports/eda/near_duplicates_cross_split.csv"
)
OUTPUT_DIR = Path("reports/eda")

THRESHOLDS = (0, 2, 4)
TOP_GROUPS = 3
SAMPLE_SIZE = 12
SEED = 42

with INPUT_CSV.open(
    "r", encoding="utf-8", newline=""
) as file:
    rows = list(csv.DictReader(file))

for threshold in THRESHOLDS:

    parent = {}
    size = {}

    def find(x):
        if x not in parent:
            parent[x] = x
            size[x] = 1

        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]

        return x

    def union(a, b):
        root_a = find(a)
        root_b = find(b)

        if root_a == root_b:
            return

        if size[root_a] < size[root_b]:
            root_a, root_b = root_b, root_a

        parent[root_b] = root_a
        size[root_a] += size[root_b]

    for row in rows:
        if int(row["phash_distance"]) > threshold:
            continue

        union(
            (row["split_a"], row["image_a"]),
            (row["split_b"], row["image_b"])
        )

    groups = defaultdict(list)

    for image in parent:
        groups[find(image)].append(image)

    largest_groups = sorted(
        groups.values(),
        key=len,
        reverse=True
    )[:TOP_GROUPS]

    rng = random.Random(SEED)

    for index, group in enumerate(
        largest_groups, start=1
    ):
        selected = rng.sample(
            sorted(group),
            min(SAMPLE_SIZE, len(group))
        )

        columns = 3
        cell_width = 320
        cell_height = 235
        n_rows = (len(selected) + columns - 1) // columns

        canvas = Image.new(
            "RGB",
            (
                columns * cell_width,
                n_rows * cell_height + 40
            ),
            "white"
        )

        draw = ImageDraw.Draw(canvas)

        draw.text(
            (10, 10),
            f"pHash <= {threshold} | "
            f"Group {index} | "
            f"Total images: {len(group)}",
            fill="black"
        )

        for i, (split, path) in enumerate(selected):

            x = (i % columns) * cell_width
            y = (i // columns) * cell_height + 40

            with Image.open(path) as img:
                thumbnail = ImageOps.contain(
                    img.convert("RGB"),
                    (300, 200)
                )

            canvas.paste(
                thumbnail,
                (x + 10, y + 25)
            )

            draw.text(
                (x + 10, y + 5),
                f"Image {i + 1} | {split}",
                fill="black"
            )

        output_path = OUTPUT_DIR / (
            f"duplicate_group_t{threshold}"
            f"_g{index}.jpg"
        )

        canvas.save(output_path, quality=90)

        print(f"Saved: {output_path}")

print("\nGroup visualization completed.")