from pathlib import Path
import csv
from PIL import Image, ImageDraw, ImageOps

ROOT = Path("data/processed")
REPORT = Path("reports/preprocessing_report.csv")
OUTPUT = Path("reports/eda/removed_labels_preview.jpg")

with REPORT.open("r", encoding="utf-8", newline="") as file:
    rows = [
        row for row in csv.DictReader(file)
        if row["action"] == "removed_zero_size"
    ]

rows = list({
    (row["split"], row["file"]): row
    for row in rows
}.values())

CELL_W = 480
CELL_H = 320
COLS = 3
ROWS = (len(rows) + COLS - 1) // COLS

canvas = Image.new(
    "RGB",
    (COLS * CELL_W, ROWS * CELL_H),
    "white"
)

canvas_draw = ImageDraw.Draw(canvas)

for index, row in enumerate(rows):
    split = row["split"]
    stem = Path(row["file"]).stem

    image_dir = ROOT / split / "images"
    label_path = ROOT / split / "labels" / row["file"]

    matches = [
        p for p in image_dir.glob(f"{stem}.*")
        if p.suffix.lower() in {
            ".jpg", ".jpeg", ".png", ".bmp", ".webp"
        }
    ]

    if len(matches) != 1:
        raise ValueError(f"Image lookup failed: {stem}")

    with Image.open(matches[0]) as source:
        image = source.convert("RGB")

    width, height = image.size
    draw = ImageDraw.Draw(image)

    for line in label_path.read_text(
        encoding="utf-8"
    ).splitlines():
        if not line.strip():
            continue

        cls, x, y, w, h = map(float, line.split())

        x1 = (x - w / 2) * width
        y1 = (y - h / 2) * height
        x2 = (x + w / 2) * width
        y2 = (y + h / 2) * height

        color = "cyan" if int(cls) == 0 else "red"
        name = "smoke" if int(cls) == 0 else "fire"

        draw.rectangle(
            (x1, y1, x2, y2),
            outline=color,
            width=max(2, width // 250)
        )

        draw.text((x1, y1), name, fill=color)

    image = ImageOps.contain(
        image,
        (CELL_W - 10, CELL_H - 30)
    )

    col = index % COLS
    row_index = index // COLS

    px = col * CELL_W
    py = row_index * CELL_H

    canvas.paste(
        image,
        (px + (CELL_W - image.width) // 2, py + 25)
    )

    canvas_draw.text(
        (px + 5, py + 5),
        f"{split}/{stem}",
        fill="black"
    )

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
canvas.save(OUTPUT, quality=95)

print(f"Visualized images: {len(rows)}")
print(f"Saved: {OUTPUT}")