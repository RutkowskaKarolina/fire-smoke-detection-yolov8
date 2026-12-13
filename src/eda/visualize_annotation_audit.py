from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[2]

AUDIT_DIR = ROOT / "reports/eda/annotation_audit"
AUDIT_PATH = AUDIT_DIR / "annotation_audit.csv"
OUTPUT_DIR = AUDIT_DIR / "visualizations"

CLASS_NAMES = {
    0: "smoke",
    1: "fire",
}

CLASS_COLORS = {
    0: "#00A6FF",
    1: "#FF3333",
}


def load_annotations(label_path):
    annotations = []

    for line in label_path.read_text(
        encoding="utf-8"
    ).splitlines():

        if not line.strip():
            continue

        parts = line.split()

        class_id = int(parts[0])
        x_center, y_center, width, height = map(
            float, parts[1:]
        )

        annotations.append(
            (
                class_id,
                x_center,
                y_center,
                width,
                height,
            )
        )

    return annotations


def visualize_sample(row):
    image_path = ROOT / row["target_image"]
    label_path = ROOT / row["target_label"]

    with Image.open(image_path) as source:
        image = source.convert("RGB")

    annotations = load_annotations(label_path)

    width, height = image.size

    canvas = Image.new(
        "RGB",
        (width * 2, height + 65),
        "white",
    )

    canvas.paste(image, (0, 65))
    canvas.paste(image, (width, 65))

    draw = ImageDraw.Draw(canvas)

    font_size = max(12, min(22, width // 35))

    try:
        font = ImageFont.truetype(
            "arial.ttf",
            font_size,
        )
    except OSError:
        font = ImageFont.load_default()

    line_width = max(2, round(width / 350))

    header = (
        f"Sample {int(row['sample_id']):02d} | "
        f"{row['new_split']} | "
        f"{row['category']} | "
        f"Group {row['group_id']} | "
        f"Objects: {len(annotations)}"
    )

    draw.text(
        (8, 5),
        header,
        fill="black",
        font=font,
    )

    draw.text(
        (8, 38),
        "Original image",
        fill="black",
        font=font,
    )

    draw.text(
        (width + 8, 38),
        "Ground truth annotations",
        fill="black",
        font=font,
    )

    for annotation in annotations:

        class_id, xc, yc, bw, bh = annotation

        x1 = (xc - bw / 2) * width
        y1 = (yc - bh / 2) * height

        x2 = (xc + bw / 2) * width
        y2 = (yc + bh / 2) * height

        x1 = max(0, min(width - 1, x1))
        y1 = max(0, min(height - 1, y1))

        x2 = max(0, min(width - 1, x2))
        y2 = max(0, min(height - 1, y2))

        box = (
            x1 + width,
            y1 + 65,
            x2 + width,
            y2 + 65,
        )

        color = CLASS_COLORS[class_id]

        draw.rectangle(
            box,
            outline=color,
            width=line_width,
        )

        draw.text(
            (
                x1 + width + 2,
                y1 + 67,
            ),
            CLASS_NAMES[class_id],
            fill=color,
            font=font,
            stroke_width=1,
            stroke_fill="black",
        )

    output_folder = (
        OUTPUT_DIR
        / row["new_split"]
        / row["category"]
    )

    output_folder.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path = output_folder / (
        f"{int(row['sample_id']):02d}_"
        f"{image_path.stem}.png"
    )

    canvas.save(output_path)

    return output_path


def main():
    audit = pd.read_csv(AUDIT_PATH)

    assert len(audit) == 40
    assert audit["target_image"].is_unique
    assert audit["group_id"].is_unique
    assert audit["new_split"].isin(
        ["train", "val"]
    ).all()

    print("=== ANNOTATION AUDIT VISUALIZATIONS ===")

    generated_paths = []

    for _, row in audit.iterrows():

        output_path = visualize_sample(row)
        generated_paths.append(output_path)

        print(
            f"Sample {int(row['sample_id']):02d}: "
            f"{output_path.name}"
        )

    assert len(generated_paths) == 40
    assert len(set(generated_paths)) == 40
    assert all(
        path.is_file()
        for path in generated_paths
    )

    print("\n=== FINAL RESULT ===")
    print(f"Generated visualizations: {len(generated_paths)}")
    print("Model predictions used: False")
    print("Test set used: False")
    print(f"Output directory: {OUTPUT_DIR}")
    print("Annotation audit visualization: PASS")


if __name__ == "__main__":
    main()