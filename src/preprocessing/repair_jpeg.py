"""Repair JPEG end-marker issues in training and validation images.

This script reproduces the explicit JPEG repair procedure.
Exact output hashes may differ across Pillow and JPEG library versions.

The original Colab repair report and verified repair archive
are the reference artifacts for the model_ready v2 dataset.
"""

from pathlib import Path
import hashlib
import csv

from PIL import Image, ImageOps


ROOT = Path(__file__).resolve().parents[2]
DATASET = ROOT / "data/model_ready"
REPORT = ROOT / "reports/preprocessing/jpeg_repair_generated.csv"

SPLITS = ("train", "val")


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def needs_repair(path):
    if path.stat().st_size < 2:
        raise ValueError("Invalid JPEG file size")

    with path.open("rb") as file:
        file.seek(-2, 2)
        return file.read() != b"\xff\xd9"


def repair_image(path):
    hash_before = sha256(path)

    with Image.open(path) as img:
        size_before = img.size
        repaired = ImageOps.exif_transpose(img).convert("RGB")

    if repaired.size != size_before:
        raise ValueError("Image dimensions changed")

    temp_path = path.with_suffix(".repair.jpg")

    try:
        repaired.save(
            temp_path,
            format="JPEG",
            quality=100,
            subsampling=0
        )

        with Image.open(temp_path) as img:
            img.load()

            if img.size != size_before:
                raise ValueError("Image dimensions changed")

        if needs_repair(temp_path):
            raise ValueError("JPEG repair failed")

        temp_path.replace(path)

    finally:
        if temp_path.exists():
            temp_path.unlink()

    return {
        "image": path.relative_to(ROOT).as_posix(),
        "split": path.parent.parent.name,
        "sha256_before": hash_before,
        "sha256_after": sha256(path),
        "width": size_before[0],
        "height": size_before[1],
        "status": "repaired"
    }


def main():
    if REPORT.exists():
        raise SystemExit(
            "Generated repair report already exists. "
            "Archive it before running the repair procedure again."
        )

    records = []
    errors = []

    for split in SPLITS:
        images_dir = DATASET / split / "images"

        if not images_dir.is_dir():
            raise FileNotFoundError(images_dir)

        images = sorted(
            path for path in images_dir.iterdir()
            if path.suffix.lower() in (".jpg", ".jpeg")
        )

        repaired_count = 0

        for path in images:
            try:
                if needs_repair(path):
                    records.append(repair_image(path))
                    repaired_count += 1

            except Exception as error:
                errors.append(f"{path}: {error}")

        print(f"{split}:")
        print(f"Images checked: {len(images)}")
        print(f"Images repaired: {repaired_count}")

    REPORT.parent.mkdir(parents=True, exist_ok=True)

    fields = [
        "image",
        "split",
        "sha256_before",
        "sha256_after",
        "width",
        "height",
        "status"
    ]

    with REPORT.open(
        "w", encoding="utf-8", newline=""
    ) as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)

    print(f"\nTotal repaired: {len(records)}")
    print(f"Total errors: {len(errors)}")
    print(f"Report saved: {REPORT}")

    if errors:
        for error in errors:
            print(error)

        raise SystemExit("FAIL: JPEG repair errors detected.")

    print("PASS: JPEG repair completed.")


if __name__ == "__main__":
    main()