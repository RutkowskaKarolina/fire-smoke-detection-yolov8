
from collections import defaultdict
from pathlib import Path
import csv

import imagehash
from PIL import Image, UnidentifiedImageError

DATA_DIR = Path("data/processed")
REPORT_DIR = Path("reports/eda")
SPLITS = ("train", "val", "test")
EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

HASH_SIZE = 8
MAX_DISTANCE = 4

REPORT_DIR.mkdir(parents=True, exist_ok=True)

records = []
failed_images = []

for split in SPLITS:
    images_dir = DATA_DIR / split / "images"

    if not images_dir.is_dir():
        raise FileNotFoundError(images_dir)

    count = 0

    for path in sorted(images_dir.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in EXTENSIONS:
            continue

        try:
            with Image.open(path) as img:
                perceptual_hash = imagehash.phash(
                    img.convert("RGB"), hash_size=HASH_SIZE
                )

            records.append((split, str(path), int(str(perceptual_hash), 16)))
            count += 1

            if count % 500 == 0:
                print(f"{split}: hashed {count} images...", flush=True)

        except (OSError, ValueError, UnidentifiedImageError) as error:
            failed_images.append((str(path), str(error)))

    print(f"{split}: hashed {count} images")

# Divide 64-bit hashes into MAX_DISTANCE + 1 sections.
# At least one section must match exactly for
# Hamming distance <= MAX_DISTANCE.
BIT_COUNT = HASH_SIZE * HASH_SIZE
SECTION_COUNT = MAX_DISTANCE + 1

sections = []
start = 0

for index in range(SECTION_COUNT):
    length = BIT_COUNT // SECTION_COUNT
    if index < BIT_COUNT % SECTION_COUNT:
        length += 1
    sections.append((start, length))
    start += length

buckets = defaultdict(list)
candidate_pairs = set()

for record_id, (split, path, hash_value) in enumerate(records):
    if record_id % 1000 == 0:
        print(
            f"Searching candidates: {record_id}/{len(records)}",
            flush=True
        )
    for section_id, (offset, length) in enumerate(sections):
        mask = (1 << length) - 1
        section_value = (hash_value >> offset) & mask
        key = (section_id, section_value)

        for previous_id in buckets[key]:
            candidate_pairs.add((previous_id, record_id))

        buckets[key].append(record_id)

matches = []

for first_id, second_id in sorted(candidate_pairs):
    split_a, path_a, hash_a = records[first_id]
    split_b, path_b, hash_b = records[second_id]

    distance = (hash_a ^ hash_b).bit_count()

    if distance <= MAX_DISTANCE:
        matches.append({
            "split_a": split_a,
            "image_a": path_a,
            "split_b": split_b,
            "image_b": path_b,
            "phash_distance": distance,
        })

matches.sort(key=lambda row: row["phash_distance"])

output = REPORT_DIR / "near_duplicates_all.csv"

with output.open("w", newline="", encoding="utf-8") as file:
    writer = csv.DictWriter(
        file,
        fieldnames=[
            "split_a", "image_a", "split_b",
            "image_b", "phash_distance"
        ],
    )
    writer.writeheader()
    writer.writerows(matches)

print("\n=== NEAR-DUPLICATES (ALL IMAGES) ===")
print(f"Images successfully hashed: {len(records)}")
print(f"Images that could not be hashed: {len(failed_images)}")
print(f"Candidate pairs checked: {len(candidate_pairs)}")
print(f"Pairs with pHash distance <= {MAX_DISTANCE}: {len(matches)}")
print(f"Report saved to: {output}")

print("\nFirst 10 matches:")
for match in matches[:10]:
    print(
        f"{match['split_a']} / {match['split_b']}: "
        f"distance={match['phash_distance']}"
    )

if failed_images:
    failures_path = REPORT_DIR / "phash_errors.csv"
    with failures_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["image_path", "error"])
        writer.writerows(failed_images)
    print(f"Errors saved to: {failures_path}")
