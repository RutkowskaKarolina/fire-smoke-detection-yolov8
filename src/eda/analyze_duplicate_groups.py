from pathlib import Path
from collections import defaultdict, Counter
import csv

INPUT_CSV = Path(
    "reports/eda/near_duplicates_cross_split.csv"
)

with INPUT_CSV.open(
    "r", encoding="utf-8", newline=""
) as file:
    rows = list(csv.DictReader(file))

for threshold in (0, 2, 4):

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

        image_a = (
            row["split_a"],
            row["image_a"]
        )

        image_b = (
            row["split_b"],
            row["image_b"]
        )

        union(image_a, image_b)

    groups = defaultdict(list)

    for image in parent:
        groups[find(image)].append(image)

    sorted_groups = sorted(
        groups.values(),
        key=len,
        reverse=True
    )

    print(f"\n=== pHASH THRESHOLD: {threshold} ===")
    print(f"Number of groups: {len(sorted_groups)}")
    print(f"Total grouped images: {len(parent)}")

    if not sorted_groups:
        continue

    print(f"Largest group: {len(sorted_groups[0])}")

    print("\n=== TOP 10 LARGEST GROUPS ===")

    for index, group in enumerate(
        sorted_groups[:10], start=1
    ):
        split_counts = Counter(
            split for split, path in group
        )

        print(
            f"Group {index}: "
            f"{len(group)} images | "
            f"{dict(split_counts)}"
        )

    print("\n=== GROUP SIZE DISTRIBUTION ===")

    group_sizes = Counter()

    for group in sorted_groups:
        n = len(group)

        if n == 2:
            group_sizes["2"] += 1
        elif n <= 10:
            group_sizes["3-10"] += 1
        elif n <= 50:
            group_sizes["11-50"] += 1
        elif n <= 100:
            group_sizes["51-100"] += 1
        else:
            group_sizes["100+"] += 1

    for category in (
        "2", "3-10", "11-50", "51-100", "100+"
    ):
        print(f"{category}: {group_sizes[category]}")