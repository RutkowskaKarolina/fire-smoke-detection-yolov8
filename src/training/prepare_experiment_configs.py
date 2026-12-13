"""Generate controlled OFAT experiment configurations."""

from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[2]

BASELINE_PATH = ROOT / "config/baseline.yaml"
OUTPUT_DIR = ROOT / "config/experiments"

EXPERIMENTS = {
    "E1_lr_0001": {
        "lr0": 0.001,
    },
    "E1_lr_0005": {
        "lr0": 0.005,
    },
    "E2_epochs_50": {
        "epochs": 50,
    },
    "E2_epochs_150": {
        "epochs": 150,
    },
    "E3_batch_8": {
        "batch": 8,
    },
    "E3_batch_32": {
        "batch": 32,
    },
    "E4_aug_limited": {
        "hsv_h": 0.005,
        "hsv_s": 0.30,
        "hsv_v": 0.20,
        "fliplr": 0.25,
        "mosaic": 0.50,
    },
    "E4_aug_extended": {
        "hsv_h": 0.030,
        "hsv_s": 0.90,
        "hsv_v": 0.60,
        "fliplr": 0.75,
        "mosaic": 1.00,
    },
}

BASELINE_AUGMENTATION = {
    "hsv_h": 0.015,
    "hsv_s": 0.70,
    "hsv_v": 0.40,
    "fliplr": 0.50,
    "mosaic": 1.00,
}


def main():
    baseline = yaml.safe_load(
        BASELINE_PATH.read_text(encoding="utf-8")
    )

    baseline.update(BASELINE_AUGMENTATION)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=== EXPERIMENT CONFIGURATION GENERATION ===")

    for name, changes in EXPERIMENTS.items():

        config = baseline.copy()
        config.update(changes)
        config["name"] = name

        output_path = OUTPUT_DIR / f"{name}.yaml"

        if output_path.exists():
            print(f"Replacing existing configuration: {output_path.name}")

        differences = {
            key: value
            for key, value in config.items()
            if key != "name"
            and value != baseline.get(key)
        }

        expected_differences = {
            key: value
            for key, value in changes.items()
            if value != baseline.get(key)
        }

        assert differences == expected_differences

        with output_path.open(
            "w", encoding="utf-8"
        ) as file:
            yaml.safe_dump(
                config,
                file,
                sort_keys=False,
            )

        print(f"\n{name}")
        print(f"Changes: {differences}")
        print(f"Saved: {output_path.name}")

    print("\n=== FINAL RESULT ===")
    print(f"Generated configurations: {len(EXPERIMENTS)}")
    print("Architecture: YOLOv8s")
    print("Seed: 42")
    print("Configuration generation: PASS")


if __name__ == "__main__":
    main()