"""Create a class-balanced Clothing1M noisy-label subset."""

import argparse
from pathlib import Path


def sample_labels(root_dir: Path, samples_per_class: int, num_classes: int = 14) -> Path:
    source = root_dir / "noisy_label_kv.txt"
    total_samples = num_classes * samples_per_class
    class_counts = [0] * num_classes
    selected = []

    with source.open() as labels:
        for line in labels:
            fields = line.split()
            label = int(fields[1])
            if class_counts[label] < samples_per_class:
                selected.append(line.rstrip())
                class_counts[label] += 1
            if len(selected) == total_samples:
                break

    destination = root_dir / f"noisy_label_kv_{total_samples}.txt"
    destination.write_text("\n".join(selected) + "\n")
    return destination


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root_dir", type=Path, help="Clothing1M dataset directory")
    parser.add_argument("--samples-per-class", type=int, default=3000)
    args = parser.parse_args()
    output = sample_labels(args.root_dir, args.samples_per_class)
    print(output)


if __name__ == "__main__":
    main()
