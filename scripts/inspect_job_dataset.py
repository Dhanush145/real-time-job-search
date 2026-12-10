
import csv
from pathlib import Path
from collections import Counter

DATASET_PATH = Path("data/raw/it_jobs.csv")


def inspect_dataset():

    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATASET_PATH}"
        )

    print("Reading dataset:", DATASET_PATH)

    row_count = 0
    missing_counts = Counter()
    category_counts = Counter()

    with DATASET_PATH.open(
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        reader = csv.DictReader(file)

        print("\n========== COLUMNS ==========")

        print(reader.fieldnames)

        print("\n========== SAMPLE RECORDS ==========")

        for row in reader:

            row_count += 1

            for key, value in row.items():
                if not value or not value.strip():
                    missing_counts[key] += 1

            category = row.get("source_job_category", "").strip()
            if category:
                category_counts[category] += 1

            if row_count <= 3:
                print(f"\nRECORD {row_count}")

                for key, value in row.items():
                    preview = (value or "")[:250]
                    print(f"{key}: {preview}")

    print("\n========== DATASET SUMMARY ==========")

    print("Total records:", row_count)

    print("\nMissing values:")

    for column, count in missing_counts.most_common():
        print(f"{column}: {count} ({count / row_count * 100:.2f}%)")

    print("\nTop 15 job categories:")

    for category, count in category_counts.most_common(15):
        print(f"{category}: {count}")

    print("\nDataset inspection completed.")


if __name__ == "__main__":
    inspect_dataset()
