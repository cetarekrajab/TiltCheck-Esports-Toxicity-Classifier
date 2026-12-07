import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import JIGSAW_BASE_LABELS, PROCESSED_DIR, train_tfidf


def main():
    parser = argparse.ArgumentParser(
        description="Train the Jigsaw TF-IDF multilabel classifier."
    )
    parser.add_argument(
        "--max-features", type=int, default=50000,
        help="Maximum TF-IDF vocabulary size (default: 50000 for manageable RAM use).",
    )
    parser.add_argument(
        "--max-rows", type=int, default=None,
        help="Optional quick-test cap applied to each split; omit for full training.",
    )
    args = parser.parse_args()

    required = [
        PROCESSED_DIR / "jigsaw_train.csv",
        PROCESSED_DIR / "jigsaw_validation.csv",
        PROCESSED_DIR / "jigsaw_test.csv",
    ]
    missing = [path for path in required if not path.is_file()]
    if missing:
        print("Jigsaw training has not started because prepared split files are missing:", file=sys.stderr)
        for path in missing:
            print(f"  - {path}", file=sys.stderr)
        print("First place your labelled CSV at data/jigsaw/train.csv, then run:", file=sys.stderr)
        print("  python scripts/02_prepare_data.py", file=sys.stderr)
        raise SystemExit(2)

    print("Starting script 03: TF-IDF model for Jigsaw labels.", flush=True)
    train_tfidf(
        "jigsaw", JIGSAW_BASE_LABELS, "tfidf_jigsaw",
        max_features=args.max_features,
        max_rows=args.max_rows,
    )
    print("Script 03 finished successfully.", flush=True)


if __name__ == "__main__":
    main()
