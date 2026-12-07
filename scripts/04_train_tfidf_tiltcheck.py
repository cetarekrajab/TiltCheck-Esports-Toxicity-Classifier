import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import PROCESSED_DIR, TILTCHECK_MODEL_LABELS, train_tfidf


def main():
    # Trains only tilt and griefing; clean is never trained and is derived in the final combined prediction.
    parser = argparse.ArgumentParser(description="Train the TiltCheck TF-IDF classifier (tilt, griefing).")
    parser.add_argument(
        "--max-features", type=int, default=150000,
        help="Maximum TF-IDF vocabulary size (default: 150000).",
    )
    parser.add_argument(
        "--max-rows", type=int, default=None,
        help="Optional quick-test cap applied to each split; omit for full training.",
    )
    args = parser.parse_args()

    missing = [
        PROCESSED_DIR / f"extracted_{split}.csv" for split in ("train", "validation", "test")
        if not (PROCESSED_DIR / f"extracted_{split}.csv").is_file()
    ]
    if missing:
        print("TiltCheck training has not started because prepared split files are missing:", file=sys.stderr)
        for path in missing:
            print(f"  - {path}", file=sys.stderr)
        print("Run first: python scripts/02_prepare_data.py", file=sys.stderr)
        raise SystemExit(2)

    train_tfidf(
        "extracted", TILTCHECK_MODEL_LABELS, "tfidf_tiltcheck",
        max_features=args.max_features, max_rows=args.max_rows,
    )


if __name__ == "__main__":
    main()
