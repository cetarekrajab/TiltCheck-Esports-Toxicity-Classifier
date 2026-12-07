import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import MODELS_DIR, JIGSAW_BASE_LABELS, HARMFUL_LABELS
import joblib


def main():
    # Register a prediction-time ensemble; this script does not train on merged datasets.
    components = {
        "jigsaw": MODELS_DIR / "tfidf_jigsaw" / "model.joblib",
        "tiltcheck": MODELS_DIR / "tfidf_tiltcheck" / "model.joblib",
    }
    missing = [str(path) for path in components.values() if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Cannot build the TF-IDF ensemble because component model(s) are missing:\n"
            + "\n".join(missing)
            + "\nTrain them separately with scripts 03 and 04; no merged-data training is used."
        )

    expected_labels = {
        "jigsaw": set(JIGSAW_BASE_LABELS),
        "tiltcheck": {"tilt", "griefing"},
    }
    for name, path in components.items():
        bundle = joblib.load(path)
        if bundle.get("schema_version") != 2 or set(bundle.get("labels", [])) != expected_labels[name]:
            raise RuntimeError(
                f"{path} is not a compatible schema-v2 component model. "
                "Retrain it with the corrected scripts before creating the ensemble."
            )

    output_dir = MODELS_DIR / "tfidf_ensemble"
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "name": "tfidf_ensemble",
        "type": "prediction_time_ensemble",
        "components": {name: str(path.relative_to(MODELS_DIR)) for name, path in components.items()},
        "jigsaw_labels": JIGSAW_BASE_LABELS,
        "tiltcheck_labels": ["tilt", "griefing"],
        "combined_labels": JIGSAW_BASE_LABELS + ["tilt", "griefing", "clean"],
        "harmful_labels": HARMFUL_LABELS,
        "combination_rule": "clean is applied only in final combined prediction (derive_clean in common.py): clean=1 iff all eight harmful predictions are 0; otherwise clean=0.",
        "clean_score": "1 - strongest harmful signal measured against each label's tuned threshold; above 0.5 exactly when clean=1.",
        "training_performed": False,
    }
    manifest_path = output_dir / "ensemble.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("TF-IDF ensemble is ready. No model was retrained.")
    print(f"Manifest: {manifest_path}")
    print("Predict with: python scripts/09_predict_tfidf.py --model ensemble --text \"example message\"")


if __name__ == "__main__":
    main()
