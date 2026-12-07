import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import MODELS_DIR, JIGSAW_BASE_LABELS, HARMFUL_LABELS


def main():
    # Register a prediction-time BERT ensemble; this script does not fine-tune on merged datasets.
    components = {
        "jigsaw": MODELS_DIR / "bert_jigsaw" / "metadata.json",
        "tiltcheck": MODELS_DIR / "bert_tiltcheck" / "metadata.json",
    }
    missing = [str(path) for path in components.values() if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Cannot build the BERT ensemble because component model(s) are missing:\n"
            + "\n".join(missing)
            + "\nTrain them separately with scripts 05 and 06; no merged-data training is used."
        )

    expected_labels = {
        "jigsaw": set(JIGSAW_BASE_LABELS),
        "tiltcheck": {"tilt", "griefing"},
    }
    for name, path in components.items():
        metadata = json.loads(path.read_text(encoding="utf-8"))
        model_dir = path.parent
        has_weights = (model_dir / "model.safetensors").is_file() or (model_dir / "pytorch_model.bin").is_file()
        if (
            metadata.get("schema_version") != 2
            or set(metadata.get("labels", [])) != expected_labels[name]
            or metadata.get("best_epoch") != 1
            or not (model_dir / "config.json").is_file()
            or not has_weights
            or not (model_dir / "tokenizer.json").is_file()
        ):
            raise RuntimeError(
                f"{model_dir} is not a complete compatible schema-v2 BERT component. "
                "Retrain it with the corrected one-epoch BERT scripts before creating the ensemble."
            )

    settings = {}
    for name, path in components.items():
        metadata = json.loads(path.read_text(encoding="utf-8"))
        settings[name] = {key: metadata.get(key) for key in ("best_epoch", "batch_size", "learning_rate", "max_length", "mixed_precision")}

    output_dir = MODELS_DIR / "bert_ensemble"
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "name": "bert_ensemble",
        "type": "prediction_time_ensemble",
        "components": {name: str(path.parent.relative_to(MODELS_DIR)) for name, path in components.items()},
        "jigsaw_labels": JIGSAW_BASE_LABELS,
        "tiltcheck_labels": ["tilt", "griefing"],
        "combined_labels": JIGSAW_BASE_LABELS + ["tilt", "griefing", "clean"],
        "harmful_labels": HARMFUL_LABELS,
        "combination_rule": "clean is applied only in final combined prediction (derive_clean in common.py): clean=1 iff all eight harmful predictions are 0; otherwise clean=0.",
        "clean_score": "1 - strongest harmful signal measured against each label's tuned threshold; above 0.5 exactly when clean=1.",
        "component_training_settings": settings,
        "training_performed": False,
    }
    manifest_path = output_dir / "ensemble.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("BERT ensemble is ready. No model was retrained.")
    print(f"Manifest: {manifest_path}")
    print("Predict with: python scripts/10_predict_bert.py --model ensemble --text \"example message\"")


if __name__ == "__main__":
    main()
