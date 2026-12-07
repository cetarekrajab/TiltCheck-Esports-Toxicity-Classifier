from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from common import (
    COMBINED_LABELS,
    HARMFUL_LABELS,
    JIGSAW_BASE_LABELS,
    MODELS_DIR,
    _positive_probability,
    derive_clean,
)


def _threshold_map(labels: list[str], thresholds) -> dict[str, float]:
    return {label: float(thresholds[index]) for index, label in enumerate(labels)}


def _threshold_centered(probability: float, threshold: float) -> float:
    # Monotonic rescale so each label's tuned threshold sits at 0.5 (0 stays 0, 1 stays 1).
    threshold = min(max(float(threshold), 1e-6), 1.0 - 1e-6)
    probability = float(np.clip(probability, 0.0, 1.0))
    if probability < threshold:
        return probability / (2.0 * threshold)
    return 1.0 - (1.0 - probability) / (2.0 * (1.0 - threshold))


def _combine_label_probabilities(
    jigsaw_labels: list[str],
    jigsaw_probabilities: np.ndarray,
    jigsaw_thresholds,
    tilt_labels: list[str],
    tilt_probabilities: np.ndarray,
    tilt_thresholds,
) -> pd.DataFrame:
    # Keep each model responsible only for the labels it was trained to predict.
    jigsaw_prob_map = {
        label: float(jigsaw_probabilities[index])
        for index, label in enumerate(jigsaw_labels)
    }
    tilt_prob_map = {
        label: float(tilt_probabilities[index])
        for index, label in enumerate(tilt_labels)
    }
    jigsaw_threshold_map = _threshold_map(jigsaw_labels, jigsaw_thresholds)
    tilt_threshold_map = _threshold_map(tilt_labels, tilt_thresholds)

    probs: dict[str, float] = {}
    preds: dict[str, int] = {}

    for label in JIGSAW_BASE_LABELS:
        if label not in jigsaw_prob_map:
            raise ValueError(f"Jigsaw model does not contain required label '{label}'.")
        probs[label] = jigsaw_prob_map[label]
        preds[label] = int(probs[label] >= jigsaw_threshold_map.get(label, 0.5))

    for label in ("tilt", "griefing"):
        if label not in tilt_prob_map:
            raise ValueError(f"TiltCheck model does not contain required label '{label}'.")
        probs[label] = tilt_prob_map[label]
        preds[label] = int(probs[label] >= tilt_threshold_map.get(label, 0.5))

    # Final clean rule on all eight original labels combined: clean=1 only if every harmful prediction is 0.
    preds["clean"] = int(derive_clean([[preds[label] for label in HARMFUL_LABELS]])[0])

    # Clean score = 1 - strongest harmful signal, measured against each label's own tuned threshold.
    # Result: clean score > 0.5 exactly when the rule above gives clean=1, so score and prediction never disagree.
    thresholds_by_label = {**jigsaw_threshold_map, **tilt_threshold_map}
    strongest = max(_threshold_centered(probs[label], thresholds_by_label.get(label, 0.5)) for label in HARMFUL_LABELS)
    probs["clean"] = float(1.0 - strongest)

    return pd.DataFrame(
        {
            "label": COMBINED_LABELS,
            "probability": [probs[label] for label in COMBINED_LABELS],
            "predicted": [preds[label] for label in COMBINED_LABELS],
        }
    )


def format_verdict(result: pd.DataFrame) -> str:
    # One-line summary of the final combined prediction (empty for single-component outputs, which have no clean).
    predicted = result.set_index("label")["predicted"]
    if "clean" not in predicted.index:
        return ""
    if int(predicted["clean"]) == 1:
        return "Final: clean (no harmful label fired)"
    flagged = [label for label in HARMFUL_LABELS if int(predicted.get(label, 0)) == 1]
    return "Final: not clean - flagged: " + ", ".join(flagged)


@lru_cache(maxsize=2)
def _load_tfidf_bundle(model_name: str):
    import joblib

    path = MODELS_DIR / model_name / "model.joblib"
    if not path.exists():
        raise FileNotFoundError(
            f"Required TF-IDF component model is missing: {path}. "
            "Train the two component models first (scripts 03 and 04)."
        )
    bundle = joblib.load(path)
    if bundle.get("schema_version") != 2:
        raise RuntimeError(
            f"Component model {path} uses an old label schema. Re-run preparation and retrain this model."
        )
    expected = set(JIGSAW_BASE_LABELS) if model_name == "tfidf_jigsaw" else {"tilt", "griefing"}
    if set(bundle.get("labels", [])) != expected:
        raise ValueError(
            f"Unexpected labels in {path}: {bundle.get('labels')}; expected {sorted(expected)}."
        )
    return bundle


def tfidf_ensemble_predict_text(text: str) -> pd.DataFrame:
    # Fuse probabilities from separately trained TF-IDF models without fitting on merged data.
    jigsaw = _load_tfidf_bundle("tfidf_jigsaw")
    tiltcheck = _load_tfidf_bundle("tfidf_tiltcheck")

    jigsaw_matrix = jigsaw["vectorizer"].transform([text])
    tiltcheck_matrix = tiltcheck["vectorizer"].transform([text])

    jigsaw_labels = list(jigsaw["labels"])
    tilt_labels = list(tiltcheck["labels"])
    jigsaw_probabilities = np.asarray(
        [_positive_probability(jigsaw["estimators"][label], jigsaw_matrix)[0] for label in jigsaw_labels],
        dtype=float,
    )
    tilt_probabilities = np.asarray(
        [_positive_probability(tiltcheck["estimators"][label], tiltcheck_matrix)[0] for label in tilt_labels],
        dtype=float,
    )

    return _combine_label_probabilities(
        jigsaw_labels,
        jigsaw_probabilities,
        jigsaw["thresholds"],
        tilt_labels,
        tilt_probabilities,
        tiltcheck["thresholds"],
    )


@lru_cache(maxsize=1)
def _load_bert_components():
    # Cache both fine-tuned components so interactive prediction does not reload weights every message.
    try:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError("Install PyTorch and transformers from requirements.txt to use BERT.") from exc

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    components = {}
    for model_name in ("bert_jigsaw", "bert_tiltcheck"):
        model_dir = MODELS_DIR / model_name
        metadata_path = model_dir / "metadata.json"
        if not metadata_path.exists():
            raise FileNotFoundError(
                f"Required BERT component is missing: {metadata_path}. "
                "Train both separate BERT models first (scripts 05 and 06)."
            )
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata.get("schema_version") != 2:
            raise RuntimeError(
                f"BERT component {model_dir} uses an old label schema. Retrain it before ensembling."
            )
        expected = set(JIGSAW_BASE_LABELS) if model_name == "bert_jigsaw" else {"tilt", "griefing"}
        has_weights = (model_dir / "model.safetensors").is_file() or (model_dir / "pytorch_model.bin").is_file()
        if set(metadata.get("labels", [])) != expected:
            raise ValueError(
                f"Unexpected labels in {metadata_path}: {metadata.get('labels')}; expected {sorted(expected)}."
            )
        if not (model_dir / "config.json").is_file() or not has_weights or not (model_dir / "tokenizer.json").is_file():
            raise FileNotFoundError(f"BERT checkpoint is incomplete in {model_dir}; retrain that component model.")
        tokenizer = AutoTokenizer.from_pretrained(model_dir)
        model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(device).eval()
        components[model_name] = {
            "tokenizer": tokenizer,
            "model": model,
            "metadata": metadata,
            "device": device,
        }
    return components


def bert_ensemble_predict_text(text: str) -> pd.DataFrame:
    # Infer with both independently fine-tuned BERT models, then reconcile their label outputs.
    import torch

    components = _load_bert_components()
    outputs = {}
    for model_name in ("bert_jigsaw", "bert_tiltcheck"):
        component = components[model_name]
        metadata = component["metadata"]
        tokenizer = component["tokenizer"]
        model = component["model"]
        device = component["device"]
        encoded = tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=int(metadata.get("max_length", 128)),
        )
        encoded = {key: value.to(device) for key, value in encoded.items()}
        with torch.no_grad():
            probabilities = torch.sigmoid(model(**encoded).logits)[0].detach().cpu().numpy()
        outputs[model_name] = (list(metadata["labels"]), probabilities, metadata["thresholds"])

    jigsaw_labels, jigsaw_probabilities, jigsaw_thresholds = outputs["bert_jigsaw"]
    tilt_labels, tilt_probabilities, tilt_thresholds = outputs["bert_tiltcheck"]
    return _combine_label_probabilities(
        jigsaw_labels,
        jigsaw_probabilities,
        jigsaw_thresholds,
        tilt_labels,
        tilt_probabilities,
        tilt_thresholds,
    )
