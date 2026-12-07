from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (
    JIGSAW_BASE_LABELS, MODELS_DIR, ensure_dirs, label_array, load_split, tune_thresholds,
    write_evaluation,
)


def _load_torch():
    try:
        import torch
        import torch.nn.functional as F
        from torch.utils.data import Dataset, DataLoader
        from transformers import AutoTokenizer, AutoModelForSequenceClassification
    except ImportError as exc:
        raise ImportError("Install dependencies with: pip install -r requirements.txt") from exc
    return torch, F, Dataset, DataLoader, AutoTokenizer, AutoModelForSequenceClassification


def _tokenize_all(tokenizer, texts: list[str], max_length: int, chunk: int = 20000) -> list[list[int]]:
    # Tokenize each split once with the fast tokenizer, instead of tokenizing row by row inside the training loop.
    ids: list[list[int]] = []
    for start in range(0, len(texts), chunk):
        encoded = tokenizer(
            texts[start:start + chunk], truncation=True, max_length=max_length, padding=False,
            return_attention_mask=False, return_token_type_ids=False,
        )
        ids.extend(encoded["input_ids"])
    return ids


def _length_bucketed_batches(lengths, batch_size: int, rng=None, pool_factor: int = 50) -> list[np.ndarray]:
    # Group similar-length texts so padding (wasted compute) stays small.
    # Training (rng given): shuffle, sort inside pools of batch_size*pool_factor, cut batches, shuffle batch order.
    # Evaluation (rng=None): one global sort by length; callers map outputs back through the indices.
    lengths = np.asarray(lengths)
    count = len(lengths)
    if rng is None:
        order = np.argsort(lengths, kind="stable")
        return [order[i:i + batch_size] for i in range(0, count, batch_size)]
    permutation = rng.permutation(count)
    pool = batch_size * pool_factor
    batches: list[np.ndarray] = []
    for start in range(0, count, pool):
        chunk = permutation[start:start + pool]
        chunk = chunk[np.argsort(lengths[chunk], kind="stable")]
        batches.extend(chunk[i:i + batch_size] for i in range(0, len(chunk), batch_size))
    return [batches[i] for i in rng.permutation(len(batches))]


def _pad_batch(token_ids: list[list[int]], indices, pad_id: int) -> tuple[np.ndarray, np.ndarray]:
    longest = max(len(token_ids[i]) for i in indices)
    input_ids = np.full((len(indices), longest), pad_id, dtype=np.int64)
    attention = np.zeros((len(indices), longest), dtype=np.int64)
    for row, index in enumerate(indices):
        sequence = token_ids[index]
        input_ids[row, :len(sequence)] = sequence
        attention[row, :len(sequence)] = 1
    return input_ids, attention


def _warmup_linear_decay(step: int, total_steps: int, warmup_steps: int) -> float:
    # Learning-rate multiplier: short linear warm-up, then linear decay to zero (matters most for a single epoch).
    if step < warmup_steps:
        return (step + 1) / warmup_steps
    return max(0.0, (total_steps - step) / max(1, total_steps - warmup_steps))


def train_bert(
    dataset: str,
    labels: list[str],
    run_name: str,
    epochs: int = 1,
    batch_size: int = 32,
    max_length: int = 128,
    model_name: str = "bert-base-uncased",
    learning_rate: float = 3e-5,
    limit: int | None = None,
) -> None:
    torch, F, _Dataset, _DataLoader, AutoTokenizer, AutoModelForSequenceClassification = _load_torch()
    ensure_dirs()
    frames = {split: load_split(dataset, split) for split in ("train", "validation", "test")}
    if limit:
        frames = {name: frame.sample(n=min(limit, len(frame)), random_state=42).reset_index(drop=True) for name, frame in frames.items()}
    print("Loaded train/validation/test CSVs.", flush=True)
    y = {name: label_array(frames[name], labels) for name in ("train", "validation", "test")}
    y_train, y_val, y_test = y["train"], y["validation"], y["test"]
    # NaN means "label not observed"; those cells are masked out of the loss.
    values = {name: np.nan_to_num(array, nan=0.0).astype(np.float32) for name, array in y.items()}
    masks = {name: np.isfinite(array).astype(np.float32) for name, array in y.items()}

    print(f"Loading tokenizer for {model_name}...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    print("Tokenizing every split once...", flush=True)
    started_tokenizing = time.perf_counter()
    token_ids = {
        name: _tokenize_all(tokenizer, frames[name]["text"].fillna("").astype(str).tolist(), max_length)
        for name in ("train", "validation", "test")
    }
    lengths = {name: np.fromiter((len(item) for item in ids), dtype=np.int64) for name, ids in token_ids.items()}
    print(f"Tokenized in {time.perf_counter() - started_tokenizing:.1f}s; mean tokens/text (train)={lengths['train'].mean():.1f}", flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_cuda = device.type == "cuda"
    # bf16 on Ampere or newer GPUs; fp16 with loss scaling on older GPUs; full precision on CPU.
    amp_dtype = torch.bfloat16
    if use_cuda:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        amp_dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    use_scaler = use_cuda and amp_dtype == torch.float16
    try:
        scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    except (AttributeError, TypeError):
        scaler = torch.cuda.amp.GradScaler(enabled=use_scaler)
    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    eval_batch_size = batch_size * 4

    steps_per_epoch = int(np.ceil(len(frames["train"]) / batch_size))
    total_steps = max(1, steps_per_epoch * epochs)
    warmup_steps = max(1, int(0.06 * total_steps))
    print(f"Dataset sizes: train={len(frames['train']):,}, validation={len(frames['validation']):,}, test={len(frames['test']):,}", flush=True)
    print(f"Configuration: epochs={epochs}, batch_size={batch_size}, max_length={max_length}, lr={learning_rate}, train_batches_per_epoch={steps_per_epoch:,}", flush=True)
    if use_cuda:
        print(f"GPU: {torch.cuda.get_device_name(0)}; mixed precision={str(amp_dtype).replace('torch.', '')}", flush=True)
    else:
        print("GPU not detected; training will run on CPU and may be very slow.", flush=True)
    print(f"Loading {model_name}; device={device}; labels={labels}", flush=True)
    config_labels = {index: label for index, label in enumerate(labels)}
    model_dir = MODELS_DIR / run_name
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name, num_labels=len(labels), problem_type="multi_label_classification",
        id2label=config_labels, label2id={label: index for index, label in config_labels.items()},
    ).to(device)

    no_decay = ("bias", "LayerNorm.weight")
    named = list(model.named_parameters())
    param_groups = [
        {"params": [p for n, p in named if not any(k in n for k in no_decay)], "weight_decay": 0.01},
        {"params": [p for n, p in named if any(k in n for k in no_decay)], "weight_decay": 0.0},
    ]
    try:
        optimizer = torch.optim.AdamW(param_groups, lr=learning_rate, fused=use_cuda and not use_scaler)
    except (RuntimeError, TypeError):
        optimizer = torch.optim.AdamW(param_groups, lr=learning_rate)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: _warmup_linear_decay(step, total_steps, warmup_steps)
    )

    positive_counts = np.nansum((y_train == 1), axis=0)
    negative_counts = np.nansum((y_train == 0), axis=0)
    positive_weights = np.clip(negative_counts / np.maximum(positive_counts, 1), 1.0, 25.0)
    pos_weight = torch.tensor(positive_weights, dtype=torch.float32, device=device)
    print(f"Positive-class weights: {positive_weights.tolist()}", flush=True)

    def compute_loss(logits, target, mask):
        raw = F.binary_cross_entropy_with_logits(logits.float(), target, pos_weight=pos_weight, reduction="none")
        return (raw * mask).sum() / mask.sum().clamp_min(1.0)

    def to_device(split: str, indices):
        input_ids, attention = _pad_batch(token_ids[split], indices, pad_id)
        return (
            torch.from_numpy(input_ids).to(device, non_blocking=True),
            torch.from_numpy(attention).to(device, non_blocking=True),
            torch.from_numpy(values[split][indices]).to(device, non_blocking=True),
            torch.from_numpy(masks[split][indices]).to(device, non_blocking=True),
        )

    def train_one_epoch(epoch: int) -> float:
        model.train()
        batches = _length_bucketed_batches(lengths["train"], batch_size, rng)
        total_batches = len(batches)
        report_every = max(1, min(50, total_batches // 100))
        running_loss = torch.zeros((), device=device)  # stays on the GPU; synced only when printing
        running_values = 0.0
        started = time.perf_counter()
        print(f"Epoch {epoch}/{epochs} - train started ({total_batches:,} batches).", flush=True)
        for step, indices in enumerate(batches, start=1):
            input_ids, attention, target, mask = to_device("train", indices)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_cuda):
                logits = model(input_ids=input_ids, attention_mask=attention).logits
            loss = compute_loss(logits, target, mask)
            if use_scaler:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            scheduler.step()
            count = float(masks["train"][indices].sum())
            running_loss += loss.detach() * count
            running_values += count
            if step == 1 or step % report_every == 0 or step == total_batches:
                elapsed = time.perf_counter() - started
                seconds_per_batch = elapsed / step
                print(
                    f"Epoch {epoch}/{epochs} [train] {step:,}/{total_batches:,} ({100.0 * step / total_batches:.1f}%) "
                    f"- loss={float(running_loss.item()) / max(running_values, 1.0):.5f} "
                    f"- elapsed={elapsed / 60:.1f} min - ETA~{seconds_per_batch * (total_batches - step) / 60:.1f} min",
                    flush=True,
                )
        return float(running_loss.item()) / max(running_values, 1.0)

    @torch.inference_mode()
    def predict_split(split: str) -> tuple[np.ndarray, float]:
        # One pass gives both the probabilities (threshold tuning / metrics) and the loss (checkpoint choice).
        model.eval()
        probabilities = np.zeros((len(token_ids[split]), len(labels)), dtype=np.float32)
        loss_sum = torch.zeros((), device=device)
        value_count = 0.0
        batches = _length_bucketed_batches(lengths[split], eval_batch_size)
        print(f"Predicting {split} ({len(batches):,} batches)...", flush=True)
        for indices in batches:
            input_ids, attention, target, mask = to_device(split, indices)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_cuda):
                logits = model(input_ids=input_ids, attention_mask=attention).logits
            logits = logits.float()
            count = float(masks[split][indices].sum())
            loss_sum += compute_loss(logits, target, mask) * count
            value_count += count
            probabilities[indices] = torch.sigmoid(logits).cpu().numpy()
        return probabilities, float(loss_sum.item()) / max(value_count, 1.0)

    best_validation_loss = float("inf")
    best_epoch = 0
    best_val_prob = None
    print("Setup complete; entering training loop now.", flush=True)
    for epoch in range(1, epochs + 1):
        train_loss = train_one_epoch(epoch)
        val_prob, validation_loss = predict_split("validation")
        print(f"Epoch {epoch}/{epochs} complete - train_loss={train_loss:.5f} - validation_loss={validation_loss:.5f}", flush=True)
        if validation_loss < best_validation_loss:
            best_validation_loss, best_epoch, best_val_prob = validation_loss, epoch, val_prob
            model_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(model_dir)
            tokenizer.save_pretrained(model_dir)

    # With the fixed single epoch the model in memory already is the best checkpoint, so nothing is reloaded.
    if best_epoch != epochs:
        model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(device)
    test_prob, _test_loss = predict_split("test")
    thresholds = tune_thresholds(y_val, best_val_prob, labels)
    write_evaluation(
        f"{run_name}_epoch{best_epoch}", y_test, test_prob, thresholds, labels,
        evaluation_frame=frames["test"],
    )
    (model_dir / "metadata.json").write_text(json.dumps({
        "schema_version": 2,
        "dataset": dataset,
        "model_name": model_name,
        "run_name": run_name,
        "labels": labels,
        "thresholds": thresholds,
        "best_epoch": best_epoch,
        "best_validation_loss": best_validation_loss,
        "max_length": max_length,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "mixed_precision": str(amp_dtype).replace("torch.", "") if use_cuda else "off",
        "clean_rule": "only_applied_by_final_combined_predictor",
    }, indent=2), encoding="utf-8")
    print(f"Saved BERT model and tokenizer: {model_dir}", flush=True)


def bert_predict_text(text: str, model_name: str) -> pd.DataFrame:
    # Return only labels learned by this component; clean is added only by the ensemble predictor.
    torch, _F, _Dataset, _DataLoader, AutoTokenizer, AutoModelForSequenceClassification = _load_torch()
    model_dir = MODELS_DIR / model_name
    metadata_path = model_dir / "metadata.json"
    if not metadata_path.exists():
        raise FileNotFoundError(f"Model not found: {model_dir}. Train it first.")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata.get("schema_version") != 2:
        raise RuntimeError(
            f"Saved model {model_dir} uses an older label schema. Re-run scripts/02_prepare_data.py "
            "and retrain this component model before predicting."
        )

    labels = list(metadata["labels"])
    expected = set(JIGSAW_BASE_LABELS) if model_name.endswith("jigsaw") else {"tilt", "griefing"}
    if set(labels) != expected:
        raise RuntimeError(
            f"Model {model_dir} has incompatible labels {labels}; expected {sorted(expected)}. "
            "Retrain the component before predicting."
        )

    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()
    encoded = tokenizer(text, return_tensors="pt", truncation=True, max_length=int(metadata.get("max_length", 128)))
    encoded = {key: value.to(device) for key, value in encoded.items()}
    with torch.no_grad():
        probabilities = torch.sigmoid(model(**encoded).logits).cpu().numpy()[0]

    thresholds = np.asarray(metadata["thresholds"], dtype=float)
    predicted = (probabilities >= thresholds).astype(int)
    return pd.DataFrame({
        "label": labels,
        "probability": probabilities,
        "predicted": predicted,
    })


def add_training_arguments(parser: argparse.ArgumentParser, fixed_epochs: int | None = 1) -> None:
    # Expose the shared BERT options while enforcing the requested one-epoch setting.
    if fixed_epochs is None:
        parser.add_argument("--epochs", type=int, default=1)
    else:
        parser.add_argument(
            "--epochs", type=int, choices=[fixed_epochs], default=fixed_epochs,
            help=f"Fixed at {fixed_epochs} epoch(s) for this component trainer.",
        )
    parser.add_argument("--batch-size", type=int, default=32, help="Lower to 16 or 8 if the GPU runs out of memory.")
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--model-name", default="bert-base-uncased")
    parser.add_argument("--learning-rate", type=float, default=3e-5)
    parser.add_argument(
        "--limit", type=int, default=None,
        help="Optional random row cap per split for a smoke test; do not use capped runs as final metrics.",
    )
