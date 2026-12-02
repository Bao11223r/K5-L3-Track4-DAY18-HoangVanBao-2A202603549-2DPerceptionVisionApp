"""Fit slot classifiers on train and select the board decision on validation."""

import argparse
import csv
import json
from dataclasses import dataclass, replace
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image

from .app import COMPLETE_COUNTS, assess_board
from .dataset import CELL_BOXES, CLASSES, DATA_DIR, ROOT
from .model import FEATURE_SETS, GRAY_FEATURES, HOG_FEATURES, MODEL_PATH, SlotClassifier, board_features, softmax, standardize

LOG_PATH = ROOT / "docs" / "train-log.csv"
VALIDATION_PATH = ROOT / "docs" / "validation.json"
LABEL_COLUMNS = tuple(f"slot{index + 1}" for index in range(len(CELL_BOXES)))
EPOCHS = 120
LEARNING_RATE = 0.01
L2 = 0.002
LOG_INTERVAL = 10
THRESHOLDS = (0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95)
SELECTION_RULE = (
    "Minimize false approvals, then twice false rejections plus reviews. "
    "Ties favor higher raw slot accuracy, lower slot cross-entropy, and higher threshold."
)


@dataclass(frozen=True)
class Split:
    features: np.ndarray
    labels: np.ndarray
    sources: tuple[str, ...]


def load_training_splits() -> dict[str, Split]:
    rows = {"train": [], "val": []}
    with (DATA_DIR / "manifest.csv").open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["split"] in rows:
                rows[row["split"]].append(row)
    sources = {name: {row["source"] for row in split} for name, split in rows.items()}
    if not rows["train"] or not rows["val"] or sources["train"] & sources["val"]:
        raise ValueError("Expected nonempty train and val splits with separate source groups.")

    splits = {}
    for name, split in rows.items():
        features = []
        labels = []
        for row in split:
            with Image.open(ROOT / row["image"]) as image:
                features.append(board_features(image, FEATURE_SETS[-1]))
            labels.append([CLASSES.index(row[column]) for column in LABEL_COLUMNS])
        splits[name] = Split(np.stack(features), np.asarray(labels), tuple(sorted(sources[name])))
    return splits


def slot_metrics(probabilities: np.ndarray, labels: np.ndarray) -> tuple[float, float]:
    assigned = np.take_along_axis(probabilities, labels[..., None], axis=-1).squeeze(axis=-1)
    loss = -np.log(np.maximum(assigned, 1e-12)).mean()
    accuracy = (probabilities.argmax(axis=-1) == labels).mean()
    return float(loss), float(accuracy)


def fit_classifier(
    feature_set: str, train: np.ndarray, train_labels: np.ndarray,
    validation: np.ndarray, val_labels: np.ndarray,
) -> tuple[SlotClassifier, list[dict]]:
    flat_train = train.reshape(-1, train.shape[-1])
    targets = np.eye(len(CLASSES), dtype=np.float32)[train_labels.ravel()]
    targets = np.repeat(targets, train.shape[-2], axis=0)
    mean = flat_train.mean(axis=0)
    scale = np.maximum(flat_train.std(axis=0), 0.02)
    inputs = standardize(flat_train, mean, scale)
    inputs = np.column_stack((inputs, np.ones(len(inputs), dtype=np.float32)))
    params = np.zeros((inputs.shape[-1], len(CLASSES)), dtype=np.float32)
    first_moment = np.zeros_like(params)
    second_moment = np.zeros_like(params)
    history = []
    for epoch in range(1, EPOCHS + 1):
        delta = softmax(inputs @ params) - targets
        gradient = (inputs.T @ delta) / len(inputs)
        gradient[:-1] += L2 * params[:-1]

        # Adam with fixed initial parameters and full-batch gradients.
        first_moment = 0.9 * first_moment + 0.1 * gradient
        second_moment = 0.999 * second_moment + 0.001 * gradient ** 2
        estimate = first_moment / (1 - 0.9 ** epoch)
        variance = second_moment / (1 - 0.999 ** epoch)
        params -= LEARNING_RATE * estimate / (np.sqrt(variance) + 1e-8)

        if epoch == 1 or epoch % LOG_INTERVAL == 0 or epoch == EPOCHS:
            model = SlotClassifier(feature_set, mean, scale, params[:-1], params[-1], 0.0)
            train_loss, train_accuracy = slot_metrics(model.predict_features(train), train_labels)
            val_loss, val_accuracy = slot_metrics(model.predict_features(validation), val_labels)
            history.append({
                "feature_set": feature_set, "epoch": epoch,
                "train_loss": train_loss, "train_accuracy": train_accuracy,
                "val_loss": val_loss, "val_accuracy": val_accuracy,
            })
    return SlotClassifier(feature_set, mean, scale, params[:-1], params[-1], 0.0), history


def validation_result(model: SlotClassifier, features: np.ndarray, labels: np.ndarray) -> dict:
    probabilities = model.predict_features(features)
    loss, accuracy = slot_metrics(probabilities, labels)
    complete = [tuple(np.bincount(row, minlength=len(CLASSES))) == COMPLETE_COUNTS for row in labels]
    ranking = []
    for threshold in THRESHOLDS:
        decisions = [assess_board(board, threshold).decision for board in probabilities]
        false_approvals = sum(decision == "complete" and not truth for decision, truth in zip(decisions, complete))
        false_rejections = sum(decision == "incomplete" and truth for decision, truth in zip(decisions, complete))
        reviews = decisions.count("review")
        ranking.append({
            "feature_set": model.feature_set,
            "threshold": threshold,
            "slot_accuracy": accuracy,
            "slot_cross_entropy": loss,
            "false_approvals": false_approvals,
            "false_rejections": false_rejections,
            "reviews": reviews,
            "correct_automatic": len(labels) - reviews - false_approvals - false_rejections,
            "correct_approvals": decisions.count("complete") - false_approvals,
        })
    return {"feature_set": model.feature_set, "features_per_slot_rotation": model.mean.size, "thresholds": ranking}


def selection_key(candidate: dict) -> tuple:
    return (
        candidate["false_approvals"],
        2 * candidate["false_rejections"] + candidate["reviews"],
        -candidate["slot_accuracy"],
        candidate["slot_cross_entropy"],
        -candidate["threshold"],
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=MODEL_PATH)
    parser.add_argument("--log", type=Path, default=LOG_PATH)
    parser.add_argument("--validation", type=Path, default=VALIDATION_PATH)
    args = parser.parse_args()

    started = perf_counter()
    splits = load_training_splits()
    train, val = splits["train"], splits["val"]
    models, logs, results = {}, [], []
    columns = {
        "gray": slice(GRAY_FEATURES),
        "shape": slice(GRAY_FEATURES + HOG_FEATURES, None),
        "gray_hog_shape": slice(None),
    }
    for feature_set in FEATURE_SETS:
        train_data = train.features[..., columns[feature_set]]
        val_data = val.features[..., columns[feature_set]]
        model, history = fit_classifier(feature_set, train_data, train.labels, val_data, val.labels)
        models[feature_set] = model
        logs.extend(history)
        results.append(validation_result(model, val_data, val.labels))

    chosen = min((row for result in results for row in result["thresholds"]), key=selection_key)
    model = replace(models[chosen["feature_set"]], threshold=chosen["threshold"])
    validation_info = {
        "training": {"epochs": EPOCHS, "learning_rate": LEARNING_RATE, "l2": L2,
                     "elapsed_seconds": round(perf_counter() - started, 2)},
        "splits": {name: {"boards": len(split.labels), "sources": split.sources} for name, split in splits.items()},
        "selection_rule": SELECTION_RULE,
        "chosen": chosen,
        "candidates": results,
    }
    for path in (args.model, args.log, args.validation):
        path.parent.mkdir(parents=True, exist_ok=True)
    with args.model.open("wb") as stream:
        np.savez_compressed(stream, feature_set=model.feature_set, classes=CLASSES, mean=model.mean,
                            scale=model.scale, weights=model.weights, bias=model.bias, threshold=model.threshold,
                            epochs=EPOCHS, learning_rate=LEARNING_RATE, l2=L2)
    with args.log.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(logs[0]))
        writer.writeheader()
        writer.writerows(logs)
    args.validation.write_text(json.dumps(validation_info, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(chosen, indent=2))
    print(f"Wrote {args.model}, {args.log} and {args.validation}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
