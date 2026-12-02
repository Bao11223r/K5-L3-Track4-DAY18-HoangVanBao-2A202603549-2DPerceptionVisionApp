"""Measure a frozen KitCheck checkpoint on the test sources."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
from pathlib import Path

from PIL import Image

from .app import COMPLETE_COUNTS, assess_board, render_assessment
from .dataset import CLASSES, DATA_DIR, ROOT
from .model import load_model


def test_boards(manifest: Path):
    """Check source ownership and yield only the test rows."""
    with manifest.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    source_splits = defaultdict(set)
    for row in rows:
        source_splits[row["source"]].add(row["split"])
    overlapping = [source for source, splits in source_splits.items() if len(splits) != 1]
    if overlapping:
        raise ValueError(f"Sources shared between splits: {', '.join(sorted(overlapping))}")
    selected = [row for row in rows if row["split"] == "test"]
    if not selected:
        raise ValueError("The manifest contains no test boards.")
    if len({row["image"] for row in rows}) != len(rows):
        raise ValueError("An image path appears more than once in the manifest.")
    return selected


def confusion_table(confusion: Counter, columns: tuple[str, ...]) -> list[str]:
    lines = [f"{'actual/pred':<12}" + "".join(f"{name:>10}" for name in columns)]
    for actual in CLASSES:
        counts = "".join(f"{confusion[actual, label]:>10}" for label in columns)
        lines.append(f"{actual:<12}{counts}")
    return lines


def evaluate(manifest: Path, checkpoint: Path, metrics: Path, predictions: Path,
             error_dir: Path | None) -> str:
    boards = test_boards(manifest)
    model = load_model(checkpoint)
    raw_confusion = Counter()
    operating_confusion = Counter()
    board_confusion = Counter()
    source_confusion = defaultdict(Counter)
    prediction_rows = []

    for row in boards:
        expected = tuple(row[f"slot{index}"] for index in range(1, 7))
        if set(expected).difference(CLASSES):
            raise ValueError(f"Unknown class in {row['image']}: {expected}")
        expected_counts = tuple(expected.count(name) for name in CLASSES)
        expected_decision = "complete" if expected_counts == COMPLETE_COUNTS else "incomplete"

        with Image.open(ROOT / row["image"]) as source_image:
            image = source_image.convert("RGB")
        assessment = assess_board(model.predict_board(image), model.threshold)
        board_confusion[expected_decision, assessment.decision] += 1
        source_confusion[row["source"]][expected_decision, assessment.decision] += 1

        for slot, (actual, raw, accepted, confidence) in enumerate(zip(
            expected, assessment.predictions, assessment.accepted, assessment.confidence, strict=True
        ), start=1):
            result = accepted if accepted is not None else "review"
            raw_confusion[actual, raw] += 1
            operating_confusion[actual, result] += 1
            prediction_rows.append((row["source"], row["image"], slot, actual, raw, result,
                                    f"{confidence:.6f}", expected_decision, assessment.decision))

        if error_dir and (assessment.decision != expected_decision or assessment.predictions != expected):
            path = error_dir / row["source"] / f"{Path(row['image']).stem}.png"
            path.parent.mkdir(parents=True, exist_ok=True)
            render_assessment(image, assessment, model.threshold, Path(row["image"]).name).save(path)

    board_total = len(boards)
    slot_total = len(prediction_rows)
    true_approvals = board_confusion["complete", "complete"]
    correct_blocks = board_confusion["incomplete", "incomplete"]
    false_approvals = board_confusion["incomplete", "complete"]
    true_incomplete = sum(board_confusion["incomplete", outcome]
                          for outcome in ("complete", "incomplete", "review"))
    reviewed_boards = sum(board_confusion[actual, "review"] for actual in ("complete", "incomplete"))
    raw_correct = sum(raw_confusion[label, label] for label in CLASSES)
    accepted_correct = sum(operating_confusion[label, label] for label in CLASSES)
    reviewed_slots = sum(operating_confusion[label, "review"] for label in CLASSES)
    accepted_slots = slot_total - reviewed_slots
    accepted_accuracy = f"{accepted_correct / accepted_slots:.6f}" if accepted_slots else "undefined"

    lines = [
        "KitCheck | held-out test",
        f"Checkpoint SHA-256: {sha256(checkpoint.read_bytes()).hexdigest()}",
        f"Manifest SHA-256: {sha256(manifest.read_bytes()).hexdigest()}",
        f"Threshold: {model.threshold:.6f}",
        f"Sources: {', '.join(sorted(source_confusion))}",
        f"Boards: {board_total} | Slots: {slot_total}",
        f"Kit decision accuracy (review is a deferral): "
        f"{(true_approvals + correct_blocks) / board_total:.6f} "
        f"({true_approvals + correct_blocks}/{board_total})",
        f"False approvals: {false_approvals}/{true_incomplete} incomplete boards",
        f"Manual review: {reviewed_boards}/{board_total} boards, {reviewed_slots}/{slot_total} slots",
        f"Slot argmax accuracy: {raw_correct / slot_total:.6f} ({raw_correct}/{slot_total})",
        f"Slot coverage: {accepted_slots / slot_total:.6f} ({accepted_slots}/{slot_total})",
        f"Accuracy among accepted slots: {accepted_accuracy} ({accepted_correct}/{accepted_slots})",
        "",
        "Kit decisions (actual rows, app columns)",
        f"{'actual/app':<12}{'complete':>12}{'incomplete':>12}{'review':>12}",
    ]
    for actual in ("complete", "incomplete"):
        counts = "".join(f"{board_confusion[actual, status]:>12}"
                         for status in ("complete", "incomplete", "review"))
        lines.append(f"{actual:<12}{counts}")
    lines.extend(("", "Slot argmax confusion", *confusion_table(raw_confusion, CLASSES), "",
                  "Slot confusion at threshold", *confusion_table(operating_confusion, (*CLASSES, "review")),
                  "", "Per-source kit decisions"))
    for source, counts in sorted(source_confusion.items()):
        exact = counts["complete", "complete"] + counts["incomplete", "incomplete"]
        review = counts["complete", "review"] + counts["incomplete", "review"]
        lines.append(f"{source}: {exact}/{sum(counts.values())} exact | "
                     f"{counts['incomplete', 'complete']} false approvals | {review} reviews")
    summary = "\n".join(lines) + "\n"
    metrics.parent.mkdir(parents=True, exist_ok=True)
    metrics.write_text(summary, encoding="utf-8")
    predictions.parent.mkdir(parents=True, exist_ok=True)
    with predictions.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("source", "image", "slot", "actual", "argmax", "app_slot", "confidence",
                         "actual_kit", "app_kit"))
        writer.writerows(prediction_rows)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DATA_DIR / "manifest.csv")
    parser.add_argument("--model", type=Path, default=ROOT / "models/final.npz")
    parser.add_argument("--metrics", type=Path, default=ROOT / "docs/test-metrics.txt")
    parser.add_argument("--predictions", type=Path, default=ROOT / "docs/test-predictions.csv")
    parser.add_argument("--error-dir", type=Path, help="Optional directory for annotated error images")
    args = parser.parse_args()
    print(evaluate(args.manifest, args.model, args.metrics, args.predictions, args.error_dir), end="")


if __name__ == "__main__":
    main()
