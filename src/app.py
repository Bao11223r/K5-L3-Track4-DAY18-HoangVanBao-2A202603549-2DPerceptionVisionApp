"""Inspect a hardware kit laid out on a fixed 2-by-3 tray."""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .dataset import CELL_BOXES, CLASSES, IMAGE_SIZE, ROOT

COMPLETE_COUNTS = (1, 2, 1, 2)
DEFAULT_MODEL = ROOT / "models" / "final.npz"
PART_NAMES = {"empty": "Empty slots", "washer": "Washers", "nut": "Nuts", "screw": "Screws"}
STATUS = {
    "complete": ("Kit complete", "The accepted counts match every quantity target.", "#166553", "#e0f1e9"),
    "incomplete": ("Adjust the kit", "Use the quantity differences to adjust the tray and inspect again.", "#9b3930", "#f8e5e0"),
    "review": ("Manual review", "Inspect the marked positions before approving this kit.", "#795117", "#f8ecce"),
}


@dataclass(frozen=True)
class Assessment:
    predictions: tuple[str, ...]
    accepted: tuple[str | None, ...]
    confidence: tuple[float, ...]
    counts: tuple[int, ...]
    missing: tuple[int, ...]
    excess: tuple[int, ...]
    decision: str

    @property
    def complete(self) -> bool:
        return self.decision == "complete"


def assess_board(probabilities: np.ndarray, threshold: float) -> Assessment:
    """Count accepted predictions and compare the tray with the kit recipe."""
    scores = np.asarray(probabilities)
    expected_shape = (len(CELL_BOXES), len(CLASSES))
    if scores.shape != expected_shape:
        raise ValueError(f"Expected probabilities with shape {expected_shape}, received {scores.shape}")
    if not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1)):
        raise ValueError("Model probabilities must be finite and within [0, 1]")
    if not 0 <= threshold <= 1:
        raise ValueError("Model confidence threshold must be within [0, 1]")

    best = scores.argmax(axis=1)
    predictions = tuple(CLASSES[index] for index in best)
    confidence = tuple(float(value) for value in scores[np.arange(len(CELL_BOXES)), best])
    accepted = tuple(label if score >= threshold else None for label, score in zip(predictions, confidence, strict=True))
    counts = tuple(accepted.count(label) for label in CLASSES)
    differences = tuple(actual - target for actual, target in zip(counts, COMPLETE_COUNTS, strict=True))
    missing = tuple(max(-difference, 0) for difference in differences)
    excess = tuple(max(difference, 0) for difference in differences)
    if None in accepted:
        decision = "review"
    elif counts == COMPLETE_COUNTS:
        decision = "complete"
    else:
        decision = "incomplete"
    return Assessment(predictions, accepted, confidence, counts, missing, excess, decision)


def quantity_note(assessment: Assessment, index: int) -> str:
    if assessment.excess[index]:
        return f"+{assessment.excess[index]} extra"
    if assessment.missing[index]:
        if assessment.decision == "review":
            return f"{assessment.missing[index]} unconfirmed"
        return f"−{assessment.missing[index]} short"
    return "On target"


def print_assessment(assessment: Assessment, threshold: float) -> None:
    title, action, _, _ = STATUS[assessment.decision]
    print(f"{title.upper()} [{assessment.decision}]")
    print(f"Confidence threshold {threshold:.1%}")
    print("\nPosition  Model prediction  Confidence  Result")
    for index, (label, score, accepted) in enumerate(
        zip(assessment.predictions, assessment.confidence, assessment.accepted, strict=True), 1
    ):
        status = "accepted" if accepted is not None else "review"
        print(f"{index:>8}  {label:<16}  {score:>10.1%}  {status}")
    print("\nQuantity       Accepted / Required  Difference")
    for index, label in enumerate(CLASSES):
        note = quantity_note(assessment, index).replace("−", "-").lower()
        print(f"{PART_NAMES[label]:<14} {assessment.counts[index]:>8} / {COMPLETE_COUNTS[index]:<8} {note}")
    print(f"\n{action}")


def report_font(size: int, bold: bool = False) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    filename = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    candidates = [filename]
    windows = os.environ.get("WINDIR")
    if windows:
        windows_font = "segoeuib.ttf" if bold else "segoeui.ttf"
        candidates.append(str(Path(windows) / "Fonts" / windows_font))
    for candidate in candidates:
        try:
            return ImageFont.truetype(candidate, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def render_assessment(
    image: Image.Image, assessment: Assessment, threshold: float, filename: str
) -> Image.Image:
    """Render the original tray, cell predictions, and kit counts into one PNG."""
    report = Image.new("RGB", (1088, 598), "#f0f2ee")
    draw = ImageDraw.Draw(report)
    ink, muted, border = "#192923", "#4a6056", "#d1d9d3"
    bold = report_font(15, bold=True)
    regular = report_font(15)
    small = report_font(13)
    draw.text((32, 22), "KitCheck", font=report_font(37, bold=True), fill=ink)
    if draw.textlength(filename, font=regular) > 700:
        while draw.textlength(f"{filename}…", font=regular) > 700:
            filename = filename[:-1]
        filename = f"{filename}…"
    draw.text((33, 73), filename, font=regular, fill=muted)
    draw.text((1056, 72), f"Acceptance threshold {threshold:.1%}", font=regular, fill=muted, anchor="rt")

    draw.rounded_rectangle((32, 109, 648, 566), 14, fill="white", outline=border)
    draw.text((52, 124), "Tray positions", font=bold, fill=ink)
    draw.text((628, 127), "2 rows × 3 columns", font=small, fill=muted, anchor="rt")
    left, top = 52, 159
    board = image.resize((576, 384), Image.Resampling.LANCZOS)
    report.paste(board, (left, top))
    for index, (box, label, score, accepted) in enumerate(
        zip(CELL_BOXES, assessment.predictions, assessment.confidence, assessment.accepted, strict=True), 1
    ):
        x, y, right, bottom = box
        x, y = left + x * 3 // 2, top + y * 3 // 2
        right, bottom = left + right * 3 // 2 - 1, top + bottom * 3 // 2 - 1
        reviewing = accepted is None
        pill = "#795117" if reviewing else "#25463b"
        draw.rectangle((x, y, right, bottom), outline="#ffffff", width=1)
        caption = f"{index}  {label.title()} {score:.1%}"
        if reviewing:
            draw.rectangle((x + 1, y + 1, right - 1, bottom - 1), outline="#edb854", width=3)
            caption = f"{index}  Review · {label.title()} {score:.1%}"
        caption_width = int(draw.textlength(caption, font=small)) + 20
        draw.rounded_rectangle((x + 8, y + 8, x + 8 + caption_width, y + 33), 5, fill=pill)
        draw.text((x + 18, y + 20), caption, font=small, fill="white", anchor="lm")

    draw.rounded_rectangle((667, 109, 1056, 566), 14, fill="white", outline=border)
    title, action, tone, tint = STATUS[assessment.decision]
    draw.rounded_rectangle((687, 129, 1036, 185), 8, fill=tint)
    draw.text((704, 157), title, font=report_font(24, bold=True), fill=tone, anchor="lm")
    draw.text((689, 213), "Kit quantities", font=report_font(21, bold=True), fill=ink)
    draw.text((688, 252), "POSITION TYPE", font=small, fill=muted, anchor="lt")
    draw.text((877, 252), "ACCEPTED / TARGET", font=small, fill=muted, anchor="mt")
    draw.text((1036, 252), "DIFFERENCE", font=small, fill=muted, anchor="rt")
    for row, label in enumerate(("screw", "washer", "nut", "empty")):
        index = CLASSES.index(label)
        y = 287 + row * 43
        draw.line((688, y - 9, 1036, y - 9), fill=border)
        draw.text((688, y), PART_NAMES[label], font=regular, fill=ink, anchor="lt")
        draw.text((877, y), f"{assessment.counts[index]} / {COMPLETE_COUNTS[index]}", font=bold, fill=ink, anchor="mt")
        note = quantity_note(assessment, index)
        draw.text((1036, y), note, font=small, fill=muted if note == "On target" else tone, anchor="rt")

    lines = []
    line = ""
    for word in action.split():
        candidate = f"{line} {word}".strip()
        if draw.textlength(candidate, font=regular) > 324:
            lines.append(line)
            line = word
        else:
            line = candidate
    lines.append(line)
    draw.rounded_rectangle((687, 467, 1036, 544), 8, fill="#f1f4f1")
    draw.multiline_text((701, 487), "\n".join(lines), font=regular, fill=muted, spacing=5)
    return report


def main() -> None:
    from .model import load_model

    parser = argparse.ArgumentParser(description="KitCheck inspects a six-position hardware kit tray")
    parser.add_argument("image", type=Path, help="Tray image in the expected 384 x 256 layout")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL, help="Trained .npz model")
    parser.add_argument("--output", type=Path, help="Save a PNG with the predictions and quantities")
    args = parser.parse_args()
    if args.output and (args.output.suffix.lower() != ".png" or args.output.resolve() == args.image.resolve()):
        parser.error("--output must name a separate .png file")

    try:
        with Image.open(args.image) as source:
            if source.size != IMAGE_SIZE:
                width, height = IMAGE_SIZE
                parser.error(f"Expected an image of {width} x {height} pixels, received {source.width} x {source.height}")
            image = source.convert("RGB")
        model = load_model(args.model)
        assessment = assess_board(model.predict_board(image), model.threshold)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            report = render_assessment(image, assessment, model.threshold, args.image.name)
            report.save(args.output)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    print_assessment(assessment, model.threshold)
    if args.output:
        print(f"Saved inspection image to {args.output}")


if __name__ == "__main__":
    main()
