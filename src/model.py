"""Features and inference for six-slot hardware trays."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from .dataset import CELL_BOXES, CLASSES, IMAGE_SIZE, ROOT

MODEL_PATH = ROOT / "models" / "final.npz"
FEATURE_SETS = ("gray", "shape", "gray_hog_shape")
GRAY_FEATURES = 16 ** 2
HOG_FEATURES = 5 * 5 * 4 * 9
PATCH_SIZE = 48
PATCH_MARGIN = 12
ROTATIONS = 4
LUMA = np.array([0.299, 0.587, 0.114], dtype=np.float32)


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=-1, keepdims=True)
    scores = np.exp(shifted)
    return scores / scores.sum(axis=-1, keepdims=True)


def _grayscale_samples(gray: np.ndarray) -> np.ndarray:
    samples = gray.reshape(16, 3, 16, 3).mean(axis=(1, 3))
    return ((samples - np.median(samples)) / max(float(samples.std()), 0.04)).ravel()


def _hog(gray: np.ndarray) -> np.ndarray:
    """Interpolate unsigned gradient votes, then normalize each 2-by-2 block."""
    dy, dx = np.gradient(gray)
    magnitude = np.hypot(dx, dy)
    position = (np.arctan2(dy, dx) % np.pi) * (9 / np.pi)
    lower = position.astype(np.int32)
    fraction = position - lower
    cell = np.arange(PATCH_SIZE) // 8
    offset = (cell[:, None] * 6 + cell[None, :]) * 9
    first = np.bincount((offset + lower % 9).ravel(), (magnitude * (1 - fraction)).ravel(), minlength=324)
    second = np.bincount((offset + (lower + 1) % 9).ravel(), (magnitude * fraction).ravel(), minlength=324)
    cells = (first + second).reshape(6, 6, 9)
    blocks = np.concatenate((cells[:-1, :-1], cells[1:, :-1], cells[:-1, 1:], cells[1:, 1:]), axis=-1)
    normalized = blocks / np.sqrt((blocks ** 2).sum(axis=-1, keepdims=True) + 0.04 ** 2)
    clipped = np.minimum(normalized, 0.20)
    return (clipped / np.sqrt((clipped ** 2).sum(axis=-1, keepdims=True) + 0.04 ** 2)).ravel()


def _radial_features(weights: np.ndarray, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    total = max(float(weights.sum()), 1e-6)
    dx = x - (x * weights).sum() / total
    dy = y - (y * weights).sum() / total
    xy = (dx * dy * weights).sum()
    covariance = np.array([
        [(dx * dx * weights).sum(), xy],
        [xy, (dy * dy * weights).sum()],
    ]) / total
    minor, major = np.sqrt(np.maximum(np.linalg.eigvalsh(covariance), 0))
    centered_radius = np.hypot(dx, dy)
    rings = np.digitize(centered_radius, (0.10, 0.20, 0.30, 0.40, 0.52, 0.66, 0.82))
    mass = np.bincount(rings.ravel(), weights.ravel(), minlength=8)
    area = np.bincount(rings.ravel(), minlength=8)
    features = np.concatenate((
        [weights.mean(), minor, major, minor / max(major, 1e-6)],
        mass / total,
        mass / np.maximum(area, 1),
    ))
    return features, dx, dy


def _shape(rgb: np.ndarray, gray: np.ndarray) -> np.ndarray:
    """Describe orientation-independent shape from color contrast and gradient strength."""
    axis = np.linspace(-1, 1, PATCH_SIZE)
    x, y = np.meshgrid(axis, axis)
    radius = np.hypot(x, y)
    border = (np.abs(x) > 0.86) | (np.abs(y) > 0.86)
    center_weight = np.clip((1.13 - radius) / 0.25, 0, 1)
    background = np.median(rgb[border], axis=0)
    distance = np.linalg.norm(rgb - background, axis=-1) / np.sqrt(3)
    baseline = np.quantile(distance[border], 0.75)
    foreground = np.maximum(distance - baseline - 0.012, 0.0) * center_weight
    contour_features, _, _ = _radial_features(foreground, x, y)

    gy, gx = np.gradient(gray)
    magnitude = np.hypot(gx, gy)
    edge_baseline = np.quantile(magnitude[border], 0.85)
    edges = np.maximum(magnitude - edge_baseline, 0) * center_weight
    edge_features, dx, dy = _radial_features(edges, x, y)
    radial_projection = np.abs(gx * dx + gy * dy) / np.maximum(np.hypot(dx, dy) * magnitude, 1e-6)
    alignment = np.histogram(radial_projection, bins=np.linspace(0, 1.01, 9), weights=edges)[0]
    alignment /= max(alignment.sum(), 1e-6)
    density = [(magnitude[~border] > bound).mean() for bound in (0.02, 0.04, 0.08, 0.16)]
    return np.concatenate((contour_features, edge_features, alignment, density, [baseline, edge_baseline]))


def board_features(image: Image.Image, feature_set: str) -> np.ndarray:
    """Return six rows of features, each with four quarter-turn variants."""
    if image.size != IMAGE_SIZE:
        raise ValueError(f"Expected a {IMAGE_SIZE[0]}x{IMAGE_SIZE[1]} board, got {image.width}x{image.height}.")
    if feature_set not in FEATURE_SETS:
        raise ValueError(f"Unknown feature set: {feature_set}")
    board = image.convert("RGB")
    results = []
    for left, top, right, bottom in CELL_BOXES:
        crop = board.crop((left + PATCH_MARGIN, top + PATCH_MARGIN, right - PATCH_MARGIN, bottom - PATCH_MARGIN))
        patch = crop.resize((PATCH_SIZE, PATCH_SIZE), Image.Resampling.BILINEAR)
        rgb = np.asarray(patch, dtype=np.float32) / 255.0
        gray = rgb @ LUMA
        shape = _shape(rgb, gray) if feature_set != "gray" else None
        if feature_set == "shape":
            results.append(np.broadcast_to(shape, (ROTATIONS, shape.size)))
            continue
        rotations = []
        for turns in range(ROTATIONS):
            rotated = np.rot90(gray, turns)
            intensity = _grayscale_samples(rotated)
            if feature_set == "gray_hog_shape":
                intensity = np.concatenate((intensity, _hog(rotated)))
            rotations.append(intensity)
        if feature_set == "gray_hog_shape":
            shape = np.broadcast_to(shape, (ROTATIONS, shape.size))
            rotations = np.concatenate((np.stack(rotations), shape), axis=-1)
        results.append(rotations)
    return np.asarray(results, dtype=np.float32)


def standardize(features: np.ndarray, mean: np.ndarray, scale: np.ndarray) -> np.ndarray:
    return np.clip((features - mean) / scale, -6.0, 6.0)


@dataclass(frozen=True)
class SlotClassifier:
    feature_set: str
    mean: np.ndarray
    scale: np.ndarray
    weights: np.ndarray
    bias: np.ndarray
    threshold: float

    def predict_features(self, features: np.ndarray) -> np.ndarray:
        inputs = standardize(features, self.mean, self.scale)
        return softmax(inputs @ self.weights + self.bias).mean(axis=-2)

    def predict_board(self, image: Image.Image) -> np.ndarray:
        return self.predict_features(board_features(image, self.feature_set))


def load_model(path: str | Path = MODEL_PATH) -> SlotClassifier:
    with np.load(path, allow_pickle=False) as checkpoint:
        if tuple(checkpoint["classes"].tolist()) != tuple(CLASSES):
            raise ValueError("Model classes differ from the dataset class order.")
        return SlotClassifier(
            feature_set=str(checkpoint["feature_set"].item()),
            mean=checkpoint["mean"],
            scale=checkpoint["scale"],
            weights=checkpoint["weights"],
            bias=checkpoint["bias"],
            threshold=float(checkpoint["threshold"].item()),
        )
