import cv2
import numpy as np

CLAHE = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))


def extract_person_crop(frame, box):
    coordinates = np.asarray(box, dtype=np.float64)
    if coordinates.shape != (4,) or not np.isfinite(coordinates).all():
        return None
    if frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError("Expected a BGR image")
    height, width = frame.shape[:2]
    x1, y1, x2, y2 = np.rint(coordinates).astype(int)
    x1, x2 = np.clip([x1, x2], 0, width)
    y1, y2 = np.clip([y1, y2], 0, height)
    if x2 - x1 < 2 or y2 - y1 < 2:
        return None
    return frame[y1:y2, x1:x2]


def extract_feature(frame, box) -> np.ndarray | None:
    crop = extract_person_crop(frame, box)
    if crop is None:
        return None
    crop = cv2.resize(crop, (64, 128), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)
    lab[:, :, 0] = CLAHE.apply(lab[:, :, 0])
    hsv = cv2.cvtColor(cv2.cvtColor(lab, cv2.COLOR_LAB2BGR), cv2.COLOR_BGR2HSV)
    histograms = []
    for part in (hsv[:64], hsv[64:]):
        histogram = cv2.calcHist([part], [0, 1], None, [16, 16], [0, 180, 0, 256]).ravel()
        histograms.append(histogram / histogram.sum() / 2)
    return np.concatenate(histograms).astype(np.float32)


def histogram_root(feature):
    values = np.asarray(feature, dtype=np.float64)
    if values.ndim != 1 or not np.isfinite(values).all() or np.any(values < 0) or values.sum() <= 0:
        raise ValueError("Expected a finite nonnegative nonzero histogram")
    return np.sqrt(values / values.sum())


def feature_distance(first, second) -> float:
    first = histogram_root(first)
    second = histogram_root(second)
    if first.shape != second.shape:
        raise ValueError("Feature shapes must match")
    coefficient = np.sum(first * second)
    return float(np.sqrt(max(0, 1 - min(1, coefficient))))


def update_feature(previous, current, momentum=0.1):
    if not 0 <= momentum <= 1:
        raise ValueError("Momentum must be between zero and one")
    if previous is None:
        return None if current is None else current.copy()
    if current is None:
        return previous
    if previous.shape != current.shape:
        raise ValueError("Feature shapes must match")
    updated = (1 - momentum) * previous + momentum * current
    return updated / updated.sum()


def appearance_cost(track_features, detection_features):
    costs = np.full((len(track_features), len(detection_features)), 0.5)
    track_indices = [index for index, feature in enumerate(track_features) if feature is not None]
    detection_indices = [index for index, feature in enumerate(detection_features) if feature is not None]
    if not track_indices or not detection_indices:
        return costs
    track_roots = np.stack([histogram_root(track_features[index]) for index in track_indices])
    detection_roots = np.stack([histogram_root(detection_features[index]) for index in detection_indices])
    if track_roots.shape[1] != detection_roots.shape[1]:
        raise ValueError("Feature shapes must match")
    coefficients = np.einsum("ik,jk->ij", track_roots, detection_roots)
    distances = np.sqrt(np.maximum(0, 1 - np.minimum(1, coefficients)))
    costs[np.ix_(track_indices, detection_indices)] = distances
    return costs
