import numpy as np
from scipy.optimize import linear_sum_assignment


def boxes_array(boxes):
    values = np.asarray(boxes, dtype=np.float64)
    if values.size == 0:
        return np.empty((0, 4), dtype=np.float64)
    if values.ndim == 1:
        values = values.reshape(1, -1)
    if values.ndim != 2 or values.shape[1] < 4:
        raise ValueError("Expected boxes with at least four coordinates")
    return values[:, :4]


def iou_matrix(first_boxes, second_boxes) -> np.ndarray:
    first = boxes_array(first_boxes)
    second = boxes_array(second_boxes)
    top_left = np.maximum(first[:, None, :2], second[None, :, :2])
    bottom_right = np.minimum(first[:, None, 2:], second[None, :, 2:])
    intersection = np.maximum(bottom_right - top_left, 0).prod(axis=2)
    first_area = np.maximum(first[:, 2:] - first[:, :2], 0).prod(axis=1)
    second_area = np.maximum(second[:, 2:] - second[:, :2], 0).prod(axis=1)
    union = first_area[:, None] + second_area[None, :] - intersection
    return np.divide(intersection, union, out=np.zeros_like(intersection), where=union > 0)


def assign_cost(cost, feasible):
    cost = np.asarray(cost, dtype=np.float64)
    feasible = np.asarray(feasible, dtype=bool)
    if cost.ndim != 2 or cost.shape != feasible.shape or not np.isfinite(cost).all():
        raise ValueError("Expected finite cost and matching feasibility matrices")
    track_count, detection_count = cost.shape
    if not track_count or not detection_count:
        return [], list(range(track_count)), list(range(detection_count))
    minimum = cost.min()
    scaled = cost - minimum
    penalty = (scaled.max() + 1) * (min(cost.shape) + 1)
    rows, columns = linear_sum_assignment(np.where(feasible, scaled, penalty))
    pairs = [(int(row), int(column)) for row, column in zip(rows, columns) if feasible[row, column]]
    used_tracks = {row for row, _ in pairs}
    used_detections = {column for _, column in pairs}
    return pairs, [i for i in range(track_count) if i not in used_tracks], [
        i for i in range(detection_count) if i not in used_detections
    ]


def match(predictions, detections, iou_thresh=0.3, cost_matrix=None):
    overlaps = iou_matrix(predictions, detections)
    if not 0 <= iou_thresh <= 1:
        raise ValueError("IoU threshold must be between zero and one")
    cost = 1 - overlaps if cost_matrix is None else cost_matrix
    return assign_cost(cost, overlaps >= iou_thresh)


def greedy_match(predictions, detections, iou_thresh=0.3):
    if not 0 <= iou_thresh <= 1:
        raise ValueError("IoU threshold must be between zero and one")
    overlaps = iou_matrix(predictions, detections)
    rows, columns = np.where(overlaps >= iou_thresh)
    order = np.argsort(-overlaps[rows, columns], kind="stable")
    pairs = []
    used_tracks = set()
    used_detections = set()
    for index in order:
        row, column = int(rows[index]), int(columns[index])
        if row not in used_tracks and column not in used_detections:
            pairs.append((row, column))
            used_tracks.add(row)
            used_detections.add(column)
    return sorted(pairs), [i for i in range(overlaps.shape[0]) if i not in used_tracks], [
        i for i in range(overlaps.shape[1]) if i not in used_detections
    ]
