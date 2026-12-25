"""Data loading and preprocessing for the MOT17 tracking project.

Every box leaves this module as [x1, y1, x2, y2] in pixels, so the
association code can compute IoU directly.
"""
import configparser
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

DETECTION_COLUMNS = ["frame", "id", "x", "y", "width", "height", "confidence"]
GROUND_TRUTH_COLUMNS = ["frame", "id", "x", "y", "width", "height", "consider", "class", "visibility"]
PEDESTRIAN_CLASS = 1


def read_sequence_info(sequence_folder):
    """Read seqinfo.ini: frame count, frame rate and image size."""
    parser = configparser.ConfigParser()
    parser.read(Path(sequence_folder) / "seqinfo.ini")
    section = parser["Sequence"]
    return {
        "name": section["name"],
        "frame_count": int(section["seqLength"]),
        "frame_rate": int(section["frameRate"]),
        "width": int(section["imWidth"]),
        "height": int(section["imHeight"]),
    }


def xywh_to_xyxy(boxes):
    """[x, y, width, height] -> [x1, y1, x2, y2]."""
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    return np.column_stack([boxes[:, 0], boxes[:, 1], boxes[:, 0] + boxes[:, 2], boxes[:, 1] + boxes[:, 3]])


def xyxy_to_xywh(boxes):
    """[x1, y1, x2, y2] -> [x, y, width, height], the MOTChallenge file format."""
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    return np.column_stack([boxes[:, 0], boxes[:, 1], boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1]])


def load_detections(sequence_folder):
    """Read det/det.txt. Columns after confidence are unused in MOT17."""
    table = pd.read_csv(Path(sequence_folder) / "det" / "det.txt", header=None)
    table = table.iloc[:, : len(DETECTION_COLUMNS)]
    table.columns = DETECTION_COLUMNS
    table[["x1", "y1", "x2", "y2"]] = xywh_to_xyxy(table[["x", "y", "width", "height"]].to_numpy())
    return table


def load_ground_truth(sequence_folder, pedestrians_only=True, min_visibility=0.0):
    """Read gt/gt.txt and keep the rows the official evaluation counts."""
    table = pd.read_csv(Path(sequence_folder) / "gt" / "gt.txt", header=None)
    table.columns = GROUND_TRUTH_COLUMNS
    if pedestrians_only:
        table = table[(table["consider"] == 1) & (table["class"] == PEDESTRIAN_CLASS)]
    table = table[table["visibility"] >= min_visibility].copy()
    table[["x1", "y1", "x2", "y2"]] = xywh_to_xyxy(table[["x", "y", "width", "height"]].to_numpy())
    return table.reset_index(drop=True)


def box_iou(box, other_boxes):
    """IoU of one [x1, y1, x2, y2] box with many boxes."""
    other_boxes = np.asarray(other_boxes, dtype=np.float64).reshape(-1, 4)
    overlap_width = np.clip(np.minimum(box[2], other_boxes[:, 2]) - np.maximum(box[0], other_boxes[:, 0]), 0, None)
    overlap_height = np.clip(np.minimum(box[3], other_boxes[:, 3]) - np.maximum(box[1], other_boxes[:, 1]), 0, None)
    intersection = overlap_width * overlap_height
    box_area = (box[2] - box[0]) * (box[3] - box[1])
    other_areas = (other_boxes[:, 2] - other_boxes[:, 0]) * (other_boxes[:, 3] - other_boxes[:, 1])
    union = box_area + other_areas - intersection
    return np.where(union > 0, intersection / np.maximum(union, 1e-9), 0.0)


def non_max_suppression(boxes, scores, iou_threshold=0.5):
    """Keep the strongest box and remove boxes that overlap it more than iou_threshold.

    Returns the indices of the kept boxes, strongest first.
    """
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    remaining = np.argsort(-np.asarray(scores, dtype=np.float64))
    kept = []
    while remaining.size > 0:
        best = remaining[0]
        kept.append(best)
        overlaps = box_iou(boxes[best], boxes[remaining[1:]])
        remaining = remaining[1:][overlaps <= iou_threshold]
    return np.array(kept, dtype=int)


def preprocess_detections(detections, min_confidence=None, iou_threshold=0.5, min_height=0):
    """Confidence filter, then per-frame NMS.

    min_confidence=None skips the confidence filter (DPM scores are not 0-1 probabilities).
    """
    table = detections
    if min_confidence is not None:
        table = table[table["confidence"] >= min_confidence]
    if min_height > 0:
        table = table[table["height"] >= min_height]
    kept_parts = []
    for _, frame_table in table.groupby("frame"):
        keep = non_max_suppression(frame_table[["x1", "y1", "x2", "y2"]].to_numpy(), frame_table["confidence"].to_numpy(), iou_threshold)
        kept_parts.append(frame_table.iloc[keep])
    if not kept_parts:
        return table.iloc[0:0].copy()
    return pd.concat(kept_parts).sort_values(["frame", "confidence"], ascending=[True, False]).reset_index(drop=True)


def group_by_frame(table, frame_count, columns=("x1", "y1", "x2", "y2", "confidence")):
    """List indexed by frame number: frames[5] is an (N, len(columns)) array of frame 5.

    Index 0 is unused because MOT frames start at 1. Empty frames give a (0, k) array.
    """
    columns = list(columns)
    frames = [np.zeros((0, len(columns))) for _ in range(frame_count + 1)]
    for frame_number, frame_table in table.groupby("frame"):
        frames[int(frame_number)] = frame_table[columns].to_numpy(dtype=np.float64)
    return frames


def save_mot_detections(table, output_path):
    """Write detections back in det.txt format so every teammate reads the same cleaned file."""
    output = pd.DataFrame({
        "frame": table["frame"].astype(int),
        "id": -1,
        "x": table["x"].round(2),
        "y": table["y"].round(2),
        "width": table["width"].round(2),
        "height": table["height"].round(2),
        "confidence": table["confidence"].round(4),
        "a": -1, "b": -1, "c": -1,
    })
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(output_path, header=False, index=False)


def read_frame(sequence_folder, frame_number):
    """Read img1/000001.jpg style frames as RGB for matplotlib."""
    image = cv2.imread(str(Path(sequence_folder) / "img1" / f"{frame_number:06d}.jpg"))
    if image is None:
        raise FileNotFoundError(f"Frame {frame_number} is missing in {sequence_folder}/img1")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def id_color(track_id):
    """A stable color per ID, so one person keeps one color in every frame."""
    random_generator = np.random.default_rng(int(track_id) * 7919 + 1)
    return tuple(int(value) for value in random_generator.integers(60, 256, 3))


def draw_boxes(image, boxes, labels=None, colors=None, thickness=2):
    """Draw [x1, y1, x2, y2] boxes with optional text labels on a copy of the image."""
    canvas = image.copy()
    for index, box in enumerate(np.asarray(boxes).reshape(-1, 4)):
        x1, y1, x2, y2 = (int(round(value)) for value in box)
        color = colors[index] if colors is not None else (0, 255, 0)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thickness)
        if labels is not None:
            cv2.putText(canvas, str(labels[index]), (x1, max(y1 - 6, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
    return canvas
