import configparser
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from .association import iou_matrix, match

BOX_COLUMNS = ["x1", "y1", "x2", "y2"]
DETECTION_COLUMNS = ["frame", "id", "x", "y", "width", "height", "confidence"]
GROUND_TRUTH_COLUMNS = ["frame", "id", "x", "y", "width", "height", "consider", "class", "visibility"]


def read_sequence_info(sequence_folder):
    path = Path(sequence_folder) / "seqinfo.ini"
    parser = configparser.ConfigParser()
    with path.open() as source:
        parser.read_file(source)
    section = parser["Sequence"]
    result = {
        "name": section["name"],
        "frame_count": section.getint("seqLength"),
        "frame_rate": section.getint("frameRate"),
        "width": section.getint("imWidth"),
        "height": section.getint("imHeight"),
        "image_directory": section.get("imDir", "img1"),
        "image_extension": section.get("imExt", ".jpg"),
    }
    if min(result[key] for key in ("frame_count", "frame_rate", "width", "height")) <= 0:
        raise ValueError(f"Invalid sequence metadata in {path}")
    return result


def xywh_to_xyxy(boxes):
    values = np.asarray(boxes, dtype=np.float64).reshape(-1, 4).copy()
    values[:, 2:] += values[:, :2]
    return values


def xyxy_to_xywh(boxes):
    values = np.asarray(boxes, dtype=np.float64).reshape(-1, 4).copy()
    values[:, 2:] -= values[:, :2]
    return values


def _load_table(path, columns):
    try:
        table = pd.read_csv(path, header=None)
    except pd.errors.EmptyDataError:
        table = pd.DataFrame(columns=columns, dtype=float)
    else:
        if table.shape[1] < len(columns):
            raise ValueError(f"Expected at least {len(columns)} columns in {path}")
        table = table.iloc[:, :len(columns)].copy()
        table.columns = columns
        table = table.apply(pd.to_numeric, errors="raise")
    values = table.to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError(f"Nonfinite values in {path}")
    if ((table["frame"] < 1) | (table["frame"] % 1 != 0)).any():
        raise ValueError(f"Invalid frame numbers in {path}")
    if ((table["width"] <= 0) | (table["height"] <= 0)).any():
        raise ValueError(f"Invalid box size in {path}")
    table[BOX_COLUMNS] = xywh_to_xyxy(table[["x", "y", "width", "height"]].to_numpy())
    return table


def load_detections(sequence_folder):
    return _load_table(Path(sequence_folder) / "det" / "det.txt", DETECTION_COLUMNS)


def load_ground_truth(sequence_folder, pedestrians_only=True, min_visibility=0.0):
    table = _load_table(Path(sequence_folder) / "gt" / "gt.txt", GROUND_TRUTH_COLUMNS)
    if pedestrians_only:
        table = table[(table["consider"] == 1) & (table["class"] == 1)]
    return table[table["visibility"] >= min_visibility].reset_index(drop=True)


def non_max_suppression(boxes, scores, iou_threshold=0.5):
    boxes = np.asarray(boxes, dtype=float).reshape(-1, 4)
    scores = np.asarray(scores, dtype=float)
    if scores.shape != (len(boxes),) or not 0 <= iou_threshold <= 1:
        raise ValueError("Invalid scores or NMS threshold")
    remaining = np.argsort(-scores, kind="stable")
    kept = []
    while remaining.size:
        best = remaining[0]
        kept.append(best)
        remaining = remaining[1:]
        overlaps = iou_matrix(boxes[best], boxes[remaining])[0]
        remaining = remaining[overlaps <= iou_threshold]
    return np.asarray(kept, dtype=int)


def preprocess_detections(detections, min_confidence=None, iou_threshold=0.5, min_height=0):
    table = detections
    if min_confidence is not None:
        table = table[table["confidence"] >= min_confidence]
    table = table[table["height"] >= min_height]
    parts = []
    for _, frame in table.groupby("frame"):
        keep = non_max_suppression(frame[BOX_COLUMNS].to_numpy(), frame["confidence"].to_numpy(), iou_threshold)
        parts.append(frame.iloc[keep])
    if not parts:
        return table.iloc[:0].copy()
    return pd.concat(parts).sort_values(["frame", "confidence"], ascending=[True, False]).reset_index(drop=True)


def group_by_frame(table, frame_count, columns=(*BOX_COLUMNS, "confidence")):
    frames = [np.empty((0, len(columns))) for _ in range(frame_count + 1)]
    for number, frame in table.groupby("frame"):
        if not 1 <= number <= frame_count:
            raise ValueError(f"Frame {number} outside sequence")
        frames[int(number)] = frame[list(columns)].to_numpy(dtype=float)
    return frames


def detection_metrics(detections, ground_truth, iou_threshold=0.5):
    detection_frames = dict(tuple(detections.groupby("frame")))
    truth_frames = dict(tuple(ground_truth.groupby("frame")))
    matched = 0
    for number in detection_frames.keys() & truth_frames.keys():
        predictions = detection_frames[number][BOX_COLUMNS].to_numpy()
        truth = truth_frames[number][BOX_COLUMNS].to_numpy()
        matched += len(match(predictions, truth, iou_threshold)[0])
    return {
        "true_positives": matched,
        "precision": matched / len(detections) if len(detections) else 0.0,
        "recall": matched / len(ground_truth) if len(ground_truth) else 0.0,
    }


def save_mot_detections(table, output_path):
    output = table[DETECTION_COLUMNS].copy()
    output["id"] = -1
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(output_path, header=False, index=False)


def read_frame(sequence_folder, frame_number, info=None):
    info = info or read_sequence_info(sequence_folder)
    path = Path(sequence_folder) / info["image_directory"] / f"{frame_number:06d}{info['image_extension']}"
    image = cv2.imread(str(path))
    if image is None:
        raise FileNotFoundError(f"Cannot read frame {path}")
    return image


def sequence_statistics(sequence_folder, min_confidence=None, nms_threshold=0.7):
    info = read_sequence_info(sequence_folder)
    detections = load_detections(sequence_folder)
    truth = load_ground_truth(sequence_folder)
    filtered = preprocess_detections(detections, min_confidence, nms_threshold)
    raw_metrics = detection_metrics(detections, truth)
    filtered_metrics = detection_metrics(filtered, truth)
    return {
        "sequence": info["name"],
        "frames": info["frame_count"],
        "width": info["width"],
        "height": info["height"],
        "fps": info["frame_rate"],
        "people": int(truth["id"].nunique()),
        "ground_truth_boxes": len(truth),
        "raw_detections": len(detections),
        "filtered_detections": len(filtered),
        "raw_precision": raw_metrics["precision"],
        "raw_recall": raw_metrics["recall"],
        "filtered_precision": filtered_metrics["precision"],
        "filtered_recall": filtered_metrics["recall"],
    }


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--min-confidence", type=float)
    parser.add_argument("--nms-threshold", type=float, default=0.7)
    args = parser.parse_args()
    folders = sorted(path.parent for path in args.data.glob("*/seqinfo.ini"))
    if not folders:
        raise ValueError("No sequences found")
    rows = [sequence_statistics(folder, args.min_confidence, args.nms_threshold) for folder in folders]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
