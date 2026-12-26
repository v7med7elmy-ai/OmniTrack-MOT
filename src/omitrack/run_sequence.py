import argparse
from pathlib import Path

import numpy as np
import yaml

from .appearance import extract_feature
from .data_io import group_by_frame, load_detections, preprocess_detections, read_frame, read_sequence_info, xyxy_to_xywh
from .tracker import PRESETS, build_tracker


def write_results(rows, output_path):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w") as destination:
        for frame_number, track_id, box in rows:
            left, top, width, height = xyxy_to_xywh([box])[0]
            if frame_number < 1 or track_id < 1 or not np.isfinite([left, top, width, height]).all():
                raise ValueError("Invalid result row")
            if width <= 0 or height <= 0:
                raise ValueError("Invalid result box")
            destination.write(f"{frame_number},{track_id},{left:.6f},{top:.6f},{width:.6f},{height:.6f},1,-1,-1,-1\n")


def run_sequence(sequence_folder, output_path, mode="hungarian", parameters=None,
                 min_confidence=None, nms_threshold=0.7):
    sequence_folder = Path(sequence_folder)
    info = read_sequence_info(sequence_folder)
    detections = load_detections(sequence_folder)
    detections = preprocess_detections(detections, min_confidence, nms_threshold)
    frames = group_by_frame(detections, info["frame_count"])
    tracker = build_tracker(mode, **(parameters or {}))
    rows = []
    for frame_number in range(1, info["frame_count"] + 1):
        frame = read_frame(sequence_folder, frame_number, info) if tracker.use_appearance else None
        tracks = tracker.update(frames[frame_number], frame)
        rows.extend((frame_number, int(track[4]), track[:4].copy()) for track in tracks)
    write_results(rows, output_path)
    return len(rows)




def ablation_variants():
    variants = {mode: (mode, {}) for mode in PRESETS}
    settings = {"iou_thresh": [0.2, 0.5], "max_age": [5, 15],
                "min_hits": [1, 5], "appearance_weight": [0.0, 0.8]}
    for parameter, values in settings.items():
        for value in values:
            variants[f"{parameter}_{value}"] = ("full", {parameter: value})
    return variants


def run_variants(sequence_folder, output_directory, variants, min_confidence=None, nms_threshold=0.7):
    sequence_folder = Path(sequence_folder)
    output_directory = Path(output_directory)
    info = read_sequence_info(sequence_folder)
    detections = preprocess_detections(load_detections(sequence_folder), min_confidence, nms_threshold)
    frames = group_by_frame(detections, info["frame_count"])
    trackers = {name: build_tracker(mode, **parameters) for name, (mode, parameters) in variants.items()}
    needs_features = any(tracker.use_appearance for tracker in trackers.values())
    results = {name: [] for name in trackers}
    for number in range(1, info["frame_count"] + 1):
        boxes = frames[number][:, :4]
        features = None
        if needs_features:
            frame = read_frame(sequence_folder, number, info)
            features = [extract_feature(frame, box) for box in boxes]
        for name, tracker in trackers.items():
            tracks = tracker.update_with_features(frames[number], features) if tracker.use_appearance else tracker.update(frames[number])
            results[name].extend((number, int(track[4]), track[:4].copy()) for track in tracks)
    for name, rows in results.items():
        write_results(rows, output_directory / name / "tracks" / f"{sequence_folder.name}.txt")
    return {name: len(rows) for name, rows in results.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sequence")
    parser.add_argument("--mode", choices=PRESETS, default="hungarian")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--min-confidence", type=float)
    parser.add_argument("--nms-threshold", type=float, default=0.7)
    args = parser.parse_args()
    parameters = yaml.safe_load(args.config.read_text()) if args.config else {}
    if not isinstance(parameters, dict):
        parser.error("Config must contain a mapping of tracker parameters")
    if args.sequence:
        sequences = [args.data / args.sequence]
    elif (args.data / "seqinfo.ini").is_file():
        sequences = [args.data]
    else:
        sequences = sorted(path.parent for path in args.data.glob("*/seqinfo.ini"))
    if not sequences:
        parser.error("No sequences found")
    for sequence in sequences:
        count = run_sequence(sequence, args.output / f"{sequence.name}.txt", args.mode, parameters,
                             args.min_confidence, args.nms_threshold)
        print(f"{sequence.name}: {count} rows")


if __name__ == "__main__":
    main()
