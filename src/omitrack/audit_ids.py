import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from .association import match
from .data_io import BOX_COLUMNS, load_ground_truth, read_sequence_info, xywh_to_xyxy
from .evaluate import validate_result


def audit_tracking_ids(sequence_folder, result_file, iou_threshold=0.5, max_age=30):
    sequence_folder = Path(sequence_folder)
    info = read_sequence_info(sequence_folder)
    result_file = Path(result_file)
    validate_result(result_file, info["frame_count"])
    rows = np.loadtxt(result_file, delimiter=",", ndmin=2) if result_file.stat().st_size else np.empty((0, 10))
    tracks_by_frame = {int(number): frame for number, frame in pd.DataFrame(rows).groupby(0)}
    truth = load_ground_truth(sequence_folder)
    truth_by_frame = {int(number): frame for number, frame in truth.groupby("frame")}
    identity_events = defaultdict(list)
    matched_by_frame = {}
    for number, truth_frame in truth_by_frame.items():
        tracks = tracks_by_frame.get(number)
        if tracks is None:
            continue
        predicted_boxes = xywh_to_xyxy(tracks.iloc[:, 2:6].to_numpy())
        truth_boxes = truth_frame[BOX_COLUMNS].to_numpy()
        pairs, _, _ = match(truth_boxes, predicted_boxes, iou_threshold)
        frame_matches = {}
        for truth_index, track_index in pairs:
            ground_truth_id = int(truth_frame.iloc[truth_index]["id"])
            tracker_id = int(tracks.iloc[track_index, 1])
            identity_events[ground_truth_id].append((number, tracker_id))
            frame_matches[ground_truth_id] = (tracker_id, truth_boxes[truth_index])
        matched_by_frame[number] = frame_matches
    adjacent_transitions = 0
    adjacent_id_changes = 0
    gap_returns_within_age = 0
    same_id_within_age = 0
    gap_returns_over_age = 0
    same_id_over_age = 0
    for events in identity_events.values():
        events.sort()
        for first, second in zip(events, events[1:]):
            gap = second[0] - first[0]
            if gap == 1:
                adjacent_transitions += 1
                adjacent_id_changes += first[1] != second[1]
            elif gap > 1 and gap <= max_age:
                gap_returns_within_age += 1
                same_id_within_age += first[1] == second[1]
            elif gap > max_age:
                gap_returns_over_age += 1
                same_id_over_age += first[1] == second[1]
    ground_truth_crossings = 0
    stable_crossing_ids = 0
    for number in range(1, info["frame_count"]):
        previous = matched_by_frame.get(number, {})
        current = matched_by_frame.get(number + 1, {})
        identities = sorted(previous.keys() & current.keys())
        for position, first_id in enumerate(identities):
            for second_id in identities[position + 1:]:
                first_before = previous[first_id]
                second_before = previous[second_id]
                first_after = current[first_id]
                second_after = current[second_id]
                delta_before = np.mean(first_before[1][[0, 2]]) - np.mean(second_before[1][[0, 2]])
                delta_after = np.mean(first_after[1][[0, 2]]) - np.mean(second_after[1][[0, 2]])
                if delta_before * delta_after < 0:
                    ground_truth_crossings += 1
                    stable_crossing_ids += first_before[0] == first_after[0] and second_before[0] == second_after[0]
    return {
        "mode": result_file.parent.parent.name if result_file.parent.name == "tracks" else result_file.stem,
        "matched_gt_observations": sum(len(events) for events in identity_events.values()),
        "adjacent_matched_transitions": adjacent_transitions,
        "adjacent_id_changes": adjacent_id_changes,
        "adjacent_id_change_rate": adjacent_id_changes / adjacent_transitions if adjacent_transitions else 0.0,
        "gap_returns_within_max_age": gap_returns_within_age,
        "same_id_within_max_age": same_id_within_age,
        "same_id_rate_within_max_age": same_id_within_age / gap_returns_within_age if gap_returns_within_age else 0.0,
        "gap_returns_over_max_age": gap_returns_over_age,
        "same_id_over_max_age": same_id_over_age,
        "ground_truth_crossings": ground_truth_crossings,
        "stable_crossing_ids": stable_crossing_ids,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sequence", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--iou-threshold", type=float, default=0.5)
    parser.add_argument("--max-age", type=int, default=30)
    args = parser.parse_args()
    rows = [
        audit_tracking_ids(args.sequence, result_file, args.iou_threshold, args.max_age)
        for result_file in sorted(args.results.glob("*.txt"))
    ]
    if not rows:
        raise ValueError("No result files found")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as destination:
        writer = csv.DictWriter(destination, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
