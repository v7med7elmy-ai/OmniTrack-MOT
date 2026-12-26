import argparse
from collections import defaultdict, deque
from pathlib import Path

import cv2
import numpy as np

from .association import match
from .data_io import BOX_COLUMNS, load_ground_truth, read_frame, read_sequence_info, xywh_to_xyxy
from .evaluate import validate_result


def id_color(track_id):
    generator = np.random.default_rng(int(track_id) * 7919 + 1)
    return tuple(int(value) for value in generator.integers(60, 256, 3))


def draw_tracks(frame, tracks, trails=None, predictions=None, reappeared_ids=(), lost_tracks=None):
    canvas = frame.copy()
    for x1, y1, x2, y2, track_id in tracks:
        color = id_color(track_id)
        start = (int(round(x1)), int(round(y1)))
        end = (int(round(x2)), int(round(y2)))
        cv2.rectangle(canvas, start, end, color, 2)
        label = f"{int(track_id)} reappeared" if int(track_id) in reappeared_ids else str(int(track_id))
        cv2.putText(canvas, label, (start[0], max(15, start[1] - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        if trails is not None:
            points = trails[int(track_id)]
            points.append((int((x1 + x2) / 2), int((y1 + y2) / 2)))
            if len(points) > 1:
                cv2.polylines(canvas, [np.asarray(points, dtype=np.int32)], False, color, 2)
    if predictions is not None:
        for box in predictions:
            x1, y1, x2, y2 = np.rint(box).astype(int)
            cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 165, 255), 2)
    if lost_tracks is not None:
        for x1, y1, x2, y2, track_id in lost_tracks:
            start = (int(round(x1)), int(round(y1)))
            end = (int(round(x2)), int(round(y2)))
            cv2.rectangle(canvas, start, end, (0, 165, 255), 2)
            cv2.putText(canvas, f"{int(track_id)} lost", (start[0], max(15, start[1] - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 165, 255), 2)
    return canvas


def render_sequence(sequence_folder, result_file, output_path):
    info = read_sequence_info(sequence_folder)
    validate_result(Path(result_file), info["frame_count"])
    if Path(result_file).stat().st_size:
        rows = np.loadtxt(result_file, delimiter=",", ndmin=2)
    else:
        rows = np.empty((0, 10))
    trails = defaultdict(lambda: deque(maxlen=30))
    last_seen = {}
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(output_path), cv2.VideoWriter_fourcc(*"mp4v"), info["frame_rate"],
                             (info["width"], info["height"]))
    if not writer.isOpened():
        raise RuntimeError(f"Cannot create video {output_path}")
    try:
        for number in range(1, info["frame_count"] + 1):
            current = rows[rows[:, 0] == number]
            tracks = np.column_stack((xywh_to_xyxy(current[:, 2:6]), current[:, 1]))
            reappeared = {int(track[4]) for track in tracks if int(track[4]) in last_seen and last_seen[int(track[4])] < number - 1}
            writer.write(draw_tracks(read_frame(sequence_folder, number, info), tracks, trails, reappeared_ids=reappeared))
            last_seen.update({int(track[4]): number for track in tracks})
    finally:
        writer.release()



def save_tracking_samples(sequence_folder, result_file, output_directory, iou_threshold=0.5):
    info = read_sequence_info(sequence_folder)
    validate_result(Path(result_file), info["frame_count"])
    truth = load_ground_truth(sequence_folder)
    rows = np.loadtxt(result_file, delimiter=",", ndmin=2) if Path(result_file).stat().st_size else np.empty((0, 10))
    previous_ids = {}
    saved = set()
    output_directory = Path(output_directory)
    output_directory.mkdir(parents=True, exist_ok=True)
    for number, frame_truth in truth.groupby("frame"):
        current = rows[rows[:, 0] == number]
        boxes = xywh_to_xyxy(current[:, 2:6])
        pairs, _, _ = match(frame_truth[BOX_COLUMNS].to_numpy(), boxes, iou_threshold)
        kinds = set()
        for truth_index, detection_index in pairs:
            truth_id = int(frame_truth.iloc[truth_index]["id"])
            track_id = int(current[detection_index, 1])
            if truth_id in previous_ids:
                kinds.add("success" if previous_ids[truth_id] == track_id else "id_switch")
            previous_ids[truth_id] = track_id
        for kind in sorted(kinds - saved):
            image = read_frame(sequence_folder, int(number), info)
            tracks = np.column_stack((boxes, current[:, 1]))
            canvas = draw_tracks(image, tracks)
            path = output_directory / f"{kind}_{int(number):06d}.jpg"
            if not cv2.imwrite(str(path), canvas):
                raise RuntimeError(f"Cannot write {path}")
            saved.add(kind)
        if len(saved) == 2:
            break
    return sorted(saved)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sequence", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--samples", type=Path)
    args = parser.parse_args()
    render_sequence(args.sequence, args.results, args.output)
    if args.samples:
        print(save_tracking_samples(args.sequence, args.results, args.samples))


if __name__ == "__main__":
    main()
