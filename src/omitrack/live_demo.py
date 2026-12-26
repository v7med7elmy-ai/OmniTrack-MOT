import argparse
import time
from collections import defaultdict, deque
from pathlib import Path

import cv2
import numpy as np

from .tracker import PRESETS, build_tracker
from .visualize import draw_tracks


def run_demo(source, model_path, mode="full", confidence=0.5, headless=False, max_frames=None, output=None):
    try:
        from ultralytics import YOLO
    except ImportError as error:
        raise RuntimeError("Install the live extra to run YOLO") from error
    try:
        model = YOLO(model_path)
    except Exception as error:
        raise RuntimeError(f"Cannot load YOLO model {model_path}: {error}") from error
    source = int(source) if isinstance(source, str) and source.isdigit() else source
    capture = cv2.VideoCapture(source)
    if not capture.isOpened():
        raise RuntimeError(f"Cannot open video source {source}")
    tracker = build_tracker(mode)
    trails = defaultdict(lambda: deque(maxlen=30))
    writer = None
    frame_count = 0
    try:
        while max_frames is None or frame_count < max_frames:
            available, frame = capture.read()
            if not available:
                if isinstance(source, int) or frame_count == 0:
                    raise RuntimeError("Video frame capture failed")
                break
            start = time.perf_counter()
            result = model.predict(frame, classes=[0], conf=confidence, verbose=False)[0]
            boxes = result.boxes
            detections = np.column_stack((boxes.xyxy.cpu().numpy(), boxes.conf.cpu().numpy()))
            tracks = tracker.update(detections, frame)
            canvas = draw_tracks(frame, tracks, trails, tracker.predicted_boxes(), tracker.reappeared_ids, tracker.lost_tracks())
            fps = 1 / max(time.perf_counter() - start, 1e-9)
            cv2.putText(canvas, f"FPS {fps:.1f}", (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            if output and writer is None:
                output = Path(output)
                output.parent.mkdir(parents=True, exist_ok=True)
                rate = capture.get(cv2.CAP_PROP_FPS)
                writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"mp4v"), rate if rate > 0 else 30,
                                         (canvas.shape[1], canvas.shape[0]))
                if not writer.isOpened():
                    raise RuntimeError(f"Cannot create video {output}")
            if writer is not None:
                writer.write(canvas)
            frame_count += 1
            if not headless:
                cv2.imshow("OmniTrack", canvas)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        capture.release()
        if writer is not None:
            writer.release()
        if not headless:
            cv2.destroyAllWindows()
    return frame_count


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default="0")
    parser.add_argument("--model", default="yolov8n.pt")
    parser.add_argument("--mode", choices=PRESETS, default="full")
    parser.add_argument("--confidence", type=float, default=0.5)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    count = run_demo(args.source, args.model, args.mode, args.confidence, args.headless, args.max_frames, args.output)
    print(f"Processed {count} frames")


if __name__ == "__main__":
    main()
