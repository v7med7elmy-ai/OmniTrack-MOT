import argparse
import csv
import shutil
import tempfile
from pathlib import Path

import numpy as np

from .data_io import read_sequence_info


def validate_result(path, frame_count):
    if not path.is_file():
        raise FileNotFoundError(path)
    seen = set()
    with path.open(newline="") as source:
        for row in csv.reader(source):
            if len(row) != 10:
                raise ValueError(f"Expected ten columns in {path}")
            values = np.asarray(row, dtype=float)
            frame, track_id, _, _, width, height = values[:6]
            if not np.isfinite(values).all() or frame != int(frame) or track_id != int(track_id):
                raise ValueError(f"Invalid numeric values in {path}")
            if not 1 <= frame <= frame_count or track_id < 1 or width <= 0 or height <= 0:
                raise ValueError(f"Invalid frame, ID or box in {path}")
            key = (int(frame), int(track_id))
            if key in seen:
                raise ValueError(f"Duplicate frame and ID in {path}")
            seen.add(key)


def evaluate_results(data_directory, results_directory, output_directory, detector=None):
    try:
        import trackeval
    except ImportError as error:
        raise RuntimeError("Install TrackEval to evaluate real MOT17 results") from error
    data_directory = Path(data_directory)
    results_directory = Path(results_directory)
    output_directory = Path(output_directory)
    result_files = sorted(results_directory.glob("*.txt"))
    if detector is not None:
        result_files = [path for path in result_files if path.stem.endswith(f"-{detector}")]
    if not result_files:
        raise ValueError("No result files found")
    sequences = {}
    for result_file in result_files:
        sequence = data_directory / result_file.stem
        info = read_sequence_info(sequence)
        if not (sequence / "gt" / "gt.txt").is_file():
            raise FileNotFoundError(f"Training ground truth missing for {sequence}")
        validate_result(result_file, info["frame_count"])
        sequences[sequence.name] = info["frame_count"]
    output_directory.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="omitrack_eval_") as temporary:
        root = Path(temporary)
        for name in sequences:
            source = data_directory / name
            target = root / "gt" / name
            (target / "gt").mkdir(parents=True)
            shutil.copy2(source / "gt" / "gt.txt", target / "gt" / "gt.txt")
            shutil.copy2(source / "seqinfo.ini", target / "seqinfo.ini")
        tracker_folder = root / "trackers" / "OmniTrack" / "data"
        tracker_folder.mkdir(parents=True)
        for result_file in result_files:
            shutil.copy2(result_file, tracker_folder / result_file.name)
        eval_config = trackeval.Evaluator.get_default_eval_config()
        eval_config.update({"PRINT_CONFIG": False, "PRINT_RESULTS": False, "PLOT_CURVES": False,
                            "OUTPUT_SUMMARY": True, "OUTPUT_DETAILED": True, "LOG_ON_ERROR": None,
                            "TIME_PROGRESS": False})
        dataset_config = trackeval.datasets.MotChallenge2DBox.get_default_dataset_config()
        dataset_config.update({"GT_FOLDER": str(root / "gt"), "TRACKERS_FOLDER": str(root / "trackers"),
                               "OUTPUT_FOLDER": str(output_directory.resolve()), "TRACKERS_TO_EVAL": ["OmniTrack"],
                               "BENCHMARK": "MOT17", "SPLIT_TO_EVAL": "train", "SKIP_SPLIT_FOL": True,
                               "SEQ_INFO": sequences, "PRINT_CONFIG": False})
        dataset = trackeval.datasets.MotChallenge2DBox(dataset_config)
        metrics = [trackeval.metrics.HOTA(), trackeval.metrics.CLEAR({"PRINT_CONFIG": False}),
                   trackeval.metrics.Identity({"PRINT_CONFIG": False})]
        results, messages = trackeval.Evaluator(eval_config).evaluate([dataset], metrics)
        dataset_name = dataset.get_name()
        if messages[dataset_name]["OmniTrack"] != "Success":
            raise RuntimeError(messages[dataset_name]["OmniTrack"])
        sequence_results = results[dataset_name]["OmniTrack"]
        rows = []
        for name, value in sequence_results.items():
            pedestrian = value["pedestrian"]
            rows.append({"sequence": name, "MOTA": float(pedestrian["CLEAR"]["MOTA"]),
                         "IDF1": float(pedestrian["Identity"]["IDF1"]),
                         "HOTA": float(np.mean(pedestrian["HOTA"]["HOTA"]))})
    with (output_directory / "metrics.csv").open("w", newline="") as destination:
        writer = csv.DictWriter(destination, fieldnames=["sequence", "MOTA", "IDF1", "HOTA"])
        writer.writeheader()
        writer.writerows(rows)
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--detector", choices=["DPM", "FRCNN", "SDP"])
    args = parser.parse_args()
    for row in evaluate_results(args.data, args.results, args.output, args.detector):
        print(row)


if __name__ == "__main__":
    main()
