# OmniTrack-MOT

A modular, tracking-by-detection project for pedestrian trajectories in MOT17. Given a sequence of detections, the tracker assigns persistent integer IDs and returns confirmed tracks observed in the current frame. The Python package contains the algorithms. Notebooks import them for experiments.

## Input and output

`Tracker.update(dets, frame=None)` accepts a NumPy array of shape `(N, 5)` containing `[x1, y1, x2, y2, score]` in pixels. Boxes must have positive width and height. Empty frames use `np.empty((0, 5))`. The result has shape `(M, 5)` and contains `[x1, y1, x2, y2, track_id]`. Full mode requires a BGR image on every call. Tentative tracks and tracks without a current detection are excluded from the result.

The sequence runner writes ten columns in MOTChallenge format, beginning with frame 1.

`frame,id,left,top,width,height,conf,x,y,z`

Confidence is written as 1 and unused world coordinates as -1.

## Architecture

| Module | Responsibility |
| --- | --- |
| `data_io` | MOT17 metadata, annotations, coordinate conversion, confidence filtering, NMS and one-to-one detection metrics |
| `kalman` | Constant-velocity box prediction and measurement update |
| `association` | Vectorized IoU, gated Hungarian and greedy assignment |
| `appearance` | BGR crops, CLAHE, HSV histograms, distance and feature updates |
| `tracker` | Track IDs, confirmation, prediction, association and deletion |
| `run_sequence` | Ordered sequence execution and MOTChallenge output |
| `evaluate` | TrackEval integration, result validation and CSV export |
| `visualize` | Annotated videos, trajectories and example frames |
| `live_demo` | YOLO person detection, tracking and interactive display |

Basic uses IoU and greedy assignment. Kalman adds motion prediction. Hungarian replaces greedy assignment with global assignment. Full adds an HSV appearance cost to the Hungarian assignment. IoU gating still applies in Full mode.

## Team responsibilities

| Member | Files and key functions | Input → output | Role in the pipeline |
| --- | --- | --- | --- |
| 1. Data I/O & Preprocessing | `data_io.py`: `load_detections`, `preprocess_detections`, `group_by_frame`; `download_mot17.py` | MOT17 files → validated detections and frames | Supplies ordered detections to the runner; ground truth is used for evaluation. |
| 2. Kalman Filter | `kalman.py`: `box_measurement`, `KalmanBox.predict`, `KalmanBox.update` | Box measurement → predicted or corrected box | Gives motion predictions to the tracker in Kalman, Hungarian and Full modes. |
| 3. Data Association | `association.py`: `iou_matrix`, `greedy_match`, `match`, `assign_cost` | Predicted boxes and detections → matched and unmatched indices | Selects one-to-one track and detection pairs for the tracker. |
| 4. Appearance Features | `appearance.py`: `extract_feature`, `appearance_cost`, `update_feature` | BGR image and boxes → HSV features and distances | Provides the color cost used by Full mode; it is not a learned ReID model. |
| 5. Core Tracker | `tracker.py`: `Tracker.update`, `Tracker._advance`, `build_tracker` | `(N, 5)` detections and optional image → current confirmed `(M, 5)` tracks | Combines motion, association and appearance, and manages IDs and track lifetime. |
| 6. Runner & Evaluation | `run_sequence.py`: `run_sequence`, `write_results`; `evaluate.py`: `evaluate_results` | Sequence and tracker settings → MOTChallenge rows and TrackEval metrics | Runs the tracker in frame order; evaluates saved tracks against ground truth. |
| 7. Visualization & Ablation | `visualize.py`: `render_sequence`, `save_tracking_samples`; `notebooks/ablation.ipynb` | Images and saved tracks → video, samples and comparison metrics | Displays tracker output and compares the existing modes and settings. |
| 8. Live Demo & Packaging | `live_demo.py`: `run_demo`, `main`; `pyproject.toml` | Video or camera plus YOLO weights → detections, IDs and optional video | YOLO detections go through the same `build_tracker` used by the runner. Packaging defines install extras and command-line entry points. |

The main path is Data I/O → Runner → Tracker → saved tracks → Evaluation or Visualization. The live demo sends YOLO detections directly to the same Tracker. See `FINAL_HANDOFF.md` for the concise discussion notes and verification status.

The Kalman state is `[cx, cy, w, h, vx, vy, vw, vh]`. The transition advances each box component by its velocity. The observation measures the first four components. Noise scales with box height, and the covariance update uses the Joseph form. Width and height are bounded away from zero.

A new track starts with one hit. A tentative track is deleted on a miss. A confirmed track survives up to `max_age` missed frames. A track is returned only when matched in the current frame. IDs are unique within a sequence and restart on reset.

## Dataset

Obtain MOT17 from [MOTChallenge](https://motchallenge.net/data/MOT17/). Place the training sequences under `data/MOT17/train/`. Each sequence needs `seqinfo.ini`, `det/det.txt` and `gt/gt.txt`. Images in `img1/` are required for Full, visualization and appearance experiments. The DPM, FRCNN and SDP variants share video content and have different detections. DPM scores need not be probabilities, so select confidence thresholds per detector.

Dataset files and pretrained model weights are excluded from the archive. Follow the dataset terms when obtaining and using them.

After installing the project, the annotation downloader retrieves the official training labels and detections.

```bash
python -m omitrack.download_mot17 --output data/MOT17
```

For images, obtain the official MOT17 image archive separately and extract the selected sequence. The archive is several gigabytes.

```bash
python -m omitrack.download_mot17 --images-only --images-archive /path/to/MOT17.zip --sequence MOT17-02-FRCNN --output data/MOT17
```

An existing annotation archive can be supplied with `--annotations-archive`. Existing files are protected unless `--overwrite` is specified.

## Installation

Python 3.10 or newer is required.

```bash
python -m pip install -e .
python -m pip install -e '.[test]'
```

Optional features have separate dependencies.

```bash
python -m pip install -e '.[evaluation]'
python -m pip install -e '.[notebooks]'
python -m pip install -e '.[live]'
```

## Run tracking

Run from the project root. Set the data path to the location of your training sequences.

```bash
omnitrack-run --data data/MOT17/train --sequence MOT17-02-FRCNN --output outputs/basic --mode basic
omnitrack-run --data data/MOT17/train --sequence MOT17-02-FRCNN --output outputs/kalman --mode kalman
omnitrack-run --data data/MOT17/train --sequence MOT17-02-FRCNN --output outputs/hungarian --mode hungarian --config configs/tracker_config.yaml
omnitrack-run --data data/MOT17/train --sequence MOT17-02-FRCNN --output outputs/full --mode full --config configs/tracker_config.yaml
```

Omit `--sequence` to run all sequences directly under the data directory. The optional `--min-confidence` filters scores. Without it, no confidence filter is applied. `--nms-threshold` defaults to 0.7. The configuration file contains tracker parameters.

## Tests

```bash
pytest tests/ -v
```

The tests cover empty inputs, assignment conflicts, motion, appearance, crossings, lifecycle, file contracts and sequence integration. The TrackEval integration test is skipped when the optional package is absent.

## Evaluation

Install the evaluation extra and run against training ground truth.

```bash
omnitrack-evaluate --data data/MOT17/train --results outputs/hungarian --output outputs/evaluation/hungarian/DPM --detector DPM
omnitrack-evaluate --data data/MOT17/train --results outputs/hungarian --output outputs/evaluation/hungarian/FRCNN --detector FRCNN
omnitrack-evaluate --data data/MOT17/train --results outputs/hungarian --output outputs/evaluation/hungarian/SDP --detector SDP
```

TrackEval computes MOTA, IDF1 and HOTA. Each command evaluates one detector family and writes its own `COMBINED_SEQ`. Do not combine DPM, FRCNN and SDP in one evaluation: they contain the same seven videos with different detections. The evaluator stages only the selected sequences and validates result rows.

## Inspect ID continuity

Compare tracker IDs against ground-truth identities on a training sequence.

```bash
omnitrack-audit --sequence data/MOT17/train/MOT17-02-FRCNN --results outputs/study/full/tracks --output outputs/study/full/id_stability.csv
```

The report counts ID changes on adjacent matched frames, same-ID returns after gaps up to max_age, and adjacent ground-truth horizontal-order reversals.

## Visualization and live demo

```bash
omnitrack-visualize --sequence data/MOT17/train/MOT17-02-FRCNN --results outputs/hungarian/MOT17-02-FRCNN.txt --output outputs/tracking.mp4 --samples outputs/samples
omnitrack-live --source 0 --model yolov8n.pt --mode full
omnitrack-live --source video.mp4 --model yolov8n.pt --mode full
```

The live demo uses the pretrained YOLO person class and displays FPS and orange predictions for temporarily unmatched tracks. Press Q to exit. Model availability, camera access and a graphical display are required. Rendered videos label reappearing tracks. The live demo also labels lost tracks. The optional samples are selected by frame-level IoU matching against ground truth. An ID switch is a changed tracker ID for a previously matched ground-truth ID. These example labels are diagnostic and do not replace TrackEval.

## Notebooks

Open `notebooks/preprocessing.ipynb`, `notebooks/appearance_experiments.ipynb` or `notebooks/ablation.ipynb` with the project installed. Set the `MOT17_TRAIN` environment variable to the training directory if it differs from the default relative path. The ablation notebook runs all four modes and the parameter sweeps on the selected sequence. It shares appearance features across variants and evaluates each with TrackEval.

## Results

Actual generated tracking files are in `outputs/`. The four-mode comparison and parameter sweeps are in `outputs/study/metrics.csv`. The annotated video and example frames are in `outputs/visualization/`. The YOLO video demonstration is in `outputs/live_demo_02.mp4`. See `FINAL_HANDOFF.md` for the verified scope and results. Original plots and CSV files remain in `report/legacy/` with a note about their historical matching method.

## Limitations

HSV histograms can confuse similarly dressed people and are sensitive to illumination and occlusion. IoU gating can prevent recovery after large displacement. The constant-velocity model assumes smooth motion. Performance depends on detector quality and threshold choices. No claim of official test-set performance is made.

## Reproduce the detection statistics

```bash
python -m omitrack.data_io --data data/MOT17/train --output report/mot17_detection_statistics.csv
omnitrack-evaluate --data data/MOT17/train --results outputs/hungarian --output outputs/evaluation/hungarian/FRCNN --detector FRCNN
```

Detection precision and recall use one-to-one IoU matching at 0.5 against considered pedestrian annotations. These diagnostic measurements do not implement the full MOTChallenge ignore-region protocol. The default statistics apply NMS at 0.7 without confidence filtering.

The evaluator uses the [TrackEval reference implementation](https://github.com/JonathonLuiten/TrackEval). The tracker follows the tracking-by-detection approach described in [SORT](https://arxiv.org/abs/1602.00763), with a color-based appearance cue.

For a bounded, noninteractive video demo, use the following command after installing the live extra and obtaining the model weights.

```bash
omnitrack-live --source video.mp4 --model yolov8n.pt --headless --max-frames 60 --output outputs/demo.mp4
```
