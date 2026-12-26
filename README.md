<div align="center">

<a href="https://github.com/v7med7elmy-ai/OmniTrack-MOT">
  <img src="https://readme-typing-svg.demolab.com?font=Fira+Code&amp;weight=700&amp;size=28&amp;duration=3000&amp;pause=1000&amp;color=00D4FF&amp;center=true&amp;vCenter=true&amp;width=850&amp;lines=OmniTrack-MOT;Multi-Object+Tracking+on+MOT17;Basic+%7C+Kalman+%7C+Hungarian+%7C+Full;HSV-Based+Appearance+Association" alt="OmniTrack-MOT animated project header" />
</a>

<h1>OmniTrack-MOT</h1>
<p><b>A modular tracking-by-detection project for assigning persistent pedestrian IDs across MOT17 video frames.</b></p>

<p>
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&amp;logo=python&amp;logoColor=white" alt="Python 3.10 or newer" />
  <img src="https://img.shields.io/badge/OpenCV-Computer%20Vision-5C3EE8?style=for-the-badge&amp;logo=opencv&amp;logoColor=white" alt="OpenCV" />
  <img src="https://img.shields.io/badge/NumPy-Array%20Processing-013243?style=for-the-badge&amp;logo=numpy&amp;logoColor=white" alt="NumPy" />
  <img src="https://img.shields.io/badge/SciPy-Hungarian%20Assignment-8CAAE6?style=for-the-badge&amp;logo=scipy&amp;logoColor=white" alt="SciPy Hungarian assignment" />
  <img src="https://img.shields.io/badge/Dataset-MOT17-FF6F00?style=for-the-badge" alt="MOT17 dataset" />
</p>

<p><a href="FINAL_HANDOFF.md">Final handoff: verification, results, limitations, and team notes</a></p>

</div>

---

## 🎯 Project overview

Object detections describe people independently in each frame. Multi-object tracking links those detections over time and assigns an ID to each track. OmniTrack-MOT reads MOT17 detections, associates boxes between frames, and writes results in MOTChallenge format.

The main tracking API is `Tracker.update(dets, frame=None)`. It accepts detections shaped `(N, 5)` as `[x1, y1, x2, y2, score]` and returns current confirmed tracks shaped `(M, 5)` as `[x1, y1, x2, y2, track_id]`. Full mode also needs the BGR frame to calculate its appearance feature.

The sequence runner writes ten-column MOTChallenge rows as `frame,id,left,top,width,height,conf,x,y,z`, starting at frame 1. It writes confidence as 1 and unused world coordinates as -1.

### Four tracker modes

| Mode | Motion model | Association | Appearance |
| --- | --- | --- | --- |
| **Basic** | Previous box | IoU + Greedy | — |
| **Kalman** | Kalman prediction | IoU + Greedy | — |
| **Hungarian** | Kalman prediction | Gated Hungarian assignment | — |
| **Full** | Kalman prediction | Gated Hungarian with combined IoU and appearance cost | Two-part HSV color histogram |

The appearance feature uses CLAHE preprocessing and HSV color histograms. The current implementation does not use HOG or a learned ReID model. IoU gating applies in Full mode too.

---

## 🧠 System architecture

```mermaid
flowchart LR
    A["MOT17 detections<br/>det.txt + seqinfo.ini"] --> B["Data I/O and preprocessing<br/>src/omitrack/data_io.py"]
    B --> C["Sequence runner<br/>src/omitrack/run_sequence.py"]
    C --> T["Core tracker<br/>src/omitrack/tracker.py"]

    subgraph Core["Tracker components"]
        K["KalmanBox<br/>motion prediction"] --> T
        X["Association<br/>IoU, Greedy, Hungarian"] --> T
        P["Appearance<br/>HSV histogram, Full only"] --> T
    end

    T --> R["MOTChallenge result file"]
    R --> E["TrackEval<br/>MOTA, IDF1, HOTA"]
    R --> V["Visualization<br/>video and sample frames"]

    Y["Video or webcam"] --> D["YOLO person detections"]
    D --> T

    style A fill:#1e293b,stroke:#38bdf8,color:#fff
    style T fill:#1d4ed8,stroke:#60a5fa,color:#fff
    style E fill:#0f766e,stroke:#2dd4bf,color:#fff
    style D fill:#7c2d12,stroke:#fb923c,color:#fff
```

The MOT17 runner and the YOLO demo both use the same core tracker. Ground truth is used for evaluation and diagnostics; it is not passed into the tracker.

## 🚀 Quick start

After obtaining the MOT17 training annotations and detections, install the package and run one sequence with the Hungarian mode:

```bash
python -m pip install -e '.[test,evaluation]'
omnitrack-run --data data/MOT17/train --sequence MOT17-02-FRCNN --output outputs/hungarian --mode hungarian --config configs/tracker_config.yaml
omnitrack-evaluate --data data/MOT17/train --results outputs/hungarian --output outputs/evaluation/hungarian/FRCNN --detector FRCNN
```

The sections below show all four modes and the separate DPM, FRCNN, and SDP evaluation commands.

---

## 📁 Project structure

```text
OmniTrack-MOT/
├── configs/
│   └── tracker_config.yaml
├── data/
│   └── README.md
├── notebooks/
│   ├── ablation.ipynb
│   ├── appearance_experiments.ipynb
│   └── preprocessing.ipynb
├── outputs/
│   ├── evaluation/hungarian/{DPM,FRCNN,SDP}/
│   ├── hungarian/                 # MOTChallenge tracks for 21 detector sequences
│   ├── study/                     # Four modes and 12 saved settings
│   ├── live_demo_02.mp4
│   └── visualization/samples/
├── report/
│   ├── ablation.png
│   ├── parameter_sweeps.png
│   └── legacy/                    # Original plots and statistics, retained as history
├── src/omitrack/
│   ├── __init__.py
│   ├── appearance.py
│   ├── association.py
│   ├── audit_ids.py
│   ├── data_io.py
│   ├── download_mot17.py
│   ├── evaluate.py
│   ├── kalman.py
│   ├── live_demo.py
│   ├── run_sequence.py
│   ├── tracker.py
│   └── visualize.py
├── tests/
├── FINAL_HANDOFF.md
├── pyproject.toml
└── requirements.txt
```

---

## 📦 Dataset

Download MOT17 from [MOTChallenge](https://motchallenge.net/data/MOT17/). The tracker and evaluator use the training split, including `seqinfo.ini`, `det/det.txt`, and `gt/gt.txt` for each sequence. Images under `img1/` are needed for Full mode, visualization, appearance experiments, and image-based notebooks.

The annotation downloader can retrieve the official training labels and detections:

```bash
python -m omitrack.download_mot17 --output data/MOT17
```

To add images from an official image archive for one sequence:

```bash
python -m omitrack.download_mot17 \
  --images-only \
  --images-archive /path/to/MOT17.zip \
  --sequence MOT17-02-FRCNN \
  --output data/MOT17
```

The dataset is not included in this repository. Follow the MOTChallenge terms when obtaining and using it.

---

## 🛠️ Installation

Python 3.10 or newer is required. From the repository root:

```bash
python -m pip install -e .
```

Install the extras for tests and evaluation, and add optional notebook or live-demo dependencies when needed:

```bash
python -m pip install -e '.[test,evaluation]'
python -m pip install -e '.[notebooks]'
python -m pip install -e '.[live]'
```

The live demo needs a YOLO model weight file, such as `yolov8n.pt`. Weights are not included.

---

## ▶️ Run the tracker

Run a single MOT17 sequence from the training directory. These commands use the shared parameters in `configs/tracker_config.yaml` and write separate result files under each output directory.

```bash
omnitrack-run --data data/MOT17/train --sequence MOT17-02-FRCNN --output outputs/basic --mode basic --config configs/tracker_config.yaml
omnitrack-run --data data/MOT17/train --sequence MOT17-02-FRCNN --output outputs/kalman --mode kalman --config configs/tracker_config.yaml
omnitrack-run --data data/MOT17/train --sequence MOT17-02-FRCNN --output outputs/hungarian --mode hungarian --config configs/tracker_config.yaml
omnitrack-run --data data/MOT17/train --sequence MOT17-02-FRCNN --output outputs/full --mode full --config configs/tracker_config.yaml
```

Full mode reads the sequence images. The optional `--min-confidence` applies confidence filtering; by default, no confidence cutoff is applied. NMS defaults to 0.7.

### Run tests

```bash
pytest tests/ -v
```

The tests cover data conversion and empty frames, assignment, Kalman updates, appearance features, track lifecycle, IDs, and sequence/output contracts. Some tests use small synthetic fixtures. Real MOT17 results below are separate end-to-end checks.

---

## 📊 Evaluation and results

Install the `evaluation` extra, then evaluate each detector family separately. DPM, FRCNN, and SDP contain different detections for the same seven training videos, so do not combine them into one evaluation.

```bash
omnitrack-evaluate --data data/MOT17/train --results outputs/hungarian --output outputs/evaluation/hungarian/DPM --detector DPM
omnitrack-evaluate --data data/MOT17/train --results outputs/hungarian --output outputs/evaluation/hungarian/FRCNN --detector FRCNN
omnitrack-evaluate --data data/MOT17/train --results outputs/hungarian --output outputs/evaluation/hungarian/SDP --detector SDP
```

TrackEval computes MOTA, IDF1, and HOTA. The saved Hungarian results were evaluated on the seven MOT17 training sequences in each detector family:

| Detection family | MOTA | IDF1 | HOTA |
| --- | ---: | ---: | ---: |
| DPM | 20.50% | 33.33% | 27.54% |
| FRCNN | 48.68% | 53.66% | 46.94% |
| SDP | 63.05% | 62.21% | 51.58% |

Per-sequence metrics are in [`outputs/evaluation/hungarian/`](outputs/evaluation/hungarian/).

The four-mode comparison below is for `MOT17-02-FRCNN`; it does not establish that one mode will rank best on every sequence.

| Mode | MOTA | IDF1 | HOTA |
| --- | ---: | ---: | ---: |
| Basic | 32.30% | 40.25% | 35.26% |
| Kalman | 32.28% | 39.92% | 35.20% |
| Hungarian | 32.13% | 39.61% | 34.95% |
| Full | 32.29% | 39.87% | 35.01% |

Basic is the strongest of the four on this sequence. The saved 12-setting ablation is in [`outputs/study/metrics.csv`](outputs/study/metrics.csv).

<p align="center">
  <img src="report/ablation.png" alt="Saved comparison of tracker modes on MOT17-02-FRCNN" width="80%" />
</p>

<p align="center">
  <img src="report/parameter_sweeps.png" alt="Saved comparison of tracker parameter settings" width="80%" />
</p>

These are MOT17 training-set results. No official test-set result is claimed.

---

## 🎞️ Visualization

Render an existing MOTChallenge result against the sequence images and optionally save diagnostic sample frames:

```bash
omnitrack-visualize \
  --sequence data/MOT17/train/MOT17-02-FRCNN \
  --results outputs/hungarian/MOT17-02-FRCNN.txt \
  --output outputs/visualization/tracking.mp4 \
  --samples outputs/visualization/samples
```

<p align="center">
  <img src="outputs/visualization/samples/success_000004.jpg" alt="Tracking sample labelled success" width="48%" />
  <img src="outputs/visualization/samples/id_switch_000145.jpg" alt="Tracking sample labelled ID switch" width="48%" />
</p>

The sample labels are frame-level diagnostics, not a replacement for TrackEval. The generated 600-frame MP4 is excluded from GitHub because of its size; it is included in the local ZIP handoff and can be regenerated with the command above.

---

## 📷 Live demo

The live command runs YOLO person detection and sends those detections to the same tracker used by the MOT17 runner. The default `--source 0` selects webcam index 0.

```bash
omnitrack-live --source 0 --model yolov8n.pt --mode full
```

To process a video without opening a display and save up to 60 frames:

```bash
omnitrack-live \
  --source input.mp4 \
  --model yolov8n.pt \
  --mode full \
  --headless \
  --max-frames 60 \
  --output outputs/demo.mp4
```

A saved 60-frame YOLO demo is available at [`outputs/live_demo_02.mp4`](outputs/live_demo_02.mp4). The webcam and interactive display have not been tested; the saved clip does not verify live camera operation.

---

## 👥 Team contributions

| Member | Files and key functions | Responsibility and data flow |
| --- | --- | --- |
| **1 — Data I/O & Preprocessing** | `data_io.py`: `load_detections`, `preprocess_detections`, `group_by_frame`; `download_mot17.py` | Reads MOT17 files, converts and filters boxes, and groups detections by frame for the runner. |
| **2 — Kalman Filter** | `kalman.py`: `KalmanBox.predict`, `KalmanBox.update` | Predicts box motion and corrects it with a matched detection; used by Kalman, Hungarian, and Full. |
| **3 — Data Association** | `association.py`: `iou_matrix`, `greedy_match`, `match` | Calculates overlaps and returns one-to-one matches plus unmatched tracks and detections. |
| **4 — Appearance Features** | `appearance.py`: `extract_feature`, `appearance_cost`, `update_feature` | Calculates and compares two-part HSV histograms; Full uses this cost with IoU. |
| **5 — Core Tracker** | `tracker.py`: `Tracker.update`, `Tracker._advance`, `build_tracker` | Connects motion, association, and appearance; manages track IDs and lifecycle. |
| **6 — Runner & Evaluation** | `run_sequence.py`: `run_sequence`, `write_results`; `evaluate.py`: `evaluate_results` | Runs frames in order, writes MOTChallenge results, and evaluates them against training ground truth. |
| **7 — Visualization & Ablation** | `visualize.py`: `render_sequence`, `save_tracking_samples`; `notebooks/ablation.ipynb` | Renders saved tracks and compares the four modes and saved parameter settings. |
| **8 — Live Demo & Packaging** | `live_demo.py`: `run_demo`, `main`; `pyproject.toml` | Runs YOLO detections through the core tracker and defines install extras and CLI commands. |

For the full verification record and discussion notes, see [`FINAL_HANDOFF.md`](FINAL_HANDOFF.md).

---

## ⚠️ Limitations

- MOT17 training annotations and detections must be obtained separately. Images are also needed for Full mode and visualization.
- YOLO weights are not included. The webcam and interactive live display remain untested.
- HSV color features can confuse people with similar clothing and can be affected by lighting and occlusion. IoU gating and the constant-velocity model can miss associations after abrupt motion.
- Results vary by detector and sequence. The saved MOT17 training results are evidence for the listed runs only.
- Original plots and statistics in [`report/legacy/`](report/legacy/) are historical source material, not current tracker metrics.
