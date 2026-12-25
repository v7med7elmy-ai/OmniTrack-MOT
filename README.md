<div align="center">

<!-- Animated Typing Header -->
<a href="https://github.com/YOUR_USERNAME/OmniTrack-MOT">
  <img src="https://readme-typing-svg.demolab.com?font=Fira+Code&weight=700&size=28&duration=3000&pause=1000&color=00D4FF&center=true&vCenter=true&width=750&lines=OmniTrack-MOT+%F0%9F%91%81%EF%B8%8F;Real-Time+Multi-Object+Tracking+Engine;SORT+%2B+Classical+Appearance+(HSV+%2B+HOG);Evaluated+on+MOT17+Benchmark" alt="Typing SVG" />
</a>

<p align="center">
  <b>A modular, real-time Multi-Object Tracking (MOT) pipeline built from scratch using Kalman Filtering, Vectorized IoU, Gated Hungarian Association, and Classical Appearance Features.</b>
</p>

<!-- Tech & Status Badges -->
<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python" />
  <img src="https://img.shields.io/badge/OpenCV-Computer%20Vision-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white" alt="OpenCV" />
  <img src="https://img.shields.io/badge/NumPy-Vectorized-013243?style=for-the-badge&logo=numpy&logoColor=white" alt="NumPy" />
  <img src="https://img.shields.io/badge/SciPy-Hungarian%20Solver-8CAAE6?style=for-the-badge&logo=scipy&logoColor=white" alt="SciPy" />
  <img src="https://img.shields.io/badge/Dataset-MOT17-FF6F00?style=for-the-badge" alt="MOT17" />
  <img src="https://img.shields.io/badge/Association-9%2C100%2B%20FPS-00C853?style=for-the-badge" alt="FPS" />
</p>

</div>

---

## 🎯 Overview

Object detectors operate frame-by-frame with **zero temporal memory**—they know *where* pedestrians are in each frame, but not *who* is who across time. **OmniTrack-MOT** solves this by implementing a complete **Tracking-by-Detection** framework from first principles:

- **Detection Cleaning:** Confidence filtering & per-frame Non-Maximum Suppression (NMS) tuned on `MOT17` (`DPM`, `FRCNN`, `SDP`).
- **Motion Prediction:** Constant-velocity Kalman Filter predicting next-frame bounding boxes.
- **Optimal Data Association:** Vectorized NumPy `IoU` matrix + **Gated Hungarian Algorithm** (`linear_sum_assignment`) with a `Greedy` baseline for ablation studies.
- **Classical Re-ID (DeepSORT-lite):** Illumination-robust `CLAHE` (LAB space) + split upper/lower-body **HSV Color Histograms** (Bhattacharyya distance) + **HOG** shape descriptors (Cosine distance) with Exponential Moving Average (EMA) feature updates.

---

## 🧠 System Architecture

```mermaid
flowchart LR
    A[🎥 Video Frame / MOT17] --> B[🧹 Data I/O & NMS<br/>data_io.py]
    B --> C[📐 Vectorized IoU<br/>association.py]
    B --> D[🎨 Appearance Re-ID<br/>CLAHE + HSV + HOG<br/>appearance.py]
    E[📈 Kalman Filter<br/>Predict Next Box<br/>kalman.py] --> C
    D --> F[⚖️ Fused Cost Matrix<br/>Motion + Appearance]
    C --> F
    F --> G[🔗 Gated Hungarian<br/>1-to-1 Matching]
    G --> H[🧭 Track Manager<br/>IDs / Birth / Death<br/>tracker.py]
    H --> E
    H --> I[📊 TrackEval & Live Demo<br/>MOTA / IDF1 / HOTA]

    style A fill:#1e293b,stroke:#38bdf8,color:#fff
    style G fill:#0f766e,stroke:#2dd4bf,color:#fff
    style H fill:#1d4ed8,stroke:#60a5fa,color:#fff
    style I fill:#7c2d12,stroke:#fb923c,color:#fff
```

---

## ⚡ Verified Benchmarks & Visual Proof

### 1. Data Preprocessing (Filter + NMS)
Cleaning raw `MOT17` detections removes duplicate overlapping boxes while preserving pedestrian recall (`NMS IoU = 0.7`).

<p align="center">
  <img src="report/preprocessing_before_after.png" alt="Preprocessing Before and After" width="90%" />
</p>

### 2. Geometric Association (`MOT17-02-FRCNN` — 600 Frames)
Our vectorized IoU + Gated Hungarian solver accurately re-indexes pedestrians across consecutive frames even when detector output ordering is shuffled:

| Metric | Hungarian (Ours) | Greedy Baseline |
| :--- | :---: | :---: |
| **Consecutive Matches (600 frames)** | `7,389` | `7,389` |
| **Average Matched IoU** | `0.9272` | `0.9272` |
| **Total Runtime (600 frames)** | **`65.5 ms`** (~9,145 FPS) | `72.0 ms` (~8,319 FPS) |
| **Crossing-Path Optimal Assignment** | ✅ Global Optimum | ❌ Drops Tracks |

<p align="center">
  <img src="report/association_check.png" alt="IoU Matrix and Frame Matching" width="90%" />
</p>

### 3. Appearance Feature Separation (Real `MOT17` Pedestrians)
Combining split-body **HSV** + **HOG** with `CLAHE` achieves strong identity separation on real street scenes without deep neural networks:
- **Same Person Avg Distance:** `0.096`
- **Different People Avg Distance:** `0.461` (~4.8× separation)
- **End-to-End Frame Matching (12 pedestrians):** `12/12` matched in `~21 ms/frame` (~45 FPS on CPU)

---

## 📁 Project Structure

```text
OmniTrack-MOT/
├── src/
│   ├── data_io.py           # MOT17 loader, NMS, coordinate transforms & drawing
│   ├── kalman.py            # Constant-velocity Kalman Filter
│   ├── association.py       # Vectorized IoU, Gated Hungarian & Greedy baseline
│   ├── appearance.py        # CLAHE + Split HSV Histogram + HOG Re-ID module
│   ├── tracker.py           # Full SORT / DeepSORT-lite track lifecycle manager
│   ├── test_association.py  # Integration test & report figure generator
│   └── ...                  # Evaluation, visualization & live webcam demo
├── report/                  # Generated plots, heatmaps & dataset CSV statistics
├── notebooks/               # Exploratory analysis & preprocessing notebooks
├── requirements.txt         # Python dependencies
└── README.md
```

---

## 🚀 Quick Start

### 1. Clone & Install Dependencies
```bash
git clone https://github.com/v7med7elmy-ai/OmniTrack-MOT.git
cd OmniTrack-MOT
pip install -r requirements.txt
```

### 2. Run Module Unit & Integration Tests
```bash
# Test Vectorized IoU, Gated Hungarian vs Greedy
python src/association.py

# Test Classical Appearance (CLAHE + HSV + HOG) on MOT17 frames
python src/appearance.py

# Run 600-frame benchmark & generate report/association_check.png
python src/test_association.py
```

---

## 👥 Team Contributions

| Role | Module | Responsibility | Member |
| :---: | :--- | :--- | :--- |
| **1** | `src/data_io.py` | MOT17 Data Loading, NMS & Preprocessing | *Member 1* |
| **2** | `src/kalman.py` | Kalman Filter Motion Prediction | *Member 2* |
| **3** | `src/association.py` | Vectorized IoU, Gated Hungarian & Greedy | *Member 3* |
| **4** | `src/appearance.py` | CLAHE + Split HSV + HOG Appearance Re-ID | *Member 4* |
| **5** | `src/tracker.py` | Core Tracker Integration & Track Lifecycle | *Member 5* |
| **6** | `src/evaluate.py` | Sequence Runner & TrackEval (MOTA/IDF1/HOTA) | *Member 6* |
| **7** | `src/visualize.py` | Video Rendering & Ablation Study Charts | *Member 7* |
| **8** | `src/live_demo.py` | Real-Time YOLOv8 Webcam Demo & Final Report | *Member 8* |

---

<div align="center">
  <i>Built with ❤️ for Computer Vision — Multi-Object Tracking Project</i>
</div>
