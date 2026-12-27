# OmniTrack-MOT CustomTkinter Studio

This folder contains the supplied CustomTkinter desktop interface and the provided demo video. The running GUI calls OmniTrack's existing `build_tracker()` and `draw_tracks()` functions for live tracking and overlays. It keeps snapshot files under `gui/output/snapshots/`.

## Install

From the repository root, use the active Python environment:

```bash
python -m pip install -e .
python -m pip install -r gui/requirements.txt
```

The live YOLO engine uses the existing project extra and requires an available YOLO weight file:

```bash
python -m pip install -e '.[live]'
```

## Launch

Run the desktop application from the repository root:

```bash
python gui/gui_app.py
```

Choose Webcam, the supplied Demo MP4, or a local video file in the input selector. The Benchmarks & Report page displays the project's saved MOT17 metrics and figures. It does not run TrackEval; evaluation remains available through the existing project CLI. Camera access and a graphical desktop are required for the CustomTkinter window.

This GUI is for live video tracking. It does not run MOT17 sequences, render sequence result files, or calculate new evaluation metrics.
