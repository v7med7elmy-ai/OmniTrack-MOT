# OmniTrack Motion Intelligence Lab

An independent Streamlit presentation layer for the existing OmniTrack-MOT package. The GUI calls the project's `run_sequence`, `render_sequence`, and `evaluate_results` functions directly. Its brand mark and local theme are stored under `gui/assets/`. It does not add a tracking algorithm or a second configuration system.

## Install

From the repository root:

```bash
python -m pip install -e .
python -m pip install -r gui/requirements.txt
```

For evaluation, install the existing optional extra:

```bash
python -m pip install -e '.[evaluation]'
```

## Launch

Start the application from the repository root:

```bash
python -m streamlit run gui/app.py
```

The MOT17 training dataset must already be available locally. The default folder is `data/MOT17/train`. Full tracking mode and video rendering require the selected sequence's images in `img1/`. Evaluation also requires `gt/gt.txt` and the evaluation extra. Generated result files, videos, and TrackEval files stay inside `gui/output/`.
