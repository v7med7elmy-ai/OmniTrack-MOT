# OmniTrack MOT Streamlit GUI

This is a small presentation layer for the existing OmniTrack-MOT package. It calls the project's sequence runner, visualization, and TrackEval functions directly. MOT17 data is not included and must already be available locally.

From the repository root, install the project and GUI dependency:

```bash
python -m pip install -e .
python -m pip install -r gui/requirements.txt
```

For evaluation, install the existing optional extra:

```bash
python -m pip install -e '.[evaluation]'
```

Run the GUI from the repository root:

```bash
python -m streamlit run gui/app.py
```

Use the MOT17 training directory in the dataset field. Full tracking mode and video rendering require the images for the selected sequence under `img1/`.
