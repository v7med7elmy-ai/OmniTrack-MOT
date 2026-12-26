import configparser
from pathlib import Path

import streamlit as st
import yaml

from omitrack.data_io import read_sequence_info
from omitrack.evaluate import evaluate_results
from omitrack.run_sequence import run_sequence
from omitrack.visualize import render_sequence


REPO_ROOT = Path(__file__).resolve().parents[1]
GUI_ROOT = Path(__file__).resolve().parent
OUTPUT_ROOT = GUI_ROOT / "output"
CONFIG_PATH = REPO_ROOT / "configs" / "tracker_config.yaml"
MODE_NAMES = {"Basic": "basic", "Kalman": "kalman", "Hungarian": "hungarian", "Full": "full"}
DETECTORS = {"DPM", "FRCNN", "SDP"}


def resolve_from_root(value):
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = REPO_ROOT / path
    return path.resolve()


st.set_page_config(page_title="OmniTrack MOT", layout="centered")
st.title("OmniTrack MOT — Multi-Object Tracking System")

st.header("A — Dataset Selection")
dataset_text = st.text_input("MOT17 training dataset directory", value="data/MOT17/train")
dataset_path = resolve_from_root(dataset_text)
sequence_paths = {}
if not dataset_path.is_dir():
    st.error(f"Dataset directory not found: {dataset_path}")
else:
    sequence_paths = {
        path.parent.name: path.parent
        for path in sorted(dataset_path.glob("*/seqinfo.ini"))
        if path.is_file()
    }
    if not sequence_paths:
        st.error(f"No MOT17 sequences containing seqinfo.ini were found in: {dataset_path}")

sequence_names = list(sequence_paths)
sequence_name = st.selectbox("MOT17 sequence", sequence_names) if sequence_names else None
sequence_path = sequence_paths.get(sequence_name) if sequence_name else None
sequence_valid = False
if sequence_path is not None:
    if not sequence_path.is_dir() or not (sequence_path / "seqinfo.ini").is_file():
        st.error(f"Selected sequence folder is missing or invalid: {sequence_path}")
    elif not (sequence_path / "det" / "det.txt").is_file():
        st.error(f"Detection file not found: {sequence_path / 'det' / 'det.txt'}")
    else:
        try:
            read_sequence_info(sequence_path)
        except (configparser.Error, OSError, ValueError, KeyError) as error:
            st.error(f"Could not read sequence metadata: {error}")
        else:
            sequence_valid = True

st.header("B — Tracking Configuration")
mode_label = st.selectbox("Tracking mode", list(MODE_NAMES))
mode = MODE_NAMES[mode_label]
parameters = None
config_valid = False
try:
    parameters = yaml.safe_load(CONFIG_PATH.read_text())
    if not isinstance(parameters, dict):
        raise ValueError("The tracker configuration must contain a mapping.")
except (OSError, yaml.YAMLError, ValueError) as error:
    st.error(f"Could not load tracker configuration from {CONFIG_PATH}: {error}")
else:
    config_valid = True

result_directory = OUTPUT_ROOT / mode / sequence_name if sequence_name else None
result_file = result_directory / f"{sequence_name}.txt" if result_directory else None
can_run = sequence_valid and config_valid

if st.button("Run Tracking", disabled=not can_run):
    try:
        row_count = run_sequence(sequence_path, result_file, mode=mode, parameters=parameters)
    except Exception as error:
        st.error(f"Tracking failed: {error}")
    else:
        st.success("Tracking completed successfully.")
        st.write(f"Tracking rows: {row_count}")
        st.write(f"Result file: {result_file}")

st.header("C — Tracking Visualization")
if st.button("Generate Tracking Video", disabled=not sequence_valid or result_file is None):
    image_directory = sequence_path / "img1"
    if not image_directory.is_dir():
        st.error("Visualization requires the MOT17 sequence images in its img1/ directory.")
    elif not result_file.is_file():
        st.error(f"Tracking result file not found: {result_file}")
    else:
        video_file = result_directory / f"{sequence_name}.mp4"
        try:
            render_sequence(sequence_path, result_file, video_file)
        except Exception as error:
            st.error(f"Video generation failed: {error}")
        else:
            st.success(f"Tracking video generated: {video_file}")
            st.video(video_file.read_bytes())

st.header("D — Evaluation")
if st.button("Evaluate Results", disabled=not sequence_valid or result_file is None):
    ground_truth_file = sequence_path / "gt" / "gt.txt"
    if not ground_truth_file.is_file():
        st.error(f"Ground-truth file not found: {ground_truth_file}")
    elif not result_file.is_file():
        st.error(f"Tracking result file not found: {result_file}")
    else:
        detector = sequence_name.rsplit("-", 1)[-1].upper()
        if detector not in DETECTORS:
            st.error(f"Could not determine a supported detector family from {sequence_name}.")
        else:
            evaluation_directory = result_directory / "evaluation"
            try:
                rows = evaluate_results(
                    dataset_path,
                    result_directory,
                    evaluation_directory,
                    detector=detector,
                )
            except RuntimeError as error:
                if "Install TrackEval" in str(error):
                    st.warning("TrackEval is required. Install it with: python -m pip install -e '.[evaluation]'")
                else:
                    st.error(f"Evaluation failed: {error}")
            except Exception as error:
                st.error(f"Evaluation failed: {error}")
            else:
                st.success("Evaluation completed successfully.")
                st.table(
                    [
                        {
                            "Sequence": row["sequence"],
                            "MOTA": row["MOTA"],
                            "IDF1": row["IDF1"],
                            "HOTA": row["HOTA"],
                        }
                        for row in rows
                    ]
                )
