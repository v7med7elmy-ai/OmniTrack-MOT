import configparser
import html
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
MODE_DETAILS = {
    "Basic": {
        "index": "01",
        "summary": "Box overlap with greedy matching.",
        "mechanism": "IoU / GREEDY",
        "tags": "DETECTION PAIRING",
        "icon": "basic",
    },
    "Kalman": {
        "index": "02",
        "summary": "Motion prediction with greedy IoU matching.",
        "mechanism": "KALMAN / GREEDY",
        "tags": "MOTION STATE",
        "icon": "kalman",
    },
    "Hungarian": {
        "index": "03",
        "summary": "Kalman prediction with gated global assignment.",
        "mechanism": "KALMAN / HUNGARIAN",
        "tags": "GLOBAL ASSIGNMENT",
        "icon": "hungarian",
    },
    "Full": {
        "index": "04",
        "summary": "Hungarian assignment with IoU and HSV appearance cost.",
        "mechanism": "IOU / HSV",
        "tags": "APPEARANCE COST",
        "icon": "full",
    },
}
NAV_ITEMS = ["Overview", "Tracking Workspace", "Visual Results", "Evaluation"]
DETECTORS = {"DPM", "FRCNN", "SDP"}


def resolve_dataset_path(value):
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = REPO_ROOT / path
    return path.resolve()


def discover_sequences(dataset_path):
    if not dataset_path.is_dir():
        return {}
    return {
        path.parent.name: path.parent
        for path in sorted(dataset_path.glob("*/seqinfo.ini"))
        if path.is_file()
    }


def output_directory_for(mode_name, sequence_name):
    output_root = OUTPUT_ROOT.resolve()
    destination = (output_root / MODE_NAMES[mode_name] / sequence_name).resolve()
    destination.relative_to(output_root)
    return destination


def result_file_for(mode_name, sequence_name):
    return output_directory_for(mode_name, sequence_name) / f"{sequence_name}.txt"


def count_result_rows(path):
    with path.open(encoding="utf-8") as source:
        return sum(1 for line in source if line.strip())


def mode_icon(name):
    shared = 'fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"'
    icons = {
        "basic": f'<svg viewBox="0 0 42 32" aria-hidden="true"><rect x="4" y="6" width="20" height="18" rx="2" {shared}/><rect x="18" y="10" width="20" height="18" rx="2" {shared}/></svg>',
        "kalman": f'<svg viewBox="0 0 42 32" aria-hidden="true"><path d="M5 25 15 17 24 19 36 7" {shared}/><circle cx="5" cy="25" r="2.4" {shared}/><circle cx="15" cy="17" r="2.4" {shared}/><circle cx="24" cy="19" r="2.4" {shared}/><path d="m31 7 5 0 0 5" {shared}/></svg>',
        "hungarian": f'<svg viewBox="0 0 42 32" aria-hidden="true"><path d="M7 5v22M17 5v22M27 5v22M37 5v22M4 8h34M4 18h34M4 27h34" {shared}/><path d="m8 10 7 6m4 3 7 5m3-15 5 6" {shared}/></svg>',
        "full": f'<svg viewBox="0 0 42 32" aria-hidden="true"><path d="M7 12V6h7M28 6h7v7M35 20v6h-7M14 26H7v-7" {shared}/><circle cx="21" cy="16" r="7" {shared}/><path d="M21 12v8m-4-4h8" {shared}/></svg>',
    }
    return icons[name]


def render_mode_cards(selected_mode):
    cards = []
    for name, details in MODE_DETAILS.items():
        selected = name == selected_mode
        state = '<span class="mode-selected">ACTIVE</span>' if selected else '<span class="mode-index">MODE / ' + details["index"] + "</span>"
        cards.append(
            f'<article class="mode-card{" is-selected" if selected else ""}" aria-label="{html.escape(name)} mode">'
            f'<div class="mode-card-top"><span class="mode-index">{details["index"]} / 04</span>{state}</div>'
            f'<div class="mode-glyph">{mode_icon(details["icon"])}</div>'
            f'<h3>{html.escape(name)}</h3>'
            f'<p>{html.escape(details["summary"])}</p>'
            f'<div class="mode-mechanism">{html.escape(details["mechanism"])}</div>'
            f'</article>'
        )
    return '<div class="mode-grid">' + "".join(cards) + "</div>"


def render_empty_state(code, title, detail):
    st.markdown(
        f'<div class="empty-state"><div class="empty-code">{html.escape(code)}</div>'
        f'<div><h3>{html.escape(title)}</h3><p>{html.escape(detail)}</p></div></div>',
        unsafe_allow_html=True,
    )


def set_next_page(page_name):
    st.session_state["next_page"] = page_name
    st.rerun()


def render_styles():
    stylesheet = (GUI_ROOT / "assets" / "theme.css").read_text(encoding="utf-8")
    st.markdown(f"<style>{stylesheet}</style>", unsafe_allow_html=True)


def render_hero_illustration():
    return """
    <svg viewBox="0 0 640 390" role="img" aria-label="Schematic illustration of detections linked by motion trajectories">
      <defs>
        <pattern id="coordGrid" width="32" height="32" patternUnits="userSpaceOnUse">
          <path d="M32 0H0V32" fill="none" stroke="#9ab7c6" stroke-opacity=".09" stroke-width="1"/>
        </pattern>
        <linearGradient id="panelFade" x1="0" y1="0" x2="1" y2="1">
          <stop offset="0" stop-color="#142334"/>
          <stop offset="1" stop-color="#0d1725"/>
        </linearGradient>
      </defs>
      <rect x="1" y="1" width="638" height="388" rx="14" fill="url(#panelFade)" stroke="#9ab7c6" stroke-opacity=".13"/>
      <rect x="20" y="20" width="600" height="350" rx="8" fill="url(#coordGrid)"/>
      <path d="M92 282 C160 258 186 206 248 214 S350 250 405 184 S504 115 552 106" fill="none" stroke="#70d9ce" stroke-opacity=".78" stroke-width="2" stroke-dasharray="5 7"/>
      <path d="M102 112 C160 135 201 159 252 150 S342 112 396 132 S494 198 551 238" fill="none" stroke="#86a3ad" stroke-opacity=".64" stroke-width="1.5" stroke-dasharray="3 8"/>
      <g fill="none" stroke="#70d9ce" stroke-width="1.5">
        <path d="M76 246v-12h12m53-39v-12h12m68 11v-12h12m71 37v-12h12m68-54v-12h12m68-44v-12h12"/>
        <path d="M76 300v12h12m53-72v12h12m68-10v12h12m71 29v12h12m68-52v12h12m68-54v12h12"/>
      </g>
      <g fill="none" stroke="#70d9ce" stroke-opacity=".86" stroke-width="1.3">
        <rect x="88" y="220" width="48" height="92" rx="3"/>
        <rect x="160" y="174" width="46" height="88" rx="3"/>
        <rect x="234" y="174" width="46" height="88" rx="3"/>
        <rect x="305" y="202" width="46" height="88" rx="3"/>
        <rect x="377" y="139" width="46" height="88" rx="3"/>
        <rect x="449" y="91" width="46" height="88" rx="3"/>
      </g>
      <g fill="#70d9ce">
        <circle cx="112" cy="267" r="3.6"/><circle cx="183" cy="218" r="3.6"/><circle cx="257" cy="218" r="3.6"/>
        <circle cx="328" cy="246" r="3.6"/><circle cx="400" cy="183" r="3.6"/><circle cx="472" cy="135" r="3.6"/>
      </g>
      <g fill="#9aadb8" font-family="ui-monospace, monospace" font-size="9" letter-spacing="1.1">
        <text x="28" y="42">DETECTION FIELD</text><text x="28" y="354">FRAME FLOW / MOT17</text><text x="530" y="354">X · Y</text>
      </g>
      <g stroke="#d6aa67" fill="#d6aa67"><circle cx="520" cy="82" r="3"/><circle cx="538" cy="82" r="3" opacity=".55"/></g>
      <path d="M518 82h-22" stroke="#d6aa67" stroke-width="1" stroke-dasharray="2 4"/>
    </svg>
    """


def render_sidebar(logo_svg):
    with st.sidebar:
        st.markdown(
            f'<div class="brand-lockup"><div class="brand-mark">{logo_svg}</div>'
            '<div><div class="brand-word">OMNITRACK</div><div class="brand-subtitle">Motion Intelligence Lab</div></div></div>',
            unsafe_allow_html=True,
        )
        st.markdown('<div class="side-rule"></div>', unsafe_allow_html=True)
        st.radio("Workspace navigation", NAV_ITEMS, key="page")
        st.markdown(
            '<div class="sidebar-foot"><span>●</span> LOCAL WORKSPACE<br/>MOT17 / TRACKING-BY-DETECTION<br/>CORE ENGINE · UNCHANGED</div>',
            unsafe_allow_html=True,
        )


def render_overview(dataset_path, sequence_paths):
    st.markdown('<div class="page-kicker">OBSERVATORY / 01 — SYSTEM OVERVIEW</div>', unsafe_allow_html=True)
    available = dataset_path.is_dir() and bool(sequence_paths)
    current_name = st.session_state.get("sequence_selection")
    selected = current_name if current_name in sequence_paths else None
    dataset_state = '<span class="ready-dot"></span>LOCAL DATA DETECTED' if available else '<span class="ready-dot waiting-dot"></span>AWAITING DATASET'
    selected_state = html.escape(selected) if selected else "No sequence selected"
    st.markdown(
        f'<section class="hero-shell"><div class="hero-copy"><div class="eyebrow">MULTI-OBJECT TRACKING / MOT17</div>'
        '<div class="hero-title">Motion,<br/><span>made legible.</span></div>'
        '<p>OmniTrack connects frame-level pedestrian detections into persistent tracks. A focused workstation for observing motion, assignment, and identity continuity.</p>'
        '<div class="hero-flow"><b>DETECTIONS</b><i>→</i><b>ASSOCIATION</b><i>→</i><b>TRACK IDS</b></div></div>'
        f'<div class="hero-figure">{render_hero_illustration()}<div class="hero-figure-note"><span>Association schematic</span><span>Not a result frame</span></div></div></section>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="overview-strip">'
        f'<div class="info-cell"><div class="info-label">Dataset state</div><div class="info-value">{dataset_state}</div></div>'
        f'<div class="info-cell"><div class="info-label">Sequences discovered</div><div class="info-value">{len(sequence_paths):02d} / LOCAL</div></div>'
        f'<div class="info-cell"><div class="info-label">Current selection</div><div class="info-value">{selected_state}</div></div>'
        '</div>',
        unsafe_allow_html=True,
    )
    if not available:
        render_empty_state(
            "DATA / 00",
            "The sequence field is waiting for MOT17.",
            f"Set the training directory in Tracking Workspace. Current path: {dataset_path}",
        )
    else:
        st.caption(f"Sequences are discovered from folders containing seqinfo.ini under {dataset_path}.")
    st.markdown(
        '<div class="feature-row">'
        '<div class="feature-cell"><div class="feature-index">01 / MOTION</div><h3>Estimate the next box</h3><p>Kalman modes carry a constant-velocity state between observations.</p></div>'
        '<div class="feature-cell"><div class="feature-index">02 / ASSIGNMENT</div><h3>Resolve frame links</h3><p>IoU gates candidate pairs; Greedy or Hungarian selects one-to-one matches.</p></div>'
        '<div class="feature-cell"><div class="feature-index">03 / APPEARANCE</div><h3>Compare color structure</h3><p>Full mode adds the existing two-part HSV histogram cost.</p></div>'
        '</div>',
        unsafe_allow_html=True,
    )
    if st.button("OPEN TRACKING WORKSPACE", type="primary", key="overview_open_workspace"):
        set_next_page("Tracking Workspace")


def render_tracking_workspace():
    st.markdown('<div class="page-kicker">WORKBENCH / 02 — TRACKING WORKSPACE</div>', unsafe_allow_html=True)
    st.title("Tracking Workspace")
    st.write("Choose a local MOT17 training folder, inspect its sequence metadata, then run the existing tracker.")
    dataset_text = st.text_input("MOT17 training directory", value="data/MOT17/train", key="dataset_path_text")
    dataset_path = resolve_dataset_path(dataset_text)
    sequence_paths = discover_sequences(dataset_path)
    if not dataset_path.is_dir():
        st.error(f"Dataset directory not found: {dataset_path}")
    elif not sequence_paths:
        st.error(f"No sequence folders containing seqinfo.ini were found in {dataset_path}.")
    else:
        st.caption(f"{len(sequence_paths)} sequence folders found · paths resolve from the repository root unless absolute.")
    selected_name = None
    selected_path = None
    sequence_info = None
    if sequence_paths:
        if st.session_state.get("sequence_selection") not in sequence_paths:
            st.session_state.pop("sequence_selection", None)
        selected_name = st.selectbox("Sequence", list(sequence_paths), key="sequence_selection")
        selected_path = sequence_paths[selected_name]
        try:
            sequence_info = read_sequence_info(selected_path)
        except (configparser.Error, OSError, ValueError, KeyError) as error:
            st.error(f"Sequence metadata could not be read: {error}")
        else:
            st.markdown(
                '<div class="metadata-strip">'
                f'<div class="info-cell"><div class="info-label">Sequence</div><div class="info-value">{html.escape(sequence_info["name"])}</div></div>'
                f'<div class="info-cell"><div class="info-label">Frames / rate</div><div class="info-value">{sequence_info["frame_count"]} / {sequence_info["frame_rate"]} FPS</div></div>'
                f'<div class="info-cell"><div class="info-label">Frame dimensions</div><div class="info-value">{sequence_info["width"]} × {sequence_info["height"]}</div></div>'
                '</div>',
                unsafe_allow_html=True,
            )
    st.markdown(
        '<div class="section-heading"><span class="section-number">02.1</span><span class="section-name">Tracking mode</span>'
        '<span class="section-aside">Four existing presets</span></div>',
        unsafe_allow_html=True,
    )
    st.session_state.setdefault("tracking_mode", "Full")
    mode_label = st.session_state["tracking_mode"]
    st.markdown(render_mode_cards(mode_label), unsafe_allow_html=True)
    mode_label = st.radio("Select tracking mode", list(MODE_DETAILS), horizontal=True, key="tracking_mode")
    st.caption("Mode descriptions follow the current tracker presets; the shared parameters load from configs/tracker_config.yaml.")
    try:
        parameters = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
        if not isinstance(parameters, dict):
            raise ValueError("The tracker configuration must contain a mapping.")
        config_error = None
    except (OSError, yaml.YAMLError, ValueError) as error:
        parameters = None
        config_error = error
    result_file = result_file_for(mode_label, selected_name) if selected_name else None
    run_ready = selected_path is not None and sequence_info is not None and config_error is None
    if config_error is not None:
        st.error(f"Tracker configuration could not be loaded from {CONFIG_PATH}: {config_error}")
    elif selected_path is not None and not (selected_path / "det" / "det.txt").is_file():
        st.error(f"Detection file not found: {selected_path / 'det' / 'det.txt'}")
        run_ready = False
    if st.button("RUN TRACKING", type="primary", disabled=not run_ready, key="run_tracking"):
        try:
            with st.spinner("Running the existing OmniTrack sequence runner…"):
                row_count = run_sequence(selected_path, result_file, mode=MODE_NAMES[mode_label], parameters=parameters)
        except Exception as error:
            st.error(f"Tracking failed: {error}")
        else:
            st.success("Tracking completed.")
            st.markdown(
                '<div class="result-ledger"><div class="technical-label">RUN RECORD / ACTUAL OUTPUT</div>'
                f'<p>Rows written: <strong>{row_count:,}</strong></p>'
                f'<p>Result file: <strong>{html.escape(str(result_file))}</strong></p></div>',
                unsafe_allow_html=True,
            )
    elif result_file is not None and result_file.is_file():
        st.markdown(
            '<div class="result-ledger"><div class="technical-label">SAVED RESULT / CURRENT SELECTION</div>'
            f'<p>Rows in file: <strong>{count_result_rows(result_file):,}</strong></p>'
            f'<p>Result file: <strong>{html.escape(str(result_file))}</strong></p></div>',
            unsafe_allow_html=True,
        )


def render_visual_results():
    st.markdown('<div class="page-kicker">RENDER BAY / 03 — VISUAL RESULTS</div>', unsafe_allow_html=True)
    st.title("Visual Results")
    selected_name = st.session_state.get("sequence_selection")
    mode_label = st.session_state.get("tracking_mode", "Full")
    dataset_path = resolve_dataset_path(st.session_state.get("dataset_path_text", "data/MOT17/train"))
    sequence_paths = discover_sequences(dataset_path)
    selected_path = sequence_paths.get(selected_name) if selected_name else None
    if selected_path is None:
        render_empty_state("TRACK / 01", "No sequence is selected.", "Choose a dataset and sequence in the Tracking Workspace first.")
        if st.button("GO TO TRACKING WORKSPACE", type="primary", key="visual_choose_sequence"):
            set_next_page("Tracking Workspace")
        return
    result_file = result_file_for(mode_label, selected_name)
    video_file = result_file.parent / f"{selected_name}.mp4"
    st.markdown(
        '<div class="metadata-strip">'
        f'<div class="info-cell"><div class="info-label">Sequence</div><div class="info-value">{html.escape(selected_name)}</div></div>'
        f'<div class="info-cell"><div class="info-label">Tracker mode</div><div class="info-value">{html.escape(mode_label.upper())}</div></div>'
        f'<div class="info-cell"><div class="info-label">Output root</div><div class="info-value">GUI / OUTPUT</div></div>'
        '</div>',
        unsafe_allow_html=True,
    )
    if not result_file.is_file():
        render_empty_state("RESULT / 00", "No tracking file for this selection.", "Run tracking in the workspace to create the sequence result.")
        if st.button("OPEN TRACKING WORKSPACE", type="primary", key="visual_run_sequence"):
            set_next_page("Tracking Workspace")
        return
    row_count = count_result_rows(result_file)
    st.markdown(
        '<div class="result-ledger"><div class="technical-label">RESULT FILE</div>'
        f'<p>Rows: <strong>{row_count:,}</strong></p><p>Path: <strong>{html.escape(str(result_file))}</strong></p></div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="section-heading"><span class="section-number">03.1</span><span class="section-name">Rendered sequence</span>'
        '<span class="section-aside">Existing visualization pipeline</span></div>',
        unsafe_allow_html=True,
    )
    if st.button("GENERATE TRACKING VIDEO", type="primary", key="generate_tracking_video"):
        image_directory = selected_path / "img1"
        if not image_directory.is_dir():
            st.error("Video rendering requires the MOT17 images in the selected sequence's img1/ directory.")
        else:
            try:
                with st.spinner("Rendering frames with the existing visualization module…"):
                    render_sequence(selected_path, result_file, video_file)
            except Exception as error:
                st.error(f"Video generation failed: {error}")
            else:
                st.success(f"Video generated inside the GUI output folder: {video_file}")
    if video_file.is_file():
        st.video(video_file.read_bytes())
    else:
        render_empty_state("VIDEO / 00", "No rendered video yet.", "Generate a video from the saved result when sequence images are available.")


def render_evaluation():
    st.markdown('<div class="page-kicker">METRIC ROOM / 04 — EVALUATION</div>', unsafe_allow_html=True)
    st.title("Evaluation")
    selected_name = st.session_state.get("sequence_selection")
    mode_label = st.session_state.get("tracking_mode", "Full")
    dataset_path = resolve_dataset_path(st.session_state.get("dataset_path_text", "data/MOT17/train"))
    sequence_paths = discover_sequences(dataset_path)
    selected_path = sequence_paths.get(selected_name) if selected_name else None
    if selected_path is None:
        render_empty_state("EVAL / 01", "Evaluation is waiting for a sequence.", "Select a MOT17 sequence and run tracking in the workspace.")
        if st.button("GO TO TRACKING WORKSPACE", type="primary", key="evaluation_choose_sequence"):
            set_next_page("Tracking Workspace")
        return
    detector = selected_name.rsplit("-", 1)[-1].upper()
    result_file = result_file_for(mode_label, selected_name)
    result_directory = result_file.parent
    st.markdown(
        '<div class="metadata-strip">'
        f'<div class="info-cell"><div class="info-label">Sequence</div><div class="info-value">{html.escape(selected_name)}</div></div>'
        f'<div class="info-cell"><div class="info-label">Detector family</div><div class="info-value">{html.escape(detector)}</div></div>'
        f'<div class="info-cell"><div class="info-label">Tracker mode</div><div class="info-value">{html.escape(mode_label.upper())}</div></div>'
        '</div>',
        unsafe_allow_html=True,
    )
    if not result_file.is_file():
        render_empty_state("EVAL / 00", "No tracking result is available.", "Run the selected mode before evaluating this sequence.")
        if st.button("OPEN TRACKING WORKSPACE", type="primary", key="evaluation_run_sequence"):
            set_next_page("Tracking Workspace")
        return
    ground_truth_file = selected_path / "gt" / "gt.txt"
    if not ground_truth_file.is_file():
        st.error(f"Ground-truth file not found: {ground_truth_file}")
        return
    if detector not in DETECTORS:
        st.error(f"Unsupported detector family in sequence name: {selected_name}")
        return
    st.caption("Evaluation uses the selected sequence and its detector family only. Metrics are returned by TrackEval.")
    if st.button("EVALUATE RESULTS", type="primary", key="evaluate_results"):
        evaluation_directory = result_directory / "evaluation"
        try:
            with st.spinner("TrackEval is evaluating the saved result…"):
                rows = evaluate_results(dataset_path, result_directory, evaluation_directory, detector=detector)
        except RuntimeError as error:
            if "Install TrackEval" in str(error):
                st.warning("TrackEval is not installed. Add the existing project extra with: python -m pip install -e '.[evaluation]'")
            else:
                st.error(f"Evaluation failed: {error}")
        except Exception as error:
            st.error(f"Evaluation failed: {error}")
        else:
            result = next((row for row in rows if row["sequence"] == selected_name), None)
            if result is None:
                result = next((row for row in rows if row["sequence"] == "COMBINED_SEQ"), None)
            if result is None:
                st.error("TrackEval returned no row for the selected sequence.")
            else:
                st.success("TrackEval evaluation completed.")
                columns = st.columns(3)
                for column, metric in zip(columns, ("MOTA", "IDF1", "HOTA")):
                    column.markdown(
                        f'<div class="metric-card"><div class="metric-label">{metric}</div>'
                        f'<div class="metric-value">{result[metric] * 100:.2f}<span>%</span></div></div>',
                        unsafe_allow_html=True,
                    )
                st.caption(f"Returned for {result['sequence']} · {detector} · {mode_label}")


st.set_page_config(page_title="OMNITRACK — Motion Intelligence", layout="wide", initial_sidebar_state="expanded")
st.session_state.setdefault("dataset_path_text", "data/MOT17/train")
if "next_page" in st.session_state:
    st.session_state["page"] = st.session_state.pop("next_page")
st.session_state.setdefault("page", "Overview")
render_styles()
logo_svg = (GUI_ROOT / "assets" / "logo.svg").read_text(encoding="utf-8")
render_sidebar(logo_svg)
st.markdown('<div class="page-kicker">OMNITRACK / MOT17 · LOCAL EXPERIMENT</div>', unsafe_allow_html=True)
st.title("OmniTrack MOT — Multi-Object Tracking System")
dataset_path = resolve_dataset_path(st.session_state["dataset_path_text"])
sequence_paths = discover_sequences(dataset_path)

if st.session_state["page"] == "Overview":
    render_overview(dataset_path, sequence_paths)
elif st.session_state["page"] == "Tracking Workspace":
    render_tracking_workspace()
elif st.session_state["page"] == "Visual Results":
    render_visual_results()
else:
    render_evaluation()
