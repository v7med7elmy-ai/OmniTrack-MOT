"""
OmniTrack-MOT | Cyber-Dark Desktop Tracking Studio (CustomTkinter)
Place this file in the root of your OmniTrack-MOT repository and run:
    pip install customtkinter pillow
    python gui_app.py
"""

from __future__ import annotations

import queue
import sys
import threading
import time
from collections import defaultdict, deque
from pathlib import Path
from tkinter import filedialog

import cv2
import customtkinter as ctk
import numpy as np
from PIL import Image

try:
    import yaml
except ImportError:
    yaml = None

# Ensure src/omitrack is importable even without editable install
GUI_DIR = Path(__file__).resolve().parent
ROOT = GUI_DIR.parent
GUI_OUTPUT = GUI_DIR / "output"
DEMO_VIDEO = GUI_DIR / "assets" / "OmniTrack-MOT-Demo.mp4"
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from omitrack.tracker import PRESETS, build_tracker
from omitrack.visualize import draw_tracks

# =============================================================================
# THEME PALETTE — CYBER OBSIDIAN
# =============================================================================
COLORS = {
    "bg": "#060913",
    "surface": "#0C1222",
    "card": "#111A2E",
    "card_hover": "#16223C",
    "border": "#1E2D4A",
    "cyan": "#00D4FF",
    "cyan_dim": "#0284C7",
    "violet": "#8B5CF6",
    "emerald": "#10B981",
    "amber": "#F59E0B",
    "rose": "#F43F5E",
    "text": "#F8FAFC",
    "muted": "#94A3B8",
    "dim": "#64748B",
}

MODE_DESCRIPTIONS = {
    "basic": "Last Box  •  IoU + Greedy",
    "kalman": "Kalman Motion  •  IoU + Greedy",
    "hungarian": "Kalman Motion  •  Gated Hungarian",
    "full": "Kalman  •  Hungarian  •  CLAHE + HSV Re-ID",
}


def load_default_config() -> dict:
    defaults = {
        "iou_thresh": 0.30,
        "max_age": 30,
        "min_hits": 3,
        "appearance_weight": 0.50,
        "feature_momentum": 0.10,
    }
    cfg_path = ROOT / "configs" / "tracker_config.yaml"
    if yaml is not None and cfg_path.is_file():
        try:
            loaded = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
            if isinstance(loaded, dict):
                defaults.update(loaded)
        except Exception:
            pass
    return defaults


class KPICard(ctk.CTkFrame):
    """Glass-inspired telemetry card with colored top accent bar."""

    def __init__(self, master, title: str, initial_value: str, accent: str, **kwargs):
        super().__init__(
            master,
            fg_color=COLORS["card"],
            corner_radius=14,
            border_width=1,
            border_color=COLORS["border"],
            **kwargs,
        )
        self.accent_bar = ctk.CTkFrame(self, height=4, fg_color=accent, corner_radius=2)
        self.accent_bar.pack(fill="x", padx=12, pady=(8, 4))

        self.title_lbl = ctk.CTkLabel(
            self,
            text=title.upper(),
            font=ctk.CTkFont(family="Consolas", size=11, weight="bold"),
            text_color=COLORS["muted"],
            anchor="w",
        )
        self.title_lbl.pack(fill="x", padx=14, pady=(2, 0))

        self.value_lbl = ctk.CTkLabel(
            self,
            text=initial_value,
            font=ctk.CTkFont(family="Consolas", size=24, weight="bold"),
            text_color=COLORS["text"],
            anchor="w",
        )
        self.value_lbl.pack(fill="x", padx=14, pady=(2, 12))

    def set_value(self, text: str, color: str | None = None):
        self.value_lbl.configure(text=text)
        if color:
            self.value_lbl.configure(text_color=color)


class OmniTrackStudioApp(ctk.CTk):
    def __init__(self):
        super().__init__()

        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("dark-blue")

        self.title("OmniTrack-MOT  |  AI Tracking Studio")
        self.geometry("1420x860")
        self.minsize(1160, 720)
        self.configure(fg_color=COLORS["bg"])

        # State & threading
        self.defaults = load_default_config()
        self.running = False
        self.worker_thread: threading.Thread | None = None
        self.frame_queue: queue.Queue = queue.Queue(maxsize=2)
        self.latest_bgr_frame: np.ndarray | None = None
        self.reset_requested = threading.Event()
        self.yolo_cache: dict = {}
        self.selected_video_path: str | None = None
        self.pulse_state = 0
        self.status_mode = "STANDBY"  # STANDBY | LOADING | LIVE | ERROR

        # Keep image references alive for Tk
        self._viewport_ctk_img = None
        self._report_ctk_img = None

        self._build_header()
        self._build_body()
        self._animate_pulse()
        self._poll_frames()

        self.protocol("WM_DELETE_WINDOW", self._on_close)

    # =========================================================================
    # HEADER BAR
    # =========================================================================
    def _build_header(self):
        header = ctk.CTkFrame(
            self,
            height=68,
            fg_color=COLORS["surface"],
            corner_radius=0,
            border_width=1,
            border_color=COLORS["border"],
        )
        header.pack(fill="x", side="top")
        header.pack_propagate(False)

        # Left Brand Block
        brand_frame = ctk.CTkFrame(header, fg_color="transparent")
        brand_frame.pack(side="left", padx=20)

        logo_badge = ctk.CTkLabel(
            brand_frame,
            text="◎",
            font=ctk.CTkFont(size=28, weight="bold"),
            text_color=COLORS["cyan"],
        )
        logo_badge.pack(side="left", padx=(0, 10))

        title_col = ctk.CTkFrame(brand_frame, fg_color="transparent")
        title_col.pack(side="left")

        ctk.CTkLabel(
            title_col,
            text="OMNITRACK-MOT",
            font=ctk.CTkFont(family="Segoe UI", size=19, weight="bold"),
            text_color=COLORS["text"],
        ).pack(anchor="w")

        ctk.CTkLabel(
            title_col,
            text="MULTI-OBJECT TRACKING COMMAND STUDIO",
            font=ctk.CTkFont(family="Consolas", size=10, weight="bold"),
            text_color=COLORS["cyan"],
        ).pack(anchor="w")

        # Center Navigation Tabs
        self.nav_var = ctk.StringVar(value="LIVE STUDIO")
        self.nav_switch = ctk.CTkSegmentedButton(
            header,
            values=["LIVE STUDIO", "BENCHMARKS & REPORT", "ARCHITECTURE"],
            variable=self.nav_var,
            command=self._switch_page,
            font=ctk.CTkFont(family="Segoe UI", size=12, weight="bold"),
            fg_color=COLORS["bg"],
            selected_color=COLORS["cyan_dim"],
            selected_hover_color=COLORS["cyan"],
            unselected_color=COLORS["card"],
            unselected_hover_color=COLORS["card_hover"],
            corner_radius=10,
            height=36,
        )
        self.nav_switch.pack(side="left", expand=True, padx=20)

        # Right Animated Status Pill
        self.status_pill = ctk.CTkFrame(
            header,
            fg_color=COLORS["card"],
            corner_radius=20,
            border_width=1,
            border_color=COLORS["border"],
        )
        self.status_pill.pack(side="right", padx=20)

        self.pulse_dot = ctk.CTkLabel(
            self.status_pill,
            text="●",
            font=ctk.CTkFont(size=14),
            text_color=COLORS["dim"],
        )
        self.pulse_dot.pack(side="left", padx=(12, 6), pady=6)

        self.status_label = ctk.CTkLabel(
            self.status_pill,
            text="ENGINE STANDBY",
            font=ctk.CTkFont(family="Consolas", size=11, weight="bold"),
            text_color=COLORS["muted"],
        )
        self.status_label.pack(side="left", padx=(0, 14), pady=6)

    # =========================================================================
    # MAIN BODY (SIDEBAR + PAGE CONTAINER)
    # =========================================================================
    def _build_body(self):
        body = ctk.CTkFrame(self, fg_color="transparent")
        body.pack(fill="both", expand=True)

        self._build_sidebar(body)

        self.page_container = ctk.CTkFrame(body, fg_color="transparent")
        self.page_container.pack(side="left", fill="both", expand=True, padx=16, pady=16)

        self.pages = {
            "LIVE STUDIO": self._build_live_page(self.page_container),
            "BENCHMARKS & REPORT": self._build_benchmarks_page(self.page_container),
            "ARCHITECTURE": self._build_arch_page(self.page_container),
        }
        self._switch_page("LIVE STUDIO")

    # =========================================================================
    # SIDEBAR COMMAND DECK
    # =========================================================================
    def _build_sidebar(self, parent):
        sidebar = ctk.CTkScrollableFrame(
            parent,
            width=310,
            fg_color=COLORS["surface"],
            corner_radius=0,
            border_width=1,
            border_color=COLORS["border"],
            scrollbar_button_color=COLORS["border"],
            scrollbar_button_hover_color=COLORS["cyan_dim"],
        )
        sidebar.pack(side="left", fill="y")

        # --- SECTION 1: PIPELINE MODE ---
        self._section_title(sidebar, "⚡ TRACKING PIPELINE")

        self.mode_var = ctk.StringVar(value="full")
        mode_menu = ctk.CTkOptionMenu(
            sidebar,
            values=["full", "hungarian", "kalman", "basic"],
            variable=self.mode_var,
            command=self._on_mode_change,
            fg_color=COLORS["card"],
            button_color=COLORS["cyan_dim"],
            button_hover_color=COLORS["cyan"],
            dropdown_fg_color=COLORS["card"],
            font=ctk.CTkFont(family="Consolas", size=13, weight="bold"),
            height=36,
            corner_radius=10,
        )
        mode_menu.pack(fill="x", padx=14, pady=(4, 6))

        self.mode_desc_lbl = ctk.CTkLabel(
            sidebar,
            text=MODE_DESCRIPTIONS["full"],
            font=ctk.CTkFont(family="Consolas", size=11),
            text_color=COLORS["cyan"],
            fg_color=COLORS["card"],
            corner_radius=8,
            height=30,
        )
        self.mode_desc_lbl.pack(fill="x", padx=14, pady=(0, 12))

        # --- SECTION 2: INPUT STREAM ---
        self._section_title(sidebar, "🎥 INPUT STREAM")

        self.source_var = ctk.StringVar(value="Webcam")
        src_seg = ctk.CTkSegmentedButton(
            sidebar,
            values=["Webcam", "Demo MP4", "File"],
            variable=self.source_var,
            command=self._on_source_change,
            fg_color=COLORS["bg"],
            selected_color=COLORS["violet"],
            unselected_color=COLORS["card"],
            font=ctk.CTkFont(size=12, weight="bold"),
            height=32,
        )
        src_seg.pack(fill="x", padx=14, pady=(4, 8))

        self.source_detail_frame = ctk.CTkFrame(sidebar, fg_color="transparent")
        self.source_detail_frame.pack(fill="x", padx=14, pady=(0, 10))

        self.cam_idx_var = ctk.StringVar(value="0")
        self.cam_row = ctk.CTkFrame(self.source_detail_frame, fg_color="transparent")
        ctk.CTkLabel(
            self.cam_row,
            text="Camera Index:",
            font=ctk.CTkFont(size=12),
            text_color=COLORS["muted"],
        ).pack(side="left")
        ctk.CTkEntry(
            self.cam_row,
            textvariable=self.cam_idx_var,
            width=60,
            fg_color=COLORS["card"],
            border_color=COLORS["border"],
            justify="center",
        ).pack(side="right")

        self.browse_btn = ctk.CTkButton(
            self.source_detail_frame,
            text="📁 Browse Video File...",
            command=self._browse_video,
            fg_color=COLORS["card"],
            hover_color=COLORS["card_hover"],
            border_width=1,
            border_color=COLORS["violet"],
            height=32,
        )
        self.file_lbl = ctk.CTkLabel(
            self.source_detail_frame,
            text="No file selected",
            font=ctk.CTkFont(family="Consolas", size=10),
            text_color=COLORS["dim"],
            wraplength=260,
        )
        self._on_source_change("Webcam")

        # --- SECTION 3: HYPERPARAMETERS ---
        self._section_title(sidebar, "🎛️ TRACKER HYPERPARAMETERS")

        self.iou_var, _ = self._add_slider(
            sidebar, "IoU Gate Threshold", 0.05, 0.90, float(self.defaults["iou_thresh"]), "{:.2f}"
        )
        self.max_age_var, _ = self._add_slider(
            sidebar, "Max Age (Frames)", 1, 90, int(self.defaults["max_age"]), "{:.0f}", is_int=True
        )
        self.min_hits_var, _ = self._add_slider(
            sidebar, "Min Hits to Confirm", 1, 10, int(self.defaults["min_hits"]), "{:.0f}", is_int=True
        )
        self.app_weight_var, self.app_weight_slider = self._add_slider(
            sidebar, "Appearance Weight", 0.00, 1.00, float(self.defaults["appearance_weight"]), "{:.2f}"
        )
        self.momentum_var, self.momentum_slider = self._add_slider(
            sidebar, "Feature EMA Momentum", 0.00, 1.00, float(self.defaults["feature_momentum"]), "{:.2f}"
        )

        # --- SECTION 4: YOLO DETECTOR ---
        self._section_title(sidebar, "🤖 YOLO DETECTOR")

        self.model_var = ctk.StringVar(value="yolov8n.pt")
        ctk.CTkEntry(
            sidebar,
            textvariable=self.model_var,
            placeholder_text="yolov8n.pt",
            fg_color=COLORS["card"],
            border_color=COLORS["border"],
            font=ctk.CTkFont(family="Consolas", size=12),
            height=34,
        ).pack(fill="x", padx=14, pady=(4, 8))

        self.conf_var, _ = self._add_slider(
            sidebar, "Detection Confidence", 0.10, 0.95, 0.50, "{:.2f}"
        )

        # --- SECTION 5: ACTION CONTROLS ---
        self._section_title(sidebar, "🚀 ENGINE CONTROLS")

        self.start_btn = ctk.CTkButton(
            sidebar,
            text="▶  START TRACKING ENGINE",
            command=self._start_engine,
            fg_color=COLORS["cyan_dim"],
            hover_color=COLORS["cyan"],
            text_color="#FFFFFF",
            font=ctk.CTkFont(family="Segoe UI", size=13, weight="bold"),
            height=42,
            corner_radius=12,
        )
        self.start_btn.pack(fill="x", padx=14, pady=(4, 8))

        self.stop_btn = ctk.CTkButton(
            sidebar,
            text="■  STOP ENGINE",
            command=self._stop_engine,
            fg_color=COLORS["card"],
            hover_color=COLORS["rose"],
            border_width=1,
            border_color=COLORS["rose"],
            text_color=COLORS["text"],
            font=ctk.CTkFont(family="Segoe UI", size=12, weight="bold"),
            height=36,
            corner_radius=10,
            state="disabled",
        )
        self.stop_btn.pack(fill="x", padx=14, pady=(0, 8))

        util_row = ctk.CTkFrame(sidebar, fg_color="transparent")
        util_row.pack(fill="x", padx=14, pady=(0, 16))
        util_row.grid_columnconfigure((0, 1), weight=1)

        ctk.CTkButton(
            util_row,
            text="📸 Snapshot",
            command=self._save_snapshot,
            fg_color=COLORS["card"],
            hover_color=COLORS["card_hover"],
            border_width=1,
            border_color=COLORS["border"],
            height=34,
        ).grid(row=0, column=0, sticky="ew", padx=(0, 4))

        ctk.CTkButton(
            util_row,
            text="↺ Reset IDs",
            command=self._request_reset,
            fg_color=COLORS["card"],
            hover_color=COLORS["card_hover"],
            border_width=1,
            border_color=COLORS["border"],
            height=34,
        ).grid(row=0, column=1, sticky="ew", padx=(4, 0))

    def _section_title(self, parent, text: str):
        ctk.CTkLabel(
            parent,
            text=text,
            font=ctk.CTkFont(family="Consolas", size=11, weight="bold"),
            text_color=COLORS["muted"],
            anchor="w",
        ).pack(fill="x", padx=14, pady=(14, 4))

    def _add_slider(self, parent, label: str, vmin: float, vmax: float, default: float, fmt: str, is_int: bool = False):
        row = ctk.CTkFrame(parent, fg_color="transparent")
        row.pack(fill="x", padx=14, pady=(2, 0))

        ctk.CTkLabel(
            row, text=label, font=ctk.CTkFont(size=12), text_color=COLORS["text"]
        ).pack(side="left")

        val_lbl = ctk.CTkLabel(
            row,
            text=fmt.format(default),
            font=ctk.CTkFont(family="Consolas", size=12, weight="bold"),
            text_color=COLORS["cyan"],
        )
        val_lbl.pack(side="right")

        var = ctk.DoubleVar(value=default)

        def on_slide(v):
            val = round(v) if is_int else v
            val_lbl.configure(text=fmt.format(val))
            self._update_formula_display()

        slider = ctk.CTkSlider(
            parent,
            from_=vmin,
            to=vmax,
            variable=var,
            number_of_steps=int(vmax - vmin) if is_int else int(round((vmax - vmin) / 0.05)),
            command=on_slide,
            progress_color=COLORS["cyan"],
            button_color=COLORS["text"],
            button_hover_color=COLORS["cyan"],
            fg_color=COLORS["card"],
            height=16,
        )
        slider.pack(fill="x", padx=14, pady=(2, 8))
        return var, slider

    # =========================================================================
    # PAGE 1: LIVE STUDIO
    # =========================================================================
    def _build_live_page(self, parent):
        page = ctk.CTkFrame(parent, fg_color="transparent")

        # KPI Row
        kpi_row = ctk.CTkFrame(page, fg_color="transparent")
        kpi_row.pack(fill="x", pady=(0, 14))
        kpi_row.grid_columnconfigure((0, 1, 2, 3), weight=1)

        self.kpi_fps = KPICard(kpi_row, "Inference Speed", "0.0 FPS", COLORS["cyan"])
        self.kpi_fps.grid(row=0, column=0, sticky="ew", padx=(0, 8))

        self.kpi_active = KPICard(kpi_row, "Active Tracks", "0", COLORS["emerald"])
        self.kpi_active.grid(row=0, column=1, sticky="ew", padx=8)

        self.kpi_lost = KPICard(kpi_row, "Occluded / Lost", "0", COLORS["amber"])
        self.kpi_lost.grid(row=0, column=2, sticky="ew", padx=8)

        self.kpi_total = KPICard(kpi_row, "Unique IDs Seen", "0", COLORS["violet"])
        self.kpi_total.grid(row=0, column=3, sticky="ew", padx=(8, 0))

        # Viewport Monitor Card
        monitor = ctk.CTkFrame(
            page,
            fg_color=COLORS["surface"],
            corner_radius=16,
            border_width=1,
            border_color=COLORS["border"],
        )
        monitor.pack(fill="both", expand=True)

        hud = ctk.CTkFrame(monitor, height=36, fg_color=COLORS["card"], corner_radius=12)
        hud.pack(fill="x", padx=10, pady=(10, 6))
        hud.pack_propagate(False)

        self.hud_left = ctk.CTkLabel(
            hud,
            text="● VIEWPORT  //  MODE: FULL",
            font=ctk.CTkFont(family="Consolas", size=11, weight="bold"),
            text_color=COLORS["cyan"],
        )
        self.hud_left.pack(side="left", padx=14)

        self.hud_right = ctk.CTkLabel(
            hud,
            text="READY FOR STREAM",
            font=ctk.CTkFont(family="Consolas", size=11),
            text_color=COLORS["muted"],
        )
        self.hud_right.pack(side="right", padx=14)

        self.viewport_label = ctk.CTkLabel(
            monitor,
            text="◎  OMNITRACK-MOT ENGINE STANDBY\n\nSelect your Tracking Mode & Input Stream on the left,\nthen press  ▶ START TRACKING ENGINE",
            font=ctk.CTkFont(family="Segoe UI", size=15),
            text_color=COLORS["muted"],
            fg_color="#050810",
            corner_radius=12,
        )
        self.viewport_label.pack(fill="both", expand=True, padx=10, pady=(0, 10))

        # Footer Log Strip
        self.footer_log = ctk.CTkLabel(
            page,
            text="System Ready • Modular SORT + Gated Hungarian + Two-Part HSV Re-ID",
            font=ctk.CTkFont(family="Consolas", size=11),
            text_color=COLORS["dim"],
            anchor="w",
        )
        self.footer_log.pack(fill="x", pady=(8, 0))

        return page

    # =========================================================================
    # PAGE 2: BENCHMARKS & REPORT
    # =========================================================================
    def _build_benchmarks_page(self, parent):
        page = ctk.CTkScrollableFrame(parent, fg_color="transparent")

        top_grid = ctk.CTkFrame(page, fg_color="transparent")
        top_grid.pack(fill="x", pady=(0, 14))
        top_grid.grid_columnconfigure((0, 1), weight=1)

        # Card 1: MOT17 Detector Families
        c1 = ctk.CTkFrame(
            top_grid,
            fg_color=COLORS["card"],
            corner_radius=16,
            border_width=1,
            border_color=COLORS["border"],
        )
        c1.grid(row=0, column=0, sticky="nsew", padx=(0, 8))

        ctk.CTkLabel(
            c1,
            text="🏆  MOT17 DETECTOR FAMILIES (HUNGARIAN)",
            font=ctk.CTkFont(family="Consolas", size=13, weight="bold"),
            text_color=COLORS["cyan"],
            anchor="w",
        ).pack(fill="x", padx=18, pady=(16, 4))

        ctk.CTkLabel(
            c1,
            text="TrackEval metrics across 7 MOT17 training sequences",
            font=ctk.CTkFont(size=12),
            text_color=COLORS["muted"],
            anchor="w",
        ).pack(fill="x", padx=18, pady=(0, 12))

        det_data = [
            ("SDP   (IDF1 62.21% | HOTA 51.58%)", 63.05, COLORS["emerald"]),
            ("FRCNN (IDF1 53.66% | HOTA 46.94%)", 48.68, COLORS["cyan"]),
            ("DPM   (IDF1 33.33% | HOTA 27.54%)", 20.50, COLORS["amber"]),
        ]
        for label, val, col in det_data:
            self._add_metric_bar(c1, label, val, col)

        # Card 2: 4-Mode Ablation
        c2 = ctk.CTkFrame(
            top_grid,
            fg_color=COLORS["card"],
            corner_radius=16,
            border_width=1,
            border_color=COLORS["border"],
        )
        c2.grid(row=0, column=1, sticky="nsew", padx=(8, 0))

        ctk.CTkLabel(
            c2,
            text="🔬  4-MODE ABLATION (MOT17-02-FRCNN)",
            font=ctk.CTkFont(family="Consolas", size=13, weight="bold"),
            text_color=COLORS["violet"],
            anchor="w",
        ).pack(fill="x", padx=18, pady=(16, 4))

        ctk.CTkLabel(
            c2,
            text="Identity Preservation (IDF1) comparison across modes",
            font=ctk.CTkFont(size=12),
            text_color=COLORS["muted"],
            anchor="w",
        ).pack(fill="x", padx=18, pady=(0, 12))

        mode_data = [
            ("Basic     (MOTA 32.30% | HOTA 35.26%)", 40.25, COLORS["cyan"]),
            ("Kalman    (MOTA 32.28% | HOTA 35.20%)", 39.92, COLORS["violet"]),
            ("Full      (MOTA 32.29% | HOTA 35.01%)", 39.87, COLORS["emerald"]),
            ("Hungarian (MOTA 32.13% | HOTA 34.95%)", 39.61, COLORS["amber"]),
        ]
        for label, val, col in mode_data:
            self._add_metric_bar(c2, label, val, col)

        # Report Figures Interactive Viewer
        viewer_card = ctk.CTkFrame(
            page,
            fg_color=COLORS["card"],
            corner_radius=16,
            border_width=1,
            border_color=COLORS["border"],
        )
        viewer_card.pack(fill="both", expand=True)

        top_bar = ctk.CTkFrame(viewer_card, fg_color="transparent")
        top_bar.pack(fill="x", padx=18, pady=(14, 10))

        ctk.CTkLabel(
            top_bar,
            text="📈  PROJECT REPORT FIGURES & DIAGNOSTIC SAMPLES",
            font=ctk.CTkFont(family="Consolas", size=13, weight="bold"),
            text_color=COLORS["text"],
        ).pack(side="left")

        self.report_files = {
            "Ablation Chart": ROOT / "report" / "ablation.png",
            "Parameter Sweeps": ROOT / "report" / "parameter_sweeps.png",
            "Success Sample": ROOT / "outputs" / "visualization" / "samples" / "success_000004.jpg",
            "ID Switch Sample": ROOT / "outputs" / "visualization" / "samples" / "id_switch_000145.jpg",
        }

        self.fig_switch = ctk.CTkSegmentedButton(
            top_bar,
            values=list(self.report_files.keys()),
            command=self._load_report_image,
            fg_color=COLORS["bg"],
            selected_color=COLORS["cyan_dim"],
            unselected_color=COLORS["surface"],
            font=ctk.CTkFont(size=11, weight="bold"),
        )
        self.fig_switch.set("Ablation Chart")
        self.fig_switch.pack(side="right")

        self.report_img_lbl = ctk.CTkLabel(
            viewer_card,
            text="",
            fg_color="#050810",
            corner_radius=12,
            height=420,
        )
        self.report_img_lbl.pack(fill="both", expand=True, padx=18, pady=(0, 18))
        self._load_report_image("Ablation Chart")

        return page

    def _add_metric_bar(self, parent, title: str, pct: float, color: str):
        wrap = ctk.CTkFrame(parent, fg_color="transparent")
        wrap.pack(fill="x", padx=18, pady=(0, 12))

        row = ctk.CTkFrame(wrap, fg_color="transparent")
        row.pack(fill="x")
        ctk.CTkLabel(
            row, text=title, font=ctk.CTkFont(family="Consolas", size=11), text_color=COLORS["text"]
        ).pack(side="left")
        ctk.CTkLabel(
            row,
            text=f"{pct:.2f}%",
            font=ctk.CTkFont(family="Consolas", size=11, weight="bold"),
            text_color=color,
        ).pack(side="right")

        bar = ctk.CTkProgressBar(wrap, height=10, progress_color=color, fg_color=COLORS["bg"])
        bar.set(min(max(pct / 100.0, 0.0), 1.0))
        bar.pack(fill="x", pady=(4, 0))

    def _load_report_image(self, key: str):
        path = self.report_files.get(key)
        if path and path.is_file():
            img = Image.open(path)
            max_w, max_h = 920, 420
            img.thumbnail((max_w, max_h), Image.Resampling.LANCZOS)
            self._report_ctk_img = ctk.CTkImage(light_image=img, dark_image=img, size=img.size)
            self.report_img_lbl.configure(image=self._report_ctk_img, text="")
        else:
            self.report_img_lbl.configure(
                image=None,
                text=f"File not found:\n{path}",
                text_color=COLORS["amber"],
            )

    # =========================================================================
    # PAGE 3: ARCHITECTURE
    # =========================================================================
    def _build_arch_page(self, parent):
        page = ctk.CTkScrollableFrame(parent, fg_color="transparent")

        intro = ctk.CTkFrame(
            page,
            fg_color=COLORS["card"],
            corner_radius=16,
            border_width=1,
            border_color=COLORS["cyan_dim"],
        )
        intro.pack(fill="x", pady=(0, 14))

        ctk.CTkLabel(
            intro,
            text="🧠  MODULAR TRACKING-BY-DETECTION ARCHITECTURE",
            font=ctk.CTkFont(family="Consolas", size=14, weight="bold"),
            text_color=COLORS["cyan"],
            anchor="w",
        ).pack(fill="x", padx=20, pady=(16, 6))

        ctk.CTkLabel(
            intro,
            text=(
                "Detection (MOT17 / YOLOv8)  →  Kalman Motion Prediction  →  "
                "Vectorized IoU + Appearance Cost Matrix  →  Gated Hungarian Assignment  →  Track Lifecycle"
            ),
            font=ctk.CTkFont(family="Segoe UI", size=13),
            text_color=COLORS["text"],
            anchor="w",
            wraplength=980,
        ).pack(fill="x", padx=20, pady=(0, 16))

        # 4 Module Cards
        grid = ctk.CTkFrame(page, fg_color="transparent")
        grid.pack(fill="x", pady=(0, 14))
        grid.grid_columnconfigure((0, 1), weight=1)

        modules = [
            (
                "01 • MOTION MODEL",
                "src/omitrack/kalman.py",
                "Constant-velocity KalmanBox predicting pedestrian bounding box trajectories across short occlusions and correcting state on matched detections.",
                COLORS["cyan"],
            ),
            (
                "02 • DATA ASSOCIATION",
                "src/omitrack/association.py",
                "Vectorized IoU overlap matrix with IoU gating threshold + SciPy linear_sum_assignment (Hungarian) and Greedy fallback for optimal 1-to-1 matching.",
                COLORS["violet"],
            ),
            (
                "03 • APPEARANCE RE-ID",
                "src/omitrack/appearance.py",
                "64×128 person crops enhanced with LAB-space CLAHE, split into upper/lower body HSV histograms, compared via Bhattacharyya distance with EMA updates.",
                COLORS["emerald"],
            ),
            (
                "04 • CORE TRACKER",
                "src/omitrack/tracker.py",
                "Orchestrates the 4 presets (Basic, Kalman, Hungarian, Full), confirms tracks after min_hits, retains occluded tracks up to max_age, and tracks reappeared IDs.",
                COLORS["amber"],
            ),
        ]

        for idx, (title, filepath, desc, color) in enumerate(modules):
            card = ctk.CTkFrame(
                grid,
                fg_color=COLORS["card"],
                corner_radius=14,
                border_width=1,
                border_color=COLORS["border"],
            )
            card.grid(row=idx // 2, column=idx % 2, sticky="nsew", padx=6, pady=6)

            ctk.CTkFrame(card, height=4, fg_color=color, corner_radius=2).pack(fill="x", padx=14, pady=(10, 6))
            ctk.CTkLabel(
                card, text=title, font=ctk.CTkFont(family="Consolas", size=13, weight="bold"), text_color=color, anchor="w"
            ).pack(fill="x", padx=16)
            ctk.CTkLabel(
                card, text=filepath, font=ctk.CTkFont(family="Consolas", size=11), text_color=COLORS["dim"], anchor="w"
            ).pack(fill="x", padx=16, pady=(0, 8))
            ctk.CTkLabel(
                card,
                text=desc,
                font=ctk.CTkFont(size=12),
                text_color=COLORS["text"],
                anchor="w",
                justify="left",
                wraplength=440,
            ).pack(fill="x", padx=16, pady=(0, 16))

        # Dynamic Live Cost Formula Card
        formula_card = ctk.CTkFrame(
            page,
            fg_color=COLORS["card"],
            corner_radius=16,
            border_width=1,
            border_color=COLORS["violet"],
        )
        formula_card.pack(fill="x")

        ctk.CTkLabel(
            formula_card,
            text="🧮  ACTIVE ASSIGNMENT COST EQUATION (LIVE)",
            font=ctk.CTkFont(family="Consolas", size=12, weight="bold"),
            text_color=COLORS["violet"],
            anchor="w",
        ).pack(fill="x", padx=20, pady=(14, 6))

        self.formula_lbl = ctk.CTkLabel(
            formula_card,
            text="",
            font=ctk.CTkFont(family="Consolas", size=15, weight="bold"),
            text_color=COLORS["text"],
            fg_color=COLORS["bg"],
            corner_radius=10,
            height=54,
        )
        self.formula_lbl.pack(fill="x", padx=20, pady=(0, 16))
        self._update_formula_display()

        return page

    # =========================================================================
    # UI INTERACTIONS & ANIMATIONS
    # =========================================================================
    def _switch_page(self, name: str):
        for p in self.pages.values():
            p.pack_forget()
        self.pages[name].pack(fill="both", expand=True)

    def _on_mode_change(self, mode: str):
        self.mode_desc_lbl.configure(text=MODE_DESCRIPTIONS[mode])
        state = "normal" if mode == "full" else "disabled"
        self.app_weight_slider.configure(state=state)
        self.momentum_slider.configure(state=state)
        self.hud_left.configure(text=f"● VIEWPORT  //  MODE: {mode.upper()}")
        self._update_formula_display()

    def _on_source_change(self, src: str):
        self.cam_row.pack_forget()
        self.browse_btn.pack_forget()
        self.file_lbl.pack_forget()
        if src == "Webcam":
            self.cam_row.pack(fill="x", pady=2)
        elif src == "File":
            self.browse_btn.pack(fill="x", pady=(2, 4))
            self.file_lbl.pack(fill="x")
        else:
            demo = DEMO_VIDEO
            msg = f"Loaded: {demo.name}" if demo.is_file() else f"Demo video not found: {demo}"
            self.file_lbl.configure(text=msg, text_color=COLORS["emerald"] if demo.is_file() else COLORS["amber"])
            self.file_lbl.pack(fill="x", pady=2)

    def _browse_video(self):
        path = filedialog.askopenfilename(
            title="Select Video File",
            filetypes=[("Video Files", "*.mp4 *.avi *.mov *.mkv"), ("All Files", "*.*")],
        )
        if path:
            self.selected_video_path = path
            self.file_lbl.configure(text=Path(path).name, text_color=COLORS["emerald"])

    def _update_formula_display(self):
        if not hasattr(self, "formula_lbl"):
            return
        mode = self.mode_var.get()
        iou = self.iou_var.get()
        w = self.app_weight_var.get()
        if mode == "full":
            eq = f"Cost(i, j) = {1 - w:.2f} × (1 - IoU)  +  {w:.2f} × d_Bhattacharyya(HSV)    [Gate: IoU ≥ {iou:.2f}]"
        else:
            eq = f"Cost(i, j) = 1.00 × (1 - IoU)    [Gate: IoU ≥ {iou:.2f}  |  Matcher: {mode.upper()}]"
        self.formula_lbl.configure(text=eq)

    def _set_status(self, mode: str, text: str):
        self.status_mode = mode
        self.status_label.configure(text=text)
        color_map = {
            "STANDBY": COLORS["muted"],
            "LOADING": COLORS["amber"],
            "LIVE": COLORS["emerald"],
            "ERROR": COLORS["rose"],
        }
        self.status_label.configure(text_color=color_map.get(mode, COLORS["muted"]))

    def _animate_pulse(self):
        self.pulse_state = (self.pulse_state + 1) % 2
        if self.status_mode == "LIVE":
            c = COLORS["emerald"] if self.pulse_state else "#065F46"
        elif self.status_mode == "LOADING":
            c = COLORS["amber"] if self.pulse_state else "#78350F"
        elif self.status_mode == "ERROR":
            c = COLORS["rose"]
        else:
            c = COLORS["dim"]
        self.pulse_dot.configure(text_color=c)
        self.after(550, self._animate_pulse)

    # =========================================================================
    # ENGINE THREADING (YOLO + OMNITRACK)
    # =========================================================================
    def _resolve_source(self):
        src = self.source_var.get()
        if src == "Webcam":
            try:
                return int(self.cam_idx_var.get().strip())
            except ValueError:
                return 0
        if src == "Demo MP4":
            demo = DEMO_VIDEO
            return str(demo) if demo.is_file() else None
        return self.selected_video_path

    def _start_engine(self):
        if self.running:
            return
        source = self._resolve_source()
        if source is None:
            self._set_status("ERROR", "NO VIDEO SOURCE")
            self.footer_log.configure(text="Error: Please select a valid video file or webcam.", text_color=COLORS["rose"])
            return

        self.running = True
        self.reset_requested.clear()
        self.start_btn.configure(state="disabled")
        self.stop_btn.configure(state="normal")
        self._set_status("LOADING", "LOADING YOLO...")
        self.nav_var.set("LIVE STUDIO")
        self._switch_page("LIVE STUDIO")

        params = {
            "source": source,
            "mode": self.mode_var.get(),
            "iou_thresh": float(self.iou_var.get()),
            "max_age": int(round(self.max_age_var.get())),
            "min_hits": int(round(self.min_hits_var.get())),
            "appearance_weight": float(self.app_weight_var.get()),
            "feature_momentum": float(self.momentum_var.get()),
            "model_path": self.model_var.get().strip() or "yolov8n.pt",
            "confidence": float(self.conf_var.get()),
        }
        self.worker_thread = threading.Thread(target=self._tracking_worker, args=(params,), daemon=True)
        self.worker_thread.start()

    def _stop_engine(self):
        self.running = False
        self.start_btn.configure(state="normal")
        self.stop_btn.configure(state="disabled")
        self._set_status("STANDBY", "ENGINE STANDBY")
        self.hud_right.configure(text="STREAM STOPPED")

    def _finish_engine_error(self, message: str):
        self.running = False
        self.start_btn.configure(state="normal")
        self.stop_btn.configure(state="disabled")
        self._set_status("ERROR", "ENGINE ERROR")
        self.footer_log.configure(text=f"Error: {message}", text_color=COLORS["rose"])

    def _request_reset(self):
        self.reset_requested.set()
        self.footer_log.configure(text="Tracker IDs & motion trails reset.", text_color=COLORS["cyan"])

    def _save_snapshot(self):
        if self.latest_bgr_frame is None:
            self.footer_log.configure(text="No active frame to snapshot yet.", text_color=COLORS["amber"])
            return
        snap_dir = GUI_OUTPUT / "snapshots"
        snap_dir.mkdir(parents=True, exist_ok=True)
        out_path = snap_dir / f"omnitrack_{int(time.time())}.jpg"
        cv2.imwrite(str(out_path), self.latest_bgr_frame)
        self.footer_log.configure(text=f"Snapshot saved → {out_path}", text_color=COLORS["emerald"])

    def _tracking_worker(self, cfg: dict):
        cap = None
        error_message = None
        try:
            try:
                from ultralytics import YOLO
            except ImportError as exc:
                raise RuntimeError(
                    "Ultralytics is not installed. Enable live tracking with: "
                    "python -m pip install -e '.[live]'"
                ) from exc

            model_path = cfg["model_path"]
            if model_path not in self.yolo_cache:
                self.yolo_cache[model_path] = YOLO(model_path)
            model = self.yolo_cache[model_path]

            tracker = build_tracker(
                mode=cfg["mode"],
                iou_thresh=cfg["iou_thresh"],
                max_age=cfg["max_age"],
                min_hits=cfg["min_hits"],
                appearance_weight=cfg["appearance_weight"],
                feature_momentum=cfg["feature_momentum"],
            )

            cap = cv2.VideoCapture(cfg["source"])
            if not cap.isOpened():
                raise RuntimeError(f"Cannot open video source: {cfg['source']}")

            self.after(0, lambda: self._set_status("LIVE", f"LIVE • {cfg['mode'].upper()}"))
            self.after(
                0,
                lambda: self.footer_log.configure(
                    text=f"Streaming from {cfg['source']} with {model_path} ({cfg['mode']} mode)",
                    text_color=COLORS["emerald"],
                ),
            )

            trails = defaultdict(lambda: deque(maxlen=30))
            seen_ids: set[int] = set()

            while self.running:
                if self.reset_requested.is_set():
                    tracker.reset()
                    trails.clear()
                    seen_ids.clear()
                    self.reset_requested.clear()

                ok, frame = cap.read()
                if not ok:
                    break

                t0 = time.perf_counter()
                result = model.predict(frame, classes=[0], conf=cfg["confidence"], verbose=False)[0]
                boxes = result.boxes
                if boxes is not None and len(boxes) > 0:
                    detections = np.column_stack((boxes.xyxy.cpu().numpy(), boxes.conf.cpu().numpy()))
                else:
                    detections = np.empty((0, 5), dtype=np.float64)

                tracks = tracker.update(detections, frame)
                lost = tracker.lost_tracks()
                for trk in tracks:
                    seen_ids.add(int(trk[4]))

                canvas = draw_tracks(
                    frame,
                    tracks,
                    trails,
                    tracker.predicted_boxes(),
                    tracker.reappeared_ids,
                    lost,
                )
                fps = 1.0 / max(time.perf_counter() - t0, 1e-9)
                self.latest_bgr_frame = canvas

                payload = {
                    "rgb": cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB),
                    "fps": fps,
                    "active": len(tracks),
                    "lost": len(lost),
                    "total": len(seen_ids),
                    "res": f"{canvas.shape[1]}×{canvas.shape[0]}",
                }
                if self.frame_queue.full():
                    try:
                        self.frame_queue.get_nowait()
                    except queue.Empty:
                        pass
                self.frame_queue.put_nowait(payload)

        except Exception as exc:
            error_message = str(exc)
        finally:
            if cap is not None:
                cap.release()
            if error_message is None:
                self.after(0, self._stop_engine)
            else:
                self.after(0, lambda: self._finish_engine_error(error_message))

    def _poll_frames(self):
        try:
            data = self.frame_queue.get_nowait()
            self.kpi_fps.set_value(f"{data['fps']:.1f} FPS")
            self.kpi_active.set_value(str(data["active"]))
            self.kpi_lost.set_value(str(data["lost"]))
            self.kpi_total.set_value(str(data["total"]))
            self.hud_right.configure(text=f"RES {data['res']}  |  {data['fps']:.1f} FPS")

            # Fit cleanly inside viewport preserving aspect ratio
            vw = max(self.viewport_label.winfo_width() - 12, 640)
            vh = max(self.viewport_label.winfo_height() - 12, 360)
            pil_img = Image.fromarray(data["rgb"])
            pil_img.thumbnail((vw, vh), Image.Resampling.BILINEAR)
            self._viewport_ctk_img = ctk.CTkImage(light_image=pil_img, dark_image=pil_img, size=pil_img.size)
            self.viewport_label.configure(image=self._viewport_ctk_img, text="")
        except queue.Empty:
            pass
        self.after(15, self._poll_frames)

    def _on_close(self):
        self.running = False
        self.destroy()


if __name__ == "__main__":
    app = OmniTrackStudioApp()
    app.mainloop()
