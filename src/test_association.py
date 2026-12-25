"""Integration test for association.py on real MOT17-02-FRCNN frames."""

from pathlib import Path
import time

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import association
import data_io

ROOT = Path(__file__).resolve().parent.parent
SEQ_NAME = "MOT17-02-FRCNN"
RAW_SEQ_DIR = ROOT / "data" / "MOT17" / "train" / SEQ_NAME
PREP_SEQ_DIR = ROOT / "preprocessed" / SEQ_NAME
REPORT_DIR = ROOT / "report"
REPORT_DIR.mkdir(parents=True, exist_ok=True)


def main():
    info = data_io.read_sequence_info(RAW_SEQ_DIR)
    det_dir = PREP_SEQ_DIR if (PREP_SEQ_DIR / "det" / "det.txt").exists() else RAW_SEQ_DIR
    dets_table = data_io.load_detections(det_dir)
    frames = data_io.group_by_frame(dets_table, info["frame_count"])

    # 1. Compare Hungarian vs Greedy across all 600 frames
    h_matches_total, g_matches_total = 0, 0
    h_iou_sum, g_iou_sum = 0.0, 0.0

    t0 = time.perf_counter()
    for f in range(1, info["frame_count"]):
        prev_boxes, curr_boxes = frames[f], frames[f + 1]
        if len(prev_boxes) == 0 or len(curr_boxes) == 0:
            continue
        ious = association.iou_matrix(prev_boxes, curr_boxes)
        hm, _, _ = association.match(prev_boxes, curr_boxes, iou_thresh=0.3)
        h_matches_total += len(hm)
        h_iou_sum += sum(ious[r, c] for r, c in hm)
    h_ms = (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    for f in range(1, info["frame_count"]):
        prev_boxes, curr_boxes = frames[f], frames[f + 1]
        if len(prev_boxes) == 0 or len(curr_boxes) == 0:
            continue
        ious = association.iou_matrix(prev_boxes, curr_boxes)
        gm, _, _ = association.greedy_match(prev_boxes, curr_boxes, iou_thresh=0.3)
        g_matches_total += len(gm)
        g_iou_sum += sum(ious[r, c] for r, c in gm)
    g_ms = (time.perf_counter() - t0) * 1000

    print(f"Sequence: {SEQ_NAME} ({info['frame_count']} frames)")
    print(f"Hungarian -> matches: {h_matches_total}, avg IoU: {h_iou_sum / max(h_matches_total, 1):.4f}, time: {h_ms:.1f} ms")
    print(f"Greedy    -> matches: {g_matches_total}, avg IoU: {g_iou_sum / max(g_matches_total, 1):.4f}, time: {g_ms:.1f} ms")

    # 2. Visual check on Frame 1 -> Frame 2
    f1, f2 = frames[1], frames[2]
    ious_12 = association.iou_matrix(f1, f2)
    matches_12, u_preds, u_dets = association.match(f1, f2, iou_thresh=0.3)
    print(f"\nFrame 1 ({len(f1)} boxes) -> Frame 2 ({len(f2)} boxes):")
    print(f"  Matched: {len(matches_12)} | Unmatched prev: {u_preds} | New dets: {u_dets}")

    img2 = data_io.read_frame(RAW_SEQ_DIR, 2)
    match_map = {det_idx: pred_idx for pred_idx, det_idx in matches_12}
    labels, colors = [], []
    for j in range(len(f2)):
        if j in match_map:
            pid = match_map[j]
            labels.append(f"ID:{pid}")
            colors.append(data_io.id_color(pid + 1))
        else:
            labels.append("NEW")
            colors.append((255, 60, 60))

    vis = data_io.draw_boxes(img2, f2[:, :4], labels=labels, colors=colors, thickness=2)
    for r, c in matches_12:
        cx1, cy1 = int((f1[r, 0] + f1[r, 2]) / 2), int((f1[r, 1] + f1[r, 3]) / 2)
        cx2, cy2 = int((f2[c, 0] + f2[c, 2]) / 2), int((f2[c, 1] + f2[c, 3]) / 2)
        cv2.arrowedLine(vis, (cx1, cy1), (cx2, cy2), (255, 255, 0), 2, tipLength=0.3)

    # Save 2-panel figure for the report
    fig, axes = plt.subplots(1, 2, figsize=(16, 6), gridspec_kw={"width_ratios": [1, 1.5]})

    im = axes[0].imshow(ious_12, cmap="YlGnBu", vmin=0.0, vmax=1.0)
    axes[0].set_title(f"IoU Matrix (Frame 1 vs Frame 2)\nHungarian Matches: {len(matches_12)}")
    axes[0].set_xlabel("Frame 2 Detection Index")
    axes[0].set_ylabel("Frame 1 Detection Index")
    for r, c in matches_12:
        axes[0].add_patch(plt.Rectangle((c - 0.5, r - 0.5), 1, 1, fill=False, edgecolor="red", linewidth=2))
        txt_color = "white" if ious_12[r, c] > 0.5 else "black"
        axes[0].text(c, r, f"{ious_12[r, c]:.2f}", ha="center", va="center", color=txt_color, fontsize=8, fontweight="bold")
    fig.colorbar(im, ax=axes[0], fraction=0.046, pad=0.04, label="IoU")

    axes[1].imshow(vis)
    axes[1].set_title(f"{SEQ_NAME} Frame 2: Matched Boxes & New Detections (red)")
    axes[1].axis("off")

    plt.tight_layout()
    out_path = REPORT_DIR / "association_check.png"
    plt.savefig(out_path, dpi=150, bbox_inches="tight")

    print(f"\nSaved report figure to: {out_path}")


if __name__ == "__main__":
    main()