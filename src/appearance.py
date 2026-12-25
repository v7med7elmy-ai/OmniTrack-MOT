from pathlib import Path
import time

import cv2
import numpy as np

CROP_SIZE = (64, 128)
CLAHE = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
HOG_DESCRIPTOR = cv2.HOGDescriptor(CROP_SIZE, (16, 16), (8, 8), (8, 8), 9)


def extract_person_crop(frame, bbox):
    coords = np.asarray(bbox[:4], dtype=np.float64)
    if not np.all(np.isfinite(coords)):
        return None
    x1, y1, x2, y2 = (int(round(v)) for v in coords)
    h, w = frame.shape[:2]
    x1 = max(0, min(x1, w))
    x2 = max(0, min(x2, w))
    y1 = max(0, min(y1, h))
    y2 = max(0, min(y2, h))
    if x2 - x1 < 2 or y2 - y1 < 2:
        return None
    return frame[y1:y2, x1:x2].copy()


def apply_clahe(bgr_image):
    lab = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    l_ch = CLAHE.apply(l_ch)
    enhanced = cv2.merge((l_ch, a_ch, b_ch))
    return cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)


def extract_hsv_histogram(bgr_image):
    if bgr_image.shape[:2] != (CROP_SIZE[1], CROP_SIZE[0]):
        bgr_image = cv2.resize(bgr_image, CROP_SIZE, interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2HSV)
    half = hsv.shape[0] // 2
    hists = []
    for part in (hsv[:half], hsv[half:]):
        hist = cv2.calcHist(
            [part], [0, 1, 2], None, [8, 8, 8], [0, 180, 0, 256, 0, 256]
        ).flatten()
        total = float(hist.sum())
        if total > 0.0:
            hist = hist * (0.5 / total)
        hists.append(hist)
    return np.concatenate(hists).astype(np.float32)


def extract_hog_features(bgr_image):
    if bgr_image.shape[:2] != (CROP_SIZE[1], CROP_SIZE[0]):
        bgr_image = cv2.resize(bgr_image, CROP_SIZE, interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2GRAY)
    features = HOG_DESCRIPTOR.compute(gray)
    return features.reshape(-1).astype(np.float32)


def extract_appearance_features(frame, bbox, use_clahe=True, is_rgb=True):
    crop = extract_person_crop(frame, bbox)
    if crop is None:
        return None
    if is_rgb:
        crop = cv2.cvtColor(crop, cv2.COLOR_RGB2BGR)
    crop = cv2.resize(crop, CROP_SIZE, interpolation=cv2.INTER_AREA)
    if use_clahe:
        crop = apply_clahe(crop)
    return {
        "hsv": extract_hsv_histogram(crop),
        "hog": extract_hog_features(crop),
    }


def extract_features(frame, boxes, use_clahe=True, is_rgb=True):
    arr = np.asarray(boxes, dtype=np.float64)
    if arr.size == 0:
        return []
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    return [
        extract_appearance_features(frame, box, use_clahe=use_clahe, is_rgb=is_rgb)
        for box in arr
    ]


def calculate_appearance_distance(features1, features2, hsv_weight=0.5, missing_cost=0.5):
    if features1 is None or features2 is None:
        return float(missing_cost)
    h1 = np.ascontiguousarray(features1["hsv"].reshape(-1, 1), dtype=np.float32)
    h2 = np.ascontiguousarray(features2["hsv"].reshape(-1, 1), dtype=np.float32)
    hsv_distance = float(cv2.compareHist(h1, h2, cv2.HISTCMP_BHATTACHARYYA))
    hog1 = features1["hog"]
    hog2 = features2["hog"]
    norm = float(np.linalg.norm(hog1) * np.linalg.norm(hog2))
    if norm == 0.0:
        hog_distance = float(missing_cost)
    else:
        similarity = float(np.clip(np.dot(hog1, hog2) / norm, -1.0, 1.0))
        hog_distance = 1.0 - similarity
    distance = hsv_weight * hsv_distance + (1.0 - hsv_weight) * hog_distance
    return float(np.clip(distance, 0.0, 1.0))


def appearance_cost_matrix(track_features, detection_features, hsv_weight=0.5, missing_cost=0.5):
    n_tracks = len(track_features)
    n_dets = len(detection_features)
    cost = np.full((n_tracks, n_dets), missing_cost, dtype=np.float64)
    if n_tracks == 0 or n_dets == 0:
        return cost
    for r, tf in enumerate(track_features):
        if tf is None:
            continue
        for c, df in enumerate(detection_features):
            if df is None:
                continue
            cost[r, c] = calculate_appearance_distance(
                tf, df, hsv_weight=hsv_weight, missing_cost=missing_cost
            )
    return cost


def build_combined_cost_matrix(iou_mat, appearance_mat, iou_weight=0.5):
    iou_arr = np.asarray(iou_mat, dtype=np.float64)
    app_arr = np.asarray(appearance_mat, dtype=np.float64)
    if iou_arr.shape != app_arr.shape:
        raise ValueError(f"Matrix shapes must match: {iou_arr.shape} vs {app_arr.shape}")
    return iou_weight * (1.0 - iou_arr) + (1.0 - iou_weight) * app_arr


def update_feature(old_feature, new_feature, alpha=0.9):
    if old_feature is None:
        return new_feature
    if new_feature is None:
        return old_feature
    hsv = alpha * old_feature["hsv"] + (1.0 - alpha) * new_feature["hsv"]
    hsv_sum = float(hsv.sum())
    if hsv_sum > 0.0:
        hsv = hsv / hsv_sum
    hog_vec = alpha * old_feature["hog"] + (1.0 - alpha) * new_feature["hog"]
    return {
        "hsv": hsv.astype(np.float32),
        "hog": hog_vec.astype(np.float32),
    }


if __name__ == "__main__":
    print("Running appearance.py unit tests...\n")

    rng = np.random.default_rng(0)

    def _make_person(shirt, pants, origin, brightness):
        scene = np.full((300, 400, 3), 120, dtype=np.uint8)
        x, y = origin
        cv2.rectangle(scene, (x, y), (x + 40, y + 50), shirt, -1)
        cv2.rectangle(scene, (x, y + 51), (x + 40, y + 110), pants, -1)
        scene = scene.astype(np.float32) * brightness + rng.normal(0, 10, scene.shape)
        return np.clip(scene, 0, 255).astype(np.uint8), [x, y, x + 40, y + 110, 0.95]

    img_a1, box_a1 = _make_person((200, 30, 30), (40, 60, 160), (50, 60), 1.0)
    img_a2, box_a2 = _make_person((200, 30, 30), (40, 60, 160), (180, 80), 0.75)
    img_b1, box_b1 = _make_person((40, 170, 40), (50, 50, 50), (70, 70), 1.0)

    fa1 = extract_appearance_features(img_a1, box_a1, is_rgb=True)
    fa2 = extract_appearance_features(img_a2, box_a2, is_rgb=True)
    fb1 = extract_appearance_features(img_b1, box_b1, is_rgb=True)

    d_same = calculate_appearance_distance(fa1, fa2)
    d_diff = calculate_appearance_distance(fa1, fb1)
    assert d_same < d_diff
    print(f"[PASS] Test 1: Same person = {d_same:.3f} | Different people = {d_diff:.3f}")

    feats = extract_features(img_a1, [box_a1, [-50, -50, -10, -10, 0.5], [500, 500, 520, 520, 0.5]])
    assert feats[0] is not None and feats[1] is None and feats[2] is None
    assert extract_features(img_a1, np.empty((0, 5))) == []
    print("[PASS] Test 2: 5-column boxes, invalid crops & empty inputs")

    app_mat = appearance_cost_matrix([fa1, fb1], [fa2, fb1, None])
    assert app_mat.shape == (2, 3) and app_mat[0, 0] < app_mat[0, 1] and app_mat[1, 2] == 0.5
    iou_mat = np.array([[0.8, 0.0, 0.1], [0.0, 0.7, 0.0]], dtype=np.float64)
    fused = build_combined_cost_matrix(iou_mat, app_mat, iou_weight=0.5)
    assert fused.shape == (2, 3) and fused[0, 0] < fused[0, 2]
    updated = update_feature(fa1, fa2, alpha=0.9)
    assert np.isclose(updated["hsv"].sum(), 1.0, atol=1e-5)
    print("[PASS] Test 3: Cost matrices & EMA feature update")

    root = Path(__file__).resolve().parent.parent
    raw_matches = [p for p in (root / "data").rglob("MOT17-02-FRCNN") if (p / "img1").exists()]
    if raw_matches:
        import association
        import data_io

        raw_dir = raw_matches[0]
        prep_dir = root / "preprocessed" / "MOT17-02-FRCNN"
        det_dir = prep_dir if (prep_dir / "det" / "det.txt").exists() else raw_dir
        info = data_io.read_sequence_info(raw_dir)
        frames = data_io.group_by_frame(data_io.load_detections(det_dir), info["frame_count"])

        img1 = data_io.read_frame(raw_dir, 1)
        img2 = data_io.read_frame(raw_dir, 2)
        b1, b2 = frames[1], frames[2]

        t0 = time.perf_counter()
        f1 = extract_features(img1, b1, is_rgb=True)
        f2 = extract_features(img2, b2, is_rgb=True)
        app_12 = appearance_cost_matrix(f1, f2)
        iou_12 = association.iou_matrix(b1, b2)
        fused_12 = build_combined_cost_matrix(iou_12, app_12, iou_weight=0.5)
        matched, u_p, u_d = association.match(b1, b2, iou_thresh=0.3, cost_matrix=fused_12)
        dt_ms = (time.perf_counter() - t0) * 1000

        same_real = [app_12[r, c] for r, c in matched]
        diff_real = [
            app_12[r, c]
            for r in range(len(b1))
            for c in range(len(b2))
            if (r, c) not in matched
        ]
        assert len(matched) == len(b1)
        print(f"[PASS] Test 4: Real MOT17-02-FRCNN (Frame 1 -> 2) in {dt_ms:.1f} ms")
        print(f"       Matched: {len(matched)}/{len(b1)} | Same avg dist: {np.mean(same_real):.3f} | Diff avg dist: {np.mean(diff_real):.3f}")

    print("\nAll appearance.py tests passed successfully!")