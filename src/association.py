import numpy as np
from scipy.optimize import linear_sum_assignment

INVALID_COST = 1e5


def _to_xyxy(boxes):
    arr = np.asarray(boxes, dtype=np.float64)
    if arr.size == 0:
        return np.empty((0, 4), dtype=np.float64)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.shape[1] < 4:
        raise ValueError(f"Expected at least 4 coordinates per box, got shape {arr.shape}")
    return arr[:, :4]


def iou_matrix(boxes_a, boxes_b):
    a = _to_xyxy(boxes_a)
    b = _to_xyxy(boxes_b)

    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float64)

    inter_x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    inter_y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    inter_x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    inter_y2 = np.minimum(a[:, None, 3], b[None, :, 3])

    inter_w = np.maximum(0.0, inter_x2 - inter_x1)
    inter_h = np.maximum(0.0, inter_y2 - inter_y1)
    intersection = inter_w * inter_h

    area_a = np.maximum(0.0, a[:, 2] - a[:, 0]) * np.maximum(0.0, a[:, 3] - a[:, 1])
    area_b = np.maximum(0.0, b[:, 2] - b[:, 0]) * np.maximum(0.0, b[:, 3] - b[:, 1])

    union = area_a[:, None] + area_b[None, :] - intersection
    return np.where(union > 0.0, intersection / np.maximum(union, 1e-9), 0.0)


def match(preds, dets, iou_thresh=0.3, cost_matrix=None):
    a = _to_xyxy(preds)
    b = _to_xyxy(dets)
    num_preds, num_dets = len(a), len(b)

    if num_preds == 0 or num_dets == 0:
        return [], list(range(num_preds)), list(range(num_dets))

    ious = iou_matrix(a, b)

    if cost_matrix is None:
        base_cost = 1.0 - ious
    else:
        base_cost = np.asarray(cost_matrix, dtype=np.float64)
        if base_cost.shape != (num_preds, num_dets):
            raise ValueError(
                f"cost_matrix shape {base_cost.shape} does not match "
                f"({num_preds}, {num_dets})"
            )

    gated_cost = np.where(ious >= iou_thresh, base_cost, INVALID_COST)

    row_indices, col_indices = linear_sum_assignment(gated_cost)

    matches = []
    matched_preds = set()
    matched_dets = set()

    for r, c in zip(row_indices, col_indices):
        if ious[r, c] >= iou_thresh:
            matches.append((int(r), int(c)))
            matched_preds.add(int(r))
            matched_dets.add(int(c))

    unmatched_preds = [i for i in range(num_preds) if i not in matched_preds]
    unmatched_dets = [j for j in range(num_dets) if j not in matched_dets]

    return matches, unmatched_preds, unmatched_dets


def greedy_match(preds, dets, iou_thresh=0.3):
    a = _to_xyxy(preds)
    b = _to_xyxy(dets)
    num_preds, num_dets = len(a), len(b)

    if num_preds == 0 or num_dets == 0:
        return [], list(range(num_preds)), list(range(num_dets))

    ious = iou_matrix(a, b)

    valid_rows, valid_cols = np.where(ious >= iou_thresh)
    order = np.argsort(-ious[valid_rows, valid_cols])

    matches = []
    matched_preds = set()
    matched_dets = set()

    for idx in order:
        r = int(valid_rows[idx])
        c = int(valid_cols[idx])
        if r not in matched_preds and c not in matched_dets:
            matches.append((r, c))
            matched_preds.add(r)
            matched_dets.add(c)

    matches.sort()
    unmatched_preds = [i for i in range(num_preds) if i not in matched_preds]
    unmatched_dets = [j for j in range(num_dets) if j not in matched_dets]

    return matches, unmatched_preds, unmatched_dets


if __name__ == "__main__":
    print("Running association.py unit tests...\n")

    b1 = np.array([[0, 0, 10, 10], [0, 0, 10, 10]])
    b2 = np.array([[0, 0, 10, 10], [5, 0, 15, 10], [20, 20, 30, 30]])
    mat = iou_matrix(b1, b2)
    assert np.isclose(mat[0, 0], 1.0), "Identical boxes should have IoU=1.0"
    assert np.isclose(mat[0, 1], 50.0 / 150.0), "Half-overlapping boxes should have IoU=1/3"
    assert np.isclose(mat[0, 2], 0.0), "Disjoint boxes should have IoU=0.0"
    print("[PASS] Test 1: Exact IoU calculations")

    for p, d, exp_up, exp_ud in [
        (np.empty((0, 4)), np.array([[0, 0, 10, 10, 0.9]]), [], [0]),
        (np.array([[0, 0, 10, 10]]), np.empty((0, 5)), [0], []),
        (np.empty((0, 4)), np.empty((0, 5)), [], []),
    ]:
        m, up, ud = match(p, d)
        assert m == [] and up == exp_up and ud == exp_ud
    print("[PASS] Test 2: Empty input edge cases")

    preds_3 = np.array([
        [0, 0, 100, 100],
        [200, 0, 300, 100],
        [400, 0, 500, 100],
    ])
    dets_4 = np.array([
        [205, 5, 305, 105, 0.95],
        [5, 5, 105, 105, 0.90],
        [800, 800, 900, 900, 0.85],
        [490, 90, 590, 190, 0.80],
    ])
    matches, u_preds, u_dets = match(preds_3, dets_4, iou_thresh=0.3)
    assert matches == [(0, 1), (1, 0)], f"Unexpected matches: {matches}"
    assert u_preds == [2], f"Unexpected unmatched preds: {u_preds}"
    assert u_dets == [2, 3], f"Unexpected unmatched dets: {u_dets}"
    print(f"[PASS] Test 3: 3 preds vs 4 dets -> matches={matches}, unmatched_preds={u_preds}, unmatched_dets={u_dets}")

    p_cross = np.array([
        [0, 0, 10, 10],
        [4, 0, 14, 10],
    ])
    d_cross = np.array([
        [3, 0, 13, 10],
        [8, 0, 18, 10],
    ])
    h_matches, h_up, h_ud = match(p_cross, d_cross, iou_thresh=0.3)
    g_matches, g_up, g_ud = greedy_match(p_cross, d_cross, iou_thresh=0.3)
    ious_cross = iou_matrix(p_cross, d_cross)
    h_total = sum(ious_cross[r, c] for r, c in h_matches)
    g_total = sum(ious_cross[r, c] for r, c in g_matches)

    assert h_matches == [(0, 0), (1, 1)] and h_up == [] and h_ud == []
    assert g_matches == [(1, 0)] and g_up == [0] and g_ud == [1]
    assert h_total > g_total
    print(f"[PASS] Test 4: Hungarian beats Greedy!")
    print(f"       Hungarian -> {len(h_matches)} matches {h_matches}, total IoU = {h_total:.3f}")
    print(f"       Greedy    -> {len(g_matches)} match  {g_matches}, total IoU = {g_total:.3f} (dropped Track 0!)")

    custom_cost = np.array([[0.9, 0.1], [0.2, 0.8]])
    c_matches, _, _ = match(p_cross, d_cross, iou_thresh=0.3, cost_matrix=custom_cost)
    assert c_matches == [(0, 0), (1, 1)], "Spatial IoU gate should still block (0, 1)"
    print("[PASS] Test 5: Custom cost_matrix + spatial IoU gate")

    print("\nAll association.py tests passed successfully!")