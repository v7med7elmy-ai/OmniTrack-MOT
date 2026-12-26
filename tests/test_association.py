import numpy as np
import pytest

from omitrack.association import assign_cost, greedy_match, iou_matrix, match


def test_iou_and_empty():
    assert np.allclose(iou_matrix([[0, 0, 10, 10]], [[0, 0, 10, 10], [5, 0, 15, 10]]), [[1, 1 / 3]])
    assert iou_matrix([], [[0, 0, 1, 1]]).shape == (0, 1)
    assert match([], [[0, 0, 1, 1]]) == ([], [], [0])


def test_hungarian_conflict():
    predictions = [[25, 0, 125, 100], [-45, 0, 55, 100]]
    detections = [[0, 0, 100, 100], [58.3, 0, 158.3, 100]]
    assert len(greedy_match(predictions, detections)[0]) == 1
    pairs, lost, new = match(predictions, detections)
    assert len(pairs) == 2
    assert not lost and not new


def test_feasibility_and_cardinality():
    costs = np.array([[0, 100], [100, 0]])
    feasible = np.array([[True, True], [True, False]])
    assert assign_cost(costs, feasible)[0] == [(0, 1), (1, 0)]
    assert assign_cost(costs, np.zeros((2, 2), bool)) == ([], [0, 1], [0, 1])


def test_gate_blocks_low_overlap():
    assert match([[0, 0, 10, 10]], [[20, 20, 30, 30]]) == ([], [0], [0])
    with pytest.raises(ValueError):
        match([[0, 0, 10, 10]], [[0, 0, 10, 10]], cost_matrix=np.zeros((2, 2)))
