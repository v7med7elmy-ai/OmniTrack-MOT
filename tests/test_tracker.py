import numpy as np
import pytest

from omitrack.tracker import PRESETS, build_tracker


def detection(x):
    return [x, 10, x + 20, 50, 0.9]


def test_lifecycle_and_occlusion():
    tracker = build_tracker("basic", min_hits=2, max_age=2)
    assert tracker.update([detection(10)]).shape == (0, 5)
    first = tracker.update([detection(11)])[0, 4]
    assert tracker.update([]).shape == (0, 5)
    assert tracker.update([]).shape == (0, 5)
    assert tracker.update([detection(12)])[0, 4] == first
    for _ in range(3):
        tracker.update([])
    assert not tracker.tracks
    tracker.update([detection(12)])
    assert tracker.update([detection(12)])[0, 4] != first


def test_tentative_deleted_on_miss():
    tracker = build_tracker("basic", min_hits=3)
    tracker.update([detection(10)])
    tracker.update([])
    assert not tracker.tracks


@pytest.mark.parametrize("mode", PRESETS)
def test_modes_and_unique_ids(mode):
    tracker = build_tracker(mode, min_hits=1)
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    first = tracker.update([detection(10), detection(60)], frame)
    second = tracker.update([detection(11), detection(61)], frame)
    assert set(first[:, 4]) == set(second[:, 4]) == {1, 2}


def test_motion_crossing():
    tracker = build_tracker("hungarian", min_hits=1, iou_thresh=0.15)
    identities = [[], []]
    for step in range(15):
        boxes = [[20 * step, 0, 20 * step + 100, 200, 1],
                 [300 - 20 * step, 0, 400 - 20 * step, 200, 1]]
        output = tracker.update(boxes)
        for row in output:
            for index, box in enumerate(boxes):
                if np.isclose(row[0], box[0]):
                    identities[index].append(int(row[4]))
                    break
    assert all(len(set(values)) == 1 for values in identities)


def test_contract_errors():
    tracker = build_tracker("full")
    with pytest.raises(ValueError, match="BGR frame"):
        tracker.update([detection(10)])
    with pytest.raises(ValueError, match="shape"):
        build_tracker("basic").update([[1, 2, 3]])
    with pytest.raises(ValueError, match="positive"):
        build_tracker("basic").update([[1, 2, 1, 3, 1]])


def test_predictions_are_available_for_matched_tracks():
    tracker = build_tracker("hungarian", min_hits=1)
    tracker.update([detection(10)])
    tracker.update([detection(11)])
    assert tracker.predicted_boxes().shape == (1, 4)
    assert tracker.lost_boxes().shape == (0, 4)
    tracker.update([])
    assert tracker.lost_boxes().shape == (1, 4)


def test_appearance_resolves_ambiguous_geometry():
    tracker = build_tracker("full", min_hits=1, appearance_weight=1.0, iou_thresh=0.1)
    red = np.array([1.0, 0.0])
    blue = np.array([0.0, 1.0])
    tracker.update_with_features([detection(0), detection(5)], [red, blue])
    tracks = tracker.update_with_features([detection(1), detection(4)], [blue, red])
    positions = {int(row[4]): row[0] for row in tracks}
    assert positions == {1: 4, 2: 1}


def test_reappearance_is_reported_after_a_gap():
    tracker = build_tracker("basic", min_hits=1, max_age=2)
    tracker.update([detection(10)])
    tracker.update([])
    assert tracker.lost_tracks()[0, 4] == 1
    tracker.update([detection(11)])
    assert tracker.reappeared_ids == {1}
    tracker.update([detection(12)])
    assert not tracker.reappeared_ids
