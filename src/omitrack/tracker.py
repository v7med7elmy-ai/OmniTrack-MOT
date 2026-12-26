import numpy as np

from .appearance import appearance_cost, extract_feature, update_feature
from .association import assign_cost, greedy_match, iou_matrix, match
from .kalman import KalmanBox

PRESETS = {
    "basic": (False, "greedy", False),
    "kalman": (True, "greedy", False),
    "hungarian": (True, "hungarian", False),
    "full": (True, "hungarian", True),
}


class Track:
    def __init__(self, track_id, box, use_kalman, min_hits, feature):
        self.id = track_id
        self.box = box.copy()
        self.motion = KalmanBox(box) if use_kalman else None
        self.min_hits = min_hits
        self.hits = 1
        self.time_since_update = 0
        self.confirmed = min_hits == 1
        self.feature = update_feature(None, feature)

    def predict(self):
        if self.motion is not None:
            self.box = self.motion.predict()
        self.time_since_update += 1
        return self.box

    def update(self, box, feature, momentum):
        self.box = box.copy()
        if self.motion is not None:
            self.motion.update(box)
        self.feature = update_feature(self.feature, feature, momentum)
        self.hits += 1
        self.time_since_update = 0
        self.confirmed = self.hits >= self.min_hits


class Tracker:
    def __init__(self, iou_thresh=0.3, max_age=30, min_hits=3, use_kalman=True,
                 matching="hungarian", use_appearance=False, appearance_weight=0.5, feature_momentum=0.1):
        if not 0 <= iou_thresh <= 1 or not 0 <= appearance_weight <= 1 or not 0 <= feature_momentum <= 1:
            raise ValueError("Thresholds and weights must be between zero and one")
        if not isinstance(max_age, int) or max_age < 0 or not isinstance(min_hits, int) or min_hits < 1:
            raise ValueError("max_age must be nonnegative and min_hits must be positive")
        if matching not in ("greedy", "hungarian"):
            raise ValueError("Unknown matching method")
        if use_appearance and matching != "hungarian":
            raise ValueError("Appearance requires Hungarian matching")
        self.iou_thresh = iou_thresh
        self.max_age = max_age
        self.min_hits = min_hits
        self.use_kalman = use_kalman
        self.matching = matching
        self.use_appearance = use_appearance
        self.appearance_weight = appearance_weight
        self.feature_momentum = feature_momentum
        self.reset()

    def reset(self):
        self.tracks = []
        self.next_id = 1
        self._predictions = np.empty((0, 4), dtype=float)
        self.reappeared_ids = set()

    def update(self, dets, frame=None) -> np.ndarray:
        detections = self._validate_detections(dets)
        if self.use_appearance and frame is None:
            raise ValueError("Appearance mode requires a BGR frame")
        boxes = detections[:, :4]
        features = [extract_feature(frame, box) for box in boxes] if self.use_appearance else [None] * len(boxes)
        return self._advance(boxes, features)

    def update_with_features(self, dets, features) -> np.ndarray:
        detections = self._validate_detections(dets)
        if not self.use_appearance:
            raise ValueError("Precomputed features require appearance mode")
        if len(features) != len(detections):
            raise ValueError("One feature is required per detection")
        return self._advance(detections[:, :4], features)

    def _validate_detections(self, dets):
        detections = np.asarray(dets, dtype=np.float64)
        if detections.size == 0:
            detections = detections.reshape(0, 5)
        if detections.ndim != 2 or detections.shape[1] != 5:
            raise ValueError("Detections must have shape (N, 5)")
        if not np.isfinite(detections).all() or np.any(detections[:, 2:4] <= detections[:, :2]):
            raise ValueError("Detections must have finite coordinates and positive sizes")
        return detections

    def _advance(self, boxes, features):
        self.reappeared_ids = set()
        predictions = np.asarray([track.predict() for track in self.tracks], dtype=float).reshape(-1, 4)
        self._predictions = predictions.copy() if self.use_kalman else np.empty((0, 4), dtype=float)
        if self.use_appearance:
            overlaps = iou_matrix(predictions, boxes)
            appearance = appearance_cost([track.feature for track in self.tracks], features)
            costs = (1 - self.appearance_weight) * (1 - overlaps) + self.appearance_weight * appearance
            pairs, _, new_detections = assign_cost(costs, overlaps >= self.iou_thresh)
        else:
            matcher = match if self.matching == "hungarian" else greedy_match
            pairs, _, new_detections = matcher(predictions, boxes, self.iou_thresh)
        for track_index, detection_index in pairs:
            if self.tracks[track_index].confirmed and self.tracks[track_index].time_since_update > 1:
                self.reappeared_ids.add(self.tracks[track_index].id)
            self.tracks[track_index].update(boxes[detection_index], features[detection_index], self.feature_momentum)
        for detection_index in new_detections:
            self.tracks.append(Track(self.next_id, boxes[detection_index], self.use_kalman,
                                     self.min_hits, features[detection_index]))
            self.next_id += 1
        self.tracks = [
            track for track in self.tracks
            if (track.confirmed and track.time_since_update <= self.max_age)
            or (not track.confirmed and track.time_since_update == 0)
        ]
        return np.asarray([
            [*track.box, track.id] for track in self.tracks
            if track.confirmed and track.time_since_update == 0
        ], dtype=float).reshape(-1, 5)

    def predicted_boxes(self):
        return self._predictions.copy()

    def lost_boxes(self):
        return np.asarray([track.box for track in self.tracks if track.time_since_update > 0],
                          dtype=float).reshape(-1, 4)

    def lost_tracks(self):
        return np.asarray([[*track.box, track.id] for track in self.tracks if track.time_since_update > 0],
                          dtype=float).reshape(-1, 5)


def build_tracker(mode="full", **parameters) -> Tracker:
    if mode not in PRESETS:
        raise ValueError(f"Unknown tracker mode: {mode}")
    use_kalman, matching, use_appearance = PRESETS[mode]
    return Tracker(use_kalman=use_kalman, matching=matching, use_appearance=use_appearance, **parameters)
