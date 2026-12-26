import numpy as np


def box_measurement(box):
    coordinates = np.asarray(box, dtype=np.float64)
    if coordinates.shape != (4,) or not np.isfinite(coordinates).all():
        raise ValueError("Expected four finite box coordinates")
    size = coordinates[2:] - coordinates[:2]
    if np.any(size <= 0):
        raise ValueError("Box width and height must be positive")
    return np.concatenate((coordinates[:2] + size / 2, size))


class KalmanBox:
    def __init__(self, box):
        measurement = box_measurement(box)
        self.mean = np.concatenate((measurement, np.zeros(4)))
        self.transition = np.eye(8)
        self.transition[:4, 4:] = np.eye(4)
        self.observation = np.eye(4, 8)
        scale = self.mean[3]
        deviations = np.array([scale / 10] * 4 + [scale / 16] * 4)
        self.covariance = np.diag(deviations ** 2)

    def _noise(self, position_weight, velocity_weight=None):
        scale = max(float(self.mean[3]), 1.0)
        deviations = [scale * position_weight] * 4
        if velocity_weight is not None:
            deviations += [scale * velocity_weight] * 4
        return np.diag(np.square(deviations))

    def _box(self):
        center = self.mean[:2]
        size = self.mean[2:4]
        return np.concatenate((center - size / 2, center + size / 2))

    def _limit_size(self):
        invalid = self.mean[2:4] < 1e-3
        self.mean[2:4] = np.maximum(self.mean[2:4], 1e-3)
        self.mean[6:8][invalid] = 0

    def predict(self) -> np.ndarray:
        noise = self._noise(1 / 20, 1 / 160)
        self.mean = self.transition @ self.mean
        self.covariance = self.transition @ self.covariance @ self.transition.T + noise
        self._limit_size()
        return self._box()

    def update(self, box) -> np.ndarray:
        measurement = box_measurement(box)
        noise = self._noise(1 / 20)
        residual = measurement - self.observation @ self.mean
        projected = self.observation @ self.covariance @ self.observation.T + noise
        gain = np.linalg.solve(projected, self.observation @ self.covariance).T
        self.mean += gain @ residual
        remainder = np.eye(8) - gain @ self.observation
        self.covariance = remainder @ self.covariance @ remainder.T + gain @ noise @ gain.T
        self._limit_size()
        return self._box()
