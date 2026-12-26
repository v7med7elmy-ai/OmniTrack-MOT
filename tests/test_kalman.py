import numpy as np
import pytest

from omitrack.kalman import KalmanBox


def test_motion_estimates_velocity():
    model = KalmanBox([0, 0, 20, 40])
    for step in range(1, 15):
        model.predict()
        model.update([step * 3, 0, step * 3 + 20, 40])
    prediction = model.predict()
    assert model.mean[4] > 2
    assert abs(prediction[0] - 45) < 3
    assert np.allclose(model.covariance, model.covariance.T)


def test_size_remains_positive():
    model = KalmanBox([0, 0, 10, 10])
    model.mean[6:] = -100
    box = model.predict()
    assert np.all(box[2:] > box[:2])


def test_invalid_measurement():
    with pytest.raises(ValueError):
        KalmanBox([1, 2, 1, 4])
