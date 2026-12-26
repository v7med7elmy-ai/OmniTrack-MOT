import numpy as np
import pytest

from omitrack.data_io import detection_metrics, group_by_frame, load_detections, load_ground_truth
from omitrack.data_io import non_max_suppression, preprocess_detections, read_sequence_info
from omitrack.data_io import xywh_to_xyxy, xyxy_to_xywh


def test_coordinate_conversion():
    boxes = np.array([[2, 3, 4, 5], [-2, 0, 1, 3]])
    assert np.allclose(xyxy_to_xywh(xywh_to_xyxy(boxes)), boxes)
    assert xywh_to_xyxy([]).shape == (0, 4)


def test_loading_preprocessing_and_empty_frames(sequence):
    info = read_sequence_info(sequence)
    raw = load_detections(sequence)
    cleaned = preprocess_detections(raw, 0.8, 0.5)
    frames = group_by_frame(cleaned, info["frame_count"])
    assert len(raw) == 4
    assert len(cleaned) == 3
    assert frames[3].shape == (0, 5)
    assert np.allclose(frames[1][0], [10, 10, 30, 50, 0.9])
    assert detection_metrics(cleaned, load_ground_truth(sequence))["recall"] == 1


def test_metrics_one_to_one(sequence):
    raw = load_detections(sequence)
    truth = load_ground_truth(sequence)
    metrics = detection_metrics(raw, truth)
    assert metrics == {"true_positives": 3, "precision": 0.75, "recall": 1.0}


def test_invalid_detection_rejected(sequence):
    (sequence / "det" / "det.txt").write_text("1,-1,0,0,-2,4,1\n")
    with pytest.raises(ValueError, match="box size"):
        load_detections(sequence)


def test_nms_empty_and_score_order():
    assert non_max_suppression([], []).shape == (0,)
    kept = non_max_suppression([[0, 0, 10, 10], [0, 0, 10, 10]], [0.2, 0.9])
    assert kept.tolist() == [1]


def test_annotation_archive_extraction(tmp_path):
    import zipfile

    from omitrack.download_mot17 import extract_training_files

    archive = tmp_path / "labels.zip"
    with zipfile.ZipFile(archive, "w") as destination:
        destination.writestr("train/MOT17-02-FRCNN/seqinfo.ini", "[Sequence]")
        destination.writestr("test/MOT17-01-FRCNN/seqinfo.ini", "[Sequence]")
        destination.writestr("train/MOT17-02-FRCNN/../../outside", "invalid")
    output = tmp_path / "data"
    assert extract_training_files(archive, output) == 1
    assert (output / "train/MOT17-02-FRCNN/seqinfo.ini").is_file()
    with pytest.raises(FileExistsError):
        extract_training_files(archive, output)
