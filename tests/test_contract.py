import numpy as np
import pytest

from omitrack.evaluate import validate_result
from omitrack.run_sequence import run_sequence


@pytest.mark.parametrize("mode", ["basic", "kalman", "hungarian"])
def test_sequence_integration(sequence, tmp_path, mode):
    output = tmp_path / f"{mode}.txt"
    count = run_sequence(sequence, output, mode, {"min_hits": 1})
    validate_result(output, 4)
    rows = np.loadtxt(output, delimiter=",", ndmin=2)
    assert count == len(rows) == 3
    assert rows[:, 0].tolist() == [1, 2, 4]
    assert rows[:, 1].tolist() == [1, 1, 1]


def test_duplicate_result_rejected(tmp_path):
    path = tmp_path / "duplicate.txt"
    path.write_text("1,1,0,0,10,10,1,-1,-1,-1\n" * 2)
    with pytest.raises(ValueError, match="Duplicate"):
        validate_result(path, 2)


def test_full_mode_sequence_integration(sequence, tmp_path):
    import cv2

    image_directory = sequence / "img1"
    image_directory.mkdir()
    for number in range(1, 5):
        assert cv2.imwrite(str(image_directory / f"{number:06d}.jpg"), np.zeros((100, 100, 3), np.uint8))
    output = tmp_path / "full.txt"
    assert run_sequence(sequence, output, "full", {"min_hits": 1}) == 3
    validate_result(output, 4)


def test_trackeval_integration(sequence, tmp_path):
    pytest.importorskip("trackeval")
    from omitrack.evaluate import evaluate_results

    results = tmp_path / "tracks"
    run_sequence(sequence, results / f"{sequence.name}.txt", "hungarian", {"min_hits": 1})
    metrics = evaluate_results(sequence.parent, results, tmp_path / "evaluation")
    combined = next(row for row in metrics if row["sequence"] == "COMBINED_SEQ")
    assert combined["MOTA"] == pytest.approx(1)
    assert combined["IDF1"] == pytest.approx(1)
    assert (tmp_path / "evaluation" / "metrics.csv").is_file()


def test_shared_features_match_standard_run(sequence, tmp_path):
    import cv2
    from omitrack.run_sequence import run_variants

    images = sequence / "img1"
    images.mkdir()
    for number in range(1, 5):
        assert cv2.imwrite(str(images / f"{number:06d}.jpg"), np.zeros((100, 100, 3), np.uint8))
    standard = tmp_path / "standard.txt"
    run_sequence(sequence, standard, "full", {"min_hits": 1})
    run_variants(sequence, tmp_path / "variants", {"full": ("full", {"min_hits": 1})})
    assert standard.read_text() == (tmp_path / "variants/full/tracks" / f"{sequence.name}.txt").read_text()


def test_identity_audit_counts_gaps(sequence, tmp_path):
    from omitrack.audit_ids import audit_tracking_ids

    (sequence / "gt" / "gt.txt").write_text(
        "1,1,10,10,20,40,1,1,1\n"
        "2,1,12,10,20,40,1,1,1\n"
        "4,1,16,10,20,40,1,1,1\n"
    )
    results = tmp_path / "basic" / "tracks" / "MOT17-02-FRCNN.txt"
    results.parent.mkdir(parents=True)
    results.write_text(
        "1,1,10,10,20,40,1,-1,-1,-1\n"
        "2,1,12,10,20,40,1,-1,-1,-1\n"
        "4,2,16,10,20,40,1,-1,-1,-1\n"
    )
    audit = audit_tracking_ids(sequence, results)
    assert audit["mode"] == "basic"
    assert audit["adjacent_matched_transitions"] == 1
    assert audit["adjacent_id_changes"] == 0
    assert audit["gap_returns_within_max_age"] == 1
    assert audit["same_id_within_max_age"] == 0


def test_identity_audit_finds_crossing(sequence, tmp_path):
    from omitrack.audit_ids import audit_tracking_ids

    (sequence / "gt" / "gt.txt").write_text(
        "1,1,0,10,10,20,1,1,1\n"
        "1,2,20,10,10,20,1,1,1\n"
        "2,1,20,10,10,20,1,1,1\n"
        "2,2,0,10,10,20,1,1,1\n"
    )
    results = tmp_path / "crossing.txt"
    results.write_text(
        "1,1,0,10,10,20,1,-1,-1,-1\n"
        "1,2,20,10,10,20,1,-1,-1,-1\n"
        "2,1,20,10,10,20,1,-1,-1,-1\n"
        "2,2,0,10,10,20,1,-1,-1,-1\n"
    )
    audit = audit_tracking_ids(sequence, results)
    assert audit["ground_truth_crossings"] == 1
    assert audit["stable_crossing_ids"] == 1
