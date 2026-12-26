import pytest


@pytest.fixture
def sequence(tmp_path):
    folder = tmp_path / "MOT17-02-FRCNN"
    (folder / "det").mkdir(parents=True)
    (folder / "gt").mkdir()
    (folder / "seqinfo.ini").write_text(
        "[Sequence]\nname=MOT17-02-FRCNN\nseqLength=4\nframeRate=30\nimWidth=100\nimHeight=100\n"
    )
    (folder / "det" / "det.txt").write_text(
        "1,-1,10,10,20,40,0.9,-1,-1,-1\n"
        "1,-1,10,10,20,40,0.7,-1,-1,-1\n"
        "2,-1,12,10,20,40,0.9,-1,-1,-1\n"
        "4,-1,16,10,20,40,0.9,-1,-1,-1\n"
    )
    (folder / "gt" / "gt.txt").write_text(
        "1,1,10,10,20,40,1,1,1\n"
        "2,1,12,10,20,40,1,1,1\n"
        "4,1,16,10,20,40,1,1,1\n"
    )
    return folder
