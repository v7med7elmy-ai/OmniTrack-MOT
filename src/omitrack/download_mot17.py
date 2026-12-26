import argparse
import re
import shutil
import tempfile
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath

ANNOTATIONS_URL = "https://motchallenge.net/data/MOT17Labels.zip"
SEQUENCE_PATTERN = re.compile(r"MOT17-\d{2}-(DPM|FRCNN|SDP)")


def extract_training_files(archive_path, output_directory, images=False, sequence=None, overwrite=False):
    output_directory = Path(output_directory)
    with zipfile.ZipFile(archive_path) as archive:
        selected = []
        for entry in archive.infolist():
            parts = PurePosixPath(entry.filename).parts
            if entry.is_dir() or "train" not in parts:
                continue
            start = parts.index("train")
            relative = parts[start:]
            if len(relative) < 3 or not SEQUENCE_PATTERN.fullmatch(relative[1]):
                continue
            if sequence is not None and relative[1] != sequence:
                continue
            suffix = relative[2:]
            annotation = suffix in (("seqinfo.ini",), ("det", "det.txt"), ("gt", "gt.txt"))
            image = len(suffix) == 2 and suffix[0] == "img1" and re.fullmatch(r"\d{6}\.jpg", suffix[1])
            if (images and image) or (not images and annotation):
                selected.append((entry, output_directory.joinpath(*relative)))
        if not selected:
            raise ValueError("Archive contains no requested training files")
        if not overwrite:
            existing = next((target for _, target in selected if target.exists()), None)
            if existing is not None:
                raise FileExistsError(existing)
        for entry, target in selected:
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(entry) as source, target.open("wb") as destination:
                shutil.copyfileobj(source, destination)
    return len(selected)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("data/MOT17"))
    parser.add_argument("--annotations-archive", type=Path)
    parser.add_argument("--images-archive", type=Path)
    parser.add_argument("--images-only", action="store_true")
    parser.add_argument("--sequence")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.sequence and not SEQUENCE_PATTERN.fullmatch(args.sequence):
        parser.error("Invalid MOT17 training sequence name")
    if args.images_only and not args.images_archive:
        parser.error("--images-only requires --images-archive")
    if not args.images_only:
        with tempfile.TemporaryDirectory(prefix="omni_labels_") as temporary:
            archive = args.annotations_archive
            if archive is None:
                archive = Path(temporary) / "MOT17Labels.zip"
                urllib.request.urlretrieve(ANNOTATIONS_URL, archive)
            count = extract_training_files(archive, args.output, sequence=args.sequence, overwrite=args.overwrite)
            print(f"Extracted {count} annotation files")
    if args.images_archive:
        count = extract_training_files(args.images_archive, args.output, images=True,
                                       sequence=args.sequence, overwrite=args.overwrite)
        print(f"Extracted {count} images")


if __name__ == "__main__":
    main()
