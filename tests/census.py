"""Exercise the C++ archive reader with small, known image and ID-map pairs."""
import csv
import importlib.util
import struct
import subprocess
import sys
import tempfile
import warnings
import zipfile
import zlib
from pathlib import Path

spec = importlib.util.spec_from_file_location("census_runner", Path(__file__).resolve().parents[1] / "scripts/census.py")
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


def rgb_png(pixels):
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    header = struct.pack(">IIBBBBB", len(pixels), 1, 8, 2, 0, 0, 0)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) +
            chunk(b"IDAT", zlib.compress(b"\0" + b"".join(bytes(p) for p in pixels))) + chunk(b"IEND", b""))


with tempfile.TemporaryDirectory() as temporary:
    base = Path(temporary)
    image = rgb_png([(100, 0, 0)] * 4)
    ids = rgb_png([(1, 1, 1), (2, 2, 2), (2, 2, 2), (5, 5, 5)])
    # The image decoder reads the signature, so a lossless fixture works for the JPEG slot.
    with zipfile.ZipFile(base / "frames.zip", "w") as frames:
        frames.writestr("frames/.DS_Store", b"Finder metadata")
        for i in range(6):
            frames.writestr(f"frames/{i:06}_img.jpg", image)
    with zipfile.ZipFile(base / "labels.zip", "w") as labels:
        labels.writestr("labels/000000_gt_id.png", ids)
        labels.writestr("labels/000002_gt_id.png", rgb_png([(1, 1, 1)]))
        labels.writestr("labels/000003_gt_id.png", b"broken")
        labels.writestr("labels/000004_gt_id.png", rgb_png([(2, 1, 0)] * 4))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            for _ in range(2):
                labels.writestr("labels/000005_gt_id.png", ids)
    run = base / "test"
    subprocess.run([sys.argv[1], base, run], check=True)
    with (run / "frame_census.csv").open() as f:
        assert list(csv.reader(f))[1:] == [["000000", "4", "1", "1", "2"]]
    with (run / "issues.csv").open() as f:
        issues = {(int(r["frame_id"]), r["issue"]) for r in csv.DictReader(f)}
    assert {(1, "missing_label"), (2, "size_mismatch"), (3, "unreadable_label"),
            (4, "unexpected_class_value"), (5, "duplicate_label")} <= issues
    assert runner.summarize(run)["categories"]["both"] == 1
    assert not (run / "review_frames.csv").exists()
