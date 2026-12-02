"""Verify the pinned CPU detector on the original, non-review DriveSeg frame."""
import argparse
import csv
import hashlib
import io
import json
import platform
import shlex
import sys
import subprocess
import tempfile
import zipfile
from datetime import datetime, timezone
from pathlib import Path

from study_inputs import MODEL_SHA, SAMPLE_SHA, select_census

ROOT = Path(__file__).resolve().parents[1]
RELEASE_URL = "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_s.onnx"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def command(*args):
    return subprocess.check_output(args, cwd=ROOT, text=True).strip()


def git_info(*args):
    if not (ROOT / ".git").exists():
        return "source archive"
    return command("git", *args)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frame", required=True, choices=["001584"])
    parser.add_argument("--census-dir", type=Path, help="Use this complete census directory")
    args = parser.parse_args()
    frame = args.frame
    ssd = Path((ROOT / ".cs680-ssd-root").read_text().strip())
    results = ROOT / "results"
    if not results.samefile(ssd / "Repos/CS680_Project2_YOLOX/results"):
        raise ValueError("Run scripts/setup.sh to connect shared results")
    census = select_census(results, args.census_dir)
    sample = (census.directory / "review_frames.csv").read_bytes()
    if digest(sample) != SAMPLE_SHA or frame in {r["frame_id"] for r in csv.DictReader(io.StringIO(sample.decode()))}:
        raise ValueError("Frozen sample mismatch or selected frame is reserved for review")
    model = ssd / "Models/YOLOX/yolox_s.onnx"
    if digest(model.read_bytes()) != MODEL_SHA:
        raise ValueError("Unexpected model hash")
    binary = ROOT / "build/driveseg_detect"
    subprocess.run(["cmake", "--build", "build", "--target", "driveseg_detect"], cwd=ROOT, check=True)
    source = ssd / "Datasets/MIT_DriveSeg_Manual/DriveSeg (Manual).zip"
    member = f"frames/{frame}_img.jpg"
    with zipfile.ZipFile(source) as outer, outer.open("DriveSeg (Manual)/frames.zip") as nested:
        with zipfile.ZipFile(nested) as frames:
            jpeg = frames.read(member)
    # Stage all evidence together on the output volume; publish only after validation.
    with tempfile.TemporaryDirectory(dir=results, prefix=".verify-") as temp:
        scratch = Path(temp)
        original = scratch / f"{frame}.jpg"
        original.write_bytes(jpeg)
        stage = scratch / "output"
        version = command(binary, model, original, frame, stage)
        prediction = json.loads((stage / "prediction.json").read_text())
        if (prediction["width"], prediction["height"], prediction["frame_id"]) != (1920, 1080, frame):
            raise ValueError("Unexpected frame identity or dimensions")
        for d in prediction["detections"]:
            x1, y1, x2, y2 = d["xyxy"]
            if not (0 <= x1 < x2 <= 1920 and 0 <= y1 < y2 <= 1080 and d["score"] > 0.25):
                raise ValueError("Invalid source-space prediction")
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        run = results / f"yolox-{frame}-{stamp}-{scratch.name[-8:]}"
        sources = ["CMakeLists.txt", "detect.cpp", "yolox.cpp", "yolox.hpp", "scripts/verify_yolox.py", "scripts/study_inputs.py"]
        manifest = dict(command=shlex.join(["python3", *sys.argv]), census_sha256=census.census_sha256,
                        model_url=RELEASE_URL, model_sha256=MODEL_SHA, input_member=member,
                        input_sha256=digest(jpeg), frozen_sample_sha256=SAMPLE_SHA,
                        git_revision=git_info("rev-parse", "HEAD"),
                        git_status=git_info("status", "--porcelain"),
                        source_sha256={p: digest((ROOT/p).read_bytes()) for p in sources},
                        executable_sha256=digest(binary.read_bytes()), opencv=version,
                        system=platform.platform(), backend="OpenCV", target="CPU", threads=1,
                        preprocessing="BGR float32 NCHW 0-255; bilinear 640x360 top-left; 280 bottom rows padded with 114",
                        output_shape=[1,8400,85], strides=[8,16,32], coordinate_scale=3,
                        score="objectness * best COCO probability > 0.25",
                        nms="class-agnostic inclusive-pixel IoU > 0.45; wholly padded boxes discarded; clip after NMS",
                        box_format="original-image pixel xyxy, right and bottom bounds exclusive",
                        detection_count=len(prediction["detections"]))
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        stage.rename(run)
        print(run)


if __name__ == "__main__":
    try:
        main()
    except ValueError as error:
        raise SystemExit(str(error)) from None
