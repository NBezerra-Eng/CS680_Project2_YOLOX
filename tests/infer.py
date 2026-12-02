"""Exercise interruption, retry, CSV export, and resume identity in a temporary study."""
import csv
import importlib.util
import json
import sys
import tempfile
from argparse import Namespace
from pathlib import Path
from unittest.mock import patch

scripts = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(scripts))
spec = importlib.util.spec_from_file_location("infer_runner", scripts / "infer.py")
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)
import study_inputs

with tempfile.TemporaryDirectory() as tmp:
    ssd = Path(tmp)
    root = ssd / "Repos/CS680_Project2_YOLOX"
    census = root / "results" / "census-fixture"
    census.mkdir(parents=True)
    (root / ".cs680-ssd-root").write_text(str(ssd))
    model = ssd / "Models/YOLOX/yolox_s.onnx"
    model.parent.mkdir(parents=True)
    model.write_bytes(b"test model")
    sample = census / "review_frames.csv"
    sample.write_text("frame_id\n000000\n")
    (census / "frame_census.csv").write_text(
        "frame_id,vehicle_pixels,pedestrian_pixels\n000000,1,0\n000001,1,1\n000002,1,1\n")
    archive = ssd / "frames.zip"
    archive.write_bytes(b"fixture input identity")
    binary = ssd / "fixture_detector"
    binary.write_text('''#!/usr/bin/env python3
import sys, json
from pathlib import Path
if "--version" in sys.argv:
    print("fixture dependency version")
    sys.exit(0)
args = sys.argv
ids = Path(args[args.index("--ids")+1]).read_text().splitlines()
out = Path(args[args.index("--output")+1])
out.mkdir()
with (out/"frames.jsonl").open("w") as dst:
    for frame in ids:
        key = f"{int(frame):06d}"
        row = dict(id=key,width=10,height=10,ms=2,objects=[])
        if "--display" in args and frame == "1":
            dst.write(json.dumps(dict(id=key,error="decode_error"))+"\\n")
            dst.write('{"id":')
            sys.exit(2)
        if frame == "1":
            row["objects"] = [[0,"person",0.8,1,1,5,6]]
        dst.write(json.dumps(row)+"\\n")
print("Processed batch")
''')
    binary.chmod(0o700)
    args = Namespace(display=True, resume=None, frames_zip=archive, census_dir=None)
    with patch.multiple(runner, ROOT=root, MODEL_SHA=runner.sha(model),
                        TOTAL=3, build=lambda: binary), patch.multiple(study_inputs, TOTAL=3, SAMPLE_SHA=runner.sha(sample)), patch.object(runner, "capture", return_value="fixture"):
        assert runner.execute(args) == 2
        run, = (root/"results").glob("infer-*")
        status = run/"run_status.json"
        assert json.loads(status.read_text()) == dict(state="partial",processed=1,failed=1,remaining=2)
        args.resume = run
        args.display = False
        archive.write_bytes(b"different")
        try:
            runner.execute(args)
        except ValueError as e:
            assert "Cannot resume" in str(e)
        else:
            raise AssertionError("Accepted changed inputs")
        archive.write_bytes(b"fixture input identity")

        # A valid census can still be the wrong evidence for this checkpoint.
        def snapshot():
            return {p.relative_to(run): p.read_bytes() for p in run.rglob("*") if p.is_file()}

        before = snapshot()
        census_file = census/"frame_census.csv"
        original = census_file.read_bytes()
        census_file.write_bytes(original.replace(b"000001,1,1", b"000001,0,1"))
        try:
            runner.execute(args)
        except ValueError as error:
            assert "Cannot resume" in str(error)
        else:
            raise AssertionError("Resumed with different census data")
        assert snapshot() == before

        census_file.write_bytes(original)
        args.census_dir = census.rename(ssd/"relocated census")
        assert runner.execute(args) == 0
        assert json.loads(status.read_text()) == dict(state="complete",processed=3,failed=0,remaining=0)
        with (run/"frame_detections.csv").open() as f:
            rows = list(csv.DictReader(f))
        assert [(r["frame_id"], r["pred_pedestrian"]) for r in rows] == [
            ("000000","0"), ("000001","1"), ("000002","0")]
        with (run/"frame_presence.csv").open() as f:
            rates = list(csv.DictReader(f))
        assert rates[0]["false_alarm_rate"] == "N/A"
        assert rates[2]["positive_detection_rate"] == "0.5"
        assert runner.execute(args) == 0
        assert len(list(run.glob("attempt-*"))) == 2
