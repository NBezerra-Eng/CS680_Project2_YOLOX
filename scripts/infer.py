"""Run or resume the full DriveSeg sequence on the local Mac."""
import argparse
import csv
import fcntl
import hashlib
import json
import platform
import shutil
import subprocess
import sys
import tempfile
import zipfile
from collections import Counter
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from study_inputs import MODEL_SHA, TOTAL, select_census, sha

from verify_yolox import git_info

ROOT = Path(__file__).resolve().parents[1]
MEMBER = "DriveSeg (Manual)/frames.zip"


def save(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2) + "\n")
    tmp.replace(path)


def capture(*args):
    return subprocess.check_output(args, cwd=ROOT, text=True).strip()


def build():
    prefixes = ";".join(capture("brew", "--prefix", name) for name in ("opencv@4", "libzip"))
    subprocess.run(["cmake", "-S", ".", "-B", "build", "-DCMAKE_BUILD_TYPE=Release",
                    "-DCMAKE_PREFIX_PATH=" + prefixes], cwd=ROOT, check=True)
    subprocess.run(["cmake", "--build", "build", "--target", "driveseg_infer", "--config", "Release"],
                   cwd=ROOT, check=True)
    return ROOT / "build/driveseg_infer"


@contextmanager
def archive(direct, ssd):
    if direct:
        yield direct.resolve(), sha(direct)
        return
    with tempfile.TemporaryDirectory(prefix="driveseg-") as scratch:
        path = Path(scratch) / "frames.zip"
        release = ssd / "Datasets/MIT_DriveSeg_Manual/DriveSeg (Manual).zip"
        with zipfile.ZipFile(release) as outer:
            size = outer.getinfo(MEMBER).file_size
            if shutil.disk_usage(scratch).free < size:
                raise OSError(f"Need {size:,} free bytes in {scratch} for frames.zip")
            h = hashlib.sha256()
            copied = 0
            print(f"Staging {size:,} bytes to local temporary storage", flush=True)
            with outer.open(MEMBER) as src, path.open("xb") as dst:
                for chunk in iter(lambda: src.read(4 << 20), b""):
                    dst.write(chunk)
                    h.update(chunk)
                    copied += len(chunk)
                    if copied % (512 << 20) < len(chunk):
                        print(f"Staged {copied:,} bytes", flush=True)
        yield path, h.hexdigest()


def checkpoints(run):
    rows = {}
    for attempt in sorted(run.glob("attempt-*/frames.jsonl")):
        with attempt.open("rb") as src:
            for line in src:
                if not line.endswith(b"\n"):
                    break  # A killed writer may leave a partial final record.
                row = json.loads(line)
                key = row["id"]
                if key != f"{int(key):06d}" or not 0 <= int(key) < TOTAL:
                    raise ValueError(f"Invalid checkpoint frame {key}")
                if key in rows and "error" not in rows[key]:
                    raise ValueError(f"Duplicate completed frame {key}")
                rows[key] = row
    return rows


def study_class(category):
    if category == 0:
        return "pedestrian"
    if category in (2, 5, 7):
        return "vehicle"
    return ""


def export(run, rows, census):
    good = {}
    failed = 0
    with (run/"frame_detections.csv").open("w", newline="") as frames, \
         (run/"object_detections.csv").open("w", newline="") as objects, \
         (run/"failed_frames.csv").open("w", newline="") as errors:
        fw, ow, ew = map(csv.writer, (frames, objects, errors))
        fw.writerow(("frame_id","width","height","pred_vehicle","pred_pedestrian","inference_ms"))
        ow.writerow(("frame_id","coco_index","class","study_class","score","x1","y1","x2","y2"))
        ew.writerow(("frame_id","reason"))
        for key, row in sorted(rows.items()):
            if "error" in row:
                ew.writerow((key,row["error"]))
                failed += 1
                continue
            present = set()
            for category, name, score, x1, y1, x2, y2 in row["objects"]:
                if not (0 <= x1 < x2 <= row["width"] and 0 <= y1 < y2 <= row["height"] and score > .25):
                    raise ValueError(f"Invalid detection on {key}")
                group = study_class(category)
                present.add(group)
                ow.writerow((key,category,name,group,score,x1,y1,x2,y2))
            fw.writerow((key,row["width"],row["height"],int("vehicle" in present),
                         int("pedestrian" in present),row["ms"]))
            good[key] = present
    if len(good) == TOTAL:
        presence(run, good, census)
    return dict(processed=len(good), failed=failed, remaining=TOTAL-len(good))


def presence(run, predictions, census):
    labels = census.labels
    if len(labels) != TOTAL or {r["frame_id"] for r in labels} != predictions.keys():
        raise ValueError("Census and prediction coverage differ")
    with (run/"frame_presence.csv").open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(("class","method","tp","fn","fp","tn","positive_detection_rate","false_alarm_rate"))
        for group in ("vehicle","pedestrian"):
            for method in ("YOLOX-S","always_present"):
                counts = Counter()
                for row in labels:
                    actual = row[group + "_pixels"] > 0
                    reported = method == "always_present" or group in predictions[row["frame_id"]]
                    counts[actual, reported] += 1
                tp, fn = counts[True, True], counts[True, False]
                fp, tn = counts[False, True], counts[False, False]
                positive_rate = tp / (tp + fn) if tp + fn else "N/A"
                false_alarm_rate = fp / (fp + tn) if fp + tn else "N/A"
                writer.writerow((group, method, tp, fn, fp, tn, positive_rate, false_alarm_rate))


def run_detector(cmd, lock, status, counts, rows, journal):
    """Publish progress after the child's flushed batches, with journals authoritative."""
    previous_failures = {key for key, row in rows.items() if "error" in row}
    position = 0
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True,
                          pass_fds=(lock.fileno(),)) as child:
        try:
            for line in child.stdout:
                print(line, end="", flush=True)
                if not journal.exists():
                    continue
                with journal.open("rb") as records:
                    records.seek(position)
                    for entry in records:
                        if not entry.endswith(b"\n"):
                            break
                        row = json.loads(entry)
                        position = records.tell()
                        key = row["id"]
                        counts["failed"] -= int(key in previous_failures)
                        if "error" in row:
                            counts["failed"] += 1
                        else:
                            counts["processed"] += 1
                            counts["remaining"] -= 1
                save(status, dict(state="running", **counts))
            return child.wait()
        except BaseException:
            if child.poll() is None:
                child.terminate()
            raise


def execute(args):
    ssd = Path((ROOT/".cs680-ssd-root").read_text().strip())
    results = ROOT/"results"
    if not results.samefile(ssd/"Repos/CS680_Project2_YOLOX/results"):
        raise ValueError("Run scripts/setup.sh to connect the shared results folder")
    census = select_census(results, args.census_dir)
    model = ssd/"Models/YOLOX/yolox_s.onnx"
    if sha(model) != MODEL_SHA:
        raise ValueError("Model differs from verified input")
    binary = build()
    with archive(args.frames_zip, ssd) as (frames, fingerprint):
        identity = dict(frames_sha256=fingerprint, model_sha256=MODEL_SHA, sample_sha256=census.sample_sha256,
                        census_sha256=census.census_sha256, executable_sha256=sha(binary),
                        dependencies=capture(binary,"--version"), backend="OpenCV DNN CPU", threads=1,
                        input="BGR float32 0–255, 640 square, top-left letterbox, pad 114",
                        score="objectness * best COCO probability > 0.25", nms="class-agnostic IoU > 0.45",
                        coordinates="source pixels xyxy exclusive")
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        run = args.resume.resolve() if args.resume else Path(tempfile.mkdtemp(prefix=f"infer-{stamp}-",dir=results))
        if run.parent.resolve() != results.resolve() or not run.name.startswith("infer-"):
            raise ValueError("Resume requires an inference directory under shared results")
        print(f"Run directory: {run}",flush=True)
        with (run/".lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise ValueError(f"Another inference process owns {run}") from error
            manifest = run/"manifest.json"
            if args.resume:
                if json.loads(manifest.read_text())["identity"] != identity:
                    raise ValueError("Cannot resume with changed inputs, executable, or settings")
            else:
                save(manifest,dict(identity=identity,system=platform.platform(),git_revision=git_info("rev-parse","HEAD"),
                                   command=sys.argv,source=str(args.frames_zip or MEMBER)))
            rows = checkpoints(run)
            completed = {int(key) for key, row in rows.items() if "error" not in row}
            ids = sorted(set(range(TOTAL)) - completed)
            counts = dict(processed=TOTAL-len(ids),failed=sum("error" in r for r in rows.values()),remaining=len(ids))
            status = run/"run_status.json"
            save(status,dict(state="running",**counts))
            code = 1
            try:
                if ids:
                    attempt = run/f"attempt-{len(list(run.glob('attempt-*'))):06d}"
                    with tempfile.TemporaryDirectory() as tmp:
                        selected = Path(tmp)/"ids.txt"
                        selected.write_text("".join(f"{i}\n" for i in ids))
                        cmd = [binary,"--model",model,"--frames-zip",frames,"--output",attempt,"--ids",selected]
                        if args.display:
                            cmd.append("--display")
                        code = run_detector(cmd, lock, status, counts, rows, attempt/"frames.jsonl")
                    if attempt.is_dir():
                        save(attempt/"command.json",dict(wrapper=sys.argv,binary=list(map(str,cmd))))
                else:
                    code = 0
            except KeyboardInterrupt:
                code = 130
            finally:
                save(status,dict(state="partial",**counts))
                counts = export(run,checkpoints(run),census)
                state = "complete" if counts["remaining"] == 0 and code in (0,2) else "partial"
                save(status,dict(state=state,**counts))
            print(f"{state}: {counts}",flush=True)
            return 0 if state == "complete" else code or 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames-zip", type=Path, help="Read an existing DriveSeg inner frames.zip directly")
    parser.add_argument("--display", action="store_true", help="Show each frame during inference (Escape to stop)")
    parser.add_argument("--resume", type=Path, help="Continue an existing results/infer-* run")
    parser.add_argument("--census-dir", type=Path, help="Use this complete census directory")
    try:
        raise SystemExit(execute(parser.parse_args()))
    except ValueError as error:
        parser.exit(1, f"{error}\n")
