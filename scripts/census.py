#!/usr/bin/env python3
"""Run the Manual release census and freeze the pre-inference review sample."""
import argparse
import csv
import json
import random
import shutil
import subprocess
import tempfile
import zipfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TOTAL = 5000
CATEGORIES = ("neither", "pedestrian_only", "vehicle_only", "both")


def write_csv(path, header, rows):
    with path.open("x", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(header)
        writer.writerows(rows)


def summarize(run):
    blocks = [[0] * 4 for _ in range(10)]
    valid = set()
    with (run / "frame_census.csv").open() as source:
        for row in csv.DictReader(source):
            frame = int(row["frame_id"])
            if frame in valid or not 0 <= frame < TOTAL:
                raise ValueError(f"Invalid or repeated frame ID {frame}")
            valid.add(frame)
            vehicle, ped = int(row["vehicle_pixels"]), int(row["pedestrian_pixels"])
            if min(vehicle, ped) < 0 or vehicle + ped > int(row["width"]) * int(row["height"]):
                raise ValueError(f"Invalid pixel total for {frame}")
            blocks[frame // 500][2 * (vehicle > 0) + (ped > 0)] += 1
    with (run / "issues.csv").open() as source:
        invalid = {int(row["frame_id"]) for row in csv.DictReader(source)}
    if valid & invalid or valid | invalid != set(range(TOTAL)):
        raise ValueError("Valid and flagged IDs do not partition the expected sequence")
    counts = [sum(column) for column in zip(*blocks)]
    if sum(counts) != len(valid):
        raise ValueError("Category totals differ from coverage")
    write_csv(run / "blocks.csv", ["first_id", "last_id", "valid", *CATEGORIES, "pedestrian_positive"],
              [(i * 500, i * 500 + 499, sum(b), *b, b[1] + b[3]) for i, b in enumerate(blocks)])
    ped = counts[1] + counts[3]
    summary = dict(expected=TOTAL, valid=len(valid), flagged=len(invalid),
                   categories=dict(zip(CATEGORIES, counts)), pedestrian_positive=ped,
                   pedestrian_fraction=ped / len(valid) if valid else None)
    (run / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    if len(valid) == TOTAL:
        rng = random.Random(680)
        write_csv(run / "review_frames.csv", ["frame_id"],
                  [(f"{rng.randrange(start, start + 50):06}",) for start in range(0, TOTAL, 50)])
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--executable", type=Path, default=ROOT / "build/driveseg_census")
    args = parser.parse_args()
    root = Path((ROOT / ".cs680-ssd-root").read_text().strip())
    results = ROOT / "results"
    if not results.samefile(root / "Repos/CS680_Project2_YOLOX/results"):
        raise ValueError("Run scripts/setup.sh to connect results to the shared SSD")
    archive = root / "Datasets/MIT_DriveSeg_Manual/DriveSeg (Manual).zip"
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    # Unique workspace and exclusive creation of the final run protect concurrent runs.
    with tempfile.TemporaryDirectory(dir=results, prefix=".census-work-") as scratch:
        work = Path(scratch)
        with zipfile.ZipFile(archive) as release:
            prefix = "DriveSeg (Manual)/"
            key = json.loads(release.read(prefix + "config.json"))
            classes = {c["id"]: c["label"] for c in key["labels"]}
            if set(classes) != set(range(1, 13)) or (classes[1], classes[2]) != ("vehicle", "pedestrian"):
                raise ValueError("Unexpected DriveSeg class key")
            for name in ("frames.zip", "labels.zip"):
                with release.open(prefix + name) as src, (work / name).open("xb") as dst:
                    shutil.copyfileobj(src, dst, 1024 * 1024)
        run = results / f"census-{stamp}-{work.name[-8:]}"
        print(f"Writing {run}", flush=True)
        subprocess.run([args.executable.resolve(), work, run], check=True)
        summary = summarize(run)
        print(json.dumps(summary, indent=2))
        return int(summary["valid"] != TOTAL)


if __name__ == "__main__":
    raise SystemExit(main())
