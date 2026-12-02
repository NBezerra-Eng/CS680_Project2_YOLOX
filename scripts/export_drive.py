"""Export and verify the complete saved DriveSeg prediction sequence."""
import argparse
import csv
import json
import re
import subprocess
import tempfile
from collections import Counter
from pathlib import Path

from infer import ROOT, TOTAL, archive, capture, select_census, sha, study_class


def rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def prepare(run, table, frame_count):
    if json.loads((run/"run_status.json").read_text())["state"] != "complete" or rows(run/"failed_frames.csv"):
        raise ValueError("Inference run has incomplete or failed frames")
    records = rows(run/"frame_detections.csv")
    if sorted(int(r["frame_id"]) for r in records) != list(range(frame_count)):
        raise ValueError("Missing, duplicate or unexpected successful frame ID")
    counts = Counter()
    groups = set()
    with table.open("w") as out:
        for r in rows(run/"object_detections.csv"):
            i = int(r["frame_id"])
            group = r["study_class"]
            if not 0 <= i < frame_count or group != (study_class(int(r["coco_index"])) or ""):
                raise ValueError(f"Invalid prediction join or study class at {i}")
            score, x1, y1, x2, y2 = (float(r[k]) for k in ("score","x1","y1","x2","y2"))
            if not (0 <= score <= 1 and 0 <= x1 < x2 <= 1920 and 0 <= y1 < y2 <= 1080):
                raise ValueError(f"Invalid source coordinates or score at {i}")
            print(i, group or "other", json.dumps(r["class"]), score, x1, y1, x2, y2, file=out)
            counts[i] += 1
            groups.add((i,group))
    for r in records:
        i = int(r["frame_id"])
        if (int(r["width"]),int(r["height"])) != (1920,1080) or any(
            int(r["pred_"+g]) != ((i,g) in groups) for g in ("vehicle","pedestrian")
        ):
            raise ValueError(f"Frame record disagrees with prediction rows at {i}")
    return counts


def verify(output, video, counts, frame_count):
    log = rows(output/"source-order.csv")
    for i, r in enumerate(log):
        match = re.fullmatch(r"frames/(\d{6})_img\.jpg", r["member"])
        if not match or int(match[1]) != i or int(r["output_index"]) != i or int(r["boxes"]) != counts[i]:
            raise ValueError(f"Source-order verification failed at {i}")
    if len(log) != frame_count:
        raise ValueError("Incomplete source log")
    probe = json.loads(capture("ffprobe","-v","error","-count_frames","-select_streams","v:0",
                               "-show_streams","-of","json",video))["streams"][0]
    if ([probe[k] for k in ("codec_name","width","height","avg_frame_rate","nb_read_frames")]
            != ["h264",1920,1080,"30/1",str(frame_count)] or abs(float(probe["duration"])-frame_count/30)>1/30):
        raise ValueError(f"Unexpected stream properties: {probe}")
    # Decode sequentially with fatal error handling, extracting by presentation index.
    with tempfile.TemporaryDirectory(dir=output) as temp:
        samples = sorted(i for i in {0, 1584, frame_count - 1} if i < frame_count)
        select = "+".join(f"eq(n\\,{i})" for i in samples)
        subprocess.run(["ffmpeg","-v","error","-xerror","-i",video,"-vf","select="+select,
                        "-fps_mode","passthrough",Path(temp)/"%d.png"],check=True)
        for index,i in enumerate(samples,1):
            (Path(temp)/f"{index}.png").rename(output/f"{i:06d}-decoded.png")
    return probe


def write_video(run, output, frames, binary, frame_count):
    partial = output/"annotated-drive.partial.mp4"
    encoder = ["ffmpeg","-v","error","-f","rawvideo","-pix_fmt","bgr24","-s","1920x1080",
               "-r","30","-i","pipe:0","-c:v","libx264","-preset","veryfast","-crf","18",
               "-pix_fmt","yuv420p","-movflags","+faststart",str(partial)]
    with tempfile.TemporaryDirectory(dir=output) as scratch:
        table = Path(scratch)/"boxes"
        counts = prepare(run, table, frame_count)
        with subprocess.Popen(encoder, stdin=subprocess.PIPE) as enc:
            try:
                subprocess.run([binary, frames, table, output, str(frame_count)], stdout=enc.stdin, check=True)
            finally:
                enc.stdin.close()
            if enc.wait():
                raise RuntimeError("FFmpeg encoding failed")
    probe = verify(output, partial, counts, frame_count)
    return partial, encoder, probe, counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",required=True,type=Path)
    parser.add_argument("--output",required=True,type=Path)
    parser.add_argument("--census-dir", type=Path, help="Use the census associated with this run")
    args = parser.parse_args()
    run, output = args.run, args.output
    identity = json.loads((run/"manifest.json").read_text())["identity"]
    census = select_census(ROOT/"results", args.census_dir)
    if (census.census_sha256, census.sample_sha256) != (identity["census_sha256"], identity["sample_sha256"]):
        raise ValueError("Census fingerprint mismatch")
    prefixes = ";".join(capture("brew","--prefix",p) for p in ("opencv@4","libzip"))
    subprocess.run(["cmake","-S",ROOT,"-B",ROOT/"build","-DCMAKE_PREFIX_PATH="+prefixes],check=True)
    subprocess.run(["cmake","--build",ROOT/"build","--target","driveseg_export"],check=True)
    output.mkdir()
    ssd = Path((ROOT/".cs680-ssd-root").read_text().strip())
    with archive(None, ssd) as (frames, fingerprint):
        if fingerprint != identity["frames_sha256"]:
            raise ValueError("Frame archive fingerprint mismatch")
        partial, encoder, probe, counts = write_video(run, output, frames, ROOT/"build/driveseg_export", TOTAL)
    evidence = dict(run=str(run), census=str(census.directory), frames_sha256=fingerprint,
                    census_sha256=identity["census_sha256"], encoder=encoder, stream=probe,
                    csv_sha256={p.name:sha(p) for p in (run/"frame_detections.csv",run/"object_detections.csv")},
                    source_ids="000000–004999 verified exactly once in ascending order",
                    object_rows=sum(counts.values()), video_sha256=sha(partial))
    (output/"verification.json").write_text(json.dumps(evidence,indent=2)+"\n")
    partial.rename(output/"annotated-drive.mp4")


if __name__ == "__main__":
    try:
        main()
    except ValueError as error:
        raise SystemExit(str(error)) from None
