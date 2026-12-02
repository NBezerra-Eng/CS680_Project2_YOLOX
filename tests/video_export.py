"""Verify frame identity and box placement in decoded pixels of a tiny drive."""
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import export_drive

width, height = 1920, 1080
levels = (40, 112, 192)


def gray_jpeg(level):
    return subprocess.check_output([
        "ffmpeg", "-v", "error", "-f", "rawvideo", "-pix_fmt", "gray",
        "-s", f"{width}x{height}", "-i", "pipe:0", "-frames:v", "1",
        "-c:v", "mjpeg", "-f", "image2pipe", "pipe:1",
    ], input=bytes([level]) * (width * height))


with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    frames = root / "frames.zip"
    with zipfile.ZipFile(frames, "w") as archive:
        for i in (2, 0, 1):
            archive.writestr(f"frames/{i:06d}_img.jpg", gray_jpeg(levels[i]))

    (root / "run_status.json").write_text('{"state":"complete"}')
    (root / "failed_frames.csv").write_text("frame_id,reason\n")
    (root / "frame_detections.csv").write_text(
        "frame_id,width,height,pred_vehicle,pred_pedestrian,inference_ms\n"
        "000001,1920,1080,0,0,1\n000002,1920,1080,0,1,1\n000000,1920,1080,1,0,1\n")
    (root / "object_detections.csv").write_text(
        "frame_id,coco_index,class,study_class,score,x1,y1,x2,y2\n"
        "000002,0,person,pedestrian,0.8,900,400,1100,650\n"
        "000000,2,car,vehicle,0.9,200,300,400,550\n")

    output = root / "export"
    output.mkdir()
    video, *_ = export_drive.write_video(root, output, frames, sys.argv[1], len(levels))
    assert export_drive.rows(output / "source-order.csv") == [
        dict(output_index=str(i), member=f"frames/{i:06d}_img.jpg", boxes=str(count))
        for i, count in enumerate((1, 0, 1))
    ]

    raw = subprocess.check_output(["ffmpeg", "-v", "error", "-xerror", "-i", video,
                                   "-pix_fmt", "rgb24", "-fps_mode", "passthrough", "-f", "rawvideo", "-"])
    assert len(raw) == len(levels) * width * height * 3

    def pixel(frame, x, y):
        offset = ((frame * height + y) * width + x) * 3
        return tuple(raw[offset:offset+3])

    for i, level in enumerate(levels):
        background = pixel(i, 800, 800)
        assert all(abs(channel - level) <= 10 for channel in background), (i, background)
        for x, y, box_frame in ((200, 425, 0), (900, 525, 2)):
            red, green, blue = pixel(i, x, y)
            if i != box_frame:
                assert all(abs(channel - level) <= 10 for channel in (red, green, blue)), (i, x, y)
            elif box_frame == 0:
                assert green > max(red, blue) + 80, (i, red, green, blue)
            else:
                assert min(red, blue) > green + 80, (i, red, green, blue)
