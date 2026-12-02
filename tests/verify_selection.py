"""Drive the single-frame CLI through census checks before model loading."""
import sys
import tempfile
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import study_inputs
import verify_yolox

with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp) / "Repos/CS680_Project2_YOLOX"
    census = root / "results" / "census-fixture"
    census.mkdir(parents=True)
    (root / ".cs680-ssd-root").write_text(tmp)
    (census / "frame_census.csv").write_text("frame_id,vehicle_pixels,pedestrian_pixels\n" +
        "".join(f"{i:06d},1,0\n" for i in range(1585)))
    review = census / "review_frames.csv"
    review.write_text("frame_id\n001584\n")
    frozen = study_inputs.sha(review)
    for explicit in (False, True):
        flags = []
        if explicit:
            flags = ["--census-dir", str(census.rename(Path(tmp)/"explicit"))]
        with patch.multiple(study_inputs, TOTAL=1585, SAMPLE_SHA=frozen), patch.multiple(
            verify_yolox, ROOT=root, SAMPLE_SHA=frozen
        ), patch.object(sys, "argv", ["verify_yolox.py", "--frame", "001584", *flags]):
            with TestCase().assertRaisesRegex(ValueError, "reserved for review"):
                verify_yolox.main()
