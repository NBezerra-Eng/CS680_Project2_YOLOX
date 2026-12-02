"""Exercise explicit and automatic census selection without the shared SSD."""
import shutil
import sys
import tempfile
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import study_inputs as infer

check = TestCase()
with tempfile.TemporaryDirectory() as tmp:
    results = Path(tmp) / "results"
    chosen = results / "census-A"
    chosen.mkdir(parents=True)
    review = chosen / "review_frames.csv"
    review.write_text("frame_id\n000001\n")
    header = "frame_id,vehicle_pixels,pedestrian_pixels\n"
    body = "000001,5,3\n000002,0,1\n000000,0,0\n"
    (chosen / "frame_census.csv").write_text(header + body)
    invalid = results / "census-incomplete"
    invalid.mkdir()

    with patch.multiple(infer, TOTAL=3, SAMPLE_SHA=infer.sha(review)):
        assert infer.select_census(results, None).directory == chosen
        other = shutil.copytree(chosen, results / "another census")
        with check.assertRaisesRegex(ValueError, "--census-dir PATH") as caught:
            infer.select_census(results, None)
        assert str(chosen) in str(caught.exception) and str(other) in str(caught.exception)
        assert infer.select_census(results, other).directory == other
        with check.assertRaisesRegex(ValueError, "census-incomplete"):
            infer.select_census(results, invalid)
        other.rename(Path(tmp) / "outside")
        for rows, reason in [
            (body.splitlines()[0] + "\n", "missing"),
            (body + "000001,5,3\n", "duplicate"),
            (body.replace("000001", "1"), "unexpected"),
            (body.replace("000002", "000003"), "unexpected"),
            (body.replace(",5,", ",-1,"), "vehicle_pixels"),
            (body.replace(",3\n", ",x\n"), "pedestrian_pixels"),
        ]:
            (chosen / "frame_census.csv").write_text(header + rows)
            with check.assertRaisesRegex(ValueError, reason):
                infer.select_census(results, chosen)
        (chosen / "frame_census.csv").write_text(header + body)
        review.write_text("frame_id\n000002\n")
        with check.assertRaisesRegex(ValueError, "frozen SHA-256"):
            infer.select_census(results, chosen)
        with check.assertRaisesRegex(ValueError, "--census-dir PATH") as caught:
            infer.select_census(results, None)
        assert str(chosen) in str(caught.exception)
