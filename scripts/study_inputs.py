"""Census selection and frozen study input identities."""
import csv
import hashlib
import io
from pathlib import Path
from typing import NamedTuple

TOTAL = 5000
MODEL_SHA = "c5c2d13e59ae883e6af3b45daea64af4833a4951c92d116ec270d9ddbe998063"
SAMPLE_SHA = "1ab449870e70afc62069fb6da72a9b96564bb72944929c6cfbbfbe668b197c5d"


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as src:
        for chunk in iter(lambda: src.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class Census(NamedTuple):
    directory: Path
    labels: list
    census_sha256: str
    sample_sha256: str


def read_census(directory):
    try:
        raw = (directory / "frame_census.csv").read_bytes()
        reader = csv.DictReader(io.StringIO(raw.decode("utf-8")), strict=True)
        required = {"frame_id", "vehicle_pixels", "pedestrian_pixels"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError("frame_census.csv lacks required ID or pixel columns")
        remaining = {f"{i:06d}" for i in range(TOTAL)}
        labels = list(reader)
        for row in labels:
            key = row["frame_id"]
            if key not in remaining:
                raise ValueError(f"unexpected or duplicate frame ID {key!r}")
            remaining.remove(key)
            for column in ("vehicle_pixels", "pedestrian_pixels"):
                count = row[column]
                if not count or not count.isascii() or not count.isdecimal():
                    raise ValueError(f"invalid {column} for frame {key}")
                row[column] = int(count)
        if remaining:
            raise ValueError(f"missing {len(remaining)} census rows, including {min(remaining)}")
        sample_hash = sha(directory / "review_frames.csv")
        if sample_hash != SAMPLE_SHA:
            raise ValueError("review_frames.csv differs from the frozen SHA-256")
        return Census(directory, labels, hashlib.sha256(raw).hexdigest(), sample_hash)
    except (ValueError, OSError, csv.Error) as error:
        raise ValueError(f"{directory}: {error}") from error


def select_census(results, explicit):
    if explicit is not None:
        return read_census(explicit)

    valid = []
    invalid = []
    for directory in sorted(results.iterdir()):
        if not directory.is_dir():
            continue
        if not (directory.name.startswith("census-") or (directory / "frame_census.csv").exists()):
            continue
        try:
            valid.append(read_census(directory))
        except ValueError as error:
            invalid.append(str(error))
    if len(valid) == 1:
        return valid[0]
    candidates = [str(item.directory) for item in valid] or invalid
    detail = "\n".join(candidates) or "No census directories found."
    raise ValueError(f"Found {len(valid)} valid censuses under {results}. "
                     f"Specify a complete census with --census-dir PATH.\n{detail}")
