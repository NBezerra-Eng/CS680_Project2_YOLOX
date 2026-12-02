# YOLOX-S on MIT DriveSeg Manual

## Overview and visual examples

On this 5,000-frame MIT DriveSeg Manual sequence, when MIT labels a vehicle or pedestrian as present, how often does pretrained YOLOX-S report that class somewhere in the frame?

The detector receives the original forward-facing camera images. A separate evaluation reads MIT’s human-labeled pixel maps. One or more labeled pixels makes the class present in the reference for that frame. The study applies COCO-pretrained YOLOX-S without fine-tuning on DriveSeg.

![Frame-level positive detection rates for vehicles and pedestrians](assets/frame-presence.svg)

The figure uses aggregate measurements from the saved run. MIT describes noncommercial research and academic use. Permission to redistribute annotated camera images in a public repository and source ZIP could not be established. Dataset holders can inspect the local frame previews using the export command below. [MIT release announcement](https://news.mit.edu/2020/mit-toyota-release-visual-open-data-accelerate-autonomous-driving-research-0618)

- **001584, at 00:52.800.** YOLOX-S labels the MIT EMS ambulance `bus 0.75`, which counts as vehicle. Three person boxes also appear.
- **004999.** The final frame has seven car boxes, one truck box and five bicycle boxes. Bicycle predictions appear in the overlay and fall outside the two study classes.

## Results and interpretation

The verified run's `frame_presence.csv` measures positive detection rate as hits divided by labeled-positive frames. False-alarm rate uses labeled-negative frames as its denominator.

| Study class | Hits / labeled positive | Positive detection rate | Missed positive frames | False alarms / labeled negative | False-alarm rate |
|---|---:|---:|---:|---:|---:|
| Vehicle | 4,951 / 5,000 | 99.02% | 49 | 0 / 0 | N/A |
| Pedestrian | 4,365 / 4,923 | 88.67% | 558 | 1 / 77 | 1.30% |

The detector reported vehicles in a 10.35-percentage-point larger share of their labeled-positive frames. An always-present baseline hits every positive frame for both classes and raises a pedestrian false alarm on all 77 negative frames. Every frame contained labeled vehicle pixels, so neither method has a measurable vehicle false-alarm rate here.

These frames come from one continuous daylight drive. A single reported box can satisfy the frame-level presence criterion even when several objects are visible. Individual-object recall requires independently reviewed reference boxes and location matching. A frozen sample of 100 frames, one from each consecutive group of 50, is reserved for that work.

## Implementation and repository layout

| Source | Role |
|---|---|
| `main.cpp` | Standalone OpenCV image-reader check. |
| `image_archive.hpp`, `census.cpp` | Index ZIP members by numeric frame ID, pair frames with masks, validate pairs and count vehicle and pedestrian pixels. |
| `detect.cpp`, `infer.cpp`, `yolox.cpp/.hpp` | Single-frame and full-drive CPU inference with OpenCV DNN. Resize and pad to 640 × 640, decode the anchor-free head at strides 8, 16 and 32, threshold objectness × class score above 0.25, apply class-agnostic NMS at IoU 0.45 and map boxes back to source pixels. |
| `scripts/` | Configure shared storage, stage archives, freeze the census sample, verify fingerprints, resume journaled inference and write CSV results. Car, bus and truck map to vehicle. Person maps to pedestrian. |
| `export.cpp`, `scripts/export_drive.py` | Join saved predictions to original frames, draw original class names and scores, encode the 30 fps MP4 and verify source order and decoded length. |
| `tests/` | Offline fixtures cover image reading and errors, shared setup, census pairs and selection, detector geometry, resume identity, single-frame selection and decoded video overlays including an empty frame. |

## Build, test, and reproduce

**Offline build and tests.** Tested on an Apple silicon iMac running macOS 26.5.2. Install a C++17 compiler (Apple Command Line Tools), Python 3, CMake, OpenCV 4, libzip and FFmpeg with libx264 and ffprobe. On the tested Homebrew setup, run `brew bundle` once to install the Brewfile dependencies. With dependencies installed, these commands work from the extracted source directory without a dataset, model or shared storage connection.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON \
  -DCMAKE_PREFIX_PATH="$(brew --prefix opencv@4);$(brew --prefix libzip)"
cmake --build build
ctest --test-dir build --output-on-failure
```

**Full study.** Obtain the original Manual release ZIP from IEEE DataPort and the pinned YOLOX-S ONNX release. The model SHA-256 is `c5c2d13e59ae883e6af3b45daea64af4833a4951c92d116ec270d9ddbe998063`. [Manual dataset](https://doi.org/10.21227/mmke-dv03) · [YOLOX-S ONNX checkpoint](https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_s.onnx)

Under a storage root of your choice, place the release at `Datasets/MIT_DriveSeg_Manual/DriveSeg (Manual).zip` and the model at `Models/YOLOX/yolox_s.onnx`. Create the shared folders and record the root once. Replace the example path with your mounted storage location.

```sh
study_root="/path/to/storage"
mkdir -p "$study_root/Repos/CS680_Project2_YOLOX"/{docs,results,submission}
bash scripts/setup.sh "$study_root"
python3 scripts/census.py
python3 scripts/verify_yolox.py --frame 001584
python3 scripts/infer.py
```

Setup records the root in the local `.cs680-ssd-root` and connects the shared folders. Allow about 3.2 GB of staging space under results for the census and 3 GB of local temporary space for inference or video export, plus space for saved outputs. The runners automatically select the sole complete census with the frozen review checksum. With multiple censuses, pass `--census-dir "results/<chosen-census>"` to the one-frame, inference and export commands. Resume with `python3 scripts/infer.py --resume "results/<partial-run>"`; the recorded input, executable and settings fingerprints must match.

For the verified run below, export to a fresh directory. For a new experiment, substitute the inference directory printed by your run. The exporter writes local previews `001584-decoded.png` and `004999-decoded.png` alongside the MP4, source-order log and verification JSON.

```sh
python3 scripts/export_drive.py --run results/infer-20261201T223416Z-9hi1dvu1 \
  --output results/annotated-drive-reproduction
```

## References

- Ding, L., Terwilliger, J., Sherony, R., Reimer, B., and Fridman, L. (2020). *MIT DriveSeg (Manual) Dataset*. IEEE DataPort. MIT AgeLab developed DriveSeg in collaboration with Toyota Collaborative Safety Research Center. [Dataset DOI](https://doi.org/10.21227/mmke-dv03) · [MIT AgeLab documentation](https://agelab.mit.edu/driveseg)
- Ge, Z., Liu, S., Wang, F., Li, Z., and Sun, J. (2021). *YOLOX: Exceeding YOLO Series in 2021*. arXiv:2107.08430. [Paper DOI](https://doi.org/10.48550/arXiv.2107.08430)
