# CS680 Project 2 · YOLOX on MIT DriveSeg Manual

This standalone C++17 scaffold reads an image with OpenCV 4 on the CPU and reports its width and height. The planned study compares vehicle and pedestrian recall for pretrained YOLOX-S on one continuous drive. The census, inference, and object scoring are later milestones.

## Start on either Mac

Install the Xcode Command Line Tools and Homebrew, and authenticate Git for access to the private repository. On the MacBook, connect to the iMac in Finder and mount the **top of SkynetSSD**, containing both `Repos/` and `Datasets/`. Use a local checkout. Everything needed to bootstrap is in Git.

```sh
git clone https://github.com/NBezerra-Eng/CS680_Project2_YOLOX.git
cd CS680_Project2_YOLOX
./scripts/setup.sh
brew bundle --no-upgrade --file=Brewfile
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH="$(brew --prefix opencv@4)"
cmake --build build
ctest --test-dir build --output-on-failure
./build/CS680_Project2_YOLOX --read-image tests/fixtures/tiny.ppm
```

On the existing iMac checkout, start at the setup command. If Finder uses another mount name, substitute `./scripts/setup.sh "/Volumes/Actual Share Name"` once. Setup remembers the mount in the ignored `.cs680-ssd-root` file. Run setup again after reconnecting to check access.

The script keeps the real iMac folders and links the same three folders into a separate checkout. A conflict message names the existing entry to inspect and move aside yourself if appropriate. A read-only warning means that saving to that output folder requires write access. With the share offline, build and fixture commands still work using locally installed dependencies.

## Open in CLion

Open the local checkout folder containing `CMakeLists.txt`. In **Settings → Build, Execution, Deployment → CMake**, select a local toolchain and Release profile. If OpenCV discovery fails, run `brew --prefix opencv@4` in Terminal and add `-DCMAKE_PREFIX_PATH=<printed path>` to that profile’s CMake options. Reload CMake, build the `CS680_Project2_YOLOX` target, and run it with program arguments `--read-image tests/fixtures/tiny.ppm` and the checkout root as working directory. Expect `3 x 2`. With no arguments the original greeting is preserved.

## Shared files and reader

Use `docs/` for all course documents, `results/` for study evidence, and `submission/` for final deliverables. These resolve to the project folders under `Repos/CS680_Project2_YOLOX/` on the SSD. Original inputs live under `Datasets/MIT_DriveSeg_Manual/` and model weights belong under `Models/YOLOX/`, both relative to the saved SSD root. Git tracks the build, source, tests, dependencies and setup. Each Mac builds locally.

`main.cpp` uses OpenCV to decode one image file. To reproduce the original-frame smoke test with the archived Manual release, run the following from the checkout in the default macOS shell. This streams one JPEG into a temporary directory. The original release remains intact.

```sh
ssd_root=$(cat .cs680-ssd-root)
frame_dir=$(mktemp -d)
unzip -p "$ssd_root/Datasets/MIT_DriveSeg_Manual/DriveSeg (Manual).zip" 'DriveSeg (Manual)/frames.zip' | tar -xOf - --fast-read frames/001584_img.jpg > "$frame_dir/001584_img.jpg"
./build/CS680_Project2_YOLOX --read-image "$frame_dir/001584_img.jpg"
```
