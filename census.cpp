#include "image_archive.hpp"

void census(const fs::path& inputs, const fs::path& output) {
    ImageArchive frames(inputs / "frames.zip", R"(frames/(\d{6})_img\.jpg)");
    ImageArchive labels(inputs / "labels.zip", R"(labels/(\d{6})_gt_id\.png)");
    if (!fs::create_directory(output)) throw std::runtime_error("Output directory already exists");
    std::ofstream rows, issues;
    for (auto* stream : {&rows, &issues}) stream->exceptions(std::ios::badbit | std::ios::failbit);
    rows.open(output / "frame_census.csv");
    issues.open(output / "issues.csv");
    rows << "frame_id,width,height,vehicle_pixels,pedestrian_pixels\n";
    issues << "frame_id,issue\n";
    for (int id = 0; id < expected; ++id) {
        auto issue = [&](const std::string& reason) { issues << id << ',' << reason << '\n'; };
        if (frames.count(id) != 1 || labels.count(id) != 1) {
            if (frames.count(id) != 1) issue(frames.count(id) ? "duplicate_image" : "missing_image");
            if (labels.count(id) != 1) issue(labels.count(id) ? "duplicate_label" : "missing_label");
            continue;
        }
        cv::Mat image, mask;
        try {
            image = frames.read(id);
            mask = labels.read(id);
        } catch (const cv::Exception&) {
            issue("decode_error");
            continue;
        }
        if (image.empty() || mask.empty()) {
            if (image.empty()) issue("unreadable_image");
            if (mask.empty()) issue("unreadable_label");
            continue;
        }
        if (image.size() != mask.size()) { issue("size_mismatch"); continue; }
        if (mask.type() != CV_8UC3) { issue("unexpected_label_encoding"); continue; }

        std::array<int, 13> pixels{};
        bool valid = true;
        for (int y = 0; y < mask.rows && valid; ++y) {
            const auto* row = mask.ptr<cv::Vec3b>(y);
            for (int x = 0; x < mask.cols; ++x) {
                const auto& v = row[x];
                if (v[0] != v[1] || v[0] != v[2] || v[0] >= pixels.size()) {
                    valid = false;
                    break;
                }
                ++pixels[v[0]];
            }
        }
        if (!valid) { issue("unexpected_class_value"); continue; }
        rows << std::setfill('0') << std::setw(6) << id << ',' << image.cols << ',' << image.rows
             << ',' << pixels[1] << ',' << pixels[2] << '\n';
        if ((id + 1) % 500 == 0) std::cout << "Processed through ID " << id << std::endl;
    }
    rows.close();
    issues.close();
}

int main(int argc, char** argv) {
    if (argc != 3) { std::cerr << "Usage: driveseg_census INPUT_ZIP_DIRECTORY NEW_OUTPUT_DIRECTORY\n"; return 1; }
    try {
        census(argv[1], argv[2]);
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
    return 0;
}
