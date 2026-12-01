#include <opencv2/imgcodecs.hpp>
#include <zip.h>

#include <algorithm>
#include <array>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <regex>
#include <stdexcept>
#include <vector>

namespace fs = std::filesystem;
constexpr int expected = 5000;

class ImageArchive {
    std::unique_ptr<zip_t, decltype(&zip_discard)> zip{nullptr, zip_discard};
    std::array<std::vector<zip_uint64_t>, expected> entries;
public:
    ImageArchive(const fs::path& file, const std::string& pattern) {
        zip.reset(zip_open(file.c_str(), ZIP_RDONLY, nullptr));
        if (!zip) throw std::runtime_error("Cannot open " + file.string());
        const std::regex format(pattern);
        for (zip_int64_t i = 0; i < zip_get_num_entries(zip.get(), 0); ++i) {
            const char* raw = zip_get_name(zip.get(), i, 0);
            if (!raw) throw std::runtime_error("Unreadable ZIP member name");
            const std::string name(raw);
            if (name.empty() || name.back() == '/' || name.rfind("__MACOSX/", 0) == 0) continue;
            if (fs::path(name).filename() == ".DS_Store") continue;
            std::smatch match;
            if (!std::regex_match(name, match, format) || std::stoi(match[1]) >= expected)
                throw std::runtime_error("Unexpected archive entry: " + name);
            entries[std::stoi(match[1])].push_back(i);
        }
    }

    size_t count(int id) const { return entries[id].size(); }

    cv::Mat read(int id) const {
        const auto index = entries[id].front();
        zip_stat_t stat{};
        if (zip_stat_index(zip.get(), index, 0, &stat) || stat.size == 0 || stat.size > 64 * 1024 * 1024)
            return {};
        std::unique_ptr<zip_file_t, decltype(&zip_fclose)> member(
            zip_fopen_index(zip.get(), index, 0), zip_fclose);
        std::vector<uchar> bytes(stat.size);
        if (!member || zip_fread(member.get(), bytes.data(), bytes.size()) != static_cast<zip_int64_t>(bytes.size()))
            return {};
        return cv::imdecode(bytes, cv::IMREAD_UNCHANGED);
    }
};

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
