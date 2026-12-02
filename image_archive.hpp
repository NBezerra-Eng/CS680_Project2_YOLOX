#pragma once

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

    std::string memberName(int id) const {
        return zip_get_name(zip.get(), entries.at(id).at(0), 0);
    }

    cv::Mat read(int id, int flags = cv::IMREAD_UNCHANGED) const {
        const auto index = entries[id].front();
        zip_stat_t stat{};
        if (zip_stat_index(zip.get(), index, 0, &stat) || stat.size == 0 || stat.size > 64 * 1024 * 1024)
            return {};
        std::unique_ptr<zip_file_t, decltype(&zip_fclose)> member(
            zip_fopen_index(zip.get(), index, 0), zip_fclose);
        std::vector<uchar> bytes(stat.size);
        if (!member || zip_fread(member.get(), bytes.data(), bytes.size()) != static_cast<zip_int64_t>(bytes.size()))
            return {};
        return cv::imdecode(bytes, flags);
    }
};
