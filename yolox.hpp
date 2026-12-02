#pragma once
#include <opencv2/core.hpp>
#include <vector>

struct Detection {
    int category;
    float score;
    cv::Rect2d box;
};

constexpr int inputSize = 640;
constexpr float scoreThreshold = 0.25f;
constexpr double nmsThreshold = 0.45;

cv::Mat prepareInput(const cv::Mat& image, double& scale);
std::vector<Detection> decode(const cv::Mat& output, cv::Size source, double scale);
void writePrediction(const std::string& path, const std::string& id, cv::Size size,
                     const std::vector<Detection>& detections);
const char* className(int category);
