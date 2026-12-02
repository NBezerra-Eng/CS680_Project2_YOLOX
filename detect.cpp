#include "yolox.hpp"
#include <opencv2/dnn.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <filesystem>
#include <iostream>

int main(int argc, char** argv) {
    if (argc != 5) { std::cerr << "Usage: driveseg_detect MODEL JPEG FRAME_ID NEW_OUTPUT_DIR\n"; return 2; }
    try {
        cv::setNumThreads(1);
        cv::Mat frame = cv::imread(argv[2], cv::IMREAD_COLOR | cv::IMREAD_IGNORE_ORIENTATION);
        if (frame.empty()) throw std::runtime_error("Cannot read original JPEG");
        auto net = cv::dnn::readNetFromONNX(argv[1]);
        net.setPreferableBackend(cv::dnn::DNN_BACKEND_OPENCV);
        net.setPreferableTarget(cv::dnn::DNN_TARGET_CPU);
        double scale;
        net.setInput(prepareInput(frame,scale));
        auto detections = decode(net.forward(), frame.size(), scale);
        const std::filesystem::path dir(argv[4]);
        if (!std::filesystem::create_directory(dir)) throw std::runtime_error("Output already exists");
        writePrediction((dir/"prediction.json").string(), argv[3], frame.size(), detections);
        for (const auto& d : detections) {
            cv::Scalar color = d.category == 0 ? cv::Scalar(255,0,255) : cv::Scalar(0,220,0);
            cv::rectangle(frame, d.box, color, 2);
            cv::putText(frame, cv::format("%s %.2f",className(d.category), d.score),
                        {int(d.box.x), std::max(16,int(d.box.y)-3)},cv::FONT_HERSHEY_SIMPLEX,.55,color,2);
        }
        if (!cv::imwrite((dir/"overlay.jpg").string(),frame)) throw std::runtime_error("Overlay write failed");
        std::cout << cv::getVersionString() << '\n';
    } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
