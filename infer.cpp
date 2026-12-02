#include "image_archive.hpp"
#include "yolox.hpp"
#include <opencv2/dnn.hpp>
#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>
#include <chrono>
#include <map>
#include <sstream>

namespace {
using Clock = std::chrono::steady_clock;
constexpr char window[] = "YOLOX-S DriveSeg Live";

bool show(cv::Mat frame, const std::vector<Detection>& objects, const std::string& id) {
    for (const auto& d : objects) {
        if (d.category != 0 && d.category != 2 && d.category != 5 && d.category != 7) continue;
        cv::Scalar color = d.category == 0 ? cv::Scalar(30,240,30) : cv::Scalar(255,160,0);
        cv::rectangle(frame,d.box,color,2);
        cv::putText(frame,cv::format("%s %.2f",className(d.category),d.score),
                    {int(d.box.x),std::max(20,int(d.box.y)-4)},cv::FONT_HERSHEY_SIMPLEX,.7,color,2);
    }
    cv::putText(frame,"Frame " + id,{14,40},cv::FONT_HERSHEY_SIMPLEX,1,{255,255,255},2);
    cv::imshow(window,frame);
    return cv::waitKey(1) != 27 && cv::getWindowProperty(window,cv::WND_PROP_VISIBLE) >= 1;
}

int run(int argc, char** argv) {
    if (argc == 2 && std::string(argv[1]) == "--version") {
        std::cout << "OpenCV " << cv::getVersionString() << ", libzip " << zip_libzip_version() << '\n';
        return 0;
    }
    std::map<std::string,std::string> args;
    bool display = false;
    for (int i=1; i<argc; ++i) {
        std::string key = argv[i];
        if (key == "--display") { display = true; continue; }
        if ((key != "--frames-zip" && key != "--model" && key != "--output" && key != "--ids")
            || ++i == argc || !args.emplace(key,argv[i]).second)
            throw std::runtime_error("Usage: driveseg_infer --model FILE --frames-zip FILE --output NEW_DIR [--display] [--ids FILE]");
    }
    ImageArchive frames(args.at("--frames-zip"),R"(frames/(\d{6})_img\.jpg)");
    cv::setNumThreads(1);
    auto net = cv::dnn::readNetFromONNX(args.at("--model"));
    net.setPreferableBackend(cv::dnn::DNN_BACKEND_OPENCV);
    net.setPreferableTarget(cv::dnn::DNN_TARGET_CPU);
    std::vector<int> ids;
    if (args.count("--ids")) {
        std::ifstream input(args.at("--ids"));
        if (!input) throw std::runtime_error("Cannot open frame ID list");
        int id;
        while (input >> id) {
            if (id < 0 || id >= expected || (!ids.empty() && id <= ids.back()))
                throw std::runtime_error("Invalid frame ID order");
            ids.push_back(id);
        }
        if (!input.eof()) throw std::runtime_error("Malformed ID list");
    } else {
        for (int i=0; i<expected; ++i) ids.push_back(i);
    }
    fs::path output = args.at("--output");
    if (!fs::create_directory(output)) throw std::runtime_error("Output directory exists");
    std::ofstream journal;
    journal.exceptions(std::ios::badbit | std::ios::failbit);
    journal.open(output/"frames.jsonl");
    journal << std::setprecision(17);
    if (display) cv::namedWindow(window,cv::WINDOW_NORMAL);
    for (int id : ids) {
        std::string number = cv::format("%06d",id);
        std::string error;
        cv::Mat frame;
        std::vector<Detection> objects;
        double ms = 0;
        if (frames.count(id) != 1) error = frames.count(id) ? "duplicate_image" : "missing_image";
        else {
            try {
                frame = frames.read(id,cv::IMREAD_COLOR | cv::IMREAD_IGNORE_ORIENTATION);
                if (frame.empty()) error = "unreadable_image";
                else {
                    auto start = Clock::now();
                    double scale;
                    net.setInput(prepareInput(frame,scale));
                    objects = decode(net.forward(),frame.size(),scale);
                    ms = std::chrono::duration<double,std::milli>(Clock::now()-start).count();
                }
            } catch (const std::exception& e) {
                std::cerr << number << ": " << e.what() << '\n';
                error = "decode_or_inference_failed";
            }
        }
        journal << "{\"id\":\"" << number << "\"";
        if (!error.empty()) journal << ",\"error\":\"" << error << "\"";
        else {
            journal << ",\"width\":" << frame.cols << ",\"height\":" << frame.rows
                    << ",\"ms\":" << ms << ",\"objects\":[";
            for (size_t j=0; j<objects.size(); ++j) {
                const auto& d = objects[j];
                if (j) journal << ',';
                journal << '[' << d.category << ",\"" << className(d.category) << "\"," << d.score
                        << ',' << d.box.x << ',' << d.box.y << ',' << d.box.br().x << ',' << d.box.br().y << ']';
            }
            journal << ']';
        }
        journal << '}' << std::endl;
        if (display && error.empty() && !show(frame,objects,number)) return 2;
        if ((id+1)%100 == 0) std::cout << "Processed through " << number << std::endl;
    }
    return 0;
}
}

int main(int argc, char** argv) {
    try { return run(argc,argv); }
    catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
