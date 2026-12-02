#include "image_archive.hpp"
#include <opencv2/imgproc.hpp>
#include <cstdio>

struct Box {
    std::string group, label;
    double score, left, top, right, bottom;
};

void label(cv::Mat& frame, const std::string& text, cv::Point anchor, cv::Scalar color,
           std::vector<cv::Rect>& occupied) {
    int baseline;
    auto size = cv::getTextSize(text, cv::FONT_HERSHEY_SIMPLEX, .65, 2, &baseline);
    int w = size.width + 8, h = size.height + baseline + 6;
    cv::Rect area(std::clamp(anchor.x, 0, frame.cols-w),
                  std::clamp(anchor.y-h, 0, frame.rows-h), w, h);
    auto free = [&]() {
        return std::none_of(occupied.begin(), occupied.end(),
                            [&](cv::Rect r){ return (r & area).area() > 0; });
    };
    int start = area.y;
    for (int step = 1; !free() && step < 12; ++step)
        area.y = std::clamp(start + (step%2 ? -1 : 1)*((step+1)/2)*h, 0, frame.rows-h);
    occupied.push_back(area);
    cv::rectangle(frame, area, {12,12,12}, cv::FILLED);
    cv::putText(frame, text, area.tl()+cv::Point(4,size.height+2),
                cv::FONT_HERSHEY_SIMPLEX,.65,color,2,cv::LINE_AA);
}

int main(int argc, char** argv) try {
    if (argc != 4 && argc != 5)
        throw std::runtime_error("Expected frames.zip, validated box table, output directory and optional frame count");
    const int frameCount = argc == 5 ? std::stoi(argv[4]) : expected;
    if (frameCount < 1 || frameCount > expected) throw std::runtime_error("Invalid frame count");
    ImageArchive archive(argv[1], R"(frames/(\d{6})_img\.jpg)");
    std::array<std::vector<Box>,expected> boxes;
    std::ifstream input(argv[2]);
    Box b;
    int id;
    while (input >> id >> b.group >> std::quoted(b.label) >> b.score >> b.left >> b.top >> b.right >> b.bottom)
        boxes.at(id).push_back(b);
    if (!input.eof()) throw std::runtime_error("Invalid box table");
    fs::path output(argv[3]);
    std::ofstream log(output/"source-order.csv");
    log.exceptions(std::ios::badbit | std::ios::failbit);
    log << "output_index,member,boxes\n";
    for (int i=0; i<frameCount; ++i) {
        if (archive.count(i)!=1) throw std::runtime_error("Missing or duplicate image "+std::to_string(i));
        auto frame = archive.read(i,cv::IMREAD_COLOR | cv::IMREAD_IGNORE_ORIENTATION);
        if (frame.size()!=cv::Size(1920,1080)) throw std::runtime_error("Unexpected frame dimensions");
        auto number = cv::format("%06d",i);
        bool sample = i==0 || i==1584 || i==frameCount-1;
        if (sample && !cv::imwrite((output/(number+"-source.png")).string(),frame))
            throw std::runtime_error("Source sample write failed");
        auto color = [](const Box& box) {
            if (box.group=="vehicle") return cv::Scalar(0,220,0);
            if (box.group=="pedestrian") return cv::Scalar(255,0,255);
            return cv::Scalar(0,210,255);
        };
        for (const auto& box : boxes[i])
            cv::rectangle(frame,{cvFloor(box.left),cvFloor(box.top)},
                          {cvCeil(box.right)-1,cvCeil(box.bottom)-1},color(box),2);
        std::vector<cv::Rect> occupied;
        label(frame,"Frame "+number,{14,42},{255,255,255},occupied);
        for (const auto& box : boxes[i])
            label(frame,cv::format("%s %.2f",box.label.c_str(),box.score),
                  {cvFloor(box.left),cvFloor(box.top)-2},color(box),occupied);
        if (std::fwrite(frame.data,frame.elemSize(),frame.total(),stdout)!=frame.total())
            throw std::runtime_error("Encoder pipe failed");
        log << i << ',' << archive.memberName(i) << ',' << boxes[i].size() << '\n';
    }
    log.close();
    return std::fflush(stdout)==0 ? 0 : 1;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
