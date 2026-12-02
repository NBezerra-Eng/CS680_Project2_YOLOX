#include "yolox.hpp"
#include <opencv2/dnn.hpp>
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <cmath>
#include <stdexcept>

const char* className(int category) {
    static const char* names[] = {
        "person","bicycle","car","motorcycle","airplane","bus","train","truck","boat","traffic light",
        "fire hydrant","stop sign","parking meter","bench","bird","cat","dog","horse","sheep","cow",
        "elephant","bear","zebra","giraffe","backpack","umbrella","handbag","tie","suitcase","frisbee",
        "skis","snowboard","sports ball","kite","baseball bat","baseball glove","skateboard","surfboard",
        "tennis racket","bottle","wine glass","cup","fork","knife","spoon","bowl","banana","apple",
        "sandwich","orange","broccoli","carrot","hot dog","pizza","donut","cake","chair","couch",
        "potted plant","bed","dining table","toilet","tv","laptop","mouse","remote","keyboard","cell phone",
        "microwave","oven","toaster","sink","refrigerator","book","clock","vase","scissors","teddy bear",
        "hair drier","toothbrush"
    };
    static_assert(sizeof(names) / sizeof(names[0]) == 80);
    return names[category];
}

cv::Mat prepareInput(const cv::Mat& image, double& scale) {
    scale = double(inputSize) / std::max(image.cols, image.rows);
    cv::Mat canvas(inputSize, inputSize, CV_8UC3, cv::Scalar::all(114));
    cv::Rect resized(0, 0, int(image.cols * scale), int(image.rows * scale));
    cv::resize(image, canvas(resized), resized.size(), 0, 0, cv::INTER_LINEAR);
    return cv::dnn::blobFromImage(canvas, 1.0, canvas.size(), {}, false, false, CV_32F);
}

// The official NumPy demo computes inclusive-pixel IoU in original-image coordinates.
static double overlap(const cv::Rect2d& a, const cv::Rect2d& b) {
    const double w = std::max(0., std::min(a.br().x,b.br().x) - std::max(a.x,b.x) + 1);
    const double h = std::max(0., std::min(a.br().y,b.br().y) - std::max(a.y,b.y) + 1);
    const double total = (a.width+1)*(a.height+1) + (b.width+1)*(b.height+1);
    return w*h / (total-w*h);
}

std::vector<Detection> decode(const cv::Mat& out, cv::Size source, double scale) {
    if (out.dims != 3 || out.size[0] != 1 || out.size[1] != 8400 ||
        out.size[2] != 85 || out.type() != CV_32F)
        throw std::runtime_error("Expected float output [1,8400,85] from pinned YOLOX-S");
    std::vector<Detection> candidates;
    int row = 0;
    for (int stride : {8,16,32}) {
        for (int y = 0; y < inputSize / stride; ++y) {
            for (int x = 0; x < inputSize / stride; ++x, ++row) {
                const float* p = out.ptr<float>(0,row);
                const float* best = std::max_element(p+5,p+85);
                const float score = p[4] * *best;
                if (!(score > scoreThreshold)) continue;
                const double unit = stride / scale;
                const double w = std::exp(double(p[2])) * unit, h = std::exp(double(p[3])) * unit;
                const cv::Rect2d box((x+p[0])*unit-w/2, (y+p[1])*unit-h/2, w,h);
                if (!std::isfinite(box.x+box.y+w+h)) throw std::runtime_error("Nonfinite box");
                if ((box & cv::Rect2d(0,0,source.width,source.height)).empty()) continue;
                candidates.push_back({int(best-(p+5)),score,box});
            }
        }
    }
    std::stable_sort(candidates.begin(), candidates.end(), [](const auto& a,const auto& b){
        return a.score > b.score;
    });
    std::vector<Detection> kept;
    for (const auto& d : candidates) {
        if (std::none_of(kept.begin(), kept.end(), [&](const auto& k){
            return overlap(k.box,d.box) > nmsThreshold;
        })) kept.push_back(d);
    }
    for (auto& d : kept) d.box &= cv::Rect2d(0,0,source.width,source.height);
    return kept;
}

void writePrediction(const std::string& path, const std::string& id, cv::Size size,
                     const std::vector<Detection>& detections) {
    cv::FileStorage json(path, cv::FileStorage::WRITE | cv::FileStorage::FORMAT_JSON);
    if (!json.isOpened()) throw std::runtime_error("Cannot write predictions");
    json << "frame_id" << id << "width" << size.width << "height" << size.height << "detections" << "[";
    for (const auto& d : detections) {
        json << "{" << "coco_index" << d.category << "class" << className(d.category)
             << "score" << d.score << "xyxy" << "[" << d.box.x << d.box.y
             << d.box.br().x << d.box.br().y << "]" << "}";
    }
    json << "]";
}
