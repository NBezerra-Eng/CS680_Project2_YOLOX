#include <iostream>
#include <string_view>

#include <opencv2/imgcodecs.hpp>

int main(int argc, char* argv[]) {
    if (argc == 1) {
        std::cout << "Hello, World!" << std::endl;
        return 0;
    }
    if (argc != 3 || std::string_view(argv[1]) != "--read-image") {
        std::cerr << "Usage: " << argv[0] << " --read-image FILE\n";
        return 2;
    }
    try {
        const cv::Mat image = cv::imread(argv[2], cv::IMREAD_UNCHANGED);
        if (!image.empty()) {
            std::cout << argv[2] << ": " << image.cols << " x " << image.rows << '\n';
            return 0;
        }
    } catch (const cv::Exception& error) {
        std::cerr << error.what() << '\n';
    }
    std::cerr << "Cannot decode image: " << argv[2] << '\n';
    return 1;
}
