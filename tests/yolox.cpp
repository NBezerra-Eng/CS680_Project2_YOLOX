#include "yolox.hpp"
#include <cmath>
#include <iostream>

int main() {
    cv::Mat image(1080,1920,CV_8UC3,cv::Scalar(5,10,15));
    double scale;
    auto input = prepareInput(image,scale);
    for (int ch=0; ch<3; ++ch) {
        const float* plane=input.ptr<float>(0,ch);
        if (plane[359*640+639] != 5*(ch+1) || plane[360*640] != 114) return 1;
    }
    int shape[]{1,8400,85};
    cv::Mat raw(3,shape,CV_32F,cv::Scalar(0));
    auto set = [&](int row,int category,float score,float cx,float cy){
        float* p=raw.ptr<float>(0,row);
        p[0]=cx/8-row%80; p[1]=cy/8-row/80;
        p[2]=p[3]=std::log(100.f/8);
        p[4]=0.5f; p[5+category]=score;
    };
    set(0,2,0.5f,150,100); // Exactly 0.25
    set(1,0,1,150,500);    // Wholly in padding
    auto empty=decode(raw,image.size(),scale);
    if (!empty.empty()) return 2;
    writePrediction("empty-fixture.json","fixture",image.size(),empty);
    cv::FileStorage json("empty-fixture.json",cv::FileStorage::READ);
    if (!json["detections"].isSeq() || json["detections"].size()!=0) return 3;
    set(3,2,1,150,100);
    set(4,7,0.9f,150,100); // Cross-class duplicate
    auto kept=decode(raw,image.size(),scale);
    if (kept.size()!=1 || kept[0].category!=2) return 4;
    auto box=kept[0].box;
    if (cv::norm(box.tl()-cv::Point2d(300,150))>0.001 ||
        cv::norm(box.br()-cv::Point2d(600,450))>0.001) return 5;
}
