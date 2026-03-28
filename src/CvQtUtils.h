#pragma once

#include <QImage>
#include <opencv2/core.hpp>

class CvQtUtils
{
public:
    // 将 OpenCV 图像转换为 Qt 图像，支持灰度图和 BGR 彩色图。
    static QImage matToQImage(const cv::Mat &mat);

    // 将 Qt 图像转换为 OpenCV 图像，返回深拷贝结果。
    static cv::Mat qImageToMat(const QImage &image);
};
