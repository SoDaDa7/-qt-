#include "ImageProcessor.h"

#include <opencv2/imgproc.hpp>

ImageProcessor::ImageProcessor() = default;

cv::Mat ImageProcessor::process(const cv::Mat &input) const
{
    // 第一阶段仅保留空实现，直接返回输入数据的拷贝。
    return input.clone();
}

cv::Mat ImageProcessor::cannyEdge(const cv::Mat &gray, double threshold1, double threshold2) const
{
    // 输入为空时返回空图，避免 OpenCV 在运行时抛出异常。
    if (gray.empty()) {
        return {};
    }

    cv::Mat edge;
    cv::Canny(gray, edge, threshold1, threshold2);
    return edge;
}

std::vector<std::vector<cv::Point>> ImageProcessor::findContours(const cv::Mat &edge) const
{
    // 边缘图为空时返回空轮廓集合。
    if (edge.empty()) {
        return {};
    }

    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(edge.clone(), contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
    return contours;
}

cv::Mat ImageProcessor::drawContours(
    const cv::Mat &image,
    const std::vector<std::vector<cv::Point>> &contours) const
{
    // 输入图为空时直接返回空图。
    if (image.empty()) {
        return {};
    }

    // 为了兼容灰度图显示，这里统一转成 BGR 后再绘制彩色轮廓。
    cv::Mat output;
    if (image.channels() == 1) {
        cv::cvtColor(image, output, cv::COLOR_GRAY2BGR);
    } else {
        output = image.clone();
    }

    cv::drawContours(output, contours, -1, cv::Scalar(0, 255, 0), 2);
    return output;
}
