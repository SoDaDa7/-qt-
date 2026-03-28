#pragma once

#include "AnalysisTypes.h"

#include <opencv2/core.hpp>
#include <vector>

class ImageProcessor
{
public:
    // 创建图像处理器对象，后续阶段可在此扩展状态初始化。
    ImageProcessor();

    // 基于当前参数与 ROI 执行完整分析并返回统一结果。
    ProcessResult analyze(const cv::Mat &input,
                          const AnalysisParameters &parameters,
                          const QString &sourcePath,
                          const QPoint &activePoint,
                          bool hasActivePoint,
                          int preferredContourId) const;

    // 对灰度图执行 Canny 边缘检测。
    cv::Mat cannyEdge(const cv::Mat &gray, double threshold1, double threshold2) const;

    // 从边缘图中提取轮廓。
    std::vector<std::vector<cv::Point>> findContours(const cv::Mat &edge) const;

    // 将轮廓绘制到输入图像副本上并返回。
    cv::Mat drawContours(const cv::Mat &image,
                         const std::vector<std::vector<cv::Point>> &contours) const;
};
