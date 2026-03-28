#include "CvQtUtils.h"

#include <opencv2/imgproc.hpp>

QImage CvQtUtils::matToQImage(const cv::Mat &mat)
{
    // 输入为空时返回空图像。
    if (mat.empty()) {
        return {};
    }

    if (mat.type() == CV_8UC1) {
        // 灰度图直接映射为 Qt 灰度格式，并执行深拷贝。
        QImage image(mat.data,
                     mat.cols,
                     mat.rows,
                     static_cast<qsizetype>(mat.step),
                     QImage::Format_Grayscale8);
        return image.copy();
    }

    if (mat.type() == CV_8UC3) {
        // OpenCV 默认使用 BGR，需要先转换为 Qt 使用的 RGB 顺序。
        cv::Mat rgbMat;
        cv::cvtColor(mat, rgbMat, cv::COLOR_BGR2RGB);
        QImage image(rgbMat.data,
                     rgbMat.cols,
                     rgbMat.rows,
                     static_cast<qsizetype>(rgbMat.step),
                     QImage::Format_RGB888);
        return image.copy();
    }

    // 其他格式当前阶段暂不处理，返回空图像。
    return {};
}

cv::Mat CvQtUtils::qImageToMat(const QImage &image)
{
    // 输入为空时返回空矩阵。
    if (image.isNull()) {
        return {};
    }

    if (image.format() == QImage::Format_Grayscale8) {
        // 灰度图直接复制为单通道 Mat。
        QImage grayImage = image.copy();
        return cv::Mat(grayImage.height(),
                       grayImage.width(),
                       CV_8UC1,
                       const_cast<uchar *>(grayImage.bits()),
                       static_cast<size_t>(grayImage.bytesPerLine()))
            .clone();
    }

    // 统一转为 RGB888，再转换回 OpenCV 常用的 BGR。
    QImage rgbImage = image.convertToFormat(QImage::Format_RGB888);
    cv::Mat rgbMat(rgbImage.height(),
                   rgbImage.width(),
                   CV_8UC3,
                   const_cast<uchar *>(rgbImage.bits()),
                   static_cast<size_t>(rgbImage.bytesPerLine()));

    cv::Mat bgrMat;
    cv::cvtColor(rgbMat, bgrMat, cv::COLOR_RGB2BGR);
    return bgrMat.clone();
}
