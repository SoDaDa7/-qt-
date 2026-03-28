#include "ImageProcessor.h"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>

namespace
{
QRect clampToImage(const QRect &roi, const cv::Size &size)
{
    QRect imageRect(0, 0, size.width, size.height);
    return roi.normalized().intersected(imageRect);
}

QPointF contourCentroid(const std::vector<cv::Point> &contour)
{
    const cv::Moments moments = cv::moments(contour);
    if (std::abs(moments.m00) < 1e-6) {
        const cv::Rect rect = cv::boundingRect(contour);
        return QPointF(rect.x + rect.width * 0.5, rect.y + rect.height * 0.5);
    }

    return QPointF(moments.m10 / moments.m00, moments.m01 / moments.m00);
}

double clampCircularity(double area, double perimeter)
{
    if (perimeter <= 1e-6) {
        return 0.0;
    }
    return (4.0 * CV_PI * area) / (perimeter * perimeter);
}

double contourOverlapRatio(const std::vector<cv::Point> &contour, const QRect &roiRect, const cv::Size &size)
{
    if (roiRect.isEmpty() || contour.empty()) {
        return 0.0;
    }

    cv::Mat contourMask(size, CV_8UC1, cv::Scalar(0));
    cv::Mat roiMask(size, CV_8UC1, cv::Scalar(0));
    cv::Mat overlapMask;
    cv::fillPoly(contourMask, std::vector<std::vector<cv::Point>> {contour}, cv::Scalar(255));
    cv::rectangle(roiMask,
                  cv::Rect(roiRect.x(), roiRect.y(), roiRect.width(), roiRect.height()),
                  cv::Scalar(255),
                  cv::FILLED);
    cv::bitwise_and(contourMask, roiMask, overlapMask);

    const double contourPixels = static_cast<double>(cv::countNonZero(contourMask));
    if (contourPixels <= 1e-6) {
        return 0.0;
    }
    return static_cast<double>(cv::countNonZero(overlapMask)) / contourPixels;
}

void populateHeightStats(ContourMeasurement &measurement, const cv::Mat &grayImage)
{
    cv::Mat contourMask(grayImage.size(), CV_8UC1, cv::Scalar(0));
    cv::fillPoly(contourMask, std::vector<std::vector<cv::Point>> {measurement.contour}, cv::Scalar(255));

    double minValue = 0.0;
    double maxValue = 0.0;
    cv::minMaxLoc(grayImage, &minValue, &maxValue, nullptr, nullptr, contourMask);
    measurement.minHeightValue = minValue;
    measurement.maxHeightValue = maxValue;
    measurement.meanHeightValue = cv::mean(grayImage, contourMask)[0];
}

int resolveSelectedContourId(const std::vector<ContourMeasurement> &measurements,
                             int preferredContourId,
                             const QPoint &activePoint,
                             bool hasActivePoint)
{
    const auto preferredIt = std::find_if(measurements.begin(), measurements.end(), [preferredContourId](const ContourMeasurement &measurement) {
        return measurement.id == preferredContourId;
    });
    if (preferredIt != measurements.end()) {
        return preferredContourId;
    }

    if (hasActivePoint) {
        for (const auto &measurement : measurements) {
            if (cv::pointPolygonTest(measurement.contour,
                                     cv::Point2f(static_cast<float>(activePoint.x()), static_cast<float>(activePoint.y())),
                                     false) >= 0.0) {
                return measurement.id;
            }
        }
    }

    return -1;
}
}

ImageProcessor::ImageProcessor() = default;

ProcessResult ImageProcessor::analyze(const cv::Mat &input,
                                      const AnalysisParameters &parameters,
                                      const QString &sourcePath,
                                      const QPoint &activePoint,
                                      bool hasActivePoint,
                                      int preferredContourId) const
{
    ProcessResult result;
    result.sourcePath = sourcePath;
    result.generatedAt = QDateTime::currentDateTime();
    result.parameters = parameters;
    result.selection.activePoint = activePoint;
    result.selection.hasActivePoint = hasActivePoint;

    if (input.empty()) {
        return result;
    }

    if (input.channels() == 1) {
        cv::cvtColor(input, result.images.sourceColor, cv::COLOR_GRAY2BGR);
    } else {
        result.images.sourceColor = input.clone();
    }

    cv::cvtColor(result.images.sourceColor, result.images.grayImage, cv::COLOR_BGR2GRAY);
    result.images.edgeImage = cannyEdge(result.images.grayImage, parameters.cannyThreshold1, parameters.cannyThreshold2);
    result.summary.imageSize = QSize(result.images.grayImage.cols, result.images.grayImage.rows);
    result.selection.roiRect = parameters.roiEnabled ? clampToImage(parameters.roiRect, result.images.grayImage.size()) : QRect();
    result.selection.roiApplied = parameters.roiEnabled && !result.selection.roiRect.isEmpty();
    result.summary.minHeight = 0.0;
    result.summary.maxHeight = 255.0;

    if (result.selection.hasActivePoint
        && activePoint.x() >= 0
        && activePoint.y() >= 0
        && activePoint.x() < result.images.grayImage.cols
        && activePoint.y() < result.images.grayImage.rows) {
        result.summary.selectedPointValue = static_cast<double>(result.images.grayImage.at<uchar>(activePoint.y(), activePoint.x()));
        result.summary.hasSelectedPointValue = true;
    }

    if (result.selection.roiApplied) {
        const cv::Rect roi(result.selection.roiRect.x(),
                           result.selection.roiRect.y(),
                           result.selection.roiRect.width(),
                           result.selection.roiRect.height());
        result.summary.roiMeanValue = cv::mean(result.images.grayImage(roi))[0];
        result.summary.hasRoiMeanValue = true;
    }

    std::vector<std::vector<cv::Point>> rawContours = findContours(result.images.edgeImage);
    cv::Mat overlay = result.images.sourceColor.clone();

    std::vector<ContourMeasurement> measurements;
    measurements.reserve(rawContours.size());

    int contourId = 0;
    for (const auto &contour : rawContours) {
        const double area = std::abs(cv::contourArea(contour));
        if (area < parameters.minContourArea) {
            continue;
        }

        const cv::Rect bounds = cv::boundingRect(contour);
        const QRect qtBounds(bounds.x, bounds.y, bounds.width, bounds.height);
        const bool intersectsRoi = !result.selection.roiApplied || result.selection.roiRect.intersects(qtBounds);
        if (!intersectsRoi) {
            continue;
        }

        ContourMeasurement measurement;
        measurement.id = contourId++;
        measurement.area = area;
        measurement.perimeter = cv::arcLength(contour, true);
        measurement.boundingRect = qtBounds;
        measurement.centroid = contourCentroid(contour);
        measurement.width = qtBounds.width();
        measurement.height = qtBounds.height();
        measurement.aspectRatio = measurement.height > 1e-6 ? measurement.width / measurement.height : 0.0;
        measurement.circularity = clampCircularity(measurement.area, measurement.perimeter);
        measurement.intersectsRoi = intersectsRoi;
        measurement.roiOverlapRatio = result.selection.roiApplied
            ? contourOverlapRatio(contour, result.selection.roiRect, result.images.grayImage.size())
            : 1.0;
        measurement.insideRoi = !result.selection.roiApplied || measurement.roiOverlapRatio >= 0.995;
        measurement.contour = contour;
        populateHeightStats(measurement, result.images.grayImage);
        measurements.push_back(measurement);
    }

    std::sort(measurements.begin(), measurements.end(), [](const ContourMeasurement &lhs, const ContourMeasurement &rhs) {
        return lhs.area > rhs.area;
    });
    result.summary.contourCount = static_cast<int>(measurements.size());
    result.selection.selectedContourId = resolveSelectedContourId(measurements,
                                                                  preferredContourId,
                                                                  result.selection.activePoint,
                                                                  result.selection.hasActivePoint);

    std::vector<std::vector<cv::Point>> drawableContours;
    drawableContours.reserve(measurements.size());
    for (auto &measurement : measurements) {
        drawableContours.push_back(measurement.contour);
    }

    cv::drawContours(overlay, drawableContours, -1, cv::Scalar(0, 255, 0), 2);

    if (const ContourMeasurement *selected = result.findContourById(result.selection.selectedContourId)) {
        cv::drawContours(overlay, std::vector<std::vector<cv::Point>> {selected->contour}, -1, cv::Scalar(79, 196, 255), 3, cv::LINE_AA);
        cv::circle(overlay,
                   cv::Point(static_cast<int>(std::lround(selected->centroid.x())),
                             static_cast<int>(std::lround(selected->centroid.y()))),
                   5,
                   cv::Scalar(79, 196, 255),
                   cv::FILLED,
                   cv::LINE_AA);
    }

    if (result.selection.roiApplied) {
        cv::rectangle(overlay,
                      cv::Rect(result.selection.roiRect.x(), result.selection.roiRect.y(), result.selection.roiRect.width(), result.selection.roiRect.height()),
                      cv::Scalar(0, 165, 255),
                      2,
                      cv::LINE_AA);
    }

    if (result.selection.hasActivePoint) {
        cv::drawMarker(overlay,
                       cv::Point(result.selection.activePoint.x(), result.selection.activePoint.y()),
                       cv::Scalar(255, 64, 64),
                       cv::MARKER_CROSS,
                       18,
                       2,
                       cv::LINE_AA);
    }

    result.contours = measurements;
    result.images.contourOverlay = overlay;

    cv::applyColorMap(result.images.grayImage, result.images.pseudoColorImage, cv::COLORMAP_TURBO);
    if (const ContourMeasurement *selected = result.findContourById(result.selection.selectedContourId)) {
        cv::drawContours(result.images.pseudoColorImage,
                         std::vector<std::vector<cv::Point>> {selected->contour},
                         -1,
                         cv::Scalar(255, 255, 255),
                         3,
                         cv::LINE_AA);
    }
    if (result.selection.roiApplied) {
        cv::rectangle(result.images.pseudoColorImage,
                      cv::Rect(result.selection.roiRect.x(), result.selection.roiRect.y(), result.selection.roiRect.width(), result.selection.roiRect.height()),
                      cv::Scalar(0, 165, 255),
                      2,
                      cv::LINE_AA);
    }
    if (result.selection.hasActivePoint) {
        cv::drawMarker(result.images.pseudoColorImage,
                       cv::Point(result.selection.activePoint.x(), result.selection.activePoint.y()),
                       cv::Scalar(255, 255, 255),
                       cv::MARKER_CROSS,
                       18,
                       2,
                       cv::LINE_AA);
    }

    result.images.edgeImage = result.images.edgeImage.clone();

    return result;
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
