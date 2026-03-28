#pragma once

#include <QDateTime>
#include <QJsonObject>
#include <QPoint>
#include <QPointF>
#include <QRect>
#include <QSize>
#include <QString>
#include <opencv2/core.hpp>

#include <vector>

struct AnalysisParameters
{
    double cannyThreshold1 = 50.0;
    double cannyThreshold2 = 150.0;
    double minContourArea = 25.0;
    double heightScale = 0.35;
    bool roiEnabled = false;
    QRect roiRect;
    bool showPseudoColor = true;
    bool showAxes = true;

    static AnalysisParameters defaults();
    QJsonObject toJson() const;
};

struct ContourMeasurement
{
    int id = -1;
    double area = 0.0;
    double perimeter = 0.0;
    QRect boundingRect;
    QPointF centroid;
    double width = 0.0;
    double height = 0.0;
    double aspectRatio = 0.0;
    double circularity = 0.0;
    double meanHeightValue = 0.0;
    double minHeightValue = 0.0;
    double maxHeightValue = 0.0;
    bool intersectsRoi = false;
    bool insideRoi = false;
    double roiOverlapRatio = 0.0;
    std::vector<cv::Point> contour;

    QJsonObject toJson() const;
};

struct ProcessImages
{
    cv::Mat sourceColor;
    cv::Mat grayImage;
    cv::Mat edgeImage;
    cv::Mat contourOverlay;
    cv::Mat pseudoColorImage;
};

struct ProcessSelection
{
    QRect roiRect;
    bool roiApplied = false;
    QPoint activePoint {-1, -1};
    bool hasActivePoint = false;
    int selectedContourId = -1;

    QJsonObject toJson() const;
};

struct ProcessSummary
{
    QSize imageSize;
    int contourCount = 0;
    double minHeight = 0.0;
    double maxHeight = 255.0;
    double selectedPointValue = 0.0;
    bool hasSelectedPointValue = false;
    double roiMeanValue = 0.0;
    bool hasRoiMeanValue = false;

    QJsonObject toJson() const;
};

struct ProcessResult
{
    QString sourcePath;
    QDateTime generatedAt;
    AnalysisParameters parameters;
    ProcessImages images;
    std::vector<ContourMeasurement> contours;
    ProcessSelection selection;
    ProcessSummary summary;

    bool isValid() const
    {
        return !images.grayImage.empty();
    }

    const ContourMeasurement *findContourById(int contourId) const;
    QJsonObject toJson(const QJsonObject &exportedImages) const;
};
