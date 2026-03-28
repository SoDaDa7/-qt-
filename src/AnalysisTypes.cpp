#include "AnalysisTypes.h"

#include <QJsonArray>

namespace
{
QJsonObject rectToJson(const QRect &rect)
{
    return {
        {"x", rect.x()},
        {"y", rect.y()},
        {"width", rect.width()},
        {"height", rect.height()},
    };
}

QJsonObject pointToJson(const QPoint &point)
{
    return {
        {"x", point.x()},
        {"y", point.y()},
    };
}

QJsonObject pointFToJson(const QPointF &point)
{
    return {
        {"x", point.x()},
        {"y", point.y()},
    };
}
}

AnalysisParameters AnalysisParameters::defaults()
{
    return {};
}

QJsonObject AnalysisParameters::toJson() const
{
    return {
        {"canny_threshold_1", cannyThreshold1},
        {"canny_threshold_2", cannyThreshold2},
        {"min_contour_area", minContourArea},
        {"height_scale", heightScale},
        {"roi_enabled", roiEnabled},
        {"roi_rect", rectToJson(roiRect)},
        {"show_pseudo_color", showPseudoColor},
        {"show_axes", showAxes},
    };
}

QJsonObject ContourMeasurement::toJson() const
{
    return {
        {"id", id},
        {"area", area},
        {"perimeter", perimeter},
        {"bounding_rect", rectToJson(boundingRect)},
        {"centroid", pointFToJson(centroid)},
        {"width", width},
        {"height", height},
        {"aspect_ratio", aspectRatio},
        {"circularity", circularity},
        {"mean_height_value", meanHeightValue},
        {"min_height_value", minHeightValue},
        {"max_height_value", maxHeightValue},
        {"intersects_roi", intersectsRoi},
        {"inside_roi", insideRoi},
        {"roi_overlap_ratio", roiOverlapRatio},
    };
}

QJsonObject ProcessSelection::toJson() const
{
    return {
        {"roi", rectToJson(roiRect)},
        {"roi_applied", roiApplied},
        {"has_active_point", hasActivePoint},
        {"active_point", pointToJson(activePoint)},
        {"selected_contour_id", selectedContourId},
    };
}

QJsonObject ProcessSummary::toJson() const
{
    QJsonObject summary {
        {"image_width", imageSize.width()},
        {"image_height", imageSize.height()},
        {"contour_count", contourCount},
        {"min_height", minHeight},
        {"max_height", maxHeight},
    };

    if (hasSelectedPointValue) {
        summary.insert("selected_point_value", selectedPointValue);
    }
    if (hasRoiMeanValue) {
        summary.insert("roi_mean_value", roiMeanValue);
    }
    return summary;
}

const ContourMeasurement *ProcessResult::findContourById(int contourId) const
{
    for (const auto &contour : contours) {
        if (contour.id == contourId) {
            return &contour;
        }
    }
    return nullptr;
}

QJsonObject ProcessResult::toJson(const QJsonObject &exportedImages) const
{
    QJsonArray contoursArray;
    for (const auto &contour : contours) {
        contoursArray.push_back(contour.toJson());
    }

    return {
        {"source_path", sourcePath},
        {"generated_at", generatedAt.toString(Qt::ISODate)},
        {"parameters", parameters.toJson()},
        {"summary", summary.toJson()},
        {"selection", selection.toJson()},
        {"contours", contoursArray},
        {"exported_images", exportedImages},
    };
}
