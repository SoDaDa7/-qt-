#pragma once

#include "AnalysisTypes.h"

#include <QImage>
#include <QPointF>
#include <QWidget>

#include <functional>

struct ImageViewState
{
    double zoomFactor = 1.0;
    QPointF panOffset;
};

class InteractiveImageView : public QWidget
{
public:
    explicit InteractiveImageView(const QString &title, QWidget *parent = nullptr);

    void setTitle(const QString &title);
    void setImage(const QImage &image);
    void setContours(const std::vector<ContourMeasurement> &contours);
    void setActivePoint(const QPoint &point, bool enabled);
    void setSelectedContourId(int contourId);
    void setRoiRect(const QRect &roiRect, bool enabled);
    void setRoiInteractionEnabled(bool enabled);
    void setStatusText(const QString &statusText);
    void setViewState(const ImageViewState &state);
    ImageViewState viewState() const;
    void resetView();

    void setOnViewStateChanged(std::function<void(const ImageViewState &)> callback);
    void setOnPointSelected(std::function<void(const QPoint &)> callback);
    void setOnRoiChanged(std::function<void(const QRect &)> callback);

protected:
    void paintEvent(QPaintEvent *event) override;
    void resizeEvent(QResizeEvent *event) override;
    void wheelEvent(QWheelEvent *event) override;
    void mousePressEvent(QMouseEvent *event) override;
    void mouseMoveEvent(QMouseEvent *event) override;
    void mouseReleaseEvent(QMouseEvent *event) override;

private:
    enum class DragMode
    {
        None,
        Panning,
        CreatingRoi,
        MovingRoi,
        ResizingRoi
    };

    enum class ResizeHandle
    {
        None,
        Left,
        Top,
        Right,
        Bottom,
        TopLeft,
        TopRight,
        BottomLeft,
        BottomRight
    };

    QRectF imageRectInWidget() const;
    QPointF imageToWidget(const QPointF &imagePoint) const;
    QPointF widgetToImage(const QPointF &widgetPoint) const;
    bool imageContains(const QPointF &widgetPoint) const;
    QRect clampRectToImage(const QRect &rect) const;
    ResizeHandle hitTestHandle(const QPointF &widgetPos) const;
    void emitViewStateChanged();
    void updateCursorShape(const QPointF &widgetPos);
    QRect resizedRect(const QRect &baseRect, ResizeHandle handle, const QPoint &imagePos) const;
    void setPanOffsetKeepingImagePoint(const QPointF &widgetAnchor, const QPointF &imagePoint, double newZoom);

    QString m_title;
    QImage m_image;
    std::vector<ContourMeasurement> m_contours;
    QPoint m_activePoint {-1, -1};
    bool m_hasActivePoint = false;
    int m_selectedContourId = -1;
    QRect m_roiRect;
    bool m_hasRoi = false;
    bool m_roiInteractionEnabled = false;
    QString m_statusText;
    ImageViewState m_viewState;
    std::function<void(const ImageViewState &)> m_onViewStateChanged;
    std::function<void(const QPoint &)> m_onPointSelected;
    std::function<void(const QRect &)> m_onRoiChanged;
    DragMode m_dragMode = DragMode::None;
    ResizeHandle m_resizeHandle = ResizeHandle::None;
    QPointF m_lastMousePos;
    QPoint m_dragStartImagePoint;
    QRect m_dragStartRoi;
    bool m_suppressViewSignal = false;
};
