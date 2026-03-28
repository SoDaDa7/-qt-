#include "InteractiveImageView.h"

#include <QMouseEvent>
#include <QPainter>
#include <QPainterPath>
#include <QWheelEvent>

#include <algorithm>
#include <cmath>

namespace
{
constexpr double kMinZoom = 1.0;
constexpr double kMaxZoom = 20.0;
constexpr int kHandleHitRadius = 8;
constexpr int kMinimumRoiSize = 4;
}

InteractiveImageView::InteractiveImageView(const QString &title, QWidget *parent)
    : QWidget(parent)
    , m_title(title)
{
    setMinimumSize(280, 280);
    setMouseTracking(true);
    setAutoFillBackground(true);
}

void InteractiveImageView::setTitle(const QString &title)
{
    m_title = title;
    update();
}

void InteractiveImageView::setImage(const QImage &image)
{
    m_image = image;
    if (m_viewState.zoomFactor < kMinZoom) {
        m_viewState.zoomFactor = kMinZoom;
    }
    update();
}

void InteractiveImageView::setContours(const std::vector<ContourMeasurement> &contours)
{
    m_contours = contours;
    update();
}

void InteractiveImageView::setActivePoint(const QPoint &point, bool enabled)
{
    m_activePoint = point;
    m_hasActivePoint = enabled;
    update();
}

void InteractiveImageView::setSelectedContourId(int contourId)
{
    m_selectedContourId = contourId;
    update();
}

void InteractiveImageView::setRoiRect(const QRect &roiRect, bool enabled)
{
    m_roiRect = clampRectToImage(roiRect.normalized());
    m_hasRoi = enabled && !m_roiRect.isEmpty();
    update();
}

void InteractiveImageView::setRoiInteractionEnabled(bool enabled)
{
    m_roiInteractionEnabled = enabled;
    updateCursorShape(m_lastMousePos);
}

void InteractiveImageView::setStatusText(const QString &statusText)
{
    m_statusText = statusText;
    update();
}

void InteractiveImageView::setViewState(const ImageViewState &state)
{
    m_suppressViewSignal = true;
    m_viewState.zoomFactor = std::clamp(state.zoomFactor, kMinZoom, kMaxZoom);
    m_viewState.panOffset = state.panOffset;
    m_suppressViewSignal = false;
    update();
}

ImageViewState InteractiveImageView::viewState() const
{
    return m_viewState;
}

void InteractiveImageView::resetView()
{
    m_viewState = {};
    update();
}

void InteractiveImageView::setOnViewStateChanged(std::function<void(const ImageViewState &)> callback)
{
    m_onViewStateChanged = std::move(callback);
}

void InteractiveImageView::setOnPointSelected(std::function<void(const QPoint &)> callback)
{
    m_onPointSelected = std::move(callback);
}

void InteractiveImageView::setOnRoiChanged(std::function<void(const QRect &)> callback)
{
    m_onRoiChanged = std::move(callback);
}

void InteractiveImageView::paintEvent(QPaintEvent *event)
{
    Q_UNUSED(event);

    QPainter painter(this);
    painter.setRenderHint(QPainter::Antialiasing, true);
    painter.fillRect(rect(), QColor(28, 31, 36));

    QRectF frameRect = rect().adjusted(0.5, 0.5, -0.5, -0.5);
    painter.setPen(QPen(QColor(90, 94, 102), 1.0));
    painter.drawRect(frameRect);

    painter.setPen(QColor(220, 224, 230));
    painter.drawText(QRectF(12.0, 8.0, width() - 24.0, 22.0), Qt::AlignLeft | Qt::AlignVCenter, m_title);

    if (m_image.isNull()) {
        painter.setPen(QColor(150, 154, 164));
        painter.drawText(rect(), Qt::AlignCenter, QStringLiteral("暂无图像"));
        return;
    }

    const QRectF imageRect = imageRectInWidget();

    painter.save();
    painter.setClipRect(imageRect);
    painter.drawImage(imageRect, m_image);

    for (const auto &measurement : m_contours) {
        if (measurement.contour.empty()) {
            continue;
        }

        QPolygonF polygon;
        polygon.reserve(static_cast<int>(measurement.contour.size()));
        for (const auto &point : measurement.contour) {
            polygon.push_back(imageToWidget(QPointF(point.x, point.y)));
        }

        const bool isSelected = measurement.id == m_selectedContourId;
        painter.setPen(QPen(isSelected ? QColor(255, 196, 79) : QColor(32, 226, 147), isSelected ? 2.2 : 1.2));
        painter.drawPolygon(polygon);
    }

    if (m_hasRoi && !m_roiRect.isEmpty()) {
        const QPointF topLeft = imageToWidget(QPointF(m_roiRect.left(), m_roiRect.top()));
        const QPointF bottomRight = imageToWidget(QPointF(m_roiRect.right() + 1.0, m_roiRect.bottom() + 1.0));
        QRectF roiWidgetRect(topLeft, bottomRight);
        roiWidgetRect = roiWidgetRect.normalized();
        painter.setPen(QPen(QColor(255, 165, 0), 2.0, Qt::DashLine));
        painter.drawRect(roiWidgetRect);

        painter.setBrush(QColor(255, 165, 0));
        for (const QPointF &handlePoint : {
                 roiWidgetRect.topLeft(),
                 roiWidgetRect.topRight(),
                 roiWidgetRect.bottomLeft(),
                 roiWidgetRect.bottomRight(),
                 QPointF(roiWidgetRect.left(), roiWidgetRect.center().y()),
                 QPointF(roiWidgetRect.right(), roiWidgetRect.center().y()),
                 QPointF(roiWidgetRect.center().x(), roiWidgetRect.top()),
                 QPointF(roiWidgetRect.center().x(), roiWidgetRect.bottom())}) {
            painter.drawRect(QRectF(handlePoint.x() - 3.0, handlePoint.y() - 3.0, 6.0, 6.0));
        }
    }

    if (m_hasActivePoint) {
        const QPointF center = imageToWidget(QPointF(m_activePoint.x(), m_activePoint.y()));
        painter.setPen(QPen(QColor(255, 89, 94), 1.8));
        painter.drawLine(QPointF(center.x() - 10.0, center.y()), QPointF(center.x() + 10.0, center.y()));
        painter.drawLine(QPointF(center.x(), center.y() - 10.0), QPointF(center.x(), center.y() + 10.0));
        painter.drawEllipse(center, 4.0, 4.0);
    }

    painter.restore();

    painter.setPen(QColor(150, 154, 164));
    painter.drawText(QRectF(12.0, height() - 26.0, width() - 24.0, 16.0),
                     Qt::AlignLeft | Qt::AlignVCenter,
                     QStringLiteral("缩放 %1x  %2")
                         .arg(m_viewState.zoomFactor, 0, 'f', 2)
                         .arg(m_statusText));
}

void InteractiveImageView::resizeEvent(QResizeEvent *event)
{
    QWidget::resizeEvent(event);
    update();
}

void InteractiveImageView::wheelEvent(QWheelEvent *event)
{
    if (m_image.isNull() || !imageContains(event->position())) {
        QWidget::wheelEvent(event);
        return;
    }

    const double factor = event->angleDelta().y() > 0 ? 1.15 : (1.0 / 1.15);
    const double newZoom = std::clamp(m_viewState.zoomFactor * factor, kMinZoom, kMaxZoom);
    const QPointF imagePoint = widgetToImage(event->position());
    setPanOffsetKeepingImagePoint(event->position(), imagePoint, newZoom);
    m_viewState.zoomFactor = newZoom;
    emitViewStateChanged();
    update();
    event->accept();
}

void InteractiveImageView::mousePressEvent(QMouseEvent *event)
{
    m_lastMousePos = event->position();

    if (event->button() == Qt::MiddleButton) {
        m_dragMode = DragMode::Panning;
        return;
    }

    if (event->button() != Qt::LeftButton || m_image.isNull()) {
        QWidget::mousePressEvent(event);
        return;
    }

    if (!imageContains(event->position())) {
        QWidget::mousePressEvent(event);
        return;
    }

    const QPoint imagePoint = widgetToImage(event->position()).toPoint();
    m_dragStartImagePoint = imagePoint;
    m_dragStartRoi = m_roiRect;

    if (m_roiInteractionEnabled) {
        m_resizeHandle = hitTestHandle(event->position());
        if (m_resizeHandle != ResizeHandle::None && m_hasRoi) {
            m_dragMode = DragMode::ResizingRoi;
            return;
        }

        if (m_hasRoi && m_roiRect.contains(imagePoint)) {
            m_dragMode = DragMode::MovingRoi;
            return;
        }
    }

    m_dragMode = DragMode::None;
}

void InteractiveImageView::mouseMoveEvent(QMouseEvent *event)
{
    const QPointF currentPos = event->position();

    if (m_dragMode == DragMode::Panning) {
        m_viewState.panOffset += currentPos - m_lastMousePos;
        emitViewStateChanged();
        update();
        m_lastMousePos = currentPos;
        return;
    }

    if (m_dragMode == DragMode::MovingRoi && m_hasRoi) {
        const QPoint currentImagePos = widgetToImage(currentPos).toPoint();
        const QPoint delta = currentImagePos - m_dragStartImagePoint;
        setRoiRect(m_dragStartRoi.translated(delta), true);
        if (m_onRoiChanged) {
            m_onRoiChanged(m_roiRect);
        }
        return;
    }

    if (m_dragMode == DragMode::ResizingRoi && m_hasRoi) {
        const QPoint currentImagePos = widgetToImage(currentPos).toPoint();
        const QRect rect = resizedRect(m_dragStartRoi, m_resizeHandle, currentImagePos);
        setRoiRect(rect, true);
        if (m_onRoiChanged) {
            m_onRoiChanged(m_roiRect);
        }
        return;
    }

    if (m_roiInteractionEnabled && (event->buttons() & Qt::LeftButton) && imageContains(currentPos)) {
        const QPoint currentImagePos = widgetToImage(currentPos).toPoint();
        const QRect candidate(m_dragStartImagePoint, currentImagePos);
        if (candidate.normalized().width() >= kMinimumRoiSize && candidate.normalized().height() >= kMinimumRoiSize) {
            m_dragMode = DragMode::CreatingRoi;
            setRoiRect(candidate, true);
            if (m_onRoiChanged) {
                m_onRoiChanged(m_roiRect);
            }
            return;
        }
    }

    updateCursorShape(currentPos);
    m_lastMousePos = currentPos;
}

void InteractiveImageView::mouseReleaseEvent(QMouseEvent *event)
{
    if (event->button() == Qt::MiddleButton && m_dragMode == DragMode::Panning) {
        m_dragMode = DragMode::None;
        return;
    }

    if (event->button() != Qt::LeftButton || m_image.isNull()) {
        QWidget::mouseReleaseEvent(event);
        return;
    }

    const bool wasDrawingRoi = m_dragMode == DragMode::CreatingRoi || m_dragMode == DragMode::MovingRoi || m_dragMode == DragMode::ResizingRoi;
    const QPointF releasePos = event->position();

    if (!wasDrawingRoi && imageContains(releasePos)) {
        const QPoint imagePoint = widgetToImage(releasePos).toPoint();
        if (m_onPointSelected) {
            m_onPointSelected(imagePoint);
        }
    }

    if (m_dragMode == DragMode::CreatingRoi && (!m_hasRoi || m_roiRect.width() < kMinimumRoiSize || m_roiRect.height() < kMinimumRoiSize)) {
        setRoiRect(QRect(), false);
        if (m_onRoiChanged) {
            m_onRoiChanged(QRect());
        }
    }

    m_dragMode = DragMode::None;
    m_resizeHandle = ResizeHandle::None;
    updateCursorShape(releasePos);
}

QRectF InteractiveImageView::imageRectInWidget() const
{
    if (m_image.isNull()) {
        return {};
    }

    const QRectF contentRect = rect().adjusted(12.0, 34.0, -12.0, -18.0);
    const double fitScale = std::min(contentRect.width() / static_cast<double>(m_image.width()),
                                     contentRect.height() / static_cast<double>(m_image.height()));
    const double scale = fitScale * m_viewState.zoomFactor;
    const QSizeF scaledSize(m_image.width() * scale, m_image.height() * scale);
    const QPointF centeredTopLeft(contentRect.center().x() - scaledSize.width() * 0.5,
                                  contentRect.center().y() - scaledSize.height() * 0.5);
    return QRectF(centeredTopLeft + m_viewState.panOffset, scaledSize);
}

QPointF InteractiveImageView::imageToWidget(const QPointF &imagePoint) const
{
    const QRectF imageRect = imageRectInWidget();
    if (m_image.isNull() || imageRect.isEmpty()) {
        return {};
    }

    const double scaleX = imageRect.width() / static_cast<double>(m_image.width());
    const double scaleY = imageRect.height() / static_cast<double>(m_image.height());
    return QPointF(imageRect.left() + imagePoint.x() * scaleX,
                   imageRect.top() + imagePoint.y() * scaleY);
}

QPointF InteractiveImageView::widgetToImage(const QPointF &widgetPoint) const
{
    const QRectF imageRect = imageRectInWidget();
    if (m_image.isNull() || imageRect.isEmpty()) {
        return {};
    }

    const double imageX = (widgetPoint.x() - imageRect.left()) * static_cast<double>(m_image.width()) / imageRect.width();
    const double imageY = (widgetPoint.y() - imageRect.top()) * static_cast<double>(m_image.height()) / imageRect.height();
    return QPointF(std::clamp(imageX, 0.0, static_cast<double>(m_image.width() - 1)),
                   std::clamp(imageY, 0.0, static_cast<double>(m_image.height() - 1)));
}

bool InteractiveImageView::imageContains(const QPointF &widgetPoint) const
{
    return imageRectInWidget().contains(widgetPoint);
}

QRect InteractiveImageView::clampRectToImage(const QRect &rect) const
{
    if (m_image.isNull() || rect.isEmpty()) {
        return {};
    }

    QRect imageBounds(0, 0, m_image.width(), m_image.height());
    QRect clipped = rect.intersected(imageBounds);
    if (clipped.width() <= 0 || clipped.height() <= 0) {
        return {};
    }
    return clipped;
}

InteractiveImageView::ResizeHandle InteractiveImageView::hitTestHandle(const QPointF &widgetPos) const
{
    if (!m_hasRoi || m_roiRect.isEmpty()) {
        return ResizeHandle::None;
    }

    const QPointF topLeft = imageToWidget(QPointF(m_roiRect.left(), m_roiRect.top()));
    const QPointF bottomRight = imageToWidget(QPointF(m_roiRect.right() + 1.0, m_roiRect.bottom() + 1.0));
    const QRectF roiRect(topLeft, bottomRight);
    const QPointF center = roiRect.center();

    const auto nearPoint = [&](const QPointF &point) {
        return QLineF(point, widgetPos).length() <= static_cast<double>(kHandleHitRadius);
    };

    if (nearPoint(roiRect.topLeft())) {
        return ResizeHandle::TopLeft;
    }
    if (nearPoint(roiRect.topRight())) {
        return ResizeHandle::TopRight;
    }
    if (nearPoint(roiRect.bottomLeft())) {
        return ResizeHandle::BottomLeft;
    }
    if (nearPoint(roiRect.bottomRight())) {
        return ResizeHandle::BottomRight;
    }
    if (nearPoint(QPointF(roiRect.left(), center.y()))) {
        return ResizeHandle::Left;
    }
    if (nearPoint(QPointF(roiRect.right(), center.y()))) {
        return ResizeHandle::Right;
    }
    if (nearPoint(QPointF(center.x(), roiRect.top()))) {
        return ResizeHandle::Top;
    }
    if (nearPoint(QPointF(center.x(), roiRect.bottom()))) {
        return ResizeHandle::Bottom;
    }

    return ResizeHandle::None;
}

void InteractiveImageView::emitViewStateChanged()
{
    if (!m_suppressViewSignal && m_onViewStateChanged) {
        m_onViewStateChanged(m_viewState);
    }
}

void InteractiveImageView::updateCursorShape(const QPointF &widgetPos)
{
    if (m_dragMode == DragMode::Panning) {
        setCursor(Qt::ClosedHandCursor);
        return;
    }

    if (m_roiInteractionEnabled && m_hasRoi) {
        switch (hitTestHandle(widgetPos)) {
        case ResizeHandle::Left:
        case ResizeHandle::Right:
            setCursor(Qt::SizeHorCursor);
            return;
        case ResizeHandle::Top:
        case ResizeHandle::Bottom:
            setCursor(Qt::SizeVerCursor);
            return;
        case ResizeHandle::TopLeft:
        case ResizeHandle::BottomRight:
            setCursor(Qt::SizeFDiagCursor);
            return;
        case ResizeHandle::TopRight:
        case ResizeHandle::BottomLeft:
            setCursor(Qt::SizeBDiagCursor);
            return;
        case ResizeHandle::None:
            if (imageContains(widgetPos) && m_roiRect.contains(widgetToImage(widgetPos).toPoint())) {
                setCursor(Qt::SizeAllCursor);
                return;
            }
            break;
        }
    }

    if (imageContains(widgetPos)) {
        setCursor(Qt::CrossCursor);
    } else {
        unsetCursor();
    }
}

QRect InteractiveImageView::resizedRect(const QRect &baseRect, ResizeHandle handle, const QPoint &imagePos) const
{
    QRect rect = baseRect;
    switch (handle) {
    case ResizeHandle::Left:
    case ResizeHandle::TopLeft:
    case ResizeHandle::BottomLeft:
        rect.setLeft(imagePos.x());
        break;
    default:
        break;
    }
    switch (handle) {
    case ResizeHandle::Right:
    case ResizeHandle::TopRight:
    case ResizeHandle::BottomRight:
        rect.setRight(imagePos.x());
        break;
    default:
        break;
    }
    switch (handle) {
    case ResizeHandle::Top:
    case ResizeHandle::TopLeft:
    case ResizeHandle::TopRight:
        rect.setTop(imagePos.y());
        break;
    default:
        break;
    }
    switch (handle) {
    case ResizeHandle::Bottom:
    case ResizeHandle::BottomLeft:
    case ResizeHandle::BottomRight:
        rect.setBottom(imagePos.y());
        break;
    default:
        break;
    }
    return clampRectToImage(rect.normalized());
}

void InteractiveImageView::setPanOffsetKeepingImagePoint(const QPointF &widgetAnchor, const QPointF &imagePoint, double newZoom)
{
    const QRectF contentRect = rect().adjusted(12.0, 34.0, -12.0, -18.0);
    const double fitScale = std::min(contentRect.width() / static_cast<double>(m_image.width()),
                                     contentRect.height() / static_cast<double>(m_image.height()));
    const double scale = fitScale * newZoom;
    const QSizeF scaledSize(m_image.width() * scale, m_image.height() * scale);
    const QPointF centeredTopLeft(contentRect.center().x() - scaledSize.width() * 0.5,
                                  contentRect.center().y() - scaledSize.height() * 0.5);
    m_viewState.panOffset = widgetAnchor - QPointF(centeredTopLeft.x() + imagePoint.x() * scale,
                                                   centeredTopLeft.y() + imagePoint.y() * scale);
}
