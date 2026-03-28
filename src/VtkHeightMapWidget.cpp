#include "VtkHeightMapWidget.h"

#include "CvQtUtils.h"

#include <QDebug>
#include <QLabel>
#include <QPoint>
#include <QPointer>
#include <QPushButton>
#include <QResizeEvent>
#include <QTimer>
#include <QVBoxLayout>

#include <opencv2/imgproc.hpp>

#include <vtkActor.h>
#include <vtkAxesActor.h>
#include <vtkAutoInit.h>
#include <vtkCallbackCommand.h>
#include <vtkCaptionActor2D.h>
#include <vtkCellArray.h>
#include <vtkCellPicker.h>
#include <vtkCommand.h>
#include <vtkDataSetSurfaceFilter.h>
#include <vtkFloatArray.h>
VTK_MODULE_INIT(vtkRenderingOpenGL2)
VTK_MODULE_INIT(vtkInteractionStyle)
#include <vtkInteractorStyleTrackballCamera.h>
#include <vtkLookupTable.h>
#include <vtkOrientationMarkerWidget.h>
#include <vtkPointData.h>
#include <vtkPoints.h>
#include <vtkPolyData.h>
#include <vtkPolyDataMapper.h>
#include <vtkPolyDataNormals.h>
#include <vtkPolyLine.h>
#include <vtkProperty.h>
#include <vtkRenderWindow.h>
#include <vtkRenderWindowInteractor.h>
#include <vtkRenderer.h>
#include <vtkSmartPointer.h>
#include <vtkSphereSource.h>
#include <vtkStructuredGrid.h>
#include <vtkXOpenGLRenderWindow.h>
#include <vtkXRenderWindowInteractor.h>

#include <algorithm>

namespace
{
cv::Mat normalizeGrayImage(const cv::Mat &input)
{
    if (input.empty()) {
        return {};
    }

    cv::Mat grayImage;
    if (input.channels() == 1) {
        grayImage = input.clone();
    } else {
        cv::cvtColor(input, grayImage, cv::COLOR_BGR2GRAY);
    }

    if (grayImage.depth() != CV_8U) {
        grayImage.convertTo(grayImage, CV_8U);
    }

    return grayImage;
}

vtkSmartPointer<vtkStructuredGrid> createStructuredGrid(const cv::Mat &grayImage, double heightScale)
{
    auto structuredGrid = vtkSmartPointer<vtkStructuredGrid>::New();
    auto points = vtkSmartPointer<vtkPoints>::New();
    auto scalars = vtkSmartPointer<vtkFloatArray>::New();

    const int width = grayImage.cols;
    const int height = grayImage.rows;
    const double centerX = static_cast<double>(width - 1) * 0.5;
    const double centerY = static_cast<double>(height - 1) * 0.5;

    points->SetNumberOfPoints(static_cast<vtkIdType>(width) * static_cast<vtkIdType>(height));
    scalars->SetName("Height");
    scalars->SetNumberOfTuples(static_cast<vtkIdType>(width) * static_cast<vtkIdType>(height));

    vtkIdType pointId = 0;
    for (int row = 0; row < height; ++row) {
        const auto *rowPtr = grayImage.ptr<uchar>(row);
        for (int col = 0; col < width; ++col, ++pointId) {
            const double z = static_cast<double>(rowPtr[col]) * heightScale;
            points->SetPoint(pointId, static_cast<double>(col) - centerX, centerY - static_cast<double>(row), z);
            scalars->SetValue(pointId, static_cast<float>(rowPtr[col]));
        }
    }

    structuredGrid->SetDimensions(width, height, 1);
    structuredGrid->SetPoints(points);
    structuredGrid->GetPointData()->SetScalars(scalars);
    return structuredGrid;
}

vtkSmartPointer<vtkActor> createMarkerActor()
{
    auto sphere = vtkSmartPointer<vtkSphereSource>::New();
    sphere->SetThetaResolution(24);
    sphere->SetPhiResolution(24);
    sphere->SetRadius(3.0);

    auto mapper = vtkSmartPointer<vtkPolyDataMapper>::New();
    mapper->SetInputConnection(sphere->GetOutputPort());

    auto actor = vtkSmartPointer<vtkActor>::New();
    actor->SetMapper(mapper);
    actor->GetProperty()->SetColor(1.0, 0.36, 0.36);
    actor->VisibilityOff();
    return actor;
}

vtkSmartPointer<vtkActor> createRoiActor(const QRect &roiRect, const cv::Mat &grayImage, double heightScale)
{
    if (roiRect.isEmpty() || grayImage.empty()) {
        return nullptr;
    }

    const double centerX = static_cast<double>(grayImage.cols - 1) * 0.5;
    const double centerY = static_cast<double>(grayImage.rows - 1) * 0.5;
    const double z = std::min(255.0, cv::mean(grayImage)[0]) * heightScale + 3.0;

    auto points = vtkSmartPointer<vtkPoints>::New();
    points->InsertNextPoint(roiRect.left() - centerX, centerY - roiRect.top(), z);
    points->InsertNextPoint(roiRect.right() - centerX, centerY - roiRect.top(), z);
    points->InsertNextPoint(roiRect.right() - centerX, centerY - roiRect.bottom(), z);
    points->InsertNextPoint(roiRect.left() - centerX, centerY - roiRect.bottom(), z);
    points->InsertNextPoint(roiRect.left() - centerX, centerY - roiRect.top(), z);

    auto polyLine = vtkSmartPointer<vtkPolyLine>::New();
    polyLine->GetPointIds()->SetNumberOfIds(5);
    for (vtkIdType index = 0; index < 5; ++index) {
        polyLine->GetPointIds()->SetId(index, index);
    }

    auto lines = vtkSmartPointer<vtkCellArray>::New();
    lines->InsertNextCell(polyLine);

    auto polyData = vtkSmartPointer<vtkPolyData>::New();
    polyData->SetPoints(points);
    polyData->SetLines(lines);

    auto mapper = vtkSmartPointer<vtkPolyDataMapper>::New();
    mapper->SetInputData(polyData);

    auto actor = vtkSmartPointer<vtkActor>::New();
    actor->SetMapper(mapper);
    actor->GetProperty()->SetColor(1.0, 0.65, 0.0);
    actor->GetProperty()->SetLineWidth(2.5);
    return actor;
}

vtkSmartPointer<vtkActor> createSelectedContourActor(const ContourMeasurement *measurement,
                                                     const cv::Mat &grayImage,
                                                     double heightScale)
{
    if (measurement == nullptr || measurement->contour.empty() || grayImage.empty()) {
        return nullptr;
    }

    const double centerX = static_cast<double>(grayImage.cols - 1) * 0.5;
    const double centerY = static_cast<double>(grayImage.rows - 1) * 0.5;
    auto points = vtkSmartPointer<vtkPoints>::New();
    auto polyLine = vtkSmartPointer<vtkPolyLine>::New();
    polyLine->GetPointIds()->SetNumberOfIds(static_cast<vtkIdType>(measurement->contour.size() + 1));

    for (size_t index = 0; index < measurement->contour.size(); ++index) {
        const cv::Point &point = measurement->contour[index];
        const double z = static_cast<double>(grayImage.at<uchar>(point.y, point.x)) * heightScale + 2.0;
        points->InsertNextPoint(static_cast<double>(point.x) - centerX,
                                centerY - static_cast<double>(point.y),
                                z);
        polyLine->GetPointIds()->SetId(static_cast<vtkIdType>(index), static_cast<vtkIdType>(index));
    }
    polyLine->GetPointIds()->SetId(static_cast<vtkIdType>(measurement->contour.size()), 0);

    auto lines = vtkSmartPointer<vtkCellArray>::New();
    lines->InsertNextCell(polyLine);

    auto polyData = vtkSmartPointer<vtkPolyData>::New();
    polyData->SetPoints(points);
    polyData->SetLines(lines);

    auto mapper = vtkSmartPointer<vtkPolyDataMapper>::New();
    mapper->SetInputData(polyData);

    auto actor = vtkSmartPointer<vtkActor>::New();
    actor->SetMapper(mapper);
    actor->GetProperty()->SetColor(0.31, 0.77, 1.0);
    actor->GetProperty()->SetLineWidth(4.0);
    return actor;
}
}

struct VtkHeightMapWidget::Impl
{
    struct VtkWindowSession
    {
        vtkSmartPointer<vtkStructuredGrid> structuredGrid;
        vtkSmartPointer<vtkDataSetSurfaceFilter> surfaceFilter;
        vtkSmartPointer<vtkPolyDataNormals> normals;
        vtkSmartPointer<vtkLookupTable> lookupTable;
        vtkSmartPointer<vtkPolyDataMapper> mapper;
        vtkSmartPointer<vtkActor> heightActor;
        vtkSmartPointer<vtkAxesActor> axesActor;
        vtkSmartPointer<vtkOrientationMarkerWidget> orientationWidget;
        vtkSmartPointer<vtkActor> markerActor;
        vtkSmartPointer<vtkActor> roiActor;
        vtkSmartPointer<vtkActor> selectedContourActor;
        vtkSmartPointer<vtkRenderer> renderer;
        vtkSmartPointer<vtkXOpenGLRenderWindow> renderWindow;
        vtkSmartPointer<vtkXRenderWindowInteractor> interactor;
        vtkSmartPointer<vtkInteractorStyleTrackballCamera> style;
        vtkSmartPointer<vtkCellPicker> picker;
        vtkSmartPointer<vtkCallbackCommand> leftPressCallback;
        vtkSmartPointer<vtkCallbackCommand> pickCallback;
        vtkSmartPointer<vtkCallbackCommand> exitCallback;
        vtkSmartPointer<vtkCallbackCommand> renderWindowDeleteCallback;
        QPointer<QTimer> eventTimer;
        QPoint lastLeftPressPos;
        bool closeRequested = false;
        int closePollCount = 0;
    };

    QLabel *previewLabel = nullptr;
    QLabel *infoLabel = nullptr;
    QPushButton *openButton = nullptr;
    ProcessResult result;
    std::function<void(const QPoint &)> onPointPicked;
    std::unique_ptr<VtkWindowSession> session;
};

namespace
{
void updateMarkerActor(vtkActor *markerActor, const ProcessResult &result, const cv::Mat &grayImage, double heightScale)
{
    if (markerActor == nullptr) {
        return;
    }

    if (!result.selection.hasActivePoint) {
        markerActor->VisibilityOff();
        return;
    }

    const int x = result.selection.activePoint.x();
    const int y = result.selection.activePoint.y();
    if (x < 0 || y < 0 || x >= grayImage.cols || y >= grayImage.rows) {
        markerActor->VisibilityOff();
        return;
    }

    const double centerX = static_cast<double>(grayImage.cols - 1) * 0.5;
    const double centerY = static_cast<double>(grayImage.rows - 1) * 0.5;
    const double z = static_cast<double>(grayImage.at<uchar>(y, x)) * heightScale + 4.0;
    markerActor->SetPosition(static_cast<double>(x) - centerX, centerY - static_cast<double>(y), z);
    markerActor->VisibilityOn();
}

void replaceActor(vtkRenderer *renderer,
                  vtkSmartPointer<vtkActor> &currentActor,
                  vtkSmartPointer<vtkActor> nextActor)
{
    if (renderer == nullptr) {
        currentActor = nextActor;
        return;
    }

    if (currentActor != nullptr) {
        renderer->RemoveActor(currentActor);
    }
    currentActor = nextActor;
    if (currentActor != nullptr) {
        renderer->AddActor(currentActor);
    }
}

void updateOrientationWidget(vtkOrientationMarkerWidget *orientationWidget, bool visible)
{
    if (orientationWidget == nullptr) {
        return;
    }

    orientationWidget->SetEnabled(visible ? 1 : 0);
    if (visible) {
        orientationWidget->InteractiveOff();
    }
}

bool isRenderWindowMapped(vtkXOpenGLRenderWindow *renderWindow)
{
    if (renderWindow == nullptr) {
        return false;
    }

    Display *display = renderWindow->GetDisplayId();
    const Window windowId = renderWindow->GetWindowId();
    if (display == nullptr || windowId == 0) {
        return false;
    }

    XWindowAttributes attributes;
    if (XGetWindowAttributes(display, windowId, &attributes) == 0) {
        return false;
    }

    return attributes.map_state == IsViewable;
}

QString mapStateToString(int mapState)
{
    switch (mapState) {
    case IsUnmapped:
        return QStringLiteral("IsUnmapped");
    case IsUnviewable:
        return QStringLiteral("IsUnviewable");
    case IsViewable:
        return QStringLiteral("IsViewable");
    default:
        return QStringLiteral("Unknown(%1)").arg(mapState);
    }
}

QString describeRenderWindowState(vtkXOpenGLRenderWindow *renderWindow)
{
    if (renderWindow == nullptr) {
        return QStringLiteral("renderWindow=null");
    }

    Display *display = renderWindow->GetDisplayId();
    const Window windowId = renderWindow->GetWindowId();
    if (display == nullptr || windowId == 0) {
        return QStringLiteral("display=%1 windowId=%2")
            .arg(display != nullptr ? QStringLiteral("set") : QStringLiteral("null"))
            .arg(static_cast<qulonglong>(windowId));
    }

    XWindowAttributes attributes;
    if (XGetWindowAttributes(display, windowId, &attributes) == 0) {
        return QStringLiteral("display=set windowId=%1 XGetWindowAttributes=failed")
            .arg(static_cast<qulonglong>(windowId));
    }

    return QStringLiteral("display=set windowId=%1 map_state=%2")
        .arg(static_cast<qulonglong>(windowId))
        .arg(mapStateToString(attributes.map_state));
}
}

VtkHeightMapWidget::VtkHeightMapWidget(QWidget *parent)
    : QWidget(parent)
    , m_impl(std::make_unique<Impl>())
{
    auto *layout = new QVBoxLayout(this);
    layout->setContentsMargins(0, 0, 0, 0);
    layout->setSpacing(8);

    m_impl->previewLabel = new QLabel(QStringLiteral("3D 高度图预览"), this);
    m_impl->previewLabel->setAlignment(Qt::AlignCenter);
    m_impl->previewLabel->setMinimumSize(320, 220);
    m_impl->previewLabel->setStyleSheet(QStringLiteral("border: 1px solid #999999; background: #1a1a2e; color: #cccccc;"));

    m_impl->infoLabel = new QLabel(QStringLiteral("打开 3D 视图后可在窗口中旋转、缩放和拾取坐标"), this);
    m_impl->infoLabel->setWordWrap(true);

    m_impl->openButton = new QPushButton(QStringLiteral("打开3D视图"), this);
    connect(m_impl->openButton, &QPushButton::clicked, this, [this]() {
        openVtkWindow();
    });

    layout->addWidget(m_impl->previewLabel, 1);
    layout->addWidget(m_impl->infoLabel);
    layout->addWidget(m_impl->openButton);

    setMinimumSize(320, 280);
}

VtkHeightMapWidget::~VtkHeightMapWidget()
{
    cleanupVtkWindow();
}

void VtkHeightMapWidget::setResult(const ProcessResult &result)
{
    const ProcessResult previous = m_impl->result;
    m_impl->result = result;

    if (!result.isValid()) {
        resetScene();
        return;
    }

    cv::Mat previewMat = result.parameters.showPseudoColor && !result.images.pseudoColorImage.empty()
        ? result.images.pseudoColorImage.clone()
        : result.images.contourOverlay.clone();

    if (previewMat.empty()) {
        previewMat = result.images.sourceColor.clone();
    }

    QImage previewImage = CvQtUtils::matToQImage(previewMat);
    m_impl->previewLabel->setText(QString());
    m_impl->previewLabel->setPixmap(QPixmap::fromImage(previewImage).scaled(
        m_impl->previewLabel->size(), Qt::KeepAspectRatio, Qt::SmoothTransformation));

    QString pointText = QStringLiteral("未选择");
    if (result.selection.hasActivePoint) {
        pointText = QStringLiteral("(%1,%2)")
                        .arg(result.selection.activePoint.x())
                        .arg(result.selection.activePoint.y());
    }
    m_impl->infoLabel->setText(QStringLiteral("尺寸: %1 x %2  | 轮廓: %3  | ROI: %4  | 点: %5  | 选中: %6")
                                   .arg(result.summary.imageSize.width())
                                   .arg(result.summary.imageSize.height())
                                   .arg(result.summary.contourCount)
                                   .arg(result.selection.roiApplied ? QStringLiteral("已启用") : QStringLiteral("未启用"))
                                   .arg(pointText)
                                   .arg(result.selection.selectedContourId >= 0 ? QString::number(result.selection.selectedContourId) : QStringLiteral("无")));

    if (m_impl->session != nullptr) {
        const bool needsRebuild = previous.summary.imageSize != result.summary.imageSize
            || !qFuzzyCompare(previous.parameters.heightScale + 1.0, result.parameters.heightScale + 1.0)
            || previous.parameters.showPseudoColor != result.parameters.showPseudoColor;

        if (needsRebuild) {
            qDebug() << "[vtk] setResult requests rebuild, closing existing 3D session";
            cleanupVtkWindow();
            return;
        }

        auto &session = *m_impl->session;
        updateOrientationWidget(session.orientationWidget, result.parameters.showAxes);
        if (session.mapper != nullptr) {
            if (result.parameters.showPseudoColor) {
                session.mapper->ScalarVisibilityOn();
            } else {
                session.mapper->ScalarVisibilityOff();
            }
        }
        if (session.heightActor != nullptr && !result.parameters.showPseudoColor) {
            session.heightActor->GetProperty()->SetColor(0.7, 0.78, 0.86);
        }

        const cv::Mat grayImage = normalizeGrayImage(result.images.grayImage);
        updateMarkerActor(session.markerActor, result, grayImage, result.parameters.heightScale);
        replaceActor(session.renderer,
                     session.roiActor,
                     createRoiActor(result.selection.roiRect, grayImage, result.parameters.heightScale));
        replaceActor(session.renderer,
                     session.selectedContourActor,
                     createSelectedContourActor(result.findContourById(result.selection.selectedContourId),
                                                grayImage,
                                                result.parameters.heightScale));
        if (session.renderWindow != nullptr) {
            session.renderWindow->Render();
        }
    }
}

void VtkHeightMapWidget::resetScene()
{
    m_impl->result = {};
    m_impl->previewLabel->setPixmap(QPixmap());
    m_impl->previewLabel->setText(QStringLiteral("3D 高度图预览"));
    m_impl->infoLabel->setText(QStringLiteral("打开 3D 视图后可在窗口中旋转、缩放和拾取坐标"));
    cleanupVtkWindow();
}

void VtkHeightMapWidget::openVtkWindow()
{
    if (!m_impl->result.isValid()) {
        return;
    }

    qDebug() << "[vtk] openVtkWindow begin";
    cleanupVtkWindow();
    m_impl->session = std::make_unique<Impl::VtkWindowSession>();
    auto &session = *m_impl->session;

    const cv::Mat grayImage = normalizeGrayImage(m_impl->result.images.grayImage);
    session.structuredGrid = createStructuredGrid(grayImage, m_impl->result.parameters.heightScale);

    session.surfaceFilter = vtkSmartPointer<vtkDataSetSurfaceFilter>::New();
    session.surfaceFilter->SetInputData(session.structuredGrid);

    session.normals = vtkSmartPointer<vtkPolyDataNormals>::New();
    session.normals->SetInputConnection(session.surfaceFilter->GetOutputPort());
    session.normals->SetFeatureAngle(60.0);
    session.normals->SplittingOff();
    session.normals->ConsistencyOn();

    session.lookupTable = vtkSmartPointer<vtkLookupTable>::New();
    session.lookupTable->SetNumberOfTableValues(256);
    session.lookupTable->SetHueRange(0.67, 0.0);
    session.lookupTable->SetSaturationRange(0.85, 0.95);
    session.lookupTable->SetValueRange(0.35, 1.0);
    session.lookupTable->Build();

    session.mapper = vtkSmartPointer<vtkPolyDataMapper>::New();
    session.mapper->SetInputConnection(session.normals->GetOutputPort());
    session.mapper->SetLookupTable(session.lookupTable);
    session.mapper->SetScalarRange(0.0, 255.0);
    session.mapper->ScalarVisibilityOn();

    session.heightActor = vtkSmartPointer<vtkActor>::New();
    session.heightActor->SetMapper(session.mapper);
    session.heightActor->GetProperty()->SetInterpolationToPhong();
    if (!m_impl->result.parameters.showPseudoColor) {
        session.heightActor->GetProperty()->SetColor(0.7, 0.78, 0.86);
        session.mapper->ScalarVisibilityOff();
    }

    session.axesActor = vtkSmartPointer<vtkAxesActor>::New();
    session.axesActor->SetTotalLength(1.0, 1.0, 1.0);
    session.axesActor->SetShaftTypeToCylinder();
    session.axesActor->SetCylinderRadius(0.04);
    session.axesActor->SetConeRadius(0.12);
    session.axesActor->SetSphereRadius(0.12);
    session.axesActor->GetXAxisCaptionActor2D()->SetWidth(0.12);
    session.axesActor->GetYAxisCaptionActor2D()->SetWidth(0.12);
    session.axesActor->GetZAxisCaptionActor2D()->SetWidth(0.12);

    session.markerActor = createMarkerActor();
    session.renderer = vtkSmartPointer<vtkRenderer>::New();
    session.renderer->AddActor(session.heightActor);
    session.renderer->AddActor(session.markerActor);

    session.roiActor = createRoiActor(m_impl->result.selection.roiRect, grayImage, m_impl->result.parameters.heightScale);
    if (session.roiActor != nullptr) {
        session.renderer->AddActor(session.roiActor);
    }
    session.selectedContourActor = createSelectedContourActor(m_impl->result.findContourById(m_impl->result.selection.selectedContourId),
                                                              grayImage,
                                                              m_impl->result.parameters.heightScale);
    if (session.selectedContourActor != nullptr) {
        session.renderer->AddActor(session.selectedContourActor);
    }

    session.renderer->SetBackground(0.15, 0.2, 0.28);
    session.renderer->ResetCamera();

    session.renderWindow = vtkSmartPointer<vtkXOpenGLRenderWindow>::New();
    session.renderWindow->SetWindowName("2D/3D Analysis Workstation - 3D View");
    session.renderWindow->SetSize(960, 720);
    session.renderWindow->SetShowWindow(true);
    session.renderWindow->AddRenderer(session.renderer);

    session.interactor = vtkSmartPointer<vtkXRenderWindowInteractor>::New();
    session.interactor->SetRenderWindow(session.renderWindow);
    session.style = vtkSmartPointer<vtkInteractorStyleTrackballCamera>::New();
    session.interactor->SetInteractorStyle(session.style);
    session.orientationWidget = vtkSmartPointer<vtkOrientationMarkerWidget>::New();
    session.orientationWidget->SetOrientationMarker(session.axesActor);
    session.orientationWidget->SetInteractor(session.interactor);
    session.orientationWidget->SetViewport(0.0, 0.0, 0.18, 0.18);
    session.orientationWidget->SetOutlineColor(0.85, 0.85, 0.85);
    session.orientationWidget->InteractiveOff();

    session.picker = vtkSmartPointer<vtkCellPicker>::New();
    session.picker->SetTolerance(0.005);
    session.interactor->SetPicker(session.picker);

    session.leftPressCallback = vtkSmartPointer<vtkCallbackCommand>::New();
    session.leftPressCallback->SetClientData(this);
    session.leftPressCallback->SetCallback([](vtkObject *caller, unsigned long, void *clientData, void *) {
        auto *self = static_cast<VtkHeightMapWidget *>(clientData);
        auto *interactor = vtkRenderWindowInteractor::SafeDownCast(caller);
        if (self == nullptr || interactor == nullptr || self->m_impl->session == nullptr) {
            return;
        }

        int eventPosition[2] = {0, 0};
        interactor->GetEventPosition(eventPosition);
        self->m_impl->session->lastLeftPressPos = QPoint(eventPosition[0], eventPosition[1]);
    });
    session.interactor->AddObserver(vtkCommand::LeftButtonPressEvent, session.leftPressCallback);

    session.pickCallback = vtkSmartPointer<vtkCallbackCommand>::New();
    session.pickCallback->SetClientData(this);
    session.pickCallback->SetCallback([](vtkObject *caller, unsigned long, void *clientData, void *) {
        auto *self = static_cast<VtkHeightMapWidget *>(clientData);
        auto *interactor = vtkRenderWindowInteractor::SafeDownCast(caller);
        if (self == nullptr || interactor == nullptr || self->m_impl->session == nullptr) {
            return;
        }

        int eventPosition[2] = {0, 0};
        interactor->GetEventPosition(eventPosition);
        auto &session = *self->m_impl->session;
        const QPoint releasePos(eventPosition[0], eventPosition[1]);
        if ((releasePos - session.lastLeftPressPos).manhattanLength() > 4) {
            return;
        }

        if (!session.picker->Pick(static_cast<double>(eventPosition[0]),
                                  static_cast<double>(eventPosition[1]),
                                  0.0,
                                  session.renderer)) {
            return;
        }

        double picked[3] = {0.0, 0.0, 0.0};
        session.picker->GetPickPosition(picked);

        const int width = self->m_impl->result.summary.imageSize.width();
        const int height = self->m_impl->result.summary.imageSize.height();
        const double centerX = static_cast<double>(width - 1) * 0.5;
        const double centerY = static_cast<double>(height - 1) * 0.5;
        const int col = std::clamp(static_cast<int>(std::lround(picked[0] + centerX)), 0, width - 1);
        const int row = std::clamp(static_cast<int>(std::lround(centerY - picked[1])), 0, height - 1);

        if (self->m_impl->onPointPicked) {
            const QPoint imagePoint(col, row);
            QTimer::singleShot(0, self, [self, imagePoint]() {
                if (self->m_impl->onPointPicked) {
                    self->m_impl->onPointPicked(imagePoint);
                }
            });
        }
    });
    session.interactor->AddObserver(vtkCommand::LeftButtonReleaseEvent, session.pickCallback);

    session.exitCallback = vtkSmartPointer<vtkCallbackCommand>::New();
    session.exitCallback->SetClientData(this);
    session.exitCallback->SetCallback([](vtkObject *, unsigned long, void *clientData, void *) {
        auto *self = static_cast<VtkHeightMapWidget *>(clientData);
        if (self != nullptr && self->m_impl->session != nullptr) {
            qDebug() << "[vtk] ExitEvent received";
            auto &session = *self->m_impl->session;
            if (!session.closeRequested) {
                session.closeRequested = true;
                session.closePollCount = 0;
                qDebug() << "[vtk] close requested:" << "ExitEvent" << describeRenderWindowState(session.renderWindow);
                if (session.interactor != nullptr) {
                    session.interactor->SetDone(true);
                }
                if (session.renderWindow != nullptr) {
                    session.renderWindow->SetShowWindow(false);
                }
            }
        }
    });
    session.interactor->AddObserver(vtkCommand::ExitEvent, session.exitCallback);

    session.renderWindowDeleteCallback = vtkSmartPointer<vtkCallbackCommand>::New();
    session.renderWindowDeleteCallback->SetClientData(this);
    session.renderWindowDeleteCallback->SetCallback([](vtkObject *, unsigned long, void *clientData, void *) {
        auto *self = static_cast<VtkHeightMapWidget *>(clientData);
        if (self != nullptr && self->m_impl->session != nullptr) {
            qDebug() << "[vtk] RenderWindow DeleteEvent received";
            auto &session = *self->m_impl->session;
            if (!session.closeRequested) {
                session.closeRequested = true;
                session.closePollCount = 0;
                qDebug() << "[vtk] close requested:" << "DeleteEvent" << describeRenderWindowState(session.renderWindow);
                if (session.interactor != nullptr) {
                    session.interactor->SetDone(true);
                }
                if (session.renderWindow != nullptr) {
                    session.renderWindow->SetShowWindow(false);
                }
            }
        }
    });
    session.renderWindow->AddObserver(vtkCommand::DeleteEvent, session.renderWindowDeleteCallback);

    session.interactor->Initialize();
    updateOrientationWidget(session.orientationWidget, m_impl->result.parameters.showAxes);
    session.renderWindow->Render();
    qDebug() << "[vtk] openVtkWindow initialized:" << describeRenderWindowState(session.renderWindow);

    updateMarkerActor(session.markerActor, m_impl->result, grayImage, m_impl->result.parameters.heightScale);

    session.eventTimer = new QTimer(this);
    session.eventTimer->setInterval(16);
    connect(session.eventTimer, &QTimer::timeout, this, [this]() {
        if (m_impl->session == nullptr || m_impl->session->interactor == nullptr || m_impl->session->renderWindow == nullptr) {
            return;
        }

        auto &session = *m_impl->session;
        const bool done = session.interactor->GetDone();
        const bool mapped = isRenderWindowMapped(session.renderWindow);

        if (session.closeRequested) {
            ++session.closePollCount;
            if (!mapped || session.closePollCount >= 8) {
                qDebug() << "[vtk] timer final cleanup after close request:"
                         << "done=" << done
                         << "mapped=" << mapped
                         << "polls=" << session.closePollCount
                         << describeRenderWindowState(session.renderWindow);
                cleanupVtkWindow();
                return;
            }

            if (session.closePollCount == 1 || session.closePollCount == 4) {
                qDebug() << "[vtk] waiting for window to unmap:"
                         << "done=" << done
                         << "mapped=" << mapped
                         << "polls=" << session.closePollCount
                         << describeRenderWindowState(session.renderWindow);
                session.renderWindow->SetShowWindow(false);
            }
            return;
        }

        if (!mapped) {
            qDebug() << "[vtk] timer cleanup trigger without explicit close request:"
                     << "done=" << done
                     << "mapped=" << mapped
                     << describeRenderWindowState(session.renderWindow);
            cleanupVtkWindow();
            return;
        }

        session.interactor->ProcessEvents();
        session.renderWindow->Render();
    });
    session.eventTimer->start();
    qDebug() << "[vtk] event timer started";
}

void VtkHeightMapWidget::setOnPointPicked(std::function<void(const QPoint &)> callback)
{
    m_impl->onPointPicked = std::move(callback);
}

void VtkHeightMapWidget::resizeEvent(QResizeEvent *event)
{
    QWidget::resizeEvent(event);
    if (!m_impl->result.isValid()) {
        return;
    }
    setResult(m_impl->result);
}

void VtkHeightMapWidget::cleanupVtkWindow()
{
    if (m_impl->session == nullptr) {
        return;
    }

    auto session = std::move(m_impl->session);
    qDebug() << "[vtk] cleanupVtkWindow begin:" << describeRenderWindowState(session->renderWindow);
    if (session->eventTimer != nullptr) {
        session->eventTimer->stop();
        session->eventTimer->deleteLater();
        session->eventTimer = nullptr;
    }

    if (session->orientationWidget != nullptr) {
        session->orientationWidget->SetEnabled(0);
        session->orientationWidget->SetInteractor(nullptr);
        session->orientationWidget->SetOrientationMarker(nullptr);
    }

    if (session->interactor != nullptr) {
        session->interactor->Disable();
        session->interactor->TerminateApp();
        session->interactor->SetRenderWindow(nullptr);
    }

    if (session->renderWindow != nullptr) {
        session->renderWindow->SetShowWindow(false);
        session->renderWindow->Finalize();
    }
    qDebug() << "[vtk] cleanupVtkWindow end";
}
