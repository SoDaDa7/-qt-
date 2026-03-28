#include "VtkHeightMapWidget.h"

#include <QLabel>
#include <QPixmap>
#include <QResizeEvent>
#include <QTimer>
#include <QVBoxLayout>

#include <opencv2/imgproc.hpp>

#include <vtkActor.h>
#include <vtkAxesActor.h>
#include <vtkCamera.h>
#include <vtkDataSetSurfaceFilter.h>
#include <vtkFloatArray.h>
#include <vtkInteractorStyleTrackballCamera.h>

// 显式引用 vtkInteractionStyle 工厂，消除 "Link to vtkInteractionStyle" 警告。
// 该警告仅在运行时出现，不影响功能，但以下 include 可以静默它。
#include <vtkAutoInit.h>
VTK_MODULE_INIT(vtkInteractionStyle)
#include <vtkLookupTable.h>
#include <vtkNew.h>
#include <vtkPointData.h>
#include <vtkPoints.h>
#include <vtkPolyDataMapper.h>
#include <vtkPolyDataNormals.h>
#include <vtkProperty.h>
#include <vtkRenderWindow.h>
#include <vtkRenderWindowInteractor.h>
#include <vtkRenderer.h>
#include <vtkSmartPointer.h>
#include <vtkStructuredGrid.h>

namespace
{
constexpr int kMaxSampleSize = 256;
constexpr double kHeightScale = 0.35;

// 将输入图像标准化为 8 位单通道灰度图，避免后续 VTK 管线处理异常。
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
        cv::Mat convertedImage;
        grayImage.convertTo(convertedImage, CV_8U);
        grayImage = convertedImage;
    }

    const int maxEdge = std::max(grayImage.cols, grayImage.rows);
    if (maxEdge > kMaxSampleSize) {
        const double scale = static_cast<double>(kMaxSampleSize) / static_cast<double>(maxEdge);
        cv::Mat resizedImage;
        cv::resize(grayImage, resizedImage, cv::Size(), scale, scale, cv::INTER_AREA);
        grayImage = resizedImage;
    }

    return grayImage;
}

// 将灰度图转换为带高度信息的结构化网格，后续可直接抽取外表面。
vtkSmartPointer<vtkStructuredGrid> createStructuredGrid(const cv::Mat &grayImage)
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
            const double heightValue = static_cast<double>(rowPtr[col]) * kHeightScale;
            const double x = static_cast<double>(col) - centerX;
            const double y = centerY - static_cast<double>(row);

            points->SetPoint(pointId, x, y, heightValue);
            scalars->SetValue(pointId, static_cast<float>(rowPtr[col]));
        }
    }

    structuredGrid->SetDimensions(width, height, 1);
    structuredGrid->SetPoints(points);
    structuredGrid->GetPointData()->SetScalars(scalars);
    return structuredGrid;
}
} // namespace

struct VtkHeightMapWidget::Impl
{
    QLabel *previewLabel = nullptr;
    cv::Mat grayImage;
};

VtkHeightMapWidget::VtkHeightMapWidget(QWidget *parent)
    : QWidget(parent)
    , m_impl(std::make_unique<Impl>())
{
    // 当前系统缺少 QVTKRenderWindowInteractor 头文件且离屏渲染截图会段错误，
    // 因此使用 QLabel 占位提示，点击按钮后弹出一个独立的 VTK 渲染窗口进行 3D 交互。
    auto *layout = new QVBoxLayout(this);
    layout->setContentsMargins(0, 0, 0, 0);

    m_impl->previewLabel = new QLabel(QStringLiteral("VTK 3D 高度图（加载图片后点击\"打开3D视图\"按钮查看）"), this);
    m_impl->previewLabel->setAlignment(Qt::AlignCenter);
    m_impl->previewLabel->setMinimumSize(320, 200);
    m_impl->previewLabel->setStyleSheet(QStringLiteral("border: 1px solid #999999; background: #1a1a2e; color: #cccccc;"));
    layout->addWidget(m_impl->previewLabel);

    setMinimumSize(320, 200);
}

VtkHeightMapWidget::~VtkHeightMapWidget() = default;

void VtkHeightMapWidget::setHeightMap(const cv::Mat &grayImage)
{
    // 保存标准化后的灰度图数据，用于后续弹出独立 VTK 窗口时使用。
    m_impl->grayImage = normalizeGrayImage(grayImage);
    if (m_impl->grayImage.empty()) {
        resetScene();
        return;
    }

    // 在占位标签上显示灰度图缩略图，提供视觉反馈。
    cv::Mat display;
    m_impl->grayImage.copyTo(display);
    QImage qimg(display.data, display.cols, display.rows,
                static_cast<qsizetype>(display.step),
                QImage::Format_Grayscale8);
    QImage copy = qimg.copy();
    m_impl->previewLabel->setText(QString());
    m_impl->previewLabel->setPixmap(
        QPixmap::fromImage(copy).scaled(m_impl->previewLabel->size(), Qt::KeepAspectRatio, Qt::SmoothTransformation));
}

void VtkHeightMapWidget::resetScene()
{
    // 清空数据并恢复默认提示。
    m_impl->grayImage.release();
    m_impl->previewLabel->setPixmap(QPixmap());
    m_impl->previewLabel->setText(QStringLiteral("VTK 3D 高度图（加载图片后点击\"打开3D视图\"按钮查看）"));
}

void VtkHeightMapWidget::resizeEvent(QResizeEvent *event)
{
    QWidget::resizeEvent(event);

    // 窗口大小变化时重新缩放占位图。
    if (!m_impl->grayImage.empty()) {
        setHeightMap(m_impl->grayImage);
    }
}

void VtkHeightMapWidget::openVtkWindow()
{
    // 如果没有加载图片，跳过。
    if (m_impl->grayImage.empty()) {
        return;
    }

    // 创建完整的 VTK 渲染管线并弹出一个独立的交互式 3D 窗口。
    auto structuredGrid = createStructuredGrid(m_impl->grayImage);

    vtkNew<vtkDataSetSurfaceFilter> surfaceFilter;
    surfaceFilter->SetInputData(structuredGrid);

    vtkNew<vtkPolyDataNormals> normals;
    normals->SetInputConnection(surfaceFilter->GetOutputPort());
    normals->SetFeatureAngle(60.0);
    normals->SplittingOff();
    normals->ConsistencyOn();
    normals->Update();

    vtkNew<vtkLookupTable> lookupTable;
    lookupTable->SetNumberOfTableValues(256);
    lookupTable->SetHueRange(0.67, 0.0);      // 蓝→红 渐变
    lookupTable->SetSaturationRange(0.85, 0.95);
    lookupTable->SetValueRange(0.30, 1.00);
    lookupTable->Build();

    vtkNew<vtkPolyDataMapper> mapper;
    mapper->SetInputConnection(normals->GetOutputPort());
    mapper->SetLookupTable(lookupTable);
    mapper->SetScalarRange(0.0, 255.0);
    mapper->ScalarVisibilityOn();

    vtkNew<vtkActor> heightActor;
    heightActor->SetMapper(mapper);
    heightActor->GetProperty()->SetInterpolationToPhong();
    heightActor->GetProperty()->SetAmbient(0.15);
    heightActor->GetProperty()->SetDiffuse(0.85);

    // 添加坐标轴。
    double bounds[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    heightActor->GetBounds(bounds);

    vtkNew<vtkAxesActor> axesActor;
    axesActor->SetPosition(bounds[0], bounds[2], 0.0);
    axesActor->SetTotalLength(
        std::max(12.0, (bounds[1] - bounds[0]) * 0.18),
        std::max(12.0, (bounds[3] - bounds[2]) * 0.18),
        std::max(12.0, std::max(bounds[5], 30.0) * 0.35));
    axesActor->SetShaftTypeToCylinder();

    vtkNew<vtkRenderer> renderer;
    renderer->AddActor(heightActor);
    renderer->AddActor(axesActor);
    renderer->SetBackground(0.12, 0.16, 0.20);
    renderer->ResetCamera();

    // 设置初始相机角度，提供良好的 3D 透视效果。
    vtkCamera *camera = renderer->GetActiveCamera();
    if (camera) {
        camera->Azimuth(-35.0);
        camera->Elevation(45.0);
        camera->Dolly(1.15);
    }
    renderer->ResetCameraClippingRange();

    // 创建独立的 VTK 渲染窗口（使用真实显示，非离屏）。
    vtkNew<vtkRenderWindow> renderWindow;
    renderWindow->SetWindowName("VTK 3D Height Map");
    renderWindow->SetSize(1024, 768);
    renderWindow->AddRenderer(renderer);

    // 创建交互器，支持鼠标旋转、缩放、平移。
    vtkNew<vtkRenderWindowInteractor> interactor;
    interactor->SetRenderWindow(renderWindow);

    // 使用 Trackball 相机交互风格，符合主流 3D 软件操作习惯。
    vtkNew<vtkInteractorStyleTrackballCamera> style;
    interactor->SetInteractorStyle(style);

    // 启动渲染。使用非阻塞方式，避免冻结 Qt 主窗口。
    renderWindow->Render();
    interactor->Initialize();

    // 用定时器驱动 VTK 事件循环，不阻塞 Qt。
    vtkRenderWindowInteractor *interactorPtr = interactor.Get();
    auto *timer = new QTimer();
    QObject::connect(timer, &QTimer::timeout, [interactorPtr, timer]() {
        if (!interactorPtr->GetEnabled()) {
            timer->stop();
            timer->deleteLater();
            return;
        }
        interactorPtr->ProcessEvents();
    });
    timer->start(30); // ~33fps 刷新 VTK 事件
}
