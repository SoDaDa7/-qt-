#include "VtkHeightMapWidget.h"

#include <QImage>
#include <QLabel>
#include <QPixmap>
#include <QResizeEvent>
#include <QVBoxLayout>

#include <opencv2/imgproc.hpp>

#include <vtkActor.h>
#include <vtkAxesActor.h>
#include <vtkCamera.h>
#include <vtkDataSetSurfaceFilter.h>
#include <vtkFloatArray.h>
#include <vtkImageData.h>
#include <vtkLookupTable.h>
#include <vtkNew.h>
#include <vtkPointData.h>
#include <vtkPoints.h>
#include <vtkPolyDataMapper.h>
#include <vtkPolyDataNormals.h>
#include <vtkProperty.h>
#include <vtkRenderWindow.h>
#include <vtkRenderer.h>
#include <vtkSmartPointer.h>
#include <vtkStructuredGrid.h>
#include <vtkUnsignedCharArray.h>
#include <vtkRendererSource.h>

namespace
{
constexpr int kPreviewMinWidth = 320;
constexpr int kPreviewMinHeight = 240;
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

// 将 VTK 的 RGBA 图像复制为 Qt 图像，并做一次垂直翻转以匹配 Qt 坐标系。
QImage vtkImageToQImage(vtkImageData *vtkImage)
{
    if (vtkImage == nullptr) {
        return {};
    }

    int dimensions[3] = {0, 0, 0};
    vtkImage->GetDimensions(dimensions);
    if (dimensions[0] <= 0 || dimensions[1] <= 0) {
        return {};
    }

    auto *pixelData = vtkUnsignedCharArray::SafeDownCast(vtkImage->GetPointData()->GetScalars());
    if (pixelData == nullptr) {
        return {};
    }

    const int components = pixelData->GetNumberOfComponents();

    // vtkRendererSource 默认输出 RGB (3通道)，vtkWindowToImageFilter 输出 RGBA (4通道)。
    if (components == 3) {
        QImage image(
            pixelData->GetPointer(0),
            dimensions[0],
            dimensions[1],
            static_cast<qsizetype>(dimensions[0]) * 3,
            QImage::Format_RGB888);
        return image.copy().mirrored(false, true);
    }

    if (components >= 4) {
        QImage image(
            pixelData->GetPointer(0),
            dimensions[0],
            dimensions[1],
            QImage::Format_RGBA8888);
        return image.copy().mirrored(false, true);
    }

    // 不支持的像素格式。
    return {};
}
}

struct VtkHeightMapWidget::Impl
{
    QLabel *previewLabel = nullptr;
    cv::Mat grayImage;
    vtkSmartPointer<vtkRenderer> renderer;
    vtkSmartPointer<vtkRenderWindow> renderWindow;
    vtkSmartPointer<vtkActor> heightActor;
    vtkSmartPointer<vtkAxesActor> axesActor;
    vtkSmartPointer<vtkRendererSource> rendererSource;
};

VtkHeightMapWidget::VtkHeightMapWidget(QWidget *parent)
    : QWidget(parent)
    , m_impl(std::make_unique<Impl>())
{
    // 当前系统缺少 QVTKRenderWindowInteractor 头文件，因此这里先用 Qt 标签承载 VTK 离屏渲染结果。
    auto *layout = new QVBoxLayout(this);
    layout->setContentsMargins(0, 0, 0, 0);

    m_impl->previewLabel = new QLabel(QStringLiteral("VTK Qt 集成头文件缺失，当前使用离屏渲染预览"), this);
    m_impl->previewLabel->setAlignment(Qt::AlignCenter);
    m_impl->previewLabel->setMinimumSize(kPreviewMinWidth, kPreviewMinHeight);
    m_impl->previewLabel->setStyleSheet(QStringLiteral("border: 1px solid #999999; background: #111111; color: #dddddd;"));
    layout->addWidget(m_impl->previewLabel);

    // 初始化 VTK 渲染器与窗口，后续 setHeightMap 会向场景内注入真实高度图 Actor。
    m_impl->renderer = vtkSmartPointer<vtkRenderer>::New();
    m_impl->renderer->SetBackground(0.12, 0.16, 0.20);

    m_impl->renderWindow = vtkSmartPointer<vtkRenderWindow>::New();
    m_impl->renderWindow->SetOffScreenRendering(1);
    m_impl->renderWindow->AddRenderer(m_impl->renderer);

    // 使用 vtkRendererSource 替代 vtkWindowToImageFilter，后者在离屏渲染下会段错误。
    m_impl->rendererSource = vtkSmartPointer<vtkRendererSource>::New();
    m_impl->rendererSource->SetInput(m_impl->renderer);
    m_impl->rendererSource->WholeWindowOff();

    setMinimumSize(kPreviewMinWidth, kPreviewMinHeight);
}

VtkHeightMapWidget::~VtkHeightMapWidget() = default;

void VtkHeightMapWidget::setHeightMap(const cv::Mat &grayImage)
{
    // 输入为空时直接回退到初始状态。
    m_impl->grayImage = normalizeGrayImage(grayImage);
    if (m_impl->grayImage.empty()) {
        resetScene();
        return;
    }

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
    lookupTable->SetHueRange(0.67, 0.0);
    lookupTable->SetSaturationRange(0.85, 0.95);
    lookupTable->SetValueRange(0.30, 1.00);
    lookupTable->Build();

    vtkNew<vtkPolyDataMapper> mapper;
    mapper->SetInputConnection(normals->GetOutputPort());
    mapper->SetLookupTable(lookupTable);
    mapper->SetScalarRange(0.0, 255.0);
    mapper->ScalarVisibilityOn();

    m_impl->renderer->RemoveAllViewProps();

    m_impl->heightActor = vtkSmartPointer<vtkActor>::New();
    m_impl->heightActor->SetMapper(mapper);
    m_impl->heightActor->GetProperty()->SetInterpolationToPhong();
    m_impl->heightActor->GetProperty()->SetAmbient(0.15);
    m_impl->heightActor->GetProperty()->SetDiffuse(0.85);
    m_impl->renderer->AddActor(m_impl->heightActor);

    // 在高度图左下角添加坐标轴辅助观察空间方向。
    double bounds[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    m_impl->heightActor->GetBounds(bounds);

    m_impl->axesActor = vtkSmartPointer<vtkAxesActor>::New();
    m_impl->axesActor->SetPosition(bounds[0], bounds[2], 0.0);
    m_impl->axesActor->SetTotalLength(
        std::max(12.0, (bounds[1] - bounds[0]) * 0.18),
        std::max(12.0, (bounds[3] - bounds[2]) * 0.18),
        std::max(12.0, std::max(bounds[5], 30.0) * 0.35));
    m_impl->axesActor->SetShaftTypeToCylinder();
    m_impl->renderer->AddActor(m_impl->axesActor);

    m_impl->renderer->ResetCamera();
    vtkCamera *camera = m_impl->renderer->GetActiveCamera();
    if (camera != nullptr) {
        camera->Azimuth(-35.0);
        camera->Elevation(45.0);
        camera->Dolly(1.15);
    }
    m_impl->renderer->ResetCameraClippingRange();

    // 使用 vtkRendererSource 从渲染器直接获取图像，避免 vtkWindowToImageFilter 在离屏模式下的段错误。
    m_impl->rendererSource = vtkSmartPointer<vtkRendererSource>::New();
    m_impl->rendererSource->SetInput(m_impl->renderer);
    m_impl->rendererSource->WholeWindowOff();
    m_impl->rendererSource->DepthValuesOff();

    // 将 VTK 场景输出为当前控件尺寸对应的 Qt 图像。
    const QSize targetSize = m_impl->previewLabel->size().expandedTo(QSize(kPreviewMinWidth, kPreviewMinHeight));
    m_impl->renderWindow->SetSize(targetSize.width(), targetSize.height());
    m_impl->renderWindow->Render();
    m_impl->rendererSource->Modified();
    m_impl->rendererSource->Update();

    const QImage sceneImage = vtkImageToQImage(m_impl->rendererSource->GetOutput());
    if (sceneImage.isNull()) {
        m_impl->previewLabel->setText(QStringLiteral("VTK 场景渲染失败"));
        m_impl->previewLabel->setPixmap(QPixmap());
        return;
    }

    m_impl->previewLabel->setText(QString());
    m_impl->previewLabel->setPixmap(QPixmap::fromImage(sceneImage));
}

void VtkHeightMapWidget::resetScene()
{
    // 清空所有 VTK 视图对象并恢复默认提示。
    m_impl->grayImage.release();
    m_impl->renderer->RemoveAllViewProps();
    m_impl->heightActor = nullptr;
    m_impl->axesActor = nullptr;
    m_impl->previewLabel->setPixmap(QPixmap());
    m_impl->previewLabel->setText(QStringLiteral("VTK 3D 高度图区域"));
}

void VtkHeightMapWidget::resizeEvent(QResizeEvent *event)
{
    QWidget::resizeEvent(event);

    // 仅在已有高度图数据时按新尺寸重新输出 VTK 画面。
    if (!m_impl->grayImage.empty()) {
        setHeightMap(m_impl->grayImage);
    }
}
