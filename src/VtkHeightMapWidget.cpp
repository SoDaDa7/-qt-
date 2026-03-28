#include "VtkHeightMapWidget.h"

#include <QLabel>
#include <QPixmap>
#include <QPointer>
#include <QDebug>
#include <QResizeEvent>
#include <QString>
#include <QTimer>
#include <QVBoxLayout>

#include <X11/Xlib.h>

#include <opencv2/imgproc.hpp>

#include <vtkActor.h>
#include <vtkAxesActor.h>
#include <vtkCamera.h>
#include <vtkCallbackCommand.h>
#include <vtkCommand.h>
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
#include <vtkXOpenGLRenderWindow.h>
#include <vtkXRenderWindowInteractor.h>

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

// 输出 VTK 渲染窗口的实际类型和 X11 原生窗口状态，便于定位窗口创建阶段的问题。
void logRenderWindowState(vtkRenderWindow *renderWindow, const char *stage)
{
    if (renderWindow == nullptr) {
        qDebug() << stage << "renderWindow is null";
        return;
    }

    qDebug() << stage
             << "renderWindow class =" << renderWindow->GetClassName()
             << ", genericWindowId =" << renderWindow->GetGenericWindowId()
             << ", offscreen =" << renderWindow->GetOffScreenRendering();

    auto *xRenderWindow = vtkXOpenGLRenderWindow::SafeDownCast(renderWindow);
    if (xRenderWindow == nullptr) {
        qDebug() << stage << "renderWindow is not vtkXOpenGLRenderWindow";
        return;
    }

    Display *display = xRenderWindow->GetDisplayId();
    const Window windowId = xRenderWindow->GetWindowId();
    qDebug() << stage
             << "x11 display =" << static_cast<void *>(display)
             << ", x11 window =" << static_cast<qulonglong>(windowId);

    if (display == nullptr || windowId == 0) {
        qDebug() << stage << "x11 window not realized yet";
        return;
    }

    XSync(display, False);

    XWindowAttributes attributes;
    if (XGetWindowAttributes(display, windowId, &attributes) == 0) {
        qDebug() << stage << "XGetWindowAttributes failed";
        return;
    }

    qDebug() << stage
             << "x11 mapped =" << (attributes.map_state == IsViewable)
             << ", map_state =" << attributes.map_state
             << ", size =" << attributes.width << "x" << attributes.height;
}
} // namespace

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
        vtkSmartPointer<vtkRenderer> renderer;
        vtkSmartPointer<vtkRenderWindow> renderWindow;
        vtkSmartPointer<vtkRenderWindowInteractor> interactor;
        vtkSmartPointer<vtkInteractorStyleTrackballCamera> style;
        vtkSmartPointer<vtkCallbackCommand> closeCallback;
        QPointer<QTimer> eventTimer;
        bool cleanupQueued = false;
    };

    QLabel *previewLabel = nullptr;
    cv::Mat grayImage;
    std::unique_ptr<VtkWindowSession> vtkSession;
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

VtkHeightMapWidget::~VtkHeightMapWidget()
{
    // 控件销毁前主动关闭独立 VTK 窗口，避免残留原生窗口和定时器。
    cleanupVtkWindow();
}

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
    qDebug() << "VtkHeightMapWidget::openVtkWindow() called";

    try {
        // 如果没有加载图片，跳过。
        if (m_impl->grayImage.empty()) {
            qDebug() << "openVtkWindow skipped: gray image is empty";
            return;
        }

        // 如果已有旧窗口仍在存活，先完整清理，避免重复窗口与资源泄漏。
        cleanupVtkWindow();

        // 创建独立窗口会话对象，将 VTK 管线与 Qt 定时器都绑定到控件生命周期内。
        m_impl->vtkSession = std::make_unique<Impl::VtkWindowSession>();
        auto &session = *m_impl->vtkSession;

        // 创建完整的 VTK 渲染管线，并将关键对象保存在会话中，确保窗口关闭前一直存活。
        session.structuredGrid = createStructuredGrid(m_impl->grayImage);

        session.surfaceFilter = vtkSmartPointer<vtkDataSetSurfaceFilter>::New();
        session.surfaceFilter->SetInputData(session.structuredGrid);

        session.normals = vtkSmartPointer<vtkPolyDataNormals>::New();
        session.normals->SetInputConnection(session.surfaceFilter->GetOutputPort());
        session.normals->SetFeatureAngle(60.0);
        session.normals->SplittingOff();
        session.normals->ConsistencyOn();
        session.normals->Update();

        session.lookupTable = vtkSmartPointer<vtkLookupTable>::New();
        session.lookupTable->SetNumberOfTableValues(256);
        session.lookupTable->SetHueRange(0.67, 0.0);      // 蓝→红 渐变
        session.lookupTable->SetSaturationRange(0.85, 0.95);
        session.lookupTable->SetValueRange(0.30, 1.00);
        session.lookupTable->Build();

        session.mapper = vtkSmartPointer<vtkPolyDataMapper>::New();
        session.mapper->SetInputConnection(session.normals->GetOutputPort());
        session.mapper->SetLookupTable(session.lookupTable);
        session.mapper->SetScalarRange(0.0, 255.0);
        session.mapper->ScalarVisibilityOn();

        session.heightActor = vtkSmartPointer<vtkActor>::New();
        session.heightActor->SetMapper(session.mapper);
        session.heightActor->GetProperty()->SetInterpolationToPhong();
        session.heightActor->GetProperty()->SetAmbient(0.15);
        session.heightActor->GetProperty()->SetDiffuse(0.85);

        // 添加坐标轴。
        double bounds[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
        session.heightActor->GetBounds(bounds);

        session.axesActor = vtkSmartPointer<vtkAxesActor>::New();
        session.axesActor->SetPosition(bounds[0], bounds[2], 0.0);
        session.axesActor->SetTotalLength(
            std::max(12.0, (bounds[1] - bounds[0]) * 0.18),
            std::max(12.0, (bounds[3] - bounds[2]) * 0.18),
            std::max(12.0, std::max(bounds[5], 30.0) * 0.35));
        session.axesActor->SetShaftTypeToCylinder();

        session.renderer = vtkSmartPointer<vtkRenderer>::New();
        session.renderer->AddActor(session.heightActor);
        session.renderer->AddActor(session.axesActor);
        session.renderer->SetBackground(0.12, 0.16, 0.20);
        session.renderer->ResetCamera();

        // 设置初始相机角度，提供良好的 3D 透视效果。
        vtkCamera *camera = session.renderer->GetActiveCamera();
        if (camera) {
            camera->Azimuth(-35.0);
            camera->Elevation(45.0);
            camera->Dolly(1.15);
        }
        session.renderer->ResetCameraClippingRange();

        // 显式使用 X11/OpenGL 渲染窗口，避免落到无平台实现的 vtkRenderWindow 空壳对象。
        session.renderWindow = vtkSmartPointer<vtkXOpenGLRenderWindow>::New();
        session.renderWindow->SetWindowName("VTK 3D Height Map - 可用鼠标旋转/缩放");
        session.renderWindow->SetSize(1024, 768);
        session.renderWindow->SetOffScreenRendering(0);
        session.renderWindow->SetShowWindow(true);
        session.renderWindow->SetPosition(120, 120);
        session.renderWindow->AddRenderer(session.renderer);

        qDebug() << "VTK render window instance created:" << session.renderWindow->GetClassName();

        // 显式使用 X11 交互器，确保事件处理与原生窗口实现一致。
        session.interactor = vtkSmartPointer<vtkXRenderWindowInteractor>::New();
        session.interactor->SetRenderWindow(session.renderWindow);
        qDebug() << "VTK interactor instance created:" << session.interactor->GetClassName();

        // 使用 Trackball 相机交互风格，符合主流 3D 软件操作习惯。
        session.style = vtkSmartPointer<vtkInteractorStyleTrackballCamera>::New();
        session.interactor->SetInteractorStyle(session.style);

        // 监听窗口关闭与退出事件，在 Qt 事件循环中延迟清理，避免在 VTK 回调栈内直接释放对象。
        session.closeCallback = vtkSmartPointer<vtkCallbackCommand>::New();
        session.closeCallback->SetClientData(this);
        session.closeCallback->SetCallback([](vtkObject *, unsigned long eventId, void *clientData, void *) {
            auto *self = static_cast<VtkHeightMapWidget *>(clientData);
            qDebug() << "VTK interactor event received:" << eventId << "(ExitEvent expected when window closes)";
            if (self == nullptr || self->m_impl->vtkSession == nullptr || self->m_impl->vtkSession->cleanupQueued) {
                return;
            }

            qDebug() << "VTK window close detected, scheduling cleanup";
            self->m_impl->vtkSession->cleanupQueued = true;

            // 使用 Qt 异步清理，确保 VTK 当前回调返回后再释放底层窗口对象。
            QTimer::singleShot(0, self, [self]() {
                self->cleanupVtkWindow();
            });
        });
        session.interactor->AddObserver(vtkCommand::ExitEvent, session.closeCallback);

        // 先显式初始化原生窗口，再 Render，确保 X11 窗口被真正创建并映射。
        auto *xRenderWindow = vtkXOpenGLRenderWindow::SafeDownCast(session.renderWindow.GetPointer());
        logRenderWindowState(session.renderWindow, "Before Initialize");
        if (xRenderWindow != nullptr) {
            xRenderWindow->Initialize();
        }
        logRenderWindowState(session.renderWindow, "After Initialize");
        session.renderWindow->Render();
        qDebug() << "VTK render window rendered once before interactor initialization";
        logRenderWindowState(session.renderWindow, "After First Render");

        session.renderWindow->WindowRemap();
        session.renderWindow->Render();
        logRenderWindowState(session.renderWindow, "After WindowRemap Render");
        session.interactor->Initialize();
        qDebug() << "VTK interactor initialized";

        // 用 Qt 定时器驱动 VTK 事件循环，不阻塞 Qt 主线程。
        session.eventTimer = new QTimer(this);
        session.eventTimer->setInterval(16);
        QObject::connect(session.eventTimer, &QTimer::timeout, this, [this]() {
            // 会话可能已被关闭回调清理，这里先做空指针保护。
            if (m_impl->vtkSession == nullptr || m_impl->vtkSession->interactor == nullptr) {
                return;
            }

            // 当交互器或底层窗口失效时，停止定时器并回收会话。
            if (!m_impl->vtkSession->interactor->GetEnabled()
                || m_impl->vtkSession->interactor->GetDone()
                || m_impl->vtkSession->renderWindow == nullptr) {
                qDebug() << "VTK event timer detected inactive interactor/window, cleaning up";
                cleanupVtkWindow();
                return;
            }

            m_impl->vtkSession->interactor->ProcessEvents();
        });
        session.eventTimer->start();
        qDebug() << "VTK event timer started";
    } catch (const std::exception &ex) {
        qDebug() << "Exception in openVtkWindow():" << ex.what();
        cleanupVtkWindow();
    } catch (...) {
        qDebug() << "Unknown exception in openVtkWindow()";
        cleanupVtkWindow();
    }
}

void VtkHeightMapWidget::cleanupVtkWindow()
{
    // 如果当前没有独立 VTK 窗口会话，直接返回。
    if (m_impl->vtkSession == nullptr) {
        return;
    }

    auto session = std::move(m_impl->vtkSession);

    // 先停掉 Qt 定时器，防止后续再次访问已释放的 VTK 对象。
    if (session->eventTimer != nullptr) {
        session->eventTimer->stop();
        session->eventTimer->deleteLater();
        session->eventTimer = nullptr;
    }

    // 解除关闭回调，避免在析构阶段重复触发清理逻辑。
    if (session->renderWindow != nullptr && session->closeCallback != nullptr) {
        session->renderWindow->RemoveObserver(session->closeCallback);
    }
    if (session->interactor != nullptr && session->closeCallback != nullptr) {
        session->interactor->RemoveObserver(session->closeCallback);
    }

    // 主动解除交互器与渲染窗口绑定，并终止交互循环。
    if (session->interactor != nullptr) {
        session->interactor->Disable();
        session->interactor->TerminateApp();
        session->interactor->SetRenderWindow(nullptr);
    }

    // 关闭原生 VTK 窗口，确保用户关闭后能完整释放底层显示资源。
    if (session->renderWindow != nullptr) {
        session->renderWindow->Finalize();
    }
}
