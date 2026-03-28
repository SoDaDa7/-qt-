#include "MainWindow.h"

#include "CvQtUtils.h"

#include <QFileDialog>
#include <QHBoxLayout>
#include <QPixmap>
#include <QResizeEvent>
#include <QVBoxLayout>
#include <QWidget>

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

MainWindow::MainWindow(QWidget *parent)
    : QMainWindow(parent)
{
    // 构建第二阶段窗口界面。
    setupUi();
}

void MainWindow::setupUi()
{
    // 创建中心窗口部件，用于承载布局和控件。
    auto *centralWidget = new QWidget(this);
    auto *mainLayout = new QVBoxLayout(centralWidget);
    auto *imageLayout = new QHBoxLayout();

    // 创建状态标签，用于提示当前加载状态。
    m_statusLabel = new QLabel(QStringLiteral("请选择一张图片进行灰度、Canny 与 VTK 高度图演示"), centralWidget);
    m_statusLabel->setAlignment(Qt::AlignCenter);

    // 创建加载图片按钮，触发本阶段的图像处理流程。
    m_loadButton = new QPushButton(QStringLiteral("加载图片"), centralWidget);

    // 创建原图与边缘图显示标签，并为后续缩放显示预留最小空间。
    m_originalImageLabel = new QLabel(QStringLiteral("原图（灰度）"), centralWidget);
    m_edgeImageLabel = new QLabel(QStringLiteral("Canny 结果图"), centralWidget);

    m_originalImageLabel->setAlignment(Qt::AlignCenter);
    m_edgeImageLabel->setAlignment(Qt::AlignCenter);
    m_originalImageLabel->setMinimumSize(280, 280);
    m_edgeImageLabel->setMinimumSize(280, 280);
    m_originalImageLabel->setStyleSheet(QStringLiteral("border: 1px solid #999999;"));
    m_edgeImageLabel->setStyleSheet(QStringLiteral("border: 1px solid #999999;"));

    // 创建第三阶段的 VTK 高度图区域，并设置题目要求的最小尺寸。
    m_vtkHeightMapWidget = new VtkHeightMapWidget(centralWidget);
    m_vtkHeightMapWidget->setMinimumSize(640, 300);

    imageLayout->addWidget(m_originalImageLabel, 1);
    imageLayout->addWidget(m_edgeImageLabel, 1);

    mainLayout->addWidget(m_statusLabel);
    mainLayout->addWidget(m_loadButton);
    mainLayout->addLayout(imageLayout, 1);
    mainLayout->addWidget(m_vtkHeightMapWidget, 1);

    setCentralWidget(centralWidget);
    resize(1080, 820);
    setWindowTitle(QStringLiteral("Qt6 OpenCV VTK Demo"));

    // 使用 lambda 连接按钮事件，继续避免额外的 moc 改动。
    connect(m_loadButton, &QPushButton::clicked, this, [this]() {
        loadImage();
    });
}

void MainWindow::loadImage()
{
    // 弹出文件对话框供用户选择常见图片格式文件。
    const QString filePath = QFileDialog::getOpenFileName(
        this,
        QStringLiteral("选择图片"),
        QString(),
        QStringLiteral("图片文件 (*.png *.jpg *.jpeg *.bmp *.tif *.tiff)"));

    if (filePath.isEmpty()) {
        m_statusLabel->setText(QStringLiteral("已取消图片加载"));
        return;
    }

    // 使用 OpenCV 加载图片；当前阶段优先支持常见灰度处理流程。
    const cv::Mat source = cv::imread(filePath.toStdString(), cv::IMREAD_COLOR);
    if (source.empty()) {
        m_statusLabel->setText(QStringLiteral("图片加载失败，请确认文件格式是否有效"));
        m_vtkHeightMapWidget->resetScene();
        return;
    }

    // 将输入图片转换为灰度图，再执行 Canny 边缘检测。
    cv::Mat grayImage;
    cv::cvtColor(source, grayImage, cv::COLOR_BGR2GRAY);
    const cv::Mat edgeImage = m_imageProcessor.cannyEdge(grayImage, 50.0, 150.0);

    // 将 OpenCV 图像转换为 Qt 图像，并保存为成员数据以支持窗口缩放刷新。
    m_originalImage = CvQtUtils::matToQImage(grayImage);
    m_edgeImage = CvQtUtils::matToQImage(edgeImage);
    m_vtkHeightMapWidget->setHeightMap(grayImage);

    updateImageDisplay();
    m_statusLabel->setText(QStringLiteral("已加载图片并完成灰度、Canny 与 VTK 高度图生成"));
}

void MainWindow::updateImageDisplay()
{
    // 没有可显示图片时保留提示文字。
    if (m_originalImage.isNull()) {
        m_originalImageLabel->setText(QStringLiteral("原图（灰度）"));
    } else {
        m_originalImageLabel->setPixmap(
            QPixmap::fromImage(m_originalImage)
                .scaled(m_originalImageLabel->size(), Qt::KeepAspectRatio, Qt::SmoothTransformation));
    }

    if (m_edgeImage.isNull()) {
        m_edgeImageLabel->setText(QStringLiteral("Canny 结果图"));
    } else {
        m_edgeImageLabel->setPixmap(
            QPixmap::fromImage(m_edgeImage)
                .scaled(m_edgeImageLabel->size(), Qt::KeepAspectRatio, Qt::SmoothTransformation));
    }
}

void MainWindow::resizeEvent(QResizeEvent *event)
{
    // 窗口大小变化后重新按标签尺寸缩放图片。
    QMainWindow::resizeEvent(event);
    updateImageDisplay();
}
