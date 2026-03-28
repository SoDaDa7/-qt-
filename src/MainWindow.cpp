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
    setupUi();
}

void MainWindow::setupUi()
{
    auto *centralWidget = new QWidget(this);
    auto *mainLayout = new QVBoxLayout(centralWidget);
    auto *imageLayout = new QHBoxLayout();
    auto *buttonLayout = new QHBoxLayout();

    // 状态标签：提示当前操作状态。
    m_statusLabel = new QLabel(QStringLiteral("请选择一张图片进行灰度、Canny 与 VTK 高度图演示"), centralWidget);
    m_statusLabel->setAlignment(Qt::AlignCenter);

    // 加载图片按钮：触发文件选择和图像处理流程。
    m_loadButton = new QPushButton(QStringLiteral("加载图片"), centralWidget);

    // 打开3D视图按钮：弹出一个独立的 VTK 交互式窗口显示高度图。
    m_vtkButton = new QPushButton(QStringLiteral("打开3D视图"), centralWidget);
    m_vtkButton->setEnabled(false); // 初始禁用，加载图片后启用。

    buttonLayout->addWidget(m_loadButton);
    buttonLayout->addWidget(m_vtkButton);

    // 原图与边缘图显示标签。
    m_originalImageLabel = new QLabel(QStringLiteral("原图（灰度）"), centralWidget);
    m_edgeImageLabel = new QLabel(QStringLiteral("Canny 结果图"), centralWidget);

    m_originalImageLabel->setAlignment(Qt::AlignCenter);
    m_edgeImageLabel->setAlignment(Qt::AlignCenter);
    m_originalImageLabel->setMinimumSize(280, 280);
    m_edgeImageLabel->setMinimumSize(280, 280);
    m_originalImageLabel->setStyleSheet(QStringLiteral("border: 1px solid #999999;"));
    m_edgeImageLabel->setStyleSheet(QStringLiteral("border: 1px solid #999999;"));

    // VTK 高度图缩略图区域。
    m_vtkHeightMapWidget = new VtkHeightMapWidget(centralWidget);
    m_vtkHeightMapWidget->setMinimumSize(640, 200);

    imageLayout->addWidget(m_originalImageLabel, 1);
    imageLayout->addWidget(m_edgeImageLabel, 1);

    mainLayout->addWidget(m_statusLabel);
    mainLayout->addLayout(buttonLayout);
    mainLayout->addLayout(imageLayout, 1);
    mainLayout->addWidget(m_vtkHeightMapWidget, 1);

    setCentralWidget(centralWidget);
    resize(1080, 820);
    setWindowTitle(QStringLiteral("Qt6 OpenCV VTK Demo"));

    // 连接按钮事件。
    connect(m_loadButton, &QPushButton::clicked, this, [this]() {
        loadImage();
    });

    connect(m_vtkButton, &QPushButton::clicked, this, [this]() {
        m_vtkHeightMapWidget->openVtkWindow();
    });
}

void MainWindow::loadImage()
{
    // 弹出文件对话框供用户选择图片文件。
    const QString filePath = QFileDialog::getOpenFileName(
        this,
        QStringLiteral("选择图片"),
        QString(),
        QStringLiteral("图片文件 (*.png *.jpg *.jpeg *.bmp *.tif *.tiff)"));

    if (filePath.isEmpty()) {
        m_statusLabel->setText(QStringLiteral("已取消图片加载"));
        return;
    }

    // 使用 OpenCV 加载图片。
    const cv::Mat source = cv::imread(filePath.toStdString(), cv::IMREAD_COLOR);
    if (source.empty()) {
        m_statusLabel->setText(QStringLiteral("图片加载失败，请确认文件格式是否有效"));
        m_vtkHeightMapWidget->resetScene();
        m_vtkButton->setEnabled(false);
        return;
    }

    // 将输入图片转换为灰度图，再执行 Canny 边缘检测。
    cv::Mat grayImage;
    cv::cvtColor(source, grayImage, cv::COLOR_BGR2GRAY);
    const cv::Mat edgeImage = m_imageProcessor.cannyEdge(grayImage, 50.0, 150.0);

    // 转换为 Qt 图像并显示。
    m_originalImage = CvQtUtils::matToQImage(grayImage);
    m_edgeImage = CvQtUtils::matToQImage(edgeImage);

    // 更新 VTK 高度图缩略图。
    m_vtkHeightMapWidget->setHeightMap(grayImage);
    m_vtkButton->setEnabled(true);

    updateImageDisplay();
    m_statusLabel->setText(QStringLiteral("已加载: %1  (点击\"打开3D视图\"查看VTK高度图)").arg(filePath.section('/', -1)));
}

void MainWindow::updateImageDisplay()
{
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
    QMainWindow::resizeEvent(event);
    updateImageDisplay();
}
