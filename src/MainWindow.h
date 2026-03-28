#pragma once

#include "ImageProcessor.h"
#include "VtkHeightMapWidget.h"

#include <QLabel>
#include <QMainWindow>
#include <QPushButton>

class MainWindow : public QMainWindow
{
public:
    // 构造主窗口并初始化界面。
    explicit MainWindow(QWidget *parent = nullptr);

private:
    // 初始化图像处理演示界面。
    void setupUi();

    // 处理图片加载、灰度转换与边缘检测流程。
    void loadImage();

    // 按当前标签尺寸刷新图片显示。
    void updateImageDisplay();

    // 在窗口尺寸变化时同步缩放图片。
    void resizeEvent(QResizeEvent *event) override;

    QLabel *m_statusLabel = nullptr;
    QPushButton *m_loadButton = nullptr;
    QPushButton *m_vtkButton = nullptr;
    QLabel *m_originalImageLabel = nullptr;
    QLabel *m_edgeImageLabel = nullptr;
    VtkHeightMapWidget *m_vtkHeightMapWidget = nullptr;

    QImage m_originalImage;
    QImage m_edgeImage;
    ImageProcessor m_imageProcessor;
};
