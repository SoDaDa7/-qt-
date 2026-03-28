#pragma once

#include <memory>

#include <QWidget>

namespace cv
{
class Mat;
}

class VtkHeightMapWidget : public QWidget
{
public:
    // 创建用于承载 VTK 高度图的控件。
    explicit VtkHeightMapWidget(QWidget *parent = nullptr);
    ~VtkHeightMapWidget() override;

    // 根据灰度图刷新高度图场景（显示缩略图）。
    void setHeightMap(const cv::Mat &grayImage);

    // 清空当前场景并恢复默认提示。
    void resetScene();

    // 弹出一个独立的 VTK 交互式 3D 窗口。
    void openVtkWindow();

protected:
    // 在控件尺寸变化时重新缩放缩略图。
    void resizeEvent(QResizeEvent *event) override;

private:
    // 关闭并清理当前独立 VTK 窗口及其相关资源。
    void cleanupVtkWindow();

    struct Impl;
    std::unique_ptr<Impl> m_impl;
};
