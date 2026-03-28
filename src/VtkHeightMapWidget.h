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

    // 根据灰度图刷新高度图场景。
    void setHeightMap(const cv::Mat &grayImage);

    // 清空当前场景并恢复默认提示。
    void resetScene();

protected:
    // 在控件尺寸变化时重新输出当前 VTK 画面。
    void resizeEvent(QResizeEvent *event) override;

private:
    struct Impl;
    std::unique_ptr<Impl> m_impl;
};
