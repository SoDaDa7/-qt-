#pragma once

#include "AnalysisTypes.h"

#include <memory>

#include <QWidget>

#include <functional>

class VtkHeightMapWidget : public QWidget
{
public:
    explicit VtkHeightMapWidget(QWidget *parent = nullptr);
    ~VtkHeightMapWidget() override;

    void setResult(const ProcessResult &result);
    void resetScene();
    void openVtkWindow();

    void setOnPointPicked(std::function<void(const QPoint &)> callback);

protected:
    void resizeEvent(QResizeEvent *event) override;

private:
    void cleanupVtkWindow();

    struct Impl;
    std::unique_ptr<Impl> m_impl;
};
