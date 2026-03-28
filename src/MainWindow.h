#pragma once

#include "AnalysisTypes.h"
#include "ImageProcessor.h"

#include <QMainWindow>

namespace cv
{
class Mat;
}

class QCheckBox;
class QDoubleSpinBox;
class QLabel;
class QPushButton;
class QSignalBlocker;
class QTableWidget;
class InteractiveImageView;
class VtkHeightMapWidget;
struct ImageViewState;

class MainWindow : public QMainWindow
{
public:
    explicit MainWindow(QWidget *parent = nullptr);

private:
    void setupUi();
    void loadImage();
    void recomputeAnalysis(bool resetViewState = false);
    void applyProcessResult();
    void updateMeasurementTable();
    void updateStatus();
    void updateDebugPanel();
    void exportResults();
    void syncOtherView(InteractiveImageView *sourceView, const ImageViewState &state);
    void handlePointSelected(const QPoint &point);
    void handleRoiChanged(const QRect &roiRect);
    void setSelectedContourId(int contourId);
    void applyParameterDefaults();
    void setMeasurementTableSelection(int contourId);

    QLabel *m_statusLabel = nullptr;
    QPushButton *m_loadButton = nullptr;
    QPushButton *m_exportButton = nullptr;
    QPushButton *m_clearRoiButton = nullptr;
    QPushButton *m_resetViewButton = nullptr;
    QPushButton *m_resetParametersButton = nullptr;
    QDoubleSpinBox *m_cannyLowSpin = nullptr;
    QDoubleSpinBox *m_cannyHighSpin = nullptr;
    QDoubleSpinBox *m_minContourAreaSpin = nullptr;
    QDoubleSpinBox *m_heightScaleSpin = nullptr;
    QCheckBox *m_roiEnabledCheck = nullptr;
    QCheckBox *m_pseudoColorCheck = nullptr;
    QCheckBox *m_axesCheck = nullptr;
    QLabel *m_imageSizeValueLabel = nullptr;
    QLabel *m_pointValueLabel = nullptr;
    QLabel *m_pointHeightValueLabel = nullptr;
    QLabel *m_roiValueLabel = nullptr;
    QLabel *m_selectedContourValueLabel = nullptr;
    InteractiveImageView *m_originalView = nullptr;
    InteractiveImageView *m_analysisView = nullptr;
    QTableWidget *m_measurementTable = nullptr;
    VtkHeightMapWidget *m_vtkHeightMapWidget = nullptr;

    QString m_currentFilePath;
    cv::Mat m_sourceImage;
    AnalysisParameters m_parameters = AnalysisParameters::defaults();
    ProcessResult m_currentResult;
    bool m_syncingViewState = false;
    ImageProcessor m_imageProcessor;
};
