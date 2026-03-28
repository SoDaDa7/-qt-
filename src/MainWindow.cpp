#include "MainWindow.h"

#include "CvQtUtils.h"
#include "InteractiveImageView.h"
#include "VtkHeightMapWidget.h"

#include <QCheckBox>
#include <QDir>
#include <QFileDialog>
#include <QFileInfo>
#include <QFile>
#include <QFormLayout>
#include <QGroupBox>
#include <QHeaderView>
#include <QHBoxLayout>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QLabel>
#include <QMessageBox>
#include <QPushButton>
#include <QSignalBlocker>
#include <QSplitter>
#include <QTableWidget>
#include <QTableWidgetItem>
#include <QDoubleSpinBox>
#include <QVBoxLayout>
#include <QWidget>

#include <opencv2/imgcodecs.hpp>

MainWindow::MainWindow(QWidget *parent)
    : QMainWindow(parent)
{
    setupUi();
}

void MainWindow::setupUi()
{
    auto *centralWidget = new QWidget(this);
    auto *rootLayout = new QVBoxLayout(centralWidget);

    m_statusLabel = new QLabel(QStringLiteral("请选择一张图片开始 2D/3D 图像分析"), centralWidget);
    m_statusLabel->setWordWrap(true);

    auto *mainSplitter = new QSplitter(Qt::Horizontal, centralWidget);

    auto *controlPanel = new QWidget(mainSplitter);
    controlPanel->setMinimumWidth(260);
    auto *controlLayout = new QVBoxLayout(controlPanel);

    auto *sourceGroup = new QGroupBox(QStringLiteral("工作流"), controlPanel);
    auto *sourceLayout = new QVBoxLayout(sourceGroup);
    m_loadButton = new QPushButton(QStringLiteral("加载图片"), sourceGroup);
    m_exportButton = new QPushButton(QStringLiteral("导出结果"), sourceGroup);
    m_exportButton->setEnabled(false);
    m_resetViewButton = new QPushButton(QStringLiteral("重置视图"), sourceGroup);
    m_clearRoiButton = new QPushButton(QStringLiteral("清除 ROI"), sourceGroup);
    m_resetParametersButton = new QPushButton(QStringLiteral("恢复默认参数"), sourceGroup);
    sourceLayout->addWidget(m_loadButton);
    sourceLayout->addWidget(m_exportButton);
    sourceLayout->addWidget(m_resetViewButton);
    sourceLayout->addWidget(m_clearRoiButton);
    sourceLayout->addWidget(m_resetParametersButton);

    auto *parameterGroup = new QGroupBox(QStringLiteral("参数面板"), controlPanel);
    auto *parameterLayout = new QFormLayout(parameterGroup);
    m_cannyLowSpin = new QDoubleSpinBox(parameterGroup);
    m_cannyHighSpin = new QDoubleSpinBox(parameterGroup);
    m_minContourAreaSpin = new QDoubleSpinBox(parameterGroup);
    m_heightScaleSpin = new QDoubleSpinBox(parameterGroup);
    m_roiEnabledCheck = new QCheckBox(QStringLiteral("启用矩形 ROI"), parameterGroup);
    m_pseudoColorCheck = new QCheckBox(QStringLiteral("3D 伪彩高度图"), parameterGroup);
    m_axesCheck = new QCheckBox(QStringLiteral("显示 3D 坐标轴"), parameterGroup);

    for (QDoubleSpinBox *spinBox : {m_cannyLowSpin, m_cannyHighSpin, m_minContourAreaSpin, m_heightScaleSpin}) {
        spinBox->setDecimals(1);
    }

    m_cannyLowSpin->setRange(0.0, 255.0);
    m_cannyLowSpin->setValue(m_parameters.cannyThreshold1);
    m_cannyHighSpin->setRange(0.0, 255.0);
    m_cannyHighSpin->setValue(m_parameters.cannyThreshold2);
    m_minContourAreaSpin->setRange(0.0, 1000000.0);
    m_minContourAreaSpin->setValue(m_parameters.minContourArea);
    m_heightScaleSpin->setRange(0.01, 5.0);
    m_heightScaleSpin->setSingleStep(0.05);
    m_heightScaleSpin->setValue(m_parameters.heightScale);
    m_pseudoColorCheck->setChecked(m_parameters.showPseudoColor);
    m_axesCheck->setChecked(m_parameters.showAxes);

    parameterLayout->addRow(QStringLiteral("Canny 低阈值"), m_cannyLowSpin);
    parameterLayout->addRow(QStringLiteral("Canny 高阈值"), m_cannyHighSpin);
    parameterLayout->addRow(QStringLiteral("最小轮廓面积"), m_minContourAreaSpin);
    parameterLayout->addRow(QStringLiteral("3D 高度缩放"), m_heightScaleSpin);
    parameterLayout->addRow(m_roiEnabledCheck);
    parameterLayout->addRow(m_pseudoColorCheck);
    parameterLayout->addRow(m_axesCheck);

    auto *debugGroup = new QGroupBox(QStringLiteral("调试状态"), controlPanel);
    auto *debugLayout = new QFormLayout(debugGroup);
    m_imageSizeValueLabel = new QLabel(QStringLiteral("-"), debugGroup);
    m_pointValueLabel = new QLabel(QStringLiteral("-"), debugGroup);
    m_pointHeightValueLabel = new QLabel(QStringLiteral("-"), debugGroup);
    m_roiValueLabel = new QLabel(QStringLiteral("-"), debugGroup);
    m_selectedContourValueLabel = new QLabel(QStringLiteral("-"), debugGroup);
    for (QLabel *label : {m_imageSizeValueLabel, m_pointValueLabel, m_pointHeightValueLabel, m_roiValueLabel, m_selectedContourValueLabel}) {
        label->setTextInteractionFlags(Qt::TextSelectableByMouse);
    }
    debugLayout->addRow(QStringLiteral("图像尺寸"), m_imageSizeValueLabel);
    debugLayout->addRow(QStringLiteral("当前点"), m_pointValueLabel);
    debugLayout->addRow(QStringLiteral("点灰度/高度"), m_pointHeightValueLabel);
    debugLayout->addRow(QStringLiteral("ROI"), m_roiValueLabel);
    debugLayout->addRow(QStringLiteral("选中轮廓"), m_selectedContourValueLabel);

    controlLayout->addWidget(sourceGroup);
    controlLayout->addWidget(parameterGroup);
    controlLayout->addWidget(debugGroup);
    controlLayout->addStretch(1);

    auto *analysisPanel = new QWidget(mainSplitter);
    auto *analysisLayout = new QVBoxLayout(analysisPanel);
    auto *viewsLayout = new QHBoxLayout();
    m_originalView = new InteractiveImageView(QStringLiteral("原图 / 灰度视图"), analysisPanel);
    m_analysisView = new InteractiveImageView(QStringLiteral("分析视图 / 轮廓叠加"), analysisPanel);
    viewsLayout->addWidget(m_originalView, 1);
    viewsLayout->addWidget(m_analysisView, 1);

    m_measurementTable = new QTableWidget(0, 11, analysisPanel);
    m_measurementTable->setHorizontalHeaderLabels({
        QStringLiteral("ID"),
        QStringLiteral("面积"),
        QStringLiteral("周长"),
        QStringLiteral("宽x高"),
        QStringLiteral("长宽比"),
        QStringLiteral("圆度"),
        QStringLiteral("质心"),
        QStringLiteral("均值高度"),
        QStringLiteral("最小/最大"),
        QStringLiteral("ROI 覆盖"),
        QStringLiteral("边界框"),
    });
    m_measurementTable->horizontalHeader()->setSectionResizeMode(QHeaderView::Stretch);
    m_measurementTable->setSelectionBehavior(QAbstractItemView::SelectRows);
    m_measurementTable->setSelectionMode(QAbstractItemView::SingleSelection);
    m_measurementTable->setEditTriggers(QAbstractItemView::NoEditTriggers);

    analysisLayout->addLayout(viewsLayout, 3);
    analysisLayout->addWidget(m_measurementTable, 2);

    auto *vtkPanel = new QWidget(mainSplitter);
    auto *vtkLayout = new QVBoxLayout(vtkPanel);
    auto *vtkTitle = new QLabel(QStringLiteral("3D 高度图"), vtkPanel);
    m_vtkHeightMapWidget = new VtkHeightMapWidget(vtkPanel);
    vtkLayout->addWidget(vtkTitle);
    vtkLayout->addWidget(m_vtkHeightMapWidget, 1);

    mainSplitter->addWidget(controlPanel);
    mainSplitter->addWidget(analysisPanel);
    mainSplitter->addWidget(vtkPanel);
    mainSplitter->setStretchFactor(0, 0);
    mainSplitter->setStretchFactor(1, 1);
    mainSplitter->setStretchFactor(2, 1);
    mainSplitter->setSizes({280, 700, 420});

    rootLayout->addWidget(m_statusLabel);
    rootLayout->addWidget(mainSplitter, 1);

    setCentralWidget(centralWidget);
    resize(1540, 920);
    setWindowTitle(QStringLiteral("Qt6 + OpenCV + VTK 图像分析工作站原型"));

    connect(m_loadButton, &QPushButton::clicked, this, [this]() {
        loadImage();
    });
    connect(m_exportButton, &QPushButton::clicked, this, [this]() {
        exportResults();
    });
    connect(m_resetViewButton, &QPushButton::clicked, this, [this]() {
        m_originalView->resetView();
        m_analysisView->resetView();
    });
    connect(m_clearRoiButton, &QPushButton::clicked, this, [this]() {
        {
            QSignalBlocker blocker(m_roiEnabledCheck);
            m_roiEnabledCheck->setChecked(false);
        }
        m_parameters.roiEnabled = false;
        m_parameters.roiRect = QRect();
        recomputeAnalysis();
    });
    connect(m_resetParametersButton, &QPushButton::clicked, this, [this]() {
        applyParameterDefaults();
        recomputeAnalysis();
    });

    const auto triggerRecompute = [this]() {
        m_parameters.cannyThreshold1 = m_cannyLowSpin->value();
        m_parameters.cannyThreshold2 = m_cannyHighSpin->value();
        m_parameters.minContourArea = m_minContourAreaSpin->value();
        m_parameters.heightScale = m_heightScaleSpin->value();
        m_parameters.showPseudoColor = m_pseudoColorCheck->isChecked();
        m_parameters.showAxes = m_axesCheck->isChecked();
        m_parameters.roiEnabled = m_roiEnabledCheck->isChecked();
        if (!m_parameters.roiEnabled) {
            m_parameters.roiRect = QRect();
        }
        recomputeAnalysis();
    };

    connect(m_cannyLowSpin, &QDoubleSpinBox::valueChanged, this, [triggerRecompute](double) { triggerRecompute(); });
    connect(m_cannyHighSpin, &QDoubleSpinBox::valueChanged, this, [triggerRecompute](double) { triggerRecompute(); });
    connect(m_minContourAreaSpin, &QDoubleSpinBox::valueChanged, this, [triggerRecompute](double) { triggerRecompute(); });
    connect(m_heightScaleSpin, &QDoubleSpinBox::valueChanged, this, [triggerRecompute](double) { triggerRecompute(); });
    connect(m_pseudoColorCheck, &QCheckBox::toggled, this, [triggerRecompute](bool) { triggerRecompute(); });
    connect(m_axesCheck, &QCheckBox::toggled, this, [triggerRecompute](bool) { triggerRecompute(); });
    connect(m_roiEnabledCheck, &QCheckBox::toggled, this, [triggerRecompute](bool) { triggerRecompute(); });

    m_originalView->setOnViewStateChanged([this](const ImageViewState &state) {
        syncOtherView(m_originalView, state);
    });
    m_analysisView->setOnViewStateChanged([this](const ImageViewState &state) {
        syncOtherView(m_analysisView, state);
    });

    m_originalView->setOnPointSelected([this](const QPoint &point) {
        handlePointSelected(point);
    });
    m_analysisView->setOnPointSelected([this](const QPoint &point) {
        handlePointSelected(point);
    });

    m_originalView->setOnRoiChanged([this](const QRect &roiRect) {
        handleRoiChanged(roiRect);
    });
    m_analysisView->setOnRoiChanged([this](const QRect &roiRect) {
        handleRoiChanged(roiRect);
    });

    m_vtkHeightMapWidget->setOnPointPicked([this](const QPoint &point) {
        handlePointSelected(point);
    });

    connect(m_measurementTable, &QTableWidget::cellClicked, this, [this](int row, int) {
        const QTableWidgetItem *item = m_measurementTable->item(row, 0);
        if (item != nullptr) {
            setSelectedContourId(item->data(Qt::UserRole).toInt());
        }
    });

    updateDebugPanel();
}

void MainWindow::loadImage()
{
    const QString filePath = QFileDialog::getOpenFileName(
        this,
        QStringLiteral("选择图片"),
        QString(),
        QStringLiteral("图片文件 (*.png *.jpg *.jpeg *.bmp *.tif *.tiff)"));

    if (filePath.isEmpty()) {
        return;
    }

    m_sourceImage = cv::imread(filePath.toStdString(), cv::IMREAD_COLOR);
    if (m_sourceImage.empty()) {
        QMessageBox::warning(this, QStringLiteral("加载失败"), QStringLiteral("图片加载失败，请确认文件格式有效。"));
        return;
    }

    m_currentFilePath = filePath;
    m_currentResult = {};
    m_parameters.roiRect = QRect();
    m_parameters.roiEnabled = false;
    {
        QSignalBlocker blocker(m_roiEnabledCheck);
        m_roiEnabledCheck->setChecked(false);
    }
    recomputeAnalysis(true);
}

void MainWindow::recomputeAnalysis(bool resetViewState)
{
    if (m_sourceImage.empty()) {
        return;
    }

    const QPoint activePoint = m_currentResult.selection.activePoint;
    const bool hasActivePoint = m_currentResult.selection.hasActivePoint;
    const int preferredContourId = m_currentResult.selection.selectedContourId;
    m_currentResult = m_imageProcessor.analyze(
        m_sourceImage,
        m_parameters,
        m_currentFilePath,
        activePoint,
        hasActivePoint,
        preferredContourId);

    applyProcessResult();

    if (resetViewState) {
        m_originalView->resetView();
        m_analysisView->resetView();
    }
}

void MainWindow::applyProcessResult()
{
    const QImage grayImage = CvQtUtils::matToQImage(m_currentResult.images.grayImage);
    const QImage analysisImage = CvQtUtils::matToQImage(
        !m_currentResult.images.contourOverlay.empty() ? m_currentResult.images.contourOverlay : m_currentResult.images.edgeImage);

    m_originalView->setImage(grayImage);
    m_analysisView->setImage(analysisImage);

    m_originalView->setContours(m_currentResult.contours);
    m_analysisView->setContours(m_currentResult.contours);

    m_originalView->setActivePoint(m_currentResult.selection.activePoint, m_currentResult.selection.hasActivePoint);
    m_analysisView->setActivePoint(m_currentResult.selection.activePoint, m_currentResult.selection.hasActivePoint);

    m_originalView->setSelectedContourId(m_currentResult.selection.selectedContourId);
    m_analysisView->setSelectedContourId(m_currentResult.selection.selectedContourId);

    m_originalView->setRoiRect(m_currentResult.selection.roiRect, m_currentResult.selection.roiApplied);
    m_analysisView->setRoiRect(m_currentResult.selection.roiRect, m_currentResult.selection.roiApplied);
    m_originalView->setRoiInteractionEnabled(m_roiEnabledCheck->isChecked());
    m_analysisView->setRoiInteractionEnabled(m_roiEnabledCheck->isChecked());
    const QString pointText = m_currentResult.selection.hasActivePoint
        ? QStringLiteral("点(%1,%2)")
              .arg(m_currentResult.selection.activePoint.x())
              .arg(m_currentResult.selection.activePoint.y())
        : QStringLiteral("点: 无");
    const QString roiText = m_currentResult.selection.roiApplied
        ? QStringLiteral("ROI %1x%2")
              .arg(m_currentResult.selection.roiRect.width())
              .arg(m_currentResult.selection.roiRect.height())
        : QStringLiteral("ROI: 无");
    const QString selectedText = m_currentResult.selection.selectedContourId >= 0
        ? QStringLiteral("选中 #%1").arg(m_currentResult.selection.selectedContourId)
        : QStringLiteral("选中: 无");
    const QString viewStatus = QStringLiteral("%1  %2  %3").arg(pointText, roiText, selectedText);
    m_originalView->setStatusText(viewStatus);
    m_analysisView->setStatusText(viewStatus);

    m_vtkHeightMapWidget->setResult(m_currentResult);
    updateMeasurementTable();
    updateStatus();
    updateDebugPanel();
    m_exportButton->setEnabled(m_currentResult.isValid());
}

void MainWindow::updateMeasurementTable()
{
    m_measurementTable->setRowCount(static_cast<int>(m_currentResult.contours.size()));

    for (int row = 0; row < static_cast<int>(m_currentResult.contours.size()); ++row) {
        const auto &measurement = m_currentResult.contours[static_cast<size_t>(row)];

        const QString boundsText = QStringLiteral("%1,%2,%3,%4")
                                       .arg(measurement.boundingRect.x())
                                       .arg(measurement.boundingRect.y())
                                       .arg(measurement.boundingRect.width())
                                       .arg(measurement.boundingRect.height());
        const QString centroidText = QStringLiteral("%1,%2")
                                         .arg(measurement.centroid.x(), 0, 'f', 1)
                                         .arg(measurement.centroid.y(), 0, 'f', 1);
        const QString sizeText = QStringLiteral("%1 x %2")
                                     .arg(measurement.width, 0, 'f', 0)
                                     .arg(measurement.height, 0, 'f', 0);
        const QString minMaxText = QStringLiteral("%1 / %2")
                                       .arg(measurement.minHeightValue, 0, 'f', 1)
                                       .arg(measurement.maxHeightValue, 0, 'f', 1);
        const QString roiText = measurement.insideRoi
            ? QStringLiteral("100%")
            : QStringLiteral("%1%").arg(measurement.roiOverlapRatio * 100.0, 0, 'f', 1);

        auto *idItem = new QTableWidgetItem(QString::number(measurement.id));
        idItem->setData(Qt::UserRole, measurement.id);
        m_measurementTable->setItem(row, 0, idItem);
        m_measurementTable->setItem(row, 1, new QTableWidgetItem(QString::number(measurement.area, 'f', 1)));
        m_measurementTable->setItem(row, 2, new QTableWidgetItem(QString::number(measurement.perimeter, 'f', 1)));
        m_measurementTable->setItem(row, 3, new QTableWidgetItem(sizeText));
        m_measurementTable->setItem(row, 4, new QTableWidgetItem(QString::number(measurement.aspectRatio, 'f', 2)));
        m_measurementTable->setItem(row, 5, new QTableWidgetItem(QString::number(measurement.circularity, 'f', 3)));
        m_measurementTable->setItem(row, 6, new QTableWidgetItem(centroidText));
        m_measurementTable->setItem(row, 7, new QTableWidgetItem(QString::number(measurement.meanHeightValue, 'f', 1)));
        m_measurementTable->setItem(row, 8, new QTableWidgetItem(minMaxText));
        m_measurementTable->setItem(row, 9, new QTableWidgetItem(roiText));
        m_measurementTable->setItem(row, 10, new QTableWidgetItem(boundsText));
    }

    setMeasurementTableSelection(m_currentResult.selection.selectedContourId);
}

void MainWindow::updateStatus()
{
    if (!m_currentResult.isValid()) {
        m_statusLabel->setText(QStringLiteral("请选择一张图片开始 2D/3D 图像分析"));
        return;
    }

    QString pointText = QStringLiteral("未选择");
    if (m_currentResult.selection.hasActivePoint) {
        pointText = QStringLiteral("(%1, %2)").arg(m_currentResult.selection.activePoint.x()).arg(m_currentResult.selection.activePoint.y());
    }

    m_statusLabel->setText(
        QStringLiteral("文件: %1 | 图像: %2 x %3 | 轮廓: %4 | ROI: %5 | 联动点: %6 | 选中轮廓: %7")
            .arg(QFileInfo(m_currentResult.sourcePath).fileName())
            .arg(m_currentResult.summary.imageSize.width())
            .arg(m_currentResult.summary.imageSize.height())
            .arg(m_currentResult.summary.contourCount)
            .arg(m_currentResult.selection.roiApplied ? QStringLiteral("已启用") : QStringLiteral("未启用"))
            .arg(pointText)
            .arg(m_currentResult.selection.selectedContourId >= 0 ? QString::number(m_currentResult.selection.selectedContourId) : QStringLiteral("无")));
}

void MainWindow::updateDebugPanel()
{
    if (!m_currentResult.isValid()) {
        m_imageSizeValueLabel->setText(QStringLiteral("-"));
        m_pointValueLabel->setText(QStringLiteral("-"));
        m_pointHeightValueLabel->setText(QStringLiteral("-"));
        m_roiValueLabel->setText(QStringLiteral("-"));
        m_selectedContourValueLabel->setText(QStringLiteral("-"));
        return;
    }

    m_imageSizeValueLabel->setText(QStringLiteral("%1 x %2")
                                       .arg(m_currentResult.summary.imageSize.width())
                                       .arg(m_currentResult.summary.imageSize.height()));

    if (m_currentResult.selection.hasActivePoint) {
        m_pointValueLabel->setText(QStringLiteral("(%1, %2)")
                                       .arg(m_currentResult.selection.activePoint.x())
                                       .arg(m_currentResult.selection.activePoint.y()));
        if (m_currentResult.summary.hasSelectedPointValue) {
            m_pointHeightValueLabel->setText(QStringLiteral("%1 / %2")
                                                 .arg(m_currentResult.summary.selectedPointValue, 0, 'f', 1)
                                                 .arg(m_currentResult.summary.selectedPointValue * m_parameters.heightScale, 0, 'f', 1));
        } else {
            m_pointHeightValueLabel->setText(QStringLiteral("-"));
        }
    } else {
        m_pointValueLabel->setText(QStringLiteral("未选择"));
        m_pointHeightValueLabel->setText(QStringLiteral("-"));
    }

    if (m_currentResult.selection.roiApplied) {
        const QRect &roi = m_currentResult.selection.roiRect;
        QString roiText = QStringLiteral("%1,%2 %3x%4")
                              .arg(roi.x())
                              .arg(roi.y())
                              .arg(roi.width())
                              .arg(roi.height());
        if (m_currentResult.summary.hasRoiMeanValue) {
            roiText += QStringLiteral(" | mean %1").arg(m_currentResult.summary.roiMeanValue, 0, 'f', 1);
        }
        m_roiValueLabel->setText(roiText);
    } else {
        m_roiValueLabel->setText(QStringLiteral("未启用"));
    }

    if (const ContourMeasurement *selected = m_currentResult.findContourById(m_currentResult.selection.selectedContourId)) {
        m_selectedContourValueLabel->setText(QStringLiteral("#%1 | A=%2 | H=%3")
                                                 .arg(selected->id)
                                                 .arg(selected->area, 0, 'f', 1)
                                                 .arg(selected->meanHeightValue, 0, 'f', 1));
    } else {
        m_selectedContourValueLabel->setText(QStringLiteral("无"));
    }
}

void MainWindow::exportResults()
{
    if (!m_currentResult.isValid()) {
        return;
    }

    const QString targetDirPath = QFileDialog::getExistingDirectory(this, QStringLiteral("选择导出目录"));
    if (targetDirPath.isEmpty()) {
        return;
    }

    QDir targetDir(targetDirPath);
    const QString baseName = QFileInfo(m_currentResult.sourcePath).completeBaseName();

    const QString grayPath = targetDir.filePath(baseName + "_gray.png");
    const QString edgePath = targetDir.filePath(baseName + "_edge.png");
    const QString overlayPath = targetDir.filePath(baseName + "_contours.png");
    const QString pseudoPath = targetDir.filePath(baseName + "_pseudo_height.png");
    const QString jsonPath = targetDir.filePath(baseName + "_analysis.json");

    CvQtUtils::matToQImage(m_currentResult.images.grayImage).save(grayPath);
    CvQtUtils::matToQImage(m_currentResult.images.edgeImage).save(edgePath);
    CvQtUtils::matToQImage(m_currentResult.images.contourOverlay).save(overlayPath);
    CvQtUtils::matToQImage(m_currentResult.images.pseudoColorImage).save(pseudoPath);

    const QJsonObject root = m_currentResult.toJson(QJsonObject {
        {"gray", grayPath},
        {"edge", edgePath},
        {"contour_overlay", overlayPath},
        {"pseudo_height", pseudoPath},
    });

    QFile jsonFile(jsonPath);
    if (jsonFile.open(QIODevice::WriteOnly | QIODevice::Truncate)) {
        jsonFile.write(QJsonDocument(root).toJson(QJsonDocument::Indented));
        jsonFile.close();
    }

    QMessageBox::information(this, QStringLiteral("导出完成"), QStringLiteral("结果已导出到:\n%1").arg(targetDirPath));
}

void MainWindow::syncOtherView(InteractiveImageView *sourceView, const ImageViewState &state)
{
    if (m_syncingViewState) {
        return;
    }

    m_syncingViewState = true;
    if (sourceView == m_originalView) {
        m_analysisView->setViewState(state);
    } else {
        m_originalView->setViewState(state);
    }
    m_syncingViewState = false;
}

void MainWindow::handlePointSelected(const QPoint &point)
{
    if (!m_currentResult.isValid()) {
        return;
    }

    m_currentResult.selection.activePoint = point;
    m_currentResult.selection.hasActivePoint = true;
    recomputeAnalysis();
}

void MainWindow::handleRoiChanged(const QRect &roiRect)
{
    if (m_syncingViewState || m_sourceImage.empty()) {
        return;
    }

    {
        QSignalBlocker blocker(m_roiEnabledCheck);
        m_roiEnabledCheck->setChecked(!roiRect.isEmpty());
    }
    m_parameters.roiEnabled = !roiRect.isEmpty();
    m_parameters.roiRect = roiRect;
    recomputeAnalysis();
}

void MainWindow::setSelectedContourId(int contourId)
{
    m_currentResult.selection.selectedContourId = contourId;
    m_originalView->setSelectedContourId(contourId);
    m_analysisView->setSelectedContourId(contourId);
    m_vtkHeightMapWidget->setResult(m_currentResult);
    setMeasurementTableSelection(contourId);
    updateStatus();
    updateDebugPanel();
}

void MainWindow::applyParameterDefaults()
{
    m_parameters = AnalysisParameters::defaults();
    {
        QSignalBlocker blocker1(m_cannyLowSpin);
        QSignalBlocker blocker2(m_cannyHighSpin);
        QSignalBlocker blocker3(m_minContourAreaSpin);
        QSignalBlocker blocker4(m_heightScaleSpin);
        QSignalBlocker blocker5(m_roiEnabledCheck);
        QSignalBlocker blocker6(m_pseudoColorCheck);
        QSignalBlocker blocker7(m_axesCheck);
        m_cannyLowSpin->setValue(m_parameters.cannyThreshold1);
        m_cannyHighSpin->setValue(m_parameters.cannyThreshold2);
        m_minContourAreaSpin->setValue(m_parameters.minContourArea);
        m_heightScaleSpin->setValue(m_parameters.heightScale);
        m_roiEnabledCheck->setChecked(m_parameters.roiEnabled);
        m_pseudoColorCheck->setChecked(m_parameters.showPseudoColor);
        m_axesCheck->setChecked(m_parameters.showAxes);
    }
}

void MainWindow::setMeasurementTableSelection(int contourId)
{
    QSignalBlocker blocker(m_measurementTable);
    m_measurementTable->clearSelection();
    if (contourId < 0) {
        return;
    }

    for (int row = 0; row < m_measurementTable->rowCount(); ++row) {
        QTableWidgetItem *item = m_measurementTable->item(row, 0);
        if (item != nullptr && item->data(Qt::UserRole).toInt() == contourId) {
            m_measurementTable->selectRow(row);
            break;
        }
    }
}
