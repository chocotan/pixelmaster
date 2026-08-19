#pragma once

#include "pm_engine.h"

#include <QImage>
#include <QWidget>

class QComboBox;
class QScrollArea;
class HistogramWidget;
class ResetSlider;

class AdjustmentPanel final : public QWidget {
    Q_OBJECT

public:
    explicit AdjustmentPanel(QWidget *parent = nullptr);
    void setHistogram(const QImage &image);
    void setAdjustments(const PmAdjustments &adjustments);

signals:
    void sliderChanged(int field, int value, const QString &name);
    void hslChanged(int sector, int component, int value);

private:
    struct Row {
        QString name;
        ResetSlider *slider;
    };

    void addRow(const QString &name, int index);
    void addHslControls();
    void loadHslSector(int sector);

    QScrollArea *scroll_ = nullptr;
    HistogramWidget *histogram_ = nullptr;
    QComboBox *hslSector_ = nullptr;
    ResetSlider *hslSliders_[3] = {nullptr, nullptr, nullptr};
    int hslValues_[8][3] = {{0}};
    QList<Row> rows_;
};
