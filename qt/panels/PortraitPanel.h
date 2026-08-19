#pragma once

#include "pm_engine.h"

#include <QWidget>

class QComboBox;
class QLabel;
class QScrollArea;
class ResetSlider;

class PortraitPanel final : public QWidget {
    Q_OBJECT
public:
    explicit PortraitPanel(QWidget *parent = nullptr);
    void setAdjustments(const PmAdjustments &adjustments);
    void setAnalysisState(int faceCount, const QString &status);

signals:
    void portraitChanged(int field, int value);
    void reshapeChanged(int field, int value);
    void targetChanged(int faceIndex);

private:
    void addSlider(const QString &name, int field);
    void addReshapeSlider(const QString &name, int field);

    QScrollArea *scroll_ = nullptr;
    QComboBox *target_ = nullptr;
    QLabel *status_ = nullptr;
    ResetSlider *sliders_[10] = {};
    ResetSlider *reshapeSliders_[10] = {};
};
