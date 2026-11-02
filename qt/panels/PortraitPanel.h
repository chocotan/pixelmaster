#pragma once

#include "PortraitControls.h"

#include <QWidget>
#include <array>

class QComboBox;
class QLabel;
class QScrollArea;
class QSpinBox;
class QStackedWidget;
class ResetSlider;

class PortraitPanel final : public QWidget {
    Q_OBJECT
public:
    explicit PortraitPanel(QWidget *parent = nullptr);
    void setAdjustments(const PmAdjustments &adjustments);
    void setAnalysisState(int faceCount, const QString &status);

signals:
    void portraitChanged(int field, int value);
    void targetChanged(int faceIndex);

private:
    QComboBox *target_ = nullptr;
    QLabel *status_ = nullptr;
    QStackedWidget *sections_ = nullptr;
    std::array<ResetSlider *, kPortraitControls.size()> sliders_ = {};
    std::array<QSpinBox *, kPortraitControls.size()> values_ = {};
};
