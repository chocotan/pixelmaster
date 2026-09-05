#pragma once

#include "pm_engine.h"

#include <QWidget>

class QComboBox;
class QLabel;
class QScrollArea;
class ResetSlider;
class ToolGroup;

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
    QScrollArea *scroll_ = nullptr;
    QComboBox *target_ = nullptr;
    QLabel *status_ = nullptr;
    ToolGroup *blemishGroup_ = nullptr;
    ToolGroup *smoothingGroup_ = nullptr;
    ResetSlider *blemishSlider_ = nullptr;
    ResetSlider *neutralGraySlider_ = nullptr;
    ResetSlider *waterySlider_ = nullptr;
    QLabel *blemishValue_ = nullptr;
    QLabel *neutralGrayValue_ = nullptr;
    QLabel *wateryValue_ = nullptr;
};
