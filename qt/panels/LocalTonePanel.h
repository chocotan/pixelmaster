#pragma once

#include "pm_engine.h"

#include <QWidget>

class QComboBox;
class QScrollArea;
class ResetSlider;

class LocalTonePanel final : public QWidget {
    Q_OBJECT
public:
    explicit LocalTonePanel(QWidget *parent = nullptr);
    void setAdjustments(const PmAdjustments &adjustments);
    void setPersonCount(int count);

signals:
    void localChanged(int field, int value);

private:
    void addSlider(const QString &name, int field);

    QScrollArea *scroll_ = nullptr;
    QComboBox *mask_ = nullptr;
    QComboBox *semantic_ = nullptr;
    ResetSlider *sliders_[12] = {};
};
