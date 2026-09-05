#pragma once

#include <QWidget>

class QLabel;
class QTabBar;
class ResetSlider;

// Compact 8-color x 3-component (色相/饱和度/明亮度) HSL editor, sharing the
// engine's sector order with AdjustmentPanel but owning its own values so it
// can drive per-record local HSL without touching global state.
class HslGrid final : public QWidget {
    Q_OBJECT

public:
    explicit HslGrid(QWidget *parent = nullptr);

    int value(int sector, int component) const;
    void setValue(int sector, int component, int value);
    void reset();

signals:
    void changed(int sector, int component, int value);

private:
    void loadComponent(int component);

    QTabBar *componentTabs_ = nullptr;
    ResetSlider *sliders_[8] = {};
    QLabel *valueLabels_[8] = {};
    int values_[8][3] = {{0}};
};
