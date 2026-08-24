#pragma once

#include <QSlider>

class QMouseEvent;
class QWheelEvent;

class ResetSlider final : public QSlider {
    Q_OBJECT

public:
    explicit ResetSlider(Qt::Orientation orientation, QWidget *parent = nullptr);

signals:
    void resetRequested();

protected:
    void mouseDoubleClickEvent(QMouseEvent *event) override;
    // Wheel scrolls the enclosing panel, never the slider value. Hijacking
    // the wheel stops panel scrolling dead whenever the cursor crosses one.
    void wheelEvent(QWheelEvent *event) override;
};
