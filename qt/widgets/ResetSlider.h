#pragma once

#include <QSlider>

class QEnterEvent;
class QEvent;
class QMouseEvent;
class QPaintEvent;
class QWheelEvent;

class ResetSlider final : public QSlider {
    Q_OBJECT

public:
    enum class TrackMode {
        Default,
        Kelvin,
        Tint,
        Vibrance,
        Saturation,
        HslHue,
        HslSaturation,
        HslLuminance,
    };

    explicit ResetSlider(Qt::Orientation orientation, QWidget *parent = nullptr);
    void setDefaultValue(int value) {
        defaultValue_ = value;
        update();
    }
    int defaultValue() const { return defaultValue_; }
    void setTrackMode(TrackMode mode) {
        trackMode_ = mode;
        update();
    }
    TrackMode trackMode() const { return trackMode_; }
    void setHueDegrees(int degrees) {
        hueDegrees_ = degrees;
        update();
    }
    int hueDegrees() const { return hueDegrees_; }

signals:
    void resetRequested();

protected:
    void mouseDoubleClickEvent(QMouseEvent *event) override;
    // Wheel scrolls the enclosing panel, never the slider value. Hijacking
    // the wheel stops panel scrolling dead whenever the cursor crosses one.
    void wheelEvent(QWheelEvent *event) override;
    void enterEvent(QEnterEvent *event) override;
    void leaveEvent(QEvent *event) override;
    void paintEvent(QPaintEvent *event) override;

private:
    int defaultValue_ = 0;
    int hueDegrees_ = 0;
    TrackMode trackMode_ = TrackMode::Default;
    bool hovered_ = false;
};
