#include "ResetSlider.h"

#include "Theme.h"

#include <QEnterEvent>
#include <QLinearGradient>
#include <QMouseEvent>
#include <QPainter>
#include <QStyle>
#include <QWheelEvent>

#include <algorithm>

ResetSlider::ResetSlider(Qt::Orientation orientation, QWidget *parent)
    : QSlider(orientation, parent) {
    setRange(-100, 100);
    setMouseTracking(true);
    connect(this, &ResetSlider::resetRequested, this, [this] { setValue(defaultValue_); });
}

void ResetSlider::wheelEvent(QWheelEvent *event) { event->ignore(); }

void ResetSlider::enterEvent(QEnterEvent *event) {
    hovered_ = true;
    update();
    QSlider::enterEvent(event);
}

void ResetSlider::leaveEvent(QEvent *event) {
    hovered_ = false;
    update();
    QSlider::leaveEvent(event);
}

void ResetSlider::mouseDoubleClickEvent(QMouseEvent *event) {
    if (event->button() == Qt::LeftButton) {
        emit resetRequested();
        event->accept();
        return;
    }
    QSlider::mouseDoubleClickEvent(event);
}

void ResetSlider::paintEvent(QPaintEvent *event) {
    if (orientation() != Qt::Horizontal || !styleSheet().isEmpty()) {
        QSlider::paintEvent(event);
        return;
    }

    QPainter painter(this);
    painter.setRenderHint(QPainter::Antialiasing, true);

    const int w = width();
    const int h = height();
    constexpr qreal kPad = 7.0;
    const qreal trackWidth = std::max(1.0, w - kPad * 2.0);
    const qreal cy = h * 0.5;
    const qreal grooveH = 5.0;
    const QRectF grooveRect(kPad, cy - grooveH * 0.5, trackWidth, grooveH);

    const bool enabled = isEnabled();
    const int minVal = minimum();
    const int maxVal = maximum();
    const int span = std::max(1, maxVal - minVal);
    const int clampedDefault = std::clamp(defaultValue_, minVal, maxVal);
    const int clampedValue = std::clamp(value(), minVal, maxVal);

    const qreal originT = qreal(clampedDefault - minVal) / qreal(span);
    const qreal valueT = qreal(clampedValue - minVal) / qreal(span);
    const qreal originX = kPad + originT * trackWidth;
    const qreal handleX = kPad + valueT * trackWidth;
    const bool modified = (clampedValue != clampedDefault);

    // 1. Groove background (solid or Lightroom-style color-graded ramp)
    if (!enabled) {
        painter.setPen(QPen(QColor(0x28, 0x28, 0x2E), 1.0));
        painter.setBrush(QColor(0x22, 0x22, 0x27));
        painter.drawRoundedRect(grooveRect, 2.5, 2.5);
    } else if (trackMode_ == TrackMode::Kelvin) {
        QLinearGradient grad(grooveRect.left(), cy, grooveRect.right(), cy);
        grad.setColorAt(0.0, QColor(Theme::Colors::kKelvinCool));
        grad.setColorAt(0.5, QColor(0x3A, 0x3A, 0x42));
        grad.setColorAt(1.0, QColor(Theme::Colors::kKelvinWarm));
        painter.setPen(QPen(QColor(0x1E, 0x1E, 0x24), 1.0));
        painter.setBrush(grad);
        painter.drawRoundedRect(grooveRect, 2.5, 2.5);
    } else if (trackMode_ == TrackMode::Tint) {
        QLinearGradient grad(grooveRect.left(), cy, grooveRect.right(), cy);
        grad.setColorAt(0.0, QColor(Theme::Colors::kTintGreen));
        grad.setColorAt(0.5, QColor(0x3A, 0x3A, 0x42));
        grad.setColorAt(1.0, QColor(Theme::Colors::kTintMagenta));
        painter.setPen(QPen(QColor(0x1E, 0x1E, 0x24), 1.0));
        painter.setBrush(grad);
        painter.drawRoundedRect(grooveRect, 2.5, 2.5);
    } else if (trackMode_ == TrackMode::Vibrance || trackMode_ == TrackMode::Saturation) {
        QLinearGradient grad(grooveRect.left(), cy, grooveRect.right(), cy);
        grad.setColorAt(0.0, QColor(0x46, 0x46, 0x4E));
        grad.setColorAt(0.5, QColor(0x7E, 0x62, 0x58));
        grad.setColorAt(0.8, QColor(0xD9, 0x6B, 0x4E));
        grad.setColorAt(1.0, QColor(0xF2, 0xB4, 0x41));
        painter.setPen(QPen(QColor(0x1E, 0x1E, 0x24), 1.0));
        painter.setBrush(grad);
        painter.drawRoundedRect(grooveRect, 2.5, 2.5);
    } else if (trackMode_ == TrackMode::HslHue ||
               trackMode_ == TrackMode::HslSaturation ||
               trackMode_ == TrackMode::HslLuminance) {
        auto wrapHue = [](double deg) {
            int w = qRound(deg) % 360;
            return w < 0 ? w + 360 : w;
        };
        QLinearGradient grad(grooveRect.left(), cy, grooveRect.right(), cy);
        if (trackMode_ == TrackMode::HslHue) {
            for (int step = 0; step <= 4; ++step) {
                grad.setColorAt(step / 4.0,
                                QColor::fromHsl(wrapHue(hueDegrees_ - 35.0 + step * 17.5), 215, 118));
            }
        } else if (trackMode_ == TrackMode::HslSaturation) {
            grad.setColorAt(0.0, QColor(0x42, 0x42, 0x4A));
            grad.setColorAt(0.5, QColor::fromHsl(wrapHue(hueDegrees_), 125, 112));
            grad.setColorAt(1.0, QColor::fromHsl(wrapHue(hueDegrees_), 235, 124));
        } else {
            grad.setColorAt(0.0, QColor(0x18, 0x18, 0x1D));
            grad.setColorAt(0.5, QColor::fromHsl(wrapHue(hueDegrees_), 215, 118));
            grad.setColorAt(1.0, QColor(0xF0, 0xF0, 0xF5));
        }
        painter.setPen(QPen(QColor(0x1E, 0x1E, 0x24), 1.0));
        painter.setBrush(grad);
        painter.drawRoundedRect(grooveRect, 2.5, 2.5);
    } else {
        painter.setPen(QPen(QColor(0x22, 0x22, 0x28), 1.0));
        painter.setBrush(QColor(0x30, 0x30, 0x37));
        painter.drawRoundedRect(grooveRect, 2.5, 2.5);

        // Active fill bar from defaultValue_ (zero origin) to current value
        if (modified) {
            const qreal leftX = std::min(originX, handleX);
            const qreal rightX = std::max(originX, handleX);
            const QRectF fillRect(leftX, cy - grooveH * 0.5, std::max(1.5, rightX - leftX), grooveH);
            QColor fillColor = hovered_ || isSliderDown()
                                   ? QColor(Theme::Colors::kAccentHover)
                                   : QColor(Theme::Colors::kAccent);
            painter.setPen(Qt::NoPen);
            painter.setBrush(fillColor);
            painter.drawRoundedRect(fillRect, 2.0, 2.0);
        }
    }

    // 2. Origin / center tick mark so the neutral reset point is always visible
    if (enabled && minVal < maxVal) {
        painter.setPen(QPen(modified ? QColor(0x8E, 0x8E, 0x9A) : QColor(0x5E, 0x5E, 0x68), 1.2));
        painter.drawLine(QPointF(originX, cy - 4.5), QPointF(originX, cy + 4.5));
    }

    // 3. Focus ring
    if (hasFocus() && enabled) {
        painter.setPen(QPen(QColor(255, 221, 76, 110), 1.0));
        painter.setBrush(Qt::NoBrush);
        painter.drawRoundedRect(QRectF(0.5, 0.5, w - 1.0, h - 1.0), 4.0, 4.0);
    }

    // 4. Precision circular studio knob
    const qreal knobRadius = (hovered_ || isSliderDown()) ? 6.5 : 6.0;
    const QPointF knobCenter(handleX, cy);

    if (!enabled) {
        painter.setPen(QPen(QColor(0x1A, 0x1A, 0x1E), 1.0));
        painter.setBrush(QColor(0x52, 0x52, 0x5C));
        painter.drawEllipse(knobCenter, knobRadius, knobRadius);
        return;
    }

    // Subtle outer halo when hovered, dragged, or modified
    if (hovered_ || isSliderDown()) {
        painter.setPen(Qt::NoPen);
        painter.setBrush(QColor(255, 221, 76, 48));
        painter.drawEllipse(knobCenter, knobRadius + 3.0, knobRadius + 3.0);
    }

    const bool goldKnob = modified || hovered_ || isSliderDown();
    const QColor knobFill = goldKnob ? QColor(Theme::Colors::kAccent) : QColor(0xE8, 0xE8, 0xEE);
    const QColor knobBorder = goldKnob ? QColor(0x14, 0x14, 0x16) : QColor(0x18, 0x18, 0x1C);
    painter.setPen(QPen(knobBorder, 1.4));
    painter.setBrush(knobFill);
    painter.drawEllipse(knobCenter, knobRadius, knobRadius);

    // Tactile inner center dot
    painter.setPen(Qt::NoPen);
    painter.setBrush(goldKnob ? QColor(0x14, 0x14, 0x16) : QColor(0x3A, 0x3A, 0x42));
    painter.drawEllipse(knobCenter, 1.8, 1.8);
}
