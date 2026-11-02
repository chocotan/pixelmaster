#include "ResetSlider.h"

#include <QMouseEvent>
#include <QWheelEvent>

ResetSlider::ResetSlider(Qt::Orientation orientation, QWidget *parent)
    : QSlider(orientation, parent) {
    setRange(-100, 100);
    connect(this, &ResetSlider::resetRequested, this, [this] { setValue(defaultValue_); });
}

void ResetSlider::wheelEvent(QWheelEvent *event) { event->ignore(); }

void ResetSlider::mouseDoubleClickEvent(QMouseEvent *event) {
    if (event->button() == Qt::LeftButton) {
        emit resetRequested();
        event->accept();
        return;
    }
    QSlider::mouseDoubleClickEvent(event);
}
