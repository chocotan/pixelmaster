#include "CanvasView.h"

#include "Theme.h"

#include <QMouseEvent>
#include <QPainter>
#include <QWheelEvent>

#include <cmath>

CanvasView::CanvasView(QWidget *parent) : QWidget(parent) {
    setMinimumSize(1, 1);
    setMouseTracking(true);
    setFocusPolicy(Qt::StrongFocus);
}

void CanvasView::setImage(const QImage &image) {
    const bool first = image_.isNull();
    image_ = image;
    if (first) resetView();
    update();
}

void CanvasView::setZoom(qreal zoom) {
    zoom_ = qBound(0.2, zoom, 16.0);
    pan_ = {};
    update();
    if (zoomCallback_) zoomCallback_(zoom_);
}

void CanvasView::resetView() {
    setZoom(1.0);
}

qreal CanvasView::fitScale() const {
    if (image_.isNull() || image_.width() <= 0 || image_.height() <= 0) return 1.0;
    return qMin(width() / static_cast<qreal>(image_.width()),
                height() / static_cast<qreal>(image_.height()));
}

QRectF CanvasView::imageRect() const {
    if (image_.isNull()) return {};
    const qreal scale = fitScale() * zoom_;
    const QSizeF size(image_.width() * scale, image_.height() * scale);
    const QPointF origin((width() - size.width()) * 0.5 + pan_.x(),
                         (height() - size.height()) * 0.5 + pan_.y());
    return {origin, size};
}

void CanvasView::paintEvent(QPaintEvent *) {
    QPainter painter(this);
    painter.fillRect(rect(), QColor(Theme::Colors::kCanvas));
    if (image_.isNull()) return;
    const QRectF target = imageRect();
    painter.setRenderHint(QPainter::SmoothPixmapTransform, true);
    painter.drawImage(target, image_);
    if (!overlay_.isNull()) {
        painter.setRenderHint(QPainter::SmoothPixmapTransform, true);
        painter.drawImage(target, overlay_);
    }
    if (editPaintHook_) {
        painter.save();
        editPaintHook_(painter, target);
        painter.restore();
    }
}

void CanvasView::wheelEvent(QWheelEvent *event) {
    if (image_.isNull() || event->angleDelta().y() == 0) {
        event->ignore();
        return;
    }
    const QRectF before = imageRect();
    const qreal oldScale = fitScale() * zoom_;
    if (oldScale <= 0.0) return;
    const QPointF imagePoint = (event->position() - before.topLeft()) / oldScale;
    const qreal factor = std::pow(1.0015, event->angleDelta().y());
    const qreal next = qBound(0.2, zoom_ * factor, 16.0);
    if (qFuzzyCompare(next, zoom_)) return;
    zoom_ = next;
    const qreal newScale = fitScale() * zoom_;
    const QSizeF newSize(image_.width() * newScale, image_.height() * newScale);
    const QPointF centered((width() - newSize.width()) * 0.5,
                           (height() - newSize.height()) * 0.5);
    pan_ = event->position() - imagePoint * newScale - centered;
    update();
    if (zoomCallback_) zoomCallback_(zoom_);
    event->accept();
}

QPointF CanvasView::toImage(const QPointF &widgetPos) const {
    const qreal scale = fitScale() * zoom_;
    if (scale <= 0.0) return {};
    return (widgetPos - imageRect().topLeft()) / scale;
}

qreal CanvasView::imageUnitsPerWidgetPixel() const {
    const qreal scale = fitScale() * zoom_;
    return scale > 0.0 ? 1.0 / scale : 1.0;
}

void CanvasView::mousePressEvent(QMouseEvent *event) {
    if (event->button() == Qt::LeftButton && !image_.isNull()) {
        if (editHooks_.press && editHooks_.press(toImage(event->position()))) {
            editDragging_ = true;
            event->accept();
            return;
        }
        if (pressHook_ && pressHook_(toImage(event->position()))) {
            hookDragging_ = true;
            dragStart_ = event->position();
            event->accept();
            return;
        }
        dragging_ = true;
        dragStart_ = event->position();
        panStart_ = pan_;
        setCursor(Qt::ClosedHandCursor);
        event->accept();
    }
}

void CanvasView::mouseMoveEvent(QMouseEvent *event) {
    if (!image_.isNull() && editHooks_.hover) {
        editHooks_.hover(toImage(event->position()));
        update();
    }
    if (editDragging_) {
        if (editHooks_.move) editHooks_.move(toImage(event->position()));
        event->accept();
        return;
    }
    if (hookDragging_) {
        if (moveHook_) moveHook_(event->position() - dragStart_);
        event->accept();
        return;
    }
    if (!dragging_) return;
    pan_ = panStart_ + event->position() - dragStart_;
    update();
    event->accept();
}

void CanvasView::leaveEvent(QEvent *event) {
    if (editHooks_.hover) editHooks_.hover(QPointF(-1.0, -1.0));
    update();
    QWidget::leaveEvent(event);
}

void CanvasView::mouseReleaseEvent(QMouseEvent *event) {
    if (event->button() == Qt::LeftButton && editDragging_) {
        editDragging_ = false;
        if (editHooks_.release) editHooks_.release();
        event->accept();
        return;
    }
    if (event->button() == Qt::LeftButton && hookDragging_) {
        hookDragging_ = false;
        if (releaseHook_) releaseHook_();
        event->accept();
        return;
    }
    if (event->button() == Qt::LeftButton && dragging_) {
        dragging_ = false;
        unsetCursor();
        event->accept();
    }
}

void CanvasView::mouseDoubleClickEvent(QMouseEvent *event) {
    if (event->button() == Qt::LeftButton) {
        resetView();
        event->accept();
    }
}
