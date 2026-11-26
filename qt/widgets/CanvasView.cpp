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

bool CanvasView::nearSplitDivider(const QPointF &widgetPos) const {
    if (!splitCompare_ || comparisonImage_.isNull() || image_.isNull()) return false;
    const QRectF target = imageRect();
    if (target.width() < 24.0 || target.height() < 24.0) return false;
    if (widgetPos.y() < target.top() - 8.0 || widgetPos.y() > target.bottom() + 8.0) return false;
    const qreal splitX = target.left() + target.width() * splitRatio_;
    return std::abs(widgetPos.x() - splitX) <= 12.0;
}

void CanvasView::paintEvent(QPaintEvent *) {
    QPainter painter(this);
    painter.fillRect(rect(), QColor(Theme::Colors::kCanvas));
    if (image_.isNull()) return;
    const QRectF target = imageRect();
    painter.setRenderHint(QPainter::Antialiasing, true);
    // Darkroom ambient stage shadow & crisp inner mat border.
    painter.setBrush(Qt::NoBrush);
    painter.setPen(QPen(QColor(0, 0, 0, 95), 1.0));
    painter.drawRect(target.adjusted(-2.0, -2.0, 2.0, 2.0));
    painter.setPen(QPen(QColor(0, 0, 0, 48), 2.0));
    painter.drawRect(target.adjusted(-4.0, -4.0, 4.0, 4.0));
    painter.setPen(QPen(QColor(0x2E, 0x2E, 0x38), 1.0));
    painter.drawRect(target.adjusted(-1.0, -1.0, 0.0, 0.0));

    painter.setRenderHint(QPainter::SmoothPixmapTransform, true);
    painter.drawImage(target, image_);

    if (splitCompare_ && !comparisonImage_.isNull() && target.width() >= 16.0) {
        const qreal splitX = target.left() + target.width() * splitRatio_;
        painter.save();
        painter.setClipRect(QRectF(target.left(), target.top(),
                                   splitX - target.left(), target.height()));
        bool invertible = false;
        const auto sourceToOutput = outputToSource_.inverted(&invertible);
        if (invertible && !outputToSource_.isIdentity()) {
            const QPolygonF srcQuad{target.topLeft(), target.topRight(),
                                    target.bottomRight(), target.bottomLeft()};
            QPolygonF outQuad;
            for (const QPointF &pt : {QPointF(0, 0), QPointF(1, 0), QPointF(1, 1), QPointF(0, 1)}) {
                const auto uv = sourceToOutput.map(pt);
                outQuad << QPointF(target.x() + uv.x() * target.width(),
                                   target.y() + uv.y() * target.height());
            }
            QTransform mapping;
            if (QTransform::quadToQuad(srcQuad, outQuad, mapping))
                painter.setWorldTransform(mapping, true);
        }
        painter.drawImage(target, comparisonImage_);
        painter.restore();

        // Divider shadow + PixCake Studio gold split line + circular handle.
        painter.save();
        painter.setClipRect(target.adjusted(-16.0, 0.0, 16.0, 0.0));
        painter.setPen(QPen(QColor(0, 0, 0, 165), 3.0));
        painter.drawLine(QPointF(splitX, target.top()), QPointF(splitX, target.bottom()));
        painter.setPen(QPen(QColor(Theme::Colors::kAccent), 1.5));
        painter.drawLine(QPointF(splitX, target.top()), QPointF(splitX, target.bottom()));

        const QPointF center(splitX, target.center().y());
        painter.setBrush(QColor(0x18, 0x18, 0x1E, 235));
        painter.setPen(QPen(QColor(Theme::Colors::kAccent), 1.5));
        painter.drawEllipse(center, 13.0, 13.0);
        painter.setPen(QPen(QColor(Theme::Colors::kAccent), 1.6, Qt::SolidLine,
                            Qt::RoundCap, Qt::RoundJoin));
        painter.drawPolyline(QPolygonF{
            center + QPointF(-2.5, -4.0), center + QPointF(-6.0, 0.0), center + QPointF(-2.5, 4.0)});
        painter.drawPolyline(QPolygonF{
            center + QPointF(2.5, -4.0), center + QPointF(6.0, 0.0), center + QPointF(2.5, 4.0)});

        if (target.width() >= 180.0 && target.height() >= 80.0) {
            QFont badgeFont = font();
            badgeFont.setPixelSize(11);
            badgeFont.setWeight(QFont::DemiBold);
            painter.setFont(badgeFont);
            auto drawBadge = [&](const QRectF &box, const QString &text, bool accent) {
                painter.setPen(QPen(accent ? QColor(0x6E, 0x5F, 0x28, 210)
                                           : QColor(0x3C, 0x3C, 0x48, 210), 1.0));
                painter.setBrush(accent ? QColor(0x22, 0x1F, 0x14, 215)
                                        : QColor(0x16, 0x16, 0x1B, 215));
                painter.drawRoundedRect(box, 4.0, 4.0);
                painter.setPen(accent ? QColor(Theme::Colors::kAccent)
                                      : QColor(Theme::Colors::kText));
                painter.drawText(box, Qt::AlignCenter, text);
            };
            if (splitX - target.left() > 58.0)
                drawBadge(QRectF(target.left() + 10.0, target.top() + 10.0, 44.0, 22.0),
                          tr("原图"), false);
            if (target.right() - splitX > 66.0)
                drawBadge(QRectF(target.right() - 62.0, target.top() + 10.0, 52.0, 22.0),
                          tr("精修后"), true);
        }
        painter.restore();
    }

    if (!overlay_.isNull() || editPaintHook_) {
        painter.save();
        painter.setClipRect(target);
        bool invertible = false;
        const auto sourceToOutput = outputToSource_.inverted(&invertible);
        if (invertible && !outputToSource_.isIdentity()) {
            const QPolygonF source{target.topLeft(), target.topRight(), target.bottomRight(), target.bottomLeft()};
            QPolygonF output;
            for (const QPointF &point : {QPointF(0, 0), QPointF(1, 0), QPointF(1, 1), QPointF(0, 1)}) {
                const auto uv = sourceToOutput.map(point);
                output << QPointF(target.x() + uv.x() * target.width(), target.y() + uv.y() * target.height());
            }
            QTransform mapping;
            if (QTransform::quadToQuad(source, output, mapping)) painter.setWorldTransform(mapping, true);
        }
        if (!overlay_.isNull()) painter.drawImage(target, overlay_);
        if (editPaintHook_) editPaintHook_(painter, target);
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

QPointF CanvasView::toEditImage(const QPointF &widgetPos) const {
    const auto point = toImage(widgetPos);
    if (image_.isNull()) return point;
    const auto source = outputToSource_.map(QPointF(point.x() / image_.width(), point.y() / image_.height()));
    return {source.x() * image_.width(), source.y() * image_.height()};
}

qreal CanvasView::imageUnitsPerWidgetPixel() const {
    const qreal scale = fitScale() * zoom_;
    return scale > 0.0 ? 1.0 / scale : 1.0;
}

QPointF CanvasView::sourceTolerance(qreal widgetPixels) const {
    const auto target = imageRect();
    if (target.isEmpty()) return {};
    const qreal dx = widgetPixels / target.width();
    const qreal dy = widgetPixels / target.height();
    return {std::hypot(outputToSource_.m11() * dx, outputToSource_.m21() * dy),
            std::hypot(outputToSource_.m12() * dx, outputToSource_.m22() * dy)};
}

void CanvasView::mousePressEvent(QMouseEvent *event) {
    if (event->button() == Qt::LeftButton && !image_.isNull()) {
        if (editHooks_.press && editHooks_.press(toEditImage(event->position()))) {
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
        if (nearSplitDivider(event->position())) {
            splitDragging_ = true;
            setCursor(Qt::SplitHCursor);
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
        editHooks_.hover(toEditImage(event->position()));
        update();
    }
    if (editDragging_) {
        if (editHooks_.move) editHooks_.move(toEditImage(event->position()));
        event->accept();
        return;
    }
    if (hookDragging_) {
        if (moveHook_) moveHook_(event->position() - dragStart_);
        event->accept();
        return;
    }
    if (splitDragging_) {
        const QRectF target = imageRect();
        if (target.width() > 1.0)
            setSplitRatio((event->position().x() - target.left()) / target.width());
        event->accept();
        return;
    }
    if (!dragging_) {
        if (!editHooks_.press && !pressHook_) {
            if (nearSplitDivider(event->position()))
                setCursor(Qt::SplitHCursor);
            else
                unsetCursor();
        }
        return;
    }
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
    if (event->button() == Qt::LeftButton && splitDragging_) {
        splitDragging_ = false;
        if (!nearSplitDivider(event->position())) unsetCursor();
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
