#include "CropOverlay.h"
#include "CropPanel.h"

#include <QJsonArray>
#include <QPainter>
#include <QPainterPath>
#include <cmath>

CropOverlay::CropOverlay(CropPanel *panel, QObject *parent) : QObject(parent), panel_(panel) {
    connect(panel_, &CropPanel::previewChanged, this, &CropOverlay::repaintRequested);
    connect(panel_, &CropPanel::transactionStarted, this, [this] { handle_ = -1; emit repaintRequested(); });
    connect(panel_, &CropPanel::applied, this, [this] { handle_ = -1; emit repaintRequested(); });
    connect(panel_, &CropPanel::cancelled, this, [this] { handle_ = -1; emit repaintRequested(); });
}

QPolygonF CropOverlay::handles() const {
    QPolygonF points;
    for (const auto &value : panel_->geometry().value("handles").toArray()) {
        const auto p = value.toArray();
        if (p.size() == 2) points << QPointF(p[0].toDouble(), p[1].toDouble());
    }
    return points;
}

int CropOverlay::hitTest(QPointF point, QSizeF display) const {
    if (!panel_->isActive() || !std::isfinite(point.x()) || !std::isfinite(point.y()) ||
        !std::isfinite(display.width()) || !std::isfinite(display.height()) ||
        display.width() <= 0 || display.height() <= 0) return -1;
    const auto points = handles();
    if (points.size() != 8) return -1;
    for (int i = 0; i < points.size(); ++i) {
        const auto d = points[i] - point;
        if (std::hypot(d.x() * display.width(), d.y() * display.height()) <= 10.0) return i + 1;
    }
    QPolygonF polygon;
    for (int i = 0; i < 8; i += 2) polygon << points[i];
    return polygon.containsPoint(point, Qt::OddEvenFill) ? 0 : -1;
}

bool CropOverlay::press(QPointF point, QSizeF display) {
    handle_ = hitTest(point, display);
    if (handle_ < 0) return false;
    dragStart_ = panel_->draft();
    pressPoint_ = point;
    return true;
}

void CropOverlay::move(QPointF point) {
    if (handle_ >= 0 && panel_->isActive()) panel_->drag(dragStart_, handle_, point - pressPoint_);
}

void CropOverlay::release() {
    if (handle_ < 0) return;
    handle_ = -1;
    panel_->finishInteraction();
}

bool CropOverlay::handleKey(int key) { return panel_->handleKey(key); }

Qt::CursorShape CropOverlay::hover(QPointF point, QSizeF display) const {
    const int handle = hitTest(point, display);
    if (handle == 0) return Qt::SizeAllCursor;
    if (handle < 0) return Qt::ArrowCursor;
    const auto points = handles();
    const QPointF center = (points[0] + points[4]) * 0.5;
    const QPointF direction = points[handle - 1] - center;
    const int sector = (qRound(std::atan2(direction.y() * display.height(),
                                         direction.x() * display.width()) * 4.0 / std::acos(-1.0)) + 8) % 4;
    switch (sector) {
    case 0: return Qt::SizeHorCursor;
    case 1: return Qt::SizeFDiagCursor;
    case 2: return Qt::SizeVerCursor;
    default: return Qt::SizeBDiagCursor;
    }
}

void CropOverlay::paint(QPainter &painter, const QRectF &imageRect) const {
    if (!panel_->isActive() || imageRect.isEmpty()) return;
    const auto points = handles();
    if (points.size() != 8) return;
    auto screen = [&](QPointF p) { return QPointF(imageRect.left() + p.x() * imageRect.width(),
                                                imageRect.top() + p.y() * imageRect.height()); };
    QPolygonF corners;
    for (int i = 0; i < 8; i += 2) corners << screen(points[i]);
    painter.save();
    painter.setRenderHint(QPainter::Antialiasing);
    painter.setClipRect(imageRect);
    QPainterPath scrim;
    scrim.setFillRule(Qt::OddEvenFill);
    scrim.addRect(imageRect);
    scrim.addPolygon(corners);
    scrim.closeSubpath();
    painter.fillPath(scrim, QColor(0, 0, 0, 136));
    painter.setBrush(Qt::NoBrush);
    painter.setPen(QPen(QColor(0, 0, 0, 190), 3));
    painter.drawPolygon(corners);
    painter.setPen(QPen(Qt::white, 1));
    painter.drawPolygon(corners);
    painter.setPen(QPen(QColor(255, 255, 255, 170), 1));
    for (double t : {1.0 / 3.0, 2.0 / 3.0}) {
        painter.drawLine(corners[0] + (corners[1] - corners[0]) * t,
                         corners[3] + (corners[2] - corners[3]) * t);
        painter.drawLine(corners[0] + (corners[3] - corners[0]) * t,
                         corners[1] + (corners[2] - corners[1]) * t);
    }
    painter.setPen(QPen(Qt::black, 1));
    painter.setBrush(Qt::white);
    for (const auto &p : points) {
        const auto center = screen(p);
        painter.drawRect(QRectF(center.x() - 3, center.y() - 3, 6, 6));
    }
    painter.restore();
}
