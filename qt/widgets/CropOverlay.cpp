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
    painter.fillPath(scrim, QColor(8, 8, 10, 162));

    // Rule-of-thirds composition lines (subtle dark shadow + crisp translucent white)
    painter.setBrush(Qt::NoBrush);
    for (double t : {1.0 / 3.0, 2.0 / 3.0}) {
        const QPointF v0 = corners[0] + (corners[1] - corners[0]) * t;
        const QPointF v1 = corners[3] + (corners[2] - corners[3]) * t;
        const QPointF h0 = corners[0] + (corners[3] - corners[0]) * t;
        const QPointF h1 = corners[1] + (corners[2] - corners[1]) * t;
        painter.setPen(QPen(QColor(0, 0, 0, 110), 2.0));
        painter.drawLine(v0, v1);
        painter.drawLine(h0, h1);
        painter.setPen(QPen(QColor(255, 255, 255, 115), 0.9));
        painter.drawLine(v0, v1);
        painter.drawLine(h0, h1);
    }

    // Main crop frame
    painter.setPen(QPen(QColor(0, 0, 0, 185), 3.0));
    painter.drawPolygon(corners);
    painter.setPen(QPen(QColor(255, 255, 255, 235), 1.2));
    painter.drawPolygon(corners);

    // L-shaped studio corner brackets (handles 1, 3, 5, 7 -> indices 0, 2, 4, 6)
    for (int k = 0; k < 4; ++k) {
        const int handleId = k * 2 + 1;
        const QPointF origin = corners[k];
        const QPointF dirPrev = corners[(k + 3) % 4] - origin;
        const QPointF dirNext = corners[(k + 1) % 4] - origin;
        const double lenPrev = std::hypot(dirPrev.x(), dirPrev.y());
        const double lenNext = std::hypot(dirNext.x(), dirNext.y());
        if (lenPrev < 1.0 || lenNext < 1.0) continue;
        const double armPrev = std::min(16.0, lenPrev * 0.28);
        const double armNext = std::min(16.0, lenNext * 0.28);
        QPainterPath bracket;
        bracket.moveTo(origin + dirPrev * (armPrev / lenPrev));
        bracket.lineTo(origin);
        bracket.lineTo(origin + dirNext * (armNext / lenNext));
        painter.setPen(QPen(QColor(0, 0, 0, 175), 5.0, Qt::SolidLine, Qt::RoundCap, Qt::MiterJoin));
        painter.drawPath(bracket);
        const QColor fg = (handle_ == handleId) ? QColor(0xFF, 0xDD, 0x4C) : QColor(255, 255, 255);
        painter.setPen(QPen(fg, 3.0, Qt::SolidLine, Qt::RoundCap, Qt::MiterJoin));
        painter.drawPath(bracket);
    }

    // Midpoint edge pill bars (handles 2, 4, 6, 8 -> indices 1, 3, 5, 7)
    for (int k = 0; k < 4; ++k) {
        const int ptIdx = k * 2 + 1;
        const int handleId = ptIdx + 1;
        const QPointF mid = screen(points[ptIdx]);
        const QPointF edgeDir = corners[(k + 1) % 4] - corners[k];
        const double edgeLen = std::hypot(edgeDir.x(), edgeDir.y());
        if (edgeLen < 24.0) continue;
        const QPointF unit = edgeDir / edgeLen;
        const double halfBar = std::min(8.0, edgeLen * 0.14);
        painter.setPen(QPen(QColor(0, 0, 0, 175), 5.0, Qt::SolidLine, Qt::RoundCap));
        painter.drawLine(mid - unit * halfBar, mid + unit * halfBar);
        const QColor fg = (handle_ == handleId) ? QColor(0xFF, 0xDD, 0x4C) : QColor(255, 255, 255);
        painter.setPen(QPen(fg, 3.0, Qt::SolidLine, Qt::RoundCap));
        painter.drawLine(mid - unit * halfBar, mid + unit * halfBar);
    }
    painter.restore();
}
