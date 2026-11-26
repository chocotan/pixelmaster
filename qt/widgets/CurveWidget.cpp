#include "CurveWidget.h"

#include "Theme.h"

#include <QLinearGradient>
#include <QMouseEvent>
#include <QPainter>
#include <QPainterPath>

#include <algorithm>
#include <cmath>

namespace {
constexpr int kHitRadius = 8;
constexpr int kDeleteMargin = 40; // px dragged outside the plot to delete

QColor channelColor(int channel) {
    switch (channel) {
    case 1: return QColor(Theme::Colors::kHistRed);
    case 2: return QColor(Theme::Colors::kHistGreen);
    case 3: return QColor(Theme::Colors::kHistBlue);
    default: return QColor(Theme::Colors::kText);
    }
}

bool isIdentityCurve(const QVector<QPointF> &pts) {
    return pts.size() == 2 &&
           std::abs(pts[0].x()) < 1e-4 && std::abs(pts[0].y()) < 1e-4 &&
           std::abs(pts[1].x() - 1.0) < 1e-4 && std::abs(pts[1].y() - 1.0) < 1e-4;
}

// Monotone cubic Hermite (Fritsch-Carlson); must stay in lockstep with
// pm_engine::natural_cubic_eval so the preview matches the render.
qreal splineEval(const QVector<QPointF> &points, qreal x) {
    const int n = points.size();
    if (n == 0) return x;
    if (n == 1) return points[0].y();
    x = qBound(points.first().x(), x, points.last().x());
    QVector<qreal> tangents(n);
    QVector<qreal> secants(n - 1);
    for (int k = 0; k < n - 1; ++k) {
        const qreal h = qMax(points[k + 1].x() - points[k].x(), 1e-6);
        secants[k] = (points[k + 1].y() - points[k].y()) / h;
    }
    tangents[0] = secants[0];
    tangents[n - 1] = secants[n - 2];
    for (int k = 1; k < n - 1; ++k) {
        tangents[k] = secants[k - 1] * secants[k] <= 0.0
                          ? 0.0
                          : (secants[k - 1] + secants[k]) * 0.5;
    }
    for (int k = 0; k < n - 1; ++k) {
        if (std::abs(secants[k]) > 1e-12) {
            const qreal a = tangents[k] / secants[k];
            const qreal b = tangents[k + 1] / secants[k];
            const qreal s = a * a + b * b;
            if (s > 9.0) {
                const qreal scale = 3.0 / std::sqrt(s);
                tangents[k] = scale * a * secants[k];
                tangents[k + 1] = scale * b * secants[k];
            }
        }
    }
    int seg = 0;
    while (seg + 1 < n && !(points[seg].x() <= x && x <= points[seg + 1].x())) {
        ++seg;
    }
    const QPointF a = points[seg];
    const QPointF b = points[std::min<int>(seg + 1, n - 1)];
    const qreal h = qMax(b.x() - a.x(), 1e-6);
    const qreal t = qBound(0.0, (x - a.x()) / h, 1.0);
    const qreal t2 = t * t;
    const qreal t3 = t2 * t;
    return (2.0 * t3 - 3.0 * t2 + 1.0) * a.y() +
           (t3 - 2.0 * t2 + t) * h * tangents[seg] +
           (-2.0 * t3 + 3.0 * t2) * b.y() +
           (t3 - t2) * h * tangents[std::min<int>(seg + 1, n - 1)];
}
} // namespace

CurveWidget::CurveWidget(QWidget *parent) : QWidget(parent) {
    // Square editor: height always follows width.
    setSizePolicy(QSizePolicy::Expanding, QSizePolicy::Ignored);
    for (auto &points : points_) {
        ensureEndpoints(points);
    }
}

void CurveWidget::ensureEndpoints(QVector<QPointF> &points) {
    if (points.size() < 2 || points.first().x() > 0.0 || points.last().x() < 1.0) {
        points = {{0.0, 0.0}, {1.0, 1.0}};
    }
}

void CurveWidget::setChannel(int channel) {
    channel_ = qBound(0, channel, 3);
    update();
}

void CurveWidget::setPoints(int channel, const QVector<QPointF> &points) {
    if (channel < 0 || channel > 3) return;
    points_[channel] = points;
    ensureEndpoints(points_[channel]);
    if (channel == channel_) update();
}

QVector<QPointF> CurveWidget::points(int channel) const {
    if (channel < 0 || channel > 3) return {};
    return points_[channel];
}

void CurveWidget::setHistogramImage(const QImage &image) {
    QVector<int> bins(256, 0);
    if (!image.isNull()) {
        // Sample at most ~64k pixels; the shape matters, not the counts.
        const int step = std::max(1, (image.width() * image.height()) / 65536);
        int count = 0;
        for (int y = 0; y < image.height(); ++y) {
            for (int x = 0; x < image.width(); ++x) {
                if (count++ % step != 0) continue;
                const QColor color = image.pixelColor(x, y);
                const int luma = qBound(0, qRound(0.2126 * color.red() +
                                                  0.7152 * color.green() +
                                                  0.0722 * color.blue()),
                                        255);
                bins[luma] += 1;
            }
        }
    }
    histogram_ = bins;
    update();
}

QRectF CurveWidget::plotRect() const {
    return QRectF(4, 4, width() - 8, height() - 8);
}

QPointF CurveWidget::toUnit(const QPointF &pos) const {
    const QRectF plot = plotRect();
    return {qBound(0.0, (pos.x() - plot.left()) / plot.width(), 1.0),
            qBound(0.0, 1.0 - (pos.y() - plot.top()) / plot.height(), 1.0)};
}

QPointF CurveWidget::toWidget(const QPointF &unit) const {
    const QRectF plot = plotRect();
    return {plot.left() + unit.x() * plot.width(),
            plot.top() + (1.0 - unit.y()) * plot.height()};
}

int CurveWidget::pointAt(const QPointF &pos) const {
    const auto &points = points_[channel_];
    for (int i = points.size() - 1; i >= 0; --i) {
        const QPointF delta = toWidget(points[i]) - pos;
        if (std::abs(delta.x()) <= kHitRadius && std::abs(delta.y()) <= kHitRadius) {
            return i;
        }
    }
    return -1;
}

void CurveWidget::paintEvent(QPaintEvent *) {
    QPainter painter(this);
    painter.setRenderHint(QPainter::Antialiasing, true);

    const QRectF plot = plotRect();
    QLinearGradient bgGrad(plot.topLeft(), plot.bottomLeft());
    bgGrad.setColorAt(0.0, QColor(0x11, 0x11, 0x14));
    bgGrad.setColorAt(1.0, QColor(0x16, 0x16, 0x1A));
    painter.setPen(Qt::NoPen);
    painter.setBrush(bgGrad);
    painter.drawRoundedRect(plot, 4.0, 4.0);

    // Smooth background histogram silhouette
    if (!histogram_.isEmpty()) {
        int peak = 0;
        for (int i = 2; i < 254 && i < histogram_.size(); ++i) {
            peak = std::max(peak, histogram_[i]);
        }
        if (peak <= 0) peak = *std::max_element(histogram_.begin(), histogram_.end());
        if (peak > 0) {
            QPainterPath histArea;
            QPainterPath histCrest;
            histArea.moveTo(plot.left(), plot.bottom());
            for (int bin = 0; bin < 256; ++bin) {
                const double prev = histogram_[std::max(0, bin - 1)];
                const double curr = histogram_[bin];
                const double next = histogram_[std::min<int>(histogram_.size() - 1, bin + 1)];
                const double smoothed = 0.22 * prev + 0.56 * curr + 0.22 * next;
                const qreal x = plot.left() + plot.width() * (bin / 255.0);
                const qreal hNorm = std::min(1.0, std::sqrt(smoothed / static_cast<double>(peak)));
                const qreal y = plot.bottom() - (plot.height() - 6.0) * hNorm;
                if (bin == 0) histCrest.moveTo(x, y);
                else histCrest.lineTo(x, y);
                histArea.lineTo(x, y);
            }
            histArea.lineTo(plot.right(), plot.bottom());
            histArea.closeSubpath();

            QLinearGradient hGrad(0, plot.top(), 0, plot.bottom());
            hGrad.setColorAt(0.0, QColor(162, 162, 178, 52));
            hGrad.setColorAt(1.0, QColor(162, 162, 178, 10));
            painter.setPen(Qt::NoPen);
            painter.setBrush(hGrad);
            painter.drawPath(histArea);

            painter.setPen(QPen(QColor(162, 162, 178, 70), 1.0));
            painter.setBrush(Qt::NoBrush);
            painter.drawPath(histCrest);
        }
    }

    // Quarter-grid hairlines & 1:1 diagonal reference
    painter.setPen(QPen(QColor(0x24, 0x24, 0x2B), 1.0));
    for (int i = 1; i < 4; ++i) {
        const qreal t = plot.left() + plot.width() * i / 4.0;
        painter.drawLine(QPointF(t, plot.top()), QPointF(t, plot.bottom()));
        const qreal v = plot.top() + plot.height() * i / 4.0;
        painter.drawLine(QPointF(plot.left(), v), QPointF(plot.right(), v));
    }
    painter.setPen(QPen(QColor(0x3A, 0x3A, 0x44), 1.0, Qt::DashLine));
    painter.drawLine(plot.bottomLeft(), plot.topRight());

    // Subtle input/output tonal gradient strips along bottom and left edges
    {
        QLinearGradient inGrad(plot.bottomLeft(), plot.bottomRight());
        inGrad.setColorAt(0.0, QColor(0x0A, 0x0A, 0x0C, 200));
        inGrad.setColorAt(1.0, QColor(0xE8, 0xE8, 0xF0, 180));
        painter.fillRect(QRectF(plot.left() + 1, plot.bottom() - 2.5, plot.width() - 2, 2.0), inGrad);
    }

    // Draw inactive modified channels as subtle ghost curves (Lightroom style)
    for (int ch = 0; ch < 4; ++ch) {
        if (ch == channel_ || isIdentityCurve(points_[ch])) continue;
        QPolygonF ghost;
        ghost.reserve(128);
        for (int i = 0; i < 128; ++i) {
            const qreal x = i / 127.0;
            ghost << toWidget({x, qBound(0.0, splineEval(points_[ch], x), 1.0)});
        }
        QColor ghostColor = channelColor(ch);
        ghostColor.setAlpha(95);
        painter.setPen(QPen(ghostColor, 1.3));
        painter.setBrush(Qt::NoBrush);
        painter.drawPolyline(ghost);
    }

    // Active channel curve + subtle under-curve area tint
    const auto &points = points_[channel_];
    const QColor activeCol = channelColor(channel_);
    QPolygonF line;
    line.reserve(256);
    QPainterPath underPath;
    underPath.moveTo(plot.bottomLeft());
    for (int i = 0; i < 256; ++i) {
        const qreal x = i / 255.0;
        const QPointF pt = toWidget({x, qBound(0.0, splineEval(points, x), 1.0)});
        line << pt;
        underPath.lineTo(pt);
    }
    underPath.lineTo(plot.bottomRight());
    underPath.closeSubpath();

    if (!isIdentityCurve(points)) {
        QLinearGradient curveFill(0, plot.top(), 0, plot.bottom());
        QColor cTop = activeCol;
        cTop.setAlpha(34);
        QColor cBot = activeCol;
        cBot.setAlpha(4);
        curveFill.setColorAt(0.0, cTop);
        curveFill.setColorAt(1.0, cBot);
        painter.setPen(Qt::NoPen);
        painter.setBrush(curveFill);
        painter.drawPath(underPath);
    }

    painter.setPen(QPen(activeCol, 2.2));
    painter.setBrush(Qt::NoBrush);
    painter.drawPolyline(line);

    // Control point handles with active/drag PixCake gold ring
    for (int i = 0; i < points.size(); ++i) {
        const QPointF wpt = toWidget(points[i]);
        const bool isDragged = (i == dragIndex_);
        if (isDragged) {
            painter.setPen(Qt::NoPen);
            painter.setBrush(QColor(255, 221, 76, 65));
            painter.drawEllipse(wpt, 8.0, 8.0);
        }
        painter.setBrush(isDragged ? QColor(Theme::Colors::kAccent) : QColor(0x14, 0x14, 0x18));
        painter.setPen(QPen(isDragged ? QColor(0x14, 0x14, 0x18) : activeCol, 2.0));
        painter.drawEllipse(wpt, 4.8, 4.8);
    }

    // Crisp outer frame
    painter.setPen(QPen(QColor(Theme::Colors::kLineStrong), 1.0));
    painter.setBrush(Qt::NoBrush);
    painter.drawRoundedRect(plot, 4.0, 4.0);
}

void CurveWidget::mousePressEvent(QMouseEvent *event) {
    if (event->button() != Qt::LeftButton) return;
    dragIndex_ = pointAt(event->position());
    if (dragIndex_ < 0 && plotRect().contains(event->position())) {
        auto &points = points_[channel_];
        const QPointF unit = toUnit(event->position());
        int at = 0;
        while (at < points.size() && points[at].x() < unit.x()) ++at;
        points.insert(at, unit);
        dragIndex_ = at;
        emit pointsChanged(channel_, points);
    }
    if (dragIndex_ >= 0) event->accept();
}

void CurveWidget::mouseMoveEvent(QMouseEvent *event) {
    if (dragIndex_ < 0) return;
    auto &points = points_[channel_];
    // Dragging an interior point far outside the plot deletes it.
    if (dragIndex_ > 0 && dragIndex_ < points.size() - 1 &&
        !plotRect().adjusted(-kDeleteMargin, -kDeleteMargin,
                             kDeleteMargin, kDeleteMargin)
             .contains(event->position())) {
        points.remove(dragIndex_);
        dragIndex_ = -1;
        update();
        emit pointsChanged(channel_, points);
        return;
    }
    QPointF unit = toUnit(event->position());
    if (dragIndex_ == 0) {
        unit.setX(0.0);
    } else if (dragIndex_ == points.size() - 1) {
        unit.setX(1.0);
    } else {
        const qreal lo = points[dragIndex_ - 1].x() + 0.005;
        const qreal hi = points[dragIndex_ + 1].x() - 0.005;
        unit.setX(qBound(lo, unit.x(), hi));
    }
    points[dragIndex_] = unit;
    update();
    emit pointsChanged(channel_, points);
}

void CurveWidget::mouseReleaseEvent(QMouseEvent *event) {
    if (event->button() == Qt::LeftButton) {
        dragIndex_ = -1;
        event->accept();
    }
}

void CurveWidget::mouseDoubleClickEvent(QMouseEvent *event) {
    if (event->button() != Qt::LeftButton) return;
    auto &points = points_[channel_];
    const int index = pointAt(event->position());
    if (index > 0 && index < points.size() - 1) {
        points.remove(index);
        dragIndex_ = -1;
        update();
        emit pointsChanged(channel_, points);
        event->accept();
    }
}
