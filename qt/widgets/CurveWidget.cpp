#include "CurveWidget.h"

#include "Theme.h"

#include <QMouseEvent>
#include <QPainter>

#include <algorithm>

namespace {
constexpr int kHitRadius = 8;
constexpr int kDeleteMargin = 40; // px dragged outside the plot to delete

QColor channelColor(int channel) {
    switch (channel) {
    case 1: return QColor(Theme::Colors::kDanger);
    case 2: return QColor(Theme::Colors::kSuccess);
    case 3: return QColor(Theme::Colors::kHistogramBlue);
    default: return QColor(Theme::Colors::kText);
    }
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
    painter.fillRect(rect(), QColor(Theme::Colors::kSurface));
    const QRectF plot = plotRect();
    painter.fillRect(plot, QColor(Theme::Colors::kBg));

    if (!histogram_.isEmpty()) {
        const int peak = *std::max_element(histogram_.begin(), histogram_.end());
        if (peak > 0) {
            painter.setPen(Qt::NoPen);
            QColor histogramColor(Theme::Colors::kMuted);
            histogramColor.setAlpha(87);
            painter.setBrush(histogramColor);
            const qreal binWidth = plot.width() / 256.0;
            for (int bin = 0; bin < 256; ++bin) {
                const qreal height =
                    plot.height() * std::sqrt(histogram_[bin] / static_cast<qreal>(peak));
                painter.drawRect(QRectF(plot.left() + bin * binWidth,
                                        plot.bottom() - height,
                                        binWidth + 0.5, height));
            }
        }
    }

    painter.setPen(QPen(QColor(Theme::Colors::kLine), 1));
    for (int i = 1; i < 4; ++i) {
        const qreal t = plot.left() + plot.width() * i / 4.0;
        painter.drawLine(QPointF(t, plot.top()), QPointF(t, plot.bottom()));
        const qreal v = plot.top() + plot.height() * i / 4.0;
        painter.drawLine(QPointF(plot.left(), v), QPointF(plot.right(), v));
    }
    painter.setPen(QPen(QColor(Theme::Colors::kLineStrong), 1, Qt::DashLine));
    painter.drawLine(plot.bottomLeft(), plot.topRight());

    const auto &points = points_[channel_];
    QPolygonF line;
    for (int i = 0; i < 256; ++i) {
        const qreal x = i / 255.0;
        line << toWidget({x, qBound(0.0, splineEval(points, x), 1.0)});
    }
    painter.setRenderHint(QPainter::Antialiasing, true);
    painter.setPen(QPen(channelColor(channel_), 2.4));
    painter.setBrush(Qt::NoBrush);
    painter.drawPolyline(line);

    painter.setBrush(QColor(Theme::Colors::kBg));
    painter.setPen(QPen(channelColor(channel_), 2));
    for (const QPointF &point : points) {
        painter.drawEllipse(toWidget(point), 4.5, 4.5);
    }
    painter.setRenderHint(QPainter::Antialiasing, false);
    painter.setPen(QPen(QColor(Theme::Colors::kLineStrong), 1));
    painter.setBrush(Qt::NoBrush);
    painter.drawRect(plot);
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
