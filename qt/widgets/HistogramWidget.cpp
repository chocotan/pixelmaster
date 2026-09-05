#include "HistogramWidget.h"

#include "Theme.h"

#include <QPainter>
#include <QPainterPath>

#include <algorithm>
#include <array>

HistogramWidget::HistogramWidget(QWidget *parent) : QWidget(parent) {
    setMinimumHeight(100);
    setSizePolicy(QSizePolicy::Preferred, QSizePolicy::Expanding);
    setObjectName(QStringLiteral("histogramView"));
}

void HistogramWidget::setImage(const QImage &image) {
    image_ = image;
    update();
}

void HistogramWidget::paintEvent(QPaintEvent *) {
    QPainter painter(this);
    const QRectF plot = rect().adjusted(1, 1, -1, -1);
    painter.fillRect(plot, QColor(Theme::Colors::kBg));

    // Prototype grid: three horizontal + three vertical hairlines.
    painter.setPen(QPen(QColor(Theme::Colors::kLine), 1));
    for (int i = 1; i < 4; ++i) {
        const qreal y = plot.top() + plot.height() * i / 4.0;
        painter.drawLine(QPointF(plot.left(), y), QPointF(plot.right(), y));
        const qreal x = plot.left() + plot.width() * i / 4.0;
        painter.drawLine(QPointF(x, plot.top()), QPointF(x, plot.bottom()));
    }

    if (image_.isNull()) {
        painter.setPen(QColor(Theme::Colors::kMuted));
        painter.drawText(rect(), Qt::AlignCenter, tr("直方图"));
        return;
    }

    std::array<int, 256> red{}, green{}, blue{};
    const QImage image = image_.convertToFormat(QImage::Format_RGB32);
    for (int y = 0; y < image.height(); y += 2) {
        const auto *row = reinterpret_cast<const QRgb *>(image.constScanLine(y));
        for (int x = 0; x < image.width(); x += 2) {
            ++red[qRed(row[x])];
            ++green[qGreen(row[x])];
            ++blue[qBlue(row[x])];
        }
    }
    const int peak = std::max({*std::max_element(red.begin(), red.end()),
                               *std::max_element(green.begin(), green.end()),
                               *std::max_element(blue.begin(), blue.end()), 1});
    painter.setRenderHint(QPainter::Antialiasing, true);
    const auto drawChannel = [&](const std::array<int, 256> &bins, const QColor &color) {
        QPainterPath path;
        path.moveTo(plot.left(), plot.bottom());
        for (int i = 0; i < 256; ++i) {
            const qreal x = plot.left() + plot.width() * i / 255.0;
            const qreal y = plot.bottom() - plot.height() * bins[i] / peak;
            path.lineTo(x, y);
        }
        painter.setPen(QPen(color, 1.6));
        painter.setBrush(Qt::NoBrush);
        painter.drawPath(path);
    };
    drawChannel(red, QColor(Theme::Colors::kDanger));
    drawChannel(green, QColor(Theme::Colors::kSuccess));
    drawChannel(blue, QColor(Theme::Colors::kHistogramBlue));
}
