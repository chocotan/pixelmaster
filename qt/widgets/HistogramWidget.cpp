#include "HistogramWidget.h"

#include <QPainter>
#include <QPainterPath>

#include <algorithm>
#include <array>

HistogramWidget::HistogramWidget(QWidget *parent) : QWidget(parent) {
    setMinimumHeight(116);
    setSizePolicy(QSizePolicy::Preferred, QSizePolicy::Fixed);
    setStyleSheet(QStringLiteral("background:#20242a;border:1px solid #343a44;"));
}

void HistogramWidget::setImage(const QImage &image) {
    image_ = image;
    update();
}

void HistogramWidget::paintEvent(QPaintEvent *) {
    QPainter painter(this);
    painter.setRenderHint(QPainter::Antialiasing, false);
    painter.fillRect(rect(), QColor(QStringLiteral("#20242a")));
    if (image_.isNull()) {
        painter.setPen(QColor(QStringLiteral("#7a828e")));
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
    const QRectF plot = rect().adjusted(5, 5, -5, -5);
    const auto drawChannel = [&](const std::array<int, 256> &bins, const QColor &color) {
        QPainterPath path;
        path.moveTo(plot.left(), plot.bottom());
        for (int i = 0; i < 256; ++i) {
            const qreal x = plot.left() + plot.width() * i / 255.0;
            const qreal y = plot.bottom() - plot.height() * bins[i] / peak;
            path.lineTo(x, y);
        }
        path.lineTo(plot.right(), plot.bottom());
        path.closeSubpath();
        painter.setPen(QPen(color, 1));
        painter.setBrush(QColor(color.red(), color.green(), color.blue(), 42));
        painter.drawPath(path);
    };
    drawChannel(red, QColor(238, 92, 92));
    drawChannel(green, QColor(104, 202, 128));
    drawChannel(blue, QColor(101, 151, 238));
}
