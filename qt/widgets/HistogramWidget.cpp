#include "HistogramWidget.h"

#include "Theme.h"

#include <QLinearGradient>
#include <QPainter>
#include <QPainterPath>

#include <algorithm>
#include <array>
#include <cmath>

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
    painter.setRenderHint(QPainter::Antialiasing, true);

    const QRectF frame = QRectF(rect()).adjusted(0.5, 0.5, -0.5, -0.5);
    QLinearGradient bgGrad(frame.topLeft(), frame.bottomLeft());
    bgGrad.setColorAt(0.0, QColor(0x11, 0x11, 0x14));
    bgGrad.setColorAt(1.0, QColor(0x16, 0x16, 0x1A));
    painter.setPen(QPen(QColor(Theme::Colors::kLine), 1.0));
    painter.setBrush(bgGrad);
    painter.drawRoundedRect(frame, 4.0, 4.0);

    constexpr qreal kRampH = 3.0;
    const QRectF plot = frame.adjusted(2.0, 4.0, -2.0, -(kRampH + 2.0));

    // Bottom luminance reference ramp (black -> mid gray -> white)
    const QRectF rampRect(frame.left() + 2.0, frame.bottom() - kRampH - 1.0,
                          frame.width() - 4.0, kRampH);
    QLinearGradient rampGrad(rampRect.topLeft(), rampRect.topRight());
    rampGrad.setColorAt(0.0, QColor(0x0A, 0x0A, 0x0C));
    rampGrad.setColorAt(0.5, QColor(0x6E, 0x6E, 0x76));
    rampGrad.setColorAt(1.0, QColor(0xE8, 0xE8, 0xEE));
    painter.setPen(Qt::NoPen);
    painter.setBrush(rampGrad);
    painter.drawRoundedRect(rampRect, 1.0, 1.0);

    // Lightroom 5-zone vertical guides (Blacks / Shadows / Exposure / Highlights / Whites)
    painter.setPen(QPen(QColor(0x23, 0x23, 0x29), 1.0));
    for (int i = 1; i < 5; ++i) {
        const qreal x = plot.left() + plot.width() * i / 5.0;
        painter.drawLine(QPointF(x, plot.top()), QPointF(x, plot.bottom()));
    }
    for (int i = 1; i < 4; ++i) {
        const qreal y = plot.top() + plot.height() * i / 4.0;
        painter.drawLine(QPointF(plot.left(), y), QPointF(plot.right(), y));
    }

    if (image_.isNull()) {
        painter.setPen(QColor(Theme::Colors::kMuted));
        painter.drawText(plot, Qt::AlignCenter, tr("直方图"));
        return;
    }

    std::array<int, 256> red{}, green{}, blue{}, luma{};
    const QImage image = image_.convertToFormat(QImage::Format_RGB32);
    int totalSamples = 0;
    for (int y = 0; y < image.height(); y += 2) {
        const auto *row = reinterpret_cast<const QRgb *>(image.constScanLine(y));
        for (int x = 0; x < image.width(); x += 2) {
            const int r = qRed(row[x]);
            const int g = qGreen(row[x]);
            const int b = qBlue(row[x]);
            const int yVal = std::clamp((54 * r + 183 * g + 19 * b) >> 8, 0, 255);
            ++red[r];
            ++green[g];
            ++blue[b];
            ++luma[yVal];
            ++totalSamples;
        }
    }

    // Light 3-tap smoothing & 99th-percentile soft peak cap so single-bin spikes
    // don't crush the visible tonal distribution
    auto smoothBins = [](const std::array<int, 256> &src) {
        std::array<double, 256> out{};
        for (int i = 0; i < 256; ++i) {
            const double prev = src[std::max(0, i - 1)];
            const double curr = src[i];
            const double next = src[std::min(255, i + 1)];
            out[i] = 0.22 * prev + 0.56 * curr + 0.22 * next;
        }
        return out;
    };
    const auto sRed = smoothBins(red);
    const auto sGreen = smoothBins(green);
    const auto sBlue = smoothBins(blue);
    const auto sLuma = smoothBins(luma);

    // Exclude extreme endpoints (0 and 255) from peak normalization so clipping
    // doesn't flatten midtones
    double peak = 1.0;
    for (int i = 2; i < 254; ++i) {
        peak = std::max({peak, sRed[i], sGreen[i], sBlue[i], sLuma[i]});
    }

    const auto drawChannel = [&](const std::array<double, 256> &bins,
                                 const QColor &color, int fillAlphaTop,
                                 int fillAlphaBottom, qreal strokeWidth) {
        QPainterPath linePath;
        QPainterPath areaPath;
        areaPath.moveTo(plot.left(), plot.bottom());
        for (int i = 0; i < 256; ++i) {
            const qreal x = plot.left() + plot.width() * i / 255.0;
            const qreal norm = std::min(1.0, std::pow(bins[i] / peak, 0.78));
            const qreal y = plot.bottom() - (plot.height() - 4.0) * norm;
            if (i == 0) {
                linePath.moveTo(x, y);
            } else {
                linePath.lineTo(x, y);
            }
            areaPath.lineTo(x, y);
        }
        areaPath.lineTo(plot.right(), plot.bottom());
        areaPath.closeSubpath();

        QLinearGradient areaGrad(0, plot.top(), 0, plot.bottom());
        QColor topCol = color;
        topCol.setAlpha(fillAlphaTop);
        QColor botCol = color;
        botCol.setAlpha(fillAlphaBottom);
        areaGrad.setColorAt(0.0, topCol);
        areaGrad.setColorAt(1.0, botCol);

        painter.setPen(Qt::NoPen);
        painter.setBrush(areaGrad);
        painter.drawPath(areaPath);

        QColor strokeCol = color;
        strokeCol.setAlpha(215);
        painter.setPen(QPen(strokeCol, strokeWidth));
        painter.setBrush(Qt::NoBrush);
        painter.drawPath(linePath);
    };

    drawChannel(sRed, QColor(Theme::Colors::kHistRed), 64, 8, 1.35);
    drawChannel(sGreen, QColor(Theme::Colors::kHistGreen), 64, 8, 1.35);
    drawChannel(sBlue, QColor(Theme::Colors::kHistBlue), 64, 8, 1.35);
    drawChannel(sLuma, QColor(0xEC, 0xEC, 0xF2), 36, 4, 1.15);

    // Top-left shadow clipping & top-right highlight clipping indicator badges
    const bool shadowClip = totalSamples > 0 && (luma[0] + luma[1]) > totalSamples / 180;
    const bool highlightClip = totalSamples > 0 && (luma[254] + luma[255]) > totalSamples / 180;

    auto drawClipTriangle = [&](bool leftSide, bool active) {
        QPainterPath tri;
        if (leftSide) {
            tri.moveTo(plot.left() + 3.0, plot.top() + 2.0);
            tri.lineTo(plot.left() + 10.0, plot.top() + 2.0);
            tri.lineTo(plot.left() + 3.0, plot.top() + 9.0);
        } else {
            tri.moveTo(plot.right() - 3.0, plot.top() + 2.0);
            tri.lineTo(plot.right() - 10.0, plot.top() + 2.0);
            tri.lineTo(plot.right() - 3.0, plot.top() + 9.0);
        }
        tri.closeSubpath();
        painter.setPen(QPen(active ? QColor(Theme::Colors::kAccent) : QColor(0x42, 0x42, 0x4C), 1.0));
        painter.setBrush(active ? QColor(Theme::Colors::kAccent) : QColor(0x26, 0x26, 0x2C));
        painter.drawPath(tri);
    };
    drawClipTriangle(true, shadowClip);
    drawClipTriangle(false, highlightClip);
}
