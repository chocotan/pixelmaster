#pragma once

#include <QImage>
#include <QPointF>
#include <QVector>
#include <QWidget>

// Lightroom-style tone curve editor. Points are unit-space (x = input,
// y = output); the curve is a monotone cubic Hermite (Fritsch-Carlson),
// evaluated exactly like pm_engine::natural_cubic_eval.
class CurveWidget final : public QWidget {
    Q_OBJECT

public:
    explicit CurveWidget(QWidget *parent = nullptr);

    void setChannel(int channel); // 0=master, 1=R, 2=G, 3=B
    int channel() const { return channel_; }
    void setPoints(int channel, const QVector<QPointF> &points);
    QVector<QPointF> points(int channel) const;
    void setHistogramImage(const QImage &image);
    bool hasHeightForWidth() const override { return true; }
    int heightForWidth(int width) const override { return width; }

signals:
    void pointsChanged(int channel, const QVector<QPointF> &points);

protected:
    void paintEvent(QPaintEvent *event) override;
    void mousePressEvent(QMouseEvent *event) override;
    void mouseMoveEvent(QMouseEvent *event) override;
    void mouseReleaseEvent(QMouseEvent *event) override;
    void mouseDoubleClickEvent(QMouseEvent *event) override;

private:
    QRectF plotRect() const;
    QPointF toUnit(const QPointF &pos) const;
    QPointF toWidget(const QPointF &unit) const;
    int pointAt(const QPointF &pos) const;
    static void ensureEndpoints(QVector<QPointF> &points);

    QVector<QPointF> points_[4];
    int channel_ = 0;
    int dragIndex_ = -1;
    QVector<int> histogram_; // 256 luma bins of the last frame
};
