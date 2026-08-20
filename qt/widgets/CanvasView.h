#pragma once

#include <QImage>
#include <QPointF>
#include <QWidget>

#include <functional>

class CanvasView final : public QWidget {
public:
    explicit CanvasView(QWidget *parent = nullptr);

    void setImage(const QImage &image);
    void resetView();
    void setZoom(qreal zoom);
    qreal zoom() const { return zoom_; }
    void setZoomCallback(std::function<void(qreal)> callback) {
        zoomCallback_ = std::move(callback);
    }

protected:
    void paintEvent(QPaintEvent *event) override;
    void wheelEvent(QWheelEvent *event) override;
    void mousePressEvent(QMouseEvent *event) override;
    void mouseMoveEvent(QMouseEvent *event) override;
    void mouseReleaseEvent(QMouseEvent *event) override;
    void mouseDoubleClickEvent(QMouseEvent *event) override;

private:
    qreal fitScale() const;
    QRectF imageRect() const;

    QImage image_;
    qreal zoom_ = 1.0;
    QPointF pan_;
    QPointF dragStart_;
    QPointF panStart_;
    bool dragging_ = false;
    std::function<void(qreal)> zoomCallback_;
};
