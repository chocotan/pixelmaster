#pragma once

#include <QImage>
#include <QPointF>
#include <QWidget>

#include <functional>

class CanvasView final : public QWidget {
public:
    explicit CanvasView(QWidget *parent = nullptr);

    void setImage(const QImage &image);
    // Red-tinted mask overlay drawn over the photo (source-space, scaled
    // with the same image rect). Null image clears it.
    void setOverlay(const QImage &overlay) {
        overlay_ = overlay;
        update();
    }
    void resetView();
    void setZoom(qreal zoom);
    qreal zoom() const { return zoom_; }
    void setZoomCallback(std::function<void(qreal)> callback) {
        zoomCallback_ = std::move(callback);
    }
    // Targeted-adjustment hooks. pressHook receives image-space coordinates
    // and returns true to claim the drag (pan is skipped); moveHook then
    // receives widget-space deltas from the press point.
    void setDragHooks(std::function<bool(QPointF)> press,
                      std::function<void(QPointF)> move,
                      std::function<void()> release) {
        pressHook_ = std::move(press);
        moveHook_ = std::move(move);
        releaseHook_ = std::move(release);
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
    QPointF toImage(const QPointF &widgetPos) const;

    QImage image_;
    QImage overlay_;
    qreal zoom_ = 1.0;
    QPointF pan_;
    QPointF dragStart_;
    QPointF panStart_;
    bool dragging_ = false;
    bool hookDragging_ = false;
    std::function<void(qreal)> zoomCallback_;
    std::function<bool(QPointF)> pressHook_;
    std::function<void(QPointF)> moveHook_;
    std::function<void()> releaseHook_;
};
