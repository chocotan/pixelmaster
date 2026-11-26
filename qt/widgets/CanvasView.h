#pragma once

#include <QImage>
#include <QPointF>
#include <QTransform>
#include <QWidget>

#include <functional>

class QPainter;

class CanvasView final : public QWidget {
public:
    explicit CanvasView(QWidget *parent = nullptr);

    // Custom-mask editing hooks. Unlike the targeted-adjustment hooks above,
    // move receives absolute image-space coordinates so brushes can sample a
    // continuous stroke. press returns true to claim the drag (pan skipped).
    struct EditHooks {
        std::function<bool(QPointF)> press;
        std::function<void(QPointF)> move;
        std::function<void()> release;
        std::function<void(QPointF)> hover;
    };

    void setImage(const QImage &image);
    void setComparisonImage(const QImage &before) {
        comparisonImage_ = before;
        update();
    }
    void setSplitCompare(bool enabled) {
        if (splitCompare_ == enabled) return;
        splitCompare_ = enabled;
        splitDragging_ = false;
        if (!enabled) unsetCursor();
        update();
    }
    bool isSplitCompare() const { return splitCompare_; }
    void setSplitRatio(qreal ratio) {
        splitRatio_ = qBound(0.05, ratio, 0.95);
        update();
    }
    void setSourceMapping(const QTransform &outputToSource) {
        outputToSource_ = outputToSource;
        update();
    }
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
    // Mask-edit hooks take priority over the targeted-adjustment hooks and
    // panning; an empty press clears them.
    void setEditHooks(EditHooks hooks) { editHooks_ = std::move(hooks); }
    bool hasEditHooks() const { return static_cast<bool>(editHooks_.press); }
    // Extra vector painting (mask control lines/handles) drawn over the
    // overlay in widget space; receives the displayed image rect.
    void setEditPaintHook(
        std::function<void(QPainter &, const QRectF &)> hook) {
        editPaintHook_ = std::move(hook);
        update();
    }
    // Scale factor for hit-testing handles in image space.
    qreal imageUnitsPerWidgetPixel() const;
    QPointF sourceTolerance(qreal widgetPixels) const;

protected:
    void paintEvent(QPaintEvent *event) override;
    void wheelEvent(QWheelEvent *event) override;
    void mousePressEvent(QMouseEvent *event) override;
    void mouseMoveEvent(QMouseEvent *event) override;
    void mouseReleaseEvent(QMouseEvent *event) override;
    void leaveEvent(QEvent *event) override;
    void mouseDoubleClickEvent(QMouseEvent *event) override;

private:
    qreal fitScale() const;
    QRectF imageRect() const;
    QPointF toImage(const QPointF &widgetPos) const;
    QPointF toEditImage(const QPointF &widgetPos) const;

    bool nearSplitDivider(const QPointF &widgetPos) const;

    QImage image_;
    QImage comparisonImage_;
    QImage overlay_;
    QTransform outputToSource_;
    qreal zoom_ = 1.0;
    qreal splitRatio_ = 0.5;
    bool splitCompare_ = false;
    bool splitDragging_ = false;
    QPointF pan_;
    QPointF dragStart_;
    QPointF panStart_;
    bool dragging_ = false;
    bool hookDragging_ = false;
    std::function<void(qreal)> zoomCallback_;
    std::function<bool(QPointF)> pressHook_;
    std::function<void(QPointF)> moveHook_;
    std::function<void()> releaseHook_;
    EditHooks editHooks_;
    bool editDragging_ = false;
    std::function<void(QPainter &, const QRectF &)> editPaintHook_;
};
