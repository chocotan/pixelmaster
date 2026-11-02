#pragma once

#include <QJsonObject>
#include <QObject>
#include <QPointF>
#include <QPolygonF>
#include <QSizeF>

class CropPanel;
class QPainter;

// Vector/edit helper for the existing CanvasView; never renders image pixels.
class CropOverlay final : public QObject {
    Q_OBJECT
public:
    explicit CropOverlay(CropPanel *panel, QObject *parent = nullptr);
    void paint(QPainter &painter, const QRectF &displayedUncroppedImageRect) const;
    bool press(QPointF normalizedSource, QSizeF displayedImageSize);
    void move(QPointF normalizedSource);
    void release();
    Qt::CursorShape hover(QPointF normalizedSource, QSizeF displayedImageSize) const;
    bool isDragging() const { return handle_ >= 0; }
    bool handleKey(int key);
    QPolygonF handles() const;

signals:
    void repaintRequested();

private:
    int hitTest(QPointF point, QSizeF display) const;
    CropPanel *panel_;
    QJsonObject dragStart_;
    QPointF pressPoint_;
    int handle_ = -1;
};
