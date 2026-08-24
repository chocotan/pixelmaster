#pragma once

#include "pm_engine.h"

#include <QImage>
#include <QPointF>
#include <QVector>
#include <QWidget>

class CanvasView;
class QTimer;

class CanvasPanel : public QWidget {
    Q_OBJECT
public:
    explicit CanvasPanel(QWidget *parent = nullptr);
    ~CanvasPanel() override;

    /// Open a photo through the engine and render it at the canvas size.
    /// Emits rendered() when a new frame is ready.
    bool openPhoto(const QString &path);
    bool exportJpeg(const QString &path, int quality = 95);
    PmEngine *engineHandle() const;
    void refresh();
    void setZoom(qreal zoom);
    void setAdjustment(int field, int value);
    void setHslAdjustment(int sector, int component, int value);
    void setLocalAdjustment(int field, int value);
    void setPortraitAdjustment(int field, int value);
    void setReshapeAdjustment(int field, int value);
    void setAdjustments(const PmAdjustments &adjustments);
    // Lightroom-style targeted HSL adjustment: while active, left-drag on the
    // canvas samples the hue under the cursor and reports vertical drags.
    void setHslTargetActive(bool active);
    // Upload tone-curve control points (0=master, 1=R, 2=G, 3=B) and re-render.
    void setCurvePoints(int channel, const QVector<QPointF> &points);
    // Red mask overlay for local adjustments (null clears).
    void setMaskOverlay(const QImage &overlay);

signals:
    void rendered(double gpuMs);
    void frameReady(const QImage &image);
    void statusMessage(const QString &message);
    // kelvin <= 0 means the source carries no camera white balance.
    void sourceWhiteBalance(float kelvin, float tint);
    // Targeted HSL drag: press reports the sampled sector, move reports the
    // accumulated vertical widget-pixel delta (up = positive).
    void hslTargetPressed(int sector);
    void hslTargetDragged(int deltaY);
    // Fixed-size full-pipeline frame for the top histogram (zoom-independent).
    void histogramReady(const QImage &image);
    // Pre-curve frame for the curve editor's background histogram.
    void curveHistogramReady(const QImage &image);

protected:
    void resizeEvent(QResizeEvent *event) override;

private:
    void scheduleRender();
    void reRender();
    void renderHistogramFrames();
    QSize renderTargetSize() const;
    QSize histogramTargetSize() const;
    PmAdjustments currentAdjustments() const;

    CanvasView *image_ = nullptr;
    QTimer *renderTimer_ = nullptr;
    QTimer *histogramTimer_ = nullptr;
    void *engine_ = nullptr;   // PmEngine*
    void *source_ = nullptr;   // PmSource*
    unsigned sourceWidth_ = 0;
    unsigned sourceHeight_ = 0;
    QImage lastFrame_;
    bool hslTargetActive_ = false;
    bool curveHistogramDirty_ = true;
    bool topHistogramDirty_ = true;
    float adjustments_[14] = {0};
    float detail_[3] = {0, 1, 25};
    float hsl_[8][3] = {{0}};
    float local_[14] = {0};
    float portrait_[10] = {0, 0, 50};
    float reshape_[10] = {0};
};
