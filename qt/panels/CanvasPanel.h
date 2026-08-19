#pragma once

#include "pm_engine.h"

#include <QImage>
#include <QWidget>

class QLabel;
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
    void setAdjustment(int field, int value);
    void setHslAdjustment(int sector, int component, int value);
    void setLocalAdjustment(int field, int value);
    void setPortraitAdjustment(int field, int value);
    void setReshapeAdjustment(int field, int value);
    void setAdjustments(const PmAdjustments &adjustments);

signals:
    void rendered(double gpuMs);
    void frameReady(const QImage &image);
    void statusMessage(const QString &message);

protected:
    void resizeEvent(QResizeEvent *event) override;

private:
    void scheduleRender();
    void reRender();
    PmAdjustments currentAdjustments() const;

    class QLabel *image_ = nullptr;
    QTimer *renderTimer_ = nullptr;
    void *engine_ = nullptr;   // PmEngine*
    void *source_ = nullptr;   // PmSource*
    unsigned sourceWidth_ = 0;
    unsigned sourceHeight_ = 0;
    float adjustments_[14] = {0};
    float hsl_[8][3] = {{0}};
    float local_[14] = {0};
    float portrait_[10] = {0, 0, 50};
    float reshape_[10] = {0};
};
