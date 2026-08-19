#pragma once

#include <QWidget>

class QLabel;

class CanvasPanel : public QWidget {
    Q_OBJECT
public:
    explicit CanvasPanel(QWidget *parent = nullptr);
    ~CanvasPanel() override;

    /// Open a photo through the engine and render it at the canvas size.
    /// Emits rendered() when a new frame is ready.
    bool openPhoto(const QString &path);
    void setAdjustment(int field, int value);

signals:
    void rendered(double gpuMs);
    void statusMessage(const QString &message);

protected:
    void resizeEvent(QResizeEvent *event) override;

private:
    void reRender();

    class QLabel *image_ = nullptr;
    void *engine_ = nullptr;   // PmEngine*
    void *source_ = nullptr;   // PmSource*
    unsigned sourceWidth_ = 0;
    unsigned sourceHeight_ = 0;
    float adjustments_[14] = {0};
};
