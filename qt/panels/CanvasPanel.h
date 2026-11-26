#pragma once

#include "AdjustmentControls.h"
#include "PortraitControls.h"

#include "CanvasView.h"

#include <QByteArray>
#include <QImage>
#include <QPointF>
#include <QVector>
#include <QWidget>

#include <array>

class QJsonObject;
class QTimer;
template <typename T> class QFutureWatcher;
class QLabel;
class QThreadPool;
class QToolButton;

class CanvasPanel : public QWidget {
    Q_OBJECT
public:
    explicit CanvasPanel(QWidget *parent = nullptr);
    ~CanvasPanel() override;

    /// Starts decoding on the engine queue. photoOpened reports completion.
    bool openPhoto(const QString &path);
    void clearPhoto();
    bool isLoading() const { return loading_; }
    bool hasPhoto() const { return source_ != nullptr && !loading_; }
    bool exportJpeg(const QString &path, int quality = 95);
    bool hasEngine() const { return engine_ != nullptr; }
    void retryRenderer();
    void clearAnalysisMasks();
    void setLocalMaskBank(int width, int height, const QByteArray &bank);
    void setRetouchPatches(const QVector<uint32_t> &rects,
                           const QByteArray &rgba);
    void setFaceMask(const QImage &mask);
    void setGeometryAnchors(unsigned faces, const QVector<float> &values);
    void refresh();
    void setZoom(qreal zoom);
    void setAdjustment(int field, int value);
    void setHslAdjustment(int sector, int component, int value);
    void setLocalAdjustment(int field, int value);
    void setLocalAdjustments(const PmAdjustments &adjustments);
    void setPortraitAdjustment(int field, int value);
    void setAdjustments(const PmAdjustments &adjustments);
    void setParamsDocument(const QJsonObject &parameters);
    // Lightroom-style targeted HSL adjustment: while active, left-drag on the
    // canvas samples the hue under the cursor and reports vertical drags.
    void setHslTargetActive(bool active);
    // Upload tone-curve control points (0=master, 1=R, 2=G, 3=B) and re-render.
    void setCurvePoints(int channel, const QVector<QPointF> &points);
    // Red mask overlay for local adjustments (null clears).
    void setMaskOverlay(const QImage &overlay);
    void setCropMode(bool active);
    void updateOverlay() { image_->update(); }
    void setEditCursor(Qt::CursorShape cursor) { image_->setCursor(cursor); }
    PmAdjustments currentLocalAdjustments() const;
    QSize sourceSize() const { return QSize(int(sourceWidth_), int(sourceHeight_)); }
    qreal zoom() const;
    bool renderIdle() const;
    // Per-record local HSL (never touches the global HSL state).
    void setLocalHslAdjustment(int record, int sector, int component, int value);
    void setLocalCurveActive(int record, bool active);
    // Per-record local curve upload (never touches the global curve state).
    void setLocalCurvePoints(int record, int channel,
                             const QVector<QPointF> &points);
    // Source-resolution interleaved 8-channel custom mask bank (mask7..14).
    void setCustomMaskBank(int width, int height, const QByteArray &bank);
    // Zero one record's local tone/HSL/curve state (mask deleted).
    void clearLocalRecord(int record);
    // Custom-mask editing passthroughs (see CanvasView::EditHooks).
    void setMaskEditHooks(CanvasView::EditHooks hooks);
    void setEditPaintHook(std::function<void(QPainter &, const QRectF &)> hook);
    qreal imageUnitsPerWidgetPixel() const;
    QPointF sourceTolerance(qreal widgetPixels) const { return image_->sourceTolerance(widgetPixels); }

signals:
    void photoOpened(const QString &path, bool success);
    void rendered(double gpuMs);
    void frameReady(const QImage &image);
    void statusMessage(const QString &message);
    // The restarted renderer already has cached sidecars restored; observers
    // replay renderer-owned curve state before the retry frame is queued.
    void rendererRestarted();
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
    struct OpenResult {
        PmSource *source = nullptr;
        unsigned width = 0;
        unsigned height = 0;
        float kelvin = 0.0f;
        float tint = 0.0f;
        QImage original;
        QString error;
    };
    struct RenderResult {
        QImage image;
        QString error;
        double gpuMs = 0.0;
        QTransform sourceMapping;
    };

    void scheduleRender();
    void reRender();
    void reRenderZoomPreview();
    void requestRender(int maximumEdge);
    void renderHistogramFrames();
    PmAdjustments currentAdjustments() const;
    QSize renderTargetSize(int maximumEdge = 4096) const;
    QSize histogramTargetSize() const;
    int zoomPercent() const;
    void updateZoomLabel();
    void positionLoadingLabel();
    void reportEngineError(const QString &operation, const QString &error);

    CanvasView *image_ = nullptr;
    QLabel *zoomLabel_ = nullptr;
    QLabel *loadingLabel_ = nullptr;
    QToolButton *originalButton_ = nullptr;
    QToolButton *splitCompareButton_ = nullptr;
    QTimer *renderTimer_ = nullptr;
    QTimer *zoomRenderTimer_ = nullptr;
    QTimer *histogramTimer_ = nullptr;
    void *engine_ = nullptr;   // PmEngine*
    void *source_ = nullptr;   // PmSource*
    QThreadPool *enginePool_ = nullptr;
    bool loading_ = false;
    QString loadingPath_;
    unsigned sourceWidth_ = 0;
    unsigned sourceHeight_ = 0;
    quint64 sourceSerial_ = 0;
    QImage lastFrame_;
    QImage originalFrame_;
    QTransform sourceMapping_;
    QTransform lastFrameMapping_;
    bool showOriginal_ = false;
    bool hslTargetActive_ = false;
    bool curveHistogramDirty_ = true;
    bool topHistogramDirty_ = true;
    bool renderInFlight_ = false;
    bool renderPending_ = false;
    quint64 renderSerial_ = 0;
    quint64 activeRenderSerial_ = 0;
    int pendingRenderEdge_ = 4096;
    QFutureWatcher<OpenResult> *openWatcher_ = nullptr;
    QFutureWatcher<RenderResult> *renderWatcher_ = nullptr;
    bool histogramInFlight_ = false;
    bool histogramPending_ = false;
    quint64 activeHistogramSourceSerial_ = 0;
    QFutureWatcher<QPair<QImage, QImage>> *histogramWatcher_ = nullptr;
    float adjustments_[14] = {0};
    std::array<float, kExtendedAdjustmentControls.size()> extendedAdjustments_ = {};
    float detail_[3] = {0, 1, 25};
    float hsl_[8][3] = {{0}};
    float local_[14] = {0};
    std::array<float, PM_LOCAL_ADJUSTMENT_RECORDS * PM_LOCAL_ADJUSTMENT_VALUES> localAdjustments_{};
    std::array<float, PM_LOCAL_ADJUSTMENT_RECORDS * PM_LOCAL_ADJUSTMENT_HSL_VALUES> localHslBank_{};
    std::array<uint8_t, PM_LOCAL_ADJUSTMENT_RECORDS> localCurveActive_{};
    QByteArray customBank_;
    int customBankWidth_ = 0;
    int customBankHeight_ = 0;
    QByteArray analysisBank_;
    int analysisBankWidth_ = 0;
    int analysisBankHeight_ = 0;
    QVector<uint32_t> retouchRects_;
    QByteArray retouchRgba_;
    QImage faceMask_;
    unsigned geometryFaces_ = 0;
    QVector<float> geometryValues_;
    std::array<float, kPortraitControls.size()> portraitAdjustments_ = {};
};
