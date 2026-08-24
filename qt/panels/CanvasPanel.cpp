#include "CanvasPanel.h"

#include "CanvasView.h"
#include "pm_engine.h"

#include <QFileInfo>
#include <QHBoxLayout>
#include <QImage>
#include <QResizeEvent>
#include <QTimer>

#include <algorithm>
#include <iterator>

namespace {

/// Slider field order mirrors AdjustmentPanel's rows.
enum AdjustmentField {
    FieldExposure = 0,
    FieldContrast,
    FieldHighlights,
    FieldShadows,
    FieldWhites,
    FieldBlacks,
    FieldKelvin,
    FieldTint,
    FieldBrightness,
    FieldSaturation,
    FieldVibrance,
    FieldTexture,
    FieldClarity,
    FieldDehaze,
};

} // namespace

CanvasPanel::CanvasPanel(QWidget *parent) : QWidget(parent) {
    image_ = new CanvasView(this);
    image_->setZoomCallback([this](qreal zoom) {
        scheduleRender();
        emit statusMessage(tr("缩放 %1%").arg(qRound(zoom * 100.0)));
    });
    auto *layout = new QHBoxLayout(this);
    layout->setContentsMargins(0, 0, 0, 0);
    layout->addWidget(image_);

    renderTimer_ = new QTimer(this);
    renderTimer_->setSingleShot(true);
    renderTimer_->setInterval(16);
    connect(renderTimer_, &QTimer::timeout, this, &CanvasPanel::reRender);

    // The pre-curve histogram frame doubles render cost, so it only renders
    // after adjustments settle instead of on every interactive frame.
    histogramTimer_ = new QTimer(this);
    histogramTimer_->setSingleShot(true);
    histogramTimer_->setInterval(350);
    connect(histogramTimer_, &QTimer::timeout, this,
            &CanvasPanel::renderHistogramFrames);

    engine_ = pm_engine_create(nullptr);
}

CanvasPanel::~CanvasPanel() {
    if (source_ != nullptr) {
        pm_source_free(static_cast<PmSource *>(source_));
        source_ = nullptr;
    }
    if (engine_ != nullptr) {
        pm_engine_free(static_cast<PmEngine *>(engine_));
        engine_ = nullptr;
    }
}

bool CanvasPanel::openPhoto(const QString &path) {
    if (engine_ == nullptr) {
        emit statusMessage(tr("引擎不可用"));
        return false;
    }
    const QByteArray native = QFileInfo(path).absoluteFilePath().toUtf8();
    if (source_ != nullptr) {
        pm_source_free(static_cast<PmSource *>(source_));
        source_ = nullptr;
    }
    PmSource *source = pm_source_open(static_cast<PmEngine *>(engine_), native.constData());
    if (source == nullptr) {
        emit statusMessage(tr("解码失败: %1")
                               .arg(QString::fromUtf8(pm_engine_last_error(static_cast<PmEngine *>(engine_)))));
        return false;
    }
    source_ = source;
    pm_source_dimensions(source, &sourceWidth_, &sourceHeight_);
    float kelvin = 0.0f, tint = 0.0f;
    if (pm_source_white_balance(source, &kelvin, &tint) != 0) {
        kelvin = 0.0f;
        tint = 0.0f;
    }
    emit sourceWhiteBalance(kelvin, tint);
    if (pm_engine_load_source(static_cast<PmEngine *>(engine_), source) != 0) {
        emit statusMessage(tr("加载失败: %1")
                               .arg(QString::fromUtf8(pm_engine_last_error(static_cast<PmEngine *>(engine_)))));
        pm_source_free(source);
        source_ = nullptr;
        return false;
    }
    image_->resetView();
    curveHistogramDirty_ = true;
    topHistogramDirty_ = true;
    if (histogramTimer_ != nullptr) {
        histogramTimer_->start();
    }
    reRender();
    return true;
}

PmEngine *CanvasPanel::engineHandle() const {
    return static_cast<PmEngine *>(engine_);
}

void CanvasPanel::refresh() { scheduleRender(); }

void CanvasPanel::setZoom(qreal zoom) { image_->setZoom(zoom); }

bool CanvasPanel::exportJpeg(const QString &path, int quality) {
    if (engine_ == nullptr || source_ == nullptr) {
        emit statusMessage(tr("没有可导出的照片"));
        return false;
    }
    const QByteArray native = QFileInfo(path).absoluteFilePath().toUtf8();
    const PmAdjustments adjustments = currentAdjustments();
    if (pm_engine_export_jpeg(static_cast<PmEngine *>(engine_), native.constData(),
                              static_cast<uint8_t>(qBound(1, quality, 100)),
                              &adjustments) != 0) {
        emit statusMessage(tr("导出失败: %1")
                               .arg(QString::fromUtf8(pm_engine_last_error(static_cast<PmEngine *>(engine_)))));
        return false;
    }
    emit statusMessage(tr("已导出 %1").arg(QFileInfo(path).fileName()));
    return true;
}

void CanvasPanel::setAdjustment(int field, int value) {
    if (field < 0 || field >= 14) {
        return;
    }
    // Kelvin maps the -100..100 slider onto 2500..9500 K with 0 = as-shot.
    if (field == FieldKelvin) {
        adjustments_[field] = value == 0 ? 0.0f : 2500.0f + (value + 100.0f) * 35.0f;
    } else {
        adjustments_[field] = static_cast<float>(value);
    }
    curveHistogramDirty_ = true;
    topHistogramDirty_ = true;
    scheduleRender();
}

void CanvasPanel::setAdjustments(const PmAdjustments &adjustments) {
    adjustments_[FieldExposure] = adjustments.exposure / 5.0f * 100.0f;
    adjustments_[FieldContrast] = adjustments.contrast;
    adjustments_[FieldHighlights] = adjustments.highlights;
    adjustments_[FieldShadows] = adjustments.shadows;
    adjustments_[FieldWhites] = adjustments.whites;
    adjustments_[FieldBlacks] = adjustments.blacks;
    adjustments_[FieldKelvin] = adjustments.kelvin;
    adjustments_[FieldTint] = adjustments.tint;
    adjustments_[FieldBrightness] = adjustments.brightness;
    adjustments_[FieldSaturation] = adjustments.saturation;
    adjustments_[FieldVibrance] = adjustments.vibrance;
    adjustments_[FieldTexture] = adjustments.texture;
    adjustments_[FieldClarity] = adjustments.clarity;
    adjustments_[FieldDehaze] = adjustments.dehaze;
    detail_[0] = adjustments.sharpen;
    detail_[1] = adjustments.sharpen_radius > 0.0f ? adjustments.sharpen_radius : 1.0f;
    detail_[2] = adjustments.sharpen_detail > 0.0f ? adjustments.sharpen_detail : 25.0f;
    for (int sector = 0; sector < 8; ++sector)
        for (int component = 0; component < 3; ++component)
            hsl_[sector][component] = adjustments.hsl[sector * 3 + component];
    const float local[14] = {
        adjustments.lt_mask,       adjustments.lt_semantic,
        adjustments.lt_exposure,   adjustments.lt_contrast,
        adjustments.lt_brightness, adjustments.lt_highlights,
        adjustments.lt_shadows,    adjustments.lt_whites,
        adjustments.lt_blacks,     adjustments.lt_texture,
        adjustments.lt_clarity,    adjustments.lt_dehaze,
        adjustments.lt_vibrance,   adjustments.lt_saturation};
    std::copy(std::begin(local), std::end(local), std::begin(local_));
    const float portrait[10] = {
        adjustments.skin_smooth, adjustments.blemish,
        adjustments.keep_texture, adjustments.deoil,
        adjustments.skin_texture, adjustments.skin_glow,
        adjustments.skin_whiten, adjustments.skin_ruddy,
        adjustments.face_bright, adjustments.face_skin_uniform};
    std::copy(std::begin(portrait), std::end(portrait), std::begin(portrait_));
    const float reshape[10] = {
        adjustments.face_slim, adjustments.face_small,
        adjustments.v_face, adjustments.chin_len,
        adjustments.chin_sharp, adjustments.eye_size,
        adjustments.eye_dist, adjustments.nose_size,
        adjustments.mouth_size, adjustments.mouth_width};
    std::copy(std::begin(reshape), std::end(reshape), std::begin(reshape_));
    curveHistogramDirty_ = true;
    topHistogramDirty_ = true;
    scheduleRender();
}

void CanvasPanel::setLocalAdjustment(int field, int value) {
    if (field < 0 || field >= 14) return;
    local_[field] = field == 2 ? value / 100.0f * 5.0f : static_cast<float>(value);
    curveHistogramDirty_ = true;
    topHistogramDirty_ = true;
    scheduleRender();
}

void CanvasPanel::setReshapeAdjustment(int field, int value) {
    if (field < 0 || field >= 10) return;
    reshape_[field] = static_cast<float>(value);
    curveHistogramDirty_ = true;
    topHistogramDirty_ = true;
    scheduleRender();
}

void CanvasPanel::setPortraitAdjustment(int field, int value) {
    if (field < 0 || field >= 10) return;
    portrait_[field] = static_cast<float>(value);
    curveHistogramDirty_ = true;
    topHistogramDirty_ = true;
    scheduleRender();
}

void CanvasPanel::setHslAdjustment(int sector, int component, int value) {
    if (sector < 0 || sector >= 8 || component < 0 || component >= 3) {
        return;
    }
    hsl_[sector][component] = static_cast<float>(qBound(-100, value, 100));
    topHistogramDirty_ = true;
    scheduleRender();
}

PmAdjustments CanvasPanel::currentAdjustments() const {
    PmAdjustments adj = {};
    adj.apply_curve = 1.0f;
    adj.exposure = adjustments_[FieldExposure] / 100.0f * 5.0f;
    adj.contrast = adjustments_[FieldContrast];
    adj.highlights = adjustments_[FieldHighlights];
    adj.shadows = adjustments_[FieldShadows];
    adj.whites = adjustments_[FieldWhites];
    adj.blacks = adjustments_[FieldBlacks];
    adj.brightness = adjustments_[FieldBrightness];
    adj.kelvin = adjustments_[FieldKelvin];
    adj.tint = adjustments_[FieldTint];
    adj.saturation = adjustments_[FieldSaturation];
    adj.vibrance = adjustments_[FieldVibrance];
    adj.texture = adjustments_[FieldTexture];
    adj.clarity = adjustments_[FieldClarity];
    adj.dehaze = adjustments_[FieldDehaze];
    adj.sharpen = detail_[0];
    adj.sharpen_radius = detail_[1];
    adj.sharpen_detail = detail_[2];
    for (int sector = 0; sector < 8; ++sector) {
        for (int component = 0; component < 3; ++component) {
            adj.hsl[sector * 3 + component] = hsl_[sector][component];
        }
    }
    adj.lt_mask = local_[0];
    adj.lt_semantic = local_[1];
    adj.lt_exposure = local_[2];
    adj.lt_contrast = local_[3];
    adj.lt_brightness = local_[4];
    adj.lt_highlights = local_[5];
    adj.lt_shadows = local_[6];
    adj.lt_whites = local_[7];
    adj.lt_blacks = local_[8];
    adj.lt_texture = local_[9];
    adj.lt_clarity = local_[10];
    adj.lt_dehaze = local_[11];
    adj.lt_vibrance = local_[12];
    adj.lt_saturation = local_[13];
    adj.skin_smooth = portrait_[0];
    adj.blemish = portrait_[1];
    adj.keep_texture = portrait_[2];
    adj.deoil = portrait_[3];
    adj.skin_texture = portrait_[4];
    adj.skin_glow = portrait_[5];
    adj.skin_whiten = portrait_[6];
    adj.skin_ruddy = portrait_[7];
    adj.face_bright = portrait_[8];
    adj.face_skin_uniform = portrait_[9];
    adj.face_slim = reshape_[0];
    adj.face_small = reshape_[1];
    adj.v_face = reshape_[2];
    adj.chin_len = reshape_[3];
    adj.chin_sharp = reshape_[4];
    adj.eye_size = reshape_[5];
    adj.eye_dist = reshape_[6];
    adj.nose_size = reshape_[7];
    adj.mouth_size = reshape_[8];
    adj.mouth_width = reshape_[9];
    return adj;
}

void CanvasPanel::scheduleRender() {
    if (renderTimer_ != nullptr) {
        renderTimer_->start();
    }
    if ((curveHistogramDirty_ || topHistogramDirty_) &&
        histogramTimer_ != nullptr) {
        histogramTimer_->start();
    }
}

// Histograms must be resolution-independent: the display render scales with
// zoom and its aliased sampling shifts the histogram. Both histogram frames
// render at a fixed 512px size, only after adjustments settle.
QSize CanvasPanel::histogramTargetSize() const {
    if (sourceWidth_ == 0 || sourceHeight_ == 0) {
        return {64, 64};
    }
    const qreal scale =
        qMin(512.0 / sourceWidth_, 512.0 / sourceHeight_);
    return {qMax(1, qRound(sourceWidth_ * qMin(scale, 1.0))),
            qMax(1, qRound(sourceHeight_ * qMin(scale, 1.0)))};
}

void CanvasPanel::renderHistogramFrames() {
    if (engine_ == nullptr || source_ == nullptr || sourceWidth_ == 0) {
        return;
    }
    const QSize target = histogramTargetSize();
    if (topHistogramDirty_) {
        topHistogramDirty_ = false;
        const PmAdjustments adj = currentAdjustments();
        PmFrame *frame = pm_engine_render(static_cast<PmEngine *>(engine_),
                                          static_cast<unsigned>(target.width()),
                                          static_cast<unsigned>(target.height()),
                                          &adj);
        if (frame != nullptr) {
            QImage image(frame->rgba, static_cast<int>(frame->width),
                         static_cast<int>(frame->height),
                         QImage::Format_RGBA8888);
            emit histogramReady(image.copy());
            pm_frame_free(frame);
        }
    }
    if (curveHistogramDirty_) {
        curveHistogramDirty_ = false;
        PmAdjustments preCurve = currentAdjustments();
        preCurve.apply_curve = 0.0f;
        PmFrame *preFrame = pm_engine_render(static_cast<PmEngine *>(engine_),
                                             static_cast<unsigned>(target.width()),
                                             static_cast<unsigned>(target.height()),
                                             &preCurve);
        if (preFrame != nullptr) {
            QImage preImage(preFrame->rgba, static_cast<int>(preFrame->width),
                            static_cast<int>(preFrame->height),
                            QImage::Format_RGBA8888);
            emit curveHistogramReady(preImage.copy());
            pm_frame_free(preFrame);
        }
    }
}

QSize CanvasPanel::renderTargetSize() const {
    if (sourceWidth_ == 0 || sourceHeight_ == 0 || image_ == nullptr)
        return {64, 64};
    const qreal fit = qMin(image_->width() / static_cast<qreal>(sourceWidth_),
                           image_->height() / static_cast<qreal>(sourceHeight_));
    const qreal density = qMax(1.0, image_->devicePixelRatioF());
    qreal width = sourceWidth_ * fit * image_->zoom() * density;
    qreal height = sourceHeight_ * fit * image_->zoom() * density;
    const qreal maximum = qMax(width, height);
    qreal reduction = maximum > 4096.0 ? 4096.0 / maximum : 1.0;
    reduction = qMin(reduction, sourceWidth_ / qMax(width, 1.0));
    reduction = qMin(reduction, sourceHeight_ / qMax(height, 1.0));
    width *= reduction;
    height *= reduction;
    return {qMax(64, qRound(width)), qMax(64, qRound(height))};
}

void CanvasPanel::reRender() {
    if (engine_ == nullptr || source_ == nullptr || sourceWidth_ == 0) {
        return;
    }
    const QSize target = renderTargetSize();
    const int outW = target.width();
    const int outH = target.height();

    const PmAdjustments adj = currentAdjustments();

    PmFrame *frame = pm_engine_render(static_cast<PmEngine *>(engine_),
                                      static_cast<unsigned>(outW),
                                      static_cast<unsigned>(outH), &adj);
    if (frame == nullptr) {
        emit statusMessage(tr("渲染失败: %1")
                               .arg(QString::fromUtf8(pm_engine_last_error(static_cast<PmEngine *>(engine_)))));
        return;
    }
    QImage frameImage(frame->rgba, static_cast<int>(frame->width),
                      static_cast<int>(frame->height), QImage::Format_RGBA8888);
    const QImage ownedFrame = frameImage.copy();
    lastFrame_ = ownedFrame;
    image_->setImage(ownedFrame);
    emit frameReady(ownedFrame);
    emit rendered(frame->gpu_ms);
    pm_frame_free(frame);
}

void CanvasPanel::setCurvePoints(int channel, const QVector<QPointF> &points) {
    if (engine_ == nullptr || channel < 0 || channel > 3) {
        return;
    }
    QVector<float> flat;
    flat.reserve(points.size() * 2);
    for (const QPointF &point : points) {
        flat.append(static_cast<float>(point.x()));
        flat.append(static_cast<float>(point.y()));
    }
    if (pm_engine_set_curve_points(static_cast<PmEngine *>(engine_),
                                   static_cast<uint8_t>(channel),
                                   flat.constData(),
                                   static_cast<uintptr_t>(points.size())) != 0) {
        emit statusMessage(tr("曲线更新失败: %1")
                               .arg(QString::fromUtf8(pm_engine_last_error(static_cast<PmEngine *>(engine_)))));
        return;
    }
    topHistogramDirty_ = true;
    scheduleRender();
}

void CanvasPanel::setMaskOverlay(const QImage &overlay) {
    image_->setOverlay(overlay);
}

void CanvasPanel::resizeEvent(QResizeEvent *event) {
    QWidget::resizeEvent(event);
    scheduleRender();
}

void CanvasPanel::setHslTargetActive(bool active) {
    hslTargetActive_ = active;
    if (!active) {
        image_->setDragHooks(nullptr, nullptr, nullptr);
        image_->unsetCursor();
        return;
    }
    image_->setCursor(Qt::CrossCursor);
    image_->setDragHooks(
        [this](QPointF imagePos) {
            if (!hslTargetActive_ || lastFrame_.isNull()) return false;
            const int px =
                qBound(0, qRound(imagePos.x()), lastFrame_.width() - 1);
            const int py =
                qBound(0, qRound(imagePos.y()), lastFrame_.height() - 1);
            const int hue = lastFrame_.pixelColor(px, py).hue();
            // Engine HSL sector centers (tone_color.cpp).
            static const int kCenters[8] = {0, 30, 60, 120, 180, 240, 275, 320};
            const int safeHue = hue < 0 ? 0 : hue;
            int sector = 0, best = 360;
            for (int s = 0; s < 8; ++s) {
                int d = std::abs(safeHue - kCenters[s]);
                d = std::min(d, 360 - d);
                if (d < best) {
                    best = d;
                    sector = s;
                }
            }
            emit hslTargetPressed(sector);
            return true;
        },
        [this](QPointF delta) { emit hslTargetDragged(qRound(-delta.y())); },
        []() {});
}
