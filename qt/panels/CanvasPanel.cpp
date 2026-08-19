#include "CanvasPanel.h"

#include "pm_engine.h"

#include <QFileInfo>
#include <QHBoxLayout>
#include <QImage>
#include <QLabel>
#include <QPixmap>
#include <QResizeEvent>
#include <QTimer>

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
    image_ = new QLabel(this);
    image_->setAlignment(Qt::AlignCenter);
    image_->setMinimumSize(1, 1);
    image_->setStyleSheet(QStringLiteral("background-color:#16181d;"));
    auto *layout = new QHBoxLayout(this);
    layout->setContentsMargins(0, 0, 0, 0);
    layout->addWidget(image_);

    renderTimer_ = new QTimer(this);
    renderTimer_->setSingleShot(true);
    renderTimer_->setInterval(16);
    connect(renderTimer_, &QTimer::timeout, this, &CanvasPanel::reRender);

    engine_ = pm_engine_create(nullptr);
    if (engine_ == nullptr) {
        image_->setText(tr("引擎初始化失败"));
    }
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
    if (pm_engine_load_source(static_cast<PmEngine *>(engine_), source) != 0) {
        emit statusMessage(tr("加载失败: %1")
                               .arg(QString::fromUtf8(pm_engine_last_error(static_cast<PmEngine *>(engine_)))));
        pm_source_free(source);
        source_ = nullptr;
        return false;
    }
    reRender();
    return true;
}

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
    for (int sector = 0; sector < 8; ++sector)
        for (int component = 0; component < 3; ++component)
            hsl_[sector][component] = adjustments.hsl[sector * 3 + component];
    scheduleRender();
}

void CanvasPanel::setHslAdjustment(int sector, int component, int value) {
    if (sector < 0 || sector >= 8 || component < 0 || component >= 3) {
        return;
    }
    hsl_[sector][component] = static_cast<float>(qBound(-100, value, 100));
    scheduleRender();
}

PmAdjustments CanvasPanel::currentAdjustments() const {
    PmAdjustments adj = {};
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
    for (int sector = 0; sector < 8; ++sector) {
        for (int component = 0; component < 3; ++component) {
            adj.hsl[sector * 3 + component] = hsl_[sector][component];
        }
    }
    return adj;
}

void CanvasPanel::scheduleRender() {
    if (renderTimer_ != nullptr) {
        renderTimer_->start();
    }
}

void CanvasPanel::reRender() {
    if (engine_ == nullptr || source_ == nullptr || sourceWidth_ == 0) {
        return;
    }
    const QSize area = image_->size();
    const int outW = qMax(64, area.width());
    const int outH = qMax(64, qRound(outW * static_cast<double>(sourceHeight_) / sourceWidth_));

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
    image_->setPixmap(QPixmap::fromImage(ownedFrame)
                          .scaled(image_->size(), Qt::KeepAspectRatio, Qt::SmoothTransformation));
    emit frameReady(ownedFrame);
    emit rendered(frame->gpu_ms);
    pm_frame_free(frame);
}

void CanvasPanel::resizeEvent(QResizeEvent *event) {
    QWidget::resizeEvent(event);
    scheduleRender();
}
