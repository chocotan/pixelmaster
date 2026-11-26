#include "CanvasPanel.h"

#include "CanvasView.h"
#include "LocalRecords.h"
#include "PortraitControls.h"
#include "pm_engine.h"
#include "pm_crop.h"

#include <QFileInfo>
#include <QFutureWatcher>
#include <QHBoxLayout>
#include <QImage>
#include <QLabel>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QMetaObject>
#include <QResizeEvent>
#include <QShortcut>
#include <QThreadPool>
#include <QTimer>
#include <QToolButton>
#include <QtConcurrent/QtConcurrentRun>

#include <algorithm>
#include <cstdio>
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

void storeLocalSlot(
    std::array<float, PM_LOCAL_ADJUSTMENT_RECORDS * PM_LOCAL_ADJUSTMENT_VALUES> &bank,
    int slot, const float (&local)[14]) {
    if (slot >= 0)
        std::copy(local + 2, local + 14, bank.begin() + slot * 12);
}

} // namespace

CanvasPanel::CanvasPanel(QWidget *parent) : QWidget(parent) {
    for (size_t i = 0; i < kPortraitControls.size(); ++i)
        portraitAdjustments_[i] = float(kPortraitControls[i].default_value);
    for (size_t i = 0; i < kExtendedAdjustmentControls.size(); ++i) {
        const auto &spec = kExtendedAdjustmentControls[i];
        extendedAdjustments_[i] = float(spec.default_value) / spec.scale;
    }
    setObjectName(QStringLiteral("stage"));
    image_ = new CanvasView(this);
    image_->setZoomCallback([this](qreal) {
        emit statusMessage(tr("缩放 %1%").arg(zoomPercent()));
        updateZoomLabel();
        if (renderTimer_ != nullptr) renderTimer_->stop();
        if (zoomRenderTimer_ != nullptr && hasPhoto()) zoomRenderTimer_->start();
    });
    // Bottom-right zoom badge, floating over the canvas like the prototype.
    zoomLabel_ = new QLabel(image_);
    zoomLabel_->setObjectName(QStringLiteral("zoomLabel"));
    zoomLabel_->setAttribute(Qt::WA_TransparentForMouseEvents);
    zoomLabel_->hide();
    loadingLabel_ = new QLabel(tr("解码中…"), image_);
    loadingLabel_->setObjectName(QStringLiteral("loadingLabel"));
    loadingLabel_->setAlignment(Qt::AlignCenter);
    loadingLabel_->setAttribute(Qt::WA_TransparentForMouseEvents);
    loadingLabel_->hide();
    splitCompareButton_ = new QToolButton(image_);
    splitCompareButton_->setObjectName(QStringLiteral("splitCompareButton"));
    splitCompareButton_->setText(tr("分屏对比"));
    splitCompareButton_->setToolTip(tr("拖动分割线实时对比原图与精修效果 (\\)"));
    splitCompareButton_->setCheckable(true);
    splitCompareButton_->setAutoRaise(false);
    splitCompareButton_->hide();
    connect(splitCompareButton_, &QToolButton::toggled, this, [this](bool checked) {
        image_->setSplitCompare(checked);
        emit statusMessage(checked ? tr("已开启分屏对比（拖动黄色分割线对比原图与精修后）")
                                   : tr("已关闭分屏对比"));
    });
    auto *splitShortcut = new QShortcut(QKeySequence(Qt::Key_Backslash), this);
    connect(splitShortcut, &QShortcut::activated, this, [this] {
        if (hasPhoto() && splitCompareButton_->isEnabled()) {
            splitCompareButton_->toggle();
        }
    });
    originalButton_ = new QToolButton(image_);
    originalButton_->setObjectName(QStringLiteral("originalButton"));
    originalButton_->setText(tr("按住原图"));
    originalButton_->setToolTip(tr("按住查看完整原图"));
    originalButton_->setAutoRaise(false);
    originalButton_->hide();
    connect(originalButton_, &QToolButton::pressed, this, [this] {
        showOriginal_ = true;
        image_->setSourceMapping({});
        if (!originalFrame_.isNull()) image_->setImage(originalFrame_);
    });
    connect(originalButton_, &QToolButton::released, this, [this] {
        showOriginal_ = false;
        image_->setSourceMapping(lastFrameMapping_);
        if (!lastFrame_.isNull()) image_->setImage(lastFrame_);
        scheduleRender();
    });
    auto *layout = new QHBoxLayout(this);
    layout->setContentsMargins(0, 0, 0, 0);
    layout->addWidget(image_);

    renderTimer_ = new QTimer(this);
    renderTimer_->setSingleShot(true);
    renderTimer_->setInterval(16);
    connect(renderTimer_, &QTimer::timeout, this, &CanvasPanel::reRender);

    zoomRenderTimer_ = new QTimer(this);
    zoomRenderTimer_->setSingleShot(true);
    zoomRenderTimer_->setInterval(180);
    connect(zoomRenderTimer_, &QTimer::timeout, this,
            &CanvasPanel::reRenderZoomPreview);

    // The pre-curve histogram frame doubles render cost, so it only renders
    // after adjustments settle instead of on every interactive frame.
    histogramTimer_ = new QTimer(this);
    histogramTimer_->setSingleShot(true);
    histogramTimer_->setInterval(350);
    connect(histogramTimer_, &QTimer::timeout, this,
            &CanvasPanel::renderHistogramFrames);

    enginePool_ = new QThreadPool(this);
    enginePool_->setMaxThreadCount(1);

    renderWatcher_ = new QFutureWatcher<RenderResult>(this);
    connect(renderWatcher_, &QFutureWatcher<RenderResult>::finished, this, [this] {
        if (renderWatcher_->future().resultCount() == 0) return;
        const quint64 serial = activeRenderSerial_;
        const RenderResult result = renderWatcher_->result();
        renderInFlight_ = false;
        if (!result.image.isNull() && serial == renderSerial_) {
            lastFrame_ = result.image;
            lastFrameMapping_ = result.sourceMapping;
            image_->setSourceMapping(result.sourceMapping);
            image_->setImage(result.image);
            emit frameReady(result.image);
            emit rendered(result.gpuMs);
        } else if (!result.error.isEmpty() && serial == renderSerial_) {
            if (result.error.contains(QStringLiteral("Unavailable")) ||
                result.error.contains(QStringLiteral("failed terminally"))) {
                retryRenderer();
            } else {
                emit statusMessage(tr("渲染失败: %1").arg(result.error));
            }
        }
        if (renderPending_) {
            const int edge = pendingRenderEdge_;
            renderPending_ = false;
            QTimer::singleShot(0, this, [this, edge] { requestRender(edge); });
        }
    });

    openWatcher_ = new QFutureWatcher<OpenResult>(this);
    connect(openWatcher_, &QFutureWatcher<OpenResult>::finished, this, [this] {
        if (!loading_ || openWatcher_->future().resultCount() == 0) return;
        const OpenResult result = openWatcher_->result();
        const QString path = loadingPath_;
        loading_ = false;
        loadingPath_.clear();
        loadingLabel_->hide();
        if (result.source == nullptr) {
            clearPhoto();
            emit statusMessage(tr("解码失败: %1").arg(result.error));
            emit photoOpened(path, false);
            return;
        }
        source_ = result.source;
        sourceWidth_ = result.width;
        sourceHeight_ = result.height;
        customBank_.clear();
        customBankWidth_ = customBankHeight_ = 0;
        analysisBank_.clear();
        analysisBankWidth_ = analysisBankHeight_ = 0;
        retouchRects_.clear();
        retouchRgba_.clear();
        faceMask_ = {};
        geometryFaces_ = 0;
        geometryValues_.clear();
        originalFrame_ = result.original;
        image_->setComparisonImage(originalFrame_);
        showOriginal_ = false;
        image_->resetView();
        updateZoomLabel();
        emit sourceWhiteBalance(result.kelvin, result.tint);
        curveHistogramDirty_ = true;
        topHistogramDirty_ = true;
        emit photoOpened(path, true);
        histogramTimer_->start();
        reRender();
    });

    histogramWatcher_ = new QFutureWatcher<QPair<QImage, QImage>>(this);
    connect(histogramWatcher_, &QFutureWatcher<QPair<QImage, QImage>>::finished,
            this, [this] {
        if (histogramWatcher_->future().resultCount() == 0) return;
        const QPair<QImage, QImage> frames = histogramWatcher_->result();
        histogramInFlight_ = false;
        if (activeHistogramSourceSerial_ == sourceSerial_) {
            if (!frames.first.isNull()) emit histogramReady(frames.first);
            if (!frames.second.isNull()) emit curveHistogramReady(frames.second);
        }
        if (histogramPending_) {
            histogramPending_ = false;
            QTimer::singleShot(0, this, &CanvasPanel::renderHistogramFrames);
        }
    });

    engine_ = pm_engine_create(nullptr);
}

CanvasPanel::~CanvasPanel() {
    clearPhoto();
    if (engine_ != nullptr) {
        pm_engine_free(static_cast<PmEngine *>(engine_));
        engine_ = nullptr;
    }
}

void CanvasPanel::clearPhoto() {
    renderTimer_->stop();
    zoomRenderTimer_->stop();
    histogramTimer_->stop();
    ++sourceSerial_;
    ++renderSerial_;
    // Waiting on a future first can steal its queued engine job onto this thread.
    if (enginePool_ != nullptr) enginePool_->waitForDone();
    if (loading_) {
        const OpenResult result = openWatcher_->result();
        if (result.source != nullptr) source_ = result.source;
    }
    openWatcher_->setFuture(QFuture<OpenResult>());
    renderWatcher_->setFuture(QFuture<RenderResult>());
    histogramWatcher_->setFuture(QFuture<QPair<QImage, QImage>>());
    loading_ = false;
    loadingPath_.clear();
    renderInFlight_ = renderPending_ = false;
    histogramInFlight_ = histogramPending_ = false;
    if (source_ != nullptr) {
        pm_source_free(static_cast<PmSource *>(source_));
        source_ = nullptr;
    }
    sourceWidth_ = sourceHeight_ = 0;
    lastFrame_ = originalFrame_ = {};
    sourceMapping_ = lastFrameMapping_ = {};
    image_->setSourceMapping({});
    image_->setComparisonImage({});
    if (splitCompareButton_ != nullptr) {
        splitCompareButton_->setChecked(false);
    }
    image_->setSplitCompare(false);
    showOriginal_ = false;
    customBank_.clear();
    customBankWidth_ = customBankHeight_ = 0;
    analysisBank_.clear();
    analysisBankWidth_ = analysisBankHeight_ = 0;
    retouchRects_.clear();
    retouchRgba_.clear();
    faceMask_ = {};
    geometryFaces_ = 0;
    geometryValues_.clear();
    setHslTargetActive(false);
    image_->setEditHooks({});
    image_->setEditPaintHook(nullptr);
    image_->setOverlay({});
    image_->setImage({});
    loadingLabel_->hide();
    updateZoomLabel();
}

bool CanvasPanel::openPhoto(const QString &path) {
    const QFileInfo file(path);
    if (engine_ == nullptr || enginePool_ == nullptr) {
        emit statusMessage(tr("引擎不可用"));
        return false;
    }
    if (loading_) {
        emit statusMessage(tr("照片仍在解码"));
        return false;
    }
    if (!file.isFile()) {
        emit statusMessage(tr("照片不存在: %1").arg(file.absoluteFilePath()));
        return false;
    }

    loading_ = true;
    loadingPath_ = file.absoluteFilePath();
    ++sourceSerial_;
    ++renderSerial_;
    renderPending_ = false;
    renderTimer_->stop();
    zoomRenderTimer_->stop();
    histogramTimer_->stop();
    loadingLabel_->show();
    positionLoadingLabel();
    loadingLabel_->raise();
    emit statusMessage(tr("解码中…"));

    const QByteArray native = loadingPath_.toUtf8();
    PmEngine *engine = static_cast<PmEngine *>(engine_);
    PmSource *oldSource = static_cast<PmSource *>(source_);
    openWatcher_->setFuture(QtConcurrent::run(enginePool_, [engine, oldSource, native] {
        OpenResult result;
        result.source = pm_source_open(engine, native.constData());
        if (result.source == nullptr) {
            result.error = QString::fromUtf8(pm_engine_last_error(engine));
            return result;
        }
        pm_source_dimensions(result.source, &result.width, &result.height);
        if (pm_source_white_balance(result.source, &result.kelvin, &result.tint) != 0) {
            result.kelvin = 0.0f;
            result.tint = 0.0f;
        }
        if (pm_engine_load_source(engine, result.source) != 0) {
            result.error = QString::fromUtf8(pm_engine_last_error(engine));
            pm_source_free(result.source);
            result.source = nullptr;
            return result;
        }
        const qreal scale = qMin(1.0, 4096.0 / qMax(result.width, result.height));
        const unsigned width = static_cast<unsigned>(
            qMax(1, qRound(result.width * scale)));
        const unsigned height = static_cast<unsigned>(
            qMax(1, qRound(result.height * scale)));
        if (pm_engine_set_params_json(engine, "{}") != 0) {
            result.error = QString::fromUtf8(pm_engine_last_error(engine));
            pm_source_free(result.source);
            result.source = nullptr;
            return result;
        }
        PmAdjustments neutral{};
        PmFrame *frame = pm_engine_render(engine, width, height, &neutral);
        if (frame != nullptr) {
            const QImage image(frame->rgba, static_cast<int>(frame->width),
                               static_cast<int>(frame->height),
                               QImage::Format_RGBA8888);
            result.original = image.copy();
            pm_frame_free(frame);
        }
        if (oldSource != nullptr) pm_source_free(oldSource);
        return result;
    }));
    return true;
}

void CanvasPanel::refresh() { scheduleRender(); }

void CanvasPanel::setZoom(qreal zoom) { image_->setZoom(zoom); }
qreal CanvasPanel::zoom() const { return image_->zoom(); }
bool CanvasPanel::renderIdle() const {
    return !loading_ && !renderInFlight_ && !renderPending_ &&
           !renderTimer_->isActive() && !zoomRenderTimer_->isActive() &&
           !histogramTimer_->isActive() && enginePool_->activeThreadCount() == 0;
}

bool CanvasPanel::exportJpeg(const QString &path, int quality) {
    const QString suffix = QFileInfo(path).suffix().toLower();
    if (suffix != QLatin1String("jpg") && suffix != QLatin1String("jpeg")) {
        std::fprintf(stderr, "[qt-export] JPEG export requires .jpg or .jpeg\n");
        emit statusMessage(tr("JPEG 导出路径必须以 .jpg 或 .jpeg 结尾"));
        return false;
    }
    if (engine_ == nullptr || source_ == nullptr || loading_) {
        emit statusMessage(tr("没有可导出的照片"));
        return false;
    }
    enginePool_->waitForDone();
    const QByteArray native = QFileInfo(path).absoluteFilePath().toUtf8();
    const PmAdjustments adjustments = currentAdjustments();
    if (pm_engine_export_jpeg(static_cast<PmEngine *>(engine_), native.constData(),
                              static_cast<uint8_t>(qBound(1, quality, 100)),
                              &adjustments) != 0) {
        const char *error = pm_engine_last_error(static_cast<PmEngine *>(engine_));
        std::fprintf(stderr, "[qt-export] %s\n", error == nullptr ? "unknown error" : error);
        emit statusMessage(tr("导出失败: %1").arg(QString::fromUtf8(error)));
        return false;
    }
    emit statusMessage(tr("已导出 %1").arg(QFileInfo(path).fileName()));
    return true;
}

void CanvasPanel::retryRenderer() {
    if (engine_ == nullptr || enginePool_ == nullptr) return;
    PmEngine *engine = static_cast<PmEngine *>(engine_);
    const QByteArray customBank = customBank_;
    const int customWidth = customBankWidth_;
    const int customHeight = customBankHeight_;
    const QByteArray analysisBank = analysisBank_;
    const int analysisWidth = analysisBankWidth_;
    const int analysisHeight = analysisBankHeight_;
    const QVector<uint32_t> rects = retouchRects_;
    const QByteArray rgba = retouchRgba_;
    const QImage faceMask = faceMask_;
    const unsigned geometryFaces = geometryFaces_;
    const QVector<float> geometry = geometryValues_;
    enginePool_->start([this, engine, customBank, customWidth, customHeight,
                        analysisBank, analysisWidth, analysisHeight, rects, rgba,
                        faceMask, geometryFaces, geometry] {
        int status = pm_engine_retry_renderer(engine);
        if (status == 0 && !customBank.isEmpty())
            status = pm_engine_set_custom_mask_bank(
                engine, customWidth, customHeight, 8,
                reinterpret_cast<const uint8_t *>(customBank.constData()),
                static_cast<uintptr_t>(customBank.size()));
        if (status == 0) status = pm_engine_clear_analysis_masks(engine);
        if (status == 0 && !analysisBank.isEmpty())
            status = pm_engine_set_local_mask_bank(
                engine, analysisWidth, analysisHeight,
                PM_LOCAL_ADJUSTMENT_PERSON_SLOTS * PM_LOCAL_ADJUSTMENT_SEMANTICS,
                reinterpret_cast<const uint8_t *>(analysisBank.constData()),
                static_cast<uintptr_t>(analysisBank.size()));
        if (status == 0)
            status = pm_engine_set_retouch_patches(
                engine, static_cast<uint32_t>(rects.size() / 4), rects.constData(),
                static_cast<uintptr_t>(rects.size()),
                reinterpret_cast<const uint8_t *>(rgba.constData()),
                static_cast<uintptr_t>(rgba.size()));
        if (status == 0 && !faceMask.isNull())
            status = pm_engine_set_face_mask_rgba(
                engine, faceMask.width(), faceMask.height(), faceMask.constBits(),
                static_cast<uintptr_t>(faceMask.sizeInBytes()));
        if (status == 0 && !geometry.isEmpty())
            status = pm_engine_set_geometry_anchors(
                engine, geometryFaces, geometry.constData(),
                static_cast<uintptr_t>(geometry.size()));
        const QString error =
            status == 0 ? QString() : QString::fromUtf8(pm_engine_last_error(engine));
        QMetaObject::invokeMethod(this, [this, status, error] {
            if (status != 0) {
                reportEngineError(tr("渲染器重启失败"), error);
                return;
            }
            emit rendererRestarted();
            scheduleRender();
        });
    });
}

void CanvasPanel::clearAnalysisMasks() {
    analysisBank_.clear();
    analysisBankWidth_ = analysisBankHeight_ = 0;
    retouchRects_.clear();
    retouchRgba_.clear();
    faceMask_ = {};
    geometryFaces_ = 0;
    geometryValues_.clear();
    if (engine_ == nullptr || enginePool_ == nullptr) return;
    PmEngine *engine = static_cast<PmEngine *>(engine_);
    enginePool_->start([this, engine] {
        const int status = pm_engine_clear_analysis_masks(engine);
        const QString error = status == 0 ? QString() : QString::fromUtf8(pm_engine_last_error(engine));
        if (status != 0)
            QMetaObject::invokeMethod(this, [this, error] {
                reportEngineError(tr("清除 AI 蒙版失败"), error);
            });
    });
}

void CanvasPanel::setLocalMaskBank(int width, int height, const QByteArray &bank) {
    if (engine_ == nullptr || enginePool_ == nullptr || width <= 0 || height <= 0 || bank.isEmpty())
        return;
    analysisBank_ = bank;
    analysisBankWidth_ = width;
    analysisBankHeight_ = height;
    PmEngine *engine = static_cast<PmEngine *>(engine_);
    enginePool_->start([this, engine, width, height, bank] {
        const int status = pm_engine_set_local_mask_bank(
            engine, static_cast<uint32_t>(width), static_cast<uint32_t>(height),
            PM_LOCAL_ADJUSTMENT_PERSON_SLOTS * PM_LOCAL_ADJUSTMENT_SEMANTICS,
            reinterpret_cast<const uint8_t *>(bank.constData()),
            static_cast<uintptr_t>(bank.size()));
        const QString error = status == 0 ? QString() : QString::fromUtf8(pm_engine_last_error(engine));
        if (status != 0)
            QMetaObject::invokeMethod(this, [this, error] {
                reportEngineError(tr("AI 蒙版上传失败"), error);
            });
    });
}

void CanvasPanel::setRetouchPatches(const QVector<uint32_t> &rects,
                                    const QByteArray &rgba) {
    if (engine_ == nullptr || enginePool_ == nullptr || rects.size() % 4 != 0) return;
    retouchRects_ = rects;
    retouchRgba_ = rgba;
    PmEngine *engine = static_cast<PmEngine *>(engine_);
    enginePool_->start([this, engine, rects, rgba] {
        const int status = pm_engine_set_retouch_patches(
            engine, static_cast<uint32_t>(rects.size() / 4), rects.constData(),
            static_cast<uintptr_t>(rects.size()),
            reinterpret_cast<const uint8_t *>(rgba.constData()),
            static_cast<uintptr_t>(rgba.size()));
        const QString error = status == 0 ? QString() : QString::fromUtf8(pm_engine_last_error(engine));
        if (status != 0)
            QMetaObject::invokeMethod(this, [this, error] {
                reportEngineError(tr("瑕疵修复数据上传失败"), error);
            });
    });
}

void CanvasPanel::setFaceMask(const QImage &mask) {
    if (engine_ == nullptr || enginePool_ == nullptr || mask.isNull()) return;
    const QImage owned = mask.convertToFormat(QImage::Format_RGBA8888);
    faceMask_ = owned;
    PmEngine *engine = static_cast<PmEngine *>(engine_);
    enginePool_->start([this, engine, owned] {
        const int status = pm_engine_set_face_mask_rgba(
            engine, static_cast<uint32_t>(owned.width()),
            static_cast<uint32_t>(owned.height()), owned.constBits(),
            static_cast<uintptr_t>(owned.sizeInBytes()));
        const QString error = status == 0 ? QString() : QString::fromUtf8(pm_engine_last_error(engine));
        QMetaObject::invokeMethod(this, [this, status, error] {
            if (status != 0)
                reportEngineError(tr("人像蒙版上传失败"), error);
            else
                scheduleRender();
        });
    });
}

void CanvasPanel::setGeometryAnchors(unsigned faces, const QVector<float> &values) {
    if (engine_ == nullptr || enginePool_ == nullptr) return;
    geometryFaces_ = faces;
    geometryValues_ = values;
    PmEngine *engine = static_cast<PmEngine *>(engine_);
    enginePool_->start([this, engine, faces, values] {
        const int status = pm_engine_set_geometry_anchors(
            engine, faces, values.constData(), static_cast<uintptr_t>(values.size()));
        const QString error = status == 0 ? QString() : QString::fromUtf8(pm_engine_last_error(engine));
        QMetaObject::invokeMethod(this, [this, status, error] {
            if (status != 0)
                reportEngineError(tr("人脸几何上传失败"), error);
            else
                scheduleRender();
        });
    });
}

void CanvasPanel::setAdjustment(int field, int value) {
    if (field < 0 || field >= kTotalAdjustmentFields) {
        return;
    }
    // Kelvin maps the -100..100 slider onto 2500..9500 K with 0 = as-shot.
    if (field == FieldKelvin) {
        adjustments_[field] = value == 0 ? 0.0f : 2500.0f + (value + 100.0f) * 35.0f;
    } else if (field < kBaseAdjustmentCount) {
        adjustments_[field] = static_cast<float>(value);
    } else {
        const size_t extIdx = size_t(field - kBaseAdjustmentCount);
        const auto &spec = kExtendedAdjustmentControls[extIdx];
        const float scaled = float(qBound(spec.minimum, value, spec.maximum)) / spec.scale;
        extendedAdjustments_[extIdx] = scaled;
        if (field == 27) detail_[0] = scaled;
        else if (field == 28) detail_[1] = scaled;
        else if (field == 29) detail_[2] = scaled;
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
    detail_[2] = adjustments.sharpen_detail;
    for (size_t i = 0; i < kExtendedAdjustmentControls.size(); ++i) {
        extendedAdjustments_[i] =
            readExtendedAdjustment(adjustments, kExtendedAdjustmentControls[i]);
    }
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
    std::copy(&adjustments.lt_adjustment_bank[0],
              &adjustments.lt_adjustment_bank[0] + localAdjustments_.size(),
              localAdjustments_.begin());
    storeLocalSlot(localAdjustments_, localRecordFor(local_[0], local_[1]), local_);
    std::copy(&adjustments.lt_hsl_bank[0],
              &adjustments.lt_hsl_bank[0] + localHslBank_.size(),
              localHslBank_.begin());
    std::copy(&adjustments.lt_curve_active[0],
              &adjustments.lt_curve_active[0] + localCurveActive_.size(),
              localCurveActive_.begin());
    for (size_t i = 0; i < kPortraitControls.size(); ++i)
        portraitAdjustments_[i] = adjustments.*(kPortraitControls[i].member);
    curveHistogramDirty_ = true;
    topHistogramDirty_ = true;
    scheduleRender();
}

void CanvasPanel::setLocalAdjustment(int field, int value) {
    if (field < 0 || field >= 14) return;
    local_[field] = field == 2 ? value / 100.0f * 5.0f : static_cast<float>(value);
    if (field >= 2) {
        const int active = localRecordFor(local_[0], local_[1]);
        if (active >= 0)
            localAdjustments_[active * 12 + field - 2] = local_[field];
    }
    curveHistogramDirty_ = true;
    topHistogramDirty_ = true;
    scheduleRender();
}

void CanvasPanel::setLocalAdjustments(const PmAdjustments &adjustments) {
    const float local[14] = {
        adjustments.lt_mask,       adjustments.lt_semantic,
        adjustments.lt_exposure,   adjustments.lt_contrast,
        adjustments.lt_brightness, adjustments.lt_highlights,
        adjustments.lt_shadows,    adjustments.lt_whites,
        adjustments.lt_blacks,     adjustments.lt_texture,
        adjustments.lt_clarity,    adjustments.lt_dehaze,
        adjustments.lt_vibrance,   adjustments.lt_saturation};
    std::copy(std::begin(local), std::end(local), std::begin(local_));
    std::copy(&adjustments.lt_adjustment_bank[0],
              &adjustments.lt_adjustment_bank[0] + localAdjustments_.size(),
              localAdjustments_.begin());
    storeLocalSlot(localAdjustments_, localRecordFor(local_[0], local_[1]), local_);
    curveHistogramDirty_ = true;
    topHistogramDirty_ = true;
    scheduleRender();
}

void CanvasPanel::setParamsDocument(const QJsonObject &parameters) {
    if (engine_ == nullptr || enginePool_ == nullptr) return;
    ++renderSerial_;
    const QByteArray crop = QJsonDocument(parameters["crop"].toObject()).toJson(QJsonDocument::Compact);
    char response[8192] = {};
    if (sourceWidth_ && sourceHeight_ &&
        pm_crop_geometry_json(crop.constData(), sourceWidth_, sourceHeight_, PM_CROP_INSPECT,
                              0, 0, 0, response, sizeof(response)) == 0) {
        const auto affine = QJsonDocument::fromJson(response).object()["affine"].toArray();
        if (affine.size() == 6)
            sourceMapping_ = QTransform(affine[0].toDouble() / sourceWidth_, affine[3].toDouble() / sourceHeight_,
                                       affine[1].toDouble() / sourceWidth_, affine[4].toDouble() / sourceHeight_,
                                       affine[2].toDouble() / sourceWidth_, affine[5].toDouble() / sourceHeight_);
    }
    const QByteArray json = QJsonDocument(parameters).toJson(QJsonDocument::Compact);
    PmEngine *engine = static_cast<PmEngine *>(engine_);
    enginePool_->start([this, engine, json] {
        if (pm_engine_set_params_json(engine, json.constData()) == 0) return;
        const QString error = QString::fromUtf8(pm_engine_last_error(engine));
        QMetaObject::invokeMethod(this, [this, error] {
            emit statusMessage(tr("参数加载失败: %1").arg(error));
        }, Qt::QueuedConnection);
    });
}

void CanvasPanel::setPortraitAdjustment(int field, int value) {
    if (field < 0 || field >= int(kPortraitControls.size())) return;
    const auto &control = kPortraitControls[size_t(field)];
    portraitAdjustments_[size_t(field)] = float(qBound(control.minimum, value, control.maximum));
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
    PmAdjustments adj = pm_adjustments_default();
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
    for (size_t i = 0; i < kExtendedAdjustmentControls.size(); ++i) {
        writeExtendedAdjustment(adj, kExtendedAdjustmentControls[i],
                                extendedAdjustments_[i]);
    }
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
    std::copy(localAdjustments_.begin(), localAdjustments_.end(),
              &adj.lt_adjustment_bank[0]);
    std::copy(localHslBank_.begin(), localHslBank_.end(), &adj.lt_hsl_bank[0]);
    std::copy(localCurveActive_.begin(), localCurveActive_.end(),
              &adj.lt_curve_active[0]);
    for (size_t i = 0; i < kPortraitControls.size(); ++i)
        adj.*(kPortraitControls[i].member) = portraitAdjustments_[i];
    return adj;
}

PmAdjustments CanvasPanel::currentLocalAdjustments() const {
    PmAdjustments adj = {};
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
    return adj;
}

void CanvasPanel::scheduleRender() {
    if (!hasPhoto()) return;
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
    if (loading_ || engine_ == nullptr || source_ == nullptr || sourceWidth_ == 0) return;
    if (histogramInFlight_) {
        histogramPending_ = true;
        return;
    }
    const bool needTop = topHistogramDirty_;
    const bool needCurve = curveHistogramDirty_;
    if (!needTop && !needCurve) return;
    topHistogramDirty_ = false;
    curveHistogramDirty_ = false;
    histogramInFlight_ = true;
    activeHistogramSourceSerial_ = sourceSerial_;
    const QSize target = histogramTargetSize();
    const PmAdjustments adj = currentAdjustments();
    PmEngine *engine = static_cast<PmEngine *>(engine_);
    histogramWatcher_->setFuture(QtConcurrent::run(
        enginePool_, [engine, target, adj, needTop, needCurve] {
            auto render = [engine, target](const PmAdjustments &params) {
                PmFrame *frame = pm_engine_render(
                    engine, static_cast<unsigned>(target.width()),
                    static_cast<unsigned>(target.height()), &params);
                if (frame == nullptr) return QImage();
                QImage image(frame->rgba, static_cast<int>(frame->width),
                             static_cast<int>(frame->height),
                             QImage::Format_RGBA8888);
                QImage owned = image.copy();
                pm_frame_free(frame);
                return owned;
            };
            QImage top = needTop ? render(adj) : QImage();
            QImage preCurve;
            if (needCurve) {
                PmAdjustments params = adj;
                params.apply_curve = 0.0f;
                preCurve = render(params);
            }
            return qMakePair(top, preCurve);
        }));
}

QSize CanvasPanel::renderTargetSize(int maximumEdge) const {
    if (sourceWidth_ == 0 || sourceHeight_ == 0 || image_ == nullptr)
        return {64, 64};
    const qreal fit = qMin(image_->width() / static_cast<qreal>(sourceWidth_),
                           image_->height() / static_cast<qreal>(sourceHeight_));
    const qreal density = qMax(1.0, image_->devicePixelRatioF());
    qreal width = sourceWidth_ * fit * image_->zoom() * density;
    qreal height = sourceHeight_ * fit * image_->zoom() * density;
    const qreal maximum = qMax(width, height);
    qreal reduction = maximum > maximumEdge ? maximumEdge / maximum : 1.0;
    reduction = qMin(reduction, sourceWidth_ / qMax(width, 1.0));
    reduction = qMin(reduction, sourceHeight_ / qMax(height, 1.0));
    width *= reduction;
    height *= reduction;
    return {qMax(64, qRound(width)), qMax(64, qRound(height))};
}

void CanvasPanel::requestRender(int maximumEdge) {
    if (loading_ || engine_ == nullptr || source_ == nullptr || sourceWidth_ == 0) return;
    maximumEdge = qBound(512, maximumEdge, 4096);
    const quint64 serial = ++renderSerial_;
    if (renderInFlight_) {
        renderPending_ = true;
        pendingRenderEdge_ = maximumEdge;
        return;
    }
    renderInFlight_ = true;
    activeRenderSerial_ = serial;
    const QSize target = renderTargetSize(maximumEdge);
    const PmAdjustments adj = showOriginal_ ? PmAdjustments{} : currentAdjustments();
    PmEngine *engine = static_cast<PmEngine *>(engine_);
    const auto mapping = sourceMapping_;
    renderWatcher_->setFuture(QtConcurrent::run(enginePool_, [engine, target, adj, mapping] {
        RenderResult result;
        result.sourceMapping = mapping;
        uint32_t nativeWidth = 0, nativeHeight = 0;
        if (pm_engine_output_size(engine, &adj, &nativeWidth, &nativeHeight) != 0) {
            result.error = QString::fromUtf8(pm_engine_last_error(engine));
            return result;
        }
        const qreal edge = qMax(target.width(), target.height());
        const qreal scale = qMin(1.0, edge / qMax(nativeWidth, nativeHeight));
        const unsigned width = unsigned(qMax(1, qRound(nativeWidth * scale)));
        const unsigned height = unsigned(qMax(1, qRound(nativeHeight * scale)));
        PmFrame *frame = pm_engine_render(engine, width, height, &adj);
        if (frame == nullptr) {
            result.error = QString::fromUtf8(pm_engine_last_error(engine));
            return result;
        }
        QImage image(frame->rgba, static_cast<int>(frame->width),
                     static_cast<int>(frame->height), QImage::Format_RGBA8888);
        result.image = image.copy();
        result.gpuMs = frame->gpu_ms;
        pm_frame_free(frame);
        return result;
    }));
}

void CanvasPanel::reRenderZoomPreview() { requestRender(4096); }

void CanvasPanel::reRender() { requestRender(4096); }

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
    enginePool_->start([this, engine = static_cast<PmEngine *>(engine_),
                        channel, flat = std::move(flat)] {
        const int status = pm_engine_set_curve_points(
            engine, static_cast<uint8_t>(channel), flat.constData(),
            static_cast<uintptr_t>(flat.size() / 2));
        const QString error = status == 0 ? QString() : QString::fromUtf8(pm_engine_last_error(engine));
        if (status != 0)
            QMetaObject::invokeMethod(this, [this, error] {
                reportEngineError(tr("曲线更新失败"), error);
            });
    });
    topHistogramDirty_ = true;
    scheduleRender();
}

void CanvasPanel::setCropMode(bool active) {
    if (active) {
        showOriginal_ = false;
        originalButton_->setChecked(false);
        if (splitCompareButton_ != nullptr) {
            splitCompareButton_->setChecked(false);
        }
    }
    originalButton_->setEnabled(!active);
    if (splitCompareButton_ != nullptr) {
        splitCompareButton_->setEnabled(!active);
    }
}

void CanvasPanel::setMaskOverlay(const QImage &overlay) {
    image_->setOverlay(overlay);
}

void CanvasPanel::setLocalHslAdjustment(int record, int sector, int component,
                                        int value) {
    if (record < 0 || record >= PM_LOCAL_ADJUSTMENT_RECORDS || sector < 0 || sector >= 8 ||
        component < 0 || component >= 3)
        return;
    localHslBank_[record * 24 + sector * 3 + component] =
        static_cast<float>(qBound(-100, value, 100));
    topHistogramDirty_ = true;
    scheduleRender();
}

void CanvasPanel::setLocalCurveActive(int record, bool active) {
    if (record < 0 || record >= PM_LOCAL_ADJUSTMENT_RECORDS) return;
    localCurveActive_[record] = active ? uint8_t(1) : uint8_t(0);
    topHistogramDirty_ = true;
    scheduleRender();
}

void CanvasPanel::setLocalCurvePoints(int record, int channel,
                                      const QVector<QPointF> &points) {
    if (engine_ == nullptr || record < 0 || record >= PM_LOCAL_ADJUSTMENT_RECORDS || channel < 0 ||
        channel > 3)
        return;
    QVector<float> flat;
    flat.reserve(points.size() * 2);
    for (const QPointF &point : points) {
        flat.append(static_cast<float>(point.x()));
        flat.append(static_cast<float>(point.y()));
    }
    enginePool_->start([this, engine = static_cast<PmEngine *>(engine_), record,
                        channel, flat = std::move(flat)] {
        const int status = pm_engine_set_local_curve_points(
            engine, static_cast<uint8_t>(record), static_cast<uint8_t>(channel),
            flat.constData(), static_cast<uintptr_t>(flat.size() / 2));
        const QString error = status == 0 ? QString() : QString::fromUtf8(pm_engine_last_error(engine));
        if (status != 0)
            QMetaObject::invokeMethod(this, [this, error] {
                reportEngineError(tr("局部曲线更新失败"), error);
            });
    });
    topHistogramDirty_ = true;
    scheduleRender();
}

void CanvasPanel::setCustomMaskBank(int width, int height,
                                    const QByteArray &bank) {
    customBank_ = bank;
    customBankWidth_ = width;
    customBankHeight_ = height;
    if (engine_ == nullptr || width <= 0 || height <= 0 || bank.isEmpty())
        return;
    PmEngine *engine = static_cast<PmEngine *>(engine_);
    enginePool_->start([this, engine, width, height, bank] {
        const int status = pm_engine_set_custom_mask_bank(
            engine, static_cast<uint32_t>(width), static_cast<uint32_t>(height), 8,
            reinterpret_cast<const uint8_t *>(bank.constData()),
            static_cast<uintptr_t>(bank.size()));
        const QString error = status == 0 ? QString() : QString::fromUtf8(pm_engine_last_error(engine));
        QMetaObject::invokeMethod(this, [this, status, error] {
            if (status != 0)
                reportEngineError(tr("自定义蒙版上传失败"), error);
            else
                scheduleRender();
        });
    });
}

void CanvasPanel::clearLocalRecord(int record) {
    if (record < 0 || record >= PM_LOCAL_ADJUSTMENT_RECORDS) return;
    std::fill_n(localAdjustments_.begin() + record * PM_LOCAL_ADJUSTMENT_VALUES,
                PM_LOCAL_ADJUSTMENT_VALUES, 0.0f);
    std::fill_n(localHslBank_.begin() + record * PM_LOCAL_ADJUSTMENT_HSL_VALUES,
                PM_LOCAL_ADJUSTMENT_HSL_VALUES, 0.0f);
    localCurveActive_[record] = uint8_t(0);
    const QVector<QPointF> identity{{0.0, 0.0}, {1.0, 1.0}};
    for (int channel = 0; channel < 4; ++channel)
        setLocalCurvePoints(record, channel, identity);
    topHistogramDirty_ = true;
    scheduleRender();
}

void CanvasPanel::setMaskEditHooks(CanvasView::EditHooks hooks) {
    image_->setEditHooks(std::move(hooks));
}

void CanvasPanel::setEditPaintHook(
    std::function<void(QPainter &, const QRectF &)> hook) {
    image_->setEditPaintHook(std::move(hook));
}

qreal CanvasPanel::imageUnitsPerWidgetPixel() const {
    return image_->imageUnitsPerWidgetPixel();
}

void CanvasPanel::resizeEvent(QResizeEvent *event) {
    QWidget::resizeEvent(event);
    scheduleRender();
    updateZoomLabel();
    positionLoadingLabel();
}

void CanvasPanel::positionLoadingLabel() {
    if (loadingLabel_ == nullptr || image_ == nullptr) return;
    loadingLabel_->adjustSize();
    loadingLabel_->move((image_->width() - loadingLabel_->width()) / 2,
                        (image_->height() - loadingLabel_->height()) / 2);
}

void CanvasPanel::reportEngineError(const QString &operation,
                                    const QString &error) {
    emit statusMessage(error.isEmpty() ? operation
                                       : tr("%1: %2").arg(operation, error));
}

void CanvasPanel::updateZoomLabel() {
    if (zoomLabel_ == nullptr || image_ == nullptr) return;
    if (sourceWidth_ == 0 || sourceHeight_ == 0 || image_->width() <= 1) {
        zoomLabel_->hide();
        if (originalButton_ != nullptr) originalButton_->hide();
        if (splitCompareButton_ != nullptr) splitCompareButton_->hide();
        return;
    }
    const int percent = zoomPercent();
    const qreal zoom = image_->zoom();
    zoomLabel_->setText(qAbs(zoom - 1.0) < 0.005
                            ? tr("适合窗口 · %1%").arg(percent)
                            : tr("%1%").arg(percent));
    zoomLabel_->adjustSize();
    zoomLabel_->move(image_->width() - zoomLabel_->width() - 16,
                     image_->height() - zoomLabel_->height() - 14);
    zoomLabel_->show();
    zoomLabel_->raise();
    int rightEdge = zoomLabel_->x();
    if (originalButton_ != nullptr) {
        originalButton_->adjustSize();
        originalButton_->move(rightEdge - originalButton_->width() - 8,
                              zoomLabel_->y());
        originalButton_->show();
        originalButton_->raise();
        rightEdge = originalButton_->x();
    }
    if (splitCompareButton_ != nullptr) {
        splitCompareButton_->adjustSize();
        splitCompareButton_->move(rightEdge - splitCompareButton_->width() - 6,
                                  zoomLabel_->y());
        splitCompareButton_->show();
        splitCompareButton_->raise();
    }
}

int CanvasPanel::zoomPercent() const {
    if (image_ == nullptr || sourceWidth_ == 0 || sourceHeight_ == 0)
        return 100;
    const qreal fit = qMin(image_->width() / static_cast<qreal>(sourceWidth_),
                           image_->height() / static_cast<qreal>(sourceHeight_));
    return qMax(1, qRound(fit * image_->zoom() * 100.0));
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
