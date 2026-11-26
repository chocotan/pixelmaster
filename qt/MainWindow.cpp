#include "MainWindow.h"

#include "AdjustmentControls.h"
#include "CustomMasks.h"
#include "LocalRecords.h"
#include "PortraitControls.h"
#include "PortraitMask.h"
#include "Theme.h"
#include "panels/AdjustmentPanel.h"
#include "panels/CanvasPanel.h"
#include "panels/CropPanel.h"
#include "panels/PresetPanel.h"
#include "widgets/CropOverlay.h"
#include "panels/FilmstripPanel.h"
#include "panels/GalleryPanel.h"
#include "panels/LocalTonePanel.h"
#include "panels/PortraitPanel.h"
#include "widgets/HistogramWidget.h"

#include <QAction>
#include <QApplication>
#include <QButtonGroup>
#include <QIcon>
#include <QCoreApplication>
#include <QDir>
#include <QEventLoop>
#include <QFileDialog>
#include <QFileInfo>
#include <QCloseEvent>
#include <QFutureWatcher>
#include <QHBoxLayout>
#include <QInputDialog>
#include <QJsonArray>
#include <QKeySequence>
#include <QLabel>
#include <QLineEdit>
#include <QListWidget>
#include <QListWidgetItem>
#include <QMenu>
#include <QMessageBox>
#include <QPainter>
#include <QPainterPath>
#include <QPointer>
#include <QPointF>
#include <QPushButton>
#include <QFrame>
#include <QResizeEvent>
#include <QSet>
#include <QStatusBar>
#include <QStackedWidget>
#include <QSpinBox>
#include <QTimer>
#include <QToolButton>
#include <QVBoxLayout>
#include <QThreadPool>

#include <memory>

namespace {
constexpr qreal kMinDragRadius = 0.004;
constexpr int kMaxCustomBankDimension = 4096;
constexpr int kMaxBrushStrokePoints = 4096;

struct AnalysisTaskResult {
    std::shared_ptr<PmAnalysisResult> result;
    QString error;
};

bool isAvailableLocalSemantic(int semantic) {
    return semantic >= 0 && semantic < PM_LOCAL_ADJUSTMENT_SEMANTICS &&
           semantic != 11 && semantic != 13;
}

void clearLocalScalars(PmAdjustments &adjustments) {
    adjustments.lt_exposure = adjustments.lt_contrast = adjustments.lt_brightness = 0.0f;
    adjustments.lt_highlights = adjustments.lt_shadows = adjustments.lt_whites = 0.0f;
    adjustments.lt_blacks = adjustments.lt_texture = adjustments.lt_clarity = 0.0f;
    adjustments.lt_dehaze = adjustments.lt_vibrance = adjustments.lt_saturation = 0.0f;
}

// Circular avatar cropped from the canvas frame using a normalized face box.
QPixmap circularFaceThumb(const QImage &frame, const float *box) {
    if (frame.isNull()) return {};
    const float centerX = (box[0] + box[2]) * 0.5f;
    const float centerY = (box[1] + box[3]) * 0.5f;
    const float side = std::max(box[2] - box[0], box[3] - box[1]) * 1.35f;
    const QRect rect =
        QRectF((centerX - side * 0.5f) * frame.width(),
               (centerY - side * 0.5f) * frame.height(),
               side * frame.width(), side * frame.height())
            .toAlignedRect() &
        frame.rect();
    if (rect.isEmpty()) return {};
    const QImage crop = frame.copy(rect).scaled(
        56, 56, Qt::IgnoreAspectRatio, Qt::SmoothTransformation);
    QPixmap out(56, 56);
    out.fill(Qt::transparent);
    QPainter painter(&out);
    painter.setRenderHint(QPainter::Antialiasing);
    QPainterPath path;
    path.addEllipse(0, 0, 56, 56);
    painter.setClipPath(path);
    painter.drawImage(0, 0, crop);
    return out;
}

// Prototype brand mark: a small conic color ring with a white core.
class BrandMark final : public QWidget {
public:
    explicit BrandMark(QWidget *parent = nullptr) : QWidget(parent) {
        setFixedSize(28, 28);
    }

protected:
    void paintEvent(QPaintEvent *) override {
        QPainter painter(this);
        painter.setRenderHint(QPainter::Antialiasing);
        static const QColor kStops[] = {
            QColor(Theme::Colors::kDanger), QColor(Theme::Colors::kWarning),
            QColor(Theme::Colors::kSuccess), QColor(Theme::Colors::kHistogramBlue),
            QColor(Theme::Colors::kAccent), QColor(Theme::Colors::kAi)};
        QConicalGradient gradient(14, 14, 0);
        for (int i = 0; i < 6; ++i)
            gradient.setColorAt(i / 6.0, kStops[i]);
        gradient.setColorAt(1.0, kStops[0]);
        painter.setPen(Qt::NoPen);
        painter.setBrush(gradient);
        painter.drawEllipse(0, 0, 28, 28);
        painter.setBrush(QColor(Theme::Colors::kSurface));
        painter.drawEllipse(6, 6, 16, 16);
        painter.setPen(QPen(QColor(Theme::Colors::kLineStrong), 1));
        painter.setBrush(Qt::NoBrush);
        painter.drawEllipse(6, 6, 16, 16);
    }
};
} // namespace
#include <QtConcurrent>

#include <algorithm>
#include <array>
#include <cmath>

namespace {
const QStringList kAdjustmentKeys = {
    QStringLiteral("exposure"),   QStringLiteral("contrast"),
    QStringLiteral("highlights"), QStringLiteral("shadows"),
    QStringLiteral("whites"),     QStringLiteral("blacks"),
    QStringLiteral("kelvin"),     QStringLiteral("tint"),
    QStringLiteral("brightness"), QStringLiteral("saturation"),
    QStringLiteral("vibrance"),   QStringLiteral("texture"),
    QStringLiteral("clarity"),    QStringLiteral("dehaze")};
constexpr std::array<float PmReshape::*, 10> kReshapeMembers = {
    &PmReshape::face_slim, &PmReshape::face_small, &PmReshape::v_face,
    &PmReshape::chin_len, &PmReshape::chin_sharp, &PmReshape::eye_size,
    &PmReshape::eye_dist, &PmReshape::nose_size, &PmReshape::mouth_size,
    &PmReshape::mouth_width};

bool isRawPath(const QString &path) {
    static const QSet<QString> kRawSuffixes = {
        QStringLiteral("arw"), QStringLiteral("cr2"), QStringLiteral("cr3"),
        QStringLiteral("nef"), QStringLiteral("nrw"), QStringLiteral("dng"),
        QStringLiteral("orf"), QStringLiteral("raf"), QStringLiteral("rw2"),
        QStringLiteral("pef"), QStringLiteral("srw")};
    return kRawSuffixes.contains(QFileInfo(path).suffix().toLower());
}

// params.curves: 4 channels (master/R/G/B), each a list of [x, y] pairs.
QVector<QPointF> curvePointsFromJson(const QJsonObject &params, int channel) {
    const QJsonArray curves = params.value(QStringLiteral("curves")).toArray();
    QVector<QPointF> points;
    if (channel < 0 || channel >= curves.size()) return points;
    const QJsonArray list = curves[channel].toArray();
    points.reserve(list.size());
    for (const QJsonValue &entry : list) {
        const QJsonArray pair = entry.toArray();
        if (pair.size() == 2) {
            points.append(QPointF(pair[0].toDouble(), pair[1].toDouble()));
        }
    }
    return points;
}

QJsonArray curvePointsToJson(const QVector<QPointF> &points) {
    QJsonArray list;
    for (const QPointF &point : points) {
        list.append(QJsonArray({point.x(), point.y()}));
    }
    return list;
}

float number(const QJsonObject &object, const char *key) {
    return static_cast<float>(object.value(QLatin1String(key)).toDouble(0.0));
}

QString localSlotKey(int mask, int semantic);
QString generatedLocalMaskName(int mask, int semantic) {
    if (mask == 2) return QStringLiteral("背景");
    const QString scope = mask == 1
                              ? QStringLiteral("所有人")
                              : mask >= 3 && mask <= 6
                                    ? QStringLiteral("人物%1").arg(mask - 2)
                                    : QString();
    static const QStringList names = {
        QStringLiteral("整个人"),   QStringLiteral("全部衣服"),
        QStringLiteral("全部皮肤"), QStringLiteral("面部皮肤"),
        QStringLiteral("身体皮肤"), QStringLiteral("头发"),
        QStringLiteral("眉毛"),     QStringLiteral("眼睛"),
        QStringLiteral("嘴唇"),     QStringLiteral("牙齿"),
        QStringLiteral("嘴巴"),     QStringLiteral("背景"),
        QStringLiteral("全部面部"), QStringLiteral("颈部皮肤"),
        QStringLiteral("口腔"),     QStringLiteral("眼白"),
        QStringLiteral("眼珠")};
    if (scope.isEmpty() || semantic < 0 || semantic >= names.size()) return {};
    return scope + QStringLiteral("-") + names[semantic];
}
void applyLocalSlot(PmAdjustments &adjustments, const QJsonObject &slot);
void applyLocalAdjustmentBank(PmAdjustments &adjustments, const QJsonObject &localMasks);
void applyLocalHslAndCurveFlags(PmAdjustments &adjustments, const QJsonObject &localMasks);

PmAdjustments adjustmentsFromJson(const QJsonObject &params) {
    PmAdjustments adjustments = pm_adjustments_default();
    adjustments.exposure = number(params, "exposure");
    adjustments.contrast = number(params, "contrast");
    adjustments.highlights = number(params, "highlights");
    adjustments.shadows = number(params, "shadows");
    adjustments.whites = number(params, "whites");
    adjustments.blacks = number(params, "blacks");
    adjustments.brightness = number(params, "brightness");
    adjustments.kelvin = number(params, "kelvin");
    adjustments.tint = number(params, "tint");
    adjustments.saturation = number(params, "saturation");
    adjustments.vibrance = number(params, "vibrance");
    adjustments.texture = number(params, "texture");
    adjustments.clarity = number(params, "clarity");
    adjustments.dehaze = number(params, "dehaze");
    for (const auto &spec : kExtendedAdjustmentControls) {
        if (spec.array_kind == 0) {
            if (params.contains(QString::fromLatin1(spec.json_key))) {
                writeExtendedAdjustment(adjustments, spec, number(params, spec.json_key));
            }
        }
    }
    auto loadFloatArray = [&](const char *key, auto &arr, size_t n) {
        const QJsonArray values = params.value(QString::fromLatin1(key)).toArray();
        for (size_t i = 0; i < n && i < size_t(values.size()); ++i)
            arr[i] = static_cast<float>(values[qsizetype(i)].toDouble());
    };
    loadFloatArray("parametricRegions", adjustments.parametric_regions, 4);
    loadFloatArray("bwMix", adjustments.bw_mix, 8);
    const QJsonArray grading = params.value(QStringLiteral("colorGrading")).toArray();
    for (int w = 0; w < 4 && w < grading.size(); ++w) {
        const QJsonArray wheel = grading[w].toArray();
        for (int c = 0; c < 3 && c < wheel.size(); ++c)
            adjustments.color_grading[w * 3 + c] = static_cast<float>(wheel[c].toDouble());
    }
    const QJsonArray hsl = params.value(QStringLiteral("hsl")).toArray();
    for (int sector = 0; sector < qMin(8, hsl.size()); ++sector) {
        const QJsonArray row = hsl[sector].toArray();
        for (int component = 0; component < qMin(3, row.size()); ++component)
            adjustments.hsl[sector * 3 + component] =
                static_cast<float>(row[component].toDouble());
    }
    adjustments.lt_mask = number(params, "ltMask");
    adjustments.lt_semantic = number(params, "ltSemantic");
    adjustments.lt_exposure = number(params, "ltExposure");
    adjustments.lt_contrast = number(params, "ltContrast");
    adjustments.lt_brightness = number(params, "ltBrightness");
    adjustments.lt_highlights = number(params, "ltHighlights");
    adjustments.lt_shadows = number(params, "ltShadows");
    adjustments.lt_whites = number(params, "ltWhites");
    adjustments.lt_blacks = number(params, "ltBlacks");
    adjustments.lt_texture = number(params, "ltTexture");
    adjustments.lt_clarity = number(params, "ltClarity");
    adjustments.lt_dehaze = number(params, "ltDehaze");
    adjustments.lt_vibrance = number(params, "ltVibrance");
    adjustments.lt_saturation = number(params, "ltSaturation");
    auto loadArray = [&](const char *key, auto &bank) {
        const QJsonArray values = params.value(QString::fromLatin1(key)).toArray();
        for (qsizetype i = 0; i < qMin(qsizetype(std::size(bank)), values.size()); ++i)
            bank[i] = values[i].toDouble();
    };
    loadArray("ltAdjustmentBank", adjustments.lt_adjustment_bank);
    loadArray("ltHslBank", adjustments.lt_hsl_bank);
    loadArray("ltCurveActive", adjustments.lt_curve_active);
    const QJsonObject localMasks = params.value(QStringLiteral("localMasks")).toObject();
    applyLocalAdjustmentBank(adjustments, localMasks);
    applyLocalHslAndCurveFlags(adjustments, localMasks);
    applyLocalSlot(adjustments,
                   localMasks.value(localSlotKey(qRound(adjustments.lt_mask),
                                                 qRound(adjustments.lt_semantic)))
                       .toObject());
    for (const auto &control : kPortraitControls)
        adjustments.*(control.member) = params.contains(QString::fromLatin1(control.key))
            ? number(params, control.key) : float(control.default_value);
    if (!params.contains(QStringLiteral("skinSmooth")))
        adjustments.skin_smooth = number(params, "neutralGraySmooth");
    if (!params.contains(QStringLiteral("skinGlow")))
        adjustments.skin_glow = number(params, "waterySmooth");
    return adjustments;
}

double persistentAdjustment(int field, int value) {
    if (field == 0) return value / 100.0 * 5.0;
    if (field == 6) return value == 0 ? 0.0 : 2500.0 + (value + 100.0) * 35.0;
    return value;
}

QString localSlotKey(int mask, int semantic) {
    // AI slots keep the historic "mask:semantic" keys; custom masks occupy
    // the fixed slots "custom:0".."custom:7".
    if (mask >= 7 && mask <= 14) return CustomMasks::slotKey(mask - 7);
    return QStringLiteral("%1:%2")
        .arg(qBound(0, mask, 6))
        .arg(qBound(0, semantic, PM_LOCAL_ADJUSTMENT_SEMANTICS - 1));
}

void applyLocalSlot(PmAdjustments &adjustments, const QJsonObject &slot) {
    auto value = [&slot](const QString &key, float fallback) {
        return slot.contains(key) ? static_cast<float>(slot.value(key).toDouble()) : fallback;
    };
    adjustments.lt_exposure = value(QStringLiteral("ltExposure"), adjustments.lt_exposure);
    adjustments.lt_contrast = value(QStringLiteral("ltContrast"), adjustments.lt_contrast);
    adjustments.lt_brightness = value(QStringLiteral("ltBrightness"), adjustments.lt_brightness);
    adjustments.lt_highlights = value(QStringLiteral("ltHighlights"), adjustments.lt_highlights);
    adjustments.lt_shadows = value(QStringLiteral("ltShadows"), adjustments.lt_shadows);
    adjustments.lt_whites = value(QStringLiteral("ltWhites"), adjustments.lt_whites);
    adjustments.lt_blacks = value(QStringLiteral("ltBlacks"), adjustments.lt_blacks);
    adjustments.lt_texture = value(QStringLiteral("ltTexture"), adjustments.lt_texture);
    adjustments.lt_clarity = value(QStringLiteral("ltClarity"), adjustments.lt_clarity);
    adjustments.lt_dehaze = value(QStringLiteral("ltDehaze"), adjustments.lt_dehaze);
    adjustments.lt_vibrance = value(QStringLiteral("ltVibrance"), adjustments.lt_vibrance);
    adjustments.lt_saturation = value(QStringLiteral("ltSaturation"), adjustments.lt_saturation);
}


void applyLocalAdjustmentBank(PmAdjustments &adjustments,
                              const QJsonObject &localMasks) {
    for (int mask = 1; mask <= 14; ++mask) {
        const int semantics = mask <= 6 ? PM_LOCAL_ADJUSTMENT_SEMANTICS : 1;
        for (int semantic = 0; semantic < semantics; ++semantic) {
            const QJsonObject saved = localMasks.value(localSlotKey(mask, semantic)).toObject();
            if (saved.isEmpty()) continue;
            PmAdjustments local = {};
            applyLocalSlot(local, saved);
            const float values[12] = {
                local.lt_exposure,   local.lt_contrast,  local.lt_brightness,
                local.lt_highlights, local.lt_shadows,   local.lt_whites,
                local.lt_blacks,     local.lt_texture,   local.lt_clarity,
                local.lt_dehaze,     local.lt_vibrance,  local.lt_saturation};
            const int record = localRecordFor(mask, semantic);
            if (record < 0) continue;
            std::copy(std::begin(values), std::end(values),
                      &adjustments.lt_adjustment_bank[record * 12]);
        }
    }
}

void applyLocalHslAndCurveFlags(PmAdjustments &adjustments,
                                const QJsonObject &localMasks) {
    const int aiRecords = 6 * PM_LOCAL_ADJUSTMENT_SEMANTICS;
    for (int record = 0; record < PM_LOCAL_ADJUSTMENT_RECORDS; ++record) {
        const QString key = record < aiRecords
                                ? localSlotKey(record / PM_LOCAL_ADJUSTMENT_SEMANTICS + 1,
                                               record % PM_LOCAL_ADJUSTMENT_SEMANTICS)
                                : CustomMasks::slotKey(record - aiRecords);
        const QJsonObject slot = localMasks.value(key).toObject();
        if (slot.isEmpty()) continue;
        for (int sector = 0; sector < 8; ++sector)
            for (int component = 0; component < 3; ++component)
                adjustments.lt_hsl_bank[record * 24 + sector * 3 + component] =
                    static_cast<float>(
                        CustomMasks::hslValue(slot, sector, component));
        adjustments.lt_curve_active[record] =
            CustomMasks::curvesIdentity(slot) ? uint8_t(0) : uint8_t(1);
    }
}

QJsonObject localSlotObject(const PmAdjustments &adjustments) {
    QJsonObject slot;
    slot.insert(QStringLiteral("ltExposure"), adjustments.lt_exposure);
    slot.insert(QStringLiteral("ltContrast"), adjustments.lt_contrast);
    slot.insert(QStringLiteral("ltBrightness"), adjustments.lt_brightness);
    slot.insert(QStringLiteral("ltHighlights"), adjustments.lt_highlights);
    slot.insert(QStringLiteral("ltShadows"), adjustments.lt_shadows);
    slot.insert(QStringLiteral("ltWhites"), adjustments.lt_whites);
    slot.insert(QStringLiteral("ltBlacks"), adjustments.lt_blacks);
    slot.insert(QStringLiteral("ltTexture"), adjustments.lt_texture);
    slot.insert(QStringLiteral("ltClarity"), adjustments.lt_clarity);
    slot.insert(QStringLiteral("ltDehaze"), adjustments.lt_dehaze);
    slot.insert(QStringLiteral("ltVibrance"), adjustments.lt_vibrance);
    slot.insert(QStringLiteral("ltSaturation"), adjustments.lt_saturation);
    return slot;
}

bool localSlotHasAdjustments(const QJsonObject &slot) {
    static const QStringList keys = {
        QStringLiteral("ltExposure"),   QStringLiteral("ltContrast"),
        QStringLiteral("ltBrightness"), QStringLiteral("ltHighlights"),
        QStringLiteral("ltShadows"),    QStringLiteral("ltWhites"),
        QStringLiteral("ltBlacks"),     QStringLiteral("ltTexture"),
        QStringLiteral("ltClarity"),    QStringLiteral("ltDehaze"),
        QStringLiteral("ltVibrance"),   QStringLiteral("ltSaturation")};
    for (const QString &key : keys)
        if (std::abs(slot.value(key).toDouble()) > 0.000001) return true;
    if (!CustomMasks::curvesIdentity(slot)) return true;
    for (int sector = 0; sector < 8; ++sector)
        for (int component = 0; component < 3; ++component)
            if (CustomMasks::hslValue(slot, sector, component) != 0) return true;
    return false;
}

QString modelsDirectory() {
    const QString configured = qEnvironmentVariable("PM_MODELS");
    if (!configured.isEmpty()) return configured;
    const QStringList candidates = {
        QDir::current().filePath(QStringLiteral("models")),
        QDir(QCoreApplication::applicationDirPath()).filePath(QStringLiteral("models")),
        QDir(QCoreApplication::applicationDirPath())
            .filePath(QStringLiteral("../share/PixelMaster/models")),
        QDir(QCoreApplication::applicationDirPath())
            .filePath(QStringLiteral("../../models"))};
    for (const QString &candidate : candidates)
        if (QFileInfo::exists(QDir(candidate).filePath(QStringLiteral("scrfd_2.5g_bnkps.onnx"))))
            return QFileInfo(candidate).absoluteFilePath();
    return candidates.first();
}
} // namespace

MainWindow::MainWindow(QWidget *parent) : QMainWindow(parent) {
    setWindowTitle(tr("PixelMaster"));
    setMinimumSize(1100, 700);
    resize(1520, 960);
    buildCentral();
    buildStatusBar();
    projectSaveTimer_ = new QTimer(this);
    projectSaveTimer_->setSingleShot(true);
    projectSaveTimer_->setInterval(500);
    qApp->installEventFilter(this);
    refreshHistory();
    connect(projectSaveTimer_, &QTimer::timeout, this, &MainWindow::saveProjectNow);
    analysisPool_ = new QThreadPool(this);
    analysisPool_->setMaxThreadCount(1);
    const QByteArray models = modelsDirectory().toUtf8();
    if (ai_.isLoaded()) {
        analyzer_ = ai_.create(models.constData());
    } else {
        statusLabel_->setText(ai_.errorString());
    }
}

MainWindow::~MainWindow() {
    qApp->removeEventFilter(this);
    project_.endEdit();
    ++analysisGeneration_;
    if (analysisPool_ != nullptr) analysisPool_->waitForDone();
    // Completed results can still be waiting for their queued finished signal.
    for (QObject *child : children())
        if (auto *watcher = dynamic_cast<QFutureWatcher<AnalysisTaskResult> *>(child))
            delete watcher;
    if (analyzer_ != nullptr) ai_.destroy(analyzer_);
    saveProjectNow();
}

void MainWindow::exportPhoto() {
    const QString path = QFileDialog::getSaveFileName(
        this, tr("导出 JPEG"), QString(), tr("JPEG 图片 (*.jpg *.jpeg)"));
    if (!path.isEmpty()) exportFromCli(QFileInfo(path).suffix().isEmpty() ? path + QStringLiteral(".jpg") : path);
}

void MainWindow::applyAdjustmentFromCli(int field, int value) {
    if (adjustments_ != nullptr) adjustments_->setFieldValue(field, value);
    canvas_->setAdjustment(field, value);
    persistAdjustment(field, value);
    updateCameraMeta();
}

void MainWindow::applyHslFromCli(int sector, int component, int value) {
    if (adjustments_ != nullptr) adjustments_->setHslValue(sector, component, value);
    canvas_->setHslAdjustment(sector, component, value);
    persistHsl(sector, component, value);
}

void MainWindow::applyLocalFromCli(int field, int value) {
    if (field <= 1) {
        persistCurrentLocalSlot();
        if (field == 0) {
            currentLtMask_ = qBound(0, value, 14);
            if (currentLtMask_ == 2 || currentLtMask_ >= 7) currentLtSemantic_ = 0;
        } else {
            currentLtSemantic_ = qBound(0, value, PM_LOCAL_ADJUSTMENT_SEMANTICS - 1);
            if (!isAvailableLocalSemantic(currentLtSemantic_)) currentLtSemantic_ = 0;
        }
        loadLocalSelection(currentLtMask_, currentLtSemantic_);
        updateMaskOverlay();
        return;
    }
    canvas_->setLocalAdjustment(field, value);
    persistLocal(field, value);
    statusLabel_->setText(tr("局部 %1 = %2").arg(field).arg(value));
}

void MainWindow::previewMaskFromCli(int mask, int semantic) {
    updateMaskOverlay(mask, semantic);
}

void MainWindow::applyCurveFromCli(int channel, double midY) {
    const QVector<QPointF> pts{{0.0, 0.0}, {0.5, midY}, {1.0, 1.0}};
    if (adjustments_ != nullptr) adjustments_->setCurvePoints(channel, pts);
    canvas_->setCurvePoints(channel, pts);
}

void MainWindow::applyCustomFromCli(int type) {
    if (type < 0 || type > 2) return;
    QJsonObject seed;
    if (type == 0) {
        CustomMasks::setRadial(seed, {0.5, 0.5}, {0.35, 0.35});
    } else if (type == 1) {
        CustomMasks::setLinear(seed, {0.25, 0.25}, {0.75, 0.75});
    } else {
        CustomMasks::setBrushDefaults(seed, 0.1, 50.0, 100.0, false);
        CustomMasks::appendStroke(
            seed, CustomMasks::makeStroke(0.1, 50.0, 100.0, false,
                                          {{0.2, 0.5}, {0.8, 0.5}}));
    }
    createCustomMask(type, seed);
    rebuildCustomBank();
}

void MainWindow::applyPortraitFromCli(int field, int value) {
    if (field < 0 || field >= int(kPortraitControls.size())) return;
    auto *input = portrait_->findChild<QSpinBox *>(
        QString::fromLatin1(kPortraitControls[size_t(field)].key) + QStringLiteral("Value"));
    if (input != nullptr) input->setValue(value);
}

void MainWindow::applyReshapeFromCli(int field, int value) {
    if (field >= 0 && field < 10) applyPortraitFromCli(field + 15, value);
    else if (field == 10) applyPortraitFromCli(31, value);
}

bool MainWindow::exportFromCli(const QString &path) {
    if (crop_ && crop_->isActive()) crop_->apply();
    const QString source = currentPhotoPath_;
    if (!waitForReady() || currentPhotoPath_ != source) {
        statusLabel_->setText(tr("照片尚未就绪或已切换，请重新导出"));
        return false;
    }
    return canvas_->exportJpeg(path);
}

void MainWindow::setRightTabFromCli(int index) {
    index = qBound(0, index, 5);
    if (crop_ && crop_->isActive() && index != 3) crop_->cancel();
    if (index == 3 && !beginCrop()) index = 0;
    if (rightStack_ != nullptr) rightStack_->setCurrentIndex(index);
    if (histogramBox_ != nullptr) histogramBox_->setVisible(index <= 2);
    for (int i = 0; i < 6; ++i)
        if (tabButtons_[i] != nullptr) tabButtons_[i]->setChecked(i == index);
    updateMaskOverlay();
}

void MainWindow::showMaskListFromCli() {
    if (localTone_ != nullptr) localTone_->showMaskList();
}

void MainWindow::setZoomFromCli(qreal zoom) { canvas_->setZoom(zoom); }

bool MainWindow::waitForReady(int timeoutMs) {
    QEventLoop loop;
    QTimer poll;
    QTimer timeout;
    timeout.setSingleShot(true);
    int stable = 0;
    bool ready = false;
    connect(&timeout, &QTimer::timeout, &loop, &QEventLoop::quit);
    connect(&poll, &QTimer::timeout, &loop, [&] {
        if (!canvas_->isLoading() && !canvas_->hasPhoto()) {
            loop.quit();
            return;
        }
        const bool idle = !canvasFrame_.isNull() && canvas_->renderIdle() &&
                          analysisPool_->activeThreadCount() == 0 && pendingSidecars_ == 0;
        stable = idle ? stable + 1 : 0;
        if (stable >= 3) { ready = true; loop.quit(); }
    });
    poll.start(50);
    timeout.start(timeoutMs);
    loop.exec();
    return ready;
}

bool MainWindow::openProjectFromCli(const QString &path) {
    return loadProject(path);
}

bool MainWindow::importPhotosFromCli(const QStringList &paths) {
    if (!project_.isLoaded() || paths.isEmpty()) return false;
    if (canvas_->isLoading() && !waitForReady()) return false;
    QString error;
    if (!project_.appendPhotos(paths, &error)) {
        if (statusLabel_ != nullptr) statusLabel_->setText(tr("导入失败：%1").arg(error));
        return false;
    }
    filmstrip_->setProject(project_);
    gallery_->setProject(&project_);
    return selectPhoto(project_.currentIndex());
}

bool MainWindow::openPhotoFromCli(const QString &path) {
    const QString absolute = QFileInfo(path).absoluteFilePath();
    if (!canvas_->openPhoto(absolute)) return false;
    ++analysisGeneration_;
    ++portraitMaskGeneration_;
    ++geometryGeneration_;
    ++customBankGeneration_;
    if (inspector_ != nullptr) inspector_->setEnabled(false);
    if (exportAction_ != nullptr) exportAction_->setEnabled(false);
    pendingPhotoPage_ = pages_ == nullptr ? nullptr : pages_->currentWidget();
    showEditor();
    pendingPhotoIndex_ = -1;
    pendingPhotoPath_ = absolute;
    return true;
}

namespace {
QStringList collectPhotosInDirectory(const QString &dirPath) {
    if (dirPath.isEmpty()) return {};
    const QDir dir(dirPath);
    if (!dir.exists()) return {};
    static const QStringList kFilters = {
        QStringLiteral("*.arw"), QStringLiteral("*.cr2"), QStringLiteral("*.cr3"),
        QStringLiteral("*.nef"), QStringLiteral("*.nrw"), QStringLiteral("*.dng"),
        QStringLiteral("*.orf"), QStringLiteral("*.raf"), QStringLiteral("*.rw2"),
        QStringLiteral("*.pef"), QStringLiteral("*.srw"), QStringLiteral("*.jpg"),
        QStringLiteral("*.jpeg"), QStringLiteral("*.png"), QStringLiteral("*.tif"),
        QStringLiteral("*.tiff"), QStringLiteral("*.webp")};
    QStringList result;
    for (const QFileInfo &info : dir.entryInfoList(kFilters, QDir::Files | QDir::Readable, QDir::Name))
        result.append(info.absoluteFilePath());
    return result;
}
} // namespace

void MainWindow::openPhoto() {
    const QStringList paths = QFileDialog::getOpenFileNames(
        this, tr("导入照片"), QString(),
        tr("照片 (*.arw *.cr2 *.cr3 *.nef *.nrw *.dng *.orf *.raf *.rw2 *.pef *.srw *.jpg *.jpeg *.png *.tif *.tiff *.webp)"));
    if (paths.isEmpty()) return;
    if (!project_.isLoaded()) {
        if (paths.size() == 1 && pages_ != nullptr && pages_->currentWidget() == editorPage_) {
            openPhotoFromCli(paths.first());
            return;
        }
        QString folderName = QFileInfo(paths.first()).dir().dirName().trimmed();
        if (folderName.isEmpty() || folderName == QStringLiteral("."))
            folderName = tr("新建图库");
        QString error;
        const QString created = ProjectStore::create(folderName, &error);
        if (created.isEmpty() || !loadProjectInView(created, true)) {
            openPhotoFromCli(paths.first());
            return;
        }
    }
    if (!importPhotosFromCli(paths))
        QMessageBox::warning(this, tr("导入失败"), tr("无法写入当前图库/工程"));
    else
        refreshSidebar();
}

void MainWindow::createProject() {
    bool accepted = false;
    const QString name = QInputDialog::getText(
        this, tr("新建图库 / 项目 / 文件夹"),
        tr("名称（图库、项目与文件夹等价）："),
        QLineEdit::Normal, tr("新建图库"), &accepted);
    if (!accepted) return;
    QString error;
    const QString path = ProjectStore::create(name, &error);
    if (path.isEmpty()) {
        QMessageBox::warning(this, tr("新建失败"), error);
        return;
    }
    refreshSidebar();
    loadProjectInView(path, true);
}

void MainWindow::renameProject(const QString &path) {
    if (path.isEmpty()) return;
    const QString currentName = QFileInfo(path).completeBaseName();
    bool accepted = false;
    const QString newName = QInputDialog::getText(
        this, tr("重命名图库 / 项目 / 文件夹"),
        tr("新名称："), QLineEdit::Normal, currentName, &accepted);
    if (!accepted || newName.trimmed().isEmpty() || newName.trimmed() == currentName)
        return;
    if (!saveProjectNow()) return;
    QString error;
    const QString renamedPath = ProjectStore::rename(path, newName, &error);
    if (renamedPath.isEmpty()) {
        QMessageBox::warning(this, tr("重命名失败"), error);
        return;
    }
    if (project_.isLoaded() &&
        QFileInfo(project_.path()).absoluteFilePath() == QFileInfo(path).absoluteFilePath()) {
        project_.setPath(renamedPath);
    }
    refreshSidebar();
    if (gallery_ != nullptr) gallery_->refresh();
    updateTopBar();
    statusLabel_->setText(tr("已重命名为 %1").arg(QFileInfo(renamedPath).completeBaseName()));
}

void MainWindow::importPhotosToProject(const QString &projectPath) {
    const QStringList paths = QFileDialog::getOpenFileNames(
        this, tr("添加照片到图库"), QString(),
        tr("照片 (*.arw *.cr2 *.cr3 *.nef *.nrw *.dng *.orf *.raf *.rw2 *.pef *.srw *.jpg *.jpeg *.png *.tif *.tiff *.webp)"));
    if (paths.isEmpty()) return;
    const bool stayInGallery = pages_ != nullptr && pages_->currentWidget() == gallery_;
    if (!projectPath.isEmpty()) {
        if (!project_.isLoaded() ||
            QFileInfo(project_.path()).absoluteFilePath() != QFileInfo(projectPath).absoluteFilePath()) {
            if (!loadProjectInView(projectPath, true)) return;
        }
    } else if (!project_.isLoaded()) {
        QString folderName = QFileInfo(paths.first()).dir().dirName().trimmed();
        if (folderName.isEmpty() || folderName == QStringLiteral("."))
            folderName = tr("新建图库");
        QString error;
        const QString created = ProjectStore::create(folderName, &error);
        if (created.isEmpty() || !loadProjectInView(created, true)) return;
    }
    QString error;
    if (!project_.appendPhotos(paths, &error)) {
        QMessageBox::warning(this, tr("添加照片失败"), error);
        return;
    }
    refreshSidebar();
    filmstrip_->setProject(project_);
    gallery_->setProject(&project_);
    updateTopBar();
    statusLabel_->setText(tr("已向“%1”添加 %2 张照片").arg(project_.name()).arg(paths.size()));
    if (!stayInGallery) selectPhoto(project_.currentIndex());
}

void MainWindow::importFolderToProject(const QString &projectPath) {
    const QString dir = QFileDialog::getExistingDirectory(
        this, tr("选择要添加照片的文件夹"), QString(),
        QFileDialog::ShowDirsOnly | QFileDialog::DontResolveSymlinks);
    if (dir.isEmpty()) return;
    const QStringList photos = collectPhotosInDirectory(dir);
    if (photos.isEmpty()) {
        QMessageBox::information(this, tr("未找到照片"), tr("所选文件夹内没有受支持的照片格式。"));
        return;
    }
    if (!projectPath.isEmpty()) {
        if (!project_.isLoaded() ||
            QFileInfo(project_.path()).absoluteFilePath() != QFileInfo(projectPath).absoluteFilePath()) {
            if (!loadProjectInView(projectPath, true)) return;
        }
    } else if (!project_.isLoaded()) {
        QString error;
        const QString created = ProjectStore::create(QFileInfo(dir).fileName(), &error);
        if (created.isEmpty() || !loadProjectInView(created, true)) return;
    }
    QString error;
    if (!project_.appendPhotos(photos, &error)) {
        QMessageBox::warning(this, tr("导入文件夹失败"), error);
        return;
    }
    refreshSidebar();
    filmstrip_->setProject(project_);
    gallery_->setProject(&project_);
    updateTopBar();
    statusLabel_->setText(tr("已从文件夹导入 %1 张照片到“%2”").arg(photos.size()).arg(project_.name()));
}

void MainWindow::importFolderAsProject() {
    const QString dir = QFileDialog::getExistingDirectory(
        this, tr("选择本地文件夹创建图库"), QString(),
        QFileDialog::ShowDirsOnly | QFileDialog::DontResolveSymlinks);
    if (dir.isEmpty()) return;
    const QStringList photos = collectPhotosInDirectory(dir);
    QString folderName = QFileInfo(dir).fileName().trimmed();
    if (folderName.isEmpty()) folderName = tr("新建图库");
    QString error;
    const QString created = ProjectStore::create(folderName, &error);
    if (created.isEmpty()) {
        QMessageBox::warning(this, tr("新建图库失败"), error);
        return;
    }
    if (!loadProjectInView(created, true)) return;
    if (!photos.isEmpty()) {
        project_.appendPhotos(photos, &error);
        filmstrip_->setProject(project_);
        gallery_->setProject(&project_);
    }
    refreshSidebar();
    updateTopBar();
    statusLabel_->setText(photos.isEmpty()
                              ? tr("已创建图库“%1”").arg(project_.name())
                              : tr("已创建图库“%1”并导入 %2 张照片").arg(project_.name()).arg(photos.size()));
}

void MainWindow::removePhotoFromProject(int index) {
    if (!project_.isLoaded() || index < 0 || index >= project_.photoCount()) return;
    const QString name = project_.photoName(index);
    QString error;
    if (!project_.removePhoto(index, &error)) {
        if (!error.isEmpty()) QMessageBox::warning(this, tr("移除失败"), error);
        return;
    }
    if (currentPhotoIndex_ == index) {
        currentPhotoIndex_ = -1;
        currentPhotoPath_.clear();
        canvas_->clearPhoto();
        canvasFrame_ = {};
    } else if (currentPhotoIndex_ > index) {
        --currentPhotoIndex_;
    }
    refreshSidebar();
    filmstrip_->setProject(project_);
    gallery_->setProject(&project_);
    updateTopBar();
    statusLabel_->setText(tr("已从图库移除 %1（原片未删除）").arg(name));
}

void MainWindow::handleDroppedPaths(const QStringList &paths) {
    if (paths.isEmpty()) return;
    QStringList files;
    QString firstDirName;
    for (const QString &p : paths) {
        const QFileInfo info(p);
        if (info.isDir()) {
            if (firstDirName.isEmpty()) firstDirName = info.fileName();
            files.append(collectPhotosInDirectory(info.absoluteFilePath()));
        } else if (info.isFile()) {
            files.append(info.absoluteFilePath());
        }
    }
    if (files.isEmpty()) return;
    if (!project_.isLoaded() || (gallery_ != nullptr && !gallery_->photoMode())) {
        QString name = firstDirName;
        if (name.isEmpty()) name = QFileInfo(files.first()).dir().dirName();
        if (name.isEmpty() || name == QStringLiteral(".")) name = tr("新建图库");
        QString error;
        const QString created = ProjectStore::create(name, &error);
        if (created.isEmpty() || !loadProjectInView(created, true)) return;
    }
    QString error;
    if (!project_.appendPhotos(files, &error)) return;
    refreshSidebar();
    filmstrip_->setProject(project_);
    gallery_->setProject(&project_);
    updateTopBar();
    statusLabel_->setText(tr("已向“%1”添加 %2 张照片").arg(project_.name()).arg(files.size()));
}

void MainWindow::deleteProject(const QString &path) {
    const QString name = QFileInfo(path).completeBaseName();
    if (QMessageBox::question(
            this, tr("删除工程"),
            tr("确定删除工程“%1”？\n原始照片不会被删除。").arg(name),
            QMessageBox::Yes | QMessageBox::No, QMessageBox::No) != QMessageBox::Yes)
        return;
    QString error;
    if (!ProjectStore::remove(path, &error)) {
        QMessageBox::warning(this, tr("删除失败"), error);
        return;
    }
    if (project_.isLoaded() && project_.path() == QFileInfo(path).absoluteFilePath()) {
        projectSaveTimer_->stop();
        project_.clear();
        currentPhotoIndex_ = -1;
        currentPhotoPath_.clear();
        ++portraitMaskGeneration_;
        ++geometryGeneration_;
        ++customBankGeneration_;
        canvas_->clearPhoto();
        canvasFrame_ = {};
        filmstrip_->setProject(project_);
        showLibraryView();
    }
    refreshSidebar();
    if (gallery_ != nullptr && !gallery_->photoMode()) gallery_->refresh();
    statusLabel_->setText(tr("已删除项目 %1").arg(name));
}

void MainWindow::showLibraryView() {
    if (crop_ && crop_->isActive()) crop_->cancel();
    if (!project_.endEdit() || !saveProjectNow()) return;
    if (canvas_->isLoading()) {
        ++analysisGeneration_;
        ++portraitMaskGeneration_;
        ++geometryGeneration_;
        ++customBankGeneration_;
        canvas_->clearPhoto();
        canvasFrame_ = {};
        currentPhotoIndex_ = -1;
        currentPhotoPath_.clear();
    }
    pendingPhotoIndex_ = -2;
    pendingPhotoPath_.clear();
    pendingPhotoPage_ = nullptr;
    if (inspector_ != nullptr) inspector_->setEnabled(true);
    if (exportAction_ != nullptr) exportAction_->setEnabled(canvas_->hasPhoto());
    gallery_->setProject(project_.isLoaded() ? &project_ : nullptr);
    pages_->setCurrentWidget(gallery_);
    backButton_->setVisible(false);
    updateTopBar();
    refreshHistory();
}

void MainWindow::showEditor() {
    pages_->setCurrentWidget(editorPage_);
    backButton_->setVisible(true);
    updateTopBar();
    refreshHistory();
}

void MainWindow::updateTopBar() {
    if (topTitle_ == nullptr) return;
    const bool editing = pages_->currentWidget() == editorPage_;
    if (sidebar_ != nullptr) sidebar_->setVisible(!editing);
    if (libraryMode_ != nullptr) libraryMode_->setChecked(!editing);
    if (refineMode_ != nullptr) refineMode_->setChecked(editing);
    if (project_.isLoaded()) {
        topTitle_->setText(project_.name());
        if (editing) {
            if (currentPhotoIndex_ >= 0)
                topMeta_->clear();
            else
                topMeta_->setText(tr("%1 张照片").arg(project_.photoCount()));
        } else {
            topMeta_->setText(tr("%1 张照片").arg(project_.photoCount()));
        }
    } else if (editing && !currentPhotoPath_.isEmpty()) {
        topTitle_->setText(QFileInfo(currentPhotoPath_).completeBaseName());
        topMeta_->clear();
    } else {
        topTitle_->setText(tr("图库管理"));
        topMeta_->clear();
    }
    if (topMeta_ != nullptr) {
        topMeta_->setVisible(!topMeta_->text().isEmpty());
    }
    updateCameraMeta();
}

void MainWindow::updateCameraMeta() {
    const bool editing = pages_ != nullptr && pages_->currentWidget() == editorPage_;
    if (!editing || canvas_ == nullptr || !canvas_->hasPhoto() || currentPhotoPath_.isEmpty()) {
        if (cameraMeta_ != nullptr) cameraMeta_->setText(QStringLiteral("RGB"));
        if (statusMetaLabel_ != nullptr) statusMetaLabel_->clear();
        return;
    }
    const QString ext = QFileInfo(currentPhotoPath_).suffix().toUpper();
    const QSize sz = canvas_->sourceSize();
    const int kelvin = adjustments_ != nullptr ? qRound(adjustments_->effectiveKelvin()) : 0;
    QStringList parts;
    if (!ext.isEmpty()) parts << ext;
    if (sz.width() > 0 && sz.height() > 0)
        parts << QStringLiteral("%1×%2").arg(sz.width()).arg(sz.height());
    if (kelvin > 0)
        parts << QStringLiteral("%1K").arg(kelvin);
    const QString summary = parts.join(QStringLiteral(" · "));
    if (cameraMeta_ != nullptr)
        cameraMeta_->setText(summary.isEmpty() ? QStringLiteral("RGB") : summary);
    if (statusMetaLabel_ != nullptr)
        statusMetaLabel_->setText(summary);
}

bool MainWindow::loadProject(const QString &path) {
    return loadProjectInView(path, false);
}

bool MainWindow::loadProjectInView(const QString &path, bool stayInLibrary) {
    if (crop_ && crop_->isActive()) crop_->cancel();
    if (!project_.endEdit() || !saveProjectNow()) return false;
    QString error;
    if (!project_.load(path, &error)) {
        QMessageBox::warning(this, tr("工程加载失败"), error);
        return false;
    }
    ++analysisGeneration_;
    ++portraitMaskGeneration_;
    ++geometryGeneration_;
    ++customBankGeneration_;
    pendingPhotoIndex_ = -2;
    pendingPhotoPath_.clear();
    pendingPhotoPage_ = nullptr;
    currentPhotoPath_.clear();
    singlePhotoParams_ = {};
    uploadedLocalCurves_.clear();
    canvasFrame_ = {};
    canvas_->clearPhoto();
    if (exportAction_ != nullptr) exportAction_->setEnabled(false);
    if (inspector_ != nullptr) inspector_->setEnabled(false);
    gallery_->setProject(&project_);
    refreshSidebar();
    filmstrip_->setProject(project_);
    currentPhotoIndex_ = -1;
    refreshHistory();
    if (stayInLibrary) {
        pages_->setCurrentWidget(gallery_);
        backButton_->setVisible(false);
        updateTopBar();
        statusLabel_->setText(
            project_.photoCount() > 0
                ? tr("图库 %1 · 共 %2 张照片").arg(project_.name()).arg(project_.photoCount())
                : tr("图库 %1：请点击“＋ 添加照片”或“📁 导入文件夹”").arg(project_.name()));
        return true;
    }
    showEditor();
    if (project_.photoCount() > 0) {
        const int index = qBound(0, project_.currentIndex(), project_.photoCount() - 1);
        selectPhoto(index);
    } else {
        statusLabel_->setText(tr("工程 %1：请导入照片").arg(project_.name()));
    }
    return true;
}

bool MainWindow::selectPhoto(int index) {
    if (crop_ && crop_->isActive()) crop_->cancel();
    if (!project_.isLoaded() || index < 0 || index >= project_.photoCount()) return false;
    if (!saveProjectNow()) return false;
    const QString path = project_.photoPath(index);
    if (!QFileInfo::exists(path)) {
        statusLabel_->setText(tr("照片不存在：%1").arg(path));
        return false;
    }
    if (!canvas_->openPhoto(path)) return false;
    ++analysisGeneration_;
    ++portraitMaskGeneration_;
    ++geometryGeneration_;
    ++customBankGeneration_;
    if (inspector_ != nullptr) inspector_->setEnabled(false);
    if (exportAction_ != nullptr) exportAction_->setEnabled(false);
    pendingPhotoPage_ = pages_ == nullptr ? nullptr : pages_->currentWidget();
    showEditor();
    pendingPhotoIndex_ = index;
    pendingPhotoPath_ = QFileInfo(path).absoluteFilePath();
    return true;
}

void MainWindow::completePhotoOpen(const QString &path, bool success) {
    if (path != pendingPhotoPath_) return;
    if (inspector_ != nullptr) inspector_->setEnabled(canvas_->hasPhoto());
    if (exportAction_ != nullptr) exportAction_->setEnabled(canvas_->hasPhoto());
    const int index = pendingPhotoIndex_;
    QWidget *previousPage = pendingPhotoPage_;
    pendingPhotoIndex_ = -2;
    pendingPhotoPath_.clear();
    pendingPhotoPage_ = nullptr;
    if (!success) {
        if (previousPage != nullptr && pages_ != nullptr) {
            pages_->setCurrentWidget(previousPage);
            backButton_->setVisible(previousPage == editorPage_);
            updateTopBar();
        }
        return;
    }
    if (index < 0) {
        currentPhotoIndex_ = -1;
        currentPhotoPath_ = path;
        singlePhotoParams_ = {};
        activeFace_ = -1;
        localMaskBank_.clear();
        retouchRects_.clear();
        retouchRgba_.clear();
        localMaskWidth_ = localMaskHeight_ = 0;
        customMaskBank_.clear();
        customMaskWidth_ = customMaskHeight_ = 0;
        ++customBankGeneration_;
        dragSlot_ = DragMode::Idle;
        brushStroke_.clear();
        uploadedLocalCurves_.clear();
        canvas_->setMaskEditHooks({});
        canvas_->setEditPaintHook(nullptr);
        localTone_->setActiveTool(-1);
        canvas_->setMaskOverlay(QImage());
        faceBoxes_.clear();
        for (int slot = 0; slot < 4; ++slot) slotFaces_[slot] = -1;
        faceThumbsDirty_ = false;
        localTone_->setPersons({});
        restoreCurrentPhoto(false);
        portrait_->setAnalysisState(0, tr("等待 AI 分析"));
        filmstrip_->setSinglePhoto(path);
        showEditor();
        startAnalysis(path);
        statusLabel_->setText(tr("已打开 %1").arg(QFileInfo(path).fileName()));
        updateTopBar();
        return;
    }
    if (!project_.isLoaded() || index >= project_.photoCount() ||
        QFileInfo(project_.photoPath(index)).absoluteFilePath() != path)
        return;
    finishPhotoSelection(index, path);
}

void MainWindow::finishPhotoSelection(int index, const QString &path) {
    currentPhotoIndex_ = index;
    currentPhotoPath_ = path;
    singlePhotoParams_ = {};
    project_.setCurrentIndex(index);
    activeFace_ = -1;
    localMaskBank_.clear();
    retouchRects_.clear();
    retouchRgba_.clear();
    localMaskWidth_ = localMaskHeight_ = 0;
    customMaskBank_.clear();
    customMaskWidth_ = customMaskHeight_ = 0;
    ++customBankGeneration_;
    dragSlot_ = DragMode::Idle;
    brushStroke_.clear();
    uploadedLocalCurves_.clear();
    canvas_->setMaskEditHooks({});
    canvas_->setEditPaintHook(nullptr);
    localTone_->setActiveTool(-1);
    canvas_->setMaskOverlay(QImage());
    faceBoxes_.clear();
    for (int slot = 0; slot < 4; ++slot) slotFaces_[slot] = -1;
    faceThumbsDirty_ = false;
    localTone_->setPersons({});
    restoreCurrentPhoto(false);
    portrait_->setAnalysisState(0, tr("等待 AI 分析"));
    currentPhotoPath_ = path;
    startAnalysis(path);
    filmstrip_->setCurrentIndex(index);
    scheduleProjectSave();
    statusLabel_->setText(tr("%1 · %2").arg(project_.name(), project_.photoName(index)));
    updateTopBar();
}

bool MainWindow::hasProjectPhoto() const {
    return project_.isLoaded() && currentPhotoIndex_ >= 0;
}

bool MainWindow::hasActivePhoto() const {
    return hasProjectPhoto() ||
           (!project_.isLoaded() && !currentPhotoPath_.isEmpty() &&
            canvas_ != nullptr && canvas_->hasPhoto());
}

QJsonObject MainWindow::activePhotoParams() const {
    if (hasProjectPhoto()) return project_.photoParams(currentPhotoIndex_);
    if (!currentPhotoPath_.isEmpty()) return singlePhotoParams_;
    return {};
}

void MainWindow::setActivePhotoParam(const QString &key, double value) {
    if (hasProjectPhoto()) {
        project_.setParam(currentPhotoIndex_, key, value);
    } else if (hasActivePhoto()) {
        singlePhotoParams_.insert(key, value);
    }
}

void MainWindow::setActivePhotoObjectParam(const QString &key, const QJsonObject &value) {
    if (hasProjectPhoto()) {
        project_.setObjectParam(currentPhotoIndex_, key, value);
    } else if (hasActivePhoto()) {
        singlePhotoParams_.insert(key, value);
    }
}

void MainWindow::setActivePhotoArrayParam(const QString &key, const QJsonArray &value) {
    if (hasProjectPhoto()) {
        project_.setArrayParam(currentPhotoIndex_, key, value);
    } else if (hasActivePhoto()) {
        singlePhotoParams_.insert(key, value);
    }
}

void MainWindow::setActivePhotoHsl(int sector, int component, double value) {
    if (sector < 0 || sector >= 8 || component < 0 || component >= 3) return;
    if (hasProjectPhoto()) {
        project_.setHsl(currentPhotoIndex_, sector, component, value);
    } else if (hasActivePhoto()) {
        QJsonArray hsl = singlePhotoParams_.value(QStringLiteral("hsl")).toArray();
        while (hsl.size() < 8) hsl.append(QJsonArray({0.0, 0.0, 0.0}));
        QJsonArray row = hsl[sector].toArray();
        while (row.size() < 3) row.append(0.0);
        row[component] = value;
        hsl[sector] = row;
        singlePhotoParams_.insert(QStringLiteral("hsl"), hsl);
    }
}

void MainWindow::setActivePhotoCurve(int channel, const QJsonArray &points) {
    if (channel < 0 || channel >= 4) return;
    if (hasProjectPhoto()) {
        project_.setCurve(currentPhotoIndex_, channel, points);
    } else if (hasActivePhoto()) {
        QJsonArray curves = singlePhotoParams_.value(QStringLiteral("curves")).toArray();
        while (curves.size() < 4) curves.append(QJsonArray());
        curves[channel] = points;
        singlePhotoParams_.insert(QStringLiteral("curves"), curves);
    }
}

void MainWindow::restoreCurrentPhoto(bool replayAnalysis) {
    if (!hasActivePhoto() || !canvas_->hasPhoto()) return;
    const auto parameters = activePhotoParams();
    auto adjustments = adjustmentsFromJson(parameters);
    const auto masks = parameters["localMasks"].toObject();
    currentLtMask_ = qBound(0, qRound(adjustments.lt_mask), 14);
    currentLtSemantic_ = qBound(0, qRound(adjustments.lt_semantic), PM_LOCAL_ADJUSTMENT_SEMANTICS - 1);
    if (currentLtMask_ >= 7) {
        currentLtSemantic_ = 0;
        adjustments.lt_semantic = 0;
        if (!masks.contains(CustomMasks::slotKey(currentLtMask_ - 7))) {
            currentLtMask_ = 0;
            adjustments.lt_mask = 0;
            clearLocalScalars(adjustments);
        }
    } else if (!isAvailableLocalSemantic(currentLtSemantic_)) {
        currentLtSemantic_ = 0;
        adjustments.lt_semantic = 0;
        clearLocalScalars(adjustments);
    }
    canvas_->setParamsDocument(parameters);
    adjustments_->setRawSource(isRawPath(currentPhotoPath_));
    adjustments_->setAdjustments(adjustments);
    localTone_->setAdjustments(adjustments);
    const auto slot = masks[localSlotKey(currentLtMask_, currentLtSemantic_)].toObject();
    for (int channel = 0; channel < 4; ++channel) {
        const auto points = curvePointsFromJson(parameters, channel);
        adjustments_->setCurvePoints(channel, points);
        canvas_->setCurvePoints(channel, points);
        localTone_->setCurvePoints(channel, CustomMasks::curvePoints(slot, channel));
    }
    for (int sector = 0; sector < 8; ++sector)
        for (int component = 0; component < 3; ++component)
            localTone_->setHslValue(sector, component, CustomMasks::hslValue(slot, sector, component));
    portrait_->setAdjustments(adjustments);
    for (size_t i = 0; i < kReshapeMembers.size(); ++i)
        reshape_.*(kReshapeMembers[i]) = adjustments.*(kPortraitControls[i + 15].member);
    reshape_.body_slim = adjustments.body_slim;
    canvas_->setAdjustments(adjustments);
    refreshCustomList();
    rebuildCustomBank();
    uploadLocalCurves(masks);
    if (currentLtMask_ >= 7) installCustomEditHooks();
    else {
        canvas_->setMaskEditHooks({});
        canvas_->setEditPaintHook(nullptr);
    }
    if (replayAnalysis) {
        uploadPortraitMask();
        uploadReshapeGeometry();
    }
    updateMaskOverlay();
    refreshHistory();
    updateCameraMeta();
}

void MainWindow::persistAdjustment(int field, int value) {
    if (!hasActivePhoto() || field < 0 || field >= kTotalAdjustmentFields) return;
    if (field < kAdjustmentKeys.size()) {
        setActivePhotoParam(kAdjustmentKeys[field], persistentAdjustment(field, value));
    } else {
        const auto &spec = kExtendedAdjustmentControls[size_t(field - kBaseAdjustmentCount)];
        const double stored = double(qBound(spec.minimum, value, spec.maximum)) / double(spec.scale);
        const QString key = QString::fromLatin1(spec.json_key);
        if (spec.array_kind == 0) {
            setActivePhotoParam(key, stored);
        } else if (spec.array_kind == 1 || spec.array_kind == 2) {
            const int len = spec.array_kind == 1 ? 4 : 8;
            QJsonArray arr = activePhotoParams().value(key).toArray();
            while (arr.size() < len) arr.append(0.0);
            arr[spec.array_index] = stored;
            setActivePhotoArrayParam(key, arr);
        } else if (spec.array_kind == 3) {
            QJsonArray grading = activePhotoParams().value(key).toArray();
            while (grading.size() < 4) grading.append(QJsonArray({0.0, 0.0, 0.0}));
            const int wheel = spec.array_index / 3;
            const int comp = spec.array_index % 3;
            QJsonArray row = grading[wheel].toArray();
            while (row.size() < 3) row.append(0.0);
            row[comp] = stored;
            grading[wheel] = row;
            setActivePhotoArrayParam(key, grading);
        }
    }
    scheduleProjectSave();
}

void MainWindow::persistHsl(int sector, int component, int value) {
    if (!hasActivePhoto()) return;
    setActivePhotoHsl(sector, component, value);
    scheduleProjectSave();
}

void MainWindow::persistLocal(int field, int) {
    if (!hasActivePhoto() || field < 2 || field >= 14) return;
    persistCurrentLocalSlot();
    scheduleProjectSave();
}

void MainWindow::persistCurrentLocalSlot() {
    if (!hasActivePhoto() || canvas_ == nullptr) return;
    if (currentLtMask_ < 1 || currentLtMask_ > 14) return; // no record selected
    const PmAdjustments local = canvas_->currentLocalAdjustments();
    QJsonObject localMasks = localMasksObject();
    const QString key = localSlotKey(currentLtMask_, currentLtSemantic_);
    const bool existing = localMasks.contains(key);
    // Merge into the existing object so custom geometry/id/name survive.
    QJsonObject slot = localMasks.value(key).toObject();
    const QJsonObject tone = localSlotObject(local);
    for (auto it = tone.begin(); it != tone.end(); ++it)
        slot.insert(it.key(), it.value());
    if (currentLtMask_ >= 1 && currentLtMask_ <= 6 &&
        slot.value(QStringLiteral("name")).toString().isEmpty()) {
        slot.insert(QStringLiteral("name"),
                    generatedLocalMaskName(currentLtMask_, currentLtSemantic_));
    }
    QJsonArray curves;
    for (int channel = 0; channel < 4; ++channel)
        curves.append(curvePointsToJson(localTone_->curvePoints(channel)));
    slot.insert(QStringLiteral("curves"), curves);
    QJsonArray hsl;
    for (int sector = 0; sector < 8; ++sector)
        hsl.append(QJsonArray({localTone_->hslValue(sector, 0),
                               localTone_->hslValue(sector, 1),
                               localTone_->hslValue(sector, 2)}));
    slot.insert(QStringLiteral("hsl"), hsl);
    if (currentLtMask_ <= 6 && !existing && !localSlotHasAdjustments(slot)) return;
    localMasks.insert(key, slot);
    setActivePhotoObjectParam(QStringLiteral("localMasks"), localMasks);
    refreshCustomList();
}

void MainWindow::loadLocalSelection(int mask, int semantic) {
    if (!hasActivePhoto() || canvas_ == nullptr) return;
    const bool custom = mask >= 7 && mask <= 14;
    if (custom) {
        semantic = 0;
    } else if (!isAvailableLocalSemantic(semantic)) {
        semantic = 0;
    }
    const QJsonObject localMasks = localMasksObject();
    if (custom && !localMasks.contains(CustomMasks::slotKey(mask - 7))) return;
    PmAdjustments target = adjustmentsFromJson(activePhotoParams());
    target.lt_mask = static_cast<float>(mask);
    target.lt_semantic = static_cast<float>(semantic);
    const QJsonObject slot =
        localMasks.value(localSlotKey(mask, semantic)).toObject();
    clearLocalScalars(target);
    applyLocalSlot(target, slot);
    canvas_->setLocalAdjustments(target);
    localTone_->setAdjustments(target);
    for (int channel = 0; channel < 4; ++channel)
        localTone_->setCurvePoints(channel,
                                   CustomMasks::curvePoints(slot, channel));
    for (int sector = 0; sector < 8; ++sector)
        for (int component = 0; component < 3; ++component)
            localTone_->setHslValue(sector, component,
                                    CustomMasks::hslValue(slot, sector, component));
    setActivePhotoParam(QStringLiteral("ltMask"), mask);
    setActivePhotoParam(QStringLiteral("ltSemantic"), semantic);
    scheduleProjectSave();
    if (custom) {
        const QString type = CustomMasks::typeOf(slot);
        localTone_->setToolParams(
            qRound(CustomMasks::feather(slot)), CustomMasks::invert(slot),
            qRound(CustomMasks::brushSize(slot) / 0.25 * 100.0),
            qRound(CustomMasks::brushFeather(slot)),
            qRound(CustomMasks::brushFlow(slot)),
            CustomMasks::brushErase(slot));
        localTone_->setToolContext(type == QLatin1String(CustomMasks::kTypeBrush)
                                       ? 2
                                       : type == QLatin1String(CustomMasks::kTypeLinear)
                                             ? 1
                                             : 0);
        // Dragging must not swap hooks mid-press (brush auto-create).
        if (dragSlot_ == DragMode::Idle) installCustomEditHooks();
    } else if (dragSlot_ == DragMode::Idle) {
        canvas_->setMaskEditHooks({});
        canvas_->setEditPaintHook(nullptr);
    }
}

QJsonObject MainWindow::localMasksObject() const {
    if (!hasActivePhoto()) return {};
    return activePhotoParams()
        .value(QStringLiteral("localMasks"))
        .toObject();
}

void MainWindow::storeLocalMasksObject(const QJsonObject &localMasks) {
    if (!hasActivePhoto()) return;
    setActivePhotoObjectParam(QStringLiteral("localMasks"), localMasks);
    scheduleProjectSave();
}

int MainWindow::currentLocalRecord() const {
    return localRecordFor(currentLtMask_, currentLtSemantic_);
}

void MainWindow::refreshCustomList() {
    QVector<LocalTonePanel::MaskEntry> created;
    QVector<LocalTonePanel::CustomEntry> entries;
    const QJsonObject localMasks = localMasksObject();
    for (int mask = 1; mask <= 6; ++mask) {
        const int semantics = mask == 2 ? 1 : PM_LOCAL_ADJUSTMENT_SEMANTICS;
        for (int semantic = 0; semantic < semantics; ++semantic) {
            if (!isAvailableLocalSemantic(semantic) && !(mask == 2 && semantic == 0))
                continue;
            const QJsonObject slot =
                localMasks.value(localSlotKey(mask, semantic)).toObject();
            const QString name = slot.value(QStringLiteral("name")).toString();
            if (!name.isEmpty()) created.append({mask, semantic, name});
        }
    }
    localTone_->setCreatedMasks(created);
    for (int slot = 0; slot < CustomMasks::kMaxSlots; ++slot) {
        const QJsonObject mask =
            localMasks.value(CustomMasks::slotKey(slot)).toObject();
        if (mask.isEmpty()) continue;
        entries.append({slot, mask.value(QStringLiteral("id")).toInt(0),
                        mask.value(QStringLiteral("name"))
                            .toString(tr("蒙版 %1").arg(slot + 1)),
                        CustomMasks::typeOf(mask),
                        CustomMasks::visible(mask)});
    }
    localTone_->setCustomMasks(entries);
}

void MainWindow::selectCustomSlot(int slot) {
    if (slot < 0 || slot >= CustomMasks::kMaxSlots) return;
    persistCurrentLocalSlot();
    currentLtMask_ = 7 + slot;
    currentLtSemantic_ = 0;
    loadLocalSelection(currentLtMask_, 0);
    updateMaskOverlay();
}

void MainWindow::createCustomMask(int type, const QJsonObject &seed) {
    if (!hasActivePhoto() || type < 0 || type > 2) return;
    QJsonObject localMasks = localMasksObject();
    int slot = -1;
    for (int candidate = 0; candidate < CustomMasks::kMaxSlots; ++candidate) {
        if (!localMasks.contains(CustomMasks::slotKey(candidate))) {
            slot = candidate;
            break;
        }
    }
    if (slot < 0) {
        statusLabel_->setText(tr("最多 8 个自定义蒙版"));
        return;
    }
    static const char *kTypes[] = {CustomMasks::kTypeRadial,
                                   CustomMasks::kTypeLinear,
                                   CustomMasks::kTypeBrush};
    const QStringList typeNames = {tr("径向"), tr("线性"), tr("画笔")};
    const int id =
        localMasks.value(QStringLiteral("_nextId")).toInt(1);
    localMasks.insert(QStringLiteral("_nextId"), id + 1);
    QJsonObject mask = CustomMasks::create(
        id, QStringLiteral("%1 %2").arg(typeNames[type]).arg(id), kTypes[type]);
    for (auto it = seed.begin(); it != seed.end(); ++it)
        mask.insert(it.key(), it.value());
    localMasks.insert(CustomMasks::slotKey(slot), mask);
    storeLocalMasksObject(localMasks);
    refreshCustomList();
    selectCustomSlot(slot);
    rebuildCustomBank();
}

void MainWindow::deleteCustomMask(int slot) {
    if (slot < 0 || slot >= CustomMasks::kMaxSlots) return;
    QJsonObject localMasks = localMasksObject();
    const QString key = CustomMasks::slotKey(slot);
    if (!localMasks.contains(key)) return;
    localMasks.remove(key);
    storeLocalMasksObject(localMasks);
    const int record = PM_LOCAL_ADJUSTMENT_RECORDS - CustomMasks::kMaxSlots + slot;
    canvas_->clearLocalRecord(record);
    for (int channel = 0; channel < 4; ++channel)
        uploadedLocalCurves_.remove(record * 4 + channel);
    if (currentLtMask_ == 7 + slot) {
        currentLtMask_ = 0;
        currentLtSemantic_ = 0;
        setActivePhotoParam(QStringLiteral("ltMask"), 0);
        setActivePhotoParam(QStringLiteral("ltSemantic"), 0);
        canvas_->setLocalAdjustment(0, 0);
        canvas_->setLocalAdjustment(1, 0);
        localTone_->setSelection(0, 0);
        canvas_->setMaskEditHooks({});
        canvas_->setEditPaintHook(nullptr);
    }
    refreshCustomList();
    rebuildCustomBank();
    updateMaskOverlay();
    statusLabel_->setText(tr("已删除自定义蒙版"));
}

QSize MainWindow::customBankSize() const {
    QSize size = canvas_ != nullptr ? canvas_->sourceSize() : QSize();
    const int maxDim = qMax(size.width(), size.height());
    if (maxDim > kMaxCustomBankDimension) {
        const qreal scale = kMaxCustomBankDimension / qreal(maxDim);
        size = QSize(qMax(1, qRound(size.width() * scale)),
                     qMax(1, qRound(size.height() * scale)));
    }
    return size;
}

void MainWindow::rebuildCustomBank() {
    const QSize size = customBankSize();
    if (size.isEmpty() || canvas_ == nullptr) {
        customMaskBank_.clear();
        customMaskWidth_ = customMaskHeight_ = 0;
        return;
    }
    const int generation = ++customBankGeneration_;
    const QJsonObject localMasks = localMasksObject();
    const int w = size.width();
    const int h = size.height();
    ++pendingSidecars_;
    auto *watcher = new QFutureWatcher<QByteArray>(this);
    connect(watcher, &QFutureWatcher<QByteArray>::finished, this,
            [this, watcher, generation, w, h] {
                --pendingSidecars_;
                const QByteArray bank = watcher->result();
                watcher->deleteLater();
                if (generation != customBankGeneration_) return;
                customMaskBank_ = bank;
                customMaskWidth_ = w;
                customMaskHeight_ = h;
                canvas_->setCustomMaskBank(w, h, bank);
                updateMaskOverlay();
            });
    watcher->setFuture(QtConcurrent::run(
        [localMasks, w, h] { return CustomMasks::rasterizeBank(localMasks, w, h); }));
}

void MainWindow::uploadLocalCurves(const QJsonObject &localMasks) {
    QSet<int> wanted;
    const int aiRecords = 6 * PM_LOCAL_ADJUSTMENT_SEMANTICS;
    for (int record = 0; record < PM_LOCAL_ADJUSTMENT_RECORDS; ++record) {
        const QString key = record < aiRecords
                                ? localSlotKey(record / PM_LOCAL_ADJUSTMENT_SEMANTICS + 1,
                                               record % PM_LOCAL_ADJUSTMENT_SEMANTICS)
                                : CustomMasks::slotKey(record - aiRecords);
        const QJsonObject slot = localMasks.value(key).toObject();
        if (slot.isEmpty()) continue;
        for (int channel = 0; channel < 4; ++channel) {
            if (CustomMasks::curveChannelIdentity(slot, channel)) continue;
            canvas_->setLocalCurvePoints(
                record, channel, CustomMasks::curvePoints(slot, channel));
            wanted.insert(record * 4 + channel);
        }
    }
    // Identity-upload any record whose curve belonged to the previous photo
    // so switching photos never leaks stale local curves.
    const QVector<QPointF> identity{{0.0, 0.0}, {1.0, 1.0}};
    for (const int key : uploadedLocalCurves_) {
        if (!wanted.contains(key))
            canvas_->setLocalCurvePoints(key / 4, key % 4, identity);
    }
    uploadedLocalCurves_ = wanted;
}

void MainWindow::showCustomOverlay(int slot) {
    const bool show =
        rightStack_ != nullptr && rightStack_->currentWidget() == localTone_ &&
        slot >= 0 && slot < CustomMasks::kMaxSlots && customMaskWidth_ > 0 &&
        customMaskBank_.size() ==
            qsizetype(customMaskWidth_) * customMaskHeight_ * CustomMasks::kMaxSlots;
    if (!show) {
        canvas_->setMaskOverlay(QImage());
        return;
    }
    const int w = customMaskWidth_;
    const int h = customMaskHeight_;
    const auto *bank =
        reinterpret_cast<const uchar *>(customMaskBank_.constData()) + slot;
    QImage overlay(w, h, QImage::Format_ARGB32);
    for (int y = 0; y < h; ++y) {
        auto *line = reinterpret_cast<QRgb *>(overlay.scanLine(y));
        for (int x = 0; x < w; ++x) {
            const int cover = bank[(static_cast<size_t>(y) * w + x) * 8];
            line[x] = qRgba(255, 40, 40, cover * 115 / 255);
        }
    }
    canvas_->setMaskOverlay(overlay);
}

namespace {
QSizeF radialRadiusForDrag(const QPointF &center, const QPointF &point,
                           const QSize &imageSize) {
    const qreal dx = std::abs(point.x() - center.x()) * imageSize.width();
    const qreal dy = std::abs(point.y() - center.y()) * imageSize.height();
    constexpr qreal kMinorRatio = 0.6;
    if (dx >= dy) {
        return {std::max(kMinDragRadius, dx / imageSize.width()),
                std::max(kMinDragRadius, dx * kMinorRatio / imageSize.height())};
    }
    return {std::max(kMinDragRadius, dy * kMinorRatio / imageSize.width()),
            std::max(kMinDragRadius, dy / imageSize.height())};
}

// Low-resolution red overlay for live drag previews.
QImage previewOverlayForMask(const QJsonObject &mask, const QSize &bankSize) {
    if (bankSize.isEmpty()) return {};
    QSize size = bankSize;
    const int maxDim = qMax(size.width(), size.height());
    if (maxDim > 768) {
        const qreal scale = 768.0 / maxDim;
        size = QSize(qMax(1, qRound(size.width() * scale)),
                     qMax(1, qRound(size.height() * scale)));
    }
    QByteArray coverage(static_cast<qsizetype>(size.width()) * size.height(),
                        char(0));
    CustomMasks::rasterize(mask, size.width(), size.height(),
                           reinterpret_cast<quint8 *>(coverage.data()), 1);
    QImage overlay(size.width(), size.height(), QImage::Format_ARGB32);
    const auto *data = reinterpret_cast<const uchar *>(coverage.constData());
    for (int y = 0; y < size.height(); ++y) {
        auto *line = reinterpret_cast<QRgb *>(overlay.scanLine(y));
        for (int x = 0; x < size.width(); ++x)
            line[x] = qRgba(255, 40, 40,
                            data[y * size.width() + x] * 115 / 255);
    }
    return overlay;
}
} // namespace

QJsonObject MainWindow::dragMaskDraft() const {
    const int tool = localTone_->activeTool();
    if (dragSlot_ == DragMode::Creating) {
        QJsonObject draft = CustomMasks::create(
            0, QString(), tool == 1 ? QString::fromLatin1(CustomMasks::kTypeLinear)
                                    : QString::fromLatin1(CustomMasks::kTypeRadial));
        if (tool == 1) {
            CustomMasks::setLinear(draft, dragAnchor_, dragPoint_);
        } else {
            CustomMasks::setRadial(draft, dragAnchor_, dragRadius_);
        }
        draft.insert(QStringLiteral("feather"), localTone_->toolFeather());
        draft.insert(QStringLiteral("invert"), localTone_->toolInvert());
        return draft;
    }
    QJsonObject mask = localMasksObject()
                           .value(CustomMasks::slotKey(
                               currentLtMask_ >= 7 ? currentLtMask_ - 7 : 0))
                           .toObject();
    const QString type = CustomMasks::typeOf(mask);
    if (type == QLatin1String(CustomMasks::kTypeRadial)) {
        CustomMasks::setRadial(mask, dragAnchor_, dragRadius_);
    } else if (type == QLatin1String(CustomMasks::kTypeLinear)) {
        CustomMasks::setLinear(mask, dragAnchor_, dragPoint_);
    } else if (type == QLatin1String(CustomMasks::kTypeBrush) &&
               !brushStroke_.isEmpty()) {
        CustomMasks::appendStroke(
            mask,
            CustomMasks::makeStroke(localTone_->brushSize() / 100.0 * 0.25,
                                    localTone_->brushFeather(),
                                    localTone_->brushFlow(),
                                    localTone_->brushErase(), brushStroke_));
    }
    return mask;
}

void MainWindow::applyToolParamsToSelection() {
    if (currentLtMask_ < 7 || currentLtMask_ > 14) return;
    const int slot = currentLtMask_ - 7;
    QJsonObject localMasks = localMasksObject();
    QJsonObject mask = localMasks.value(CustomMasks::slotKey(slot)).toObject();
    if (mask.isEmpty()) return;
    const QString type = CustomMasks::typeOf(mask);
    if (type == QLatin1String(CustomMasks::kTypeBrush)) {
        // Brush params become the defaults for future strokes only.
        CustomMasks::setBrushDefaults(
            mask, localTone_->brushSize() / 100.0 * 0.25,
            localTone_->brushFeather(), localTone_->brushFlow(),
            localTone_->brushErase());
        localMasks.insert(CustomMasks::slotKey(slot), mask);
        storeLocalMasksObject(localMasks);
        return;
    }
    mask.insert(QStringLiteral("feather"), localTone_->toolFeather());
    mask.insert(QStringLiteral("invert"), localTone_->toolInvert());
    localMasks.insert(CustomMasks::slotKey(slot), mask);
    storeLocalMasksObject(localMasks);
    rebuildCustomBank();
}

void MainWindow::armCustomTool(int tool) {
    if (tool >= 0) {
        // Mask drawing wins over the targeted-HSL canvas drag.
        adjustments_->setHslTargetChecked(false);
        if (currentLtMask_ != 0 && (tool != 2 || currentLtMask_ < 7)) {
            persistCurrentLocalSlot();
            currentLtMask_ = 0;
            currentLtSemantic_ = 0;
            setActivePhotoParam(QStringLiteral("ltMask"), 0);
            setActivePhotoParam(QStringLiteral("ltSemantic"), 0);
            if (canvas_ != nullptr) {
                canvas_->setLocalAdjustment(0, 0);
                canvas_->setLocalAdjustment(1, 0);
            }
            refreshCustomList();
            updateMaskOverlay();
        }
    }
    installCustomEditHooks();
}

void MainWindow::installCustomEditHooks() {
    const int tool = localTone_->activeTool();
    const bool editing = tool >= 0 || (currentLtMask_ >= 7 && currentLtMask_ <= 14);
    if (!editing) {
        brushCursorValid_ = false;
        canvas_->setMaskEditHooks({});
        canvas_->setEditPaintHook(nullptr);
        return;
    }
    CanvasView::EditHooks hooks;
    // Brush cursor tracking: keep a normalized copy of the pointer position
    // so the paint hook can draw the true brush-size ring; leaving the image
    // (or the view) hides it.
    hooks.hover = [this](QPointF imagePos) {
        if (canvasFrame_.isNull()) {
            brushCursorValid_ = false;
            return;
        }
        const qreal nx = imagePos.x() / canvasFrame_.width();
        const qreal ny = imagePos.y() / canvasFrame_.height();
        if (nx >= 0.0 && nx <= 1.0 && ny >= 0.0 && ny <= 1.0) {
            brushCursor_ = QPointF(nx, ny);
            brushCursorValid_ = true;
        } else {
            brushCursorValid_ = false;
        }
    };
    hooks.press = [this](QPointF imagePos) {
        if (canvasFrame_.isNull()) return false;
        const auto norm = [this](const QPointF &pos) {
            return QPointF(qBound(0.0, pos.x() / canvasFrame_.width(), 1.0),
                           qBound(0.0, pos.y() / canvasFrame_.height(), 1.0));
        };
        const QPointF at = norm(imagePos);
        const int tool = localTone_->activeTool();
        if (tool == 0 || tool == 1) {
            dragSlot_ = DragMode::Creating; // creating a radial/linear mask
            dragAnchor_ = at;
            dragPoint_ = at;
            dragRadius_ = QSizeF(kMinDragRadius, kMinDragRadius);
            return true;
        }
        if (tool == 2) {
            // Auto-create (or reuse) the selected brush mask.
            QJsonObject current;
            if (currentLtMask_ >= 7 && currentLtMask_ <= 14)
                current = localMasksObject()
                              .value(CustomMasks::slotKey(currentLtMask_ - 7))
                              .toObject();
            if (CustomMasks::typeOf(current) !=
                QLatin1String(CustomMasks::kTypeBrush)) {
                dragSlot_ = DragMode::SuppressReinstall; // suppress hook reinstall during auto-create
                createCustomMask(2, {});
                if (currentLtMask_ < 7) {
                    dragSlot_ = DragMode::Idle;
                    return false; // no free slot
                }
            }
            dragSlot_ = static_cast<DragMode>(currentLtMask_ - 7);
            brushStroke_ = {at};
            return true;
        }
        // Re-edit the selected radial/linear mask through its handles.
        if (currentLtMask_ < 7 || currentLtMask_ > 14) return false;
        const QJsonObject mask = localMasksObject()
                                     .value(CustomMasks::slotKey(currentLtMask_ - 7))
                                     .toObject();
        const QString type = CustomMasks::typeOf(mask);
        const QPointF tolerance = canvas_->sourceTolerance(10.0);
        const auto hit = [&at, &tolerance](const QPointF &point) {
            return std::abs(point.x() - at.x()) <= tolerance.x() &&
                   std::abs(point.y() - at.y()) <= tolerance.y();
        };
        if (type == QLatin1String(CustomMasks::kTypeRadial)) {
            const QPointF center = CustomMasks::radialCenter(mask);
            const QSizeF radius = CustomMasks::radialRadius(mask);
            if (hit(center)) {
                dragHandle_ = 0;
            } else if (hit(QPointF(center.x() + radius.width(), center.y()))) {
                dragHandle_ = 1;
            } else if (hit(QPointF(center.x(), center.y() + radius.height()))) {
                dragHandle_ = 2;
            } else {
                return false;
            }
            dragSlot_ = static_cast<DragMode>(currentLtMask_ - 7);
            dragAnchor_ = center;
            dragRadius_ = radius;
            return true;
        }
        if (type == QLatin1String(CustomMasks::kTypeLinear)) {
            const QPointF p0 = CustomMasks::linearP0(mask);
            const QPointF p1 = CustomMasks::linearP1(mask);
            if (hit(p0)) {
                dragHandle_ = 0;
            } else if (hit(p1)) {
                dragHandle_ = 1;
            } else {
                return false;
            }
            dragSlot_ = static_cast<DragMode>(currentLtMask_ - 7);
            dragAnchor_ = p0;
            dragPoint_ = p1;
            return true;
        }
        return false;
    };
    hooks.move = [this](QPointF imagePos) {
        if (dragSlot_ == DragMode::Idle || canvasFrame_.isNull()) return;
        const QPointF at(qBound(0.0, imagePos.x() / canvasFrame_.width(), 1.0),
                         qBound(0.0, imagePos.y() / canvasFrame_.height(), 1.0));
        const int tool = localTone_->activeTool();
        if (dragSlot_ == DragMode::Creating) {
            if (tool == 1) {
                dragPoint_ = at;
            } else {
                dragRadius_ = radialRadiusForDrag(dragAnchor_, at,
                                                  canvas_->sourceSize());
            }
        } else if (tool == 2 && !brushStroke_.isEmpty()) {
            const QPointF last = brushStroke_.last();
            const double dx = (at.x() - last.x()) * canvasFrame_.width();
            const double dy = (at.y() - last.y()) * canvasFrame_.height();
            if (dx * dx + dy * dy >= 4.0 &&
                static_cast<int>(brushStroke_.size()) < kMaxBrushStrokePoints)
                brushStroke_.append(at);
        } else if (currentLtMask_ >= 7) {
            const QJsonObject mask =
                localMasksObject()
                    .value(CustomMasks::slotKey(currentLtMask_ - 7))
                    .toObject();
            const QString type = CustomMasks::typeOf(mask);
            if (type == QLatin1String(CustomMasks::kTypeRadial)) {
                if (dragHandle_ == 0) {
                    dragAnchor_ = at;
                } else if (dragHandle_ == 1) {
                    dragRadius_.setWidth(
                        std::max(kMinDragRadius, std::abs(at.x() - dragAnchor_.x())));
                } else {
                    dragRadius_.setHeight(
                        std::max(kMinDragRadius, std::abs(at.y() - dragAnchor_.y())));
                }
            } else if (type == QLatin1String(CustomMasks::kTypeLinear)) {
                if (dragHandle_ == 0) {
                    dragAnchor_ = at;
                } else {
                    dragPoint_ = at;
                }
            }
        }
        // Live low-res overlay preview; the full bank rebuilds on release.
        canvas_->setMaskOverlay(
            previewOverlayForMask(dragMaskDraft(), customBankSize()));
    };
    hooks.release = [this] {
        if (dragSlot_ == DragMode::Idle) return;
        const int tool = localTone_->activeTool();
        if (dragSlot_ == DragMode::Creating) {
            QJsonObject seed;
            if (tool == 1) {
                const qreal span = std::hypot(dragPoint_.x() - dragAnchor_.x(),
                                              dragPoint_.y() - dragAnchor_.y());
                const QPointF p0 =
                    span < 0.008 ? QPointF(dragAnchor_.x(), std::max(0.0, dragAnchor_.y() - 0.18))
                                 : dragAnchor_;
                const QPointF p1 =
                    span < 0.008 ? QPointF(dragAnchor_.x(), std::min(1.0, dragAnchor_.y() + 0.18))
                                 : dragPoint_;
                CustomMasks::setLinear(seed, p0, p1);
            } else {
                const bool tiny = dragRadius_.width() <= kMinDragRadius + 1e-6 &&
                                  dragRadius_.height() <= kMinDragRadius + 1e-6;
                const QSizeF radius = tiny ? QSizeF(0.22, 0.22) : dragRadius_;
                CustomMasks::setRadial(seed, dragAnchor_, radius);
            }
            seed.insert(QStringLiteral("feather"), localTone_->toolFeather());
            seed.insert(QStringLiteral("invert"), localTone_->toolInvert());
            createCustomMask(tool == 1 ? 1 : 0, seed);
            localTone_->setActiveTool(-1);
        } else if (tool == 2 && !brushStroke_.isEmpty()) {
            QJsonObject localMasks = localMasksObject();
            QJsonObject mask = localMasks
                                   .value(CustomMasks::slotKey(static_cast<int>(dragSlot_)))
                                   .toObject();
            CustomMasks::appendStroke(
                mask,
                CustomMasks::makeStroke(localTone_->brushSize() / 100.0 * 0.25,
                                        localTone_->brushFeather(),
                                        localTone_->brushFlow(),
                                        localTone_->brushErase(), brushStroke_));
            localMasks.insert(CustomMasks::slotKey(static_cast<int>(dragSlot_)), mask);
            storeLocalMasksObject(localMasks);
            rebuildCustomBank();
        } else if (static_cast<int>(dragSlot_) >= 0) {
            QJsonObject localMasks = localMasksObject();
            QJsonObject mask = localMasks
                                   .value(CustomMasks::slotKey(static_cast<int>(dragSlot_)))
                                   .toObject();
            if (CustomMasks::typeOf(mask) ==
                QLatin1String(CustomMasks::kTypeRadial)) {
                CustomMasks::setRadial(mask, dragAnchor_, dragRadius_);
            } else {
                CustomMasks::setLinear(mask, dragAnchor_, dragPoint_);
            }
            localMasks.insert(CustomMasks::slotKey(static_cast<int>(dragSlot_)), mask);
            storeLocalMasksObject(localMasks);
            rebuildCustomBank();
        }
        dragSlot_ = DragMode::Idle;
        dragHandle_ = -1;
        brushStroke_.clear();
        updateMaskOverlay();
        // Defer hook reinstall: we are executing inside the old hooks.
        QTimer::singleShot(0, this, [this] { installCustomEditHooks(); });
    };
    canvas_->setMaskEditHooks(std::move(hooks));
    canvas_->setEditPaintHook(
        [this](QPainter &painter, const QRectF &rect) {
            const int tool = localTone_->activeTool();
            // True-size brush ring follows the cursor while the brush tool
            // is armed, including during the drag itself.
            if (tool == 2 && brushCursorValid_ && !canvasFrame_.isNull() &&
                rect.isValid() && rect.width() > 0 &&
                rightStack_->currentWidget() == localTone_) {
                const double radiusNorm = localTone_->brushSize() / 100.0 * 0.25;
                const QSize source = canvas_->sourceSize();
                const double sourceRadius = radiusNorm * qMax(source.width(), source.height());
                const double rx = sourceRadius / source.width() * rect.width();
                const double ry = sourceRadius / source.height() * rect.height();
                const QPointF center(rect.left() + brushCursor_.x() * rect.width(),
                                     rect.top() + brushCursor_.y() * rect.height());
                painter.setRenderHint(QPainter::Antialiasing);
                painter.setBrush(Qt::NoBrush);
                QColor outlineColor(Theme::Colors::kBg);
                outlineColor.setAlpha(210);
                painter.setPen(QPen(outlineColor, 3.5));
                painter.drawEllipse(center, rx, ry);
                painter.setPen(QPen(QColor(Theme::Colors::kText), 1.5));
                painter.drawEllipse(center, rx, ry);
            }
            if (tool == 2) return;
            const bool creating = dragSlot_ == DragMode::Creating;
            // Mask control lines/handles only while the local tab is active.
            if (rightStack_ != nullptr && rightStack_->currentWidget() != localTone_)
                return;
            QString type;
            QPointF center, p0, p1;
            QSizeF radius;
            if (creating || (tool == 0 || tool == 1)) {
                if (dragSlot_ == DragMode::Idle) return; // armed but not dragging: no guides
                type = tool == 1 ? QString::fromLatin1(CustomMasks::kTypeLinear)
                                 : QString::fromLatin1(CustomMasks::kTypeRadial);
                center = dragAnchor_;
                radius = dragRadius_;
                p0 = dragAnchor_;
                p1 = dragPoint_;
            } else if (currentLtMask_ >= 7 && currentLtMask_ <= 14) {
                const QJsonObject mask =
                    localMasksObject()
                        .value(CustomMasks::slotKey(currentLtMask_ - 7))
                        .toObject();
                type = CustomMasks::typeOf(mask);
                if (type == QLatin1String(CustomMasks::kTypeRadial)) {
                    center = static_cast<int>(dragSlot_) >= 0 ? dragAnchor_
                                            : CustomMasks::radialCenter(mask);
                    radius = static_cast<int>(dragSlot_) >= 0 ? dragRadius_
                                            : CustomMasks::radialRadius(mask);
                } else if (type == QLatin1String(CustomMasks::kTypeLinear)) {
                    p0 = static_cast<int>(dragSlot_) >= 0 ? dragAnchor_ : CustomMasks::linearP0(mask);
                    p1 = static_cast<int>(dragSlot_) >= 0 ? dragPoint_ : CustomMasks::linearP1(mask);
                } else {
                    return; // brush masks need no control lines
                }
            } else {
                return;
            }
            const auto toWidget = [&rect](const QPointF &norm) {
                return QPointF(rect.left() + norm.x() * rect.width(),
                               rect.top() + norm.y() * rect.height());
            };
            painter.setRenderHint(QPainter::Antialiasing);
            QColor outlineColor(Theme::Colors::kBg);
            outlineColor.setAlpha(200);
            const QPen outline(outlineColor, 3.5);
            const QPen line(QColor(Theme::Colors::kText), 1.5);
            const auto dot = [&](const QPointF &norm) {
                const QPointF pos = toWidget(norm);
                painter.setPen(outline);
                painter.setBrush(QColor(Theme::Colors::kText));
                painter.drawEllipse(pos, 5.5, 5.5);
                painter.setPen(line);
                painter.drawEllipse(pos, 5.5, 5.5);
            };
            if (type == QLatin1String(CustomMasks::kTypeRadial)) {
                const QPointF c = toWidget(center);
                const QRectF ellipse(
                    c - QPointF(radius.width() * rect.width(),
                                radius.height() * rect.height()),
                    c + QPointF(radius.width() * rect.width(),
                                radius.height() * rect.height()));
                painter.setBrush(Qt::NoBrush);
                painter.setPen(outline);
                painter.drawEllipse(ellipse);
                painter.setPen(line);
                painter.drawEllipse(ellipse);
                dot(center);
                dot(QPointF(center.x() + radius.width(), center.y()));
                dot(QPointF(center.x(), center.y() + radius.height()));
            } else if (type == QLatin1String(CustomMasks::kTypeLinear)) {
                painter.setPen(outline);
                painter.drawLine(toWidget(p0), toWidget(p1));
                painter.setPen(line);
                painter.drawLine(toWidget(p0), toWidget(p1));
                dot(p0);
                dot(p1);
            }
        });
}

void MainWindow::persistPortrait(int field, int value) {
    if (!hasActivePhoto() || field < 0 ||
        field >= int(kPortraitControls.size()))
        return;
    setActivePhotoParam(QString::fromLatin1(kPortraitControls[size_t(field)].key), value);
    scheduleProjectSave();
}

void MainWindow::startAnalysis(const QString &path, bool forceRefresh) {
    const int generation = ++analysisGeneration_;
    activeFace_ = -1;
    portrait_->setAnalysisState(0, tr("AI 分析中…"));
    localTone_->setPersons({});
    if (analyzer_ == nullptr || analysisPool_ == nullptr) {
        portrait_->setAnalysisState(0, tr("AI 分析器不可用"));
        return;
    }
    const QByteArray native = QFileInfo(path).absoluteFilePath().toUtf8();
    ++pendingSidecars_;
    auto *watcher = new QFutureWatcher<AnalysisTaskResult>(this);
    connect(watcher, &QFutureWatcher<AnalysisTaskResult>::finished, this,
            [this, watcher, generation, path] {
                --pendingSidecars_;
                const AnalysisTaskResult task = watcher->result();
                watcher->deleteLater();
                if (generation != analysisGeneration_ || path != currentPhotoPath_)
                    return;
                if (task.result == nullptr) {
                    portrait_->setAnalysisState(
                        0, task.error.isEmpty() ? tr("AI 分析失败") : task.error);
                    return;
                }
                applyAnalysis(task.result.get());
            });
    watcher->setFuture(QtConcurrent::run(
        analysisPool_, [ai = &ai_, analyzer = analyzer_, native, forceRefresh] {
            AnalysisTaskResult task;
            task.result = std::shared_ptr<PmAnalysisResult>(
                forceRefresh ? ai->refresh(analyzer, native.constData())
                             : ai->analyze(analyzer, native.constData()),
                ai->freeResult);
            if (task.result == nullptr) {
                const char *message = ai->lastError(analyzer);
                if (message != nullptr) task.error = QString::fromUtf8(message);
            }
            return task;
        }));
}

void MainWindow::applyAnalysis(PmAnalysisResult *result) {
    if (canvas_ == nullptr || !canvas_->hasEngine() || result == nullptr) return;
    localMaskBank_.clear();
    retouchRects_.clear();
    retouchRgba_.clear();
    localMaskWidth_ = localMaskHeight_ = 0;
    if (result->local_mask != nullptr && result->local_mask_len > 0) {
        const qsizetype expected = static_cast<qsizetype>(result->proxy_width) *
                                   result->proxy_height *
                                   PM_LOCAL_ADJUSTMENT_PERSON_SLOTS *
                                   PM_LOCAL_ADJUSTMENT_SEMANTICS;
        if (static_cast<qsizetype>(result->local_mask_len) == expected) {
            localMaskBank_ = QByteArray(
                reinterpret_cast<const char *>(result->local_mask),
                static_cast<qsizetype>(result->local_mask_len));
            localMaskWidth_ = static_cast<int>(result->proxy_width);
            localMaskHeight_ = static_cast<int>(result->proxy_height);
        }
    }
    if (result->retouch_rects != nullptr && result->retouch_rects_len > 0) {
        retouchRects_ = QVector<uint32_t>(
            result->retouch_rects,
            result->retouch_rects + result->retouch_rects_len);
    }
    if (result->retouch_rgba != nullptr && result->retouch_rgba_len > 0) {
        retouchRgba_ = QByteArray(
            reinterpret_cast<const char *>(result->retouch_rgba),
            static_cast<qsizetype>(result->retouch_rgba_len));
    }
    faceBoxes_.clear();
    if (result->face_boxes != nullptr && result->face_boxes_len > 0) {
        faceBoxes_ = QVector<float>(
            result->face_boxes, result->face_boxes + result->face_boxes_len);
    }
    for (int slot = 0; slot < 4; ++slot) slotFaces_[slot] = result->slot_faces[slot];
    uploadCachedAnalysisMasks();
    faceThumbsDirty_ = true;
    buildFaceThumbs();
    portrait_->setAnalysisState(
        static_cast<int>(result->face_count),
        tr("%1 张人脸 · %2 ms")
            .arg(result->face_count)
            .arg(result->elapsed_ms, 0, 'f', 0),
        {result->slot_faces[0], result->slot_faces[1], result->slot_faces[2], result->slot_faces[3]});
    updateMaskOverlay();
    uploadReshapeGeometry();
    canvas_->refresh();
}

void MainWindow::uploadCachedAnalysisMasks() {
    if (canvas_ == nullptr || !canvas_->hasEngine()) return;
    canvas_->clearAnalysisMasks();
    if (!localMaskBank_.isEmpty() && localMaskWidth_ > 0 && localMaskHeight_ > 0)
        canvas_->setLocalMaskBank(localMaskWidth_, localMaskHeight_, localMaskBank_);
    if (retouchRects_.size() % 4 == 0)
        canvas_->setRetouchPatches(retouchRects_, retouchRgba_);
    if (!localMaskBank_.isEmpty()) uploadPortraitMask();
}

void MainWindow::buildFaceThumbs() {
    if (!faceThumbsDirty_ || canvasFrame_.isNull()) return;
    QVector<QPixmap> thumbs(4);
    for (int slot = 0; slot < 4; ++slot) {
        const int face = slotFaces_[slot];
        if (face >= 0 && face * 4 + 3 < faceBoxes_.size()) {
            thumbs[slot] =
                circularFaceThumb(canvasFrame_, faceBoxes_.constData() + face * 4);
        }
    }
    localTone_->setPersons(thumbs);
    faceThumbsDirty_ = false;
}

void MainWindow::uploadPortraitMask() {
    const qsizetype pixels = qsizetype(localMaskWidth_) * localMaskHeight_;
    const int generation = ++portraitMaskGeneration_;
    if (canvas_ == nullptr || !canvas_->hasEngine() || localMaskWidth_ <= 0 ||
        localMaskHeight_ <= 0 ||
        localMaskBank_.size() != pixels * PM_LOCAL_ADJUSTMENT_PERSON_SLOTS *
                                     PM_LOCAL_ADJUSTMENT_SEMANTICS)
        return;

    std::array<int, 4> faceSlots;
    std::copy(std::begin(slotFaces_), std::end(slotFaces_), faceSlots.begin());
    const QVector<float> boxes = faceBoxes_;
    const QByteArray bank = localMaskBank_;
    const int sourceWidth = localMaskWidth_;
    const int sourceHeight = localMaskHeight_;
    const int activeFace = activeFace_;
    ++pendingSidecars_;
    auto *watcher = new QFutureWatcher<QImage>(this);
    connect(watcher, &QFutureWatcher<QImage>::finished, this,
            [this, watcher, generation] {
                --pendingSidecars_;
                const QImage mask = watcher->result();
                watcher->deleteLater();
                if (generation == portraitMaskGeneration_ && !mask.isNull())
                    canvas_->setFaceMask(mask);
            });
    watcher->setFuture(QtConcurrent::run(
        [bank, sourceWidth, sourceHeight, boxes, faceSlots, activeFace] {
            return buildPortraitMask(bank, sourceWidth, sourceHeight, boxes, faceSlots, activeFace);
        }));
}

// The selected mask no longer shows a persistent overlay; the red
// highlight only appears while hovering a mask row/chip (maskHovered) and
// disappears on leave (maskUnhovered), or transiently while dragging.
void MainWindow::updateMaskOverlay() {
    canvas_->setMaskOverlay(QImage());
}

void MainWindow::updateMaskOverlay(int mask, int semantic) {
    if (mask >= 7 && mask <= 14) {
        showCustomOverlay(mask - 7);
        return;
    }
    const bool show = rightStack_ != nullptr &&
                      rightStack_->currentWidget() == localTone_ &&
                      mask != 0 && localMaskWidth_ > 0 &&
                      localMaskBank_.size() ==
                  qsizetype(localMaskWidth_) * localMaskHeight_ *
                      PM_LOCAL_ADJUSTMENT_PERSON_SLOTS *
                      PM_LOCAL_ADJUSTMENT_SEMANTICS;
    if (!show) {
        canvas_->setMaskOverlay(QImage());
        return;
    }
    const int w = localMaskWidth_;
    const int h = localMaskHeight_;
    const auto *bank =
        reinterpret_cast<const uchar *>(localMaskBank_.constData());
    semantic = qBound(0, semantic, PM_LOCAL_ADJUSTMENT_SEMANTICS - 1);
    QImage overlay(w, h, QImage::Format_ARGB32);
    for (int y = 0; y < h; ++y) {
        auto *line = reinterpret_cast<QRgb *>(overlay.scanLine(y));
        for (int x = 0; x < w; ++x) {
            const size_t base = (static_cast<size_t>(y) * w + x) *
                                PM_LOCAL_ADJUSTMENT_PERSON_SLOTS *
                                PM_LOCAL_ADJUSTMENT_SEMANTICS;
            int cover = 0;
            if (mask == 2) {
                cover = bank[base + 11];
            } else if (mask == 1) {
                for (int person = 0; person < 4; ++person)
                    cover = std::max(cover,
                                     int(bank[base + person * PM_LOCAL_ADJUSTMENT_SEMANTICS + semantic]));
            } else {
                const int person = qBound(0, mask - 3, 3);
                cover = bank[base + person * PM_LOCAL_ADJUSTMENT_SEMANTICS + semantic];
            }
            line[x] = qRgba(255, 40, 40, cover * 115 / 255);
        }
    }
    canvas_->setMaskOverlay(overlay);
}

void MainWindow::uploadReshapeGeometry() {
    if (analyzer_ == nullptr || analysisPool_ == nullptr || canvas_ == nullptr ||
        !canvas_->hasEngine())
        return;
    const int generation = ++geometryGeneration_;
    const int analysisGeneration = analysisGeneration_;
    const int activeFace = activeFace_;
    const PmReshape reshape = reshape_;
    ++pendingSidecars_;
    struct GeometryResult {
        unsigned faces = 0;
        QVector<float> values;
        QString error;
    };
    auto *watcher = new QFutureWatcher<GeometryResult>(this);
    connect(watcher, &QFutureWatcher<GeometryResult>::finished, this,
            [this, watcher, generation, analysisGeneration] {
                --pendingSidecars_;
                const auto geometry = watcher->result();
                watcher->deleteLater();
                if (generation != geometryGeneration_ ||
                    analysisGeneration != analysisGeneration_)
                    return;
                if (!geometry.error.isEmpty()) {
                    statusLabel_->setText(tr("人脸塑形失败：%1").arg(geometry.error));
                    return;
                }
                // A successful empty result clears the previous inverse warp.
                canvas_->setGeometryAnchors(geometry.faces, geometry.values);
            });
    watcher->setFuture(QtConcurrent::run(
        analysisPool_, [ai = &ai_, analyzer = analyzer_, activeFace, reshape] {
            GeometryResult result;
            PmGeometry *geometry = ai->geometry(analyzer, activeFace, &reshape);
            if (geometry == nullptr) {
                result.error = QString::fromUtf8(ai->lastError(analyzer));
                if (result.error.isEmpty()) result.error = QStringLiteral("geometry generation failed");
                return result;
            }
            result.faces = geometry->faces;
            if (geometry->values != nullptr && geometry->len > 0)
                result.values = QVector<float>(geometry->values,
                                               geometry->values + geometry->len);
            ai->freeGeometry(geometry);
            return result;
        }));
}

void MainWindow::scheduleProjectSave() {
    if (!project_.isEditing()) {
        QString error;
        if (!project_.flushHistory(&error)) statusLabel_->setText(error);
        refreshHistory();
    }
    if (projectSaveTimer_ != nullptr && project_.isLoaded()) projectSaveTimer_->start();
}

bool MainWindow::saveProjectNow() {
    if (projectSaveTimer_ != nullptr) projectSaveTimer_->stop();
    if (!project_.isLoaded()) return true;
    QString error;
    if (project_.save(&error)) return true;
    if (statusLabel_ != nullptr)
        statusLabel_->setText(tr("工程保存失败：%1").arg(error));
    return false;
}

void MainWindow::closeEvent(QCloseEvent *event) {
    if (!saveProjectNow()) {
        event->ignore();
        QMessageBox::warning(this, tr("工程保存失败"),
                             statusLabel_->text() + tr("\n窗口将保持打开，请修复保存位置后重试。"));
        return;
    }
    QMainWindow::closeEvent(event);
}

QWidget *MainWindow::buildSidebar() {
    auto *bar = new QWidget(this);
    bar->setObjectName(QStringLiteral("sidebar"));
    bar->setFixedWidth(244);
    auto *layout = new QVBoxLayout(bar);
    layout->setContentsMargins(0, 0, 0, 0);
    layout->setSpacing(0);

    // Brand row (54px): conic color ring + PixelMaster / 简洁工作台.
    auto *brand = new QWidget(bar);
    brand->setObjectName(QStringLiteral("brandRow"));
    brand->setFixedHeight(54);
    auto *brandLayout = new QHBoxLayout(brand);
    brandLayout->setContentsMargins(16, 0, 16, 0);
    brandLayout->setSpacing(10);
    brandLayout->addWidget(new BrandMark(brand));
    auto *brandText = new QVBoxLayout;
    brandText->setContentsMargins(0, 0, 0, 0);
    brandText->setSpacing(0);
    auto *brandName = new QLabel(tr("PixelMaster"), brand);
    brandName->setObjectName(QStringLiteral("brandName"));
    auto *brandSub = new QLabel(tr("简洁工作台"), brand);
    brandSub->setObjectName(QStringLiteral("brandSub"));
    brandText->addWidget(brandName);
    brandText->addWidget(brandSub);
    brandLayout->addLayout(brandText);
    brandLayout->addStretch();
    layout->addWidget(brand);

    auto *create = new QPushButton(tr("＋ 新建图库 / 文件夹"), bar);
    create->setObjectName(QStringLiteral("newProjectButton"));
    create->setCursor(Qt::PointingHandCursor);
    create->setToolTip(tr("创建新的图库 / 项目 / 文件夹（三者等价）"));
    auto *importFolder = new QPushButton(tr("📁 导入本地文件夹"), bar);
    importFolder->setObjectName(QStringLiteral("actionButton"));
    importFolder->setCursor(Qt::PointingHandCursor);
    importFolder->setToolTip(tr("选择本地文件夹，自动创建同名图库并导入照片"));
    auto *createHost = new QWidget(bar);
    auto *createLayout = new QVBoxLayout(createHost);
    createLayout->setContentsMargins(14, 14, 14, 10);
    createLayout->setSpacing(6);
    createLayout->addWidget(create);
    createLayout->addWidget(importFolder);
    layout->addWidget(createHost);
    connect(create, &QPushButton::clicked, this, &MainWindow::createProject);
    connect(importFolder, &QPushButton::clicked, this, &MainWindow::importFolderAsProject);

    auto *searchHost = new QWidget(bar);
    auto *searchLayout = new QVBoxLayout(searchHost);
    searchLayout->setContentsMargins(14, 0, 14, 12);
    projectSearch_ = new QLineEdit(searchHost);
    projectSearch_->setPlaceholderText(tr("搜索图库 / 文件夹"));
    projectSearch_->setClearButtonEnabled(true);
    searchLayout->addWidget(projectSearch_);
    layout->addWidget(searchHost);

    auto *captionHost = new QWidget(bar);
    auto *captionLayout = new QHBoxLayout(captionHost);
    captionLayout->setContentsMargins(16, 2, 12, 6);
    auto *captionLabel = new QLabel(tr("图库 / 文件夹"), captionHost);
    captionLabel->setObjectName(QStringLiteral("sideSection"));
    auto *allGalleriesBtn = new QPushButton(tr("全部总览"), captionHost);
    allGalleriesBtn->setObjectName(QStringLiteral("quietButton"));
    allGalleriesBtn->setCursor(Qt::PointingHandCursor);
    allGalleriesBtn->setToolTip(tr("返回全部图库/文件夹卡片总览"));
    captionLayout->addWidget(captionLabel);
    captionLayout->addStretch();
    captionLayout->addWidget(allGalleriesBtn);
    layout->addWidget(captionHost);
    connect(allGalleriesBtn, &QPushButton::clicked, this, [this] {
        gallery_->setProject(nullptr);
        pages_->setCurrentWidget(gallery_);
        backButton_->setVisible(false);
        updateTopBar();
    });

    projectList_ = new QListWidget(bar);
    projectList_->setObjectName(QStringLiteral("projectList"));
    projectList_->setSpacing(3);
    projectList_->setFrameShape(QFrame::NoFrame);
    projectList_->setSelectionMode(QAbstractItemView::NoSelection);
    projectList_->setFocusPolicy(Qt::NoFocus);
    projectList_->setMouseTracking(true);
    projectList_->viewport()->setContentsMargins(9, 0, 9, 0);
    projectList_->setContextMenuPolicy(Qt::CustomContextMenu);
    layout->addWidget(projectList_, 1);
    connect(projectList_, &QListWidget::itemClicked, this,
            [this](QListWidgetItem *item) {
                if (item == nullptr) return;
                const QString path = item->data(Qt::UserRole).toString();
                if (!path.isEmpty()) {
                    QTimer::singleShot(0, this, [this, path] {
                        loadProjectInView(path, true);
                    });
                }
            });
    connect(projectList_, &QListWidget::itemDoubleClicked, this,
            [this](QListWidgetItem *item) {
                if (item == nullptr) return;
                const QString path = item->data(Qt::UserRole).toString();
                if (!path.isEmpty()) {
                    QTimer::singleShot(0, this, [this, path] {
                        loadProjectInView(path, false);
                    });
                }
            });
    connect(projectList_, &QListWidget::customContextMenuRequested, this,
            [this](const QPoint &pos) {
                QListWidgetItem *item = projectList_->itemAt(pos);
                if (item == nullptr) return;
                const QString path = item->data(Qt::UserRole).toString();
                QMenu menu(this);
                QAction *addPhotos = menu.addAction(tr("＋ 添加照片到此图库"));
                QAction *addFolder = menu.addAction(tr("📁 导入文件夹照片"));
                QAction *renameAct = menu.addAction(tr("✎ 重命名图库/文件夹"));
                menu.addSeparator();
                QAction *remove = menu.addAction(tr("🗑 删除图库/文件夹"));
                QAction *chosen = menu.exec(projectList_->viewport()->mapToGlobal(pos));
                if (chosen == addPhotos)
                    importPhotosToProject(path);
                else if (chosen == addFolder)
                    importFolderToProject(path);
                else if (chosen == renameAct)
                    renameProject(path);
                else if (chosen == remove)
                    deleteProject(path);
            });
    connect(projectSearch_, &QLineEdit::textChanged, this,
            [this](const QString &needle) {
                int visible = 0;
                for (int row = 0; row < projectList_->count(); ++row) {
                    QListWidgetItem *item = projectList_->item(row);
                    const bool match =
                        needle.trimmed().isEmpty() ||
                        item->data(Qt::UserRole + 1)
                            .toString()
                            .contains(needle.trimmed(), Qt::CaseInsensitive);
                    item->setHidden(!match);
                    if (match) ++visible;
                }
                sidebarCount_->setText(tr("%1 个图库").arg(visible));
            });

    auto *footer = new QWidget(bar);
    footer->setObjectName(QStringLiteral("sidebarFooter"));
    auto *footerLayout = new QHBoxLayout(footer);
    footerLayout->setContentsMargins(14, 6, 14, 6);
    sidebarCount_ = new QLabel(tr("0 个图库"), footer);
    sidebarCount_->setObjectName(QStringLiteral("sidebarCount"));
    footerLayout->addWidget(sidebarCount_);
    footerLayout->addStretch();
    auto *settings = new QPushButton(tr("全部图库"), footer);
    settings->setObjectName(QStringLiteral("quietButton"));
    settings->setToolTip(tr("打开图库总览（管理全部图库/项目/文件夹）"));
    footerLayout->addWidget(settings);
    layout->addWidget(footer);
    connect(settings, &QPushButton::clicked, this, [this] {
        // 全部图库/管理: show the project grid in the library view.
        gallery_->setProject(nullptr);
        pages_->setCurrentWidget(gallery_);
        backButton_->setVisible(false);
        updateTopBar();
    });
    return bar;
}

void MainWindow::refreshSidebar() {
    if (projectList_ == nullptr) return;
    projectList_->clear();
    const QList<ProjectSummary> projects = ProjectStore::listProjects();
    for (const ProjectSummary &project : projects) {
        auto *item = new QListWidgetItem(projectList_);
        item->setData(Qt::UserRole, project.path);
        item->setData(Qt::UserRole + 1, project.name);
        item->setToolTip(project.path);
        item->setSizeHint(QSize(0, 50));

        auto *row = new QFrame(projectList_);
        row->setObjectName(QStringLiteral("projectRow"));
        row->setProperty("active", project.path == project_.path());
        row->setCursor(Qt::PointingHandCursor);
        auto *rowLayout = new QHBoxLayout(row);
        rowLayout->setContentsMargins(8, 5, 8, 5);
        rowLayout->setSpacing(10);
        auto *thumb = new QLabel(row);
        thumb->setObjectName(QStringLiteral("projectThumb"));
        thumb->setFixedSize(38, 38);
        thumb->setScaledContents(true);
        rowLayout->addWidget(thumb);
        auto *name = new QLabel(project.name, row);
        name->setObjectName(QStringLiteral("projectName"));
        name->setSizePolicy(QSizePolicy::Expanding, QSizePolicy::Preferred);
        rowLayout->addWidget(name, 1);
        auto *count = new QLabel(QString::number(project.photoCount), row);
        count->setObjectName(QStringLiteral("projectCount"));
        rowLayout->addWidget(count);
        projectList_->setItemWidget(item, row);

        if (!project.coverPath.isEmpty()) {
            auto *watcher = new QFutureWatcher<QImage>(this);
            const QPointer<QLabel> target(thumb);
            connect(watcher, &QFutureWatcher<QImage>::finished, this,
                    [watcher, target] {
                        const QImage image = watcher->result();
                        watcher->deleteLater();
                        if (target && !image.isNull())
                            target->setPixmap(QPixmap::fromImage(image));
                    });
            watcher->setFuture(QtConcurrent::run(
                [path = project.coverPath] {
                    const QByteArray native =
                        QFileInfo(path).absoluteFilePath().toUtf8();
                    PmBytes *bytes = pm_thumbnail_jpeg(native.constData(), 96);
                    if (bytes == nullptr) return QImage();
                    QByteArray encoded(
                        reinterpret_cast<const char *>(bytes->data),
                        static_cast<qsizetype>(bytes->len));
                    pm_bytes_free(bytes);
                    return QImage::fromData(encoded, "JPG");
                }));
        }
    }
    sidebarCount_->setText(tr("%1 个图库").arg(projects.size()));
    if (projectSearch_ != nullptr && !projectSearch_->text().isEmpty())
        projectSearch_->clear();
}

QWidget *MainWindow::buildTopBar() {
    auto *bar = new QWidget(this);
    bar->setObjectName(QStringLiteral("topBar"));
    bar->setFixedHeight(40);
    auto *layout = new QHBoxLayout(bar);
    layout->setContentsMargins(18, 0, 18, 0);
    layout->setSpacing(8);

    backAction_ = new QAction(tr("返回"), this);
    backAction_->setShortcut(QKeySequence(Qt::ALT | Qt::Key_Left));
    connect(backAction_, &QAction::triggered, this, &MainWindow::showLibraryView);
    importAction_ = new QAction(tr("导入照片"), this);
    importAction_->setShortcut(QKeySequence::Open);
    connect(importAction_, &QAction::triggered, this, &MainWindow::openPhoto);
    exportAction_ = new QAction(tr("导出"), this);
    exportAction_->setShortcut(QKeySequence(QStringLiteral("Ctrl+Shift+E")));
    connect(exportAction_, &QAction::triggered, this, &MainWindow::exportPhoto);
    reanalyzeAction_ = new QAction(tr("重新识别"), this);
    connect(reanalyzeAction_, &QAction::triggered, this, [this] {
        if (!currentPhotoPath_.isEmpty()) startAnalysis(currentPhotoPath_, true);
    });
    undoAction_ = new QAction(tr("撤销"), this);
    undoAction_->setShortcut(QKeySequence::Undo);
    connect(undoAction_, &QAction::triggered, this, [this] { applyHistory(QStringLiteral("undo")); });
    redoAction_ = new QAction(tr("重做"), this);
    auto redoShortcuts = QKeySequence::keyBindings(QKeySequence::Redo);
    const QKeySequence shiftRedo(QStringLiteral("Ctrl+Shift+Z"));
    if (!redoShortcuts.contains(shiftRedo)) redoShortcuts.append(shiftRedo);
    redoAction_->setShortcuts(redoShortcuts);
    connect(redoAction_, &QAction::triggered, this, [this] { applyHistory(QStringLiteral("redo")); });
    batchExportAction_ = new QAction(tr("批量导出工程"), this);
    batchExportAction_->setShortcut(QKeySequence(QStringLiteral("Ctrl+Alt+E")));
    connect(batchExportAction_, &QAction::triggered, this, &MainWindow::openBatchExport);
    addActions({backAction_, importAction_, exportAction_, reanalyzeAction_, undoAction_, redoAction_, batchExportAction_});

    backButton_ = new QPushButton(tr("返回"), bar);
    backButton_->setObjectName(QStringLiteral("actionButton"));
    backButton_->setIcon(QIcon(QStringLiteral(":/resources/theme/icons/home_sm_filled.svg")));
    backButton_->setText(QString());
    backButton_->setVisible(false);
    backButton_->setToolTip(tr("返回图库 (Alt+←)"));
    connect(backButton_, &QPushButton::clicked, backAction_, &QAction::trigger);
    layout->addWidget(backButton_);

    topTitle_ = new QLabel(tr("图库管理"), bar);
    topTitle_->setObjectName(QStringLiteral("topBarTitle"));
    layout->addWidget(topTitle_);
    topMeta_ = new QLabel(bar);
    topMeta_->setObjectName(QStringLiteral("topBarMeta"));
    layout->addWidget(topMeta_);
    layout->addStretch();
    auto *modes = new QWidget(bar);
    modes->setObjectName(QStringLiteral("topModes"));
    auto *modeLayout = new QHBoxLayout(modes);
    modeLayout->setContentsMargins(3, 3, 3, 3);
    modeLayout->setSpacing(2);
    auto *modeGroup = new QButtonGroup(modes);
    libraryMode_ = new QPushButton(tr("图库"), modes);
    refineMode_ = new QPushButton(tr("精修"), modes);
    for (auto *mode : {libraryMode_, refineMode_}) {
        mode->setCheckable(true);
        mode->setObjectName(QStringLiteral("topMode"));
        mode->setFixedSize(98, 26);
        modeGroup->addButton(mode);
        modeLayout->addWidget(mode);
    }
    libraryMode_->setChecked(true);
    connect(libraryMode_, &QPushButton::clicked, this, &MainWindow::showLibraryView);
    connect(refineMode_, &QPushButton::clicked, this, [this] {
        if (!canvas_->sourceSize().isEmpty()) {
            showEditor();
        } else if (project_.isLoaded() && project_.photoCount() > 0) {
            const int idx = qBound(0, project_.currentIndex(), project_.photoCount() - 1);
            selectPhoto(idx);
        } else {
            openPhoto();
        }
    });
    layout->addWidget(modes);
    layout->addStretch();

    auto *importButton = new QPushButton(tr("导入照片"), bar);
    importButton->setObjectName(QStringLiteral("actionButton"));
    importButton->setToolTip(tr("导入照片 (Ctrl+O)"));
    connect(importButton, &QPushButton::clicked, importAction_, &QAction::trigger);
    layout->addWidget(importButton);
    auto *exportButton = new QPushButton(tr("导出"), bar);
    exportButton->setObjectName(QStringLiteral("exportButton"));
    exportButton->setToolTip(tr("导出 JPEG (Ctrl+Shift+E)"));
    connect(exportButton, &QPushButton::clicked, exportAction_, &QAction::trigger);
    layout->addWidget(exportButton);
    auto *more = new QToolButton(bar);
    more->setObjectName(QStringLiteral("moreButton"));
    more->setText(QStringLiteral("⋯"));
    more->setToolTip(tr("更多操作"));
    more->setPopupMode(QToolButton::InstantPopup);
    auto *menu = new QMenu(more);
    menu->addAction(undoAction_);
    menu->addAction(redoAction_);
    menu->addSeparator();
    menu->addAction(batchExportAction_);
    menu->addAction(reanalyzeAction_);
    more->setMenu(menu);
    layout->addWidget(more);
    return bar;
}

QWidget *MainWindow::buildEditorPage() {
    auto *page = new QWidget(pages_);
    auto *layout = new QHBoxLayout(page);
    layout->setContentsMargins(0, 0, 0, 0);
    layout->setSpacing(0);

    // Stage: canvas over the 126px filmstrip.
    auto *stage = new QWidget(page);
    stage->setObjectName(QStringLiteral("stage"));
    auto *stageLayout = new QVBoxLayout(stage);
    stageLayout->setContentsMargins(0, 0, 0, 0);
    stageLayout->setSpacing(0);
    canvas_ = new CanvasPanel(stage);
    auto *tools = new QWidget(stage);
    tools->setObjectName(QStringLiteral("refineNavigationBar"));
    tools->setFixedHeight(42);
    auto *toolLayout = new QHBoxLayout(tools);
    toolLayout->setContentsMargins(10, 4, 10, 4);
    toolLayout->setSpacing(8);
    auto addTool = [&](const QString &text, const QString &icon, const QString &name) {
        auto *button = new QToolButton(tools);
        button->setText(text);
        button->setObjectName(name);
        button->setIcon(QIcon(icon));
        button->setToolButtonStyle(Qt::ToolButtonTextBesideIcon);
        button->setToolTip(text);
        toolLayout->addWidget(button);
        return button;
    };
    auto *fit = addTool(tr("适合"), QStringLiteral(":/resources/theme/icons/zoom_fit_md_outline.svg"), QStringLiteral("fitView"));
    connect(fit, &QToolButton::clicked, this, [this] { canvas_->setZoom(1.0); });
    auto *oneToOne = addTool(tr("1:1"), QStringLiteral(":/resources/theme/icons/zoom_in_sm_outline.svg"), QStringLiteral("oneToOneView"));
    connect(oneToOne, &QToolButton::clicked, this, [this] { canvas_->setZoom(2.0); });
    auto *larger = addTool(tr("放大"), QStringLiteral(":/resources/theme/icons/zoom_in_sm_outline.svg"), QStringLiteral("zoomIn"));
    connect(larger, &QToolButton::clicked, this, [this] { canvas_->setZoom(canvas_->zoom() * 1.25); });
    auto *smaller = addTool(tr("缩小"), QStringLiteral(":/resources/theme/icons/zoom_out_sm_outline.svg"), QStringLiteral("zoomOut"));
    connect(smaller, &QToolButton::clicked, this, [this] { canvas_->setZoom(canvas_->zoom() / 1.25); });
    toolLayout->addStretch();
    auto *identify = addTool(tr("重新识别"), QStringLiteral(":/resources/icons/refine/refresh_sm_outline.svg"), QStringLiteral("reanalyzePhoto"));
    connect(identify, &QToolButton::clicked, reanalyzeAction_, &QAction::trigger);
    filmstrip_ = new FilmstripPanel(stage);
    stageLayout->addWidget(canvas_, 1);
    stageLayout->addWidget(tools);
    stageLayout->addWidget(filmstrip_);
    layout->addWidget(stage, 1);

    // Inspector: 188px histogram block + 42px tab strip + scroll panels.
    inspector_ = new QWidget(page);
    inspector_->setObjectName(QStringLiteral("inspector"));
    inspector_->setFixedWidth(326);
    auto *inspectorLayout = new QVBoxLayout(inspector_);
    inspectorLayout->setContentsMargins(0, 0, 0, 0);
    inspectorLayout->setSpacing(0);

    auto *histogramBox = new QWidget(inspector_);
    histogramBox_ = histogramBox;
    histogramBox->setObjectName(QStringLiteral("histogramBox"));
    histogramBox->setFixedHeight(146);
    auto *histogramLayout = new QVBoxLayout(histogramBox);
    histogramLayout->setContentsMargins(14, 10, 14, 8);
    histogramLayout->setSpacing(6);
    auto *captionRow = new QHBoxLayout;
    auto *captionTitle = new QLabel(tr("直方图"), histogramBox);
    captionTitle->setObjectName(QStringLiteral("histogramCaption"));
    cameraMeta_ = new QLabel(tr("RGB"), histogramBox);
    cameraMeta_->setObjectName(QStringLiteral("cameraMeta"));
    captionRow->addWidget(captionTitle);
    captionRow->addStretch();
    captionRow->addWidget(cameraMeta_);
    histogramLayout->addLayout(captionRow);
    histogram_ = new HistogramWidget(histogramBox);
    histogramLayout->addWidget(histogram_, 1);
    inspectorLayout->addWidget(histogramBox);

    auto *tabStrip = new QWidget(page);
    tabStrip->setObjectName(QStringLiteral("navigationRail"));
    tabStrip->setFixedWidth(58);
    auto *tabLayout = new QVBoxLayout(tabStrip);
    tabLayout->setContentsMargins(4, 8, 4, 8);
    tabLayout->setSpacing(6);
    const QStringList tabNames = {tr("调色"), tr("局部"), tr("人像"), tr("裁剪"), tr("历史"), tr("预设")};
    const QStringList tabIcons = {
        QStringLiteral(":/resources/icons/refine/navi/palette.svg"),
        QStringLiteral(":/resources/icons/refine/navi/local_toning.svg"),
        QStringLiteral(":/resources/icons/refine/icon_portrait_retouching.svg"),
        QStringLiteral(":/resources/icons/refine/icon_crop.svg"),
        QStringLiteral(":/resources/icons/refine/history_md_filled.svg"),
        QStringLiteral(":/resources/theme/icons/presets_md_filled.svg")};
    for (int index = 0; index < 6; ++index) {
        auto *tab = new QToolButton(tabStrip);
        tab->setObjectName(QStringLiteral("navigationButton"));
        tab->setText(tabNames[index]);
        tab->setIcon(Theme::monochromeIcon(tabIcons[index]));
        tab->setIconSize(QSize(22, 22));
        tab->setToolButtonStyle(Qt::ToolButtonTextUnderIcon);
        tab->setToolTip(tabNames[index]);
        tab->setMinimumHeight(58);
        tab->setCheckable(true);
        tab->setAutoExclusive(true);
        tab->setSizePolicy(QSizePolicy::Expanding, QSizePolicy::Preferred);
        tabLayout->addWidget(tab);
        tabButtons_[index] = tab;
        connect(tab, &QToolButton::clicked, this, [this, index] { setRightTabFromCli(index); });
    }
    tabButtons_[0]->setChecked(true);
    tabLayout->addStretch();

    rightStack_ = new QStackedWidget(inspector_);
    adjustments_ = new AdjustmentPanel(rightStack_);
    localTone_ = new LocalTonePanel(rightStack_);
    portrait_ = new PortraitPanel(rightStack_);
    rightStack_->addWidget(adjustments_);
    rightStack_->addWidget(localTone_);
    rightStack_->addWidget(portrait_);
    crop_ = new CropPanel(rightStack_);
    cropOverlay_ = new CropOverlay(crop_, this);
    presets_ = new PresetPanel(rightStack_);
    rightStack_->addWidget(crop_);
    rightStack_->addWidget(buildHistoryPanel());
    rightStack_->addWidget(presets_);
    inspectorLayout->addWidget(rightStack_, 1);
    layout->addWidget(inspector_);
    layout->addWidget(tabStrip);
    return page;
}

void MainWindow::buildCentral() {
    auto *shell = new QWidget(this);
    auto *shellLayout = new QHBoxLayout(shell);
    shellLayout->setContentsMargins(0, 0, 0, 0);
    shellLayout->setSpacing(0);
    sidebar_ = buildSidebar();
    shellLayout->addWidget(sidebar_);

    auto *workspace = new QWidget(shell);
    auto *workspaceLayout = new QVBoxLayout(workspace);
    workspaceLayout->setContentsMargins(0, 0, 0, 0);
    workspaceLayout->setSpacing(0);
    workspaceLayout->addWidget(buildTopBar());
    pages_ = new QStackedWidget(workspace);
    workspaceLayout->addWidget(pages_, 1);
    shellLayout->addWidget(workspace, 1);
    setCentralWidget(shell);

    gallery_ = new GalleryPanel(pages_);
    pages_->addWidget(gallery_);
    editorPage_ = buildEditorPage();
    pages_->addWidget(editorPage_);
    pages_->setCurrentWidget(gallery_);
    refreshSidebar();
    updateTopBar();

    connect(gallery_, &GalleryPanel::newProjectRequested, this, &MainWindow::createProject);
    connect(gallery_, &GalleryPanel::projectActivated, this, [this](const QString &path) {
        QTimer::singleShot(0, this, [this, path] {
            loadProjectInView(path, true);
        });
    });
    connect(gallery_, &GalleryPanel::renameProjectRequested, this, &MainWindow::renameProject);
    connect(gallery_, &GalleryPanel::deleteProjectRequested, this,
            &MainWindow::deleteProject);
    connect(gallery_, &GalleryPanel::importPhotosRequested, this,
            &MainWindow::importPhotosToProject);
    connect(gallery_, &GalleryPanel::importFolderRequested, this,
            &MainWindow::importFolderToProject);
    connect(gallery_, &GalleryPanel::importFolderAsProjectRequested, this,
            &MainWindow::importFolderAsProject);
    connect(gallery_, &GalleryPanel::showAllProjectsRequested, this, [this] {
        QTimer::singleShot(0, this, [this] {
            gallery_->setProject(nullptr);
            pages_->setCurrentWidget(gallery_);
            backButton_->setVisible(false);
            updateTopBar();
        });
    });
    connect(gallery_, &GalleryPanel::removePhotoRequested, this,
            &MainWindow::removePhotoFromProject);
    connect(gallery_, &GalleryPanel::droppedPaths, this,
            &MainWindow::handleDroppedPaths);
    connect(gallery_, &GalleryPanel::photoActivated, this, [this](int index) {
        QTimer::singleShot(0, this, [this, index] {
            showEditor();
            selectPhoto(index);
        });
    });
    connect(filmstrip_, &FilmstripPanel::photoActivated, this, &MainWindow::selectPhoto);
    connect(adjustments_, &AdjustmentPanel::sliderChanged, this,
            [this](int field, int value, const QString &name) {
                canvas_->setAdjustment(field, value);
                persistAdjustment(field, value);
                if (field == 6) updateCameraMeta();
                statusLabel_->setText(tr("%1 = %2").arg(name).arg(value));
            });
    connect(adjustments_, &AdjustmentPanel::hslChanged, this,
            [this](int sector, int component, int value) {
                canvas_->setHslAdjustment(sector, component, value);
                persistHsl(sector, component, value);
                statusLabel_->setText(tr("HSL %1/%2 = %3")
                                          .arg(sector)
                                          .arg(component)
                                          .arg(value));
            });
    connect(adjustments_, &AdjustmentPanel::hslTargetToggled, this,
            [this](bool active) {
                canvas_->setHslTargetActive(active);
                if (active) {
                    // The targeted-HSL drag wins over custom mask editing.
                    localTone_->setActiveTool(-1);
                    canvas_->setMaskEditHooks({});
                    canvas_->setEditPaintHook(nullptr);
                }
                if (!active) hslTargetSector_ = -1;
            });
    connect(canvas_, &CanvasPanel::hslTargetPressed, this, [this](int sector) {
        hslTargetSector_ = sector;
        hslTargetComponent_ = adjustments_->hslComponent();
        hslTargetStart_ = adjustments_->hslValue(sector, hslTargetComponent_);
    });
    connect(canvas_, &CanvasPanel::hslTargetDragged, this, [this](int deltaY) {
        if (hslTargetSector_ < 0) return;
        // 200 px of vertical drag covers the full -100..100 range.
        const int value = qBound(-100, hslTargetStart_ + deltaY / 2, 100);
        canvas_->setHslAdjustment(hslTargetSector_, hslTargetComponent_, value);
        persistHsl(hslTargetSector_, hslTargetComponent_, value);
        adjustments_->setHslValue(hslTargetSector_, hslTargetComponent_, value);
        statusLabel_->setText(tr("HSL %1/%2 = %3")
                                  .arg(hslTargetSector_)
                                  .arg(hslTargetComponent_)
                                  .arg(value));
    });
    connect(canvas_, &CanvasPanel::photoOpened, this,
            &MainWindow::completePhotoOpen);
    connect(canvas_, &CanvasPanel::frameReady, this,
            [this](const QImage &image) {
                canvasFrame_ = image;
                if (crop_ && crop_->isActive()) cropPreviewReady_ = true;
                buildFaceThumbs();
            });
    connect(canvas_, &CanvasPanel::rendererRestarted, this, [this] {
        uploadLocalCurves(localMasksObject());
        for (int channel = 0; channel < 4; ++channel)
            canvas_->setCurvePoints(channel, adjustments_->curvePoints(channel));
        statusLabel_->setText(tr("渲染器已恢复"));
    });
    connect(localTone_, &LocalTonePanel::localChanged, this,
            [this](int field, int value) {
                if (field <= 1) {
                    persistCurrentLocalSlot();
                    if (field == 0) {
                        currentLtMask_ = qBound(0, value, 14);
                        if (currentLtMask_ == 2 || currentLtMask_ >= 7)
                            currentLtSemantic_ = 0;
                    } else {
                        currentLtSemantic_ =
                            qBound(0, value, PM_LOCAL_ADJUSTMENT_SEMANTICS - 1);
                        if (!isAvailableLocalSemantic(currentLtSemantic_))
                            currentLtSemantic_ = 0;
                    }
                    loadLocalSelection(currentLtMask_, currentLtSemantic_);
                    updateMaskOverlay();
                    statusLabel_->setText(tr("局部蒙版 %1:%2")
                                              .arg(currentLtMask_)
                                              .arg(currentLtSemantic_));
                    return;
                }
                canvas_->setLocalAdjustment(field, value);
                persistLocal(field, value);
                statusLabel_->setText(tr("局部 %1 = %2").arg(field).arg(value));
            });
    connect(localTone_, &LocalTonePanel::customScopeActivated, this, [this] {
        // Enter the custom scope: select the first existing mask, if any.
        const QJsonObject localMasks = localMasksObject();
        for (int slot = 0; slot < CustomMasks::kMaxSlots; ++slot) {
            if (localMasks.contains(CustomMasks::slotKey(slot))) {
                selectCustomSlot(slot);
                return;
            }
        }
        persistCurrentLocalSlot();
        currentLtMask_ = 0;
        currentLtSemantic_ = 0;
        setActivePhotoParam(QStringLiteral("ltMask"), 0);
        setActivePhotoParam(QStringLiteral("ltSemantic"), 0);
        canvas_->setLocalAdjustment(0, 0);
        canvas_->setLocalAdjustment(1, 0);
        scheduleProjectSave();
        canvas_->setMaskEditHooks({});
        canvas_->setEditPaintHook(nullptr);
        updateMaskOverlay();
        statusLabel_->setText(tr("自定义蒙版：用 径向/线性/画笔 在画面上拖绘"));
    });
    connect(localTone_, &LocalTonePanel::customSelected, this,
            &MainWindow::selectCustomSlot);
    connect(localTone_, &LocalTonePanel::customDeleted, this,
            &MainWindow::deleteCustomMask);
    connect(localTone_, &LocalTonePanel::customToolArmed, this,
            &MainWindow::armCustomTool);
    connect(localTone_, &LocalTonePanel::customRenamed, this,
            [this](int slot, const QString &name) {
                QJsonObject localMasks = localMasksObject();
                QJsonObject mask =
                    localMasks.value(CustomMasks::slotKey(slot)).toObject();
                mask.insert(QStringLiteral("name"), name);
                localMasks.insert(CustomMasks::slotKey(slot), mask);
                storeLocalMasksObject(localMasks);
                refreshCustomList();
            });
    connect(localTone_, &LocalTonePanel::customVisibilityChanged, this,
            [this](int slot, bool visible) {
                QJsonObject localMasks = localMasksObject();
                QJsonObject mask =
                    localMasks.value(CustomMasks::slotKey(slot)).toObject();
                mask.insert(QStringLiteral("visible"), visible);
                localMasks.insert(CustomMasks::slotKey(slot), mask);
                storeLocalMasksObject(localMasks);
                rebuildCustomBank();
            });
    connect(localTone_, &LocalTonePanel::toolParamsChanged, this,
            &MainWindow::applyToolParamsToSelection);
    connect(localTone_, &LocalTonePanel::localCurveChanged, this,
            [this](int channel, const QVector<QPointF> &points) {
                const int record = currentLocalRecord();
                if (record < 0) return;
                canvas_->setLocalCurvePoints(record, channel, points);
                const QVector<QPointF> identity{{0.0, 0.0}, {1.0, 1.0}};
                bool active = false;
                for (int ch = 0; ch < 4; ++ch)
                    if (localTone_->curvePoints(ch) != identity) active = true;
                canvas_->setLocalCurveActive(record, active);
                if (points != identity) {
                    uploadedLocalCurves_.insert(record * 4 + channel);
                } else {
                    uploadedLocalCurves_.remove(record * 4 + channel);
                }
                persistCurrentLocalSlot();
                scheduleProjectSave();
            });
    connect(localTone_, &LocalTonePanel::localHslChanged, this,
            [this](int sector, int component, int value) {
                const int record = currentLocalRecord();
                if (record < 0) return;
                canvas_->setLocalHslAdjustment(record, sector, component, value);
                persistCurrentLocalSlot();
                scheduleProjectSave();
                statusLabel_->setText(tr("局部 HSL %1/%2 = %3")
                                          .arg(sector)
                                          .arg(component)
                                          .arg(value));
            });
    connect(localTone_, &LocalTonePanel::maskHovered, this,
            [this](int mask, int semantic) { updateMaskOverlay(mask, semantic); });
    connect(localTone_, &LocalTonePanel::maskUnhovered, this,
            [this] { updateMaskOverlay(); });
    connect(portrait_, &PortraitPanel::portraitChanged, this,
            [this](int field, int value) {
                canvas_->setPortraitAdjustment(field, value);
                persistPortrait(field, value);
                if (field >= 15 && field < 25) {
                    reshape_.*(kReshapeMembers[size_t(field - 15)]) = float(value);
                    uploadReshapeGeometry();
                } else if (field == 31) {
                    reshape_.body_slim = float(value);
                    uploadReshapeGeometry();
                }
                statusLabel_->setText(tr("%1 = %2")
                    .arg(QString::fromUtf8(kPortraitControls[size_t(field)].label)).arg(value));
            });
    connect(portrait_, &PortraitPanel::targetChanged, this, [this](int faceIndex) {
        activeFace_ = faceIndex;
        uploadPortraitMask();
        uploadReshapeGeometry();
    });
    connect(canvas_, &CanvasPanel::rendered, this, [this](double gpuMs) {
        updateCameraMeta();
        if (statusMetaLabel_ != nullptr) {
            const QString base = statusMetaLabel_->text();
            const QString renderText = tr("渲染 %1 ms").arg(gpuMs, 0, 'f', 1);
            statusMetaLabel_->setText(base.isEmpty()
                                          ? renderText
                                          : QStringLiteral("%1 · %2").arg(base, renderText));
        }
    });
    connect(canvas_, &CanvasPanel::histogramReady, this,
            [this](const QImage &image) { histogram_->setImage(image); });
    connect(canvas_, &CanvasPanel::curveHistogramReady, this,
            [this](const QImage &image) {
                adjustments_->setCurveHistogram(image);
            });
    connect(canvas_, &CanvasPanel::sourceWhiteBalance, this,
            [this](float kelvin, float tint) {
                adjustments_->setAsShotWhiteBalance(kelvin, tint);
                updateCameraMeta();
            });
    connect(adjustments_, &AdjustmentPanel::curveChanged, this,
            [this](int channel, const QVector<QPointF> &points) {
                canvas_->setCurvePoints(channel, points);
                if (hasActivePhoto()) {
                    setActivePhotoCurve(channel, curvePointsToJson(points));
                    scheduleProjectSave();
                }
                statusLabel_->setText(tr("曲线 %1").arg(channel));
            });
    connect(crop_, &CropPanel::applied, this, [this](const QJsonObject &crop) { finishCrop(true, crop); });
    connect(crop_, &CropPanel::cancelled, this, [this] { finishCrop(false); });
    connect(cropOverlay_, &CropOverlay::repaintRequested, canvas_, &CanvasPanel::updateOverlay);
    connect(presets_, &PresetPanel::photoApplied, this, [this](const QJsonObject &photo) {
        QString error;
        if (!project_.replacePhoto(currentPhotoIndex_, photo, &error)) { statusLabel_->setText(error); return; }
        restoreCurrentPhoto();
        scheduleProjectSave();
    });
    connect(canvas_, &CanvasPanel::statusMessage, this,
            [this](const QString &message) { statusLabel_->setText(message); });
}

void MainWindow::resizeEvent(QResizeEvent *event) {
    QMainWindow::resizeEvent(event);
    // Prototype media query: below 1180px the sidebar and inspector narrow.
    const bool compact = width() < 1180;
    if (sidebar_ != nullptr) sidebar_->setFixedWidth(compact ? 210 : 244);
    if (inspector_ != nullptr) inspector_->setFixedWidth(compact ? 300 : 326);
}

void MainWindow::buildStatusBar() {
    statusBar()->setSizeGripEnabled(false);
    statusBar()->setContentsMargins(12, 0, 12, 0);
    statusLabel_ = new QLabel(tr("PixelMaster · 就绪"), this);
    statusLabel_->setObjectName(QStringLiteral("statusBarText"));
    statusMetaLabel_ = new QLabel(this);
    statusMetaLabel_->setObjectName(QStringLiteral("statusBarMeta"));
    statusBar()->addWidget(statusLabel_, 1);
    statusBar()->addPermanentWidget(statusMetaLabel_);
}
