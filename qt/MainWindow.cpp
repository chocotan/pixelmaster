#include "MainWindow.h"

#include "panels/AdjustmentPanel.h"
#include "panels/CanvasPanel.h"
#include "panels/FilmstripPanel.h"
#include "panels/GalleryPanel.h"
#include "panels/LocalTonePanel.h"
#include "panels/PortraitPanel.h"

#include <QAction>
#include <QCoreApplication>
#include <QDir>
#include <QFileDialog>
#include <QFileInfo>
#include <QFutureWatcher>
#include <QHBoxLayout>
#include <QInputDialog>
#include <QJsonArray>
#include <QKeySequence>
#include <QLabel>
#include <QMessageBox>
#include <QPainter>
#include <QPainterPath>
#include <QPointF>
#include <QSet>
#include <QStatusBar>
#include <QStackedWidget>
#include <QTabWidget>
#include <QTimer>
#include <QToolBar>
#include <QVBoxLayout>
#include <QThreadPool>

namespace {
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
} // namespace
#include <QtConcurrent>

#include <algorithm>

namespace {
const QStringList kAdjustmentKeys = {
    QStringLiteral("exposure"),   QStringLiteral("contrast"),
    QStringLiteral("highlights"), QStringLiteral("shadows"),
    QStringLiteral("whites"),     QStringLiteral("blacks"),
    QStringLiteral("kelvin"),     QStringLiteral("tint"),
    QStringLiteral("brightness"), QStringLiteral("saturation"),
    QStringLiteral("vibrance"),   QStringLiteral("texture"),
    QStringLiteral("clarity"),    QStringLiteral("dehaze")};
const QStringList kLocalKeys = {
    QStringLiteral("ltMask"),       QStringLiteral("ltSemantic"),
    QStringLiteral("ltExposure"),   QStringLiteral("ltContrast"),
    QStringLiteral("ltBrightness"), QStringLiteral("ltHighlights"),
    QStringLiteral("ltShadows"),    QStringLiteral("ltWhites"),
    QStringLiteral("ltBlacks"),     QStringLiteral("ltTexture"),
    QStringLiteral("ltClarity"),    QStringLiteral("ltDehaze"),
    QStringLiteral("ltVibrance"),   QStringLiteral("ltSaturation")};
const QStringList kPortraitKeys = {
    QStringLiteral("skinSmooth"), QStringLiteral("blemish"),
    QStringLiteral("keepTexture"), QStringLiteral("deoil"),
    QStringLiteral("skinTexture"), QStringLiteral("skinGlow"),
    QStringLiteral("skinWhiten"), QStringLiteral("skinRuddy"),
    QStringLiteral("faceBright"), QStringLiteral("faceSkinUniform")};
const QStringList kReshapeKeys = {
    QStringLiteral("faceSlim"), QStringLiteral("faceSmall"),
    QStringLiteral("vFace"), QStringLiteral("chinLen"),
    QStringLiteral("chinSharp"), QStringLiteral("eyeSize"),
    QStringLiteral("eyeDist"), QStringLiteral("noseSize"),
    QStringLiteral("mouthSize"), QStringLiteral("mouthWidth")};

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

PmAdjustments adjustmentsFromJson(const QJsonObject &params) {
    PmAdjustments adjustments = {};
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
    adjustments.sharpen = number(params, "sharpen");
    adjustments.sharpen_radius = params.contains(QStringLiteral("sharpenRadius"))
                                     ? number(params, "sharpenRadius")
                                     : 1.0f;
    adjustments.sharpen_detail = params.contains(QStringLiteral("sharpenDetail"))
                                     ? number(params, "sharpenDetail")
                                     : 25.0f;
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
    adjustments.skin_smooth = number(params, "skinSmooth");
    adjustments.blemish = number(params, "blemish");
    adjustments.keep_texture = params.contains(QStringLiteral("keepTexture"))
                                   ? number(params, "keepTexture")
                                   : 50.0f;
    adjustments.deoil = number(params, "deoil");
    adjustments.skin_texture = number(params, "skinTexture");
    adjustments.skin_glow = number(params, "skinGlow");
    adjustments.skin_whiten = number(params, "skinWhiten");
    adjustments.skin_ruddy = number(params, "skinRuddy");
    adjustments.face_bright = number(params, "faceBright");
    adjustments.face_skin_uniform = number(params, "faceSkinUniform");
    adjustments.face_slim = number(params, "faceSlim");
    adjustments.face_small = number(params, "faceSmall");
    adjustments.v_face = number(params, "vFace");
    adjustments.chin_len = number(params, "chinLen");
    adjustments.chin_sharp = number(params, "chinSharp");
    adjustments.eye_size = number(params, "eyeSize");
    adjustments.eye_dist = number(params, "eyeDist");
    adjustments.nose_size = number(params, "noseSize");
    adjustments.mouth_size = number(params, "mouthSize");
    adjustments.mouth_width = number(params, "mouthWidth");
    return adjustments;
}

double persistentAdjustment(int field, int value) {
    if (field == 0) return value / 100.0 * 5.0;
    if (field == 6) return value == 0 ? 0.0 : 2500.0 + (value + 100.0) * 35.0;
    return value;
}

double persistentLocal(int field, int value) {
    return field == 2 ? value / 100.0 * 5.0 : value;
}

PmReshape reshapeFromAdjustments(const PmAdjustments &adjustments) {
    return {adjustments.face_slim,  adjustments.face_small,
            adjustments.v_face,     adjustments.chin_len,
            adjustments.chin_sharp, adjustments.eye_size,
            adjustments.eye_dist,   adjustments.nose_size,
            adjustments.mouth_size, adjustments.mouth_width};
}

QString modelsDirectory() {
    const QString configured = qEnvironmentVariable("PM_MODELS");
    if (!configured.isEmpty()) return configured;
    const QStringList candidates = {
        QDir::current().filePath(QStringLiteral("models")),
        QDir(QCoreApplication::applicationDirPath()).filePath(QStringLiteral("models")),
        QDir(QCoreApplication::applicationDirPath())
            .filePath(QStringLiteral("../share/PixelMaster/models"))};
    for (const QString &candidate : candidates)
        if (QFileInfo::exists(QDir(candidate).filePath(QStringLiteral("scrfd_2.5g_bnkps.onnx"))))
            return QFileInfo(candidate).absoluteFilePath();
    return candidates.first();
}
} // namespace

MainWindow::MainWindow(QWidget *parent) : QMainWindow(parent) {
    setWindowTitle(tr("PixelMaster"));
    resize(1360, 860);
    buildToolBar();
    buildCentral();
    buildStatusBar();
    projectSaveTimer_ = new QTimer(this);
    projectSaveTimer_->setSingleShot(true);
    projectSaveTimer_->setInterval(500);
    connect(projectSaveTimer_, &QTimer::timeout, this, &MainWindow::saveProjectNow);
    analysisPool_ = new QThreadPool(this);
    analysisPool_->setMaxThreadCount(1);
    const QByteArray models = modelsDirectory().toUtf8();
    analyzer_ = pm_analyzer_create(models.constData());
}

MainWindow::~MainWindow() {
    ++analysisGeneration_;
    if (analysisPool_ != nullptr) analysisPool_->waitForDone();
    if (analyzer_ != nullptr) pm_analyzer_free(analyzer_);
    saveProjectNow();
}

void MainWindow::buildToolBar() {
    toolBar_ = addToolBar(tr("工具"));
    backAction_ = toolBar_->addAction(tr("返回工程"));
    backAction_->setShortcut(QKeySequence(Qt::ALT | Qt::Key_Left));
    connect(backAction_, &QAction::triggered, this, &MainWindow::showProjectManager);
    toolBar_->addSeparator();
    importAction_ = toolBar_->addAction(tr("导入照片"));
    importAction_->setShortcut(QKeySequence::Open);
    connect(importAction_, &QAction::triggered, this, &MainWindow::openPhoto);
    exportAction_ = toolBar_->addAction(tr("导出"));
    exportAction_->setShortcut(QKeySequence("Ctrl+Shift+E"));
    connect(exportAction_, &QAction::triggered, this, [this] {
        const QString path = QFileDialog::getSaveFileName(
            this, tr("导出 JPEG"), QString(), tr("JPEG 图片 (*.jpg *.jpeg)"));
        if (!path.isEmpty()) canvas_->exportJpeg(path);
    });
}

void MainWindow::applyAdjustmentFromCli(int field, int value) {
    canvas_->setAdjustment(field, value);
    persistAdjustment(field, value);
}

void MainWindow::applyHslFromCli(int sector, int component, int value) {
    canvas_->setHslAdjustment(sector, component, value);
    persistHsl(sector, component, value);
}

void MainWindow::applyLocalFromCli(int field, int value) {
    canvas_->setLocalAdjustment(field, value);
    persistLocal(field, value);
    if (field == 0) currentLtMask_ = value;
    if (field == 1) currentLtSemantic_ = value;
    if (field <= 1) {
        localTone_->setSelection(currentLtMask_, currentLtSemantic_);
        updateMaskOverlay();
    }
}

void MainWindow::previewMaskFromCli(int mask, int semantic) {
    updateMaskOverlay(mask, semantic);
}

void MainWindow::applyPortraitFromCli(int field, int value) {
    canvas_->setPortraitAdjustment(field, value);
    persistPortrait(field, value);
}

bool MainWindow::exportFromCli(const QString &path) { return canvas_->exportJpeg(path); }

void MainWindow::setRightTabFromCli(int index) {
    if (rightTabs_ != nullptr) rightTabs_->setCurrentIndex(qBound(0, index, 2));
}

void MainWindow::setZoomFromCli(qreal zoom) { canvas_->setZoom(zoom); }

bool MainWindow::openProjectFromCli(const QString &path) {
    loadProject(path);
    return project_.isLoaded() && project_.path() == QFileInfo(path).absoluteFilePath();
}

bool MainWindow::importPhotosFromCli(const QStringList &paths) {
    if (!project_.isLoaded() || paths.isEmpty()) return false;
    QString error;
    if (!project_.appendPhotos(paths, &error)) {
        if (statusLabel_ != nullptr) statusLabel_->setText(tr("导入失败：%1").arg(error));
        return false;
    }
    filmstrip_->setProject(project_);
    gallery_->refresh();
    gallery_->selectProject(project_.path());
    selectPhoto(project_.currentIndex());
    return true;
}

bool MainWindow::openPhotoFromCli(const QString &path) {
    if (!canvas_->openPhoto(path)) return false;
    currentPhotoPath_ = QFileInfo(path).absoluteFilePath();
    startAnalysis(currentPhotoPath_);
    statusLabel_->setText(tr("已打开 %1").arg(QFileInfo(path).fileName()));
    return true;
}

void MainWindow::openPhoto() {
    const QStringList paths = QFileDialog::getOpenFileNames(
        this, tr("导入照片"), QString(),
        tr("照片 (*.arw *.cr2 *.cr3 *.nef *.nrw *.dng *.orf *.raf *.rw2 *.pef *.srw *.jpg *.jpeg *.png *.tif *.tiff *.webp)"));
    if (paths.isEmpty()) return;
    if (!project_.isLoaded()) {
        openPhotoFromCli(paths.first());
        return;
    }
    if (!importPhotosFromCli(paths))
        QMessageBox::warning(this, tr("导入失败"), tr("无法写入当前工程"));
}

void MainWindow::createProject() {
    bool accepted = false;
    const QString name = QInputDialog::getText(this, tr("新建工程"), tr("工程名称"),
                                               QLineEdit::Normal, QString(), &accepted);
    if (!accepted) return;
    QString error;
    const QString path = ProjectStore::create(name, &error);
    if (path.isEmpty()) {
        QMessageBox::warning(this, tr("新建失败"), error);
        return;
    }
    gallery_->refresh();
    loadProject(path);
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
    gallery_->refresh();
    statusLabel_->setText(tr("已删除工程 %1").arg(name));
}

void MainWindow::showProjectManager() {
    saveProjectNow();
    ++analysisGeneration_;
    currentPhotoIndex_ = -1;
    currentPhotoPath_.clear();
    project_.clear();
    gallery_->refresh();
    pages_->setCurrentWidget(projectPage_);
    backAction_->setVisible(false);
    importAction_->setVisible(false);
    exportAction_->setVisible(false);
    toolBar_->setVisible(false);
    statusBar()->showMessage(tr("工程管理"));
}

void MainWindow::showEditor() {
    pages_->setCurrentWidget(editorPage_);
    backAction_->setVisible(true);
    importAction_->setVisible(true);
    exportAction_->setVisible(true);
    toolBar_->setVisible(true);
}

void MainWindow::loadProject(const QString &path) {
    saveProjectNow();
    QString error;
    if (!project_.load(path, &error)) {
        QMessageBox::warning(this, tr("工程加载失败"), error);
        return;
    }
    gallery_->selectProject(path);
    showEditor();
    filmstrip_->setProject(project_);
    currentPhotoIndex_ = -1;
    if (project_.photoCount() > 0) {
        const int index = qBound(0, project_.currentIndex(), project_.photoCount() - 1);
        selectPhoto(index);
    } else {
        statusLabel_->setText(tr("工程 %1：请导入照片").arg(project_.name()));
    }
}

void MainWindow::selectPhoto(int index) {
    if (!project_.isLoaded() || index < 0 || index >= project_.photoCount()) return;
    saveProjectNow();
    const QString path = project_.photoPath(index);
    if (!QFileInfo::exists(path)) {
        statusLabel_->setText(tr("照片不存在：%1").arg(path));
        return;
    }
    const PmAdjustments adjustments = adjustmentsFromJson(project_.photoParams(index));
    currentPhotoIndex_ = index;
    project_.setCurrentIndex(index);
    currentLtMask_ = qBound(0, qRound(adjustments.lt_mask), 6);
    currentLtSemantic_ = qBound(0, qRound(adjustments.lt_semantic), 4);
    localMaskBank_.clear();
    localMaskWidth_ = localMaskHeight_ = 0;
    canvas_->setMaskOverlay(QImage());
    faceBoxes_.clear();
    for (int slot = 0; slot < 4; ++slot) slotFaces_[slot] = -1;
    faceThumbsDirty_ = false;
    localTone_->setPersons({});
    adjustments_->setRawSource(isRawPath(path));
    adjustments_->setAdjustments(adjustments);
    for (int channel = 0; channel < 4; ++channel) {
        adjustments_->setCurvePoints(
            channel, curvePointsFromJson(project_.photoParams(index), channel));
    }
    localTone_->setAdjustments(adjustments);
    portrait_->setAdjustments(adjustments);
    portrait_->setAnalysisState(0, tr("等待 AI 分析"));
    reshape_ = reshapeFromAdjustments(adjustments);
    activeFace_ = -1;
    canvas_->setAdjustments(adjustments);
    if (!canvas_->openPhoto(path)) return;
    for (int channel = 0; channel < 4; ++channel) {
        const QVector<QPointF> points = adjustments_->curvePoints(channel);
        if (points.size() >= 2 &&
            (points != QVector<QPointF>({{0.0, 0.0}, {1.0, 1.0}}))) {
            canvas_->setCurvePoints(channel, points);
        }
    }
    currentPhotoPath_ = path;
    startAnalysis(path);
    filmstrip_->setCurrentIndex(index);
    scheduleProjectSave();
    statusLabel_->setText(tr("%1 · %2").arg(project_.name(), project_.photoName(index)));
}

void MainWindow::persistAdjustment(int field, int value) {
    if (!project_.isLoaded() || currentPhotoIndex_ < 0 || field < 0 ||
        field >= kAdjustmentKeys.size())
        return;
    project_.setParam(currentPhotoIndex_, kAdjustmentKeys[field],
                      persistentAdjustment(field, value));
    scheduleProjectSave();
}

void MainWindow::persistHsl(int sector, int component, int value) {
    if (!project_.isLoaded() || currentPhotoIndex_ < 0) return;
    project_.setHsl(currentPhotoIndex_, sector, component, value);
    scheduleProjectSave();
}

void MainWindow::persistLocal(int field, int value) {
    if (!project_.isLoaded() || currentPhotoIndex_ < 0 || field < 0 ||
        field >= kLocalKeys.size())
        return;
    project_.setParam(currentPhotoIndex_, kLocalKeys[field], persistentLocal(field, value));
    scheduleProjectSave();
}

void MainWindow::persistPortrait(int field, int value) {
    if (!project_.isLoaded() || currentPhotoIndex_ < 0 || field < 0 ||
        field >= kPortraitKeys.size())
        return;
    project_.setParam(currentPhotoIndex_, kPortraitKeys[field], value);
    scheduleProjectSave();
}

void MainWindow::persistReshape(int field, int value) {
    if (field < 0 || field >= kReshapeKeys.size()) return;
    float *fields[10] = {&reshape_.face_slim,  &reshape_.face_small,
                         &reshape_.v_face,     &reshape_.chin_len,
                         &reshape_.chin_sharp, &reshape_.eye_size,
                         &reshape_.eye_dist,   &reshape_.nose_size,
                         &reshape_.mouth_size, &reshape_.mouth_width};
    *fields[field] = static_cast<float>(value);
    if (project_.isLoaded() && currentPhotoIndex_ >= 0) {
        project_.setParam(currentPhotoIndex_, kReshapeKeys[field], value);
        scheduleProjectSave();
    }
}

void MainWindow::startAnalysis(const QString &path) {
    const int generation = ++analysisGeneration_;
    activeFace_ = -1;
    portrait_->setAnalysisState(0, tr("AI 分析中…"));
    localTone_->setPersons({});
    if (analyzer_ == nullptr || analysisPool_ == nullptr) {
        portrait_->setAnalysisState(0, tr("AI 分析器不可用"));
        return;
    }
    const QByteArray native = QFileInfo(path).absoluteFilePath().toUtf8();
    auto *watcher = new QFutureWatcher<PmAnalysisResult *>(this);
    connect(watcher, &QFutureWatcher<PmAnalysisResult *>::finished, this,
            [this, watcher, generation, path] {
                PmAnalysisResult *result = watcher->result();
                watcher->deleteLater();
                if (generation != analysisGeneration_ || path != currentPhotoPath_) {
                    pm_analysis_result_free(result);
                    return;
                }
                if (result == nullptr) {
                    const char *message = pm_analyzer_last_error(analyzer_);
                    portrait_->setAnalysisState(
                        0, message == nullptr ? tr("AI 分析失败")
                                              : QString::fromUtf8(message));
                    return;
                }
                applyAnalysis(result);
                pm_analysis_result_free(result);
            });
    watcher->setFuture(QtConcurrent::run(analysisPool_, [analyzer = analyzer_, native] {
        return pm_analyzer_analyze_path(analyzer, native.constData());
    }));
}

void MainWindow::applyAnalysis(PmAnalysisResult *result) {
    PmEngine *engine = canvas_->engineHandle();
    if (engine == nullptr || result == nullptr) return;
    if (pm_engine_clear_analysis_masks(engine) != 0) return;
    bool uploaded = true;
    if (result->face_mask != nullptr && result->face_mask_len > 0)
        uploaded &= pm_engine_set_face_mask_rgba(
                        engine, result->proxy_width, result->proxy_height,
                        result->face_mask, result->face_mask_len) == 0;
    if (result->local_mask != nullptr && result->local_mask_len > 0)
        uploaded &= pm_engine_set_local_mask_bank(
                        engine, result->proxy_width, result->proxy_height, 20,
                        result->local_mask, result->local_mask_len) == 0;
    portrait_->setAnalysisState(
        static_cast<int>(result->face_count),
        uploaded ? tr("%1 张人脸 · %2 ms")
                       .arg(result->face_count)
                       .arg(result->elapsed_ms, 0, 'f', 0)
                 : tr("AI mask 上传失败"));
    faceBoxes_.clear();
    if (result->face_boxes != nullptr && result->face_boxes_len > 0) {
        faceBoxes_ = QVector<float>(
            result->face_boxes, result->face_boxes + result->face_boxes_len);
    }
    for (int slot = 0; slot < 4; ++slot) slotFaces_[slot] = result->slot_faces[slot];
    faceThumbsDirty_ = true;
    buildFaceThumbs();
    if (result->local_mask != nullptr && result->local_mask_len > 0) {
        localMaskBank_ = QByteArray(
            reinterpret_cast<const char *>(result->local_mask),
            static_cast<qsizetype>(result->local_mask_len));
        localMaskWidth_ = static_cast<int>(result->proxy_width);
        localMaskHeight_ = static_cast<int>(result->proxy_height);
    }
    updateMaskOverlay();
    updateGeometry();
    canvas_->refresh();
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

// Red overlay for the active local mask, mirroring the engine's selection:
// lt_mask 1 = all people, 2 = background, 3..6 = person 1..4; the bank is
// person-major with 5 semantic channels per person (person * 5 + semantic).
void MainWindow::updateMaskOverlay() {
    updateMaskOverlay(currentLtMask_, currentLtSemantic_);
}

void MainWindow::updateMaskOverlay(int mask, int semantic) {
    const bool show = rightTabs_ != nullptr &&
                      rightTabs_->currentWidget() == localTone_ &&
                      mask != 0 && localMaskWidth_ > 0 &&
                      !localMaskBank_.isEmpty();
    if (!show) {
        canvas_->setMaskOverlay(QImage());
        return;
    }
    const int w = localMaskWidth_;
    const int h = localMaskHeight_;
    const auto *bank =
        reinterpret_cast<const uchar *>(localMaskBank_.constData());
    semantic = qBound(0, semantic, 4);
    QImage overlay(w, h, QImage::Format_ARGB32);
    for (int y = 0; y < h; ++y) {
        auto *line = reinterpret_cast<QRgb *>(overlay.scanLine(y));
        for (int x = 0; x < w; ++x) {
            const size_t base = (static_cast<size_t>(y) * w + x) * 20;
            int cover = 0;
            if (mask == 2) {
                int whole = 0;
                for (int person = 0; person < 4; ++person)
                    whole = std::max(whole, int(bank[base + person * 5]));
                cover = 255 - whole;
            } else if (mask == 1) {
                for (int person = 0; person < 4; ++person)
                    cover = std::max(cover,
                                     int(bank[base + person * 5 + semantic]));
            } else {
                const int person = qBound(0, mask - 3, 3);
                cover = bank[base + person * 5 + semantic];
            }
            line[x] = qRgba(255, 40, 40, cover * 115 / 255);
        }
    }
    canvas_->setMaskOverlay(overlay);
}

void MainWindow::updateGeometry() {
    if (analyzer_ == nullptr || canvas_->engineHandle() == nullptr) return;
    PmGeometry *geometry = pm_analyzer_build_geometry(analyzer_, activeFace_, &reshape_);
    if (geometry == nullptr) return;
    pm_engine_set_geometry_anchors(canvas_->engineHandle(), geometry->faces,
                                   geometry->values, geometry->len);
    pm_geometry_free(geometry);
    canvas_->refresh();
}

void MainWindow::scheduleProjectSave() {
    if (projectSaveTimer_ != nullptr && project_.isLoaded()) projectSaveTimer_->start();
}

void MainWindow::saveProjectNow() {
    if (!project_.isLoaded()) return;
    if (projectSaveTimer_ != nullptr) projectSaveTimer_->stop();
    QString error;
    if (!project_.save(&error) && statusLabel_ != nullptr)
        statusLabel_->setText(tr("工程保存失败：%1").arg(error));
}

void MainWindow::buildCentral() {
    pages_ = new QStackedWidget(this);
    projectPage_ = new QWidget(pages_);
    auto *projectLayout = new QVBoxLayout(projectPage_);
    projectLayout->setContentsMargins(0, 0, 0, 0);
    gallery_ = new GalleryPanel(projectPage_);
    projectLayout->addWidget(gallery_);

    editorPage_ = new QWidget(pages_);
    auto *outer = new QVBoxLayout(editorPage_);
    outer->setContentsMargins(0, 0, 0, 0);
    outer->setSpacing(0);
    // Left column (canvas over the photo list) + full-height right panel.
    auto *middle = new QHBoxLayout;
    middle->setContentsMargins(0, 0, 0, 0);
    middle->setSpacing(0);
    auto *left = new QVBoxLayout;
    left->setContentsMargins(0, 0, 0, 0);
    left->setSpacing(0);
    canvas_ = new CanvasPanel(editorPage_);
    rightTabs_ = new QTabWidget(editorPage_);
    rightTabs_->setFixedWidth(340);
    adjustments_ = new AdjustmentPanel(rightTabs_);
    localTone_ = new LocalTonePanel(rightTabs_);
    portrait_ = new PortraitPanel(rightTabs_);
    rightTabs_->addTab(adjustments_, tr("影调"));
    rightTabs_->addTab(localTone_, tr("局部"));
    rightTabs_->addTab(portrait_, tr("人像"));
    middle->addLayout(left, 1);
    middle->addWidget(rightTabs_);
    outer->addLayout(middle, 1);
    filmstrip_ = new FilmstripPanel(editorPage_);
    left->addWidget(canvas_, 1);
    left->addWidget(filmstrip_);

    pages_->addWidget(projectPage_);
    pages_->addWidget(editorPage_);
    setCentralWidget(pages_);
    pages_->setCurrentWidget(projectPage_);
    backAction_->setVisible(false);
    importAction_->setVisible(false);
    exportAction_->setVisible(false);
    toolBar_->setVisible(false);

    connect(gallery_, &GalleryPanel::newProjectRequested, this, &MainWindow::createProject);
    connect(gallery_, &GalleryPanel::projectActivated, this, &MainWindow::loadProject);
    connect(gallery_, &GalleryPanel::deleteProjectRequested, this,
            &MainWindow::deleteProject);
    connect(filmstrip_, &FilmstripPanel::photoActivated, this, &MainWindow::selectPhoto);
    connect(adjustments_, &AdjustmentPanel::sliderChanged, this,
            [this](int field, int value, const QString &name) {
                canvas_->setAdjustment(field, value);
                persistAdjustment(field, value);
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
    connect(canvas_, &CanvasPanel::frameReady, this,
            [this](const QImage &image) {
                canvasFrame_ = image;
                buildFaceThumbs();
            });
    connect(localTone_, &LocalTonePanel::localChanged, this,
            [this](int field, int value) {
                canvas_->setLocalAdjustment(field, value);
                persistLocal(field, value);
                if (field == 0) currentLtMask_ = value;
                if (field == 1) currentLtSemantic_ = value;
                if (field <= 1) updateMaskOverlay();
                statusLabel_->setText(tr("局部 %1 = %2").arg(field).arg(value));
            });
    connect(rightTabs_, &QTabWidget::currentChanged, this,
            [this](int) { updateMaskOverlay(); });
    connect(localTone_, &LocalTonePanel::maskHovered, this,
            [this](int mask, int semantic) { updateMaskOverlay(mask, semantic); });
    connect(localTone_, &LocalTonePanel::maskUnhovered, this,
            [this] { updateMaskOverlay(); });
    connect(portrait_, &PortraitPanel::portraitChanged, this,
            [this](int field, int value) {
                canvas_->setPortraitAdjustment(field, value);
                persistPortrait(field, value);
                statusLabel_->setText(tr("人像 %1 = %2").arg(field).arg(value));
            });
    connect(portrait_, &PortraitPanel::reshapeChanged, this,
            [this](int field, int value) {
                canvas_->setReshapeAdjustment(field, value);
                persistReshape(field, value);
                updateGeometry();
                statusLabel_->setText(tr("重塑 %1 = %2").arg(field).arg(value));
            });
    connect(portrait_, &PortraitPanel::targetChanged, this, [this](int faceIndex) {
        activeFace_ = faceIndex;
        updateGeometry();
    });
    connect(canvas_, &CanvasPanel::rendered, this, [this](double gpuMs) {
        statusBar()->showMessage(tr("渲染 %1 ms").arg(gpuMs, 0, 'f', 1), 2000);
    });
    connect(canvas_, &CanvasPanel::histogramReady, this,
            [this](const QImage &image) { adjustments_->setHistogram(image); });
    connect(canvas_, &CanvasPanel::curveHistogramReady, this,
            [this](const QImage &image) {
                adjustments_->setCurveHistogram(image);
            });
    connect(canvas_, &CanvasPanel::sourceWhiteBalance, this,
            [this](float kelvin, float tint) {
                adjustments_->setAsShotWhiteBalance(kelvin, tint);
            });
    connect(adjustments_, &AdjustmentPanel::curveChanged, this,
            [this](int channel, const QVector<QPointF> &points) {
                canvas_->setCurvePoints(channel, points);
                if (project_.isLoaded() && currentPhotoIndex_ >= 0) {
                    project_.setCurve(currentPhotoIndex_, channel,
                                      curvePointsToJson(points));
                    scheduleProjectSave();
                }
                statusLabel_->setText(tr("曲线 %1").arg(channel));
            });
    connect(canvas_, &CanvasPanel::statusMessage, this,
            [this](const QString &message) { statusLabel_->setText(message); });
}

void MainWindow::buildStatusBar() {
    statusLabel_ = new QLabel(tr("就绪"), this);
    statusBar()->addPermanentWidget(statusLabel_, 1);
    statusBar()->showMessage(tr("Qt 原生界面"));
}
