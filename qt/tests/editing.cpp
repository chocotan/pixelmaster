#include <QtWidgets>
#include <QTest>

#define private public
#include "MainWindow.h"
#include "panels/AdjustmentPanel.h"
#include "panels/CanvasPanel.h"
#undef private
#include "Theme.h"
#include "CustomMasks.h"
#include "BatchExportDialog.h"
#include "widgets/ResetSlider.h"
#include "panels/CropPanel.h"

#include <cstdio>
#include <cstdlib>

static void require(bool condition, const char *message) {
    if (!condition) { std::fprintf(stderr, "Qt editing: %s\n", message); std::exit(1); }
}

static void disableAnalysis(MainWindow &window) {
    window.ai_.destroy(window.analyzer_);
    window.analyzer_ = nullptr;
}

static QJsonArray steps(const MainWindow &window) {
    return window.project_.photoObject(window.currentPhotoIndex_)["history"].toObject()["steps"].toArray();
}

int main(int argc, char **argv) {
    QApplication app(argc, argv);
    Theme::apply(app);
    QTemporaryDir temporary;
    require(temporary.isValid(), "private project directory");
    qputenv("HOME", temporary.path().toUtf8());
    qputenv("PM_MODELS", temporary.filePath("no-models").toUtf8());
    const QString imagePath = temporary.filePath("chart.png");
    QImage chart(256, 192, QImage::Format_RGB32);
    for (int y = 0; y < chart.height(); ++y)
        for (int x = 0; x < chart.width(); ++x)
            chart.setPixelColor(x, y, QColor(15 + x * 180 / 255, 20 + y * 180 / 191, 50 + (x + y) % 150));
    require(chart.save(imagePath), "save chart");
    const QString second = temporary.filePath("second.png");
    chart.fill(QColor(50, 70, 90));
    require(chart.save(second), "save second photo");
    {
        CanvasView view;
        view.resize(200, 200);
        QImage preview(64, 64, QImage::Format_RGB32);
        preview.fill(QColor(30, 30, 30));
        view.setImage(preview);
        // Rotated half-size crop: source=(.75-.5*v, .25+.5*u).
        view.setSourceMapping(QTransform(0, .5, -.5, 0, .75, .25));
        QPointF selected;
        CanvasView::EditHooks hooks;
        hooks.press = [&](QPointF point) { selected = point; return true; };
        view.setEditHooks(hooks);
        QImage mask(100, 100, QImage::Format_RGBA8888);
        mask.fill(Qt::transparent);
        QPainter painter(&mask);
        painter.fillRect(QRect(50, 25, 25, 25), QColor(240, 10, 10, 255));
        painter.end();
        view.setOverlay(mask);
        view.setEditPaintHook([](QPainter &p, const QRectF &rect) {
            p.fillRect(QRectF(rect.center() - QPointF(3, 3), QSizeF(6, 6)), Qt::green);
        });
        view.show();
        QTest::qWait(20);
        const auto tolerance = view.sourceTolerance(10);
        require(std::abs(tolerance.x() - .025) < 1e-6 && std::abs(tolerance.y() - .025) < 1e-6,
                "mask handles retain a ten-screen-pixel target after rotated half-size crop");
        QTest::mouseClick(&view, Qt::LeftButton, Qt::NoModifier, QPoint(50, 50));
        require(std::abs(selected.x() / 64 - .625) < 1e-6 &&
                std::abs(selected.y() / 64 - .375) < 1e-6,
                "cropped rotated edit input maps to the original source coordinates");
        const auto shown = view.grab().toImage();
        require(shown.pixelColor(50, 50).red() > 200 && shown.pixelColor(150, 50).red() < 80,
                "source mask follows crop rotation instead of stretching across output");
        require(shown.pixelColor(100, 100).green() > 200,
                "source vector handles use the same crop affine as mask and pointer");
    }
    const QJsonObject extension{{"keep", true}};
    const QString path = temporary.filePath("Editing.pmp");
    QFile file(path);
    require(file.open(QIODevice::WriteOnly), "write project");
    const QJsonObject parameters{{"futureExtension", extension}, {"crop", QJsonObject{{"pluginMetadata", extension}}}};
    const QJsonObject project{{"version", 2}, {"current", 0}, {"photos", QJsonArray{
        QJsonObject{{"path", imagePath}, {"params", parameters}},
        QJsonObject{{"path", second}, {"params", QJsonObject()}}}}};
    file.write(QJsonDocument(project).toJson());
    file.close();
    {
        MainWindow window;
        disableAnalysis(window);
        window.show();
        require(window.openProjectFromCli(path) && window.waitForReady(), "real editor load");
        const QImage baseline = window.canvasFrame_;
        auto *exposure = window.adjustments_->rows_[0].slider;
        require(exposure && exposure->isVisible(), "real exposure slider");
        QTest::mousePress(exposure, Qt::LeftButton, Qt::NoModifier, exposure->rect().center());
        exposure->setValue(10);
        exposure->setValue(20);
        exposure->setValue(30);
        QTest::mouseRelease(exposure, Qt::LeftButton, Qt::NoModifier, exposure->rect().center());
        QTest::qWait(30);
        require(window.waitForReady(), "gesture render completes");
        require(steps(window).size() == 2 && window.undoAction_->isEnabled(), "slider gesture creates exactly one history step");
        const QImage brighter = window.canvasFrame_;
        require(brighter != baseline, "slider gesture changes actual Halide pixels");
        QApplication::setActiveWindow(&window);
        window.canvas_->image_->setFocus();
        QTest::qWait(20);
        QTest::keyClick(window.canvas_->image_, Qt::Key_Z, Qt::ControlModifier);
        require(window.waitForReady() && window.canvasFrame_ == baseline, "Ctrl+Z restores original pixels");
        QTest::keyClick(window.canvas_->image_, Qt::Key_Z, Qt::ControlModifier | Qt::ShiftModifier);
        require(window.waitForReady() && window.canvasFrame_ == brighter, "Ctrl+Shift+Z restores changed pixels");
        window.undoAction_->trigger();
        require(window.waitForReady(), "undo before branch");
        window.applyAdjustmentFromCli(1, 15);
        require(window.waitForReady() && !window.redoAction_->isEnabled(), "new edit after undo truncates redo branch");
        const QImage beforeCrop = window.canvasFrame_;
        const auto beforeCropParams = window.project_.photoParams(0);
        const int beforeCropSteps = steps(window).size();
        window.setRightTabFromCli(3);
        require(window.crop_->isActive() && window.waitForReady() && window.cropPreviewReady_, "crop shows real uncropped engine frame");
        auto *aspect = window.crop_->findChild<QComboBox *>("cropAspect");
        require(aspect != nullptr, "real crop aspect control");
        auto *cropView = window.canvas_->image_;
        const QPoint corner = cropView->imageRect().bottomRight().toPoint() - QPoint(2, 2);
        QTest::mousePress(cropView, Qt::LeftButton, Qt::NoModifier, corner);
        QTest::mouseMove(cropView, corner - QPoint(36, 28), 20);
        QTest::mouseRelease(cropView, Qt::LeftButton, Qt::NoModifier, corner - QPoint(36, 28));
        require(window.crop_->draft()["rect"].toObject()["width"].toDouble() < .99,
                "actual canvas handle drag updates the crop draft through source coordinates");
        window.crop_->reset();
        aspect->setCurrentIndex(aspect->findData("square"));
        require(window.project_.photoParams(0) == beforeCropParams, "crop draft does not overwrite project");
        window.crop_->cancel();
        require(window.waitForReady() && window.canvasFrame_ == beforeCrop, "cancel restores exact prior preview");
        require(steps(window).size() == beforeCropSteps, "cancel does not add history");
        window.setRightTabFromCli(3);
        require(window.waitForReady(), "second crop preview ready");
        aspect->setCurrentIndex(aspect->findData("square"));
        window.crop_->apply();
        require(window.waitForReady(), "applied crop renders");
        require(steps(window).size() == beforeCropSteps + 1, "crop apply creates one history step");
        const QString cropped = temporary.filePath("crop.jpg");
        require(window.exportFromCli(cropped) && QImage(cropped).size() == QSize(192, 192), "crop controls reach full-resolution JPEG export");
        window.undoAction_->trigger();
        require(window.waitForReady() && window.canvasFrame_ == beforeCrop, "crop undo restores original framing and pixels");
        window.redoAction_->trigger();
        require(window.waitForReady(), "crop redo renders");
        require(window.project_.photoParams(0)["crop"].toObject()["pluginMetadata"].toObject() == extension,
                "nested crop metadata survives crop, undo and redo");
        require(window.project_.photoParams(0)["futureExtension"].toObject() == extension,
                "unknown parameters survive all history operations");
        require(window.saveProjectNow(), "save compatible history");
        require(window.selectPhoto(1) && window.waitForReady() && !window.undoAction_->isEnabled(), "history is isolated per photo");
        require(window.selectPhoto(0) && window.waitForReady() && window.undoAction_->isEnabled(), "returning photo restores history");
        require(window.saveProjectNow(), "save selected photo");
        const auto selected = window.project_.photoParams(0);
        window.showLibraryView();
        require(window.currentPhotoIndex_ == 0 && !window.undoAction_->isEnabled(), "gallery retains selected photo while disabling edit history");
        window.showEditor();
        require(window.undoAction_->isEnabled() && window.project_.photoParams(0) == selected, "return to editor retains photo and undo state");
    }
    {
        MainWindow window;
        disableAnalysis(window);
        window.show();
        require(window.openProjectFromCli(path) && window.waitForReady() && window.undoAction_->isEnabled(), "saved history restores after reopening application");
        window.undoAction_->trigger();
        require(window.waitForReady(), "persisted crop undo renders");
        const QString uncropped = temporary.filePath("uncrop.jpg");
        require(window.exportFromCli(uncropped) && QImage(uncropped).size() == QSize(256, 192), "persisted undo restores source dimensions");
        require(window.redoAction_->isEnabled(), "persisted undo keeps redo branch");
    }
    {
        MainWindow window;
        disableAnalysis(window);
        window.show();
        require(window.openProjectFromCli(path) && window.waitForReady(), "review regression project");
        window.applyCustomFromCli(0);
        window.applyLocalFromCli(2, 30);
        require(window.waitForReady(), "initial custom mask ready");
        auto masks = window.localMasksObject();
        auto mask = masks[CustomMasks::slotKey(0)].toObject();
        CustomMasks::setRadial(mask, QPointF(.25, .3), QSizeF(.12, .15));
        masks[CustomMasks::slotKey(0)] = mask;
        window.storeLocalMasksObject(masks);
        window.rebuildCustomBank();
        require(window.waitForReady(), "modified custom mask ready");
        window.applyHistory("undo");
        const QString immediate = temporary.filePath("immediate.jpg");
        const QString settled = temporary.filePath("settled.jpg");
        require(window.exportFromCli(immediate), "export immediately after mask undo");
        require(window.waitForReady() && window.exportFromCli(settled), "export settled mask state");
        require(QImage(immediate) == QImage(settled), "immediate undo export waits for the restored custom mask generation");
        window.setRightTabFromCli(3);
        require(window.waitForReady(), "custom mask crop preview");
        window.crop_->cancel();
        window.setRightTabFromCli(1);
        require(window.canvas_->image_->hasEditHooks(), "cancelled crop restores custom mask drag hooks");
        const QString invalid = temporary.filePath("not-a-png.png");
        require(!window.exportFromCli(invalid) && !QFileInfo::exists(invalid), "JPEG export refuses misleading PNG extension");
        require(window.saveProjectNow(), "save baseline before batch dialog");
        const auto baseline = window.project_.photoParams(0);
        QFile saved(path);
        require(saved.open(QIODevice::ReadOnly), "read source project baseline");
        const auto originalBytes = saved.readAll();
        saved.close();
        window.setRightTabFromCli(3);
        auto *aspect = window.crop_->findChild<QComboBox *>("cropAspect");
        aspect->setCurrentIndex(aspect->findData("square"));
        QTimer::singleShot(0, qApp, [] {
            auto *dialog = qobject_cast<BatchExportDialog *>(QApplication::activeModalWidget());
            require(dialog != nullptr, "actual batch export dialog");
            dialog->close();
        });
        window.openBatchExport();
        require(window.project_.photoParams(0) == baseline, "closing unstarted batch export does not commit crop draft");
        require(saved.open(QIODevice::ReadOnly) && saved.readAll() == originalBytes, "unstarted batch export preserves source project bytes");
        require(window.selectPhoto(1) && window.canvas_->isLoading(), "start an unfinished source switch");
        window.showLibraryView();
        require(!window.canvas_->hasPhoto() && window.currentPhotoIndex_ == -1 && window.canvasFrame_.isNull(),
                "returning to gallery cancels pending source without mixing old parameters and new pixels");
        require(window.selectPhoto(0) && window.waitForReady(), "source selection recovers after cancelled decode");
    }
    std::puts("QT_EDITING_PASS: slider gesture, pixel history, crop/export/reopen, mask affine, async undo export, crop hooks, cancelled batch, JPEG extension");
}
