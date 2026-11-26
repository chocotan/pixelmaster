#include <QtWidgets>
#include <QtConcurrent>
#include <QTest>
#include <QSignalSpy>

// Keep failure injection and state inspection out of the production API.
#define private public
#include "MainWindow.h"
#include "panels/CanvasPanel.h"
#include "panels/LocalTonePanel.h"
#include "widgets/CanvasView.h"
#undef private
#include "PortraitControls.h"
#include "PortraitMask.h"
#include "widgets/ResetSlider.h"
#include "widgets/ToolGroup.h"
#include "panels/PortraitPanel.h"

#include <atomic>
#include <cstdio>
#include <cstdlib>

static void require(bool condition, const char *message) {
    if (!condition) {
        std::fprintf(stderr, "Qt boundaries: %s\n", message);
        std::exit(1);
    }
}

static std::atomic<int> freedAiResults{0};

static PmAnalysisResult *testAnalysis(PmAnalyzer *, const char *) {
    return new PmAnalysisResult{};
}

static void testFreeAnalysis(PmAnalysisResult *result) {
    delete result;
    ++freedAiResults;
}

static QString writeProject(const QString &path, const QJsonArray &photos = {}) {
    QFile file(path);
    require(file.open(QIODevice::WriteOnly), "create project fixture");
    const QByteArray json = QJsonDocument(QJsonObject{
        {"version", 2}, {"current", photos.isEmpty() ? -1 : 0}, {"photos", photos}}).toJson();
    require(file.write(json) == json.size(), "write project fixture");
    return path;
}

static void answerDialog(QMessageBox::StandardButton answer) {
    QTimer::singleShot(0, qApp, [answer] {
        auto *dialog = qobject_cast<QMessageBox *>(QApplication::activeModalWidget());
        require(dialog != nullptr, "expected confirmation/error dialog");
        auto *button = dialog->button(answer);
        require(button != nullptr, "expected dialog action");
        button->click();
    });
}

int main(int argc, char **argv) {
    QApplication app(argc, argv);
    {
        PortraitPanel panel;
        panel.setAnalysisState(6, QStringLiteral("6 faces"), {3, 1, 4, 0});
        auto *target = panel.findChild<QComboBox *>("portraitTarget");
        auto *skin = panel.findChild<QSpinBox *>("skinWhitenValue");
        auto *slim = panel.findChild<QSpinBox *>("faceSlimValue");
        auto *temperature = panel.findChild<QSpinBox *>("skinTemperatureValue");
        auto *tint = panel.findChild<QSpinBox *>("skinTintValue");
        auto *keepTexture = panel.findChild<QSpinBox *>("keepTextureValue");
        auto *keepTextureSlider = panel.findChild<ResetSlider *>("keepTextureSlider");
        require(target && skin && slim && temperature && tint && keepTexture && keepTextureSlider,
                "actual face availability controls");
        require(kPortraitControls.size() == 33 &&
                kPortraitControls[27].member == &PmAdjustments::skin_temperature &&
                kPortraitControls[28].member == &PmAdjustments::skin_tint &&
                kPortraitControls[29].member == &PmAdjustments::keep_texture &&
                kPortraitControls[30].member == &PmAdjustments::silkworm &&
                kPortraitControls[31].member == &PmAdjustments::body_slim &&
                kPortraitControls[32].member == &PmAdjustments::long_legs,
                "new skin and portrait controls append after all original portrait indices");
        require(kPortraitControls[29].group == 1 && keepTexture->minimum() == 0 &&
                keepTexture->maximum() == 100 && keepTexture->value() == 50,
                "keepTexture defaults and group");
        QSignalSpy changes(&panel, &PortraitPanel::portraitChanged);
        for (int index : {27, 28}) {
            const auto &control = kPortraitControls[size_t(index)];
            auto *spin = panel.findChild<QSpinBox *>(QString::fromLatin1(control.key) + "Value");
            auto *slider = panel.findChild<ResetSlider *>(QString::fromLatin1(control.key) + "Slider");
            require(spin && slider && control.group == 1 && spin->minimum() == -100 &&
                    spin->maximum() == 100 && spin->value() == 0, "signed skin control defaults and group");
            for (int amount : {-100, 100, 0}) {
                const qsizetype before = changes.size();
                spin->setValue(amount);
                require(slider->value() == amount && changes.size() == before + 1 &&
                        changes.last()[0].toInt() == index && changes.last()[1].toInt() == amount,
                        "new skin controls dispatch their real appended index and signed value");
            }
            spin->setValue(-45);
            slider->resetRequested();
            require(spin->value() == 0, "skin slider reset returns to zero");
        }
        {
            const qsizetype before = changes.size();
            keepTexture->setValue(85);
            require(keepTextureSlider->value() == 85 && changes.size() == before + 1 &&
                    changes.last()[0].toInt() == 29 && changes.last()[1].toInt() == 85,
                    "keepTexture dispatches index 29 and value");
            keepTextureSlider->resetRequested();
            require(keepTexture->value() == 50, "keepTexture slider reset returns to 50");
        }
        temperature->setValue(-38);
        tint->setValue(52);
        keepTexture->setValue(15);
        auto *sections = panel.findChild<QStackedWidget *>();
        auto *reset = sections->widget(1)->findChild<QPushButton *>("portraitReset");
        require(reset != nullptr, "actual skin group reset action");
        reset->click();
        require(temperature->value() == 0 && tint->value() == 0 && keepTexture->value() == 50 &&
                panel.findChild<QSpinBox *>("teethBrightnessValue")->value() == 70 &&
                panel.findChild<QSpinBox *>("teethDesaturationValue")->value() == 70,
                "skin group reset restores new controls and preserves teeth defaults");
        target->setCurrentIndex(target->findData(5));
        require(!skin->isEnabled() && !temperature->isEnabled() && !tint->isEnabled() &&
                !keepTexture->isEnabled() && slim->isEnabled() &&
                target->currentText().contains(QStringLiteral("仅塑形")),
                "unmapped face explicitly offers only supported reshape controls");
        target->setCurrentIndex(target->findData(0));
        require(skin->isEnabled() && temperature->isEnabled() && tint->isEnabled() &&
                keepTexture->isEnabled() && slim->isEnabled(),
                "mapped face restores skin and geometry controls");
        target->setCurrentIndex(target->findData(-1));
        require(panel.findChild<QLabel *>("analysisStatus")->text().contains(QStringLiteral("4/6")),
                "all-person selection reports incomplete skin/eye support");
    }
    if (app.arguments().contains(QStringLiteral("--portrait-controls-only"))) {
        std::puts("QT_PORTRAIT_CONTROLS_PASS: signed controls, appended indices, dispatch, resets, face availability");
        return 0;
    }
    QTemporaryDir temporary;
    require(temporary.isValid(), "create isolated test directory");
    // ProjectStore deletion is deliberately restricted to ~/PixelMaster.
    qputenv("HOME", temporary.path().toUtf8());
    qputenv("PM_MODELS", temporary.filePath("no-models").toUtf8());
    const QString empty = writeProject(temporary.filePath("empty.pmp"));
    QImage chart(96, 64, QImage::Format_RGB32);
    chart.fill(QColor(90, 150, 210));
    const QString image = temporary.filePath("chart.png");
    require(chart.save(image), "write PNG fixture");
    const QString otherImage = temporary.filePath("other.png");
    chart.fill(QColor(180, 80, 20));
    require(chart.save(otherImage), "write second PNG fixture");
    const QJsonObject params{{"faceSlim", -35}, {"sharpen", 20}, {"sharpenDetail", 0}};
    const QJsonArray photos{QJsonObject{{"path", image}, {"params", params}}};
    const QString populated = writeProject(temporary.filePath("photo.pmp"), photos);
    const QString missing = writeProject(temporary.filePath("missing.pmp"),
        QJsonArray{QJsonObject{{"path", temporary.filePath("absent.png")}}});

    {
        MainWindow window;
        // These tests exercise Qt state/engine boundaries, not model initialization.
        window.ai_.destroy(window.analyzer_);
        window.analyzer_ = nullptr;
        require(window.openProjectFromCli(populated), "open PNG project");
        require(window.waitForReady(20000), "decode and render PNG project");
        auto *canvas = window.canvas_;
        auto *slim = window.findChild<QSpinBox *>("faceSlimValue");
        require(slim != nullptr && slim->minimum() == -100 && slim->value() == -35,
                "negative faceSlim project value survives UI load");
        require(canvas->currentAdjustments().face_slim == -35,
                "negative faceSlim reaches engine parameters");
        slim->setValue(0);
        require(canvas->currentAdjustments().face_slim == 0 &&
                window.project_.photoParams(0)["faceSlim"].toInt(-1) == 0,
                "negative faceSlim can reset to zero and persist");
        require(canvas->currentAdjustments().sharpen_detail == 0,
                "explicit sharpenDetail zero reaches engine");
        auto *teethBrightness = window.findChild<QSpinBox *>("teethBrightnessValue");
        auto *teethDesaturation = window.findChild<QSpinBox *>("teethDesaturationValue");
        auto *brightnessSlider = window.findChild<ResetSlider *>("teethBrightnessSlider");
        require(teethBrightness && teethDesaturation && brightnessSlider &&
                teethBrightness->value() == 70 && teethDesaturation->value() == 70,
                "old project restores both teeth child defaults at 70");
        teethBrightness->setValue(0);
        require(canvas->currentAdjustments().teeth_brightness == 0 &&
                window.project_.photoParams(0)["teethBrightness"].toInt(-1) == 0,
                "explicit teeth brightness zero reaches canvas and project");
        brightnessSlider->resetRequested();
        require(teethBrightness->value() == 70 && canvas->currentAdjustments().teeth_brightness == 70 &&
                canvas->currentAdjustments().teeth_white == 0,
                "teeth child reset restores 70 without enabling the master effect");

        auto *temperature = window.findChild<QSpinBox *>("skinTemperatureValue");
        auto *tint = window.findChild<QSpinBox *>("skinTintValue");
        require(temperature && tint && temperature->value() == 0 && tint->value() == 0 &&
                canvas->currentAdjustments().skin_temperature == 0 && canvas->currentAdjustments().skin_tint == 0,
                "old project missing skin color fields restores zero");
        temperature->setValue(-63);
        require(canvas->currentAdjustments().skin_temperature == -63 &&
                window.project_.photoParams(0)["skinTemperature"].toInt() == -63,
                "negative skin temperature reaches real canvas and project");
        window.applyHistory(QStringLiteral("undo"));
        require(temperature->value() == 0 && canvas->currentAdjustments().skin_temperature == 0,
                "undo restores missing skin temperature to zero");
        window.applyHistory(QStringLiteral("redo"));
        require(temperature->value() == -63 && canvas->currentAdjustments().skin_temperature == -63,
                "redo restores signed skin temperature");
        tint->setValue(-47);
        temperature->setValue(0);
        require(canvas->currentAdjustments().skin_tint == -47 &&
                window.project_.photoParams(0)["skinTint"].toInt() == -47 &&
                window.project_.photoParams(0)["skinTemperature"].toInt(-1) == 0,
                "negative tint and explicit temperature zero persist independently");
        require(window.saveProjectNow() && window.openProjectFromCli(populated) && window.waitForReady(20000),
                "reload saved signed skin parameters");
        require(temperature->value() == 0 && tint->value() == -47 &&
                canvas->currentAdjustments().skin_temperature == 0 && canvas->currentAdjustments().skin_tint == -47,
                "project roundtrip preserves explicit zero and negative tint");
        tint->setValue(0);

        QByteArray bank(128 * 128 * 68, 0);
        for (int y = 20; y < 100; ++y)
            for (int x = 12; x < 112; ++x) bank[(y * 128 + x) * 68 + 3] = char(255);
        bank[(45 * 128 + 45) * 68 + 7] = char(255);
        QVector<float> freshBoxes{.05f, .05f, .2f, .2f, .1f, .1f, .9f, .9f};
        window.faceBoxes_ = {.2f, .2f, .3f, .3f};
        window.slotFaces_[0] = 0;
        window.activeFace_ = 1;
        PmAnalysisResult analysis{};
        analysis.face_count = 2;
        analysis.person_count = 1;
        analysis.proxy_width = analysis.proxy_height = 128;
        analysis.local_mask = reinterpret_cast<uint8_t *>(bank.data());
        analysis.local_mask_len = bank.size();
        analysis.face_boxes = freshBoxes.data();
        analysis.face_boxes_len = freshBoxes.size();
        analysis.slot_faces[0] = 1;
        analysis.slot_faces[1] = analysis.slot_faces[2] = analysis.slot_faces[3] = -1;
        window.applyAnalysis(&analysis);
        require(window.waitForReady(20000), "fresh face metadata upload completes");
        require(canvas->faceMask_ == buildPortraitMask(bank, 128, 128, freshBoxes, {1, -1, -1, -1}, 1),
                "first analysis and re-identification use current face boxes and slots for protection");
        window.activeFace_ = -1;
        canvas->clearAnalysisMasks();

        // Turn the current file path into a directory, so QSaveFile reliably fails,
        // including when this test runs with elevated filesystem permissions.
        require(QFile::remove(populated) && QDir().mkdir(populated), "block project save path");
        window.project_.setParam(0, "contrast", 73);
        window.scheduleProjectSave();
        require(!window.openProjectFromCli(empty), "save failure blocks project switch");
        require(window.project_.path() == populated &&
                window.project_.photoParams(0)["contrast"].toInt() == 73,
                "save failure retains unsaved document");
        require(window.statusLabel_->text().contains(QStringLiteral("保存失败")),
                "save failure has visible error");
        window.show();
        answerDialog(QMessageBox::Ok);
        require(!window.close() && window.isVisible(), "save failure blocks window close");
        require(QDir().rmdir(populated), "unblock project save path");
        require(window.saveProjectNow(), "retry saves retained document");
        answerDialog(QMessageBox::Ok);
        require(!window.openProjectFromCli(temporary.filePath("invalid.pmp")) &&
                window.project_.path() == populated &&
                window.project_.photoParams(0)["contrast"].toInt() == 73,
                "failed project load retains current document");
        require(window.openProjectFromCli(empty), "open empty project");
        require(!canvas->hasPhoto() && canvas->sourceSize().isEmpty() &&
                canvas->lastFrame_.isNull() && window.canvasFrame_.isNull(),
                "empty project clears source and displayed frame");
        require(!window.exportAction_->isEnabled() &&
                !window.exportFromCli(temporary.filePath("stale.jpg")),
                "empty project cannot export previous source");
        require(!QFileInfo::exists(temporary.filePath("stale.jpg")), "no stale export was created");

        // Importing into an empty project must not wait for a nonexistent frame.
        QElapsedTimer elapsed;
        elapsed.start();
        require(window.importPhotosFromCli({image}), "import into empty project");
        require(elapsed.elapsed() < 5000, "empty-project import does not wait for ready");
        require(canvas->isLoading(), "first import has a pending decode");
        require(window.importPhotosFromCli({otherImage}), "import waits for current decode");
        require(window.pendingPhotoPath_ == otherImage, "second imported photo is actually selected");
        require(window.waitForReady(20000) && window.currentPhotoPath_ == otherImage,
                "second imported photo completes selection");
        require(!window.importPhotosFromCli({temporary.filePath("absent.png")}),
                "import reports a failed photo selection");

        // Loading another project before the decoder callback runs discards its future.
        require(window.openPhotoFromCli(image) && canvas->isLoading(), "start pending source job");
        require(window.openProjectFromCli(missing), "load project with missing photo");
        QTest::qWait(120);
        require(!canvas->hasPhoto() && canvas->lastFrame_.isNull() &&
                window.currentPhotoPath_.isEmpty() && !window.exportAction_->isEnabled(),
                "missing project invalidates pending source/frame jobs");
        require(!window.exportFromCli(temporary.filePath("missing.jpg")),
                "missing photo cannot export previous source");
        QFile corrupt(temporary.filePath("corrupt.png"));
        require(corrupt.open(QIODevice::WriteOnly) && corrupt.write("invalid PNG") > 0,
                "write invalid photo fixture");
        corrupt.close();
        require(window.openPhotoFromCli(corrupt.fileName()), "queue invalid photo decode");
        elapsed.restart();
        require(!window.waitForReady(2000) && elapsed.elapsed() < 1500 && !canvas->hasPhoto(),
                "failed decode returns readiness failure without retaining a source");

        const QString deletable = ProjectStore::create("delete-current");
        require(!deletable.isEmpty(), "create deletable project in private HOME");
        require(window.openProjectFromCli(deletable), "load project for deletion");
        require(window.importPhotosFromCli({image}) && window.waitForReady(20000),
                "load a photo before deleting the current project");
        window.applyAdjustmentFromCli(1, 25);
        require(window.projectSaveTimer_->isActive(), "autosave queued before deletion");
        answerDialog(QMessageBox::Yes);
        window.deleteProject(deletable);
        require(!window.project_.isLoaded() && !window.projectSaveTimer_->isActive() &&
                window.currentPhotoIndex_ == -1 && window.currentPhotoPath_.isEmpty() &&
                !canvas->hasPhoto(), "delete clears document, photo and autosave");
        require(window.saveProjectNow() && !QFileInfo::exists(deletable),
                "save after deletion does not recreate project");
        QTest::qWait(600);
        require(!QFileInfo::exists(deletable), "queued autosave cannot recreate deleted project");
        window.close();
    }
    require(!QFileInfo::exists(QDir::home().filePath("PixelMaster/delete-current.pmp")),
            "destruction cannot recreate deleted project");

    {
        MainWindow window;
        window.ai_.analyze = testAnalysis;
        window.ai_.freeResult = testFreeAnalysis;
        window.startAnalysis(image);
        // No event loop: the completed result is still waiting for its UI callback.
    }
    require(freedAiResults == 1, "shutdown releases queued AI result once before library unload");

    // An open future queued behind another engine job must stay on the engine pool
    // when the canvas is destroyed; waitForFinished() used to steal this runnable.
    {
        auto *canvas = new CanvasPanel;
        QSemaphore started;
        canvas->enginePool_->start([&started] {
            started.release();
            QThread::msleep(60);
        });
        started.acquire();
        std::atomic<bool> onWorker{false};
        QThread *uiThread = QThread::currentThread();
        canvas->openWatcher_->setFuture(QtConcurrent::run(canvas->enginePool_, [&] {
            onWorker = QThread::currentThread() != uiThread;
            return CanvasPanel::OpenResult{};
        }));
        delete canvas;
        require(onWorker.load(), "destructor drains engine pool before accessing queued future");
    }

    {
        MainWindow window;
        if (window.analyzer_) {
            window.ai_.destroy(window.analyzer_);
            window.analyzer_ = nullptr;
        }
        window.show();
        require(window.openPhotoFromCli(image) && window.waitForReady(20000),
                "single-photo open succeeds without loaded project");
        require(!window.project_.isLoaded() && window.currentPhotoIndex_ < 0,
                "single-photo mode leaves project unloaded");
        const QImage baselineSingle = window.canvasFrame_;
        window.setRightTabFromCli(1);
        auto *lt = window.localTone_;
        require(lt != nullptr && lt->toolActions_.size() == 3, "local tone tools exist");
        lt->scopeChips_[0]->click();
        require(window.currentLtMask_ == 1, "subject chip activates AI mask in single-photo mode");
        lt->toolActions_[0]->trigger();
        require(lt->activeTool() == 0 && window.currentLtMask_ == 0,
                "arming radial tool clears prior AI mask selection");
        require(!lt->toneGroup_->isVisible(),
                "tone sliders remain hidden before a custom mask is created on canvas");
        auto *view = window.canvas_->image_;
        const QPoint center = view->imageRect().center().toPoint();
        QTest::mousePress(view, Qt::LeftButton, Qt::NoModifier, center);
        QTest::mouseRelease(view, Qt::LeftButton, Qt::NoModifier, center);
        require(window.waitForReady(20000), "custom mask creation bank finishes");
        require(window.currentLtMask_ == 7 && lt->toneGroup_->isVisible(),
                "clicking canvas creates default-sized custom mask and shows tone sliders");
        lt->sliders_[0]->setValue(85);
        require(window.waitForReady(20000), "single-photo custom mask tone render settles");
        require(window.canvasFrame_ != baselineSingle,
                "custom mask exposure change updates left canvas in single-photo mode");
        window.close();
    }
    std::puts("QT_BOUNDARIES_PASS: save failure, close guard, empty/missing source, import sequencing, faceSlim, detail zero, deletion, queued destructor, pending AI result, single-photo custom mask");
}
