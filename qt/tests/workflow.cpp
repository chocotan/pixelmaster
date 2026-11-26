#include <QtWidgets>
#define private public
#include "MainWindow.h"
#include "panels/CanvasPanel.h"
#undef private
#include "PortraitControls.h"
#include "Theme.h"
#include "panels/FilmstripPanel.h"
#include "panels/PortraitPanel.h"

#include <QApplication>
#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QImage>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QListWidget>
#include <QPushButton>
#include <QScrollArea>
#include <QSignalSpy>
#include <QSpinBox>
#include <QTabBar>
#include <QTemporaryDir>
#include <QTest>

#include <cstdio>
#include <cstdlib>

static void require(bool condition, const char *message) {
    if (!condition) { std::fprintf(stderr, "Qt workflow: %s\n", message); std::exit(1); }
}

static QJsonObject savedPhoto(const QString &path, int index) {
    QFile file(path);
    require(file.open(QIODevice::ReadOnly), "read saved project");
    return QJsonDocument::fromJson(file.readAll()).object()["photos"].toArray()[index].toObject();
}

int main(int argc, char **argv) {
    QApplication app(argc, argv);
    require(argc == 3, "usage: workflow RAW OUTPUT_DIR");
    const QString raw = QFileInfo(QString::fromLocal8Bit(argv[1])).absoluteFilePath();
    const QDir output(QString::fromLocal8Bit(argv[2]));
    require(QDir().mkpath(output.absolutePath()), "create private workflow output");
    QTemporaryDir temporary(output.filePath(QStringLiteral("project-XXXXXX")));
    require(temporary.isValid(), "create isolated project");
    Theme::apply(app);

    QImage chart(320, 240, QImage::Format_RGB32);
    for (int y = 0; y < chart.height(); ++y)
        for (int x = 0; x < chart.width(); ++x)
            chart.setPixelColor(x, y, QColor(x * 255 / 319, y * 255 / 239, (x + y) % 256));
    const QString chartPath = temporary.filePath(QStringLiteral("chart.png"));
    require(chart.save(chartPath), "write chart");
    const QString projectPath = temporary.filePath(QStringLiteral("Workflow.pmp"));
    const QJsonObject extension{{"retained", true}, {"identifier", QStringLiteral("qt-original-ui")}};
    QJsonObject params{{"futureExtension", extension}, {"noiseReduction", 11.0}};
    QJsonObject crop{{"rect", QJsonObject{{"x", 0.2}, {"y", 0.15}, {"width", 0.6}, {"height", 0.7}}},
                     {"aspect", QJsonObject{{"kind", QStringLiteral("free")}}},
                     {"quarterTurns", 1}, {"pluginMetadata", extension}};
    const QJsonObject chartParams{{"crop", crop}, {"futureExtension", extension}};
    QFile project(projectPath);
    require(project.open(QIODevice::WriteOnly), "write isolated project");
    project.write(QJsonDocument(QJsonObject{{"version", 2}, {"current", 0},
        {"photos", QJsonArray{QJsonObject{{"path", raw}, {"params", params}},
                               QJsonObject{{"path", chartPath}, {"params", chartParams}}}}})
        .toJson(QJsonDocument::Indented));
    project.close();

    {
        MainWindow window;
        window.show();
        require(window.openProjectFromCli(projectPath), "open current project format");
        window.setRightTabFromCli(2);
        require(window.waitForReady(), "wait for RAW decode, AI and real render");
        require(window.findChildren<QSpinBox *>().size() >= int(kPortraitControls.size()), "all real portrait controls, including independent teeth children");
        auto *canvas = window.findChild<CanvasPanel *>();
        require(canvas != nullptr, "real Halide canvas");
        QTest::qWait(80);
        QImage neutral = canvas->grab().toImage();
        const QImage baselineFrame = window.canvasFrame_;
        quint64 skinPixels = 0, suppressedSkinPixels = 0;
        for (int y = 0; y < canvas->faceMask_.height(); ++y) {
            const auto *row = canvas->faceMask_.constScanLine(y);
            for (int x = 0; x < canvas->faceMask_.width(); ++x) {
                if (row[x * 4] > 192) {
                    ++skinPixels;
                    if (row[x * 4 + 1] > 192) ++suppressedSkinPixels;
                }
            }
        }
        require(skinPixels > 0 && suppressedSkinPixels * 5 < skinPixels,
                "feature protection must not cover large rectangular parts of the real face skin");
        auto *whitening = window.findChild<QSpinBox *>(QStringLiteral("skinWhitenValue"));
        require(whitening != nullptr, "actual skin whitening control");
        whitening->setValue(100);
        require(window.waitForReady(), "actual whitening render completes");
        require(window.canvasFrame_ != baselineFrame, "whitening affects actual RAW skin pixels");
        require(window.canvasFrame_.save(output.filePath("whitening-100.png")), "save real whitening evidence");
        require(canvas->faceMask_.save(output.filePath("skin-feature-mask.png")), "save source-space semantic mask");
        const auto &white = window.canvasFrame_;
        for (const QPoint point : {QPoint(4, 4), QPoint(white.width() - 5, white.height() - 5)})
            require(white.pixelColor(point) == baselineFrame.pixelColor(point), "whitening leaves background unchanged");
        whitening->setValue(0);
        require(window.waitForReady() && window.canvasFrame_ == baselineFrame, "zero whitening restores the exact RAW pixels");
        auto *ruddy = window.findChild<QSpinBox *>(QStringLiteral("skinRuddyValue"));
        require(ruddy != nullptr, "actual skin ruddy control");
        ruddy->setValue(100);
        require(window.waitForReady() && window.canvasFrame_ != baselineFrame, "original ruddy LUT changes real RAW skin");
        require(window.canvasFrame_.save(output.filePath("ruddy-100.png")), "save original ruddy evidence");
        for (const QPoint point : {QPoint(4, 4), QPoint(white.width() - 5, white.height() - 5)})
            require(window.canvasFrame_.pixelColor(point) == baselineFrame.pixelColor(point), "ruddy LUT leaves background unchanged");
        whitening->setValue(100);
        require(window.waitForReady(), "original whitening then ruddy combination renders");
        require(window.canvasFrame_.save(output.filePath("whiten-100-ruddy-100.png")), "save original skin-color order evidence");
        ruddy->setValue(0);
        whitening->setValue(0);
        require(window.waitForReady() && window.canvasFrame_ == baselineFrame, "both original color controls zero restore exact RAW pixels");
        auto *teethMaster = window.findChild<QSpinBox *>(QStringLiteral("teethWhiteValue"));
        auto *teethBrightness = window.findChild<QSpinBox *>(QStringLiteral("teethBrightnessValue"));
        auto *teethDesaturation = window.findChild<QSpinBox *>(QStringLiteral("teethDesaturationValue"));
        require(teethMaster && teethBrightness && teethDesaturation &&
                teethBrightness->value() == 70 && teethDesaturation->value() == 70,
                "original teeth children restore legacy defaults at 70");
        require(baselineFrame.save(output.filePath("teeth-neutral.png")), "save exact RAW neutral frame");
        teethMaster->setValue(100);
        require(window.waitForReady() && window.canvasFrame_ != baselineFrame,
                "original teeth LUTs affect actual RAW teeth");
        require(window.canvasFrame_.save(output.filePath("teeth-master100-children70.png")), "save actual original teeth evidence");
        teethBrightness->setValue(0);
        teethDesaturation->setValue(0);
        require(window.waitForReady() && window.canvasFrame_ == baselineFrame,
                "both original teeth child weights zero bypass the master effect exactly");
        teethDesaturation->setValue(100);
        require(window.waitForReady() && window.canvasFrame_ != baselineFrame, "original teeth whitening is independent");
        const QImage whiteningOnly = window.canvasFrame_;
        teethDesaturation->setValue(0);
        teethBrightness->setValue(100);
        require(window.waitForReady() && window.canvasFrame_ != baselineFrame && window.canvasFrame_ != whiteningOnly,
                "original teeth brightness is independent from whitening");
        teethMaster->setValue(0);
        teethBrightness->setValue(70);
        teethDesaturation->setValue(70);
        require(window.waitForReady() && window.canvasFrame_ == baselineFrame, "teeth master zero preserves exact RAW pixels");
        auto *slim = window.findChild<QSpinBox *>(QStringLiteral("faceSlimValue"));
        require(slim != nullptr, "real face slim control");
        slim->setValue(60);
        require(window.waitForReady() && window.canvasFrame_ != baselineFrame,
                "positive slim changes actual RAW pixels");
        const QImage slimFrame = window.canvasFrame_;
        window.applyHistory(QStringLiteral("undo"));
        require(window.waitForReady() && window.canvasFrame_ == baselineFrame &&
                canvas->geometryFaces_ == 0 && canvas->geometryValues_.isEmpty(),
                "undo clears the old geometry field and restores exact neutral pixels");
        window.applyHistory(QStringLiteral("redo"));
        require(window.waitForReady() && window.canvasFrame_ == slimFrame,
                "redo restores the same face slim pixels");
        slim->setValue(0);
        require(window.waitForReady() && window.canvasFrame_ == baselineFrame &&
                canvas->geometryFaces_ == 0 && canvas->geometryValues_.isEmpty(),
                "resetting all reshape sliders clears the cached inverse field");
        slim->setValue(-60);
        require(window.waitForReady() && window.canvasFrame_ != baselineFrame &&
                window.canvasFrame_ != slimFrame, "negative slim generates the opposite edit");
        slim->setValue(0);
        require(window.waitForReady() && window.canvasFrame_ == baselineFrame,
                "negative slim resets to the original RAW pixels");
        require(window.grab().save(output.filePath("portrait-neutral.png")), "save real UI screenshot");
        auto *value = window.findChild<QSpinBox *>(QStringLiteral("skinSmoothValue"));
        require(value != nullptr, "find original-style neutral gray value input");
        const int oldValue = value->value();
        value->setFocus();
        QTest::keyClick(value, Qt::Key_Up);
        require(value->value() == oldValue + 1, "keyboard focus changes actual control");
        value->setValue(50);
        require(window.waitForReady(), "real neutral-gray CUDA render completes");
        QTest::qWait(700);
        require(savedPhoto(projectPath, 0)["params"].toObject()["skinSmooth"].toInt() == 50,
                "skinSmooth persisted through current JSON key");
        QImage corrected = canvas->grab().toImage();
        if (corrected == neutral) {
            const auto adjustments = canvas->currentAdjustments();
            quint64 coverage = 0, protection = 0;
            for (int y = 0; y < canvas->faceMask_.height(); ++y) {
                const auto *row = canvas->faceMask_.constScanLine(y);
                for (int x = 0; x < canvas->faceMask_.width(); ++x) {
                    coverage += row[x * 4];
                    protection += row[x * 4 + 1];
                }
            }
            std::fprintf(stderr, "RAW pixel diagnostic: strength=%g mask=%dx%d coverage=%llu protection=%llu pending=%d frame=%dx%d\n",
                adjustments.skin_smooth, canvas->faceMask_.width(), canvas->faceMask_.height(), coverage, protection,
                window.pendingSidecars_, window.canvasFrame_.width(), window.canvasFrame_.height());
        }
        require(corrected != neutral, "UI input produces changed canvas pixels");
        require(window.grab().save(output.filePath("portrait-smoothing-50.png")), "save changed UI screenshot");
        value->setValue(0);
        require(window.waitForReady(), "zero-strength render completes");
        QTest::qWait(120);
        // Canvas overlays (zoom/status) can change their text during settle;
        // compare the central image region, excluding floating controls.
        QRect imageArea(80, 40, neutral.width() - 160, neutral.height() - 140);
        require(canvas->grab().toImage().copy(imageArea) == neutral.copy(imageArea),
                "zero strength restores displayed image pixels");
        auto *stereo = window.findChild<QSpinBox *>(QStringLiteral("neutralGrayStereoscopicValue"));
        require(stereo != nullptr, "stereoscopic control preserved");
        stereo->setValue(40);
        require(window.waitForReady(), "real stereoscopic render completes");
        QTest::qWait(700);
        require(savedPhoto(projectPath, 0)["params"].toObject()["neutralGrayStereoscopic"].toInt() == 40,
                "stereoscopic value uses latest engine and project key");
        stereo->setValue(0);
        require(window.waitForReady(), "stereoscopic reset completes");

        auto *portrait = window.findChild<PortraitPanel *>();
        require(portrait != nullptr, "portrait panel");
        auto *groups = portrait->findChild<QTabBar *>();
        require(groups != nullptr && groups->count() == 4, "four original portrait sections");
        QSignalSpy changes(portrait, &PortraitPanel::portraitChanged);
        for (size_t index = 0; index < kPortraitControls.size(); ++index) {
            const auto &control = kPortraitControls[index];
            groups->setCurrentIndex(control.group);
            auto *spin = window.findChild<QSpinBox *>(QString::fromLatin1(control.key) + "Value");
            require(spin != nullptr && spin->minimum() == control.minimum &&
                    spin->maximum() == control.maximum, "each portrait control has its real range");
            const qsizetype before = changes.size();
            spin->setValue(control.minimum < 0 ? -10 : 10);
            require(changes.size() == before + 1 && changes.last()[0].toInt() == int(index) &&
                    changes.last()[1].toInt() == spin->value() &&
                    canvas->currentAdjustments().*(control.member) == spin->value(),
                    "each actual UI control dispatches its index and value to the engine");
        }
        require(window.waitForReady(), "all portrait controls render through existing engine");
        QTest::qWait(700);
        const QJsonObject allPortraitParams = savedPhoto(projectPath, 0)["params"].toObject();
        for (const auto &control : kPortraitControls) {
            const int expected = control.minimum < 0 ? -10 : 10;
            require(allPortraitParams[QString::fromLatin1(control.key)].toInt() == expected,
                    "each portrait value persists under the current project key");
            window.findChild<QSpinBox *>(QString::fromLatin1(control.key) + "Value")->setValue(control.default_value);
        }
        require(window.waitForReady() && window.canvasFrame_ == baselineFrame,
                "all portrait controls reset to exact original pixels");
        for (size_t i = 16; i < 25; ++i) {
            const auto &control = kPortraitControls[i];
            auto *spin = window.findChild<QSpinBox *>(QString::fromLatin1(control.key) + "Value");
            spin->setValue(50);
            require(window.waitForReady() && window.canvasFrame_ != baselineFrame,
                    control.key);
            spin->setValue(0);
            require(window.waitForReady() && window.canvasFrame_ == baselineFrame,
                    "each other reshape control clears its field on reset");
        }

        // The project remains intact when switching to a cropped/rotated photo.
        auto *filmstrip = window.findChild<FilmstripPanel *>();
        auto *photos = filmstrip ? filmstrip->findChild<QListWidget *>() : nullptr;
        require(photos != nullptr && photos->count() == 2, "actual project filmstrip");
        QTest::mouseClick(photos->viewport(), Qt::LeftButton, Qt::NoModifier,
                          photos->visualItemRect(photos->item(1)).center());
        require(photos->currentRow() == 1, "click second photo in the actual filmstrip");
        window.setRightTabFromCli(0);
        require(window.waitForReady(), "cropped source renders");
        require(window.grab().save(output.filePath("develop-cropped.png")), "save develop screenshot");
        const QString exported = output.filePath("cropped.jpg");
        require(window.exportFromCli(exported), "real JPEG export");
        QImage jpeg(exported);
        require(!jpeg.isNull() && jpeg.width() == 168 && jpeg.height() == 192,
                "current crop and rotation survive Qt bridge to full-resolution export");
        QJsonObject savedParams = savedPhoto(projectPath, 0)["params"].toObject();
        require(savedParams["futureExtension"].toObject() == extension &&
                    savedParams["noiseReduction"].toDouble() == 11.0,
                "existing parameters and unknown metadata preserved");
        require(savedPhoto(projectPath, 1)["params"].toObject()["crop"].toObject()["pluginMetadata"].toObject() == extension,
                "nested crop metadata preserved");
    }
    QFile mappings(QStringLiteral("/proc/self/maps"));
    require(mappings.open(QIODevice::ReadOnly), "read native runtime lifetime evidence");
    require(!mappings.readAll().contains("/libpm_ai.so"),
            "AI library and ORT environment finalized before process exit callbacks");
    std::puts("QT_PIXCAKE_WORKFLOW_PASS: RAW, AI, 30 controls, keyboard, pixels, reset, JSON, photo switch, crop/export, runtime teardown");
}
