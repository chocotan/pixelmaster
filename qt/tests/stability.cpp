#include <QtWidgets>
#include <QTest>

#define private public
#include "MainWindow.h"
#include "panels/CanvasPanel.h"
#undef private
#include "Theme.h"
#include <cstdio>
#include <cstdlib>

static void require(bool condition, const char *message) {
    if (!condition) { std::fprintf(stderr, "Qt stability: %s\n", message); std::exit(1); }
}

static qint64 residentBytes() {
    QFile status(QStringLiteral("/proc/self/status"));
    require(status.open(QIODevice::ReadOnly), "read process memory");
    const auto lines = status.readAll().split('\n');
    for (const auto &line : lines)
        if (line.startsWith("VmRSS:")) return line.simplified().split(' ')[1].toLongLong() * 1024;
    return 0;
}

int main(int argc, char **argv) {
    QApplication app(argc, argv);
    Theme::apply(app);
    QTemporaryDir temporary;
    require(temporary.isValid(), "private stability directory");
    qputenv("HOME", temporary.path().toUtf8());
    qputenv("PM_MODELS", temporary.filePath("no-models").toUtf8());
    QJsonArray photos;
    for (int index = 0; index < 3; ++index) {
        const QString path = temporary.filePath(QStringLiteral("chart-%1.png").arg(index));
        QImage image(320, 240, QImage::Format_RGB32);
        for (int y = 0; y < image.height(); ++y)
            for (int x = 0; x < image.width(); ++x)
                image.setPixelColor(x, y, QColor(20 + (x + index * 30) % 200, 30 + y % 180, 40 + (x + y) % 180));
        require(image.save(path), "create test source");
        photos.append(QJsonObject{{"path", path}, {"params", QJsonObject{{"exposure", index * .1},
            {"futureMetadata", QString::number(index)}}}});
    }
    QFile project(temporary.filePath("Stability.pmp"));
    require(project.open(QIODevice::WriteOnly), "create project");
    project.write(QJsonDocument(QJsonObject{{"version", 2}, {"current", 0}, {"photos", photos}}).toJson());
    project.close();
    MainWindow window;
    window.ai_.destroy(window.analyzer_);
    window.analyzer_ = nullptr;
    window.show();
    require(window.openProjectFromCli(project.fileName()) && window.waitForReady(), "open actual editor");
    qint64 baseline = 0;
    for (int iteration = 0; iteration < 120; ++iteration) {
        require(window.selectPhoto(iteration % 3) && window.waitForReady(), "repeated source replacement");
        const auto before = window.canvasFrame_;
        window.applyAdjustmentFromCli(1, 25);
        require(window.waitForReady() && window.canvasFrame_ != before, "adjustment changes real pixels");
        window.applyHistory("undo");
        require(window.waitForReady() && window.canvasFrame_ == before, "repeated undo restores exact frame");
        window.applyHistory("redo");
        require(window.waitForReady(), "repeated redo");
        window.applyAdjustmentFromCli(1, 0);
        require(window.waitForReady(), "reset before next source switch");
        window.resize(iteration % 2 ? 1100 : 1520, iteration % 2 ? 700 : 960);
        require(window.waitForReady(), "compact and full layout resize");
        if (iteration == 14) baseline = residentBytes();
        if (iteration > 14 && iteration % 15 == 0)
            std::fprintf(stderr, "iteration=%d rss=%lld growth=%lld\n", iteration, residentBytes(), residentBytes() - baseline);
    }
    require(window.saveProjectNow(), "persist after repeated edits");
    require(baseline > 0 && residentBytes() - baseline < 128 * 1024 * 1024,
            "resident memory remains bounded across repeated edits and source replacement");
    for (int index = 0; index < 3; ++index) {
        const auto photo = window.project_.photoObject(index);
        require(photo["params"].toObject()["futureMetadata"].toString() == QString::number(index), "metadata remains isolated per photo");
        require(photo["history"].toObject()["steps"].toArray().size() <= 200, "history remains bounded");
    }
    std::fprintf(stdout, "QT_STABILITY_PASS: 120 source switches, adjustment/undo/redo, compact/full resize, bounded memory, per-photo data; RSS=%lld\n", residentBytes());
}
