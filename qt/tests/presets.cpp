#include "Presets.h"
#include "panels/PresetPanel.h"
#include <QApplication>
#include <QDir>
#include <QFile>
#include <QInputDialog>
#include <QJsonArray>
#include <QJsonDocument>
#include <QLabel>
#include <QListWidget>
#include <QMessageBox>
#include <QPushButton>
#include <QSignalSpy>
#include <QTemporaryDir>
#include <QTest>
#include <QTimer>
#include <cmath>
#include <cstdio>
#include <cstdlib>

static void require(bool condition, const char *message) {
    if (!condition) { std::fprintf(stderr, "Qt presets: %s\n", message); std::exit(1); }
}
static QByteArray read(const QString &path) {
    QFile file(path);
    require(file.open(QIODevice::ReadOnly), "read preset fixture");
    return file.readAll();
}

int main(int argc, char **argv) {
    QApplication app(argc, argv);
    QTemporaryDir temporary;
    require(temporary.isValid(), "create temporary preset library");
    qputenv("HOME", temporary.path().toUtf8());
    QJsonArray curves;
    curves.append(QJsonArray{QJsonArray{0., 0.}, QJsonArray{0.5, 0.7}, QJsonArray{1., 1.}});
    for (int i = 1; i < 4; ++i) curves.append(QJsonArray{QJsonArray{0., 0.}, QJsonArray{1., 1.}});
    const QJsonObject metadata{{"keep", QJsonArray{1, true, "unknown"}}};
    const QJsonObject source{{"path", temporary.filePath("source.png")}, {"params", QJsonObject{
        {"exposure", 0.8}, {"contrast", 20}, {"curves", curves}, {"skinSmooth", 80}, {"ltExposure", 3},
        {"crop", QJsonObject{{"flipH", true}}}, {"futureEditPlugin", metadata}}}};
    QString error;
    const auto preset = EditPresets::capture(QStringLiteral("亮调"), source, &error);
    if (preset.isEmpty()) std::fprintf(stderr, "%s\n", error.toUtf8().constData());
    require(!preset.isEmpty() && EditPresets::validate(preset, &error), "shared engine captures valid v1 preset");
    const auto edits = preset["adjustments"].toObject();
    require(preset["version"].toInt() == 1 && preset["curves"].toArray().size() == 4 &&
            std::abs(preset["curves"].toArray()[0].toArray()[1].toArray()[1].toDouble() - 0.7) < 1e-6 && !edits.contains("crop") &&
            !edits.contains("skinSmooth") && !edits.contains("ltExposure") && !edits.contains("futureEditPlugin"), "preset contains global edits and four curves only");
    const QString path = QDir(EditPresets::directory()).filePath("test.pmpreset");
    require(EditPresets::save(path, preset, &error), "atomic save creates library directory");
    const QByteArray saved = read(path);
    require(EditPresets::load(path, &error) == preset, "v1 JSON roundtrip matches GPUI format");
    const QJsonObject targetParams{{"exposure", -1}, {"skinSmooth", 17}, {"ltExposure", -2},
        {"crop", QJsonObject{{"rect", QJsonObject{{"x", 0.1}, {"y", 0.2}, {"width", 0.5}, {"height", 0.5}}}, {"futureCrop", metadata}}},
        {"localMasks", QJsonObject{{"custom:0", metadata}}}, {"futureEditPlugin", metadata}};
    const QJsonObject target{{"path", temporary.filePath("target.png")}, {"params", targetParams},
        {"toolState", metadata}, {"futurePhotoPlugin", metadata}};
    const auto applied = EditPresets::apply(preset, target, &error);
    const auto params = applied["params"].toObject();
    require(!applied.isEmpty() && std::abs(params["exposure"].toDouble() - 0.8) < 1e-6 && params["curves"] == preset["curves"], "preset reaches destination adjustments and curves");
    require(params["skinSmooth"].toInt() == 17 && params["ltExposure"].toInt() == -2 &&
            params["crop"].toObject()["rect"] == targetParams["crop"].toObject()["rect"] &&
            params["crop"].toObject()["futureCrop"] == metadata && params["localMasks"] == targetParams["localMasks"] &&
            params["futureEditPlugin"] == metadata && applied["path"] == target["path"] &&
            applied["futurePhotoPlugin"] == metadata && applied["toolState"] == metadata, "apply preserves photo geometry/local/portrait/AI and unknown metadata");
    const auto history = applied["history"].toObject();
    require(history["steps"].toArray().size() == 2 && history["cursor"].toInt() == 1,
            "shared preset apply records one history step after baseline");
    auto invalid = preset;
    invalid["version"] = 2;
    require(!EditPresets::save(path, invalid, &error) && read(path) == saved, "invalid save cannot overwrite valid preset");
    invalid = preset; invalid["unexpected"] = true;
    require(!EditPresets::validate(invalid, &error), "reject unknown preset fields");
    invalid = preset;
    auto invalidEdits = edits; invalidEdits["ltExposure"] = 1; invalid["adjustments"] = invalidEdits;
    require(!EditPresets::validate(invalid, &error), "reject local-control injection");
    invalidEdits = edits; invalidEdits["exposure"] = 999; invalid["adjustments"] = invalidEdits;
    require(!EditPresets::validate(invalid, &error), "reject out-of-range controls");
    invalid = preset; auto invalidCurves = curves; invalidCurves[1] = QJsonArray{QJsonArray{0.5, 0.}, QJsonArray{0.5, 1.}}; invalid["curves"] = invalidCurves;
    require(!EditPresets::validate(invalid, &error), "reject non-increasing curve coordinates");
    invalid = preset; invalid["curves"] = QJsonArray{curves[0], curves[1], curves[2]};
    require(!EditPresets::validate(invalid, &error), "reject wrong curve channel count");
    require(EditPresets::capture("bad\nname", source, &error).isEmpty(), "reject control characters in name");
    const QString oversized = temporary.filePath("large.pmpreset");
    QFile file(oversized);
    require(file.open(QIODevice::WriteOnly) && file.write(QByteArray(EditPresets::kMaxBytes + 1, ' ')) > 0, "write oversized preset");
    file.close();
    require(EditPresets::load(oversized, &error).isEmpty() && !error.isEmpty(), "reject oversized files before parsing");
    const QString badJson = temporary.filePath("invalid.pmpreset");
    file.setFileName(badJson);
    require(file.open(QIODevice::WriteOnly) && file.write("not json") > 0, "write malformed preset"); file.close();
    require(EditPresets::load(badJson, &error).isEmpty(), "reject malformed JSON");
    PresetPanel panel;
    panel.setPhoto(target);
    panel.show();
    auto *list = panel.findChild<QListWidget *>("presetList");
    auto *apply = panel.findChild<QPushButton *>("presetApply");
    auto *save = panel.findChild<QPushButton *>("presetSave");
    auto *remove = panel.findChild<QPushButton *>("presetDelete");
    require(list && apply && save && remove && list->count() == 1, "native preset panel lists saved library");
    list->setCurrentRow(0);
    QSignalSpy appliedSignal(&panel, &PresetPanel::photoApplied);
    QTest::mouseClick(apply, Qt::LeftButton);
    require(appliedSignal.size() == 1 && appliedSignal[0][0].toJsonObject()["params"].toObject()["skinSmooth"].toInt() == 17, "panel applies via shared validated photo API");
    QTimer::singleShot(0, &panel, [] {
        auto *dialog = qobject_cast<QInputDialog *>(QApplication::activeModalWidget());
        require(dialog != nullptr, "save button presents name dialog");
        dialog->setTextValue(QStringLiteral("测试保存")); dialog->accept();
    });
    QTest::mouseClick(save, Qt::LeftButton);
    require(list->count() == 2 && list->currentItem()->text() == QStringLiteral("测试保存"), "save-current UI creates and selects a preset");
    QTimer::singleShot(0, &panel, [] {
        auto *dialog = qobject_cast<QMessageBox *>(QApplication::activeModalWidget());
        require(dialog != nullptr, "delete confirms selected preset");
        require(dialog->button(QMessageBox::Yes) != nullptr, "delete confirmation offers Yes action");
        dialog->button(QMessageBox::Yes)->click();
    });
    QTest::mouseClick(remove, Qt::LeftButton);
    require(list->count() == 1 && EditPresets::load(path, &error) == preset, "delete affects selected library entry only");
    panel.setPhoto({});
    require(!save->isEnabled() && !apply->isEnabled(), "empty editor cannot capture or apply stale photo");
    std::puts("QT_PRESETS_PASS: shared v1 schema, atomic save, curves, unknown/local/AI/crop preservation, hostile files, native save/apply/delete UI");
}
