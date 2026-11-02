#include "Presets.h"
#include "EditRequest.h"

#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QJsonDocument>
#include <QSaveFile>

namespace {
bool fail(QString *error, const QString &message) {
    if (error) *error = message;
    return false;
}

QJsonObject request(const QJsonObject &value, QString *error) {
    return nativeEdit(pm_edit_preset_json, value, error);
}
} // namespace

namespace EditPresets {
QString directory() { return QDir::home().filePath(QStringLiteral("PixelMaster/presets")); }

bool validate(const QJsonObject &preset, QString *error) {
    if (QJsonDocument(preset).toJson(QJsonDocument::Compact).size() > kMaxBytes)
        return fail(error, QStringLiteral("预设文件过大"));
    return !request({{"op", "validate"}, {"preset", preset}}, error).isEmpty();
}

QJsonObject capture(const QString &name, const QJsonObject &photo, QString *error) {
    const auto response = request({{"op", "capture"}, {"name", name}, {"photo", photo}}, error);
    const auto preset = response["preset"].toObject();
    if (preset.isEmpty() || !validate(preset, error)) return {};
    return preset;
}

QJsonObject apply(const QJsonObject &preset, const QJsonObject &photo, QString *error) {
    if (!validate(preset, error)) return {};
    return request({{"op", "apply"}, {"preset", preset}, {"photo", photo}}, error)["photo"].toObject();
}

QJsonObject load(const QString &path, QString *error) {
    if (error) error->clear();
    QFile file(path);
    if (!file.open(QIODevice::ReadOnly)) { fail(error, file.errorString()); return {}; }
    if (file.size() > kMaxBytes) { fail(error, QStringLiteral("预设文件过大")); return {}; }
    const auto bytes = file.read(kMaxBytes + 1);
    QJsonParseError parse;
    const auto doc = QJsonDocument::fromJson(bytes, &parse);
    if (bytes.size() > kMaxBytes || parse.error != QJsonParseError::NoError || !doc.isObject()) {
        fail(error, QStringLiteral("预设 JSON 无效或过大")); return {};
    }
    return validate(doc.object(), error) ? doc.object() : QJsonObject();
}

bool save(const QString &path, const QJsonObject &preset, QString *error) {
    if (!validate(preset, error)) return false;
    const auto bytes = QJsonDocument(preset).toJson(QJsonDocument::Indented);
    if (bytes.size() > kMaxBytes) return fail(error, QStringLiteral("预设文件过大"));
    if (!QDir().mkpath(QFileInfo(path).absolutePath())) return fail(error, QStringLiteral("无法创建预设目录"));
    QSaveFile file(path);
    if (!file.open(QIODevice::WriteOnly) || file.write(bytes) != bytes.size() || !file.commit())
        return fail(error, file.errorString());
    return true;
}
} // namespace EditPresets
