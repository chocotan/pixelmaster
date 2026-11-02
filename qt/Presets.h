#pragma once

#include <QJsonObject>
#include <QString>

// Shared Rust EditPreset validates and applies the GPUI-compatible version 1 format.
namespace EditPresets {
constexpr qint64 kMaxBytes = 256 * 1024;
QString directory();
QJsonObject capture(const QString &name, const QJsonObject &photo, QString *error = nullptr);
bool validate(const QJsonObject &preset, QString *error = nullptr);
QJsonObject apply(const QJsonObject &preset, const QJsonObject &photo, QString *error = nullptr);
QJsonObject load(const QString &path, QString *error = nullptr);
bool save(const QString &path, const QJsonObject &preset, QString *error = nullptr);
}
