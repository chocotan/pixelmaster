#pragma once
#include "pm_edit.h"
#include <QJsonDocument>
#include <QJsonObject>

inline QJsonObject nativeEdit(PmBytes *(*operation)(const char *),
                              const QJsonObject &request, QString *error = nullptr) {
    if (error) error->clear();
    const QByteArray json = QJsonDocument(request).toJson(QJsonDocument::Compact);
    PmBytes *bytes = operation(json.constData());
    if (!bytes) {
        if (error) *error = QStringLiteral("引擎编辑操作失败");
        return {};
    }
    const QByteArray result(reinterpret_cast<const char *>(bytes->data), qsizetype(bytes->len));
    pm_bytes_free(bytes);
    QJsonParseError parse;
    const auto document = QJsonDocument::fromJson(result, &parse);
    const auto response = document.object();
    if (parse.error != QJsonParseError::NoError || !response["ok"].toBool()) {
        if (error) *error = response["error"].toString(QStringLiteral("引擎编辑响应无效"));
        return {};
    }
    return response;
}
