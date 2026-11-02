#include "ProjectStore.h"

#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QJsonArray>
#include <QJsonParseError>
#include <QRegularExpression>
#include <QSaveFile>

namespace {
QString projectRoot() {
    const QString root = QDir::home().filePath(QStringLiteral("PixelMaster"));
    QDir().mkpath(root);
    return root;
}

bool validProject(const QJsonDocument &document) {
    if (!document.isObject()) return false;
    const QJsonObject root = document.object();
    const int version = root.value(QStringLiteral("version")).toInt(-1);
    return (version == 1 || version == 2) && root.value(QStringLiteral("photos")).isArray();
}

QJsonDocument readProject(const QString &path) {
    QFile file(path);
    if (!file.open(QIODevice::ReadOnly)) return {};
    QJsonParseError parseError;
    const QJsonDocument document = QJsonDocument::fromJson(file.readAll(), &parseError);
    return parseError.error == QJsonParseError::NoError && validProject(document)
               ? document
               : QJsonDocument();
}
} // namespace

QList<ProjectSummary> ProjectStore::listProjects() {
    QList<ProjectSummary> projects;
    const QDir root(projectRoot());
    for (const QFileInfo &file : root.entryInfoList({QStringLiteral("*.pmp")}, QDir::Files,
                                                    QDir::Time)) {
        const QJsonDocument document = readProject(file.absoluteFilePath());
        if (document.isNull()) continue;
        const QJsonArray photos = document.object().value(QStringLiteral("photos")).toArray();
        QString cover;
        if (!photos.isEmpty()) cover = photos.first().toObject().value(QStringLiteral("path")).toString();
        projects.append({file.absoluteFilePath(), file.completeBaseName(),
                         static_cast<int>(photos.size()), file.lastModified(), cover});
    }
    return projects;
}

QString ProjectStore::create(const QString &name, QString *error) {
    QString safe = name.trimmed();
    safe.replace(QRegularExpression(QStringLiteral(R"([\\/:*?"<>|])")), QStringLiteral("_"));
    if (safe.isEmpty()) safe = QStringLiteral("未命名工程");
    const QDir root(projectRoot());
    QString path = root.filePath(safe + QStringLiteral(".pmp"));
    for (int suffix = 2; QFileInfo::exists(path); ++suffix)
        path = root.filePath(QStringLiteral("%1-%2.pmp").arg(safe).arg(suffix));

    QJsonObject project;
    project.insert(QStringLiteral("version"), 2);
    project.insert(QStringLiteral("current"), -1);
    project.insert(QStringLiteral("photos"), QJsonArray());
    QSaveFile file(path);
    if (!file.open(QIODevice::WriteOnly) ||
        file.write(QJsonDocument(project).toJson(QJsonDocument::Indented)) < 0 || !file.commit()) {
        if (error) *error = file.errorString();
        return {};
    }
    return path;
}

bool ProjectStore::remove(const QString &path, QString *error) {
    const QFileInfo file(path);
    const QString root = QFileInfo(projectRoot()).canonicalFilePath();
    const QString parent = file.dir().canonicalPath();
    if (file.suffix().compare(QStringLiteral("pmp"), Qt::CaseInsensitive) != 0 ||
        root.isEmpty() || parent != root) {
        if (error) *error = QStringLiteral("只能删除 ~/PixelMaster 内的 .pmp 工程文件");
        return false;
    }
    if (!QFile::remove(file.absoluteFilePath())) {
        if (error) *error = QStringLiteral("无法删除工程文件");
        return false;
    }
    return true;
}

bool ProjectStore::load(const QString &path, QString *error) {
    const QJsonDocument document = readProject(path);
    if (document.isNull()) {
        if (error) *error = QStringLiteral("工程文件损坏或版本不受支持");
        return false;
    }
    path_ = QFileInfo(path).absoluteFilePath();
    document_ = document;
    return true;
}

bool ProjectStore::save(QString *error) const {
    if (!isLoaded()) return false;
    QSaveFile file(path_);
    if (!file.open(QIODevice::WriteOnly) ||
        file.write(document_.toJson(QJsonDocument::Indented)) < 0 || !file.commit()) {
        if (error) *error = file.errorString();
        return false;
    }
    return true;
}

bool ProjectStore::appendPhotos(const QStringList &paths, QString *error) {
    QJsonArray items = photos();
    QStringList existing;
    for (const QJsonValue &value : items)
        existing.append(QFileInfo(value.toObject().value(QStringLiteral("path")).toString()).absoluteFilePath());
    for (const QString &path : paths) {
        const QString absolute = QFileInfo(path).absoluteFilePath();
        if (absolute.isEmpty() || existing.contains(absolute)) continue;
        QJsonObject photo;
        photo.insert(QStringLiteral("path"), absolute);
        photo.insert(QStringLiteral("params"), QJsonObject());
        photo.insert(QStringLiteral("curves"), QJsonArray());
        items.append(photo);
        existing.append(absolute);
    }
    setPhotos(items);
    setCurrentIndex(items.isEmpty() ? -1 : items.size() - 1);
    return save(error);
}

void ProjectStore::setCurrentIndex(int index) {
    QJsonObject root = document_.object();
    root.insert(QStringLiteral("current"), index);
    document_.setObject(root);
}

void ProjectStore::setParam(int index, const QString &key, double value) {
    QJsonArray items = photos();
    if (index < 0 || index >= items.size()) return;
    QJsonObject photo = items[index].toObject();
    QJsonObject params = photo.value(QStringLiteral("params")).toObject();
    params.insert(key, value);
    photo.insert(QStringLiteral("params"), params);
    items[index] = photo;
    setPhotos(items);
}

void ProjectStore::setObjectParam(int index, const QString &key,
                                  const QJsonObject &value) {
    QJsonArray items = photos();
    if (index < 0 || index >= items.size()) return;
    QJsonObject photo = items[index].toObject();
    QJsonObject params = photo.value(QStringLiteral("params")).toObject();
    params.insert(key, value);
    photo.insert(QStringLiteral("params"), params);
    items[index] = photo;
    setPhotos(items);
}

void ProjectStore::setHsl(int index, int sector, int component, double value) {
    if (sector < 0 || sector >= 8 || component < 0 || component >= 3) return;
    QJsonArray items = photos();
    if (index < 0 || index >= items.size()) return;
    QJsonObject photo = items[index].toObject();
    QJsonObject params = photo.value(QStringLiteral("params")).toObject();
    QJsonArray hsl = params.value(QStringLiteral("hsl")).toArray();
    while (hsl.size() < 8) hsl.append(QJsonArray({0.0, 0.0, 0.0}));
    QJsonArray row = hsl[sector].toArray();
    while (row.size() < 3) row.append(0.0);
    row[component] = value;
    hsl[sector] = row;
    params.insert(QStringLiteral("hsl"), hsl);
    photo.insert(QStringLiteral("params"), params);
    items[index] = photo;
    setPhotos(items);
}

void ProjectStore::setCurve(int index, int channel, const QJsonArray &points) {
    if (channel < 0 || channel >= 4) return;
    QJsonArray items = photos();
    if (index < 0 || index >= items.size()) return;
    QJsonObject photo = items[index].toObject();
    QJsonObject params = photo.value(QStringLiteral("params")).toObject();
    QJsonArray curves = params.value(QStringLiteral("curves")).toArray();
    while (curves.size() < 4) curves.append(QJsonArray());
    curves[channel] = points;
    params.insert(QStringLiteral("curves"), curves);
    photo.insert(QStringLiteral("params"), params);
    items[index] = photo;
    setPhotos(items);
}

void ProjectStore::clear() {
    path_.clear();
    document_ = QJsonDocument();
}

QString ProjectStore::name() const { return QFileInfo(path_).completeBaseName(); }
int ProjectStore::photoCount() const { return photos().size(); }
int ProjectStore::currentIndex() const {
    return document_.object().value(QStringLiteral("current")).toInt(-1);
}
QString ProjectStore::photoPath(int index) const {
    const QJsonArray items = photos();
    return index >= 0 && index < items.size()
               ? items[index].toObject().value(QStringLiteral("path")).toString()
               : QString();
}
QString ProjectStore::photoName(int index) const { return QFileInfo(photoPath(index)).fileName(); }
QJsonObject ProjectStore::photoParams(int index) const {
    const QJsonArray items = photos();
    return index >= 0 && index < items.size()
               ? items[index].toObject().value(QStringLiteral("params")).toObject()
               : QJsonObject();
}
QJsonArray ProjectStore::photos() const {
    return document_.object().value(QStringLiteral("photos")).toArray();
}
void ProjectStore::setPhotos(const QJsonArray &photos) {
    QJsonObject root = document_.object();
    root.insert(QStringLiteral("photos"), photos);
    document_.setObject(root);
}
