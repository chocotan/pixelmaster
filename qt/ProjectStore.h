#pragma once

#include <QDateTime>
#include <QHash>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QList>
#include <QString>
#include <QStringList>

struct ProjectSummary {
    QString path;
    QString name;
    int photoCount = 0;
    QDateTime modified;
    QString coverPath;
};

class ProjectStore {
public:
    static QList<ProjectSummary> listProjects();
    static QString create(const QString &name, QString *error = nullptr);
    static QString rename(const QString &path, const QString &newName, QString *error = nullptr);
    static bool remove(const QString &path, QString *error = nullptr);

    bool load(const QString &path, QString *error = nullptr);
    bool save(QString *error = nullptr);
    bool beginEdit(QString *error = nullptr);
    bool endEdit(QString *error = nullptr);
    bool flushHistory(QString *error = nullptr);
    bool isEditing() const { return editing_; }
    bool applyHistory(const QString &action, int step = -1, QString *error = nullptr);
    bool replacePhoto(int index, const QJsonObject &photo, QString *error = nullptr);
    QJsonObject photoObject(int index) const;
    QJsonDocument snapshot() const { return document_; }
    bool appendPhotos(const QStringList &paths, QString *error = nullptr);
    bool removePhoto(int index, QString *error = nullptr);
    void setCurrentIndex(int index);
    void setParam(int index, const QString &key, double value);
    void setObjectParam(int index, const QString &key, const QJsonObject &value);
    void setArrayParam(int index, const QString &key, const QJsonArray &value);
    void setHsl(int index, int sector, int component, double value);
    void setCurve(int index, int channel, const QJsonArray &points);

    bool isLoaded() const { return !path_.isEmpty(); }
    void clear();
    QString path() const { return path_; }
    void setPath(const QString &path) { path_ = path; }
    QString name() const;
    int photoCount() const;
    int currentIndex() const;
    QString photoPath(int index) const;
    QString photoName(int index) const;
    QJsonObject photoParams(int index) const;

private:
    QJsonArray photos() const;
    void setPhotos(const QJsonArray &photos);
    void rememberEdit(int index);
    void writePhoto(int index, const QJsonObject &photo);

    QString path_;
    QJsonDocument document_;
    QHash<int, QJsonObject> editBefore_;
    bool editing_ = false;
};
