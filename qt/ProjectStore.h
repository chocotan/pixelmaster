#pragma once

#include <QDateTime>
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
    static bool remove(const QString &path, QString *error = nullptr);

    bool load(const QString &path, QString *error = nullptr);
    bool save(QString *error = nullptr) const;
    bool appendPhotos(const QStringList &paths, QString *error = nullptr);
    void setCurrentIndex(int index);
    void setParam(int index, const QString &key, double value);
    void setObjectParam(int index, const QString &key, const QJsonObject &value);
    void setHsl(int index, int sector, int component, double value);
    void setCurve(int index, int channel, const QJsonArray &points);

    bool isLoaded() const { return !path_.isEmpty(); }
    void clear();
    QString path() const { return path_; }
    QString name() const;
    int photoCount() const;
    int currentIndex() const;
    QString photoPath(int index) const;
    QString photoName(int index) const;
    QJsonObject photoParams(int index) const;

private:
    QJsonArray photos() const;
    void setPhotos(const QJsonArray &photos);

    QString path_;
    QJsonDocument document_;
};
