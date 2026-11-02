#pragma once

#include <QListWidget>
#include <QWidget>

class ProjectStore;

class FilmstripPanel final : public QWidget {
    Q_OBJECT

public:
    explicit FilmstripPanel(QWidget *parent = nullptr);
    void setProject(const ProjectStore &project);
    void setSinglePhoto(const QString &path);
    void setCurrentIndex(int index);

signals:
    void photoActivated(int index);

private:
    QListWidget *thumbs_ = nullptr;
};
