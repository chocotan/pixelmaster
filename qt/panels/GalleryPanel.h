#pragma once

#include <QListWidget>
#include <QWidget>

class GalleryPanel final : public QWidget {
    Q_OBJECT

public:
    explicit GalleryPanel(QWidget *parent = nullptr);
    void refresh();
    void selectProject(const QString &path);

signals:
    void projectActivated(const QString &path);
    void deleteProjectRequested(const QString &path);
    void newProjectRequested();

private:
    QListWidget *projects_ = nullptr;
};
