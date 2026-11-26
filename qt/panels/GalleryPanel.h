#pragma once

#include <QWidget>

#include "ProjectStore.h"

class QComboBox;
class QDragEnterEvent;
class QDropEvent;
class QGridLayout;
class QLabel;
class QLineEdit;
class QPushButton;
class QScrollArea;
class ProjectStore;

// Library page mirroring the prototype: 48px toolbar (全部图库/文件夹 + actions +
// search + sort), a responsive card grid (min 155px cards, 16px gap, 18px padding)
// and a 30px status line. With a project loaded the cards are its real
// photos; without one they are the real project/folder list.
class GalleryPanel final : public QWidget {
    Q_OBJECT

public:
    explicit GalleryPanel(QWidget *parent = nullptr);
    // Non-null switches to photo mode; nullptr shows the project cards.
    void setProject(const ProjectStore *project);
    void refresh();
    void selectProject(const QString &path);
    bool photoMode() const { return project_ != nullptr && project_->isLoaded(); }

signals:
    void projectActivated(const QString &path);
    void deleteProjectRequested(const QString &path);
    void renameProjectRequested(const QString &path);
    void newProjectRequested();
    void importFolderAsProjectRequested();
    void importPhotosRequested(const QString &projectPath);
    void importFolderRequested(const QString &projectPath);
    void showAllProjectsRequested();
    void photoActivated(int index);
    void removePhotoRequested(int index);
    void droppedPaths(const QStringList &paths);

protected:
    bool eventFilter(QObject *watched, QEvent *event) override;
    void dragEnterEvent(QDragEnterEvent *event) override;
    void dropEvent(QDropEvent *event) override;

private:
    void rebuildCards();
    void relayoutGrid();
    void applyFilter();
    int columns() const;

    const ProjectStore *project_ = nullptr; // not owned; MainWindow member
    QPushButton *backToAllButton_ = nullptr;
    QLabel *title_ = nullptr;
    QPushButton *renameCurrentButton_ = nullptr;
    QPushButton *newFolderButton_ = nullptr;
    QPushButton *importFolderButton_ = nullptr;
    QPushButton *addPhotosButton_ = nullptr;
    QLineEdit *search_ = nullptr;
    QComboBox *sort_ = nullptr;
    QScrollArea *scroll_ = nullptr;
    QWidget *gridHost_ = nullptr;
    QGridLayout *grid_ = nullptr;
    QLabel *statusText_ = nullptr;
    QList<ProjectSummary> projects_;
    QVector<int> photoOrder_; // photo index in display order
    int selectedPhoto_ = -1;
    int generation_ = 0;
    QVector<QWidget *> cards_;
};
