#include "GalleryPanel.h"

#include "ProjectStore.h"
#include "pm_engine.h"

#include <QBuffer>
#include <QFileInfo>
#include <QFutureWatcher>
#include <QImageReader>
#include <QLabel>
#include <QListWidgetItem>
#include <QPixmap>
#include <QPushButton>
#include <QVBoxLayout>
#include <QtConcurrent>

namespace {
QImage projectCover(const QString &path) {
    if (path.isEmpty()) return {};
    const QByteArray native = QFileInfo(path).absoluteFilePath().toUtf8();
    PmBytes *bytes = pm_thumbnail_jpeg(native.constData(), 256);
    if (bytes == nullptr) return {};
    QByteArray encoded(reinterpret_cast<const char *>(bytes->data),
                       static_cast<qsizetype>(bytes->len));
    pm_bytes_free(bytes);
    QBuffer buffer(&encoded);
    buffer.open(QIODevice::ReadOnly);
    QImageReader reader(&buffer, "JPG");
    reader.setAutoTransform(true);
    return reader.read();
}
} // namespace

GalleryPanel::GalleryPanel(QWidget *parent) : QWidget(parent) {
    setFixedWidth(240);
    auto *layout = new QVBoxLayout(this);
    layout->setContentsMargins(6, 6, 6, 6);
    auto *header = new QHBoxLayout;
    auto *title = new QLabel(tr("工程"), this);
    title->setStyleSheet(QStringLiteral("font-size:16px;font-weight:600;"));
    auto *create = new QPushButton(tr("新建"), this);
    header->addWidget(title);
    header->addStretch();
    header->addWidget(create);
    layout->addLayout(header);

    projects_ = new QListWidget(this);
    projects_->setIconSize(QSize(64, 48));
    projects_->setSpacing(4);
    layout->addWidget(projects_);
    connect(create, &QPushButton::clicked, this, &GalleryPanel::newProjectRequested);
    connect(projects_, &QListWidget::itemActivated, this, [this](QListWidgetItem *item) {
        emit projectActivated(item->data(Qt::UserRole).toString());
    });
    refresh();
}

void GalleryPanel::refresh() {
    projects_->clear();
    const QList<ProjectSummary> projects = ProjectStore::listProjects();
    for (int index = 0; index < projects.size(); ++index) {
        const ProjectSummary &project = projects[index];
        auto *item = new QListWidgetItem(
            QIcon::fromTheme(QStringLiteral("folder-pictures")),
            tr("%1\n%2 张").arg(project.name).arg(project.photoCount), projects_);
        item->setData(Qt::UserRole, project.path);
        item->setToolTip(project.path);
        if (!project.coverPath.isEmpty()) {
            auto *watcher = new QFutureWatcher<QImage>(this);
            connect(watcher, &QFutureWatcher<QImage>::finished, this,
                    [this, watcher, index, path = project.path] {
                        const QImage image = watcher->result();
                        watcher->deleteLater();
                        if (index < projects_->count() &&
                            projects_->item(index)->data(Qt::UserRole).toString() == path &&
                            !image.isNull())
                            projects_->item(index)->setIcon(QIcon(QPixmap::fromImage(image)));
                    });
            watcher->setFuture(QtConcurrent::run(projectCover, project.coverPath));
        }
    }
}

void GalleryPanel::selectProject(const QString &path) {
    for (int row = 0; row < projects_->count(); ++row) {
        if (projects_->item(row)->data(Qt::UserRole).toString() == path) {
            projects_->setCurrentRow(row);
            return;
        }
    }
}
