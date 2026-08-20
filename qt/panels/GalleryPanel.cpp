#include "GalleryPanel.h"

#include "ProjectStore.h"
#include "pm_engine.h"

#include <QBuffer>
#include <QFileInfo>
#include <QFutureWatcher>
#include <QImageReader>
#include <QLabel>
#include <QListWidgetItem>
#include <QPointer>
#include <QPixmap>
#include <QPushButton>
#include <QToolButton>
#include <QVBoxLayout>
#include <QtConcurrent>

namespace {
QImage projectCover(const QString &path) {
    if (path.isEmpty()) return {};
    const QByteArray native = QFileInfo(path).absoluteFilePath().toUtf8();
    PmBytes *bytes = pm_thumbnail_jpeg(native.constData(), 320);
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
    auto *layout = new QVBoxLayout(this);
    layout->setContentsMargins(24, 20, 24, 20);
    auto *header = new QHBoxLayout;
    auto *heading = new QVBoxLayout;
    auto *title = new QLabel(tr("工程管理"), this);
    title->setStyleSheet(QStringLiteral("font-size:24px;font-weight:650;"));
    auto *description = new QLabel(tr("打开已有工程，或创建一个新工程"), this);
    description->setStyleSheet(QStringLiteral("color:#6f7782;"));
    heading->addWidget(title);
    heading->addWidget(description);
    auto *create = new QPushButton(tr("新建工程"), this);
    create->setMinimumSize(110, 38);
    header->addLayout(heading);
    header->addStretch();
    header->addWidget(create);
    layout->addLayout(header);

    projects_ = new QListWidget(this);
    projects_->setSpacing(8);
    projects_->setSelectionMode(QAbstractItemView::NoSelection);
    projects_->setStyleSheet(QStringLiteral(
        "QListWidget{border:0;background:transparent;}"
        "QListWidget::item{border:1px solid #d5d9e0;background:#fff;}"));
    layout->addWidget(projects_);
    connect(create, &QPushButton::clicked, this, &GalleryPanel::newProjectRequested);
    refresh();
}

void GalleryPanel::refresh() {
    projects_->clear();
    const QList<ProjectSummary> projects = ProjectStore::listProjects();
    if (projects.isEmpty()) {
        auto *item = new QListWidgetItem(tr("暂无工程"), projects_);
        item->setFlags(Qt::NoItemFlags);
        item->setTextAlignment(Qt::AlignCenter);
        item->setSizeHint(QSize(0, 100));
        return;
    }
    for (int index = 0; index < projects.size(); ++index) {
        const ProjectSummary project = projects[index];
        auto *item = new QListWidgetItem(projects_);
        item->setData(Qt::UserRole, project.path);
        item->setSizeHint(QSize(0, 92));

        auto *row = new QWidget(projects_);
        auto *rowLayout = new QHBoxLayout(row);
        rowLayout->setContentsMargins(10, 8, 10, 8);
        auto *open = new QPushButton(
            tr("%1\n%2 张照片 · %3")
                .arg(project.name)
                .arg(project.photoCount)
                .arg(project.modified.toString(QStringLiteral("yyyy-MM-dd hh:mm"))),
            row);
        open->setIcon(QIcon::fromTheme(QStringLiteral("folder-pictures")));
        open->setIconSize(QSize(96, 64));
        open->setMinimumHeight(72);
        open->setFlat(true);
        open->setStyleSheet(QStringLiteral("text-align:left;font-size:14px;"));
        open->setToolTip(project.path);
        auto *remove = new QToolButton(row);
        remove->setText(tr("删除"));
        remove->setToolTip(tr("只删除工程文件，不删除原始照片"));
        remove->setStyleSheet(QStringLiteral("color:#b42318;padding:8px;"));
        rowLayout->addWidget(open, 1);
        rowLayout->addWidget(remove);
        projects_->setItemWidget(item, row);

        connect(open, &QPushButton::clicked, this,
                [this, path = project.path] { emit projectActivated(path); });
        connect(remove, &QToolButton::clicked, this,
                [this, path = project.path] { emit deleteProjectRequested(path); });

        if (!project.coverPath.isEmpty()) {
            auto *watcher = new QFutureWatcher<QImage>(this);
            const QPointer<QPushButton> target(open);
            connect(watcher, &QFutureWatcher<QImage>::finished, this,
                    [watcher, target] {
                        const QImage image = watcher->result();
                        watcher->deleteLater();
                        if (target && !image.isNull())
                            target->setIcon(QIcon(QPixmap::fromImage(image)));
                    });
            watcher->setFuture(QtConcurrent::run(projectCover, project.coverPath));
        }
    }
}

void GalleryPanel::selectProject(const QString &path) {
    for (int row = 0; row < projects_->count(); ++row) {
        if (projects_->item(row)->data(Qt::UserRole).toString() == path) {
            projects_->scrollToItem(projects_->item(row));
            return;
        }
    }
}
