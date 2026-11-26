#include "GalleryPanel.h"

#include "Theme.h"

#include "pm_engine.h"

#include <QBuffer>
#include <cstdio>
#include <QComboBox>
#include <QDragEnterEvent>
#include <QDropEvent>
#include <QEvent>
#include <QFileInfo>
#include <QFrame>
#include <QFutureWatcher>
#include <QGridLayout>
#include <QHBoxLayout>
#include <QImageReader>
#include <QLabel>
#include <QLineEdit>
#include <QMimeData>
#include <QMouseEvent>
#include <QPainter>
#include <QPainterPath>
#include <QPointer>
#include <QPushButton>
#include <QResizeEvent>
#include <QScrollArea>
#include <QSignalBlocker>
#include <QStyle>
#include <QToolButton>
#include <QUrl>
#include <QVBoxLayout>
#include <QtConcurrent>

#include <algorithm>

namespace {
QImage thumbnail(const QString &path, int edge) {
    if (path.isEmpty()) return {};
    const QByteArray native = QFileInfo(path).absoluteFilePath().toUtf8();
    PmBytes *bytes = pm_thumbnail_jpeg(native.constData(), edge);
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

// Cover-fit thumbnail with the card's rounded top corners.
class ThumbLabel final : public QLabel {
public:
    explicit ThumbLabel(QWidget *parent = nullptr) : QLabel(parent) {
        setObjectName(QStringLiteral("cardThumb"));
        setMinimumHeight(110);
        setSizePolicy(QSizePolicy::Expanding, QSizePolicy::Expanding);
        setScaledContents(false);
    }
    void setActionMode(bool isAction, const QString &caption = {}) {
        actionMode_ = isAction;
        caption_ = caption;
        update();
    }
    bool hasHeightForWidth() const override { return true; }
    int heightForWidth(int width) const override { return width * 3 / 4; }

protected:
    void paintEvent(QPaintEvent *) override {
        QPainter painter(this);
        painter.setRenderHint(QPainter::Antialiasing);
        QPainterPath clip;
        const QRectF bounds = rect();
        clip.addRoundedRect(bounds, 6, 6);
        // Square off the bottom corners so the info row joins cleanly.
        QPainterPath bottom;
        bottom.addRect(QRectF(bounds.left(), bounds.top() + 6,
                              bounds.width(), bounds.height() - 6));
        clip = clip.united(bottom);
        painter.setClipPath(clip);
        if (actionMode_) {
            QLinearGradient bg(bounds.topLeft(), bounds.bottomRight());
            bg.setColorAt(0.0, QColor(0x1D, 0x22, 0x2D));
            bg.setColorAt(1.0, QColor(0x14, 0x17, 0x1F));
            painter.fillRect(bounds, bg);

            const QPointF center(bounds.center().x(), bounds.center().y() - 8.0);
            painter.setPen(QPen(QColor(0x3B, 0x82, 0xF6, 180), 1.6, Qt::DashLine));
            painter.setBrush(QColor(0x3B, 0x82, 0xF6, 28));
            painter.drawEllipse(center, 20.0, 20.0);

            painter.setPen(QPen(QColor(0x60, 0xA5, 0xFA), 2.2, Qt::SolidLine, Qt::RoundCap));
            painter.drawLine(QPointF(center.x() - 8.0, center.y()),
                             QPointF(center.x() + 8.0, center.y()));
            painter.drawLine(QPointF(center.x(), center.y() - 8.0),
                             QPointF(center.x(), center.y() + 8.0));

            QFont f = font();
            f.setPixelSize(11);
            f.setWeight(QFont::DemiBold);
            painter.setFont(f);
            painter.setPen(QColor(0x93, 0xC5, 0xFD));
            painter.drawText(QRectF(bounds.left() + 6.0, center.y() + 24.0, bounds.width() - 12.0, 18.0),
                             Qt::AlignHCenter | Qt::AlignVCenter,
                             caption_.isEmpty() ? QObject::tr("点击新建或添加") : caption_);
            return;
        }
        if (pixmap().isNull()) {
            QLinearGradient bg(bounds.topLeft(), bounds.bottomRight());
            bg.setColorAt(0.0, QColor(0x1E, 0x1E, 0x25));
            bg.setColorAt(1.0, QColor(0x15, 0x15, 0x1A));
            painter.fillRect(bounds, bg);

            const QPointF center(bounds.center().x(), bounds.center().y() - 8.0);
            const QRectF iconRect(center.x() - 18.0, center.y() - 13.0, 36.0, 26.0);
            painter.setPen(QPen(QColor(0x4E, 0x4E, 0x5C), 1.5));
            painter.setBrush(QColor(0x22, 0x22, 0x2A));
            painter.drawRoundedRect(iconRect, 4.0, 4.0);
            painter.setBrush(Qt::NoBrush);
            painter.drawEllipse(QPointF(iconRect.right() - 9.5, iconRect.top() + 8.0), 3.0, 3.0);
            QPainterPath mountain;
            mountain.moveTo(iconRect.left() + 5.0, iconRect.bottom() - 5.0);
            mountain.lineTo(iconRect.left() + 13.5, iconRect.top() + 12.0);
            mountain.lineTo(iconRect.left() + 20.5, iconRect.bottom() - 8.0);
            mountain.lineTo(iconRect.left() + 25.5, iconRect.top() + 14.5);
            mountain.lineTo(iconRect.right() - 5.0, iconRect.bottom() - 5.0);
            painter.setPen(QPen(QColor(0x64, 0x64, 0x74), 1.5, Qt::SolidLine, Qt::RoundCap, Qt::RoundJoin));
            painter.drawPath(mountain);

            QFont f = font();
            f.setPixelSize(11);
            f.setWeight(QFont::Medium);
            painter.setFont(f);
            painter.setPen(QColor(0x78, 0x78, 0x88));
            painter.drawText(QRectF(bounds.left(), center.y() + 18.0, bounds.width(), 18.0),
                             Qt::AlignHCenter | Qt::AlignVCenter,
                             caption_.isEmpty() ? QObject::tr("空图库 · 点击添加照片") : caption_);
            return;
        }
        painter.fillRect(rect(), QColor(Theme::Colors::kSurface2));
        const QPixmap scaled = pixmap().scaled(
            size() * devicePixelRatioF(), Qt::KeepAspectRatioByExpanding,
            Qt::SmoothTransformation);
        painter.setRenderHint(QPainter::SmoothPixmapTransform);
        painter.drawPixmap((width() - scaled.width() / devicePixelRatioF()) / 2,
                           (height() - scaled.height() / devicePixelRatioF()) / 2,
                           scaled);
    }

private:
    bool actionMode_ = false;
    QString caption_;
};

// Clickable card frame (photos and projects share the chrome).
class Card final : public QFrame {
public:
    Card(QWidget *parent = nullptr) : QFrame(parent) {
        setObjectName(QStringLiteral("photoCard"));
        setCursor(Qt::PointingHandCursor);
        auto *layout = new QVBoxLayout(this);
        layout->setContentsMargins(0, 0, 0, 0);
        layout->setSpacing(0);
        thumb_ = new ThumbLabel(this);
        layout->addWidget(thumb_, 1);
        info_ = new QHBoxLayout;
        info_->setContentsMargins(10, 8, 10, 8);
        info_->setSpacing(6);
        layout->addLayout(info_);
    }
    ThumbLabel *thumb() const { return thumb_; }
    QHBoxLayout *info() const { return info_; }
    std::function<void()> onClick;

protected:
    void mouseReleaseEvent(QMouseEvent *event) override {
        if (event->button() == Qt::LeftButton && rect().contains(event->pos()) &&
            onClick)
            onClick();
        QFrame::mouseReleaseEvent(event);
    }

private:
    ThumbLabel *thumb_ = nullptr;
    QHBoxLayout *info_ = nullptr;
};
} // namespace

GalleryPanel::GalleryPanel(QWidget *parent) : QWidget(parent) {
    setObjectName(QStringLiteral("libraryView"));
    setAcceptDrops(true);
    auto *layout = new QVBoxLayout(this);
    layout->setContentsMargins(0, 0, 0, 0);
    layout->setSpacing(0);

    auto *toolbar = new QWidget(this);
    toolbar->setObjectName(QStringLiteral("libraryToolbar"));
    toolbar->setFixedHeight(48);
    auto *bar = new QHBoxLayout(toolbar);
    bar->setContentsMargins(18, 0, 18, 0);
    bar->setSpacing(8);

    backToAllButton_ = new QPushButton(tr("← 全部图库"), toolbar);
    backToAllButton_->setObjectName(QStringLiteral("actionButton"));
    backToAllButton_->setCursor(Qt::PointingHandCursor);
    backToAllButton_->setFixedHeight(28);
    backToAllButton_->setToolTip(tr("返回全部图库/文件夹总览"));
    backToAllButton_->setVisible(false);
    connect(backToAllButton_, &QPushButton::clicked, this,
            &GalleryPanel::showAllProjectsRequested);
    bar->addWidget(backToAllButton_);

    title_ = new QLabel(tr("全部图库 / 文件夹"), toolbar);
    title_->setObjectName(QStringLiteral("libraryTitle"));
    bar->addWidget(title_);

    renameCurrentButton_ = new QPushButton(tr("重命名"), toolbar);
    renameCurrentButton_->setObjectName(QStringLiteral("quietButton"));
    renameCurrentButton_->setCursor(Qt::PointingHandCursor);
    renameCurrentButton_->setFixedHeight(26);
    renameCurrentButton_->setToolTip(tr("修改当前图库/项目/文件夹名称"));
    renameCurrentButton_->setVisible(false);
    connect(renameCurrentButton_, &QPushButton::clicked, this, [this] {
        if (photoMode()) emit renameProjectRequested(project_->path());
    });
    bar->addWidget(renameCurrentButton_);

    bar->addStretch();

    newFolderButton_ = new QPushButton(tr("＋ 新建图库/文件夹"), toolbar);
    newFolderButton_->setObjectName(QStringLiteral("actionButton"));
    newFolderButton_->setCursor(Qt::PointingHandCursor);
    newFolderButton_->setFixedHeight(30);
    newFolderButton_->setToolTip(tr("新建图库 / 项目 / 文件夹（三者等价）"));
    connect(newFolderButton_, &QPushButton::clicked, this,
            &GalleryPanel::newProjectRequested);
    bar->addWidget(newFolderButton_);

    importFolderButton_ = new QPushButton(tr("📁 导入文件夹"), toolbar);
    importFolderButton_->setObjectName(QStringLiteral("actionButton"));
    importFolderButton_->setCursor(Qt::PointingHandCursor);
    importFolderButton_->setFixedHeight(30);
    importFolderButton_->setToolTip(tr("选择本地文件夹，批量添加其中全部照片"));
    connect(importFolderButton_, &QPushButton::clicked, this, [this] {
        if (photoMode())
            emit importFolderRequested(project_->path());
        else
            emit importFolderAsProjectRequested();
    });
    bar->addWidget(importFolderButton_);

    addPhotosButton_ = new QPushButton(tr("＋ 添加照片"), toolbar);
    addPhotosButton_->setObjectName(QStringLiteral("exportButton"));
    addPhotosButton_->setCursor(Qt::PointingHandCursor);
    addPhotosButton_->setFixedHeight(30);
    addPhotosButton_->setToolTip(tr("选择一张或多张照片添加到图库"));
    connect(addPhotosButton_, &QPushButton::clicked, this, [this] {
        emit importPhotosRequested(photoMode() ? project_->path() : QString());
    });
    bar->addWidget(addPhotosButton_);

    search_ = new QLineEdit(toolbar);
    search_->setPlaceholderText(tr("搜索文件名"));
    search_->setFixedHeight(30);
    search_->setFixedWidth(180);
    search_->setClearButtonEnabled(true);
    bar->addWidget(search_);
    sort_ = new QComboBox(toolbar);
    sort_->setFixedHeight(30);
    bar->addWidget(sort_);
    layout->addWidget(toolbar);

    scroll_ = new QScrollArea(this);
    scroll_->setWidgetResizable(true);
    scroll_->setFrameShape(QFrame::NoFrame);
    gridHost_ = new QWidget;
    grid_ = new QGridLayout(gridHost_);
    grid_->setContentsMargins(18, 18, 18, 18);
    grid_->setSpacing(16);
    scroll_->setWidget(gridHost_);
    scroll_->viewport()->installEventFilter(this);
    layout->addWidget(scroll_, 1);

    auto *status = new QWidget(this);
    status->setObjectName(QStringLiteral("libraryStatus"));
    status->setFixedHeight(30);
    auto *statusLayout = new QHBoxLayout(status);
    statusLayout->setContentsMargins(18, 0, 18, 0);
    statusText_ = new QLabel(status);
    statusText_->setObjectName(QStringLiteral("libraryStatusText"));
    statusLayout->addWidget(statusText_);
    layout->addWidget(status);

    connect(search_, &QLineEdit::textChanged, this,
            [this](const QString &) { applyFilter(); });
    connect(sort_, &QComboBox::currentIndexChanged, this,
            [this](int) { rebuildCards(); });
    refresh();
}

void GalleryPanel::setProject(const ProjectStore *project) {
    // Non-owning: MainWindow owns ProjectStore and outlives this panel.
    project_ = project;
    refresh();
}

void GalleryPanel::selectProject(const QString &path) {
    for (int row = 0; row < projects_.size(); ++row) {
        if (projects_[row].path == path) return;
    }
}

bool GalleryPanel::eventFilter(QObject *watched, QEvent *event) {
    if (watched == scroll_->viewport() && event->type() == QEvent::Resize)
        relayoutGrid();
    return QWidget::eventFilter(watched, event);
}

void GalleryPanel::dragEnterEvent(QDragEnterEvent *event) {
    if (event->mimeData() != nullptr && event->mimeData()->hasUrls()) {
        event->acceptProposedAction();
        return;
    }
    QWidget::dragEnterEvent(event);
}

void GalleryPanel::dropEvent(QDropEvent *event) {
    if (event->mimeData() == nullptr || !event->mimeData()->hasUrls()) {
        QWidget::dropEvent(event);
        return;
    }
    QStringList paths;
    for (const QUrl &url : event->mimeData()->urls()) {
        if (url.isLocalFile()) paths.append(url.toLocalFile());
    }
    if (!paths.isEmpty()) {
        event->acceptProposedAction();
        emit droppedPaths(paths);
    }
}

int GalleryPanel::columns() const {
    const int width = scroll_->viewport()->width() - 36; // grid padding
    return qBound(2, (width + 16) / 171, 4); // min 155px card + 16px gap
}

void GalleryPanel::applyFilter() {
    const QString needle = search_->text().trimmed();
    for (QWidget *card : cards_) {
        if (card->property("alwaysVisible").toBool()) {
            card->setHidden(!needle.isEmpty());
            continue;
        }
        const QString haystack = card->property("cardText").toString();
        card->setHidden(!needle.isEmpty() &&
                        !haystack.contains(needle, Qt::CaseInsensitive));
    }
    relayoutGrid();
}

void GalleryPanel::rebuildCards() {
    ++generation_;
    for (QWidget *card : cards_) card->deleteLater();
    cards_.clear();

    const bool photos = photoMode();
    backToAllButton_->setVisible(photos);
    renameCurrentButton_->setVisible(photos);
    title_->setText(photos ? tr("📁 %1").arg(project_->name())
                           : tr("全部图库 / 文件夹"));
    importFolderButton_->setText(photos ? tr("📁 导入文件夹照片")
                                        : tr("📁 从文件夹创建图库"));
    search_->setPlaceholderText(photos ? tr("搜索照片文件名")
                                       : tr("搜索图库/项目/文件夹"));
    {
        const QSignalBlocker blocker(sort_);
        sort_->clear();
        if (photos)
            sort_->addItems({tr("导入顺序"), tr("文件名")});
        else
            sort_->addItems({tr("修改时间"), tr("名称")});
    }

    if (photos) {
        // Action card: Add photos directly to this gallery folder.
        {
            auto *addCard = new Card(gridHost_);
            addCard->setProperty("alwaysVisible", true);
            addCard->thumb()->setActionMode(true, tr("添加照片 / 导入文件夹"));
            addCard->setToolTip(tr("点击选择照片添加到当前图库，也可直接拖入照片或文件夹"));
            auto *addTitle = new QLabel(tr("＋ 添加照片到此图库"), addCard);
            addTitle->setObjectName(QStringLiteral("cardName"));
            auto *folderBtn = new QToolButton(addCard);
            folderBtn->setObjectName(QStringLiteral("cardDelete"));
            folderBtn->setText(tr("导入文件夹"));
            folderBtn->setCursor(Qt::PointingHandCursor);
            addCard->info()->addWidget(addTitle, 1);
            addCard->info()->addWidget(folderBtn);
            const QString currentPath = project_->path();
            addCard->onClick = [this, currentPath] {
                emit importPhotosRequested(currentPath);
            };
            connect(folderBtn, &QToolButton::clicked, this, [this, currentPath] {
                emit importFolderRequested(currentPath);
            });
            cards_.append(addCard);
        }

        const int count = project_->photoCount();
        photoOrder_.resize(count);
        for (int index = 0; index < count; ++index) photoOrder_[index] = index;
        if (sort_->currentIndex() == 1) {
            std::sort(photoOrder_.begin(), photoOrder_.end(),
                      [this](int a, int b) {
                          return project_->photoName(a).compare(
                                     project_->photoName(b),
                                     Qt::CaseInsensitive) < 0;
                      });
        }
        selectedPhoto_ = project_->currentIndex();
        const int generation = generation_;
        for (const int index : photoOrder_) {
            const QString path = project_->photoPath(index);
            const QString name = project_->photoName(index);
            auto *card = new Card(gridHost_);
            card->setProperty("cardText", name);
            card->setProperty("selected", index == selectedPhoto_);
            card->setToolTip(path);
            auto *nameLabel = new QLabel(name, card);
            nameLabel->setObjectName(QStringLiteral("cardName"));
            nameLabel->setSizePolicy(QSizePolicy::Expanding,
                                     QSizePolicy::Preferred);
            auto *format = new QLabel(
                QFileInfo(name).suffix().toUpper(), card);
            format->setObjectName(QStringLiteral("cardMeta"));
            auto *removeBtn = new QToolButton(card);
            removeBtn->setObjectName(QStringLiteral("cardDelete"));
            removeBtn->setText(tr("移除"));
            removeBtn->setToolTip(tr("从当前图库移除引用（不删除硬盘原片）"));
            removeBtn->setCursor(Qt::PointingHandCursor);
            card->info()->addWidget(nameLabel, 1);
            card->info()->addWidget(format);
            card->info()->addWidget(removeBtn);
            card->onClick = [this, index] { emit photoActivated(index); };
            connect(removeBtn, &QToolButton::clicked, this, [this, index] {
                emit removePhotoRequested(index);
            });
            cards_.append(card);
            auto *watcher = new QFutureWatcher<QImage>(this);
            const QPointer<Card> target(card);
            connect(watcher, &QFutureWatcher<QImage>::finished, this,
                    [this, watcher, target, generation] {
                        const QImage image = watcher->result();
                        watcher->deleteLater();
                        if (generation == generation_ && target &&
                            !image.isNull())
                            target->thumb()->setPixmap(
                                QPixmap::fromImage(image));
                    });
            watcher->setFuture(QtConcurrent::run(thumbnail, path, 480));
        }
        statusText_->setText(
            count == 0
                ? tr("当前图库“%1”暂无照片 · 点击上方“＋ 添加照片”、“📁 导入文件夹照片”或直接拖入照片")
                      .arg(project_->name())
                : tr("当前图库“%1” · 共 %2 张照片 · 点击任意照片进入精修（原片保持在原位置）")
                      .arg(project_->name())
                      .arg(count));
    } else {
        // Action card: Create new Gallery / Project / Folder.
        {
            auto *newCard = new Card(gridHost_);
            newCard->setProperty("alwaysVisible", true);
            newCard->thumb()->setActionMode(true, tr("新建图库 / 项目 / 文件夹"));
            newCard->setToolTip(tr("创建新的图库/项目/文件夹（三者等价），或从本地文件夹直接导入"));
            auto *newTitle = new QLabel(tr("＋ 新建图库 / 文件夹"), newCard);
            newTitle->setObjectName(QStringLiteral("cardName"));
            auto *fromDirBtn = new QToolButton(newCard);
            fromDirBtn->setObjectName(QStringLiteral("cardDelete"));
            fromDirBtn->setText(tr("导入文件夹"));
            fromDirBtn->setToolTip(tr("选择本地文件夹，自动同名创建图库并导入照片"));
            fromDirBtn->setCursor(Qt::PointingHandCursor);
            newCard->info()->addWidget(newTitle, 1);
            newCard->info()->addWidget(fromDirBtn);
            newCard->onClick = [this] { emit newProjectRequested(); };
            connect(fromDirBtn, &QToolButton::clicked, this,
                    &GalleryPanel::importFolderAsProjectRequested);
            cards_.append(newCard);
        }

        projects_ = ProjectStore::listProjects();
        if (sort_->currentIndex() == 1) {
            std::sort(projects_.begin(), projects_.end(),
                      [](const ProjectSummary &a, const ProjectSummary &b) {
                          return a.name.compare(b.name, Qt::CaseInsensitive) < 0;
                      });
        }
        const int generation = generation_;
        for (const ProjectSummary &project : projects_) {
            auto *card = new Card(gridHost_);
            card->setProperty("cardText", project.name);
            card->setToolTip(project.path);
            auto *nameLabel = new QLabel(project.name, card);
            nameLabel->setObjectName(QStringLiteral("cardName"));
            nameLabel->setSizePolicy(QSizePolicy::Expanding,
                                     QSizePolicy::Preferred);
            auto *countLabel =
                new QLabel(tr("%1 张").arg(project.photoCount), card);
            countLabel->setObjectName(QStringLiteral("cardMeta"));

            auto *addBtn = new QToolButton(card);
            addBtn->setObjectName(QStringLiteral("cardDelete"));
            addBtn->setText(tr("＋加图"));
            addBtn->setToolTip(tr("向该图库/文件夹添加照片"));
            addBtn->setCursor(Qt::PointingHandCursor);

            auto *renameBtn = new QToolButton(card);
            renameBtn->setObjectName(QStringLiteral("cardDelete"));
            renameBtn->setText(tr("改名"));
            renameBtn->setToolTip(tr("重命名该图库/项目/文件夹"));
            renameBtn->setCursor(Qt::PointingHandCursor);

            auto *remove = new QToolButton(card);
            remove->setObjectName(QStringLiteral("cardDelete"));
            remove->setText(tr("删除"));
            remove->setToolTip(tr("只删除图库工程文件，不删除原始照片"));
            remove->setCursor(Qt::PointingHandCursor);

            card->info()->addWidget(nameLabel, 1);
            card->info()->addWidget(countLabel);
            card->info()->addWidget(addBtn);
            card->info()->addWidget(renameBtn);
            card->info()->addWidget(remove);
            card->onClick = [this, path = project.path] {
                emit projectActivated(path);
            };
            connect(addBtn, &QToolButton::clicked, this,
                    [this, path = project.path] {
                        emit importPhotosRequested(path);
                    });
            connect(renameBtn, &QToolButton::clicked, this,
                    [this, path = project.path] {
                        emit renameProjectRequested(path);
                    });
            connect(remove, &QToolButton::clicked, this,
                    [this, path = project.path] {
                        emit deleteProjectRequested(path);
                    });
            cards_.append(card);
            if (!project.coverPath.isEmpty()) {
                auto *watcher = new QFutureWatcher<QImage>(this);
                const QPointer<Card> target(card);
                connect(watcher, &QFutureWatcher<QImage>::finished, this,
                        [this, watcher, target, generation] {
                            const QImage image = watcher->result();
                            watcher->deleteLater();
                            if (generation == generation_ && target &&
                                !image.isNull())
                                target->thumb()->setPixmap(
                                    QPixmap::fromImage(image));
                        });
                watcher->setFuture(
                    QtConcurrent::run(thumbnail, project.coverPath, 480));
            }
        }
        statusText_->setText(
            projects_.isEmpty()
                ? tr("暂无图库/文件夹 · 点击“＋ 新建图库/文件夹”或直接拖入照片/文件夹开始")
                : tr("共 %1 个图库/项目/文件夹 · 点击卡片查看照片，点击“＋加图”直接导入照片")
                      .arg(projects_.size()));
    }
    applyFilter();
}

void GalleryPanel::relayoutGrid() {
    while (grid_->count() > 0) grid_->takeAt(0);
    const int cols = columns();
    // Fixed card metrics: QGridLayout gives lone cards the full row width
    // otherwise (empty stretched columns are not reliably reserved).
    const int cardWidth =
        (scroll_->viewport()->width() - 36 - 16 * (cols - 1)) / cols;
    const int cardHeight = cardWidth * 3 / 4 + 38;
    int row = 0, col = 0;
    for (QWidget *card : cards_) {
        if (card->isHidden()) continue;
        card->setFixedSize(cardWidth, cardHeight);
        grid_->addWidget(card, row, col);
        if (++col == cols) {
            col = 0;
            ++row;
        }
    }
    grid_->setColumnStretch(cols, 1);
    grid_->setRowStretch(row + 1, 1);
}

void GalleryPanel::refresh() { rebuildCards(); }
