#include "GalleryPanel.h"

#include "Theme.h"

#include "pm_engine.h"

#include <QBuffer>
#include <cstdio>
#include <QComboBox>
#include <QEvent>
#include <QFileInfo>
#include <QFrame>
#include <QFutureWatcher>
#include <QGridLayout>
#include <QHBoxLayout>
#include <QImageReader>
#include <QLabel>
#include <QLineEdit>
#include <QMouseEvent>
#include <QPainter>
#include <QPainterPath>
#include <QPointer>
#include <QResizeEvent>
#include <QScrollArea>
#include <QSignalBlocker>
#include <QStyle>
#include <QToolButton>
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
        painter.fillRect(rect(), QColor(Theme::Colors::kSurface2));
        if (pixmap().isNull()) return;
        const QPixmap scaled = pixmap().scaled(
            size() * devicePixelRatioF(), Qt::KeepAspectRatioByExpanding,
            Qt::SmoothTransformation);
        painter.setRenderHint(QPainter::SmoothPixmapTransform);
        painter.drawPixmap((width() - scaled.width() / devicePixelRatioF()) / 2,
                           (height() - scaled.height() / devicePixelRatioF()) / 2,
                           scaled);
    }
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
        info_->setSpacing(8);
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
    auto *layout = new QVBoxLayout(this);
    layout->setContentsMargins(0, 0, 0, 0);
    layout->setSpacing(0);

    auto *toolbar = new QWidget(this);
    toolbar->setObjectName(QStringLiteral("libraryToolbar"));
    toolbar->setFixedHeight(48);
    auto *bar = new QHBoxLayout(toolbar);
    bar->setContentsMargins(18, 0, 18, 0);
    bar->setSpacing(8);
    title_ = new QLabel(tr("全部工程"), toolbar);
    title_->setObjectName(QStringLiteral("libraryTitle"));
    bar->addWidget(title_);
    bar->addStretch();
    search_ = new QLineEdit(toolbar);
    search_->setPlaceholderText(tr("搜索文件名"));
    search_->setFixedHeight(30);
    search_->setFixedWidth(200);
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

int GalleryPanel::columns() const {
    const int width = scroll_->viewport()->width() - 36; // grid padding
    return qBound(2, (width + 16) / 171, 4); // min 155px card + 16px gap
}

void GalleryPanel::applyFilter() {
    const QString needle = search_->text().trimmed();
    for (QWidget *card : cards_) {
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
    title_->setText(photos ? tr("全部照片") : tr("全部工程"));
    search_->setPlaceholderText(photos ? tr("搜索文件名") : tr("搜索工程"));
    {
        const QSignalBlocker blocker(sort_);
        sort_->clear();
        if (photos)
            sort_->addItems({tr("导入顺序"), tr("文件名")});
        else
            sort_->addItems({tr("修改时间"), tr("名称")});
    }

    if (photos) {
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
            card->info()->addWidget(nameLabel, 1);
            card->info()->addWidget(format);
            card->onClick = [this, index] { emit photoActivated(index); };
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
        statusText_->setText(tr("源文件保持在原位置 · 当前项目使用虚拟引用 · 共 %1 张照片")
                                 .arg(count));
    } else {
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
                new QLabel(tr("%1 张照片").arg(project.photoCount), card);
            countLabel->setObjectName(QStringLiteral("cardMeta"));
            auto *remove = new QToolButton(card);
            remove->setObjectName(QStringLiteral("cardDelete"));
            remove->setText(tr("删除"));
            remove->setToolTip(tr("只删除工程文件，不删除原始照片"));
            remove->setCursor(Qt::PointingHandCursor);
            card->info()->addWidget(nameLabel, 1);
            card->info()->addWidget(countLabel);
            card->info()->addWidget(remove);
            card->onClick = [this, path = project.path] {
                emit projectActivated(path);
            };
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
        statusText_->setText(projects_.isEmpty()
                                 ? tr("暂无工程 · 点击左侧“新建项目”开始")
                                 : tr("工程只保存调整参数，不会修改原始照片"));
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
