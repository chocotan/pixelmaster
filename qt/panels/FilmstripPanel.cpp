#include "FilmstripPanel.h"

#include "ProjectStore.h"
#include "pm_engine.h"

#include <QBuffer>
#include <QFileInfo>
#include <QFutureWatcher>
#include <QHBoxLayout>
#include <QImage>
#include <QImageReader>
#include <QListWidgetItem>
#include <QPainter>
#include <QSignalBlocker>
#include <QtConcurrent>

namespace {
QImage photoImage(const QString &path) {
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

QIcon contactSheetIcon(const QImage &image) {
    if (image.isNull()) return {};
    constexpr int kLogicalW = 82;
    constexpr int kLogicalH = 58;
    constexpr int kScale = 2;
    QPixmap mat(kLogicalW * kScale, kLogicalH * kScale);
    mat.setDevicePixelRatio(kScale);
    mat.fill(Qt::transparent);
    QPainter painter(&mat);
    painter.setRenderHint(QPainter::Antialiasing);
    painter.setRenderHint(QPainter::SmoothPixmapTransform);
    const QRectF frame(0.5, 0.5, kLogicalW - 1.0, kLogicalH - 1.0);
    painter.setBrush(QColor(0x11, 0x11, 0x15));
    painter.setPen(QPen(QColor(0x2D, 0x2D, 0x36), 1.0));
    painter.drawRoundedRect(frame, 4.0, 4.0);

    const QSize targetPx((kLogicalW - 6) * kScale, (kLogicalH - 6) * kScale);
    const QImage scaled = image.scaled(targetPx, Qt::KeepAspectRatio, Qt::SmoothTransformation);
    const qreal drawW = scaled.width() / qreal(kScale);
    const qreal drawH = scaled.height() / qreal(kScale);
    const QRectF targetRect((kLogicalW - drawW) * 0.5, (kLogicalH - drawH) * 0.5, drawW, drawH);
    painter.drawImage(targetRect, scaled);
    return QIcon(mat);
}
} // namespace

FilmstripPanel::FilmstripPanel(QWidget *parent) : QWidget(parent) {
    setObjectName(QStringLiteral("filmstrip"));
    setFixedHeight(126);
    thumbs_ = new QListWidget(this);
    thumbs_->setObjectName(QStringLiteral("filmstripList"));
    thumbs_->setViewMode(QListView::IconMode);
    thumbs_->setIconSize(QSize(82, 58));
    thumbs_->setGridSize(QSize(92, 102));
    thumbs_->setResizeMode(QListView::Fixed);
    thumbs_->setFlow(QListView::LeftToRight);
    thumbs_->setWrapping(false);
    thumbs_->setSpacing(9);
    thumbs_->setVerticalScrollBarPolicy(Qt::ScrollBarAlwaysOff);
    thumbs_->setHorizontalScrollMode(QAbstractItemView::ScrollPerPixel);
    thumbs_->setSelectionMode(QAbstractItemView::SingleSelection);
    thumbs_->setFocusPolicy(Qt::NoFocus);
    auto *layout = new QHBoxLayout(this);
    layout->setContentsMargins(14, 8, 14, 8);
    layout->addWidget(thumbs_);
    connect(thumbs_, &QListWidget::currentRowChanged, this,
            [this](int index) {
                if (index >= 0) emit photoActivated(index);
            });
}

void FilmstripPanel::setSinglePhoto(const QString &path) {
    const QSignalBlocker blocker(thumbs_);
    thumbs_->clear();
    auto *item = new QListWidgetItem(QIcon::fromTheme(QStringLiteral("image-loading")),
                                     QFileInfo(path).fileName(), thumbs_);
    item->setData(Qt::UserRole, path);
    item->setToolTip(path);
    item->setTextAlignment(Qt::AlignHCenter | Qt::AlignBottom);
    item->setSizeHint(QSize(92, 100));
    thumbs_->setCurrentRow(0);
    auto *watcher = new QFutureWatcher<QImage>(this);
    connect(watcher, &QFutureWatcher<QImage>::finished, this, [this, watcher, path] {
        const QImage image = watcher->result();
        watcher->deleteLater();
        if (thumbs_->count() == 1 && thumbs_->item(0)->data(Qt::UserRole).toString() == path &&
            !image.isNull()) thumbs_->item(0)->setIcon(contactSheetIcon(image));
    });
    watcher->setFuture(QtConcurrent::run(photoImage, path));
}

void FilmstripPanel::setProject(const ProjectStore &project) {
    const QSignalBlocker blocker(thumbs_);
    thumbs_->clear();
    for (int index = 0; index < project.photoCount(); ++index) {
        const QString path = project.photoPath(index);
        auto *item = new QListWidgetItem(QIcon::fromTheme(QStringLiteral("image-loading")),
                                         project.photoName(index), thumbs_);
        item->setData(Qt::UserRole, path);
        item->setToolTip(path);
        item->setTextAlignment(Qt::AlignHCenter | Qt::AlignBottom);
        item->setSizeHint(QSize(92, 100));
        auto *watcher = new QFutureWatcher<QImage>(this);
        connect(watcher, &QFutureWatcher<QImage>::finished, this,
                [this, watcher, index, path] {
                    const QImage image = watcher->result();
                    watcher->deleteLater();
                    if (index < thumbs_->count() &&
                        thumbs_->item(index)->data(Qt::UserRole).toString() == path &&
                        !image.isNull())
                        thumbs_->item(index)->setIcon(contactSheetIcon(image));
                });
        watcher->setFuture(QtConcurrent::run(photoImage, path));
    }
    setCurrentIndex(project.currentIndex());
}

void FilmstripPanel::setCurrentIndex(int index) {
    const QSignalBlocker blocker(thumbs_);
    if (index >= 0 && index < thumbs_->count()) thumbs_->setCurrentRow(index);
}
