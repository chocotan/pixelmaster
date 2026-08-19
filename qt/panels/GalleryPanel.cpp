#include "GalleryPanel.h"

#include <QHBoxLayout>
#include <QListWidgetItem>

GalleryPanel::GalleryPanel(QWidget *parent) : QWidget(parent) {
    setFixedWidth(220);
    photoList_ = new QListWidget(this);
    photoList_->setViewMode(QListView::IconMode);
    photoList_->setIconSize(QSize(160, 90));
    photoList_->setResizeMode(QListView::Adjust);
    photoList_->setSpacing(6);
    new QListWidgetItem(QIcon::fromTheme("image-x-generic"), tr("示例照片 1"), photoList_);
    new QListWidgetItem(QIcon::fromTheme("image-x-generic"), tr("示例照片 2"), photoList_);
    new QListWidgetItem(QIcon::fromTheme("image-x-generic"), tr("示例照片 3"), photoList_);
    auto *layout = new QHBoxLayout(this);
    layout->setContentsMargins(0, 0, 0, 0);
    layout->addWidget(photoList_);
}
