#include "FilmstripPanel.h"

#include <QHBoxLayout>
#include <QListWidgetItem>

FilmstripPanel::FilmstripPanel(QWidget *parent) : QWidget(parent) {
    setFixedHeight(110);
    thumbs_ = new QListWidget(this);
    thumbs_->setViewMode(QListView::IconMode);
    thumbs_->setIconSize(QSize(120, 68));
    thumbs_->setResizeMode(QListView::Adjust);
    thumbs_->setFlow(QListView::LeftToRight);
    thumbs_->setSpacing(6);
    for (int i = 1; i <= 6; ++i) {
        new QListWidgetItem(QIcon::fromTheme("image-x-generic"),
                            tr("缩略 %1").arg(i), thumbs_);
    }
    auto *layout = new QHBoxLayout(this);
    layout->setContentsMargins(0, 0, 0, 0);
    layout->addWidget(thumbs_);
}
