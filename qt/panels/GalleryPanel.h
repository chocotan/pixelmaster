#pragma once

#include <QListWidget>
#include <QWidget>

class GalleryPanel final : public QWidget {
    Q_OBJECT

public:
    explicit GalleryPanel(QWidget *parent = nullptr);

private:
    QListWidget *photoList_ = nullptr;
};
