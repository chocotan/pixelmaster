#pragma once

#include <QListWidget>
#include <QWidget>

class FilmstripPanel final : public QWidget {
    Q_OBJECT

public:
    explicit FilmstripPanel(QWidget *parent = nullptr);

private:
    QListWidget *thumbs_ = nullptr;
};
