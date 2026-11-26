#pragma once
#include <QJsonObject>
#include <QWidget>

class QLabel;
class QListWidget;
class QPushButton;

class PresetPanel final : public QWidget {
    Q_OBJECT
public:
    explicit PresetPanel(QWidget *parent = nullptr);
    void setPhoto(const QJsonObject &photo);
    void refresh();
signals:
    void photoApplied(const QJsonObject &photo);
private:
    void applyPath(const QString &path);
    void saveCurrent();
    void loadFile();
    void deleteSelected();
    QJsonObject photo_;
    QListWidget *list_ = nullptr;
    QLabel *countLabel_ = nullptr;
    QLabel *emptyHint_ = nullptr;
    QLabel *status_ = nullptr;
    QPushButton *save_ = nullptr;
    QPushButton *load_ = nullptr;
    QPushButton *apply_ = nullptr;
    QPushButton *remove_ = nullptr;
};
