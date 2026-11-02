#pragma once
#include "BatchExportJob.h"
#include <QDialog>
#include <QJsonDocument>

class QLabel;
class QLineEdit;
class QListWidget;
class QProgressBar;
class QPushButton;

class BatchExportDialog final : public QDialog {
    Q_OBJECT
public:
    explicit BatchExportDialog(const QJsonDocument &project, QWidget *parent = nullptr);
protected:
    void reject() override;
private:
    QJsonDocument project_;
    BatchExportJob job_;
    QLineEdit *directory_ = nullptr;
    QPushButton *browse_ = nullptr;
    QPushButton *start_ = nullptr;
    QPushButton *cancel_ = nullptr;
    QProgressBar *progress_ = nullptr;
    QLabel *status_ = nullptr;
    QListWidget *results_ = nullptr;
    int succeeded_ = 0;
    int failed_ = 0;
    bool closeWhenFinished_ = false;
};
