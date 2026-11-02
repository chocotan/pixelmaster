#include "BatchExportDialog.h"
#include <QDir>
#include <QFileDialog>
#include <QFileInfo>
#include <QHBoxLayout>
#include <QJsonArray>
#include <QJsonObject>
#include <QLabel>
#include <QLineEdit>
#include <QListWidget>
#include <QProgressBar>
#include <QPushButton>
#include <QVBoxLayout>

BatchExportDialog::BatchExportDialog(const QJsonDocument &project, QWidget *parent)
    : QDialog(parent), project_(project), job_(this) {
    setObjectName(QStringLiteral("batchExportDialog"));
    setWindowTitle(tr("批量导出 JPEG"));
    resize(620, 420);
    auto *layout = new QVBoxLayout(this);
    layout->setContentsMargins(18, 18, 18, 18);
    layout->setSpacing(10);
    const int total = project.object()["photos"].toArray().size();
    auto *description = new QLabel(tr("导出工程中的 %1 张照片，保留各自的调整、曲线、蒙版和裁剪。已有文件会自动另命名。" ).arg(total), this);
    description->setWordWrap(true);
    layout->addWidget(description);
    auto *label = new QLabel(tr("输出目录"), this);
    layout->addWidget(label);
    auto *row = new QHBoxLayout;
    directory_ = new QLineEdit(QDir::homePath(), this);
    directory_->setObjectName(QStringLiteral("batchOutputDirectory"));
    directory_->setAccessibleName(tr("JPEG 输出目录"));
    label->setBuddy(directory_);
    browse_ = new QPushButton(tr("选择…"), this);
    row->addWidget(directory_, 1);
    row->addWidget(browse_);
    layout->addLayout(row);
    progress_ = new QProgressBar(this);
    progress_->setObjectName(QStringLiteral("batchExportProgress"));
    progress_->setRange(0, qMax(1, total));
    progress_->setValue(0);
    layout->addWidget(progress_);
    status_ = new QLabel(tr("准备就绪"), this);
    status_->setObjectName(QStringLiteral("batchExportStatus"));
    status_->setWordWrap(true);
    layout->addWidget(status_);
    results_ = new QListWidget(this);
    results_->setAccessibleName(tr("逐张导出结果与错误"));
    results_->setObjectName(QStringLiteral("batchExportResults"));
    layout->addWidget(results_, 1);
    row = new QHBoxLayout;
    row->addStretch();
    start_ = new QPushButton(tr("开始导出"), this);
    start_->setObjectName(QStringLiteral("batchExportStart"));
    start_->setDefault(true);
    cancel_ = new QPushButton(tr("关闭"), this);
    cancel_->setObjectName(QStringLiteral("batchExportCancel"));
    row->addWidget(start_);
    row->addWidget(cancel_);
    layout->addLayout(row);
    connect(browse_, &QPushButton::clicked, this, [this] {
        const QString path = QFileDialog::getExistingDirectory(this, tr("选择输出目录"), directory_->text());
        if (!path.isEmpty()) directory_->setText(path);
    });
    connect(start_, &QPushButton::clicked, this, [this] {
        QString error;
        if (!job_.start(project_, directory_->text(), &error)) { status_->setText(error); return; }
        results_->clear();
        succeeded_ = failed_ = 0;
        start_->setEnabled(false);
        browse_->setEnabled(false);
        directory_->setEnabled(false);
        cancel_->setText(tr("取消导出"));
        status_->setText(tr("正在逐张处理…"));
    });
    connect(cancel_, &QPushButton::clicked, this, [this] {
        if (job_.isRunning()) {
            job_.cancel();
            cancel_->setEnabled(false);
            status_->setText(tr("正在取消，已完成的 JPEG 会保留…"));
        } else reject();
    });
    connect(&job_, &BatchExportJob::progress, this, [this](int done, int count) {
        progress_->setRange(0, count);
        progress_->setValue(done);
    });
    connect(&job_, &BatchExportJob::photoFinished, this,
            [this](int, const QString &source, const QString &output, const QString &error) {
        if (error.isEmpty()) ++succeeded_; else ++failed_;
        auto *item = new QListWidgetItem(error.isEmpty() ? tr("已导出：%1").arg(QFileInfo(output).fileName()) :
                                                        tr("失败：%1 — %2").arg(QFileInfo(source).fileName(), error), results_);
        item->setToolTip(error.isEmpty() ? output : source + '\n' + error);
        results_->scrollToBottom();
    });
    connect(&job_, &BatchExportJob::finished, this, [this](bool cancelled) {
        start_->setEnabled(true);
        browse_->setEnabled(true);
        directory_->setEnabled(true);
        cancel_->setEnabled(true);
        cancel_->setText(tr("关闭"));
        status_->setText(tr("%1：成功 %2 张，失败 %3 张").arg(cancelled ? tr("已取消") : tr("已完成")).arg(succeeded_).arg(failed_));
        if (closeWhenFinished_) QDialog::reject();
    });
}

void BatchExportDialog::reject() {
    if (job_.isRunning()) {
        closeWhenFinished_ = true;
        job_.cancel();
        status_->setText(tr("正在停止当前导出…"));
    } else QDialog::reject();
}
