#pragma once

#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QObject>
#include <QProcess>
#include <QTemporaryDir>
#include <QTimer>
#include <memory>

class BatchExportJob final : public QObject {
    Q_OBJECT
public:
    explicit BatchExportJob(QObject *parent = nullptr, const QString &applicationPath = {});
    ~BatchExportJob() override;
    bool start(const QJsonDocument &project, const QString &outputDirectory, QString *error = nullptr);
    void cancel();
    bool isRunning() const { return running_; }

signals:
    void progress(int completed, int total);
    void photoFinished(int index, const QString &source, const QString &output, const QString &error);
    void finished(bool cancelled);

private:
    void next();
    void completePhoto(const QString &output, const QString &error);
    void processFinished(int exitCode, QProcess::ExitStatus status);
    void drainOutput();
    void finish();
    QString uniqueOutput() const;

    QString applicationPath_;
    QString outputDirectory_;
    QJsonObject root_;
    QJsonArray photos_;
    std::unique_ptr<QTemporaryDir> temporary_;
    QProcess process_;
    QTimer killTimer_;
    QByteArray log_;
    QString source_;
    QString temporaryOutput_;
    int index_ = 0;
    bool running_ = false;
    bool cancelled_ = false;
};
