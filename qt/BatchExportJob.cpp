#include "BatchExportJob.h"

#include <QCoreApplication>
#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QImageReader>
#include <QJsonObject>
#include <QProcessEnvironment>
#include <QSaveFile>

namespace {
constexpr qsizetype kMaxProjectBytes = 64 * 1024 * 1024;
constexpr qsizetype kMaxPhotoBytes = 16 * 1024 * 1024;
constexpr int kMaxPhotos = 10000;
bool fail(QString *error, const QString &message) {
    if (error) *error = message;
    return false;
}
} // namespace

BatchExportJob::BatchExportJob(QObject *parent, const QString &applicationPath)
    : QObject(parent), applicationPath_(applicationPath.isEmpty() ? QCoreApplication::applicationFilePath() : applicationPath) {
    killTimer_.setSingleShot(true);
    killTimer_.setInterval(2000);
    connect(&killTimer_, &QTimer::timeout, this, [this] {
        if (process_.state() != QProcess::NotRunning) process_.kill();
    });
    connect(&process_, &QProcess::readyReadStandardOutput, this, &BatchExportJob::drainOutput);
    connect(&process_, &QProcess::readyReadStandardError, this, &BatchExportJob::drainOutput);
    connect(&process_, qOverload<int, QProcess::ExitStatus>(&QProcess::finished), this, &BatchExportJob::processFinished);
    connect(&process_, &QProcess::errorOccurred, this, [this](QProcess::ProcessError error) {
        if (running_ && error == QProcess::FailedToStart)
            completePhoto({}, tr("无法启动导出进程：%1").arg(process_.errorString()));
    });
}

BatchExportJob::~BatchExportJob() {
    disconnect(&process_, nullptr, this, nullptr);
    if (process_.state() != QProcess::NotRunning) {
        process_.kill();
        process_.waitForFinished(3000);
    }
}

bool BatchExportJob::start(const QJsonDocument &project, const QString &outputDirectory, QString *error) {
    if (error) error->clear();
    if (running_) return fail(error, tr("批量导出正在进行"));
    if (!project.isObject() || project.toJson(QJsonDocument::Compact).size() > kMaxProjectBytes)
        return fail(error, tr("工程无效或超过 64 MiB"));
    const auto root = project.object();
    const auto version = root["version"];
    if (!version.isDouble() || (version.toDouble() != 1 && version.toDouble() != 2) || !root["photos"].isArray())
        return fail(error, tr("工程版本或照片列表无效"));
    const auto photos = root["photos"].toArray();
    if (photos.isEmpty() || photos.size() > kMaxPhotos)
        return fail(error, tr("照片数必须为 1 至 10000"));
    for (const auto &value : photos) {
        if (!value.isObject()) return fail(error, tr("照片条目必须是对象"));
        const auto photo = value.toObject();
        const auto path = photo["path"];
        if (!path.isString() || path.toString().isEmpty() || path.toString().size() > 32768 ||
            path.toString().contains(QChar::Null) || !QFileInfo(path.toString()).isAbsolute())
            return fail(error, tr("照片路径必须是有效绝对路径"));
        if ((photo.contains("params") && !photo["params"].isObject()) ||
            QJsonDocument(photo).toJson(QJsonDocument::Compact).size() > kMaxPhotoBytes)
            return fail(error, tr("照片参数无效或超过 16 MiB"));
    }
    const QFileInfo app(applicationPath_);
    if (!app.isFile() || !app.isExecutable()) return fail(error, tr("导出程序不存在或不可执行"));
    const QFileInfo out(outputDirectory);
    if (!out.isDir() || !out.isWritable()) return fail(error, tr("请选择可写的输出目录"));
    outputDirectory_ = out.absoluteFilePath();
    auto temporary = std::make_unique<QTemporaryDir>(QDir(outputDirectory_).filePath(QStringLiteral(".pixelmaster-export-XXXXXX")));
    if (!temporary->isValid() || !QFile::setPermissions(temporary->path(), QFileDevice::ReadOwner | QFileDevice::WriteOwner | QFileDevice::ExeOwner))
        return fail(error, tr("无法创建私有导出目录"));
    temporary_ = std::move(temporary);
    root_ = root;
    photos_ = photos;
    index_ = 0;
    cancelled_ = false;
    running_ = true;
    emit progress(0, photos_.size());
    QTimer::singleShot(0, this, &BatchExportJob::next);
    return true;
}

void BatchExportJob::next() {
    if (!running_) return;
    if (cancelled_ || index_ >= photos_.size()) { finish(); return; }
    source_ = photos_[index_].toObject()["path"].toString();
    if (!QFileInfo(source_).isFile() || !QFileInfo(source_).isReadable()) {
        completePhoto({}, tr("源照片不存在或不可读")); return;
    }
    QJsonObject snapshot = root_;
    snapshot.insert("current", 0);
    snapshot.insert("photos", QJsonArray{photos_[index_]});
    const QString snapshotPath = temporary_->filePath(QStringLiteral("photo.pmp"));
    const auto bytes = QJsonDocument(snapshot).toJson(QJsonDocument::Compact);
    QSaveFile file(snapshotPath);
    if (!file.open(QIODevice::WriteOnly) || file.write(bytes) != bytes.size() || !file.commit() ||
        !QFile::setPermissions(snapshotPath, QFileDevice::ReadOwner | QFileDevice::WriteOwner)) {
        completePhoto({}, tr("无法创建私有工程快照：%1").arg(file.errorString())); return;
    }
    temporaryOutput_ = temporary_->filePath(QStringLiteral("render.jpg"));
    QFile::remove(temporaryOutput_);
    log_.clear();
    // One existing application path owns decoding, AI sidecars, masks, curves and crop.
    auto environment = QProcessEnvironment::systemEnvironment();
    environment.insert(QStringLiteral("QT_QPA_PLATFORM"), QStringLiteral("offscreen"));
    process_.setProcessEnvironment(environment);
    process_.setProgram(applicationPath_);
    process_.setArguments({QStringLiteral("--project"), snapshotPath, QStringLiteral("--export"), temporaryOutput_});
    process_.start();
}

void BatchExportJob::drainOutput() {
    log_.append(process_.readAllStandardOutput());
    log_.append(process_.readAllStandardError());
    if (log_.size() > 16384) log_ = log_.right(16384);
}

QString BatchExportJob::uniqueOutput() const {
    QString base = QFileInfo(source_).completeBaseName().left(120);
    for (qsizetype i = 0; i < base.size(); ++i)
        if (base[i].category() == QChar::Other_Control || QStringLiteral("\\/:*?\"<>|").contains(base[i])) base[i] = '_';
    if (base.isEmpty() || base == "." || base == "..") base = QStringLiteral("photo");
    QDir out(outputDirectory_);
    QString path = out.filePath(base + QStringLiteral(".jpg"));
    for (int suffix = 2; QFileInfo::exists(path) || QFileInfo(path).isSymLink(); ++suffix)
        path = out.filePath(QStringLiteral("%1-%2.jpg").arg(base).arg(suffix));
    return path;
}

void BatchExportJob::processFinished(int exitCode, QProcess::ExitStatus status) {
    if (!running_) return;
    killTimer_.stop();
    drainOutput();
    if (cancelled_) { QFile::remove(temporaryOutput_); finish(); return; }
    if (exitCode != 0 || status != QProcess::NormalExit) {
        completePhoto({}, tr("导出失败（退出码 %1）：%2").arg(exitCode).arg(QString::fromUtf8(log_).trimmed().right(2000)));
        return;
    }
    const QFileInfo temporaryFile(temporaryOutput_);
    QImageReader reader(temporaryOutput_);
    if (!temporaryFile.isFile() || temporaryFile.isSymLink() || temporaryFile.size() == 0 ||
        reader.format().toLower() != "jpeg" || !reader.canRead() || reader.size().isEmpty()) {
        completePhoto({}, tr("导出进程未生成有效 JPEG")); return;
    }
    const QString output = uniqueOutput();
    // QFile::rename refuses an existing destination, including one created during rendering.
    if (!QFile::rename(temporaryOutput_, output)) {
        completePhoto({}, tr("无法保存 JPEG（目标可能已存在）：%1").arg(output)); return;
    }
    completePhoto(output, {});
}

void BatchExportJob::completePhoto(const QString &output, const QString &error) {
    if (!running_) return;
    QFile::remove(temporaryOutput_);
    emit photoFinished(index_, source_, output, error);
    ++index_;
    emit progress(index_, photos_.size());
    QTimer::singleShot(0, this, &BatchExportJob::next);
}

void BatchExportJob::cancel() {
    if (!running_ || cancelled_) return;
    cancelled_ = true;
    if (process_.state() != QProcess::NotRunning) {
        process_.terminate();
        killTimer_.start();
    } else QTimer::singleShot(0, this, &BatchExportJob::finish);
}

void BatchExportJob::finish() {
    if (!running_) return;
    running_ = false;
    killTimer_.stop();
    temporary_.reset();
    emit finished(cancelled_);
}
