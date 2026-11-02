#include "BatchExportJob.h"
#include <QApplication>
#include <QDir>
#include <QElapsedTimer>
#include <QFile>
#include <QFileInfo>
#include <QImage>
#include <QJsonArray>
#include <QJsonObject>
#include <QProcess>
#include <QSignalSpy>
#include <QTemporaryDir>
#include <QTest>
#include <cstdio>
#include <cstdlib>

static void require(bool condition, const char *message) {
    if (!condition) { std::fprintf(stderr, "Qt batch export: %s\n", message); std::exit(1); }
}
static void write(const QString &path, const QByteArray &bytes) {
    QFile file(path);
    require(file.open(QIODevice::WriteOnly) && file.write(bytes) == bytes.size(), "write fixture");
}
static QByteArray read(const QString &path) {
    QFile file(path);
    require(file.open(QIODevice::ReadOnly), "read fixture/result");
    return file.readAll();
}
static void waitFinished(BatchExportJob &job, int timeout = 180000) {
    QElapsedTimer elapsed;
    elapsed.start();
    while (job.isRunning() && elapsed.elapsed() < timeout) QTest::qWait(20);
    require(!job.isRunning(), "job completed before timeout");
}
static void directExport(const QString &application, const QString &project, const QString &output) {
    QProcess process;
    process.setProgram(application);
    process.setArguments({"--project", project, "--export", output});
    process.start();
    require(process.waitForStarted(5000), "real app started for direct reference export");
    require(process.waitForFinished(180000), "real app reference export completed");
    if (process.exitCode() != 0) std::fprintf(stderr, "%s\n", process.readAllStandardError().constData());
    require(process.exitStatus() == QProcess::NormalExit && process.exitCode() == 0, "real app reference export succeeded");
}

int main(int argc, char **argv) {
    QApplication application(argc, argv);
    const QString appPath = argc > 1 ? QFileInfo(QString::fromLocal8Bit(argv[1])).absoluteFilePath() : qEnvironmentVariable("PM_QT_BATCH_APP");
    require(!appPath.isEmpty(), "supply real pixelmaster-qt path as argv[1] or PM_QT_BATCH_APP");
    QTemporaryDir temporary;
    require(temporary.isValid(), "create isolated test directory");
    qputenv("PM_MODELS", temporary.filePath("no-models").toUtf8());
    const QString source = temporary.filePath(QStringLiteral("chart $(echo unsafe); 原图.png"));
    QImage image(96, 64, QImage::Format_RGB32);
    for (int y = 0; y < image.height(); ++y)
        for (int x = 0; x < image.width(); ++x)
            image.setPixelColor(x, y, QColor(20 + x * 2, 30 + y * 3, 200 - x));
    require(image.save(source), "create real 96x64 PNG source with shell metacharacters");
    const QByteArray sourceBytes = read(source);
    const QJsonObject unknown{{"nested", QJsonArray{1, "preserve", true}}};
    const QJsonObject crop{{"rect", QJsonObject{{"x", 0.25}, {"y", 0.25}, {"width", 0.5}, {"height", 0.5}}}};
    QJsonArray curves;
    curves.append(QJsonArray{QJsonArray{0., 0.}, QJsonArray{0.5, 0.7}, QJsonArray{1., 1.}});
    for (int channel = 1; channel < 4; ++channel) curves.append(QJsonArray{QJsonArray{0., 0.}, QJsonArray{1., 1.}});
    const QJsonObject localMask{{"id", 1}, {"type", "radial"}, {"name", "test mask"}, {"cx", 0.5}, {"cy", 0.5},
                                {"rx", 0.35}, {"ry", 0.35}, {"feather", 30}, {"visible", true}, {"ltExposure", 0.6}};
    const QJsonObject params{{"exposure", 0.7}, {"crop", crop}, {"curves", curves}, {"skinSmooth", 10},
                             {"localMasks", QJsonObject{{"custom:0", localMask}}}, {"futurePlugin", unknown}};
    const QJsonObject photo{{"path", source}, {"params", params}, {"photoExtra", unknown}};
    const QJsonObject root{{"version", 2}, {"current", 0}, {"photos", QJsonArray{photo}}, {"rootExtra", unknown}};
    const QString projectPath = temporary.filePath("source.pmp");
    const QByteArray originalProject = QJsonDocument(root).toJson();
    write(projectPath, originalProject);
    const QString reference = temporary.filePath("reference.jpg");
    directExport(appPath, projectPath, reference);
    // The reference application may normalize its own project; restore our input bytes.
    write(projectPath, originalProject);
    require(QImage(reference).size() == QSize(48, 32), "reference follows the real crop path");
    const QString referenceProject = temporary.filePath("reference-variant.pmp");
    auto variantParams = params;
    variantParams["localMasks"] = QJsonObject();
    auto variantPhoto = photo;
    variantPhoto["params"] = variantParams;
    auto variantRoot = root;
    variantRoot["photos"] = QJsonArray{variantPhoto};
    write(referenceProject, QJsonDocument(variantRoot).toJson());
    const QString noMask = temporary.filePath("reference-no-mask.jpg");
    directExport(appPath, referenceProject, noMask);
    require(QImage(reference) != QImage(noMask), "fixture custom radial mask actually changes production pixels");
    variantParams = params;
    variantParams.remove("curves");
    variantPhoto["params"] = variantParams;
    variantRoot["photos"] = QJsonArray{variantPhoto};
    write(referenceProject, QJsonDocument(variantRoot).toJson());
    const QString noCurve = temporary.filePath("reference-no-curve.jpg");
    directExport(appPath, referenceProject, noCurve);
    require(QImage(reference) != QImage(noCurve), "fixture global curve actually changes production pixels");
    const QString out = temporary.filePath("output");
    require(QDir().mkdir(out), "create output directory");
    const QString originalOutput = QDir(out).filePath(QFileInfo(source).completeBaseName() + ".jpg");
    write(originalOutput, "existing JPEG must not be replaced");
    QJsonObject missing = photo;
    missing["path"] = temporary.filePath("missing.png");
    QJsonObject document = root;
    document["photos"] = QJsonArray{photo, missing, photo};
    document["current"] = 2;
    BatchExportJob job(nullptr, appPath);
    QSignalSpy result(&job, &BatchExportJob::photoFinished);
    QSignalSpy completed(&job, &BatchExportJob::finished);
    QSignalSpy progress(&job, &BatchExportJob::progress);
    QString error;
    require(job.start(QJsonDocument(document), out, &error), "start real app batch");
    require(!job.start(QJsonDocument(document), out, &error), "reject overlapping start");
    waitFinished(job);
    require(completed.size() == 1 && !completed[0][0].toBool(), "normal completion reported once");
    require(result.size() == 3 && progress.last()[0].toInt() == 3 && progress.last()[1].toInt() == 3, "per-photo progress including errors");
    require(result[0][3].toString().isEmpty() && !result[1][3].toString().isEmpty() && result[2][3].toString().isEmpty(), "continue after missing source");
    const QString first = result[0][2].toString(), second = result[2][2].toString();
    require(first != originalOutput && second != first && second != originalOutput, "unique output names preserve existing files");
    require(QImage(first).size() == QSize(48, 32) && QImage(second).size() == QSize(48, 32), "batch uses production crop dimensions");
    require(QImage(first) == QImage(reference) && QImage(second) == QImage(reference), "batch pixels match direct real-app AI/Halide/curve/mask/crop export");
    require(read(originalOutput) == "existing JPEG must not be replaced", "existing JPEG unchanged");
    require(read(source) == sourceBytes && read(projectPath) == originalProject, "source image and source project byte-for-byte unchanged");
    require(QDir(out).entryList({".pixelmaster-export-*"}, QDir::Dirs | QDir::Hidden | QDir::NoDotAndDotDot).isEmpty(), "private snapshots and temporary JPEG removed");
    require(!job.start(QJsonDocument(QJsonObject{{"version", 2.5}, {"photos", QJsonArray{photo}}}), out, &error), "reject fractional project version");
    require(!job.start(QJsonDocument(QJsonObject{{"version", 2}, {"photos", QJsonArray{QJsonObject{{"path", "relative.png"}}}}}), out, &error), "reject unresolved relative path");
    require(!job.start(QJsonDocument(QJsonObject{{"version", 2}, {"photos", QJsonArray{}}}), out, &error), "reject empty batch");
    require(!job.start(QJsonDocument(document), temporary.filePath("not-a-directory"), &error), "reject invalid output directory");
    QJsonObject invalidSource = photo;
    const QString invalidPath = temporary.filePath("broken.png");
    write(invalidPath, "not an image");
    invalidSource["path"] = invalidPath;
    auto invalidRoot = root;
    invalidRoot["photos"] = QJsonArray{invalidSource};
    result.clear(); completed.clear();
    require(job.start(QJsonDocument(invalidRoot), out, &error), "start corrupt-source batch");
    waitFinished(job);
    require(result.size() == 1 && !result[0][3].toString().isEmpty() && result[0][2].toString().isEmpty(), "failed child export cannot become success");
    const QString cancelOut = temporary.filePath("cancelled");
    require(QDir().mkdir(cancelOut), "create cancellation directory");
    QJsonArray many;
    for (int i = 0; i < 20; ++i) many.append(photo);
    auto cancelRoot = root;
    cancelRoot["photos"] = many;
    result.clear(); completed.clear();
    require(job.start(QJsonDocument(cancelRoot), cancelOut, &error), "start cancellation batch");
    QTimer::singleShot(100, &job, &BatchExportJob::cancel);
    waitFinished(job, 10000);
    require(completed.size() == 1 && completed[0][0].toBool() && result.size() < 20, "cancel terminates only owned child and stops remaining work");
    require(QDir(cancelOut).entryList({".pixelmaster-export-*"}, QDir::Dirs | QDir::Hidden | QDir::NoDotAndDotDot).isEmpty(), "cancel removes private snapshots and partial output");
    require(read(projectPath) == originalProject && read(source) == sourceBytes, "cancel preserves original files");
    std::puts("QT_BATCH_EXPORT_PASS: real-app pixels, curves/masks/crop, unique names, per-photo errors, cancel, private snapshots, unchanged sources, schema bounds");
}
