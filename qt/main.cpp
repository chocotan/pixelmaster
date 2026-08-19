#include "MainWindow.h"

#include <QApplication>
#include <QEventLoop>
#include <QTimer>

int main(int argc, char *argv[]) {
    QApplication app(argc, argv);
    QApplication::setApplicationName(QStringLiteral("pixelmaster-qt"));
    QApplication::setOrganizationName(QStringLiteral("PixelMaster"));
    MainWindow window;
    window.show();
    // Headless/self-test path: open a photo passed as the first argument.
    // --grab <file.png> renders one frame offscreen and saves it before quit.
    QString grabPath;
    QString exportPath;
    QString photoPath;
    int adjustField = -1, adjustValue = 0;
    int hslSector = -1, hslComponent = -1, hslValue = 0;
    for (int i = 1; i < argc; ++i) {
        const QString arg = QString::fromLocal8Bit(argv[i]);
        if (arg == QStringLiteral("--grab") && i + 1 < argc) {
            grabPath = QString::fromLocal8Bit(argv[++i]);
        } else if (arg == QStringLiteral("--export") && i + 1 < argc) {
            exportPath = QString::fromLocal8Bit(argv[++i]);
        } else if (arg == QStringLiteral("--adjust") && i + 2 < argc) {
            adjustField = QString::fromLocal8Bit(argv[++i]).toInt();
            adjustValue = QString::fromLocal8Bit(argv[++i]).toInt();
        } else if (arg == QStringLiteral("--hsl") && i + 3 < argc) {
            hslSector = QString::fromLocal8Bit(argv[++i]).toInt();
            hslComponent = QString::fromLocal8Bit(argv[++i]).toInt();
            hslValue = QString::fromLocal8Bit(argv[++i]).toInt();
        } else if (!arg.startsWith(QLatin1String("--"))) {
            photoPath = arg;
        }
    }
    if (!photoPath.isEmpty()) {
        if (!window.openPhotoFromCli(photoPath)) {
            return 2;
        }
        if (adjustField >= 0) {
            window.applyAdjustmentFromCli(adjustField, adjustValue);
            QEventLoop waitForRender;
            QTimer::singleShot(25, &waitForRender, &QEventLoop::quit);
            waitForRender.exec();
        }
        if (hslSector >= 0) {
            window.applyHslFromCli(hslSector, hslComponent, hslValue);
            QEventLoop waitForRender;
            QTimer::singleShot(25, &waitForRender, &QEventLoop::quit);
            waitForRender.exec();
        }
        if (!exportPath.isEmpty() && !window.exportFromCli(exportPath)) {
            return 3;
        }
        if (!grabPath.isEmpty()) {
            window.grab().save(grabPath);
            return 0;
        }
    }
    return app.exec();
}
