#include "MainWindow.h"
#include "Theme.h"

#include <QApplication>
#include <QEventLoop>
#include <QTimer>

int main(int argc, char *argv[]) {
    QApplication app(argc, argv);
    QApplication::setApplicationName(QStringLiteral("pixelmaster-qt"));
    QApplication::setOrganizationName(QStringLiteral("PixelMaster"));
    Theme::apply(app);
    MainWindow window;
    window.show();
    // Headless/self-test path: open a photo passed as the first argument.
    // --grab <file.png> renders one frame offscreen and saves it before quit.
    QString grabPath;
    QString exportPath;
    QString projectPath;
    QStringList importPaths;
    QString photoPath;
    int adjustField = -1, adjustValue = 0;
    int hslSector = -1, hslComponent = -1, hslValue = 0;
    int localField = -1, localValue = 0;
    int portraitField = -1, portraitValue = 0;
    int reshapeField = -1, reshapeValue = 0;
    int rightTab = 0, grabDelayMs = 0;
    int maskPreviewMask = -1, maskPreviewSemantic = 0;
    int curveChannel = -1;
    double curveMidY = 0.5;
    int customType = -1;
    bool showMaskList = false;
    qreal zoom = 1.0;
    for (int i = 1; i < argc; ++i) {
        const QString arg = QString::fromLocal8Bit(argv[i]);
        if (arg == QStringLiteral("--grab") && i + 1 < argc) {
            grabPath = QString::fromLocal8Bit(argv[++i]);
        } else if (arg == QStringLiteral("--export") && i + 1 < argc) {
            exportPath = QString::fromLocal8Bit(argv[++i]);
        } else if (arg == QStringLiteral("--project") && i + 1 < argc) {
            projectPath = QString::fromLocal8Bit(argv[++i]);
        } else if (arg == QStringLiteral("--import") && i + 1 < argc) {
            importPaths.append(QString::fromLocal8Bit(argv[++i]));
        } else if (arg == QStringLiteral("--adjust") && i + 2 < argc) {
            adjustField = QString::fromLocal8Bit(argv[++i]).toInt();
            adjustValue = QString::fromLocal8Bit(argv[++i]).toInt();
        } else if (arg == QStringLiteral("--hsl") && i + 3 < argc) {
            hslSector = QString::fromLocal8Bit(argv[++i]).toInt();
            hslComponent = QString::fromLocal8Bit(argv[++i]).toInt();
            hslValue = QString::fromLocal8Bit(argv[++i]).toInt();
        } else if (arg == QStringLiteral("--local") && i + 2 < argc) {
            localField = QString::fromLocal8Bit(argv[++i]).toInt();
            localValue = QString::fromLocal8Bit(argv[++i]).toInt();
        } else if (arg == QStringLiteral("--portrait") && i + 2 < argc) {
            portraitField = QString::fromLocal8Bit(argv[++i]).toInt();
            portraitValue = QString::fromLocal8Bit(argv[++i]).toInt();
        } else if (arg == QStringLiteral("--reshape") && i + 2 < argc) {
            reshapeField = QString::fromLocal8Bit(argv[++i]).toInt();
            reshapeValue = QString::fromLocal8Bit(argv[++i]).toInt();
        } else if (arg == QStringLiteral("--tab") && i + 1 < argc) {
            rightTab = QString::fromLocal8Bit(argv[++i]).toInt();
        } else if (arg == QStringLiteral("--grab-delay") && i + 1 < argc) {
            grabDelayMs = QString::fromLocal8Bit(argv[++i]).toInt();
        } else if (arg == QStringLiteral("--mask-preview") && i + 2 < argc) {
            maskPreviewMask = QString::fromLocal8Bit(argv[++i]).toInt();
            maskPreviewSemantic = QString::fromLocal8Bit(argv[++i]).toInt();
        } else if (arg == QStringLiteral("--curve") && i + 2 < argc) {
            curveChannel = QString::fromLocal8Bit(argv[++i]).toInt();
            curveMidY = QString::fromLocal8Bit(argv[++i]).toDouble();
        } else if (arg == QStringLiteral("--custom") && i + 1 < argc) {
            customType = QString::fromLocal8Bit(argv[++i]).toInt();
        } else if (arg == QStringLiteral("--zoom") && i + 1 < argc) {
            zoom = QString::fromLocal8Bit(argv[++i]).toDouble();
        } else if (arg == QStringLiteral("--mask-list")) {
            showMaskList = true;
        } else if (!arg.startsWith(QLatin1String("--"))) {
            photoPath = arg;
        }
    }
    if (!projectPath.isEmpty() && !window.openProjectFromCli(projectPath)) {
        return 2;
    }
    if (!importPaths.isEmpty()) {
        if (!window.importPhotosFromCli(importPaths)) return 4;
        if (!window.waitForReady()) return 5;
    }
    if (!photoPath.isEmpty() && !window.openPhotoFromCli(photoPath)) {
        return 2;
    }
    window.setRightTabFromCli(rightTab);
    const bool hasSource = !projectPath.isEmpty() || !photoPath.isEmpty() || !importPaths.isEmpty();
    if (hasSource && !window.waitForReady()) return 5;
    if (zoom != 1.0) window.setZoomFromCli(zoom);
    if (hasSource) {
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
        if (localField >= 0) {
            window.applyLocalFromCli(localField, localValue);
        }
        if (portraitField >= 0) {
            window.applyPortraitFromCli(portraitField, portraitValue);
        }
        if (localField >= 0 || portraitField >= 0) {
            QEventLoop waitForRender;
            QTimer::singleShot(25, &waitForRender, &QEventLoop::quit);
            waitForRender.exec();
        }
        if (customType >= 0) {
            window.applyCustomFromCli(customType);
            QEventLoop waitForRender;
            QTimer::singleShot(200, &waitForRender, &QEventLoop::quit);
            waitForRender.exec();
        }
        if (curveChannel >= 0) {
            window.applyCurveFromCli(curveChannel, curveMidY);
            QEventLoop waitForRender;
            QTimer::singleShot(400, &waitForRender, &QEventLoop::quit);
            waitForRender.exec();
        }
        if (grabDelayMs > 0) {
            QEventLoop waitForAnalysis;
            QTimer::singleShot(grabDelayMs, &waitForAnalysis, &QEventLoop::quit);
            waitForAnalysis.exec();
        }
        if (reshapeField >= 0) {
            window.applyReshapeFromCli(reshapeField, reshapeValue);
            QEventLoop waitForGeometry;
            QTimer::singleShot(1500, &waitForGeometry, &QEventLoop::quit);
            waitForGeometry.exec();
        }
        if (maskPreviewMask >= 0) {
            window.previewMaskFromCli(maskPreviewMask, maskPreviewSemantic);
        }
        if (!window.waitForReady()) return 5;
        if (!exportPath.isEmpty() && !window.exportFromCli(exportPath)) {
            return 3;
        }
        if (!exportPath.isEmpty() && grabPath.isEmpty()) {
            return 0;
        }
        if (!grabPath.isEmpty()) {
            if (!projectPath.isEmpty() && grabDelayMs == 0) {
                QEventLoop waitForThumbnails;
                QTimer::singleShot(300, &waitForThumbnails, &QEventLoop::quit);
                waitForThumbnails.exec();
            }
            return window.grab().save(grabPath) ? 0 : 6;
        }
    }
    if (!grabPath.isEmpty()) {
        QEventLoop waitForUi;
        QTimer::singleShot(300, &waitForUi, &QEventLoop::quit);
        waitForUi.exec();
        return window.grab().save(grabPath) ? 0 : 6;
    }
    if (showMaskList) {
        QTimer::singleShot(1000, &window,
                           [&window] { window.showMaskListFromCli(); });
    }
    return app.exec();
}
