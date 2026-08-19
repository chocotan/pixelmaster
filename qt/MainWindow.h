#pragma once

#include <QMainWindow>

class AdjustmentPanel;
class CanvasPanel;
class FilmstripPanel;
class GalleryPanel;
class QLabel;

class MainWindow final : public QMainWindow {
    Q_OBJECT

public:
    explicit MainWindow(QWidget *parent = nullptr);
    bool openPhotoFromCli(const QString &path);
    void applyAdjustmentFromCli(int field, int value);
    void applyHslFromCli(int sector, int component, int value);
    bool exportFromCli(const QString &path);

private:
    void buildToolBar();
    void buildCentral();
    void buildStatusBar();
    void openPhoto();

    GalleryPanel *gallery_ = nullptr;
    CanvasPanel *canvas_ = nullptr;
    AdjustmentPanel *adjustments_ = nullptr;
    FilmstripPanel *filmstrip_ = nullptr;
    QLabel *statusLabel_ = nullptr;
};
