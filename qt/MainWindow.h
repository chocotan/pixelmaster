#pragma once

#include "ProjectStore.h"

#include <QMainWindow>
#include <QStringList>

class AdjustmentPanel;
class CanvasPanel;
class FilmstripPanel;
class GalleryPanel;
class LocalTonePanel;
class PortraitPanel;
class QLabel;
class QTabWidget;
class QTimer;

class MainWindow final : public QMainWindow {
    Q_OBJECT

public:
    explicit MainWindow(QWidget *parent = nullptr);
    ~MainWindow() override;
    bool openPhotoFromCli(const QString &path);
    bool openProjectFromCli(const QString &path);
    bool importPhotosFromCli(const QStringList &paths);
    void applyAdjustmentFromCli(int field, int value);
    void applyHslFromCli(int sector, int component, int value);
    void applyLocalFromCli(int field, int value);
    void applyPortraitFromCli(int field, int value);
    bool exportFromCli(const QString &path);

private:
    void buildToolBar();
    void buildCentral();
    void buildStatusBar();
    void openPhoto();
    void createProject();
    void loadProject(const QString &path);
    void selectPhoto(int index);
    void persistAdjustment(int field, int value);
    void persistHsl(int sector, int component, int value);
    void persistLocal(int field, int value);
    void persistPortrait(int field, int value);
    void scheduleProjectSave();
    void saveProjectNow();

    GalleryPanel *gallery_ = nullptr;
    CanvasPanel *canvas_ = nullptr;
    AdjustmentPanel *adjustments_ = nullptr;
    LocalTonePanel *localTone_ = nullptr;
    PortraitPanel *portrait_ = nullptr;
    QTabWidget *rightTabs_ = nullptr;
    FilmstripPanel *filmstrip_ = nullptr;
    QLabel *statusLabel_ = nullptr;
    QTimer *projectSaveTimer_ = nullptr;
    ProjectStore project_;
    int currentPhotoIndex_ = -1;
};
