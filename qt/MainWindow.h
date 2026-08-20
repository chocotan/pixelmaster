#pragma once

#include "ProjectStore.h"
#include "pm_ai.h"

#include <QMainWindow>
#include <QStringList>

class AdjustmentPanel;
class QAction;
class CanvasPanel;
class FilmstripPanel;
class GalleryPanel;
class LocalTonePanel;
class PortraitPanel;
class QLabel;
class QTabWidget;
class QStackedWidget;
class QThreadPool;
class QToolBar;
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
    void setRightTabFromCli(int index);
    void setZoomFromCli(qreal zoom);

private:
    void buildToolBar();
    void buildCentral();
    void buildStatusBar();
    void openPhoto();
    void createProject();
    void deleteProject(const QString &path);
    void showProjectManager();
    void showEditor();
    void loadProject(const QString &path);
    void selectPhoto(int index);
    void persistAdjustment(int field, int value);
    void persistHsl(int sector, int component, int value);
    void persistLocal(int field, int value);
    void persistPortrait(int field, int value);
    void persistReshape(int field, int value);
    void startAnalysis(const QString &path);
    void applyAnalysis(PmAnalysisResult *result);
    void updateGeometry();
    void scheduleProjectSave();
    void saveProjectNow();

    GalleryPanel *gallery_ = nullptr;
    QStackedWidget *pages_ = nullptr;
    QWidget *projectPage_ = nullptr;
    QWidget *editorPage_ = nullptr;
    QAction *backAction_ = nullptr;
    QAction *importAction_ = nullptr;
    QAction *exportAction_ = nullptr;
    QToolBar *toolBar_ = nullptr;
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
    QString currentPhotoPath_;
    PmAnalyzer *analyzer_ = nullptr;
    QThreadPool *analysisPool_ = nullptr;
    int analysisGeneration_ = 0;
    int activeFace_ = -1;
    PmReshape reshape_ = {};
};
