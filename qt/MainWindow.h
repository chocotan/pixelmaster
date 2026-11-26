#pragma once

#include "ProjectStore.h"
#include "AiRuntime.h"

#include <QJsonObject>
#include <QMainWindow>
#include <QImage>
#include <QPointF>
#include <QSet>
#include <QStringList>
#include <QVector>
#include <QByteArray>

class QCloseEvent;
class AdjustmentPanel;
class QAction;
class CanvasPanel;
class FilmstripPanel;
class GalleryPanel;
class HistogramWidget;
class LocalTonePanel;
class CropPanel;
class CropOverlay;
class PresetPanel;
class PortraitPanel;
class QLabel;
class QLineEdit;
class QListWidget;
class QListWidgetItem;
class QPushButton;
class QToolButton;
class QStackedWidget;
class QThreadPool;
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
    void previewMaskFromCli(int mask, int semantic);
    void applyPortraitFromCli(int field, int value);
    void applyReshapeFromCli(int field, int value);
    /// Self-test hook: set the master curve to (0,0)-(0.5,midY)-(1,1).
    void applyCurveFromCli(int channel, double midY);
    /// Self-test hook: create a custom mask (0 radial, 1 linear, 2 brush)
    /// with default geometry and select it.
    void applyCustomFromCli(int type);
    bool exportFromCli(const QString &path);
    void setRightTabFromCli(int index);
    void showMaskListFromCli();
    void setZoomFromCli(qreal zoom);
    bool waitForReady(int timeoutMs = 120000);

private:
    QWidget *buildSidebar();
    QWidget *buildTopBar();
    QWidget *buildEditorPage();
    void refreshSidebar();
    void updateTopBar();
    void updateCameraMeta();
    void exportPhoto();
    void buildCentral();
    void buildStatusBar();
    void openPhoto();
    void createProject();
    void renameProject(const QString &path);
    void deleteProject(const QString &path);
    void importPhotosToProject(const QString &projectPath = {});
    void importFolderToProject(const QString &projectPath = {});
    void importFolderAsProject();
    void removePhotoFromProject(int index);
    void handleDroppedPaths(const QStringList &paths);
    void showLibraryView();
    void showEditor();
    bool loadProject(const QString &path);
    bool loadProjectInView(const QString &path, bool stayInLibrary);
    bool selectPhoto(int index);
    void completePhotoOpen(const QString &path, bool success);
    void finishPhotoSelection(int index, const QString &path);
    bool hasProjectPhoto() const;
    bool hasActivePhoto() const;
    QJsonObject activePhotoParams() const;
    void setActivePhotoParam(const QString &key, double value);
    void setActivePhotoObjectParam(const QString &key, const QJsonObject &value);
    void setActivePhotoArrayParam(const QString &key, const QJsonArray &value);
    void setActivePhotoHsl(int sector, int component, double value);
    void setActivePhotoCurve(int channel, const QJsonArray &points);
    void persistAdjustment(int field, int value);
    void persistHsl(int sector, int component, int value);
    void persistLocal(int field, int value);
    void persistCurrentLocalSlot();
    void loadLocalSelection(int mask, int semantic);
    // Custom mask management (mask7..14 == custom slots 0..7, semantic 0).
    QJsonObject localMasksObject() const;
    void storeLocalMasksObject(const QJsonObject &localMasks);
    int currentLocalRecord() const; // 0..109, -1 when no record selected
    void refreshCustomList();
    void selectCustomSlot(int slot);
    void createCustomMask(int type, const QJsonObject &seed);
    void deleteCustomMask(int slot);
    void armCustomTool(int tool);
    void installCustomEditHooks();
    void applyToolParamsToSelection();
    QSize customBankSize() const;
    void rebuildCustomBank();
    void uploadLocalCurves(const QJsonObject &localMasks);
    void showCustomOverlay(int slot); // sticky red overlay for a custom slot
    QJsonObject dragMaskDraft() const; // live geometry while dragging
    void persistPortrait(int field, int value);
    void startAnalysis(const QString &path, bool forceRefresh = false);
    void applyAnalysis(PmAnalysisResult *result);
    void uploadCachedAnalysisMasks();
    void updateMaskOverlay();
    void updateMaskOverlay(int mask, int semantic);
    void buildFaceThumbs();
    void uploadPortraitMask();
    void uploadReshapeGeometry();
    void scheduleProjectSave();
    bool saveProjectNow();
    QWidget *buildHistoryPanel();
    void refreshHistory();
    void applyHistory(const QString &action, int step = -1);
    void restoreCurrentPhoto(bool replayAnalysis = true);
    bool beginCrop();
    void finishCrop(bool apply, const QJsonObject &crop = {});
    void openBatchExport();

    GalleryPanel *gallery_ = nullptr;
    QStackedWidget *pages_ = nullptr;
    QWidget *editorPage_ = nullptr;
    QWidget *sidebar_ = nullptr;
    QWidget *inspector_ = nullptr;
    QWidget *histogramBox_ = nullptr;
    QListWidget *projectList_ = nullptr;
    QLineEdit *projectSearch_ = nullptr;
    QLabel *sidebarCount_ = nullptr;
    QLabel *topTitle_ = nullptr;
    QLabel *topMeta_ = nullptr;
    QPushButton *backButton_ = nullptr;
    QPushButton *libraryMode_ = nullptr;
    QPushButton *refineMode_ = nullptr;
    QStackedWidget *rightStack_ = nullptr;
    QToolButton *tabButtons_[6] = {};
    HistogramWidget *histogram_ = nullptr;
    QAction *backAction_ = nullptr;
    QAction *importAction_ = nullptr;
    QAction *exportAction_ = nullptr;
    QAction *reanalyzeAction_ = nullptr;
    QAction *undoAction_ = nullptr;
    QAction *redoAction_ = nullptr;
    QAction *batchExportAction_ = nullptr;
    QListWidget *historyList_ = nullptr;
    CropPanel *crop_ = nullptr;
    CropOverlay *cropOverlay_ = nullptr;
    PresetPanel *presets_ = nullptr;
    bool cropPreviewReady_ = false;
    CanvasPanel *canvas_ = nullptr;
    AdjustmentPanel *adjustments_ = nullptr;
    LocalTonePanel *localTone_ = nullptr;
    PortraitPanel *portrait_ = nullptr;
    FilmstripPanel *filmstrip_ = nullptr;
    QLabel *cameraMeta_ = nullptr;
    QLabel *historyCountLabel_ = nullptr;
    QLabel *statusLabel_ = nullptr;
    QLabel *statusMetaLabel_ = nullptr;
    QTimer *projectSaveTimer_ = nullptr;
    ProjectStore project_;
    int currentPhotoIndex_ = -1;
    QJsonObject singlePhotoParams_;
    int pendingPhotoIndex_ = -2;
    QString pendingPhotoPath_;
    QWidget *pendingPhotoPage_ = nullptr;
    QString currentPhotoPath_;
    AiRuntime ai_;
    PmAnalyzer *analyzer_ = nullptr;
    QThreadPool *analysisPool_ = nullptr;
    int analysisGeneration_ = 0;
    int portraitMaskGeneration_ = 0;
    int geometryGeneration_ = 0;
    int activeFace_ = -1;
    int hslTargetSector_ = -1;
    int hslTargetComponent_ = 0;
    int hslTargetStart_ = 0;
    QByteArray localMaskBank_;
    QVector<uint32_t> retouchRects_;
    QByteArray retouchRgba_;
    int localMaskWidth_ = 0;
    int localMaskHeight_ = 0;
    QByteArray customMaskBank_;
    int customMaskWidth_ = 0;
    int customMaskHeight_ = 0;
    int customBankGeneration_ = 0;
    int pendingSidecars_ = 0;
    QSet<int> uploadedLocalCurves_; // record*4+channel currently in the engine
    enum class DragMode : int {
        Idle = -1,
        Creating = -2,
        SuppressReinstall = -3,
    };
    // Non-negative values identify the custom-mask slot being edited.
    DragMode dragSlot_ = DragMode::Idle;
    int dragHandle_ = -1; // 0 center/p0, 1 horizontal radius/p1, 2 vertical radius
    QPointF dragAnchor_;  // normalized press point
    QSizeF dragRadius_;   // live radial radii
    QPointF dragPoint_;   // live linear endpoint / latest brush point
    QVector<QPointF> brushStroke_;
    int currentLtMask_ = 0;
    int currentLtSemantic_ = 0;
    QVector<float> faceBoxes_; // normalized x0,y0,x1,y1 per detected face
    int slotFaces_[4] = {-1, -1, -1, -1}; // person slot -> face index
    QImage canvasFrame_;
    bool faceThumbsDirty_ = false;
    PmReshape reshape_ = {};
    // Brush cursor ring state (normalized image coords, -1 hides).
    QPointF brushCursor_;
    bool brushCursorValid_ = false;

protected:
    bool eventFilter(QObject *watched, QEvent *event) override;
    void closeEvent(QCloseEvent *event) override;
    void resizeEvent(QResizeEvent *event) override;
};
