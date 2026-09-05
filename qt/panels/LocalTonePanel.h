#pragma once

#include "pm_engine.h"

#include <QPixmap>
#include <QPointF>
#include <QVector>
#include <QWidget>

class CurveWidget;
class HslGrid;
class QLabel;
class QMenu;
class QScrollArea;
class QToolButton;
class QVBoxLayout;
class ResetSlider;
class ToolGroup;

class LocalTonePanel final : public QWidget {
    Q_OBJECT

public:
    explicit LocalTonePanel(QWidget *parent = nullptr);
    void setAdjustments(const PmAdjustments &adjustments);
    /// mask: 0 none, 1 all people, 2 background, 3..6 person slots,
    /// 7..14 custom slots 0..7 (semantic is 0 for background/custom).
    void setSelection(int mask, int semantic);
    /// Face thumbnails per person slot (0..3); a null pixmap hides the slot.
    void setPersons(const QVector<QPixmap> &thumbs);
    void showMaskList();

    struct MaskEntry {
        int mask = 0;
        int semantic = 0;
        QString name;
    };
    void setCreatedMasks(const QVector<MaskEntry> &entries);

    struct CustomEntry {
        int slot = -1;
        int id = 0;
        QString name;
        QString type; // radial | linear | brush
        bool visible = true;
    };
    /// Rebuild the custom mask list (selection kept via setSelection).
    void setCustomMasks(const QVector<CustomEntry> &entries);

    // Tool arming: -1 none, 0 radial, 1 linear, 2 brush.
    int activeTool() const { return activeTool_; }
    void setActiveTool(int tool);
    // Shows the parameter group matching the armed tool or selected mask.
    void setToolContext(int type);
    // Tool parameters (feather/invert shared by radial+linear).
    int toolFeather() const;
    bool toolInvert() const;
    int brushSize() const;    // 1..100 slider units
    int brushFeather() const; // 0..100
    int brushFlow() const;    // 1..100
    bool brushErase() const;
    void setToolParams(int feather, bool invert, int brushSize,
                       int brushFeather, int brushFlow, bool erase);

    // Per-record local curve / HSL editors.
    void setCurvePoints(int channel, const QVector<QPointF> &points);
    QVector<QPointF> curvePoints(int channel) const;
    void setHslValue(int sector, int component, int value);
    int hslValue(int sector, int component) const;

signals:
    void localChanged(int field, int value);
    /// Hover preview: mask uses the lt_mask encoding (1 all, 2 background,
    /// 3..6 person slots, 7..14 custom slots), semantic 0..16.
    void maskHovered(int mask, int semantic);
    void maskUnhovered();
    void customScopeActivated();
    void customToolArmed(int tool); // -1 when disarmed
    void customSelected(int slot);
    void customDeleted(int slot);
    void customRenamed(int slot, const QString &name);
    void customVisibilityChanged(int slot, bool visible);
    void toolParamsChanged();
    void localCurveChanged(int channel, const QVector<QPointF> &points);
    void localHslChanged(int sector, int component, int value);

protected:
    bool eventFilter(QObject *watched, QEvent *event) override;

private:
    void addSlider(const QString &name, int field);
    QToolButton *addChip(QWidget *parent, const QString &text, bool checked,
                         std::function<void()> onSelect);
    int personMask() const; // lt_mask value for the selected person/all
    int currentMask() const; // lt_mask for the whole selection incl. custom
    void updateSectionVisibility();
    void updateContext(); // "正在调整：…" line
    void setScope(int scope); // 0 主体 1 背景 2 自定义 (UI only, no signals)
    void syncToolMenu();
    void rebuildMaskListMenu();

    QScrollArea *scroll_ = nullptr;
    QWidget *personRow_ = nullptr;
    QWidget *semanticSection_ = nullptr;
    QLabel *maskEmpty_ = nullptr;
    QLabel *contextLabel_ = nullptr;
    QToolButton *maskCreate_ = nullptr;
    QToolButton *maskList_ = nullptr;
    QMenu *maskListMenu_ = nullptr;
    QVector<QAction *> toolActions_;
    QVBoxLayout *customListLayout_ = nullptr;
    QToolButton *scopeChips_[3] = {};       // 主体 / 背景 / 自定义
    QToolButton *personAll_ = nullptr;      // 所有人
    QToolButton *personChips_[4] = {};      // person slots 0..3
    QToolButton *semanticChips_[PM_LOCAL_ADJUSTMENT_SEMANTICS] = {}; // semantic ABI
    QWidget *shapeParams_ = nullptr;        // radial/linear params
    QWidget *brushParams_ = nullptr;        // brush params
    ResetSlider *featherSlider_ = nullptr;
    QToolButton *invertToggle_ = nullptr;
    ResetSlider *brushSizeSlider_ = nullptr;
    ResetSlider *brushFeatherSlider_ = nullptr;
    ResetSlider *brushFlowSlider_ = nullptr;
    QToolButton *eraseToggle_ = nullptr;
    CurveWidget *curve_ = nullptr;
    HslGrid *hsl_ = nullptr;
    ToolGroup *toneGroup_ = nullptr;
    ToolGroup *curveGroup_ = nullptr;
    ToolGroup *hslGroup_ = nullptr;
    ResetSlider *sliders_[12] = {};
    QLabel *valueLabels_[12] = {};
    QVector<QWidget *> customRows_;
    QVector<MaskEntry> createdMasks_;
    QVector<CustomEntry> customEntries_;
    QStringList semanticNames_;
    QWidget *hoveredMaskRow_ = nullptr;
    int currentPersonSlot_ = -1;            // -1 = 所有人
    int currentSemantic_ = 0;
    int currentCustomSlot_ = -1;            // -1 = none selected
    int activeTool_ = -1;
};
