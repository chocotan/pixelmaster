#pragma once

#include "AdjustmentControls.h"
#include "pm_engine.h"

#include <QImage>
#include <QPointF>
#include <QVector>
#include <QWidget>

#include <functional>

class QComboBox;
class QLabel;
class QScrollArea;
class QTabBar;
class QToolButton;
class QVBoxLayout;
class CurveWidget;
class ResetSlider;
class ToolGroup;

class AdjustmentPanel final : public QWidget {
    Q_OBJECT

public:
    explicit AdjustmentPanel(QWidget *parent = nullptr);
    // Pre-curve frame histogram for the curve editor background.
    void setCurveHistogram(const QImage &image);
    void setAdjustments(const PmAdjustments &adjustments);
    void setFieldValue(int field, int value);
    float effectiveKelvin() const;
    // RAW sources additionally expose the camera white-balance preset; all
    // sources retain editable temperature and tint controls.
    void setRawSource(bool raw);
    // Camera white balance from the decoder; kelvin <= 0 clears it.
    void setAsShotWhiteBalance(float kelvin, float tint);
    // Targeted HSL adjustment support.
    int hslComponent() const;
    int hslValue(int sector, int component) const;
    void setHslValue(int sector, int component, int value);
    // Programmatically untoggle the targeted-HSL button (mask edit takes over).
    void setHslTargetChecked(bool checked);
    // Tone curve (0=master, 1=R, 2=G, 3=B); unit-space control points.
    void setCurvePoints(int channel, const QVector<QPointF> &points);
    QVector<QPointF> curvePoints(int channel) const;

protected:
    // Combos and tab bars swallow wheel events, stalling panel scrolling;
    // forward their wheel events to the scroll area instead.
    bool eventFilter(QObject *watched, QEvent *event) override;

signals:
    void sliderChanged(int field, int value, const QString &name);
    void hslChanged(int sector, int component, int value);
    void hslTargetToggled(bool active);
    void curveChanged(int channel, const QVector<QPointF> &points);

private:
    struct Row {
        int field = -1;
        QString name;
        QWidget *container = nullptr;
        ResetSlider *slider = nullptr;
        QLabel *value = nullptr;
    };

    void refreshResetButtons();
    ToolGroup *addGroup(const QString &title, std::function<void()> reset,
                        std::function<bool()> isModified,
                        QWidget *headerExtra = nullptr);
    Row *addRow(const QString &name, int field);
    void addWhiteBalanceControls();
    void addCurveControls();
    void addHslControls();
    void loadHslComponent(int component);
    void updateRowValue(Row &row, int value);

    QScrollArea *scroll_ = nullptr;
    QVBoxLayout *currentBody_ = nullptr; // body layout receiving new rows
    QVector<ToolGroup *> groups_;
    QComboBox *wbPreset_ = nullptr;
    Row *kelvinRow_ = nullptr;
    Row *tintRow_ = nullptr;
    Row rows_[kTotalAdjustmentFields];
    float asShotKelvin_ = 0.0f;
    float asShotTint_ = 0.0f;
    CurveWidget *curve_ = nullptr;
    QTabBar *hslComponent_ = nullptr;
    QToolButton *hslTarget_ = nullptr;
    ResetSlider *hslSliders_[8] = {};
    QLabel *hslValueLabels_[8] = {};
    int hslValues_[8][3] = {{0}};
};
