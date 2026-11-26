#pragma once

#include "PortraitControls.h"

#include <QWidget>
#include <array>

class QComboBox;
class QLabel;
class QPushButton;
class QScrollArea;
class QSpinBox;
class QStackedWidget;
class QTabBar;
class QToolButton;
class ResetSlider;

class PortraitPanel final : public QWidget {
    Q_OBJECT
public:
    explicit PortraitPanel(QWidget *parent = nullptr);
    void setAdjustments(const PmAdjustments &adjustments);
    void setAnalysisState(int faceCount, const QString &status,
                          const std::array<int, 4> &maskFaces = {{-1, -1, -1, -1}});

signals:
    void portraitChanged(int field, int value);
    void targetChanged(int faceIndex);

private:
    void updateControlAvailability();
    void refreshGroupModifiedIndicators();
    void applyRecipe(int recipeIndex);
    int faceCount_ = 0;
    QString analysisText_;
    std::array<int, 4> maskFaces_{{-1, -1, -1, -1}};
    QComboBox *target_ = nullptr;
    QLabel *status_ = nullptr;
    QTabBar *tabs_ = nullptr;
    QStackedWidget *sections_ = nullptr;
    QToolButton *resetAllButton_ = nullptr;
    std::array<QToolButton *, 4> recipeChips_ = {};
    std::array<QPushButton *, 4> groupResets_ = {};
    std::array<QLabel *, kPortraitControls.size()> labels_ = {};
    std::array<ResetSlider *, kPortraitControls.size()> sliders_ = {};
    std::array<QSpinBox *, kPortraitControls.size()> values_ = {};
};
