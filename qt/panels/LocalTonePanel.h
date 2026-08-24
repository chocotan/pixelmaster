#pragma once

#include "pm_engine.h"

#include <QPixmap>
#include <QVector>
#include <QWidget>

class QLabel;
class QScrollArea;
class QToolButton;
class ResetSlider;

class LocalTonePanel final : public QWidget {
    Q_OBJECT

public:
    explicit LocalTonePanel(QWidget *parent = nullptr);
    void setAdjustments(const PmAdjustments &adjustments);
    void setSelection(int mask, int semantic);
    /// Face thumbnails per person slot (0..3); a null pixmap hides the slot.
    void setPersons(const QVector<QPixmap> &thumbs);

signals:
    void localChanged(int field, int value);
    /// Hover preview: mask uses the lt_mask encoding (1 all, 2 background,
    /// 3..6 person slots), semantic the lt_semantic encoding (0..4).
    void maskHovered(int mask, int semantic);
    void maskUnhovered();

protected:
    bool eventFilter(QObject *watched, QEvent *event) override;

private:
    void addSlider(const QString &name, int field);
    QToolButton *addChip(QWidget *parent, const QString &text, bool checked,
                         std::function<void()> onSelect);
    int personMask() const; // lt_mask value for the selected person/all
    void updateSectionVisibility();

    QScrollArea *scroll_ = nullptr;
    QWidget *personRow_ = nullptr;
    QWidget *semanticSection_ = nullptr;
    QToolButton *scopeChips_[3] = {};       // 主体 / 背景 / 自定义
    QToolButton *personAll_ = nullptr;      // 所有人
    QToolButton *personChips_[4] = {};      // person slots 0..3
    QToolButton *semanticChips_[5] = {};    // lt_semantic 0..4
    ResetSlider *sliders_[12] = {};
    int currentPersonSlot_ = -1;            // -1 = 所有人
    int currentSemantic_ = 0;
};
