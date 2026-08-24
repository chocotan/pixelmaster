#include "LocalTonePanel.h"

#include "ResetSlider.h"

#include <QEvent>
#include <QGridLayout>
#include <QHBoxLayout>
#include <QLabel>
#include <QPainter>
#include <QScrollArea>
#include <QSignalBlocker>
#include <QToolButton>
#include <QVBoxLayout>

namespace {
QLabel *sectionTitle(const QString &text, QWidget *parent) {
    auto *label = new QLabel(text, parent);
    label->setStyleSheet(QStringLiteral("font-weight:600;margin-top:8px;"));
    return label;
}

const QString kChipStyle = QStringLiteral(
    "QToolButton{border:1px solid #555;border-radius:10px;padding:4px 6px;"
    "color:#cccccc;background:transparent;}"
    "QToolButton:checked{background:#e6e6e6;border-color:#e6e6e6;"
    "color:#16181d;font-weight:600;}"
    "QToolButton:disabled{color:#555;border-color:#3a3a3a;}");

const QString kPersonStyle = QStringLiteral(
    "QToolButton{border:1px solid #555;border-radius:8px;padding:4px;"
    "color:#cccccc;background:transparent;}"
    "QToolButton:checked{border:2px solid #e6c15a;color:#e6c15a;"
    "font-weight:600;}");

// Round "group" glyph for the 所有人 chip, echoing the reference UI.
QPixmap allPeopleIcon() {
    QPixmap pixmap(56, 56);
    pixmap.fill(Qt::transparent);
    QPainter painter(&pixmap);
    painter.setRenderHint(QPainter::Antialiasing);
    painter.setPen(QPen(QColor(180, 180, 180), 2));
    painter.drawEllipse(2, 2, 52, 52);
    painter.drawEllipse(16, 17, 10, 10); // left head
    painter.drawEllipse(30, 17, 10, 10); // right head
    painter.drawArc(11, 28, 20, 16, 0, -180 * 16); // left shoulders
    painter.drawArc(25, 28, 20, 16, 0, -180 * 16); // right shoulders
    return pixmap;
}
} // namespace

LocalTonePanel::LocalTonePanel(QWidget *parent) : QWidget(parent) {
    scroll_ = new QScrollArea(this);
    scroll_->setWidgetResizable(true);
    auto *outer = new QVBoxLayout(this);
    outer->setContentsMargins(0, 0, 0, 0);
    outer->addWidget(scroll_);
    auto *container = new QWidget;
    auto *layout = new QVBoxLayout(container);
    layout->setContentsMargins(8, 8, 8, 8);
    layout->setSpacing(6);
    scroll_->setWidget(container);

    // AI 选区: 主体/背景/自定义 scope, person picker, then semantic masks.
    layout->addWidget(sectionTitle(tr("AI 选区"), container));
    auto *scopeRow = new QHBoxLayout;
    scopeRow->setSpacing(6);
    const QStringList scopeNames = {tr("主体"), tr("背景"), tr("自定义")};
    for (int index = 0; index < scopeNames.size(); ++index) {
        auto *chip = new QToolButton(container);
        chip->setText(scopeNames[index]);
        chip->setCheckable(true);
        chip->setStyleSheet(kChipStyle);
        chip->setSizePolicy(QSizePolicy::Expanding, QSizePolicy::Preferred);
        scopeChips_[index] = chip;
        scopeRow->addWidget(chip);
    }
    scopeChips_[2]->setEnabled(false);
    scopeChips_[2]->setToolTip(tr("画笔自定义蒙版开发中"));
    layout->addLayout(scopeRow);
    connect(scopeChips_[0], &QToolButton::clicked, this, [this](bool checked) {
        if (checked) scopeChips_[1]->setChecked(false);
        updateSectionVisibility();
        emit localChanged(0, checked ? personMask() : 0);
    });
    connect(scopeChips_[1], &QToolButton::clicked, this, [this](bool checked) {
        if (checked) scopeChips_[0]->setChecked(false);
        updateSectionVisibility();
        emit localChanged(0, checked ? 2 : 0);
    });

    personRow_ = new QWidget(container);
    auto *personLayout = new QHBoxLayout(personRow_);
    personLayout->setContentsMargins(0, 0, 0, 0);
    personLayout->setSpacing(8);
    personAll_ = new QToolButton(personRow_);
    personAll_->setToolButtonStyle(Qt::ToolButtonTextUnderIcon);
    personAll_->setIcon(allPeopleIcon());
    personAll_->setIconSize({56, 56});
    personAll_->setText(tr("所有人"));
    personAll_->setCheckable(true);
    personAll_->setAutoExclusive(true);
    personAll_->setChecked(true);
    personAll_->setStyleSheet(kPersonStyle);
    personAll_->installEventFilter(this);
    personLayout->addWidget(personAll_);
    connect(personAll_, &QToolButton::clicked, this, [this] {
        currentPersonSlot_ = -1;
        scopeChips_[0]->setChecked(true);
        scopeChips_[1]->setChecked(false);
        updateSectionVisibility();
        emit localChanged(0, 1);
    });
    for (int slot = 0; slot < 4; ++slot) {
        auto *chip = new QToolButton(personRow_);
        chip->setToolButtonStyle(Qt::ToolButtonTextUnderIcon);
        chip->setIconSize({56, 56});
        chip->setText(tr("人物 %1").arg(slot + 1));
        chip->setCheckable(true);
        chip->setAutoExclusive(true);
        chip->setStyleSheet(kPersonStyle);
        chip->setVisible(false);
        chip->installEventFilter(this);
        personChips_[slot] = chip;
        personLayout->addWidget(chip);
        connect(chip, &QToolButton::clicked, this, [this, slot] {
            currentPersonSlot_ = slot;
            scopeChips_[0]->setChecked(true);
            scopeChips_[1]->setChecked(false);
            updateSectionVisibility();
            emit localChanged(0, 3 + slot);
        });
    }
    personLayout->addStretch();
    layout->addWidget(personRow_);

    // 常用蒙版: which semantic part (lt_semantic 0..4).
    semanticSection_ = new QWidget(container);
    auto *semanticLayout = new QVBoxLayout(semanticSection_);
    semanticLayout->setContentsMargins(0, 0, 0, 0);
    semanticLayout->setSpacing(6);
    semanticLayout->addWidget(sectionTitle(tr("常用蒙版"), semanticSection_));
    auto *semanticGrid = new QGridLayout;
    semanticGrid->setSpacing(6);
    const QStringList semanticNames = {tr("全部人物"), tr("面部皮肤"),
                                       tr("全部皮肤"), tr("全部衣服"),
                                       tr("头发")};
    const int gridOrder[5] = {0, 3, 1, 2, 4}; // 人物/衣服, 面部/全部皮肤, 头发
    for (int cell = 0; cell < 5; ++cell) {
        const int index = gridOrder[cell];
        auto *chip = addChip(semanticSection_, semanticNames[index], index == 0,
                             [this, index] {
                                 currentSemantic_ = index;
                                 emit localChanged(1, index);
                             });
        chip->installEventFilter(this);
        semanticChips_[index] = chip;
        semanticGrid->addWidget(chip, cell / 2, cell % 2);
    }
    semanticLayout->addLayout(semanticGrid);
    layout->addWidget(semanticSection_);

    layout->addWidget(sectionTitle(tr("局部影调"), container));
    const QStringList names = {tr("曝光"), tr("对比度"), tr("亮度"), tr("高光"),
                               tr("阴影"), tr("白色"),   tr("黑色"), tr("纹理"),
                               tr("清晰度"), tr("祛雾"), tr("鲜艳度"), tr("饱和度")};
    for (int index = 0; index < names.size(); ++index) {
        addSlider(names[index], index + 2);
    }
    layout->addStretch();
    setPersons({});
    setSelection(0, 0);
}

QToolButton *LocalTonePanel::addChip(QWidget *parent, const QString &text,
                                     bool checked,
                                     std::function<void()> onSelect) {
    auto *chip = new QToolButton(parent);
    chip->setText(text);
    chip->setCheckable(true);
    chip->setAutoExclusive(true);
    chip->setChecked(checked);
    chip->setStyleSheet(kChipStyle);
    connect(chip, &QToolButton::clicked, this,
            [onSelect = std::move(onSelect)] { onSelect(); });
    return chip;
}

void LocalTonePanel::addSlider(const QString &name, int field) {
    auto *container = scroll_->widget();
    auto *layout = qobject_cast<QVBoxLayout *>(container->layout());
    auto *row = new QHBoxLayout;
    auto *label = new QLabel(name, container);
    label->setFixedWidth(56);
    auto *slider = new ResetSlider(Qt::Horizontal, container);
    sliders_[field - 2] = slider;
    row->addWidget(label);
    row->addWidget(slider, 1);
    layout->addLayout(row);
    connect(slider, &QSlider::valueChanged, this,
            [this, field](int value) { emit localChanged(field, value); });
}

int LocalTonePanel::personMask() const {
    if (!scopeChips_[0]->isChecked()) return 0;
    return currentPersonSlot_ < 0 ? 1 : 3 + currentPersonSlot_;
}

void LocalTonePanel::updateSectionVisibility() {
    const bool subject = scopeChips_[0]->isChecked();
    personRow_->setVisible(subject);
    semanticSection_->setVisible(subject);
}

void LocalTonePanel::setSelection(int mask, int semantic) {
    mask = qBound(0, mask, 6);
    semantic = qBound(0, semantic, 4);
    currentPersonSlot_ = mask >= 3 ? mask - 3 : -1;
    currentSemantic_ = semantic;
    const bool subject = mask == 1 || mask >= 3;
    const QSignalBlocker blockScope0(scopeChips_[0]);
    const QSignalBlocker blockScope1(scopeChips_[1]);
    scopeChips_[0]->setChecked(subject);
    scopeChips_[1]->setChecked(mask == 2);
    {
        const QSignalBlocker blocker(personAll_);
        personAll_->setChecked(mask == 1);
    }
    for (int slot = 0; slot < 4; ++slot) {
        const QSignalBlocker blocker(personChips_[slot]);
        personChips_[slot]->setChecked(mask == 3 + slot);
    }
    for (int index = 0; index < 5; ++index) {
        const QSignalBlocker blocker(semanticChips_[index]);
        semanticChips_[index]->setChecked(index == semantic);
    }
    updateSectionVisibility();
}

void LocalTonePanel::setPersons(const QVector<QPixmap> &thumbs) {
    for (int slot = 0; slot < 4; ++slot) {
        const bool used = slot < thumbs.size() && !thumbs[slot].isNull();
        personChips_[slot]->setVisible(used);
        if (used) personChips_[slot]->setIcon(thumbs[slot]);
    }
}

bool LocalTonePanel::eventFilter(QObject *watched, QEvent *event) {
    if (event->type() == QEvent::Enter || event->type() == QEvent::Leave) {
        const bool enter = event->type() == QEvent::Enter;
        if (watched == personAll_) {
            if (enter) emit maskHovered(1, 0);
            else emit maskUnhovered();
        } else {
            for (int slot = 0; slot < 4; ++slot) {
                if (watched == personChips_[slot]) {
                    if (enter) emit maskHovered(3 + slot, 0);
                    else emit maskUnhovered();
                    break;
                }
            }
            for (int index = 0; index < 5; ++index) {
                if (watched == semanticChips_[index]) {
                    if (enter) emit maskHovered(personMask(), index);
                    else emit maskUnhovered();
                    break;
                }
            }
        }
    }
    return QWidget::eventFilter(watched, event);
}

void LocalTonePanel::setAdjustments(const PmAdjustments &adjustments) {
    setSelection(qRound(adjustments.lt_mask), qRound(adjustments.lt_semantic));
    const int values[12] = {
        qRound(adjustments.lt_exposure / 5.0f * 100.0f),
        qRound(adjustments.lt_contrast), qRound(adjustments.lt_brightness),
        qRound(adjustments.lt_highlights), qRound(adjustments.lt_shadows),
        qRound(adjustments.lt_whites), qRound(adjustments.lt_blacks),
        qRound(adjustments.lt_texture), qRound(adjustments.lt_clarity),
        qRound(adjustments.lt_dehaze), qRound(adjustments.lt_vibrance),
        qRound(adjustments.lt_saturation)};
    for (int index = 0; index < 12; ++index) {
        const QSignalBlocker blocker(sliders_[index]);
        sliders_[index]->setValue(qBound(-100, values[index], 100));
    }
}
