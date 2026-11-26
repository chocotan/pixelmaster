#include "LocalTonePanel.h"

#include "Theme.h"

#include "CurveWidget.h"
#include "HslGrid.h"
#include "ResetSlider.h"
#include "ToolGroup.h"

#include <QAction>
#include <QCursor>
#include <QEvent>
#include <QFrame>
#include <QGridLayout>
#include <QHash>
#include <QHBoxLayout>
#include <QInputDialog>
#include <QLabel>
#include <QMenu>
#include <QMouseEvent>
#include <QPainter>
#include <QScrollArea>
#include <QSignalBlocker>
#include <QStackedWidget>
#include <QTabWidget>
#include <QStyle>
#include <QTimer>
#include <QToolButton>
#include <QVBoxLayout>
#include <QWidgetAction>

#include <array>
#include <cmath>

namespace {
QLabel *caption(const QString &text, QWidget *parent) {
    auto *label = new QLabel(text, parent);
    label->setObjectName(QStringLiteral("sectionCaption"));
    return label;
}

bool isAvailableSemantic(int semantic) {
    return semantic >= 0 && semantic < PM_LOCAL_ADJUSTMENT_SEMANTICS &&
           semantic != 11 && semantic != 13;
}

constexpr int kSemanticIndices[] = {0, 1, 4, 3, 5, 6, 16, 15, 8, 9};
constexpr int kSemanticCount = int(std::size(kSemanticIndices));

// Round "group" glyph for the 所有人 chip, echoing the reference UI.
QPixmap allPeopleIcon() {
    QPixmap pixmap(56, 56);
    pixmap.fill(Qt::transparent);
    QPainter painter(&pixmap);
    painter.setRenderHint(QPainter::Antialiasing);
    painter.setPen(QPen(QColor(Theme::Colors::kMuted), 2));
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
    scroll_->setFrameShape(QFrame::NoFrame);
    scroll_->setHorizontalScrollBarPolicy(Qt::ScrollBarAlwaysOff);
    auto *outer = new QVBoxLayout(this);
    outer->setContentsMargins(0, 0, 0, 0);
    outer->addWidget(scroll_);
    auto *container = new QWidget;
    auto *layout = new QVBoxLayout(container);
    layout->setContentsMargins(0, 0, 0, 0);
    layout->setSpacing(0);
    scroll_->setWidget(container);

    // ----- Mask section (prototype: local-toolbar + mask-list + context) --
    auto *top = new QWidget(container);
    auto *topLayout = new QVBoxLayout(top);
    topLayout->setContentsMargins(14, 10, 14, 10);
    topLayout->setSpacing(8);

    auto *toolbar = new QHBoxLayout;
    toolbar->setSpacing(8);
    auto *title = new QLabel(tr("蒙版"), top);
    title->setObjectName(QStringLiteral("localToolbarTitle"));
    toolbar->addWidget(title);
    toolbar->addStretch();
    maskList_ = new QToolButton(top);
    maskList_->setObjectName(QStringLiteral("maskList"));
    maskList_->setText(tr("蒙版列表"));
    maskList_->setPopupMode(QToolButton::InstantPopup);
    maskList_->setToolTip(tr("显示所有 AI 与自定义蒙版"));
    maskListMenu_ = new QMenu(maskList_);
    maskListMenu_->setObjectName(QStringLiteral("maskListMenu"));
    maskList_->setMenu(maskListMenu_);
    connect(maskListMenu_, &QMenu::aboutToShow, this,
            &LocalTonePanel::rebuildMaskListMenu);
    toolbar->addWidget(maskList_);
    maskCreate_ = new QToolButton(top);
    maskCreate_->setObjectName(QStringLiteral("maskCreate"));
    maskCreate_->setText(tr("创建蒙版"));
    maskCreate_->setPopupMode(QToolButton::InstantPopup);
    maskCreate_->setToolTip(tr("创建或重新进入 径向/线性/画笔 蒙版绘制"));
    auto *menu = new QMenu(maskCreate_);
    const QStringList toolNames = {tr("径向渐变"), tr("线性渐变"), tr("画笔")};
    for (int tool = 0; tool < toolNames.size(); ++tool) {
        QAction *action = menu->addAction(toolNames[tool]);
        action->setCheckable(true);
        toolActions_.append(action);
        connect(action, &QAction::toggled, this, [this, tool](bool checked) {
            if (checked) {
                activeTool_ = tool;
                if (tool != 2) currentCustomSlot_ = -1;
                syncToolMenu();
                setScope(2); // drawing always lands in the custom scope
                setToolContext(tool);
                updateSectionVisibility();
                emit customToolArmed(tool);
            } else if (activeTool_ == tool) {
                activeTool_ = -1;
                syncToolMenu();
                setToolContext(-1);
                updateSectionVisibility();
                emit customToolArmed(-1);
            }
        });
    }
    maskCreate_->setMenu(menu);
    toolbar->addWidget(maskCreate_);
    topLayout->addLayout(toolbar);

    // AI 蒙版: 主体/背景/自定义 scope, person picker, then semantic masks.
    topLayout->addWidget(caption(tr("AI 蒙版"), top));
    auto *scopeRow = new QHBoxLayout;
    scopeRow->setSpacing(6);
    const QStringList scopeNames = {tr("主体"), tr("背景"), tr("自定义")};
    for (int index = 0; index < scopeNames.size(); ++index) {
        auto *chip = new QToolButton(top);
        chip->setText(scopeNames[index]);
        chip->setCheckable(true);
        chip->setObjectName(QStringLiteral("chip"));
        chip->setSizePolicy(QSizePolicy::Expanding, QSizePolicy::Preferred);
        scopeChips_[index] = chip;
        chip->installEventFilter(this);
        scopeRow->addWidget(chip);
    }
    topLayout->addLayout(scopeRow);
    connect(scopeChips_[0], &QToolButton::clicked, this, [this](bool checked) {
        if (checked) {
            scopeChips_[1]->setChecked(false);
            scopeChips_[2]->setChecked(false);
            currentCustomSlot_ = -1;
        }
        updateSectionVisibility();
        emit localChanged(0, checked ? personMask() : 0);
    });
    connect(scopeChips_[1], &QToolButton::clicked, this, [this](bool checked) {
        if (checked) {
            scopeChips_[0]->setChecked(false);
            scopeChips_[2]->setChecked(false);
            currentCustomSlot_ = -1;
        }
        updateSectionVisibility();
        emit localChanged(0, checked ? 2 : 0);
    });
    connect(scopeChips_[2], &QToolButton::clicked, this, [this](bool checked) {
        if (checked) {
            scopeChips_[0]->setChecked(false);
            scopeChips_[1]->setChecked(false);
        } else {
            currentCustomSlot_ = -1;
        }
        updateSectionVisibility();
        if (checked) {
            emit customScopeActivated();
        } else {
            emit localChanged(0, 0);
        }
    });

    personRow_ = new QWidget(top);
    auto *personLayout = new QHBoxLayout(personRow_);
    personLayout->setContentsMargins(0, 0, 0, 0);
    personLayout->setSpacing(8);
    personAll_ = new QToolButton(personRow_);
    personAll_->setToolButtonStyle(Qt::ToolButtonTextUnderIcon);
    personAll_->setIcon(allPeopleIcon());
    personAll_->setIconSize({48, 48});
    personAll_->setText(tr("所有人"));
    personAll_->setCheckable(true);
    personAll_->setAutoExclusive(true);
    personAll_->setChecked(true);
    personAll_->setObjectName(QStringLiteral("personChip"));
    personAll_->installEventFilter(this);
    personLayout->addWidget(personAll_);
    connect(personAll_, &QToolButton::clicked, this, [this] {
        currentPersonSlot_ = -1;
        scopeChips_[0]->setChecked(true);
        scopeChips_[1]->setChecked(false);
        scopeChips_[2]->setChecked(false);
        currentCustomSlot_ = -1;
        updateSectionVisibility();
        emit localChanged(0, 1);
    });
    for (int slot = 0; slot < 4; ++slot) {
        auto *chip = new QToolButton(personRow_);
        chip->setToolButtonStyle(Qt::ToolButtonTextUnderIcon);
        chip->setIconSize({48, 48});
        chip->setText(tr("人物 %1").arg(slot + 1));
        chip->setCheckable(true);
        chip->setAutoExclusive(true);
        chip->setObjectName(QStringLiteral("personChip"));
        chip->setVisible(false);
        chip->installEventFilter(this);
        personChips_[slot] = chip;
        personLayout->addWidget(chip);
        connect(chip, &QToolButton::clicked, this, [this, slot] {
            currentPersonSlot_ = slot;
            scopeChips_[0]->setChecked(true);
            scopeChips_[1]->setChecked(false);
            scopeChips_[2]->setChecked(false);
            currentCustomSlot_ = -1;
            updateSectionVisibility();
            emit localChanged(0, 3 + slot);
        });
    }
    personLayout->addStretch();
    topLayout->addWidget(personRow_);

    // 常用蒙版: which semantic part (lt_semantic 0..16).
    semanticSection_ = new QWidget(top);
    auto *semanticLayout = new QVBoxLayout(semanticSection_);
    semanticLayout->setContentsMargins(0, 0, 0, 0);
    semanticLayout->setSpacing(6);
    semanticLayout->addWidget(caption(tr("常用蒙版"), semanticSection_));
    auto *semanticGrid = new QGridLayout;
    semanticGrid->setSpacing(6);
    semanticNames_ = {
        tr("整个人"),     tr("全部衣服"),   tr("身体皮肤"),
        tr("面部皮肤"),   tr("头发"),       tr("眉毛"),
        tr("眼珠"),       tr("眼白"),       tr("嘴唇"),
        tr("牙齿")};
    for (int position = 0; position < semanticNames_.size(); ++position) {
        const int semantic = kSemanticIndices[position];
        auto *chip = addChip(semanticSection_, semanticNames_[position],
                             semantic == 0,
                             [this, semantic] {
                                 currentSemantic_ = semantic;
                                 updateContext();
                                 emit localChanged(1, semantic);
                             });
        chip->installEventFilter(this);
        semanticChips_[semantic] = chip;
        semanticGrid->addWidget(chip, position / 2, position % 2);
    }
    semanticLayout->addLayout(semanticGrid);
    topLayout->addWidget(semanticSection_);

    // Custom mask list (always visible, even when empty).
    topLayout->addWidget(caption(tr("自定义蒙版"), top));
    auto *listHost = new QWidget(top);
    customListLayout_ = new QVBoxLayout(listHost);
    customListLayout_->setContentsMargins(0, 0, 0, 0);
    customListLayout_->setSpacing(6);
    topLayout->addWidget(listHost);
    maskEmpty_ = new QLabel(tr("暂无自定义蒙版 · 点击右上角「创建蒙版」拖绘"), top);
    maskEmpty_->setObjectName(QStringLiteral("emptyStateCard"));
    maskEmpty_->setAlignment(Qt::AlignCenter);
    maskEmpty_->setWordWrap(true);
    topLayout->addWidget(maskEmpty_);

    contextLabel_ = new QLabel(top);
    contextLabel_->setObjectName(QStringLiteral("localContext"));
    contextLabel_->setVisible(false);
    topLayout->addWidget(contextLabel_);

    // Parameters of the armed tool / selected mask.
    shapeParams_ = new QWidget(top);
    auto *shapeLayout = new QVBoxLayout(shapeParams_);
    shapeLayout->setContentsMargins(0, 0, 0, 0);
    shapeLayout->setSpacing(6);
    auto *featherRow = new QHBoxLayout;
    featherRow->setSpacing(9);
    auto *featherLabel = new QLabel(tr("羽化"), shapeParams_);
    featherLabel->setObjectName(QStringLiteral("rowLabel"));
    featherLabel->setFixedWidth(76);
    featherSlider_ = new ResetSlider(Qt::Horizontal, shapeParams_);
    featherSlider_->setRange(0, 100);
    featherSlider_->setValue(50);
    featherRow->addWidget(featherLabel);
    featherRow->addWidget(featherSlider_, 1);
    shapeLayout->addLayout(featherRow);
    invertToggle_ = new QToolButton(shapeParams_);
    invertToggle_->setText(tr("反相"));
    invertToggle_->setCheckable(true);
    invertToggle_->setObjectName(QStringLiteral("chip"));
    shapeLayout->addWidget(invertToggle_);
    topLayout->addWidget(shapeParams_);
    connect(featherSlider_, &QSlider::valueChanged, this,
            [this](int) { emit toolParamsChanged(); });
    connect(invertToggle_, &QToolButton::toggled, this,
            [this](bool) { emit toolParamsChanged(); });

    brushParams_ = new QWidget(top);
    auto *brushLayout = new QVBoxLayout(brushParams_);
    brushLayout->setContentsMargins(0, 0, 0, 0);
    brushLayout->setSpacing(6);
    const struct {
        QString name;
        ResetSlider **slot;
        int minimum;
        int maximum;
        int initial;
    } brushRows[] = {
        {tr("大小"), &brushSizeSlider_, 1, 100, 25},
        {tr("羽化"), &brushFeatherSlider_, 0, 100, 50},
        {tr("流量"), &brushFlowSlider_, 1, 100, 100},
    };
    for (const auto &spec : brushRows) {
        auto *row = new QHBoxLayout;
        row->setSpacing(9);
        auto *label = new QLabel(spec.name, brushParams_);
        label->setObjectName(QStringLiteral("rowLabel"));
        label->setFixedWidth(76);
        auto *slider = new ResetSlider(Qt::Horizontal, brushParams_);
        slider->setRange(spec.minimum, spec.maximum);
        slider->setValue(spec.initial);
        row->addWidget(label);
        row->addWidget(slider, 1);
        brushLayout->addLayout(row);
        *spec.slot = slider;
        connect(slider, &QSlider::valueChanged, this,
                [this](int) { emit toolParamsChanged(); });
    }
    eraseToggle_ = new QToolButton(brushParams_);
    eraseToggle_->setText(tr("擦除"));
    eraseToggle_->setCheckable(true);
    eraseToggle_->setObjectName(QStringLiteral("chip"));
    brushLayout->addWidget(eraseToggle_);
    connect(eraseToggle_, &QToolButton::toggled, this,
            [this](bool) { emit toolParamsChanged(); });
    topLayout->addWidget(brushParams_);
    layout->addWidget(top);

    // ----- Collapsible adjustment groups ---------------------------------
    toneGroup_ = new ToolGroup(tr("影调"), container);
    toneGroup_->setResetCallback([this] {
        for (ResetSlider *slider : sliders_)
            if (slider != nullptr) slider->setValue(0);
    });
    toneGroup_->setModifiedCallback([this] {
        for (ResetSlider *slider : sliders_)
            if (slider != nullptr && slider->value() != 0) return true;
        return false;
    });
    layout->addWidget(toneGroup_);
    const QStringList names = {tr("曝光"), tr("对比度"), tr("亮度"), tr("高光"),
                               tr("阴影"), tr("白色"),   tr("黑色"), tr("纹理"),
                               tr("清晰度"), tr("祛雾"), tr("鲜艳度"), tr("饱和度")};
    for (int index = 0; index < names.size(); ++index) {
        addSlider(names[index], index + 2);
    }

    curveGroup_ = new ToolGroup(tr("曲线"), container);
    curveGroup_->setResetCallback([this] {
        const QVector<QPointF> linear{{0.0, 0.0}, {1.0, 1.0}};
        for (int channel = 0; channel < 4; ++channel) {
            curve_->setPoints(channel, linear);
            emit localCurveChanged(channel, linear);
        }
    });
    curveGroup_->setModifiedCallback([this] {
        const QVector<QPointF> linear{{0.0, 0.0}, {1.0, 1.0}};
        for (int channel = 0; channel < 4; ++channel)
            if (curve_ != nullptr && curve_->points(channel) != linear) return true;
        return false;
    });
    layout->addWidget(curveGroup_);
    auto *channelRow = new QHBoxLayout;
    channelRow->setSpacing(4);
    channelRow->setContentsMargins(0, 0, 0, 4);
    const QStringList channelNames = {tr("RGB"), tr("红"), tr("绿"), tr("蓝")};
    curve_ = new CurveWidget;
    for (int channel = 0; channel < 4; ++channel) {
        auto *button = new QToolButton;
        button->setObjectName(QStringLiteral("curveChannel"));
        button->setText(channelNames[channel]);
        button->setCheckable(true);
        button->setAutoExclusive(true);
        button->setSizePolicy(QSizePolicy::Expanding, QSizePolicy::Preferred);
        channelRow->addWidget(button);
        connect(button, &QToolButton::clicked, this,
                [this, channel] { curve_->setChannel(channel); });
        if (channel == 0) button->setChecked(true);
    }
    curveGroup_->body()->addLayout(channelRow);
    curveGroup_->body()->addWidget(curve_);
    connect(curve_, &CurveWidget::pointsChanged, this,
            [this](int channel, const QVector<QPointF> &points) {
                curveGroup_->refreshReset();
                emit localCurveChanged(channel, points);
            });

    hslGroup_ = new ToolGroup(tr("HSL"), container);
    hslGroup_->setResetCallback([this] {
        QVector<std::array<int, 3>> dirty;
        for (int sector = 0; sector < 8; ++sector)
            for (int component = 0; component < 3; ++component)
                if (hslValue(sector, component) != 0)
                    dirty.append({sector, component, 0});
        hsl_->reset(); // zero panel state before MainWindow persists it
        for (const auto &[sector, component, value] : dirty)
            emit localHslChanged(sector, component, value);
    });
    hslGroup_->setModifiedCallback([this] {
        for (int sector = 0; sector < 8; ++sector)
            for (int component = 0; component < 3; ++component)
                if (hslValue(sector, component) != 0) return true;
        return false;
    });
    layout->addWidget(hslGroup_);
    hsl_ = new HslGrid;
    hslGroup_->body()->addWidget(hsl_);
    connect(hsl_, &HslGrid::changed, this,
            [this](int sector, int component, int value) {
                hslGroup_->refreshReset();
                emit localHslChanged(sector, component, value);
            });

    layout->addStretch();
    setPersons({});
    setCustomMasks({});
    setSelection(0, 0);
    for (ToolGroup *group : {toneGroup_, curveGroup_, hslGroup_})
        group->refreshReset();
}

QToolButton *LocalTonePanel::addChip(QWidget *parent, const QString &text,
                                     bool checked,
                                     std::function<void()> onSelect) {
    auto *chip = new QToolButton(parent);
    chip->setText(text);
    chip->setCheckable(true);
    chip->setAutoExclusive(true);
    chip->setChecked(checked);
    chip->setObjectName(QStringLiteral("chip"));
    connect(chip, &QToolButton::clicked, this,
            [onSelect = std::move(onSelect)] { onSelect(); });
    return chip;
}

void LocalTonePanel::addSlider(const QString &name, int field) {
    auto *rowWidget = new QWidget;
    auto *row = new QHBoxLayout(rowWidget);
    row->setContentsMargins(0, 0, 0, 0);
    row->setSpacing(8);
    auto *label = new QLabel(name, rowWidget);
    label->setObjectName(QStringLiteral("rowLabel"));
    label->setFixedWidth(68);
    auto *slider = new ResetSlider(Qt::Horizontal, rowWidget);
    if (field - 2 == 10) {
        slider->setTrackMode(ResetSlider::TrackMode::Vibrance);
    } else if (field - 2 == 11) {
        slider->setTrackMode(ResetSlider::TrackMode::Saturation);
    }
    auto *valueLabel = new QLabel(QStringLiteral("0"), rowWidget);
    valueLabel->setObjectName(QStringLiteral("valueOutput"));
    valueLabel->setFixedWidth(54);
    valueLabel->setAlignment(Qt::AlignRight | Qt::AlignVCenter);
    row->addWidget(label);
    row->addWidget(slider, 1);
    row->addWidget(valueLabel);
    toneGroup_->body()->addWidget(rowWidget);
    sliders_[field - 2] = slider;
    valueLabels_[field - 2] = valueLabel;
    connect(slider, &QSlider::valueChanged, this,
            [this, field, valueLabel](int value) {
                const bool mod = (value != 0);
                if (valueLabel->property("modified").toBool() != mod) {
                    valueLabel->setProperty("modified", mod);
                    valueLabel->style()->unpolish(valueLabel);
                    valueLabel->style()->polish(valueLabel);
                }
                valueLabel->setText(value == 0
                                        ? QStringLiteral("0")
                                        : QStringLiteral("%1%2")
                                              .arg(value > 0 ? QLatin1Char('+')
                                                             : QLatin1Char('-'))
                                              .arg(std::abs(value)));
                toneGroup_->refreshReset();
                emit localChanged(field, value);
            });
}

int LocalTonePanel::personMask() const {
    if (!scopeChips_[0]->isChecked()) return 0;
    return currentPersonSlot_ < 0 ? 1 : 3 + currentPersonSlot_;
}

int LocalTonePanel::currentMask() const {
    if (scopeChips_[1]->isChecked()) return 2;
    if (scopeChips_[2]->isChecked())
        return currentCustomSlot_ >= 0 ? 7 + currentCustomSlot_ : 0;
    return personMask();
}

void LocalTonePanel::setScope(int scope) {
    const QSignalBlocker block0(scopeChips_[0]);
    const QSignalBlocker block1(scopeChips_[1]);
    const QSignalBlocker block2(scopeChips_[2]);
    scopeChips_[0]->setChecked(scope == 0);
    scopeChips_[1]->setChecked(scope == 1);
    scopeChips_[2]->setChecked(scope == 2);
    updateSectionVisibility();
}

void LocalTonePanel::updateSectionVisibility() {
    const bool subject = scopeChips_[0]->isChecked();
    personRow_->setVisible(subject);
    semanticSection_->setVisible(subject);
    if (!scopeChips_[2]->isChecked() && activeTool_ < 0) setToolContext(-1);
    const bool hasSelection = currentMask() != 0;
    toneGroup_->setVisible(hasSelection);
    curveGroup_->setVisible(hasSelection);
    hslGroup_->setVisible(hasSelection);
    updateContext();
}

void LocalTonePanel::updateContext() {
    QString text;
    if (scopeChips_[2]->isChecked() && currentCustomSlot_ >= 0) {
        QString name;
        for (const CustomEntry &entry : customEntries_)
            if (entry.slot == currentCustomSlot_) name = entry.name;
        if (name.isEmpty()) name = tr("蒙版 %1").arg(currentCustomSlot_ + 1);
        text = tr("正在调整：%1").arg(name);
    } else if (scopeChips_[2]->isChecked() && activeTool_ >= 0) {
        static const QStringList prompts = {
            tr("请在左侧照片拖动或点击以创建径向渐变蒙版"),
            tr("请在左侧照片拖动或点击以创建线性渐变蒙版"),
            tr("请在左侧照片涂抹以创建画笔蒙版")};
        text = prompts.value(activeTool_);
    } else if (scopeChips_[1]->isChecked()) {
        text = tr("正在调整：背景");
    } else if (scopeChips_[0]->isChecked()) {
        const QString who = currentPersonSlot_ < 0
                                ? tr("主体")
                                : tr("主体 · 人物 %1").arg(currentPersonSlot_ + 1);
        QString semanticName;
        for (int i = 0; i < kSemanticCount; ++i)
            if (kSemanticIndices[i] == currentSemantic_) semanticName = semanticNames_[i];
        text = semanticName.isEmpty()
                   ? tr("正在调整：%1").arg(who)
                   : tr("正在调整：%1 · %2").arg(who, semanticName);
    }
    contextLabel_->setText(text);
    contextLabel_->setVisible(!text.isEmpty());
}

void LocalTonePanel::showMaskList() {
    rebuildMaskListMenu();
    maskList_->showMenu();
}

void LocalTonePanel::rebuildMaskListMenu() {
    if (maskListMenu_ == nullptr) return;
    maskListMenu_->clear();
    maskListMenu_->setFixedWidth(360);

    auto *panel = new QWidget(maskListMenu_);
    auto *layout = new QVBoxLayout(panel);
    layout->setContentsMargins(14, 12, 14, 14);
    layout->setSpacing(10);

    auto *title = new QLabel(tr("蒙版列表"), panel);
    title->setObjectName(QStringLiteral("maskPopupTitle"));
    layout->addWidget(title);

    auto hideMenu = [this] { maskListMenu_->hide(); };
    auto activateSubject = [this, hideMenu](int mask, int semantic) {
        currentCustomSlot_ = -1;
        currentPersonSlot_ = mask >= 3 && mask <= 6 ? mask - 3 : -1;
        currentSemantic_ = semantic;
        setScope(0);
        setSelection(mask, semantic);
        hideMenu();
        emit localChanged(0, mask);
        emit localChanged(1, semantic);
    };

    if (!createdMasks_.isEmpty()) {
        auto *createdLabel = new QLabel(tr("已创建蒙版"), panel);
        createdLabel->setObjectName(QStringLiteral("sectionCaption"));
        layout->addWidget(createdLabel);
        auto *createdGrid = new QGridLayout;
        createdGrid->setHorizontalSpacing(8);
        createdGrid->setVerticalSpacing(6);
        for (int index = 0; index < createdMasks_.size(); ++index) {
            const MaskEntry entry = createdMasks_[index];
            auto *button = new QToolButton(panel);
            button->setText(entry.name);
            button->setToolButtonStyle(Qt::ToolButtonTextOnly);
            button->setSizePolicy(QSizePolicy::Expanding, QSizePolicy::Preferred);
            button->setCheckable(true);
            button->setChecked(currentMask() == entry.mask &&
                               currentSemantic_ == entry.semantic);
            connect(button, &QToolButton::clicked, this,
                    [activateSubject, this, entry] {
                        if (entry.mask == 2) {
                            currentCustomSlot_ = -1;
                            setScope(1);
                            setSelection(2, 0);
                            maskListMenu_->hide();
                            emit localChanged(0, 2);
                            emit localChanged(1, 0);
                        } else {
                            activateSubject(entry.mask, entry.semantic);
                        }
                    });
            createdGrid->addWidget(button, index / 2, index % 2);
        }
        layout->addLayout(createdGrid);
    }

    auto *tabs = new QTabWidget(panel);
    tabs->setDocumentMode(true);
    tabs->setObjectName(QStringLiteral("maskPopupTabs"));

    auto *subjectPage = new QWidget(tabs);
    auto *subjectLayout = new QVBoxLayout(subjectPage);
    subjectLayout->setContentsMargins(0, 12, 0, 0);
    subjectLayout->setSpacing(10);
    auto *peopleLabel = new QLabel(tr("选择人物"), subjectPage);
    peopleLabel->setObjectName(QStringLiteral("sectionCaption"));
    subjectLayout->addWidget(peopleLabel);
    auto *peopleGrid = new QGridLayout;
    peopleGrid->setHorizontalSpacing(8);
    peopleGrid->setVerticalSpacing(8);

    auto addPerson = [&](const QString &text, const QIcon &icon, int mask,
                         int row, int column) {
        auto *button = new QToolButton(subjectPage);
        button->setText(text);
        if (!icon.isNull()) {
            button->setIcon(icon);
            button->setIconSize(QSize(42, 42));
            button->setToolButtonStyle(Qt::ToolButtonTextUnderIcon);
        }
        button->setCheckable(true);
        button->setChecked(scopeChips_[0]->isChecked() &&
                           currentPersonSlot_ == (mask >= 3 ? mask - 3 : -1));
        button->setMinimumSize(icon.isNull() ? QSize(0, 38) : QSize(72, 78));
        connect(button, &QToolButton::clicked, this,
                [activateSubject, this, mask] {
                    activateSubject(mask, currentSemantic_);
                });
        peopleGrid->addWidget(button, row, column);
    };
    addPerson(tr("所有人"), personAll_->icon(), 1, 0, 0);
    int personRow = 0;
    int personColumn = 1;
    for (int slot = 0; slot < 4; ++slot) {
        if (personChips_[slot]->icon().isNull()) continue;
        addPerson(tr("人物%1").arg(slot + 1), personChips_[slot]->icon(),
                  3 + slot, personRow, personColumn++);
        if (personColumn == 3) {
            personColumn = 0;
            ++personRow;
        }
    }
    subjectLayout->addLayout(peopleGrid);
    auto *commonLabel = new QLabel(tr("常用蒙版"), subjectPage);
    commonLabel->setObjectName(QStringLiteral("sectionCaption"));
    subjectLayout->addWidget(commonLabel);
    auto *commonGrid = new QGridLayout;
    commonGrid->setHorizontalSpacing(8);
    commonGrid->setVerticalSpacing(8);
    for (int index = 0; index < kSemanticCount; ++index) {
        const int semantic = kSemanticIndices[index];
        auto *button = new QToolButton(subjectPage);
        button->setText(semanticNames_.value(index));
        button->setSizePolicy(QSizePolicy::Expanding, QSizePolicy::Preferred);
        button->setCheckable(true);
        button->setChecked(scopeChips_[0]->isChecked() &&
                           currentSemantic_ == semantic);
        connect(button, &QToolButton::clicked, this,
                [activateSubject, this, semantic] {
                    activateSubject(currentPersonSlot_ < 0 ? 1 : 3 + currentPersonSlot_,
                                    semantic);
                });
        commonGrid->addWidget(button, index / 2, index % 2);
    }
    subjectLayout->addLayout(commonGrid);
    subjectLayout->addStretch();

    auto *backgroundPage = new QWidget(tabs);
    auto *backgroundLayout = new QVBoxLayout(backgroundPage);
    backgroundLayout->setContentsMargins(0, 12, 0, 0);
    auto *backgroundButton = new QToolButton(backgroundPage);
    backgroundButton->setText(tr("背景"));
    backgroundButton->setCheckable(true);
    backgroundButton->setChecked(scopeChips_[1]->isChecked());
    backgroundButton->setMinimumHeight(42);
    connect(backgroundButton, &QToolButton::clicked, this, [this, hideMenu] {
        currentCustomSlot_ = -1;
        setScope(1);
        setSelection(2, 0);
        hideMenu();
        emit localChanged(0, 2);
        emit localChanged(1, 0);
    });
    backgroundLayout->addWidget(backgroundButton);
    backgroundLayout->addStretch();

    auto *customPage = new QWidget(tabs);
    auto *customLayout = new QVBoxLayout(customPage);
    customLayout->setContentsMargins(0, 12, 0, 0);
    if (customEntries_.isEmpty()) {
        auto *empty = new QLabel(tr("还没有自定义蒙版"), customPage);
        empty->setObjectName(QStringLiteral("emptyMaskLabel"));
        empty->setAlignment(Qt::AlignCenter);
        customLayout->addWidget(empty);
    } else {
        for (const CustomEntry &entry : customEntries_) {
            auto *button = new QToolButton(customPage);
            button->setText(entry.name);
            button->setToolButtonStyle(Qt::ToolButtonTextOnly);
            button->setSizePolicy(QSizePolicy::Expanding, QSizePolicy::Preferred);
            button->setCheckable(true);
            button->setChecked(scopeChips_[2]->isChecked() &&
                               currentCustomSlot_ == entry.slot);
            connect(button, &QToolButton::clicked, this,
                    [this, hideMenu, slot = entry.slot] {
                        setScope(2);
                        currentCustomSlot_ = slot;
                        hideMenu();
                        emit customSelected(slot);
                    });
            customLayout->addWidget(button);
        }
    }
    customLayout->addStretch();

    tabs->addTab(subjectPage, tr("主体"));
    tabs->addTab(backgroundPage, tr("背景"));
    tabs->addTab(customPage, tr("自定义"));
    tabs->setCurrentIndex(scopeChips_[1]->isChecked() ? 1
                          : scopeChips_[2]->isChecked() ? 2 : 0);
    layout->addWidget(tabs);

    auto *action = new QWidgetAction(maskListMenu_);
    action->setDefaultWidget(panel);
    maskListMenu_->addAction(action);
}

void LocalTonePanel::syncToolMenu() {
    for (int index = 0; index < toolActions_.size(); ++index) {
        const QSignalBlocker blocker(toolActions_[index]);
        toolActions_[index]->setChecked(index == activeTool_);
    }
}

void LocalTonePanel::setActiveTool(int tool) {
    tool = qBound(-1, tool, 2);
    if (tool == activeTool_) return;
    activeTool_ = tool;
    syncToolMenu();
    setToolContext(tool);
    updateSectionVisibility();
}

void LocalTonePanel::setToolContext(int type) {
    // shapeParams_ serves radial and linear; brushParams_ only the brush.
    shapeParams_->setVisible(type == 0 || type == 1);
    brushParams_->setVisible(type == 2);
}

int LocalTonePanel::toolFeather() const { return featherSlider_->value(); }
bool LocalTonePanel::toolInvert() const { return invertToggle_->isChecked(); }
int LocalTonePanel::brushSize() const { return brushSizeSlider_->value(); }
int LocalTonePanel::brushFeather() const { return brushFeatherSlider_->value(); }
int LocalTonePanel::brushFlow() const { return brushFlowSlider_->value(); }
bool LocalTonePanel::brushErase() const { return eraseToggle_->isChecked(); }

void LocalTonePanel::setToolParams(int feather, bool invert, int brushSize,
                                   int brushFeather, int brushFlow,
                                   bool erase) {
    {
        const QSignalBlocker blocker(featherSlider_);
        featherSlider_->setValue(qBound(0, feather, 100));
    }
    {
        const QSignalBlocker blocker(invertToggle_);
        invertToggle_->setChecked(invert);
    }
    {
        const QSignalBlocker blocker(brushSizeSlider_);
        brushSizeSlider_->setValue(qBound(1, brushSize, 100));
    }
    {
        const QSignalBlocker blocker(brushFeatherSlider_);
        brushFeatherSlider_->setValue(qBound(0, brushFeather, 100));
    }
    {
        const QSignalBlocker blocker(brushFlowSlider_);
        brushFlowSlider_->setValue(qBound(1, brushFlow, 100));
    }
    {
        const QSignalBlocker blocker(eraseToggle_);
        eraseToggle_->setChecked(erase);
    }
}

void LocalTonePanel::setCurvePoints(int channel,
                                    const QVector<QPointF> &points) {
    if (curve_ != nullptr) curve_->setPoints(channel, points);
}

QVector<QPointF> LocalTonePanel::curvePoints(int channel) const {
    return curve_ != nullptr ? curve_->points(channel) : QVector<QPointF>();
}

void LocalTonePanel::setHslValue(int sector, int component, int value) {
    if (hsl_ != nullptr) hsl_->setValue(sector, component, value);
}

int LocalTonePanel::hslValue(int sector, int component) const {
    return hsl_ != nullptr ? hsl_->value(sector, component) : 0;
}

void LocalTonePanel::setCreatedMasks(const QVector<MaskEntry> &entries) {
    createdMasks_ = entries;
}

void LocalTonePanel::setCustomMasks(const QVector<CustomEntry> &entries) {
    customEntries_ = entries;
    for (QWidget *row : customRows_) row->deleteLater();
    customRows_.clear();
    hoveredMaskRow_ = nullptr;
    const QHash<QString, QString> typeNames = {
        {QStringLiteral("radial"), tr("径向渐变")},
        {QStringLiteral("linear"), tr("线性渐变")},
        {QStringLiteral("brush"), tr("画笔")},
    };
    for (const CustomEntry &entry : entries) {
        auto *row = new QFrame(scroll_->widget());
        row->setObjectName(QStringLiteral("maskItem"));
        row->setCursor(Qt::PointingHandCursor);
        row->setProperty("customSlot", entry.slot);
        row->installEventFilter(this);
        auto *rowLayout = new QHBoxLayout(row);
        rowLayout->setContentsMargins(7, 4, 7, 4);
        rowLayout->setSpacing(8);
        auto *index = new QLabel(QStringLiteral("%1").arg(entry.id, 2, 10,
                                                          QLatin1Char('0')),
                                 row);
        index->setObjectName(QStringLiteral("maskIndex"));
        index->setFixedSize(28, 28);
        index->setAlignment(Qt::AlignCenter);
        index->setProperty("customSlot", entry.slot);
        index->setProperty("maskRow", QVariant::fromValue<QWidget *>(row));
        index->installEventFilter(this);
        rowLayout->addWidget(index);
        auto *nameCol = new QVBoxLayout;
        nameCol->setContentsMargins(0, 0, 0, 0);
        nameCol->setSpacing(0);
        auto *name = new QLabel(entry.name, row);
        name->setObjectName(QStringLiteral("maskName"));
        name->setProperty("customSlot", entry.slot);
        name->setProperty("maskRow", QVariant::fromValue<QWidget *>(row));
        name->installEventFilter(this);
        auto *type = new QLabel(typeNames.value(entry.type, entry.type), row);
        type->setObjectName(QStringLiteral("maskType"));
        type->setProperty("customSlot", entry.slot);
        type->setProperty("maskRow", QVariant::fromValue<QWidget *>(row));
        type->installEventFilter(this);
        nameCol->addWidget(name);
        nameCol->addWidget(type);
        rowLayout->addLayout(nameCol, 1);
        auto *eye = new QToolButton(row);
        eye->setObjectName(QStringLiteral("maskVisibility"));
        eye->setText(entry.visible ? QStringLiteral("●")
                                   : QStringLiteral("○"));
        eye->setCheckable(true);
        eye->setChecked(entry.visible);
        eye->setToolTip(tr("显示/隐藏蒙版"));
        eye->setCursor(Qt::PointingHandCursor);
        eye->setProperty("customSlot", entry.slot);
        eye->setProperty("maskRow", QVariant::fromValue<QWidget *>(row));
        eye->installEventFilter(this);
        rowLayout->addWidget(eye);
        auto *remove = new QToolButton(row);
        remove->setObjectName(QStringLiteral("maskDelete"));
        remove->setText(tr("删除"));
        remove->setToolTip(tr("删除蒙版"));
        remove->setCursor(Qt::PointingHandCursor);
        remove->setProperty("customSlot", entry.slot);
        remove->setProperty("maskRow", QVariant::fromValue<QWidget *>(row));
        remove->installEventFilter(this);
        rowLayout->addWidget(remove);
        customListLayout_->addWidget(row);
        customRows_.append(row);
        const int slot = entry.slot;
        connect(eye, &QToolButton::toggled, this,
                [this, slot, eye](bool visible) {
                    eye->setText(visible ? QStringLiteral("●")
                                         : QStringLiteral("○"));
                    emit customVisibilityChanged(slot, visible);
                });
        connect(remove, &QToolButton::clicked, this,
                [this, slot] { emit customDeleted(slot); });
    }
    maskEmpty_->setVisible(entries.isEmpty());
    // Refresh the active state without touching the scope chips (the custom
    // scope may be active with no selection yet).
    for (QWidget *row : customRows_) {
        const QSignalBlocker blocker(row);
        row->setProperty("active", scopeChips_[2]->isChecked() &&
                                       row->property("customSlot").toInt() ==
                                           currentCustomSlot_);
        row->style()->unpolish(row);
        row->style()->polish(row);
    }
    updateContext();
}

void LocalTonePanel::setSelection(int mask, int semantic) {
    const bool custom = mask >= 7 && mask <= 14;
    if (custom) {
        semantic = 0;
    } else {
        mask = qBound(0, mask, 6);
        semantic = qBound(0, semantic, PM_LOCAL_ADJUSTMENT_SEMANTICS - 1);
        if (!isAvailableSemantic(semantic)) semantic = 0;
    }
    currentPersonSlot_ = mask >= 3 && mask <= 6 ? mask - 3 : -1;
    currentSemantic_ = semantic;
    if (custom) currentCustomSlot_ = mask - 7;
    const bool subject = mask == 1 || (mask >= 3 && mask <= 6);
    {
        const QSignalBlocker blockScope0(scopeChips_[0]);
        const QSignalBlocker blockScope1(scopeChips_[1]);
        const QSignalBlocker blockScope2(scopeChips_[2]);
        scopeChips_[0]->setChecked(subject);
        scopeChips_[1]->setChecked(mask == 2);
        scopeChips_[2]->setChecked(custom);
    }
    {
        const QSignalBlocker blocker(personAll_);
        personAll_->setChecked(mask == 1);
    }
    for (int slot = 0; slot < 4; ++slot) {
        const QSignalBlocker blocker(personChips_[slot]);
        personChips_[slot]->setChecked(mask == 3 + slot);
    }
    for (int index = 0; index < PM_LOCAL_ADJUSTMENT_SEMANTICS; ++index) {
        if (semanticChips_[index] == nullptr) continue;
        const QSignalBlocker blocker(semanticChips_[index]);
        semanticChips_[index]->setChecked(index == semantic && !custom);
    }
    for (QWidget *row : customRows_) {
        row->setProperty("active", custom && row->property("customSlot").toInt() ==
                                               currentCustomSlot_);
        row->style()->unpolish(row);
        row->style()->polish(row);
    }
    if (!custom) setToolContext(-1);
    personRow_->setVisible(subject);
    semanticSection_->setVisible(subject);
    const bool hasSelection = mask != 0;
    toneGroup_->setVisible(hasSelection);
    curveGroup_->setVisible(hasSelection);
    hslGroup_->setVisible(hasSelection);
    updateContext();
}

void LocalTonePanel::setPersons(const QVector<QPixmap> &thumbs) {
    for (int slot = 0; slot < 4; ++slot) {
        const bool used = slot < thumbs.size() && !thumbs[slot].isNull();
        personChips_[slot]->setVisible(used);
        if (used) personChips_[slot]->setIcon(thumbs[slot]);
    }
}

bool LocalTonePanel::eventFilter(QObject *watched, QEvent *event) {
    const QVariant slot = watched->property("customSlot");
    // Double-click a custom row to rename it.
    if (event->type() == QEvent::MouseButtonDblClick && slot.isValid()) {
        bool accepted = false;
        const int index = slot.toInt();
        QString current;
        for (const CustomEntry &entry : customEntries_)
            if (entry.slot == index) current = entry.name;
        const QString name = QInputDialog::getText(
            this, tr("重命名蒙版"), tr("名称"), QLineEdit::Normal, current,
            &accepted);
        if (accepted && !name.trimmed().isEmpty())
            emit customRenamed(index, name.trimmed());
        return true;
    }
    // Click a custom row (not its buttons) to select it.
    if (event->type() == QEvent::MouseButtonRelease && slot.isValid() &&
        qobject_cast<QFrame *>(watched) != nullptr) {
        auto *mouse = static_cast<QMouseEvent *>(event);
        if (mouse->button() == Qt::LeftButton) {
            const int index = slot.toInt();
            if (currentCustomSlot_ != index) {
                currentCustomSlot_ = index;
                setScope(2);
                for (QWidget *row : customRows_) {
                    row->setProperty("active",
                                     row->property("customSlot").toInt() == index);
                    row->style()->unpolish(row);
                    row->style()->polish(row);
                }
                updateContext();
                emit customSelected(index);
            }
            return true;
        }
    }
    if (event->type() == QEvent::Enter || event->type() == QEvent::Leave) {
        const bool enter = event->type() == QEvent::Enter;
        if (slot.isValid()) {
            // Hovering anywhere on a mask row previews it red; the overlay
            // clears once the cursor truly leaves the row (deferred so
            // crossing child widgets does not flicker).
            QWidget *row = watched->property("maskRow").value<QWidget *>();
            if (row == nullptr) row = qobject_cast<QWidget *>(watched);
            if (enter) {
                hoveredMaskRow_ = row;
                emit maskHovered(7 + slot.toInt(), 0);
            } else {
                auto *guard = row;
                QTimer::singleShot(0, this, [this, guard] {
                    if (hoveredMaskRow_ == guard &&
                        (guard == nullptr || !guard->underMouse())) {
                        hoveredMaskRow_ = nullptr;
                        emit maskUnhovered();
                    }
                });
            }
            return QWidget::eventFilter(watched, event);
        }
        if (watched == scopeChips_[1]) {
            if (enter) emit maskHovered(2, 0);
            else emit maskUnhovered();
        } else if (watched == personAll_) {
            if (enter) emit maskHovered(1, 0);
            else emit maskUnhovered();
        } else {
            for (int person = 0; person < 4; ++person) {
                if (watched == personChips_[person]) {
                    if (enter) emit maskHovered(3 + person, 0);
                    else emit maskUnhovered();
                    break;
                }
            }
            for (int index = 0; index < PM_LOCAL_ADJUSTMENT_SEMANTICS; ++index) {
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
        const int value = qBound(-100, values[index], 100);
        sliders_[index]->setValue(value);
        const bool mod = (value != 0);
        if (valueLabels_[index]->property("modified").toBool() != mod) {
            valueLabels_[index]->setProperty("modified", mod);
            valueLabels_[index]->style()->unpolish(valueLabels_[index]);
            valueLabels_[index]->style()->polish(valueLabels_[index]);
        }
        valueLabels_[index]->setText(
            value == 0 ? QStringLiteral("0")
                       : QStringLiteral("%1%2")
                             .arg(value > 0 ? QLatin1Char('+')
                                            : QLatin1Char('-'))
                             .arg(std::abs(value)));
    }
    toneGroup_->refreshReset();
}
