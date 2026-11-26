#include "PortraitPanel.h"

#include "ResetSlider.h"

#include <QComboBox>
#include <QGridLayout>
#include <QHBoxLayout>
#include <QLabel>
#include <QPushButton>
#include <QScrollArea>
#include <QSignalBlocker>
#include <QSpinBox>
#include <QStackedWidget>
#include <QStyle>
#include <QTabBar>
#include <QToolButton>
#include <QVBoxLayout>
#include <algorithm>
#include <cstring>

PortraitPanel::PortraitPanel(QWidget *parent) : QWidget(parent) {
    setObjectName(QStringLiteral("portraitPanel"));
    auto *layout = new QVBoxLayout(this);
    layout->setContentsMargins(0, 0, 0, 0);
    layout->setSpacing(0);

    auto *headerBar = new QWidget(this);
    headerBar->setObjectName(QStringLiteral("portraitHeaderBar"));
    auto *headerLayout = new QHBoxLayout(headerBar);
    headerLayout->setContentsMargins(14, 0, 10, 0);
    headerLayout->setSpacing(8);
    auto *heading = new QLabel(tr("AI 人像精修 · PixCake Studio"), headerBar);
    heading->setObjectName(QStringLiteral("portraitHeading"));
    headerLayout->addWidget(heading, 1);
    resetAllButton_ = new QToolButton(headerBar);
    resetAllButton_->setObjectName(QStringLiteral("portraitResetAll"));
    resetAllButton_->setText(tr("重置全部"));
    resetAllButton_->setToolTip(tr("将全部 AI 人像与塑形参数恢复为默认值"));
    resetAllButton_->setEnabled(false);
    connect(resetAllButton_, &QToolButton::clicked, this, [this] {
        for (size_t i = 0; i < kPortraitControls.size(); ++i) {
            sliders_[i]->setValue(kPortraitControls[i].default_value);
        }
    });
    headerLayout->addWidget(resetAllButton_);
    layout->addWidget(headerBar);

    auto *targetBox = new QWidget(this);
    targetBox->setObjectName(QStringLiteral("portraitTargets"));
    auto *targetLayout = new QVBoxLayout(targetBox);
    targetLayout->setContentsMargins(12, 10, 12, 10);
    targetLayout->setSpacing(8);
    status_ = new QLabel(tr("等待人物识别"), targetBox);
    status_->setObjectName(QStringLiteral("analysisStatus"));
    status_->setWordWrap(true);
    targetLayout->addWidget(status_);
    auto *row = new QHBoxLayout;
    auto *targetLabel = new QLabel(tr("调整人物"), targetBox);
    targetLabel->setObjectName(QStringLiteral("rowLabel"));
    row->addWidget(targetLabel);
    target_ = new QComboBox(targetBox);
    target_->setObjectName(QStringLiteral("portraitTarget"));
    target_->addItem(tr("所有人"), -1);
    row->addWidget(target_, 1);
    targetLayout->addLayout(row);

    auto *recipeCaption = new QLabel(tr("PixCake 一键美颜配方"), targetBox);
    recipeCaption->setObjectName(QStringLiteral("sectionCaption"));
    targetLayout->addWidget(recipeCaption);
    auto *recipeGrid = new QGridLayout;
    recipeGrid->setContentsMargins(0, 0, 0, 0);
    recipeGrid->setHorizontalSpacing(6);
    recipeGrid->setVerticalSpacing(6);
    struct RecipeMeta {
        const char *title;
        const char *tip;
    };
    static constexpr std::array<RecipeMeta, 4> kRecipes = {{
        {"原生肌理", "保留真实毛孔与细微纹理，轻度祛痘与高低频匀肤"},
        {"清透水润", "突出 PixCake 水润高光与柔焦透亮感，适合日系清透人像"},
        {"商业精修", "完整中性灰双频平整 + 立体光影重塑 + 全身肤色统一"},
        {"冷白瓷肌", "通透冷调瓷白肤色 + 细腻丝滑磨皮，适合棚拍商业特写"},
    }};
    for (int r = 0; r < int(kRecipes.size()); ++r) {
        auto *chip = new QToolButton(targetBox);
        chip->setObjectName(QStringLiteral("portraitRecipeChip"));
        chip->setText(QString::fromUtf8(kRecipes[size_t(r)].title));
        chip->setToolTip(QString::fromUtf8(kRecipes[size_t(r)].tip));
        chip->setSizePolicy(QSizePolicy::Expanding, QSizePolicy::Fixed);
        connect(chip, &QToolButton::clicked, this, [this, r] { applyRecipe(r); });
        recipeGrid->addWidget(chip, r / 2, r % 2);
        recipeChips_[size_t(r)] = chip;
    }
    targetLayout->addLayout(recipeGrid);
    layout->addWidget(targetBox);

    connect(target_, &QComboBox::currentIndexChanged, this, [this](int index) {
        updateControlAvailability();
        emit targetChanged(target_->itemData(index).toInt());
    });

    tabs_ = new QTabBar(this);
    tabs_->setObjectName(QStringLiteral("portraitSections"));
    tabs_->setExpanding(true);
    tabs_->setUsesScrollButtons(true);
    tabs_->setElideMode(Qt::ElideNone);
    const QStringList names = {tr("祛除瑕疵"), tr("皮肤调整"),
                               tr("眼部牙齿"), tr("面部与身形")};
    for (const auto &name : names) tabs_->addTab(name);
    layout->addWidget(tabs_);
    sections_ = new QStackedWidget(this);
    layout->addWidget(sections_, 1);
    connect(tabs_, &QTabBar::currentChanged, sections_, &QStackedWidget::setCurrentIndex);

    for (int group = 0; group < names.size(); ++group) {
        auto *scroll = new QScrollArea(sections_);
        scroll->setWidgetResizable(true);
        scroll->setFrameShape(QFrame::NoFrame);
        scroll->setHorizontalScrollBarPolicy(Qt::ScrollBarAlwaysOff);
        auto *page = new QWidget(scroll);
        auto *controls = new QVBoxLayout(page);
        controls->setContentsMargins(12, 8, 12, 16);
        controls->setSpacing(6);
        auto *sectionTitle = new QLabel(names[group], page);
        sectionTitle->setObjectName(QStringLiteral("portraitSectionTitle"));
        controls->addWidget(sectionTitle);
        std::vector<size_t> displayOrder;
        displayOrder.reserve(kPortraitControls.size());
        for (size_t index = 0; index < kPortraitControls.size(); ++index) {
            if (kPortraitControls[index].group != group) continue;
            if (group == 1 && index == 29) continue;
            displayOrder.push_back(index);
            if (group == 1 && index == 0) displayOrder.push_back(29);
        }
        for (size_t index : displayOrder) {
            const auto &control = kPortraitControls[index];
            if (index == 0 || index == 6 || index == 27 || index == 25 || index == 15 || index == 31) {
                const QString subTitle =
                    index == 0  ? tr("高低频中性灰与磨皮")
                  : index == 6  ? tr("肤色与光影统一")
                  : index == 27 ? tr("肤色冷暖与色调")
                  : index == 25 ? tr("美牙子项权重")
                  : index == 31 ? tr("全身美体塑形")
                                : tr("五官精细比例");
                auto *sub = new QLabel(subTitle, page);
                sub->setObjectName(QStringLiteral("subSectionCaption"));
                controls->addWidget(sub);
            }
            auto *field = new QWidget(page);
            field->setObjectName(QStringLiteral("portraitControl"));
            field->setMinimumHeight(56);
            auto *column = new QVBoxLayout(field);
            column->setContentsMargins(10, 6, 10, 6);
            column->setSpacing(4);
            auto *labels = new QHBoxLayout;
            auto *label = new QLabel(QString::fromUtf8(control.label), field);
            label->setObjectName(QStringLiteral("rowLabel"));
            labels->addWidget(label, 1);
            auto *value = new QSpinBox(field);
            value->setObjectName(QString::fromLatin1(control.key) + QStringLiteral("Value"));
            value->setRange(control.minimum, control.maximum);
            value->setValue(control.default_value);
            value->setButtonSymbols(QAbstractSpinBox::NoButtons);
            value->setAlignment(Qt::AlignRight);
            value->setFixedWidth(54);
            value->setAccessibleName(QString::fromUtf8(control.label));
            labels->addWidget(value);
            column->addLayout(labels);
            auto *slider = new ResetSlider(Qt::Horizontal, field);
            slider->setObjectName(QString::fromLatin1(control.key) + QStringLiteral("Slider"));
            slider->setRange(control.minimum, control.maximum);
            slider->setDefaultValue(control.default_value);
            slider->setValue(control.default_value);
            if (index == 27) {
                slider->setTrackMode(ResetSlider::TrackMode::Kelvin);
            } else if (index == 28) {
                slider->setTrackMode(ResetSlider::TrackMode::Tint);
            }
            slider->setAccessibleName(QString::fromUtf8(control.label));
            slider->setToolTip(tr("双击复位为 %1").arg(control.default_value));
            label->setBuddy(slider);
            column->addWidget(slider);
            controls->addWidget(field);
            labels_[index] = label;
            sliders_[index] = slider;
            values_[index] = value;
            connect(value, &QSpinBox::valueChanged, slider, &QSlider::setValue);
            connect(slider, &QSlider::valueChanged, this, [this, index, value](int amount) {
                const QSignalBlocker blocker(value);
                value->setValue(amount);
                refreshGroupModifiedIndicators();
                emit portraitChanged(int(index), amount);
            });
        }
        auto *reset = new QPushButton(tr("重置本组参数"), page);
        reset->setObjectName(QStringLiteral("portraitReset"));
        groupResets_[size_t(group)] = reset;
        connect(reset, &QPushButton::clicked, this, [this, group] {
            for (size_t i = 0; i < kPortraitControls.size(); ++i)
                if (kPortraitControls[i].group == group)
                    sliders_[i]->setValue(kPortraitControls[i].default_value);
        });
        controls->addSpacing(8);
        controls->addWidget(reset);
        controls->addStretch();
        scroll->setWidget(page);
        sections_->addWidget(scroll);
    }
    tabs_->setCurrentIndex(1);
    sections_->setCurrentIndex(1);
    refreshGroupModifiedIndicators();
}

void PortraitPanel::applyRecipe(int recipeIndex) {
    struct Entry {
        const char *key;
        int value;
    };
    static constexpr Entry kNatural[] = {
        {"blemish", 45}, {"deoil", 25}, {"skinSmooth", 35}, {"keepTexture", 68},
        {"neutralGrayStereoscopic", 20}, {"skinTexture", 15}, {"skinGlow", 18},
        {"faceSkinUniform", 25}, {"faceBright", 10}, {"darkCircle", 30},
    };
    static constexpr Entry kDewy[] = {
        {"blemish", 55}, {"deoil", 20}, {"skinSmooth", 45}, {"keepTexture", 55},
        {"neutralGrayStereoscopic", 28}, {"skinTexture", -10}, {"skinGlow", 68},
        {"skinWhiten", 22}, {"skinRuddy", 16}, {"faceBright", 22},
        {"faceSkinUniform", 35}, {"darkCircle", 40}, {"eyeBright", 25},
    };
    static constexpr Entry kStudioPro[] = {
        {"blemish", 75}, {"deoil", 45}, {"skinSmooth", 68}, {"keepTexture", 58},
        {"neutralGrayStereoscopic", 48}, {"skinTexture", 20}, {"skinGlow", 38},
        {"skinWhiten", 28}, {"skinRuddy", 12}, {"faceBright", 25},
        {"faceSkinUniform", 55}, {"bodySkinUniform", 45}, {"darkCircle", 55},
        {"teethWhite", 30}, {"eyeBright", 32},
    };
    static constexpr Entry kPorcelain[] = {
        {"blemish", 70}, {"deoil", 40}, {"skinSmooth", 62}, {"keepTexture", 48},
        {"neutralGrayStereoscopic", 35}, {"skinTexture", -18}, {"skinGlow", 52},
        {"skinWhiten", 58}, {"skinRuddy", 10}, {"faceBright", 30},
        {"faceSkinUniform", 60}, {"bodySkinUniform", 55}, {"skinTemperature", -22},
        {"skinTint", 8}, {"darkCircle", 50},
    };
    const Entry *entries = nullptr;
    size_t count = 0;
    switch (recipeIndex) {
    case 0: entries = kNatural; count = std::size(kNatural); break;
    case 1: entries = kDewy; count = std::size(kDewy); break;
    case 2: entries = kStudioPro; count = std::size(kStudioPro); break;
    case 3: entries = kPorcelain; count = std::size(kPorcelain); break;
    default: return;
    }
    for (size_t i = 0; i < kPortraitControls.size(); ++i) {
        if (kPortraitControls[i].group == 3) continue; // Preserve facial reshape
        int targetValue = kPortraitControls[i].default_value;
        for (size_t k = 0; k < count; ++k) {
            if (std::strcmp(kPortraitControls[i].key, entries[k].key) == 0) {
                targetValue = entries[k].value;
                break;
            }
        }
        sliders_[i]->setValue(targetValue);
    }
    if (tabs_ != nullptr && sections_ != nullptr) {
        tabs_->setCurrentIndex(1);
        sections_->setCurrentIndex(1);
    }
}

void PortraitPanel::refreshGroupModifiedIndicators() {
    static const std::array<QString, 4> kBaseNames = {
        tr("祛除瑕疵"), tr("皮肤调整"), tr("眼部牙齿"), tr("面部与身形")};
    std::array<int, 4> counts = {0, 0, 0, 0};
    int totalModified = 0;
    for (size_t i = 0; i < kPortraitControls.size(); ++i) {
        if (values_[i] == nullptr) continue;
        const bool mod = (values_[i]->value() != kPortraitControls[i].default_value);
        if (mod) {
            ++counts[size_t(kPortraitControls[i].group)];
            ++totalModified;
        }
        if (values_[i]->property("modified").toBool() != mod) {
            values_[i]->setProperty("modified", mod);
            values_[i]->style()->unpolish(values_[i]);
            values_[i]->style()->polish(values_[i]);
        }
        if (labels_[i] != nullptr && labels_[i]->property("modified").toBool() != mod) {
            labels_[i]->setProperty("modified", mod);
            labels_[i]->style()->unpolish(labels_[i]);
            labels_[i]->style()->polish(labels_[i]);
        }
    }
    for (size_t g = 0; g < kBaseNames.size(); ++g) {
        if (tabs_ != nullptr) {
            tabs_->setTabText(int(g), counts[g] > 0
                ? QStringLiteral("%1 ●").arg(kBaseNames[g])
                : kBaseNames[g]);
        }
        if (groupResets_[g] != nullptr) {
            groupResets_[g]->setText(counts[g] > 0
                ? tr("重置本组参数 (%1)").arg(counts[g])
                : tr("重置本组参数"));
        }
    }
    if (resetAllButton_ != nullptr) {
        resetAllButton_->setEnabled(totalModified > 0);
    }
}

void PortraitPanel::setAdjustments(const PmAdjustments &adjustments) {
    for (size_t i = 0; i < kPortraitControls.size(); ++i) {
        const QSignalBlocker sliderBlock(sliders_[i]);
        const QSignalBlocker valueBlock(values_[i]);
        const int value = qRound(adjustments.*(kPortraitControls[i].member));
        sliders_[i]->setValue(value);
        values_[i]->setValue(value);
    }
    refreshGroupModifiedIndicators();
}

void PortraitPanel::setAnalysisState(int faceCount, const QString &status,
                                     const std::array<int, 4> &maskFaces) {
    faceCount_ = faceCount;
    analysisText_ = status;
    maskFaces_ = maskFaces;
    const int selected = target_->currentData().toInt();
    const QSignalBlocker blocker(target_);
    target_->clear();
    target_->addItem(tr("所有人"), -1);
    for (int i = 0; i < faceCount; ++i) {
        const bool hasMask = std::find(maskFaces_.begin(), maskFaces_.end(), i) != maskFaces_.end();
        target_->addItem(hasMask ? tr("人物 %1").arg(i + 1) : tr("人物 %1（仅塑形）").arg(i + 1), i);
    }
    target_->setCurrentIndex(qMax(0, target_->findData(selected)));
    target_->setEnabled(faceCount > 0);
    updateControlAvailability();
}

void PortraitPanel::updateControlAvailability() {
    const int selected = target_->currentData().toInt();
    const bool supported = selected < 0 ||
        std::find(maskFaces_.begin(), maskFaces_.end(), selected) != maskFaces_.end();
    for (size_t i = 0; i < kPortraitControls.size(); ++i) {
        const bool enabled = supported || kPortraitControls[i].group == 3;
        sliders_[i]->setEnabled(enabled);
        values_[i]->setEnabled(enabled);
    }
    for (auto *chip : recipeChips_) {
        if (chip != nullptr) chip->setEnabled(supported);
    }
    QString text = analysisText_;
    const int covered = std::count_if(maskFaces_.begin(), maskFaces_.end(),
        [this](int face) { return face >= 0 && face < faceCount_; });
    if (!supported)
        text += tr("\n该人物的肤色和眼牙区域未识别，可进行面部塑形。");
    else if (selected < 0 && covered < faceCount_)
        text += tr("\n%1/%2 人支持肤色和眼牙调整；其余人物仅支持塑形。").arg(covered).arg(faceCount_);
    status_->setText(text);
}
