#include "CropPanel.h"
#include "pm_crop.h"

#include <QComboBox>
#include <QDoubleSpinBox>
#include <QFormLayout>
#include <QHBoxLayout>
#include <QJsonArray>
#include <QJsonDocument>
#include <QLabel>
#include <QKeyEvent>
#include <QPushButton>
#include <QShortcut>
#include <QSignalBlocker>
#include <QSlider>
#include <QVBoxLayout>

namespace {
QJsonObject merged(QJsonObject target, const QJsonObject &update) {
    for (auto it = update.begin(); it != update.end(); ++it)
        target[it.key()] = it.value().isObject() && target.value(it.key()).isObject()
            ? QJsonValue(merged(target.value(it.key()).toObject(), it.value().toObject()))
            : it.value();
    return target;
}
// Extension metadata stays in the document; the strict engine math sees its schema.
QJsonObject knownCrop(const QJsonObject &crop) {
    QJsonObject result;
    for (const auto &key : {"quarterTurns", "straighten", "flipH", "flipV"})
        if (crop.contains(QLatin1String(key))) result[QLatin1String(key)] = crop.value(QLatin1String(key));
    for (const auto &key : {"rect", "aspect"}) {
        if (!crop.contains(QLatin1String(key))) continue;
        if (!crop.value(QLatin1String(key)).isObject()) {
            result[QLatin1String(key)] = crop.value(QLatin1String(key));
            continue;
        }
        const auto object = crop.value(QLatin1String(key)).toObject();
        QJsonObject selected;
        const QStringList fields = QString::fromLatin1(key) == QStringLiteral("rect")
            ? QStringList{"x", "y", "width", "height"}
            : object.value("kind").toString() == QStringLiteral("custom")
                ? QStringList{"kind", "width", "height"} : QStringList{"kind"};
        for (const auto &field : fields) if (object.contains(field)) selected[field] = object.value(field);
        result[QLatin1String(key)] = selected;
    }
    return result;
}
QJsonObject mergeCrop(const QJsonObject &original, const QJsonObject &known) {
    auto result = merged(original, known);
    auto aspect = result.value("aspect").toObject();
    if (aspect.value("kind").toString() != QStringLiteral("custom")) {
        aspect.remove("width");
        aspect.remove("height");
        result["aspect"] = aspect;
    }
    return result;
}
}

CropPanel::CropPanel(QWidget *parent) : QWidget(parent) {
    setObjectName(QStringLiteral("cropPanel"));
    setFocusPolicy(Qt::StrongFocus);
    auto *layout = new QVBoxLayout(this);
    layout->setContentsMargins(14, 14, 14, 16);
    layout->setSpacing(10);
    auto *header = new QHBoxLayout;
    auto *heading = new QLabel(tr("裁剪与旋转"), this);
    heading->setObjectName(QStringLiteral("portraitSectionTitle"));
    dimensions_ = new QLabel(tr("原始尺寸"), this);
    dimensions_->setObjectName(QStringLiteral("cropDimensions"));
    header->addWidget(heading);
    header->addStretch();
    header->addWidget(dimensions_);
    layout->addLayout(header);

    auto *aspectCard = new QWidget(this);
    aspectCard->setObjectName(QStringLiteral("portraitControl"));
    auto *aspectLayout = new QVBoxLayout(aspectCard);
    aspectLayout->setContentsMargins(10, 8, 10, 10);
    aspectLayout->setSpacing(8);
    auto *aspectCaption = new QLabel(tr("画幅比例"), aspectCard);
    aspectCaption->setObjectName(QStringLiteral("sectionCaption"));
    aspectLayout->addWidget(aspectCaption);
    auto *form = new QFormLayout;
    form->setContentsMargins(0, 0, 0, 0);
    form->setHorizontalSpacing(10);
    aspect_ = new QComboBox(aspectCard);
    aspect_->setObjectName(QStringLiteral("cropAspect"));
    aspect_->setAccessibleName(tr("裁剪比例"));
    const QStringList names = {tr("自由"), tr("原始比例"), "1 : 1", "4 : 3", "4 : 5",
                               "8.5 : 11", "5 : 7", "3 : 2", "16 : 9", "16 : 10", tr("自定义")};
    const QStringList kinds = {"free", "original", "square", "fourThree", "fourFive",
                               "eightFiveEleven", "fiveSeven", "threeTwo", "sixteenNine", "sixteenTen", "custom"};
    for (int i = 0; i < names.size(); ++i) aspect_->addItem(names[i], kinds[i]);
    auto *ratioLabel = new QLabel(tr("预设"), aspectCard);
    ratioLabel->setObjectName(QStringLiteral("rowLabel"));
    form->addRow(ratioLabel, aspect_);
    aspectLayout->addLayout(form);
    customRow_ = new QWidget(aspectCard);
    auto *custom = new QHBoxLayout(customRow_);
    custom->setContentsMargins(0, 0, 0, 0);
    custom->setSpacing(6);
    customWidth_ = new QDoubleSpinBox(customRow_);
    customHeight_ = new QDoubleSpinBox(customRow_);
    customWidth_->setObjectName(QStringLiteral("cropCustomWidth"));
    customHeight_->setObjectName(QStringLiteral("cropCustomHeight"));
    for (auto *field : {customWidth_, customHeight_}) {
        field->setRange(0.01, 1000.0);
        field->setDecimals(2);
        field->setValue(1.0);
        field->setKeyboardTracking(false);
    }
    customWidth_->setAccessibleName(tr("自定义比例宽"));
    customHeight_->setAccessibleName(tr("自定义比例高"));
    custom->addWidget(customWidth_, 1);
    custom->addWidget(new QLabel(QStringLiteral(":"), customRow_));
    custom->addWidget(customHeight_, 1);
    aspectLayout->addWidget(customRow_);
    layout->addWidget(aspectCard);

    auto *transformCard = new QWidget(this);
    transformCard->setObjectName(QStringLiteral("portraitControl"));
    auto *transformLayout = new QVBoxLayout(transformCard);
    transformLayout->setContentsMargins(10, 8, 10, 10);
    transformLayout->setSpacing(8);
    auto *transformCaption = new QLabel(tr("旋转与镜像"), transformCard);
    transformCaption->setObjectName(QStringLiteral("sectionCaption"));
    transformLayout->addWidget(transformCaption);
    auto *rotation = new QHBoxLayout;
    rotation->setSpacing(8);
    auto *ccw = new QPushButton(tr("↺ 逆时针 90°"), transformCard);
    auto *cw = new QPushButton(tr("↻ 顺时针 90°"), transformCard);
    ccw->setObjectName(QStringLiteral("cropRotateCCW"));
    cw->setObjectName(QStringLiteral("cropRotateCW"));
    rotation->addWidget(ccw);
    rotation->addWidget(cw);
    transformLayout->addLayout(rotation);
    auto *flips = new QHBoxLayout;
    flips->setSpacing(8);
    flipH_ = new QPushButton(tr("⇆ 水平翻转"), transformCard);
    flipV_ = new QPushButton(tr("⇅ 垂直翻转"), transformCard);
    flipH_->setObjectName(QStringLiteral("cropFlipH"));
    flipV_->setObjectName(QStringLiteral("cropFlipV"));
    flipH_->setCheckable(true);
    flipV_->setCheckable(true);
    flips->addWidget(flipH_);
    flips->addWidget(flipV_);
    transformLayout->addLayout(flips);
    layout->addWidget(transformCard);

    auto *straightCard = new QWidget(this);
    straightCard->setObjectName(QStringLiteral("portraitControl"));
    auto *straightCardLayout = new QVBoxLayout(straightCard);
    straightCardLayout->setContentsMargins(10, 8, 10, 10);
    straightCardLayout->setSpacing(6);
    auto *straight = new QHBoxLayout;
    auto *straightLabel = new QLabel(tr("水平拉直"), straightCard);
    straightLabel->setObjectName(QStringLiteral("rowLabel"));
    straight->addWidget(straightLabel, 1);
    angle_ = new QDoubleSpinBox(straightCard);
    angle_->setObjectName(QStringLiteral("cropStraighten"));
    angle_->setRange(-45.0, 45.0);
    angle_->setDecimals(2);
    angle_->setSingleStep(0.1);
    angle_->setSuffix(QStringLiteral("°"));
    angle_->setKeyboardTracking(false);
    angle_->setAccessibleName(tr("拉直角度"));
    straightLabel->setBuddy(angle_);
    straight->addWidget(angle_);
    straightCardLayout->addLayout(straight);
    angleSlider_ = new QSlider(Qt::Horizontal, straightCard);
    angleSlider_->setObjectName(QStringLiteral("cropStraightenSlider"));
    angleSlider_->setRange(-4500, 4500);
    angleSlider_->setAccessibleName(tr("拉直角度"));
    straightCardLayout->addWidget(angleSlider_);
    layout->addWidget(straightCard);

    auto *help = new QLabel(tr("拖动画面裁切角标或三分构图框调整范围 · Enter 应用 / Esc 取消"), this);
    help->setObjectName(QStringLiteral("sectionCaption"));
    help->setWordWrap(true);
    layout->addWidget(help);
    status_ = new QLabel(this);
    status_->setObjectName(QStringLiteral("cropStatus"));
    status_->setWordWrap(true);
    layout->addWidget(status_);
    layout->addStretch();
    auto *resetButton = new QPushButton(tr("重置裁剪"), this);
    resetButton->setObjectName(QStringLiteral("cropReset"));
    layout->addWidget(resetButton);
    auto *actions = new QHBoxLayout;
    actions->setSpacing(8);
    auto *cancelButton = new QPushButton(tr("取消"), this);
    auto *applyButton = new QPushButton(tr("应用裁剪"), this);
    cancelButton->setObjectName(QStringLiteral("cropCancel"));
    applyButton->setObjectName(QStringLiteral("cropApply"));
    actions->addWidget(cancelButton);
    actions->addWidget(applyButton);
    layout->addLayout(actions);
    connect(aspect_, &QComboBox::currentIndexChanged, this, &CropPanel::changeAspect);
    for (auto *field : {customWidth_, customHeight_})
        connect(field, &QDoubleSpinBox::editingFinished, this, [this] { changeAspect(); finishInteraction(); });
    connect(cw, &QPushButton::clicked, this, [this] { edit(draft_, PM_CROP_ROTATE_CW); finishInteraction(); });
    connect(ccw, &QPushButton::clicked, this, [this] { edit(draft_, PM_CROP_ROTATE_CCW); finishInteraction(); });
    connect(flipH_, &QPushButton::clicked, this, [this](bool checked) {
        auto crop = draft_; crop["flipH"] = checked; edit(crop, PM_CROP_CONSTRAIN); finishInteraction();
    });
    connect(flipV_, &QPushButton::clicked, this, [this](bool checked) {
        auto crop = draft_; crop["flipV"] = checked; edit(crop, PM_CROP_CONSTRAIN); finishInteraction();
    });
    connect(angle_, &QDoubleSpinBox::valueChanged, this, &CropPanel::setStraighten);
    connect(angle_, &QDoubleSpinBox::editingFinished, this, &CropPanel::finishInteraction);
    connect(angleSlider_, &QSlider::valueChanged, this, [this](int value) { setStraighten(value / 100.0); });
    connect(angleSlider_, &QSlider::sliderReleased, this, &CropPanel::finishInteraction);
    connect(resetButton, &QPushButton::clicked, this, &CropPanel::reset);
    connect(cancelButton, &QPushButton::clicked, this, &CropPanel::cancel);
    connect(applyButton, &QPushButton::clicked, this, &CropPanel::apply);
    auto *escape = new QShortcut(QKeySequence(Qt::Key_Escape), this);
    escape->setContext(Qt::WidgetWithChildrenShortcut);
    connect(escape, &QShortcut::activated, this, &CropPanel::cancel);
    // Enter on a numeric editor commits that value first; canvas Enter calls handleKey.
    customRow_->hide();
    setEnabled(false);
}

bool CropPanel::calculate(const QJsonObject &candidate, int action, int handle,
                          QPointF delta, QJsonObject *result) {
    const auto json = QJsonDocument(knownCrop(candidate)).toJson(QJsonDocument::Compact);
    char buffer[8192] = {};
    const int code = pm_crop_geometry_json(json.constData(), source_.width(), source_.height(),
                                           action, handle, delta.x(), delta.y(), buffer, sizeof(buffer));
    const auto response = QJsonDocument::fromJson(buffer).object();
    if (code != 0 || !response.contains(QStringLiteral("crop"))) {
        status_->setText(response.value("error").toString(tr("无法计算裁剪范围")));
        return false;
    }
    *result = response;
    status_->clear();
    return true;
}

bool CropPanel::begin(QSize orientedSource, const QJsonObject &crop) {
    active_ = false;
    setEnabled(false);
    source_ = orientedSource;
    if (source_.width() <= 0 || source_.height() <= 0) {
        status_->setText(tr("影像尺寸不能为空"));
        return false;
    }
    QJsonObject result;
    if (!calculate(crop, PM_CROP_INSPECT, 0, {}, &result)) return false;
    geometry_ = result;
    draft_ = mergeCrop(crop, result.value("crop").toObject());
    baseline_ = draft_;
    active_ = true;
    setEnabled(true);
    syncControls();
    emit transactionStarted();
    return true;
}

bool CropPanel::edit(const QJsonObject &candidate, int action, int handle, QPointF delta) {
    if (!active_) return false;
    QJsonObject result;
    if (!calculate(candidate, action, handle, delta, &result)) { syncControls(); return false; }
    geometry_ = result;
    const auto updated = mergeCrop(draft_, result.value("crop").toObject());
    const bool changed = updated != draft_;
    draft_ = updated;
    syncControls();
    if (changed) emit previewChanged(draft_);
    return true;
}

void CropPanel::syncControls() {
    const QSignalBlocker b1(aspect_), b2(customWidth_), b3(customHeight_), b4(angle_),
                         b5(angleSlider_), b6(flipH_), b7(flipV_);
    const auto aspect = draft_.value("aspect").toObject();
    aspect_->setCurrentIndex(qMax(0, aspect_->findData(aspect.value("kind").toString())));
    const bool custom = aspect.value("kind").toString() == QStringLiteral("custom");
    customRow_->setVisible(custom);
    if (custom) {
        customWidth_->setValue(aspect.value("width").toDouble(1));
        customHeight_->setValue(aspect.value("height").toDouble(1));
    }
    angle_->setValue(draft_.value("straighten").toDouble());
    angleSlider_->setValue(qRound(angle_->value() * 100));
    flipH_->setChecked(draft_.value("flipH").toBool());
    flipV_->setChecked(draft_.value("flipV").toBool());
    const auto size = geometry_.value("nativeSize").toArray();
    dimensions_->setText(tr("输出尺寸：%1 × %2").arg(size[0].toInt()).arg(size[1].toInt()));
}

void CropPanel::changeAspect() {
    auto crop = draft_;
    QJsonObject aspect{{"kind", aspect_->currentData().toString()}};
    if (aspect_->currentData().toString() == QStringLiteral("custom")) {
        aspect["width"] = customWidth_->value();
        aspect["height"] = customHeight_->value();
    }
    crop["aspect"] = aspect;
    edit(crop, PM_CROP_CONSTRAIN);
}

void CropPanel::setStraighten(double value) {
    auto crop = draft_;
    crop["straighten"] = value;
    edit(crop, PM_CROP_CONSTRAIN);
}

bool CropPanel::drag(const QJsonObject &start, int handle, QPointF delta) {
    return edit(start, PM_CROP_DRAG, handle, delta);
}

void CropPanel::finishInteraction() { if (active_) emit interactionFinished(); }
void CropPanel::reset() { if (edit({}, PM_CROP_INSPECT)) finishInteraction(); }
void CropPanel::apply() {
    if (!active_) return;
    active_ = false;
    setEnabled(false);
    emit applied(draft_);
}
void CropPanel::cancel() {
    if (!active_) return;
    draft_ = baseline_;
    QJsonObject result;
    if (calculate(draft_, PM_CROP_INSPECT, 0, {}, &result)) geometry_ = result;
    syncControls();
    active_ = false;
    setEnabled(false);
    emit cancelled();
}
void CropPanel::keyPressEvent(QKeyEvent *event) {
    if (handleKey(event->key())) event->accept();
    else QWidget::keyPressEvent(event);
}

bool CropPanel::handleKey(int key) {
    if (!active_) return false;
    if (key == Qt::Key_Escape) { cancel(); return true; }
    if (key == Qt::Key_Return || key == Qt::Key_Enter) { apply(); return true; }
    return false;
}
