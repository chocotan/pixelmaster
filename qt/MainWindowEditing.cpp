#include "MainWindow.h"
#include "BatchExportDialog.h"
#include "panels/CanvasPanel.h"
#include "panels/CropPanel.h"
#include "panels/PresetPanel.h"
#include "widgets/CropOverlay.h"

#include <QAction>
#include <QApplication>
#include <QHBoxLayout>
#include <QJsonArray>
#include <QKeyEvent>
#include <QLabel>
#include <QLineEdit>
#include <QListWidget>
#include <QMouseEvent>
#include <QPushButton>
#include <QSignalBlocker>
#include <QStackedWidget>
#include <QTimer>
#include <QToolButton>
#include <QVBoxLayout>

QWidget *MainWindow::buildHistoryPanel() {
    auto *panel = new QWidget(rightStack_);
    panel->setObjectName(QStringLiteral("historyPanel"));
    auto *layout = new QVBoxLayout(panel);
    layout->setContentsMargins(14, 14, 14, 14);
    layout->setSpacing(10);
    auto *header = new QHBoxLayout;
    auto *heading = new QLabel(tr("编辑历史"), panel);
    heading->setObjectName(QStringLiteral("portraitSectionTitle"));
    historyCountLabel_ = new QLabel(tr("初始"), panel);
    historyCountLabel_->setObjectName(QStringLiteral("cardMeta"));
    header->addWidget(heading);
    header->addStretch();
    header->addWidget(historyCountLabel_);
    layout->addLayout(header);
    auto *subtitle = new QLabel(tr("点击任意历史节点可无损回溯调整步骤。"), panel);
    subtitle->setObjectName(QStringLiteral("sectionCaption"));
    subtitle->setWordWrap(true);
    layout->addWidget(subtitle);
    auto *buttons = new QHBoxLayout;
    buttons->setSpacing(8);
    auto *undo = new QPushButton(tr("撤销"), panel);
    auto *redo = new QPushButton(tr("重做"), panel);
    undo->setObjectName(QStringLiteral("historyUndo"));
    redo->setObjectName(QStringLiteral("historyRedo"));
    undo->setToolTip(tr("撤销上一步 (Ctrl+Z)"));
    redo->setToolTip(tr("重做下一步 (Ctrl+Shift+Z)"));
    connect(undo, &QPushButton::clicked, undoAction_, &QAction::trigger);
    connect(redo, &QPushButton::clicked, redoAction_, &QAction::trigger);
    connect(undoAction_, &QAction::changed, undo, [this, undo] { undo->setEnabled(undoAction_->isEnabled()); });
    connect(redoAction_, &QAction::changed, redo, [this, redo] { redo->setEnabled(redoAction_->isEnabled()); });
    buttons->addWidget(undo);
    buttons->addWidget(redo);
    layout->addLayout(buttons);
    historyList_ = new QListWidget(panel);
    historyList_->setObjectName(QStringLiteral("historyList"));
    historyList_->setAccessibleName(tr("当前照片的编辑历史"));
    layout->addWidget(historyList_, 1);
    connect(historyList_, &QListWidget::itemClicked, this, [this](QListWidgetItem *item) {
        applyHistory(QStringLiteral("jump"), historyList_->row(item));
    });
    auto *clear = new QPushButton(tr("清空历史，保留当前效果"), panel);
    clear->setObjectName(QStringLiteral("historyClear"));
    connect(clear, &QPushButton::clicked, this, [this] { applyHistory(QStringLiteral("clear")); });
    layout->addWidget(clear);
    return panel;
}

void MainWindow::refreshHistory() {
    const auto photo = pages_ && pages_->currentWidget() == editorPage_
        ? project_.photoObject(currentPhotoIndex_) : QJsonObject();
    const auto history = photo["history"].toObject();
    const auto steps = history["steps"].toArray();
    const int cursor = history["cursor"].toInt();
    undoAction_->setEnabled(!photo.isEmpty() && cursor > 0);
    redoAction_->setEnabled(!photo.isEmpty() && cursor + 1 < steps.size());
    batchExportAction_->setEnabled(project_.isLoaded() && project_.photoCount() > 0);
    if (historyCountLabel_) {
        historyCountLabel_->setText(steps.isEmpty()
                                        ? tr("初始")
                                        : tr("%1 / %2 步").arg(cursor + 1).arg(steps.size()));
    }
    if (historyList_) {
        const QSignalBlocker blocker(historyList_);
        historyList_->clear();
        if (steps.isEmpty()) historyList_->addItem(tr("● 初始原片状态"));
        for (int idx = 0; idx < steps.size(); ++idx) {
            const QString label = steps[idx].toObject()["label"].toString(tr("参数调整"));
            historyList_->addItem(QStringLiteral("%1. %2").arg(idx + 1).arg(label));
        }
        historyList_->setCurrentRow(steps.isEmpty() ? 0 : cursor);
        historyList_->setEnabled(!steps.isEmpty());
    }
    if (presets_) presets_->setPhoto(photo);
    for (int index = 3; index < 6; ++index) {
        tabButtons_[index]->setEnabled(!photo.isEmpty());
        tabButtons_[index]->setToolTip(photo.isEmpty() ? tr("请先将照片导入工程") : tabButtons_[index]->text());
    }
}

void MainWindow::applyHistory(const QString &action, int step) {
    if (crop_ && crop_->isActive()) crop_->cancel();
    QString error;
    if (!project_.applyHistory(action, step, &error)) {
        statusLabel_->setText(error);
        return;
    }
    restoreCurrentPhoto();
    scheduleProjectSave();
}

bool MainWindow::eventFilter(QObject *watched, QEvent *event) {
    auto *widget = qobject_cast<QWidget *>(watched);
    const bool canvas = widget && canvas_ && (widget == canvas_ || canvas_->isAncestorOf(widget));
    const bool inspector = widget && inspector_ && inspector_->isAncestorOf(widget);
    if (crop_ && crop_->isActive() && event->type() == QEvent::KeyPress && (canvas || inspector)) {
        auto *key = static_cast<QKeyEvent *>(event);
        if ((key->key() == Qt::Key_Escape || !qobject_cast<QLineEdit *>(widget)) && crop_->handleKey(key->key()))
            return true;
    }
    if ((!canvas && !inspector) || !hasProjectPhoto())
        return QMainWindow::eventFilter(watched, event);
    const bool press = event->type() == QEvent::MouseButtonPress &&
        static_cast<QMouseEvent *>(event)->button() == Qt::LeftButton;
    const bool key = event->type() == QEvent::KeyPress;
    if (press || key) {
        QString error;
        if (!project_.beginEdit(&error)) statusLabel_->setText(error);
        refreshHistory();
    }
    if (event->type() == QEvent::MouseButtonRelease || event->type() == QEvent::FocusOut || key) {
        QTimer::singleShot(0, this, [this] {
            if (QApplication::mouseButtons() != Qt::NoButton) return;
            QString error;
            if (!project_.endEdit(&error)) statusLabel_->setText(error);
            refreshHistory();
        });
    }
    return QMainWindow::eventFilter(watched, event);
}

bool MainWindow::beginCrop() {
    if (crop_->isActive()) return true;
    if (!canvas_->hasPhoto() || !hasActivePhoto()) return false;
    if (hasProjectPhoto()) {
        QString error;
        if (!project_.endEdit(&error)) { statusLabel_->setText(error); return false; }
    }
    const auto parameters = activePhotoParams();
    if (!crop_->begin(canvas_->sourceSize(), parameters["crop"].toObject())) return false;
    cropPreviewReady_ = false;
    canvas_->setCropMode(true);
    canvas_->setMaskOverlay({});
    auto uncropped = parameters;
    uncropped["crop"] = QJsonObject();
    canvas_->setParamsDocument(uncropped);
    canvas_->refresh();
    const auto normalized = [this](QPointF point) {
        return QPointF(point.x() / canvasFrame_.width(), point.y() / canvasFrame_.height());
    };
    const auto displayed = [this] {
        return QSizeF(canvasFrame_.size()) / canvas_->imageUnitsPerWidgetPixel();
    };
    CanvasView::EditHooks hooks;
    hooks.press = [this, normalized, displayed](QPointF point) {
        return cropPreviewReady_ && cropOverlay_->press(normalized(point), displayed());
    };
    hooks.move = [this, normalized](QPointF point) {
        if (cropPreviewReady_) cropOverlay_->move(normalized(point));
    };
    hooks.release = [this] { cropOverlay_->release(); };
    hooks.hover = [this, normalized, displayed](QPointF point) {
        canvas_->setEditCursor(cropPreviewReady_ ? cropOverlay_->hover(normalized(point), displayed()) : Qt::ArrowCursor);
    };
    canvas_->setMaskEditHooks(std::move(hooks));
    canvas_->setEditPaintHook([this](QPainter &painter, const QRectF &rect) {
        if (cropPreviewReady_) cropOverlay_->paint(painter, rect);
    });
    return true;
}

void MainWindow::finishCrop(bool apply, const QJsonObject &crop) {
    if (apply && hasActivePhoto()) {
        setActivePhotoObjectParam(QStringLiteral("crop"), crop);
        if (hasProjectPhoto()) {
            QString error;
            if (!project_.endEdit(&error)) statusLabel_->setText(error);
        }
    }
    cropPreviewReady_ = false;
    canvas_->setCropMode(false);
    canvas_->setMaskEditHooks({});
    canvas_->setEditPaintHook(nullptr);
    canvas_->setEditCursor(Qt::ArrowCursor);
    canvas_->setParamsDocument(activePhotoParams());
    canvas_->refresh();
    if (rightStack_->currentIndex() == 3) setRightTabFromCli(0);
    installCustomEditHooks();
    if (apply) scheduleProjectSave();
}

void MainWindow::openBatchExport() {
    if (!project_.isLoaded()) return;
    if (crop_->isActive()) crop_->cancel();
    QString error;
    if (!project_.endEdit(&error)) { statusLabel_->setText(error); return; }
    BatchExportDialog dialog(project_.snapshot(), this);
    dialog.exec();
}
