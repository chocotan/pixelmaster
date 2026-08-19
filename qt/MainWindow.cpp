#include "MainWindow.h"

#include "panels/AdjustmentPanel.h"
#include "panels/CanvasPanel.h"
#include "panels/FilmstripPanel.h"
#include "panels/GalleryPanel.h"

#include <QAction>
#include <QFileDialog>
#include <QFileInfo>
#include <QHBoxLayout>
#include <QKeySequence>
#include <QLabel>
#include <QStatusBar>
#include <QToolBar>
#include <QVBoxLayout>

MainWindow::MainWindow(QWidget *parent) : QMainWindow(parent) {
    setWindowTitle(tr("PixelMaster"));
    resize(1360, 860);
    buildToolBar();
    buildCentral();
    buildStatusBar();
}

void MainWindow::buildToolBar() {
    auto *toolBar = addToolBar(tr("工具"));
    auto *openAction = toolBar->addAction(tr("打开"));
    openAction->setShortcut(QKeySequence::Open);
    connect(openAction, &QAction::triggered, this, &MainWindow::openPhoto);
    auto *exportAction = toolBar->addAction(tr("导出"));
    exportAction->setShortcut(QKeySequence("Ctrl+Shift+E"));
    connect(exportAction, &QAction::triggered, this, [this] {
        const QString path = QFileDialog::getSaveFileName(
            this, tr("导出 JPEG"), QString(), tr("JPEG 图片 (*.jpg *.jpeg)"));
        if (!path.isEmpty()) {
            canvas_->exportJpeg(path);
        }
    });
}

void MainWindow::applyAdjustmentFromCli(int field, int value) {
    canvas_->setAdjustment(field, value);
}

void MainWindow::applyHslFromCli(int sector, int component, int value) {
    canvas_->setHslAdjustment(sector, component, value);
}

bool MainWindow::exportFromCli(const QString &path) {
    return canvas_->exportJpeg(path);
}

bool MainWindow::openPhotoFromCli(const QString &path) {
    if (!canvas_->openPhoto(path)) {
        return false;
    }
    statusLabel_->setText(tr("已打开 %1").arg(QFileInfo(path).fileName()));
    return true;
}

void MainWindow::openPhoto() {
    const QString path = QFileDialog::getOpenFileName(
        this, tr("打开照片"), QString(),
        tr("照片 (*.arw *.cr2 *.cr3 *.nef *.nrw *.dng *.orf *.raf *.rw2 *.pef *.srw *.jpg *.jpeg *.png)"));
    if (path.isEmpty()) {
        return;
    }
    if (!canvas_->openPhoto(path)) {
        return;
    }
    statusLabel_->setText(tr("已打开 %1").arg(QFileInfo(path).fileName()));
}

void MainWindow::buildCentral() {
    auto *central = new QWidget(this);
    auto *outer = new QVBoxLayout(central);
    outer->setContentsMargins(0, 0, 0, 0);
    outer->setSpacing(0);

    auto *middle = new QHBoxLayout;
    middle->setContentsMargins(0, 0, 0, 0);
    middle->setSpacing(0);
    gallery_ = new GalleryPanel(central);
    canvas_ = new CanvasPanel(central);
    adjustments_ = new AdjustmentPanel(central);
    middle->addWidget(gallery_);
    middle->addWidget(canvas_, 1);
    middle->addWidget(adjustments_);

    outer->addLayout(middle, 1);
    filmstrip_ = new FilmstripPanel(central);
    outer->addWidget(filmstrip_);
    setCentralWidget(central);

    connect(adjustments_, &AdjustmentPanel::sliderChanged, this,
            [this](int field, int value, const QString &name) {
                canvas_->setAdjustment(field, value);
                statusLabel_->setText(tr("%1 = %2").arg(name).arg(value));
            });
    connect(adjustments_, &AdjustmentPanel::hslChanged, this,
            [this](int sector, int component, int value) {
                canvas_->setHslAdjustment(sector, component, value);
                statusLabel_->setText(tr("HSL %1/%2 = %3")
                                          .arg(sector)
                                          .arg(component)
                                          .arg(value));
            });
    connect(canvas_, &CanvasPanel::rendered, this, [this](double gpuMs) {
        statusBar()->showMessage(tr("渲染 %.1f ms").arg(gpuMs), 2000);
    });
    connect(canvas_, &CanvasPanel::frameReady, this,
            [this](const QImage &image) { adjustments_->setHistogram(image); });
    connect(canvas_, &CanvasPanel::statusMessage, this,
            [this](const QString &message) { statusLabel_->setText(message); });
}

void MainWindow::buildStatusBar() {
    statusLabel_ = new QLabel(tr("就绪"), this);
    statusBar()->addPermanentWidget(statusLabel_, 1);
    statusBar()->showMessage(tr("Qt 原生界面"));
}
