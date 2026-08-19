#pragma once

#include <QImage>
#include <QWidget>

class QScrollArea;
class HistogramWidget;
class ResetSlider;

class AdjustmentPanel final : public QWidget {
    Q_OBJECT

public:
    explicit AdjustmentPanel(QWidget *parent = nullptr);
    void setHistogram(const QImage &image);

signals:
    void sliderChanged(int field, int value, const QString &name);

private:
    struct Row {
        QString name;
        ResetSlider *slider;
    };

    void addRow(const QString &name, int index);

    QScrollArea *scroll_ = nullptr;
    HistogramWidget *histogram_ = nullptr;
    QList<Row> rows_;
};
