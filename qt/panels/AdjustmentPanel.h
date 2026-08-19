#pragma once

#include <QWidget>

class QScrollArea;
class ResetSlider;

class AdjustmentPanel final : public QWidget {
    Q_OBJECT

public:
    explicit AdjustmentPanel(QWidget *parent = nullptr);

signals:
    void sliderChanged(int field, int value, const QString &name);

private:
    struct Row {
        QString name;
        ResetSlider *slider;
    };

    void addRow(const QString &name, int index);

    QScrollArea *scroll_ = nullptr;
    QList<Row> rows_;
};
