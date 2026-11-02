#pragma once

#include <QByteArray>
#include <QImage>
#include <QVector>
#include <array>

// Bank: pixel-major, four person slots of 17 semantics; output: skin/protection/0/255.
QImage buildPortraitMask(const QByteArray &bank, int width, int height,
                         const QVector<float> &normalizedFaceBoxes,
                         const std::array<int, 4> &slotFaces, int activeFace);
