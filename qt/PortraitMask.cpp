#include "PortraitMask.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

QImage buildPortraitMask(const QByteArray &bank, int width, int height,
                         const QVector<float> &boxes,
                         const std::array<int, 4> &slotFaces, int activeFace) {
    if (width <= 0 || height <= 0 || width > 4096 || height > 4096 ||
        bank.size() != qint64(width) * height * 68) return {};
    QImage mask(width, height, QImage::Format_RGBA8888);
    if (mask.isNull()) return {};
    mask.fill(Qt::black);
    const auto *data = reinterpret_cast<const uchar *>(bank.constData());
    const int pixels = width * height, longest = std::max(width, height);
    std::vector<float> field, samples(longest);
    std::vector<int> sites(longest);
    std::vector<double> boundaries(longest + 1);
    for (int slot = 0; slot < 4; ++slot) {
        if (activeFace >= 0 && slotFaces[slot] != activeFace) continue;
        const int face = slotFaces[slot];
        float radius = 0;
        if (face >= 0 && face < boxes.size() / 4) {
            const float *b = boxes.constData() + qsizetype(face) * 4;
            if (std::all_of(b, b + 4, [](float v) { return std::isfinite(v) && v >= 0 && v <= 1; }) &&
                b[2] > b[0] && b[3] > b[1]) {
                // Eight parser pixels in a 512px crop of 1.6 face edges = 2.5%.
                radius = std::min(0.025f * std::max((b[2] - b[0]) * width,
                                                   (b[3] - b[1]) * height),
                                  0.02f * std::min(width, height));
            }
        }
        if (radius > 0) field.resize(pixels);
        bool hasEyes = false;
        for (int y = 0; y < height; ++y) {
            uchar *line = mask.scanLine(y);
            for (int x = 0; x < width; ++x) {
                const int p = y * width + x;
                const uchar *s = data + qsizetype(p) * 68 + slot * 17;
                line[4 * x] = std::max(line[4 * x], s[3]);
                for (int semantic : {6, 7, 8, 9, 10, 14, 15, 16})
                    line[4 * x + 1] = std::max(line[4 * x + 1], s[semantic]);
                if (radius > 0) {
                    const int eye = std::max({s[7], s[15], s[16]});
                    field[p] = 255 - eye;
                    hasEyes |= eye > 0;
                }
            }
        }
        if (!hasEyes) continue;
        // Separable parabola envelopes give max(eye - 255 * distance²/radius²)
        // in linear time, a circular soft halo that never lowers a feature core.
        const double a = 255.0 / (double(radius) * radius);
        const auto taperLine = [&](int start, int step, int count) {
            for (int q = 0; q < count; ++q) samples[q] = field[start + q * step];
            int k = 0;
            sites[0] = 0;
            boundaries[0] = -std::numeric_limits<double>::infinity();
            boundaries[1] = std::numeric_limits<double>::infinity();
            for (int q = 1; q < count; ++q) {
                double intersection;
                do {
                    const int v = sites[k];
                    intersection = (samples[q] - samples[v]) / (2 * a * (q - v)) + (q + v) * 0.5;
                    if (intersection > boundaries[k]) break;
                    --k;
                } while (k >= 0);
                sites[++k] = q;
                boundaries[k] = intersection;
                boundaries[k + 1] = std::numeric_limits<double>::infinity();
            }
            k = 0;
            for (int q = 0; q < count; ++q) {
                while (boundaries[k + 1] < q) ++k;
                const double distance = q - sites[k];
                field[start + q * step] = samples[sites[k]] + a * distance * distance;
            }
        };
        for (int y = 0; y < height; ++y) taperLine(y * width, 1, width);
        for (int x = 0; x < width; ++x) taperLine(x, width, height);
        for (int y = 0; y < height; ++y) {
            uchar *line = mask.scanLine(y);
            for (int x = 0; x < width; ++x)
                line[4 * x + 1] = std::max(int(line[4 * x + 1]),
                                          std::clamp(qRound(255 - field[y * width + x]), 0, 255));
        }
    }
    return mask;
}
