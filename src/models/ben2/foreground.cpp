#include "io/image.hpp"
#include <algorithm>
#include <cmath>

namespace ben2 {
namespace {
using Plane = std::vector<double>;

int reflect(int i, int length) {
    if (length == 1) return 0;
    int period = 2 * (length - 1);
    int x = std::abs(i) % period;
    return std::min(x, period - x);
}

void blur(Plane &plane, int width, int height, int kernel) {
    Plane line(std::max(width, height));
    auto pass = [&](int length, int count, int step, int pitch, double scale) {
        for (int i = 0; i < count; ++i) {
            double *p = plane.data() + size_t(i) * pitch;
            for (int j = 0; j < length; ++j) line[j] = p[size_t(j) * step];
            double sum = 0;
            int start = -kernel / 2;
            for (int j = start; j < start + kernel; ++j) sum += line[reflect(j, length)];
            for (int j = 0; j < length; ++j, ++start) {
                p[size_t(j) * step] = sum * scale;
                sum += line[reflect(start + kernel, length)] - line[reflect(start, length)];
            }
        }
    };
    pass(width, height, 1, width, 1.);
    pass(height, width, width, 1, 1. / (kernel * kernel));
}
}

void refine_foreground(const std::vector<uint8_t> &rgb, const std::vector<uint8_t> &mask, int width, int height,
                       std::vector<uint8_t> &rgba) {
    size_t n = mask.size();
    Plane wide(n), narrow(n), front(n), back(n);
    for (size_t i = 0; i < n; ++i) wide[i] = narrow[i] = mask[i] / 255.;
    blur(wide, width, height, 90);
    blur(narrow, width, height, 6);
    for (int k = 0; k < 3; ++k) {
        for (size_t i = 0; i < n; ++i) front[i] = back[i] = rgb[i * 3 + k] / 255.;
        for (int kernel : {90, 6}) {
            const auto &mean = kernel == 90 ? wide : narrow;
            for (size_t i = 0; i < n; ++i) {
                double a = mask[i] / 255.;
                front[i] *= a;
                back[i] *= 1 - a;
            }
            blur(front, width, height, kernel);
            blur(back, width, height, kernel);
            for (size_t i = 0; i < n; ++i) {
                double a = mask[i] / 255.;
                double f = front[i] / (mean[i] + 1e-5);
                back[i] /= 1 - mean[i] + 1e-5;
                double residual = rgb[i * 3 + k] / 255. - a * f - (1 - a) * back[i];
                front[i] = std::clamp(f + a * residual, 0., 1.);
            }
        }
        for (size_t i = 0; i < n; ++i) rgba[i * 4 + k] = uint8_t(front[i] * 255);
    }
    for (size_t i = 0; i < n; ++i) rgba[i * 4 + 3] = mask[i];
}
}
