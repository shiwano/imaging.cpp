#include "image.hpp"
#include <algorithm>
#include <cmath>

namespace imaging {
std::vector<uint8_t> rgb8(const imaging_image &image) {
    int channels = image.format == IMAGING_RGB8 ? 3 : image.format == IMAGING_RGBA8 ? 4 : 1;
    std::vector<uint8_t> pixels(size_t(image.width) * image.height * 3);
    auto dst = pixels.data();
    for (int y = 0; y < image.height; ++y) {
        auto row = image.data + y * image.stride;
        for (int x = 0; x < image.width; ++x)
            for (int k = 0; k < 3; ++k) *dst++ = row[x * channels + (channels == 1 ? 0 : k)];
    }
    return pixels;
}

namespace {
double sinc(double x) {
    double angle = x * 3.141592653589793;
    return angle == 0 ? 1 : std::sin(angle) / angle;
}

// Match Pillow's 8-bit rounding between the two separable passes.
template <int channels, int radius>
std::vector<uint8_t> pass(const std::vector<uint8_t> &src, int length, int count, int size, bool vertical,
                          int crop = 0) {
    int output = crop ? crop : size;
    if (length == output && length == size) return src;
    constexpr int unit = 1 << 22;
    double scale = double(length) / size, filter = std::max(1., scale);
    std::vector<uint8_t> dst(size_t(output) * count * channels);
    int step = vertical ? count * channels : channels;
    for (int i = 0; i < output; ++i) {
        double center = (i + (size - output) / 2 + 0.5) * scale;
        int first = std::max(0, int(center - radius * filter + 0.5));
        int end = std::min(length, int(center + radius * filter + 0.5));
        std::vector<double> weights;
        double sum = 0;
        for (int j = first; j < end; ++j) {
            double t = (j + 0.5 - center) / filter;
            if constexpr (radius == 1) {
                weights.push_back(std::max(0., 1 - std::abs(t)));
            } else if constexpr (radius == 2) {
                t = std::abs(t);
                weights.push_back(t < 1 ? (1.5 * t - 2.5) * t * t + 1 : ((-0.5 * t + 2.5) * t - 4) * t + 2);
            } else {
                weights.push_back(sinc(t) * sinc(t / 3));
            }
            sum += weights.back();
        }
        std::vector<int> coeff;
        coeff.reserve(weights.size());
        for (double v : weights) coeff.push_back(int(std::round(unit * v / sum)));
        for (int j = 0; j < count; ++j) {
            auto p = src.data() + j * (vertical ? channels : length * channels) + step * first;
            auto q = dst.data() + j * (vertical ? channels : output * channels) + step * i;
            for (int k = 0; k < channels; ++k) {
                int value = unit / 2;
                for (size_t l = 0; l < coeff.size(); ++l) value += coeff[l] * p[l * step + k];
                q[k] = uint8_t(std::clamp(value / unit, 0, 255));
            }
        }
    }
    return dst;
}
}

std::vector<uint8_t> resize_rgb(const std::vector<uint8_t> &pixels, int width, int height, int w, int h, bool bicubic) {
    if (bicubic) return pass<3, 2>(pass<3, 2>(pixels, width, height, w, false), height, w, h, true);
    return pass<3, 1>(pass<3, 1>(pixels, width, height, w, false), height, w, h, true);
}

std::vector<uint8_t> center_crop_rgb(const std::vector<uint8_t> &pixels, int width, int height, int edge, int crop,
                                     bool bicubic) {
    int shortest = std::min(width, height);
    auto filter = bicubic ? pass<3, 2> : pass<3, 1>;
    auto rows = filter(pixels, width, height, width * edge / shortest, false, crop);
    return filter(rows, height, crop, height * edge / shortest, true, crop);
}

std::vector<uint8_t> bilinear_rgb(const std::vector<uint8_t> &pixels, int width, int height, int size) {
    return resize_rgb(pixels, width, height, size, size, false);
}

std::vector<uint8_t> bicubic_mask(const std::vector<uint8_t> &pixels, int size, int width, int height) {
    return pass<1, 2>(pass<1, 2>(pixels, size, size, width, false), size, width, height, true);
}

std::vector<uint8_t> lanczos_rgb(const std::vector<uint8_t> &pixels, int width, int height, int size) {
    return pass<3, 3>(pass<3, 3>(pixels, width, height, size, false), height, size, size, true);
}
}
