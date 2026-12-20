#include "image.hpp"
#include <algorithm>
#include <cmath>

namespace imaging {
std::vector<float> planar_rgb(const imaging_image &image) {
    size_t plane = size_t(image.width) * image.height;
    std::vector<float> result(plane * 3);
    int channels = image.format == IMAGING_RGB8 ? 3 : image.format == IMAGING_RGBA8 ? 4 : 1;
    for (int y = 0; y < image.height; ++y) {
        auto row = image.data + y * image.stride;
        for (int x = 0; x < image.width; ++x)
            for (int k = 0; k < 3; ++k)
                result[k * plane + y * image.width + x] = row[x * channels + (channels == 1 ? 0 : k)] / 255.f;
    }
    return result;
}
float cubic(float x) {
    x = std::abs(x);
    if (x <= 1) return (1.25f * x - 2.25f) * x * x + 1;
    return ((-0.75f * x + 3.75f) * x - 6) * x + 3;
}

void interpolate_positions(const float *src, float *dst, int w, int h, int dim) {
    if (w == 37 && h == 37) {
        std::copy_n(src, 1370 * dim, dst);
        return;
    }
    std::copy_n(src, dim, dst);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            float u = (x + 0.5f) * (37.f / (w + 0.1f)) - 0.5f;
            float v = (y + 0.5f) * (37.f / (h + 0.1f)) - 0.5f;
            auto out = dst + (1 + y * w + x) * dim;
            std::fill_n(out, dim, 0.f);
            for (int j = int(std::floor(v)) - 1; j <= int(std::floor(v)) + 2; ++j) {
                for (int i = int(std::floor(u)) - 1; i <= int(std::floor(u)) + 2; ++i) {
                    auto in = src + (1 + std::clamp(j, 0, 36) * 37 + std::clamp(i, 0, 36)) * dim;
                    float weight = cubic(u - i) * cubic(v - j);
                    for (int k = 0; k < dim; ++k) out[k] += in[k] * weight;
                }
            }
        }
    }
}

}
