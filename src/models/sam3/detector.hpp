#pragma once
#include "blocks/transformer.hpp"
#include <algorithm>

namespace sam3 {
void detect(imaging_session &, const imaging_request &, imaging_result &, const imaging_image &, size_t, size_t);

struct Pyramid : imaging::Transformer {
    using Transformer::Transformer;
    T pyramid(T x, int level, const std::string &prefix = "fpn.") {
        auto p = prefix + std::to_string(level);
        for (int i = 0; i < 2 - level; ++i) {
            auto name = p + ".scale_layers." + std::to_string(i * 2);
            int dim = x->ne[0] / 2;
            if (i) x = ggml_gelu_erf(c, x);
            x = imaging::linear(c, model, x, name, dim * 4, false);
            x = ggml_add(c, imaging::pixel_shuffle_2x(c, x), model.tensor(name + ".bias", dim));
        }
        x = imaging::conv1x1(c, model, x, p + ".proj1", 256);
        return imaging::conv3x3(c, model, imaging::planar(c, x), p + ".proj2", 256);
    }
};

template <class Pixel> void resize_mask(const std::vector<float> &mask, int width, int height, Pixel pixel) {
    for (int y = 0; y < height; ++y) {
        float fy = std::max(0.f, (y + .5f) * 288 / height - .5f);
        int y0 = int(fy), y1 = std::min(287, y0 + 1);
        for (int x = 0; x < width; ++x) {
            float fx = std::max(0.f, (x + .5f) * 288 / width - .5f);
            int x0 = int(fx), x1 = std::min(287, x0 + 1);
            auto row = [&](int j) {
                auto a = mask.data() + 288 * j;
                return a[x0] + (a[x1] - a[x0]) * (fx - x0);
            };
            pixel(size_t(y) * width + x, row(y0) + (row(y1) - row(y0)) * (fy - y0));
        }
    }
}
}
