#pragma once
#include "blocks/dinov2.hpp"
#include "modules/conv.hpp"
#include "modules/layout.hpp"

namespace imaging {
struct DPT : DINOv2 {
    using DINOv2::DINOv2;

    Tensor conv(Tensor x, const string &name, int out, int stride = 1, bool bias = true) {
        return imaging::conv3x3(c, model, planar(c, x), name, out, stride, bias);
    }

    Tensor residual(Tensor x, const string &name) {
        auto y = conv(ggml_relu(c, x), name + ".conv1", x->ne[0]);
        return ggml_add(c, x, conv(ggml_relu(c, y), name + ".conv2", x->ne[0]));
    }

    Tensor aligned(Tensor x, int width, int height) {
        auto mode = uint32_t(GGML_SCALE_MODE_BILINEAR) | GGML_SCALE_FLAG_ALIGN_CORNERS;
        return interleaved(c, ggml_interpolate(c, planar(c, x), width, height, x->ne[0], 1, mode));
    }

    Tensor fuse(std::array<Tensor, 4> levels, const string &head, int features) {
        const auto base = head + "scratch.";
        for (int i = 0; i < 4; ++i) {
            auto x = levels[i];
            int channels = x->ne[0];
            const string name = head + "resize_layers." + std::to_string(i);
            if (i < 2) x = transpose_conv(x, name, channels, 4 >> i);
            if (i == 3) x = conv(x, name, channels, 2);
            levels[i] = conv(x, base + "layer" + std::to_string(i + 1) + "_rn", features, 1, false);
        }
        Tensor x = levels[3];
        for (int i = 3; i >= 0; --i) {
            auto name = base + "refinenet" + std::to_string(i + 1);
            if (i < 3) x = ggml_add(c, x, residual(levels[i], name + ".resConfUnit1"));
            x = residual(x, name + ".resConfUnit2");
            x = aligned(x, w << (3 - i), h << (3 - i));
            x = conv1x1(c, model, x, name + ".out_conv", features);
        }
        return aligned(conv(x, base + "output_conv1", features / 2), w * 14, h * 14);
    }
};
}
