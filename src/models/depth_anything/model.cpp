#include "blocks/conv.hpp"
#include "blocks/dinov2.hpp"

namespace depth_anything {
namespace {
struct DepthGraph : imaging::DINOv2 {
    Tensor depth;

    Tensor conv(Tensor x, const string &name, int out, int stride = 1, bool bias = true) {
        return imaging::conv3x3(c, model, planar(x), name, out, stride, bias);
    }

    Tensor residual(Tensor x, const string &name) {
        auto y = conv(ggml_relu(c, x), name + ".conv1", 64);
        return ggml_add(c, x, conv(ggml_relu(c, y), name + ".conv2", 64));
    }

    Tensor aligned(Tensor x, int width, int height) {
        auto mode = uint32_t(GGML_SCALE_MODE_BILINEAR) | GGML_SCALE_FLAG_ALIGN_CORNERS;
        return interleaved(ggml_interpolate(c, planar(x), width, height, x->ne[0], 1, mode));
    }

    DepthGraph(const Weights &m, int width, int height, int cols, int rows)
        : DINOv2(m, width, height, cols, rows, 384, "pretrained.") {
        auto image = ggml_interpolate(c, rgb, 14 * w, 14 * h, 3, 1, GGML_SCALE_MODE_BICUBIC);
        auto mean = model.tensor("image_mean", 1, 1, 3);
        auto sd = model.tensor("image_std", 1, 1, 3);
        Tensor cls = nullptr;
        auto levels = encode(cls, "pretrained.", 12, ggml_div(c, ggml_sub(c, image, mean), sd));
        const string base = "depth_head.scratch.";
        for (int i = 0; i < 4; ++i) {
            const auto index = std::to_string(i);
            const int channels = 48 << i;
            auto x = affine(levels[i], "depth_head.projects." + index, channels, 1);
            const string name = "depth_head.resize_layers." + index;
            if (i < 2) x = transpose_conv(x, name, channels, 4 >> i);
            if (i == 3) x = conv(x, name, channels, 2);
            levels[i] = conv(x, base + "layer" + std::to_string(i + 1) + "_rn", 64, 1, false);
        }
        Tensor x = levels[3];
        for (int i = 3; i >= 0; --i) {
            auto name = base + "refinenet" + std::to_string(i + 1);
            if (i < 3) x = ggml_add(c, x, residual(levels[i], name + ".resConfUnit1"));
            x = residual(x, name + ".resConfUnit2");
            x = aligned(x, w << (3 - i), h << (3 - i));
            x = affine(x, name + ".out_conv", 64, 1);
        }
        x = aligned(conv(x, base + "output_conv1", 32), w * 14, h * 14);
        x = ggml_relu(c, conv(x, base + "output_conv2.0", 32));
        x = ggml_relu(c, affine(x, base + "output_conv2.2", 1, 1));
        depth = aligned(x, width, height);
        ggml_set_output(depth);
        ggml_build_forward_expand(graph, depth);
    }

    void populate(const Weights &host, const imaging_image &image) override {
        inputs(host, image, "pretrained.");
    }

    void read(imaging_result &result) const override {
        result.depth.resize(size_t(width) * height);
        ggml_backend_tensor_get(depth, result.depth.data(), 0, ggml_nbytes(depth));
    }
};
}

std::unique_ptr<Graph> build(const Weights &model, int width, int height, int cols, int rows) {
    return std::make_unique<DepthGraph>(model, width, height, cols, rows);
}
}
