#include "blocks/dpt.hpp"

namespace depth_anything2 {
namespace {
struct DepthGraph : imaging::DPT {
    Tensor depth;

    DepthGraph(const Weights &m, int width, int height, int cols, int rows)
        : DPT(m, width, height, cols, rows, 384, "pretrained.") {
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
            levels[i] = x;
        }
        auto x = fuse(levels, "depth_head.", 64);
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
